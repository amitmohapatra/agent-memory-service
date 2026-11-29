"""RetrievalEngine: authorized scope -> exact -> route -> hybrid (BM25 + dense, RRF) ->
prune -> (M9: expansion + evidence verification).

Every candidate comes out of the store already filtered by tenant + visibility keys; the
engine never sees another principal's data, so there is nothing to "filter in memory".
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from memory_service.config.constants import RetrievalSettings, derived_k
from memory_service.domain import glossary
from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.enums import QueryType, Representation
from memory_service.domain.errors import DependencyUnavailable
from memory_service.domain.ids import content_hash
from memory_service.domain.learning import standing_factor
from memory_service.domain.memory import (
    KEPT_AS_SAID,
    CanonicalMemory,
    earlier_value,
    replaced_by,
    unverified_representation,
)
from memory_service.domain.script import Script, detect_script
from memory_service.modules.authz.service import AuthorizationService
from memory_service.modules.authz.visibility import VisibilitySpecification
from memory_service.modules.llm.assist import LLMAssist
from memory_service.modules.rag.indexer import BELIEFS, KNOWLEDGE, MEMORIES, Indexer
from memory_service.modules.retrieval import memory_ranking, slots
from memory_service.modules.retrieval.memory_queries import plan_memory_queries
from memory_service.modules.retrieval.router import QueryRouter, RoutedQuery
from memory_service.observability.logging import get_logger
from memory_service.observability.metrics import stage_seconds
from memory_service.observability.timings import Timings
from memory_service.observability.tracing import span
from memory_service.ports.search import (
    Retriever,
    SearchFilter,
    SearchHit,
    SearchStore,
    SparseVector,
    VectorName,
)
from memory_service.ports.uow import UnitOfWorkFactory

log = get_logger(__name__)

UNUSED_MAX = 8


@dataclass
class Candidate:
    record_id: str
    kind: str  # chunk | memory
    text: str
    score: float
    retrievers: list[str] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)
    expanded_from: str | None = None
    expansion_edge: str | None = None
    #: dense similarity to the query (cosine), when the context read it (score_similarity)
    similarity: float | None = None

    @property
    def representation(self) -> Representation:
        return {
            "chunk": Representation.CHUNK,
            "memory": Representation.MEMORY,
            "fact": Representation.RELATION,
            "summary": Representation.SUMMARY,
            "belief": Representation.SUMMARY,
        }.get(self.kind, Representation.CHUNK)


@dataclass
class RetrievalResult:
    routed: RoutedQuery
    candidates: list[Candidate]
    visibility: VisibilitySpecification
    diagnostics: dict[str, Any] = field(default_factory=dict)
    query_embedding: list[float] | None = None
    #: every vector the query was encoded into, for a search over another collection (tools)
    query_vectors: QueryVectors | None = None


def is_derived(candidate: Candidate) -> bool:
    """A memory derived from memories: it says so (``derived``), or rests on memories. Its type
    decides only for an index record written before the flag existed: a model's reading of
    one message typed a belief is a reading of that message, not a derivation."""
    payload = candidate.payload
    return candidate.kind == "memory" and (
        bool(payload.get("derived"))
        or any(ref.get("source_type") == "memory" for ref in payload.get("source_refs", []))
        or ("derived" not in payload and payload.get("memory_type") in {"BELIEF", "ENTITY_SUMMARY"})
    )


def memory_candidate(memory: CanonicalMemory, *, retriever: str, score: float) -> Candidate:
    """Project canonical evidence identically for exact and graph retrieval."""
    return Candidate(
        record_id=memory.memory_id,
        kind="memory",
        text=memory.content,
        score=score,
        retrievers=[retriever],
        payload={
            "memory_type": memory.memory_type.value,
            "category": memory.system_metadata.get("category"),
            "provider": memory.system_metadata.get("provider"),
            "derived": bool(memory.system_metadata.get("source_revisions")),
            "source_observed_to": memory.system_metadata.get("source_observed_to"),
            "temporal_status": memory.temporal.status.value,
            **(
                {"earlier_value": True, "replaced_by": replaced_by(memory.system_metadata)}
                if earlier_value(memory.system_metadata)
                else {}
            ),
            "subject": memory.subject,
            "predicate": memory.predicate,
            "object": memory.object,
            # who wrote it: what tells two copies of one statement from equal words of others
            "owner_principal": memory.owner_principal,
            "observed_at": memory.temporal.observed_at.isoformat(),
            # the relative dates the text names, resolved at ingest, as the index carries them
            "dated_mentions": list(memory.system_metadata.get("dated_mentions", [])),
            "valid_from": memory.temporal.valid_from.isoformat()
            if memory.temporal.valid_from
            else None,
            "valid_to": memory.temporal.valid_to.isoformat() if memory.temporal.valid_to else None,
            "source_refs": [
                ref.model_dump(mode="json", exclude_none=True) for ref in memory.evidence
            ],
        },
    )


def rrf_fuse(
    lists: Sequence[Sequence[SearchHit]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float, list[str], dict[str, Any]]]:
    """Client-side reciprocal rank fusion (used when the store cannot fuse natively).

    ``weights`` scales each list's contribution, one per list, the way the store's weighted
    RRF does; absent, every list weighs 1.0.
    """
    scores: dict[str, float] = {}
    retrievers: dict[str, list[str]] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for position, hits in enumerate(lists):
        weight = 1.0 if weights is None else float(weights[position])
        for rank, hit in enumerate(hits):
            scores[hit.record_id] = scores.get(hit.record_id, 0.0) + weight / (k + rank + 1)
            retrievers.setdefault(hit.record_id, []).append(str(hit.retriever))
            payloads.setdefault(hit.record_id, hit.payload)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(rid, s, retrievers[rid], payloads[rid]) for rid, s in ordered]


#: (from, to) observation instants, either bound open.
type ObservedRange = tuple[datetime | None, datetime | None]


@dataclass(frozen=True)
class PointInTime:
    """Search memories as of a moment instead of now (bi-temporal).

    ``as_of``: what was true then (valid time). ``known_at``: what had been learned by then
    and not yet replaced (knowledge time: the audit question "what did we know on 1 Sep?").
    Either alone or both. Memories only: document passages carry no valid time, and an
    episode summarises its whole thread, so neither is narrowed by it."""

    as_of: datetime | None = None
    known_at: datetime | None = None

    def __bool__(self) -> bool:
        return self.as_of is not None or self.known_at is not None


def _narrowed(
    within: dict[str, tuple[datetime | None, datetime | None]],
    key: str,
    start: datetime | None,
    end: datetime | None,
) -> dict[str, tuple[datetime | None, datetime | None]]:
    """``within`` with ``key`` intersected with ``[start, end]``."""
    old_start, old_end = within.get(key, (None, None))
    if old_start is not None and (start is None or old_start > start):
        start = old_start
    if old_end is not None and (end is None or old_end < end):
        end = old_end
    return {**within, key: (start, end)}


def point_in_time_filter(flt: SearchFilter, at: PointInTime) -> SearchFilter:
    """The memory filter for ``at``: history is in, then cut to the moment asked about.
    Without ``at`` it is the ordinary ``current`` filter."""
    if not at:
        return flt.model_copy(update={"must": {**flt.must, "current": True}})
    within = dict(flt.within)
    if at.as_of is not None:
        within = _narrowed(within, "valid_from", None, at.as_of)
        within = _narrowed(within, "valid_to", at.as_of, None)
    if at.known_at is not None:
        within = _narrowed(within, "observed_at", None, at.known_at)
        within = _narrowed(within, "known_to", at.known_at, None)
    return flt.model_copy(update={"within": within})


@dataclass(frozen=True)
class QueryVectors:
    """What one query was encoded into: a vector per dense space its script is searched in,
    the sparse vector, and the script that decided the spaces."""

    dense: dict[VectorName, list[float]]
    sparse: SparseVector | None
    script: Script
    #: the query's late-interaction token vectors, when the deployment has that arm
    late: list[list[float]] | None = None


#: the collection a candidate kind is indexed in (graph facts and working memory are not)
_COLLECTION_OF_KIND = {
    "memory": MEMORIES,
    "episode": MEMORIES,
    "belief": BELIEFS,
    "chunk": KNOWLEDGE,
    "summary": KNOWLEDGE,
}


class RetrievalEngine:
    def __init__(
        self,
        uow_factory: UnitOfWorkFactory,
        authz: AuthorizationService,
        store: SearchStore,
        indexer: Indexer,
        *,
        settings: RetrievalSettings,
        router: QueryRouter | None = None,
        assist: LLMAssist | None = None,
    ) -> None:
        self.uow_factory = uow_factory
        self.authz = authz
        self.store = store
        self.indexer = indexer
        self.cfg = settings
        self.router = router or QueryRouter(semantic_graph=settings.semantic_graph)
        self.assist = assist or LLMAssist.disabled()
        # pipeline stages appended by later milestones (graph M8, expansion/verification M9)
        self.post_stages: dict[str, Any] = {}
        # extra retrievers (M10 strategies): their hit lists are RRF-fused with the hybrid list
        self.retrievers: dict[str, Any] = {}
        # exact lookups by id prefix (graph facts M8)
        self.exact_lookups: dict[str, Any] = {}
        self._ensured: set[str] = set()

    async def retrieve(
        self,
        ctx: MemoryExecutionContext,
        query: str,
        *,
        limit: int | None = None,
        kinds: Sequence[str] = ("chunk", "memory"),
        document_ids: Sequence[str] | None = None,
        visibility: VisibilitySpecification | None = None,
        query_embedding: tuple[str, list[float]] | None = None,
        observed: ObservedRange | None = None,
        at: PointInTime | None = None,
        on_encoded: Callable[[RoutedQuery, QueryVectors], None] | None = None,
        follow_up: str | None = None,
        subject: str | None = None,
    ) -> RetrievalResult:
        """Ranked candidates for ``query``. ``subject`` keeps the memories of one subject
        (``user:<id>``: what that person said), filtered in the store before ranking.
        ``follow_up``: the conversation's previous question, when ``query`` follows it up
        ("and the second one?"): it widens the search text the way expansion's terms do,
        while the route and the coverage stay the question's own.
        ``observed`` keeps only what was observed within
        the range, filtered in the store before ranking (a record with no observation time,
        a document passage, is out). ``at`` searches memories as of a past moment
        (``PointInTime``) instead of now. ``on_encoded`` is told the final route and the
        query's vectors as soon as they exist - the ones the result carries - so a caller can
        start what needs only those (``ContextBuilder``'s standing rules) under the ranking
        instead of after it."""
        at = at or PointInTime()
        explicit_limit = limit is not None
        limit = limit or self.cfg.final_k
        selected_documents = frozenset(document_ids or ())
        selected_kinds = frozenset(kinds)
        # Bound the query before anything expensive touches it. See
        # RetrievalSettings.max_query_chars: the embedding models truncate at 512 tokens
        # anyway, so the text past it was only ever paid for.
        if len(query) > self.cfg.max_query_chars:
            log.warning(
                "retrieval.query_truncated",
                original_chars=len(query),
                kept_chars=self.cfg.max_query_chars,
            )
            query = query[: self.cfg.max_query_chars]
        has_thread = ctx.thread_id is not None
        routed = self.router.route(query, has_thread=has_thread)
        diagnostics: dict[str, Any] = {}
        search_text = routed.query
        if follow_up:
            search_text = f"{follow_up} {search_text}"
            diagnostics["follow_up"] = follow_up
        diagnostics["query_type"] = routed.query_type.value
        diagnostics["query_lang"] = routed.lang
        diagnostics["signals"] = routed.signals
        with (
            span("retrieval", tenant_id=ctx.tenant_id, query_type=routed.query_type.value),
            stage_seconds.labels("retrieval").time(),
        ):
            timings = Timings()
            diagnostics["timings_ms"] = timings.ms
            # The encoder is the floor of every query (178 ms mean on this box). Started
            # here, the visibility lookup, the collection check, the exact lookups and the
            # graph traversal all run under it instead of after it; what is awaited later
            # is only whatever is left of it.
            reused = (
                {self.indexer.spaces.primary_space.name: query_embedding[1]}
                if query_embedding and query_embedding[0] == search_text
                else None
            )
            encode_task = asyncio.ensure_future(self._encode(search_text, known=reused))
            encoded: QueryVectors | None = None
            prefetched: dict[str, asyncio.Future[Any]] = {}
            try:
                if visibility is None:
                    with timings.stage("visibility"):
                        # the revisions in a unit of work of their own: no connection is
                        # held across the scope cache and the relationship store
                        visibility = await self.authz.visibility(ctx, uow_factory=self.uow_factory)
                await self.ensure_collections()
                # a post-stage that depends only on the route and the scope (the graph
                # traversal) starts now and is awaited when its turn comes
                for name, stage in self.post_stages.items():
                    starter = getattr(stage, "prefetch", None)
                    if starter is not None and (task := starter(ctx, routed, visibility)):
                        prefetched[name] = task
                candidates: list[Candidate] = []
                # 1. exact identifiers (O(1)/O(log n) lookups, no ranking)
                if routed.identifiers and self.cfg.exact:
                    with timings.stage("exact"):
                        candidates.extend(
                            _within_selection(
                                await self._exact(ctx, routed.identifiers, visibility),
                                selected_documents,
                                selected_kinds,
                            )
                        )
                    diagnostics["exact_hits"] = len(candidates)
                # 2. hybrid lexical + dense with native RRF inside the store, always: an
                #    exact hit leads, it does not end the search. A question that names a
                #    thing ("update quote Q-1183 with the EMEA price for SKU-22") is the most
                #    natural question there is, and the documents and memories that answer it
                #    need not contain the identifier. Stopping at the exact hits dropped them
                #    from the context entirely.
                wanted = list(kinds)
                if routed.needs_summaries and "chunk" in wanted and "summary" not in wanted:
                    wanted.append("summary")
                wanted = [
                    kind
                    for kind in wanted
                    if (kind != "chunk" or routed.needs_knowledge)
                    and (kind not in ("memory", "episode", "belief") or routed.needs_memories)
                ]
                with timings.stage("encode"):
                    encoded = await encode_task
                if on_encoded is not None:
                    on_encoded(routed, encoded)
                diagnostics["query_script"] = encoded.script.value
                # one store round trip per kind, concurrently; `wanted` order is kept so
                # the interleave below is what it was when they ran one after another
                with timings.stage("search"):
                    per_kind = await asyncio.gather(
                        *(
                            self._search_kind(
                                ctx,
                                routed,
                                search_text,
                                visibility,
                                kind=kind,
                                document_ids=document_ids,
                                encoded=encoded,
                                diagnostics=diagnostics,
                                observed=observed,
                                at=at,
                                subject=subject,
                            )
                            for kind in wanted
                        )
                    )
                # interleave the per-kind lists by rank so a long document result list
                # can never crowd out the memories (or summaries) before the cut
                for group in itertools.zip_longest(*per_kind):
                    candidates.extend(c for c in group if c is not None)
                diagnostics["fused_candidates"] = len(candidates)
                # 3. prune to fused_k, keeping exact hits first; collapse exact-duplicate
                #    texts (copies of the same document) so they cannot crowd out other
                #    evidence
                candidates = _within_selection(candidates, selected_documents, selected_kinds)
                if (
                    self.cfg.memory_entity_search
                    and not at
                    and routed.query_type is not QueryType.EXACT_IDENTIFIER
                    and not selected_documents
                    and not explicit_limit
                    and routed.signals.get("multi_hop")
                    and candidates
                    and all(c.kind == "memory" for c in candidates)
                ):
                    with timings.stage("memory_entity_search"):
                        candidates = await self._entity_search(
                            routed.query, candidates, visibility, diagnostics
                        )
                pool_limit = max(self.cfg.fused_k, limit)
                if (
                    not explicit_limit
                    and not selected_documents
                    and self.cfg.memory_recall_k > limit
                    and candidates
                    and all(c.kind == "memory" for c in candidates)
                ):
                    limit = self.cfg.memory_recall_k
                    pool_limit = max(pool_limit, derived_k(limit))
                    diagnostics["memory_recall_k"] = limit
                before = len(candidates)
                # what a later statement of the same user replaced ranks after every
                # current item (ADR 0038): still there, never in front of its replacement
                candidates = _dedup(candidates)
                if not routed.signals.get("history"):
                    # a question about now: the latest value of a slot is the answer
                    # (``latest_per_slot``), every earlier value ranks after the current ones
                    if LATEST_PER_SLOT:
                        candidates = latest_per_slot(candidates)
                        candidates = restated_rules_first(candidates)
                        candidates = slots.latest_values(
                            routed.query, candidates, newest_of=_said_at
                        )
                    candidates = current_first(candidates)
                candidates = candidates[:pool_limit]
                candidates = await self._validate_derived(ctx, candidates, visibility)
                candidates = await self._validate_beliefs(ctx, candidates, visibility)
                checked_derived = {c.record_id for c in candidates if is_derived(c)}
                if before != len(candidates):
                    diagnostics["duplicates_collapsed"] = before - len(candidates)
                # list(), not an alias. ``unused`` below is everything in the pool that the
                # cut dropped, and it feeds EvidenceReport.unused, which the grounding cascade
                # scans for contradictions. Today the only rebinding between here and that
                # computation is the ``candidates[:limit]`` in the else-branch below, so an
                # alias happens to work; delete or move that one line and ``kept`` becomes the
                # whole pool, ``unused`` goes silently empty, and the cascade stops seeing
                # contradictions with every test still green.
                pool = list(candidates)
                candidates = diverse_head(
                    candidates,
                    limit=limit,
                    per_document=self.cfg.max_chunks_per_document
                    if len(selected_documents) != 1
                    else 0,
                )
                kept = {c.record_id for c in candidates}
                unused = [c for c in pool if c.record_id not in kept][:UNUSED_MAX]
                if unused:
                    # retrieved but ranked out: the grounding cascade scans these for
                    # contradictions
                    diagnostics["unused"] = [
                        {"record_id": c.record_id, "kind": c.kind, "text": c.text}
                        for c in unused
                        if not unverified_representation(c.payload)
                    ]
                # 5. strategy hooks (graph M8, expansion/verification M9)
                for name, stage in self.post_stages.items():
                    extra = {"prefetched": prefetched.pop(name)} if name in prefetched else {}
                    with timings.stage(name):
                        candidates = await stage(
                            ctx, routed, candidates, visibility, diagnostics, **extra
                        )
                    # Source selectors constrain graph facts and companions before any
                    # later stage consumes them, just as they constrain ranked search.
                    candidates = _within_selection(candidates, selected_documents, selected_kinds)
                    diagnostics.setdefault("stages", []).append(name)
                if self.post_stages:
                    candidates = _cap_evidence(candidates, limit)
                    candidates = await self._validate_derived(
                        ctx, candidates, visibility, checked=checked_derived
                    )
                candidates = await self._expand_derived_sources(
                    ctx, candidates, visibility, diagnostics
                )
                candidates = await self._said_for_readings(ctx, candidates, visibility, diagnostics)
                if not at and not selected_documents and SECOND_HOP:
                    with timings.stage("second_hop"):
                        candidates = await self._second_hop(
                            routed, candidates, visibility, diagnostics
                        )
                if not at:
                    candidates = await self._follow_replacements(
                        ctx,
                        candidates,
                        visibility,
                        diagnostics,
                        history=bool(routed.signals.get("history")),
                    )
                candidates = _within_selection(candidates, selected_documents, selected_kinds)
                if observed is not None:
                    candidates = [c for c in candidates if _observed_within(c, observed)]
            finally:
                # an exact hit never needs the encoding; a stage that raised never consumed
                # its prefetch - neither may outlive the request or log as never retrieved
                for task in (encode_task, *prefetched.values()):
                    _discard(task)
        return RetrievalResult(
            routed=routed,
            candidates=candidates,
            visibility=visibility,
            diagnostics=diagnostics,
            # the primary space's vector, for the semantic cache to remember the query by
            query_embedding=(
                encoded.dense.get(self.indexer.spaces.primary_space.name) if encoded else None
            ),
            query_vectors=encoded,
        )

    async def _expand_derived_sources(
        self,
        ctx: MemoryExecutionContext,
        candidates: list[Candidate],
        visibility: VisibilitySpecification,
        diagnostics: dict[str, Any],
    ) -> list[Candidate]:
        """Bounded one-hop evidence fetch; no model, graph walk or per-source query."""
        present = in_hand(candidates)
        wanted: dict[str, Candidate] = {}
        for candidate in candidates:
            if not is_derived(candidate):
                continue
            for ref in candidate.payload.get("source_refs", []):
                source_id = ref.get("source_id")
                if (
                    ref.get("source_type") == "memory"
                    and source_id not in present
                    and source_id not in wanted
                    and len(wanted) < self.cfg.derived_source_k
                ):
                    wanted[source_id] = candidate
        if not wanted:
            return candidates
        async with self.uow_factory() as uow:
            sources = await uow.memories.get_many(ctx.tenant_id, list(wanted))
        additions = []
        for memory in sources:
            if (
                memory.temporal.status.value != "CURRENT"
                or memory.system_metadata.get("source_revisions")
                or not visibility.allows(
                    memory.tenant_id, memory.system_metadata.get("visibility_keys", [])
                )
            ):
                continue
            parent = wanted[memory.memory_id]
            additions.append(
                replace(
                    memory_candidate(memory, retriever="derived_source", score=parent.score),
                    expanded_from=parent.record_id,
                    expansion_edge="DERIVED_SOURCE",
                )
            )
        additions = not_in_hand(additions, candidates)
        diagnostics["derived_sources"] = len(additions)
        return [*candidates, *additions]

    async def _said_for_readings(
        self,
        ctx: MemoryExecutionContext,
        candidates: list[Candidate],
        visibility: VisibilitySpecification,
        diagnostics: dict[str, Any],
    ) -> list[Candidate]:
        """What a model read from a message is a key to the message, not its stand-in: a
        reading found without its turn comes as the turn kept as said, in the reading's place
        and at its score, the reading among its ``duplicates`` - as ranking lets the turn
        stand for the statement when it found both (``memory_ranking.statements``).
        LongMemEval: facts as keys find the round; the round is what is read. A reading
        whose message has no turn the reader may see stays; an exact lookup keeps what it
        named. One indexed read and one batched fetch."""
        if not any(_read_from(c) for c in candidates):
            return candidates
        held = _turns_held(candidates)
        wanted = {message for c in candidates for message in _read_from(c) if message not in held}
        if wanted:
            async with self.uow_factory() as uow:
                ids = await uow.memories.turns_of(ctx.tenant_id, sorted(wanted))
                found = await uow.memories.get_many(ctx.tenant_id, list(set(ids.values())))
            fetched = {
                m.memory_id: m
                for m in found
                if m.temporal.status.value == "CURRENT"
                and visibility.allows(m.tenant_id, m.system_metadata.get("visibility_keys", []))
            }
            # placed only where a reading stood, so it takes that reading's score there
            held |= {
                message: memory_candidate(fetched[mid], retriever="said_for_reading", score=0.0)
                for message, mid in ids.items()
                if mid in fetched
            }
        out, swapped = _turns_in_place(candidates, held)
        if swapped:
            diagnostics["said_for_readings"] = swapped
        return out

    async def _second_hop(
        self,
        routed: RoutedQuery,
        candidates: list[Candidate],
        visibility: VisibilitySpecification,
        diagnostics: dict[str, Any],
    ) -> list[Candidate]:
        """One more hop from the strongest bridge among the first ``SECOND_HOP_BRIDGES``
        memories (``slots.bridge``): "Who is the dispatcher for branch 512?" finds "Branch 512
        is in District D7" and asks "District D7 dispatcher"; "... the featured item this
        week?" finds "The featured item this week is LMP-140" and asks about LMP-140.
        Bounded: one keyword search of ``SECOND_HOP_K`` (BM25 only, no encoder, the reader's
        own scope), and at most ``SECOND_HOP_ADDED`` current memories that name the bridged
        thing join, after the memory they were reached from. One hop, never a chain."""
        read = [
            (way, c)
            for c in [c for c in candidates if c.kind == "memory"][:SECOND_HOP_BRIDGES]
            if (way := slots.bridge(routed.query, c.text)) is not None
        ]
        if not read:
            return candidates
        # the strongest bridge, the best ranked of equals
        way, bridge = max(read, key=lambda pair: pair[0].strength)
        vector = self.indexer.sparse.encode_query(way.query)
        if not vector.indices:
            return candidates
        collection, flt = self._scope("memory", visibility, None, None, None, None)
        hits = await self.store.search_sparse(collection, vector, flt, limit=SECOND_HOP_K)
        reached = [
            h
            for h in hits
            if h.record_id != bridge.record_id
            and not h.payload.get("earlier_value")
            and slots.reaches(str(h.payload.get("text", "")), way)
        ]
        found = _hopped(reached, bridge, candidates)[:SECOND_HOP_ADDED]
        diagnostics["second_hop"] = {"query": way.query, "added": len(found)}
        if not found:
            return candidates
        # what the hop reached sits after the memory it was reached from, judged by the hop
        # (``expanded_from``), wherever the search had already put it
        moved = {c.record_id for c in found}
        rest = [c for c in candidates if c.record_id not in moved or c.kind != "memory"]
        at = rest.index(bridge) + 1
        return [*rest[:at], *found, *rest[at:]]

    async def _follow_replacements(
        self,
        ctx: MemoryExecutionContext,
        candidates: list[Candidate],
        visibility: VisibilitySpecification,
        diagnostics: dict[str, Any],
        *,
        history: bool = False,
    ) -> list[Candidate]:
        """An earlier value never comes without what replaced it (ADR 0038): the statement
        that replaced it is fetched when the search did not find it, and placed before every
        earlier value. A chain (A replaced by B, B by C) is followed to its current end, at
        most ``REPLACEMENT_HOPS`` reads, each one batched; a replacement the reader may not
        see, or that is no longer current, is not added."""
        candidates = _carried_by_replaced(candidates)
        added: list[Candidate] = []
        frontier = candidates
        for _ in range(REPLACEMENT_HOPS):
            present = in_hand([*candidates, *added])
            wanted: dict[str, Candidate] = {}
            for c in frontier:
                newer = c.payload.get("replaced_by") if c.payload.get("earlier_value") else None
                if newer and newer not in present and len(wanted) < REPLACEMENTS_MAX:
                    wanted.setdefault(str(newer), c)
            if not wanted:
                break
            async with self.uow_factory() as uow:
                found = await uow.memories.get_many(ctx.tenant_id, list(wanted))
            hop = [
                replace(
                    memory_candidate(m, retriever="replacement", score=wanted[m.memory_id].score),
                    expanded_from=wanted[m.memory_id].record_id,
                    expansion_edge="REPLACEMENT",
                )
                for m in found
                if m.temporal.status.value == "CURRENT"
                and m.deleted_at is None
                and visibility.allows(m.tenant_id, m.system_metadata.get("visibility_keys", []))
            ]
            hop = not_in_hand(hop, [*candidates, *added])
            added += hop
            frontier = hop
        if not added:
            return candidates
        diagnostics["replacements_followed"] = len(added)
        return [*candidates, *added] if history else current_first([*candidates, *added])

    async def _validate_derived(
        self,
        ctx: MemoryExecutionContext,
        candidates: list[Candidate],
        visibility: VisibilitySpecification,
        *,
        checked: set[str] | None = None,
    ) -> list[Candidate]:
        checked = checked or set()
        ids = {c.record_id for c in candidates if is_derived(c) and c.record_id not in checked}
        if not ids:
            return candidates
        async with self.uow_factory() as uow:
            current = {
                m.memory_id: m
                for m in await uow.memories.get_many(ctx.tenant_id, sorted(ids))
                if m.temporal.status.value == "CURRENT"
                and visibility.allows(m.tenant_id, m.system_metadata.get("visibility_keys", []))
            }
        return [
            replace(c, text=current[c.record_id].content, payload={**c.payload, "derived": True})
            if c.record_id in current
            else c
            for c in candidates
            if c.record_id not in ids or c.record_id in current
        ]

    async def _search_kind(
        self,
        ctx: MemoryExecutionContext,
        routed: RoutedQuery,
        search_text: str,
        visibility: VisibilitySpecification,
        *,
        kind: str,
        document_ids: Sequence[str] | None,
        encoded: QueryVectors,
        diagnostics: dict[str, Any],
        observed: ObservedRange | None = None,
        at: PointInTime | None = None,
        subject: str | None = None,
    ) -> list[Candidate]:
        """Ranked candidates of one kind: the store's hybrid search, fused with any extra
        chunk retrievers, or for memories the learned fusion (``_memories``). One of these
        runs per wanted kind, concurrently."""
        if kind == "memory":
            return by_standing(
                await self._memories(
                    routed.query,
                    search_text,
                    visibility,
                    encoded=encoded,
                    diagnostics=diagnostics,
                    observed=observed,
                    at=at,
                    subject=subject,
                )
            )
        hits = await self._hybrid(
            search_text,
            visibility,
            kind=kind,
            document_ids=document_ids,
            encoded=encoded,
            observed=observed,
            at=at,
        )
        retrievers_of: dict[str, list[str]] = {h.record_id: [h.retriever] for h in hits}
        if kind == "chunk" and self.retrievers and observed is None:
            lists: list[Sequence[SearchHit]] = [hits]
            for name, extra in self.retrievers.items():
                extra_hits = await extra(ctx, routed, visibility, document_ids)
                diagnostics.setdefault("strategies", {})[name] = len(extra_hits)
                lists.append(extra_hits)
            fused = rrf_fuse(lists, k=self.cfg.rrf_k)[: self.cfg.fused_k]
            hits = [
                SearchHit(record_id=rid, score=s, retriever=Retriever.FUSION, payload=p)
                for rid, s, _, p in fused
            ]
            retrievers_of = {rid: names for rid, _, names, _ in fused}
        candidates = [
            Candidate(
                record_id=h.record_id,
                kind=str(h.payload.get("kind") or kind),
                text=str(h.payload.get("text", "")),
                score=h.score,
                retrievers=retrievers_of.get(h.record_id, [h.retriever]),
                payload=h.payload,
            )
            for h in hits
        ]
        return candidates

    async def _validate_beliefs(
        self,
        ctx: MemoryExecutionContext,
        candidates: list[Candidate],
        visibility: VisibilitySpecification,
    ) -> list[Candidate]:
        """The recalled beliefs a reader may be shown (``Belief.shown``): one a forget deleted
        or a newer value made stale, in that write's commit, is never found, though its point
        waits for the index job."""
        ids = sorted({c.record_id for c in candidates if c.kind == "belief"})
        if not ids:
            return candidates
        async with self.uow_factory() as uow:
            live = {
                b.belief_id
                for b in await uow.beliefs.get_many(ctx.tenant_id, ids)
                if b.shown and visibility.allows(b.tenant_id, b.visibility_keys)
            }
        return [c for c in candidates if c.kind != "belief" or c.record_id in live]

    async def _memories(
        self,
        question: str,
        search_text: str,
        visibility: VisibilitySpecification,
        *,
        encoded: QueryVectors,
        diagnostics: dict[str, Any],
        observed: ObservedRange | None,
        at: PointInTime | None,
        subject: str | None = None,
    ) -> list[Candidate]:
        """The memories ranked by ``memory_ranking``: every arm in one round trip, fused by
        reciprocal rank, then the session, speaker and time rules (ADR 0026). No model call
        beyond the query's encoders, so a memory search costs what the arms cost."""
        collection, flt = self._scope("memory", visibility, None, observed, at, subject)
        sparse = {}
        if encoded.sparse is not None:
            sparse = {VectorName.BM25: encoded.sparse, VectorName.BM25_CTX: encoded.sparse}
        with stage_seconds.labels("retrieval.memory_arms").time():
            arms = await self.store.search_arms(
                collection,
                dense={
                    **encoded.dense,
                    **{name.context: vector for name, vector in encoded.dense.items()},
                },
                sparse=sparse,
                late=encoded.late,
                flt=flt,
                limit=self.cfg.memory_arm_depth,
            )
        pool = memory_ranking.ArmPool.of(arms)
        if not pool.hits:
            return []
        if memory_ranking.GROUP_STATEMENTS:
            pool = memory_ranking.statements(pool)
        # a question searched as of a moment reads "last month" from that moment
        anchor = at.as_of.date() if at is not None and at.as_of is not None else None
        ranked = memory_ranking.ranked(pool, question or search_text, anchor)
        diagnostics["memory_fusion"] = {
            "arms": {name.value: len(hits) for name, hits in arms.items()},
            "pool": len(pool.hits),
        }
        depth = max(self.cfg.fused_k, derived_k(self.cfg.memory_recall_k))
        return [
            Candidate(
                record_id=rid,
                kind=str(pool.hits[rid].payload.get("kind") or "memory"),
                text=str(pool.hits[rid].payload.get("text", "")),
                score=score,
                retrievers=sorted(name.value for name, ranks in pool.ranks.items() if rid in ranks),
                payload=_with_forms(pool, rid),
            )
            for rid, score in ranked[:depth]
        ]

    async def _entity_search(
        self,
        query: str,
        candidates: list[Candidate],
        visibility: VisibilitySpecification,
        diagnostics: dict[str, Any],
    ) -> list[Candidate]:
        plan = plan_memory_queries(query, candidates)
        if plan is None:
            return candidates
        detail: dict[str, Any] = {"subjects": list(plan.subjects), "topic": plan.topic}
        diagnostics["memory_entity_search"] = detail
        tasks: list[asyncio.Task[list[SearchHit]]] = []
        try:
            async with asyncio.timeout(self.cfg.memory_entity_search_timeout_ms / 1000):
                encoded = await self._encode(plan.topic)
                tasks = [
                    asyncio.create_task(
                        self._hybrid(
                            plan.topic,
                            visibility,
                            kind="memory",
                            document_ids=None,
                            encoded=encoded,
                            subject=subject,
                        )
                    )
                    for subject in plan.subjects
                ]
                extra = await asyncio.gather(*tasks)
        except (TimeoutError, DependencyUnavailable) as exc:
            detail["fallback"] = type(exc).__name__
            return candidates
        finally:
            for task in tasks:
                _discard(task)
        original = {c.record_id: c for c in candidates}
        base = [
            SearchHit(
                record_id=c.record_id,
                score=c.score,
                retriever=Retriever.FUSION,
                payload=c.payload,
            )
            for c in candidates
        ]
        # The original question gets twice the weight of each actor view. A topic view
        # supplements the original intent, including facts spoken by somebody else.
        fused = rrf_fuse([base, base, *extra], k=self.cfg.rrf_k)
        detail["new_candidates"] = sum(rid not in original for rid, *_ in fused)
        return [
            replace(original[rid], score=score)
            if rid in original
            else Candidate(
                record_id=rid,
                kind="memory",
                text=str(payload.get("text", "")),
                score=score,
                retrievers=["entity_topic"],
                payload=payload,
            )
            for rid, score, _, payload in fused
        ]

    @property
    def relevance_floor(self) -> float:
        """The floor of the space ``score_similarity`` reads (its encoder's)."""
        return self.indexer.spaces.primary.relevance_floor

    async def score_similarity(self, result: RetrievalResult) -> None:
        """Set each ranked memory, chunk and summary's dense similarity to the query
        (``Candidate.similarity``): the one absolute number a candidate has, since a fusion
        score only orders. One bounded read per collection, concurrently, in the space every
        query is searched in; a candidate the store has no vector for gets none."""
        vectors = result.query_vectors
        space = self.indexer.spaces.primary_space.name
        if vectors is None or space not in vectors.dense:
            return
        groups: dict[str, list[Candidate]] = {}
        for c in result.candidates:
            base = _COLLECTION_OF_KIND.get(c.kind)
            if base is not None:
                groups.setdefault(base, []).append(c)
        with span("retrieval.similarity"):
            found = await asyncio.gather(
                *(
                    self.store.similarity(
                        self.indexer.collection(base),
                        space,
                        vectors.dense[space],
                        [rid for c in group for rid in _forms_of(c)],
                    )
                    for base, group in groups.items()
                )
            )
        for group, scores in zip(groups.values(), found, strict=True):
            for c in group:
                # a statement is as close as its closest form (``memory_ranking.statements``):
                # the turn shown for it is longer than the reading the question matched
                known = [scores[rid] for rid in _forms_of(c) if rid in scores]
                c.similarity = max(known) if known else None

    async def _exact(
        self,
        ctx: MemoryExecutionContext,
        identifiers: Sequence[str],
        visibility: VisibilitySpecification,
    ) -> list[Candidate]:
        out: list[Candidate] = []
        chunk_ids = [i for i in identifiers if i.startswith("chk_")]
        if chunk_ids:
            async with self.uow_factory() as uow:
                chunks = await uow.documents.get_chunks(ctx.tenant_id, chunk_ids)
                for c in chunks:
                    keys = await uow.documents.visibility_keys(ctx.tenant_id, c.document_id)
                    if visibility.allows(c.tenant_id, keys):
                        out.append(
                            Candidate(
                                record_id=c.chunk_id,
                                kind="chunk",
                                text=c.text,
                                score=1.0,
                                retrievers=["exact"],
                                payload={
                                    "document_id": c.document_id,
                                    "page": c.page,
                                    "section_path": c.section_path,
                                    "node_id": c.node_id,
                                },
                            )
                        )
        summary_nodes = [i[4:] for i in identifiers if i.startswith("sum_")]
        if summary_nodes:
            async with self.uow_factory() as uow:
                summaries = await uow.documents.node_summaries(ctx.tenant_id, summary_nodes)
                nodes = await uow.documents.get_nodes(ctx.tenant_id, list(summaries))
                for n in nodes:
                    keys = await uow.documents.visibility_keys(ctx.tenant_id, n.document_id)
                    if visibility.allows(n.tenant_id, keys):
                        out.append(
                            Candidate(
                                record_id=f"sum_{n.node_id}",
                                kind="summary",
                                text=summaries[n.node_id],
                                score=1.0,
                                retrievers=["exact"],
                                payload={
                                    "document_id": n.document_id,
                                    "node_id": n.node_id,
                                    "page": n.page_start,
                                    "section_path": n.section_path,
                                },
                            )
                        )
        memory_ids = [i for i in identifiers if i.startswith("mem_")]
        if memory_ids:
            async with self.uow_factory() as uow:
                for m in await uow.memories.get_many(ctx.tenant_id, memory_ids):
                    keys = m.system_metadata.get("visibility_keys", [])
                    if visibility.allows(m.tenant_id, keys):
                        out.append(memory_candidate(m, retriever="exact", score=1.0))
        for prefix, lookup in self.exact_lookups.items():
            matching = [i for i in identifiers if i.startswith(prefix)]
            if matching:
                out.extend(await lookup(ctx, matching, visibility))
        return out

    async def _encode(
        self, query: str, *, known: dict[VectorName, list[float]] | None = None
    ) -> QueryVectors:
        """Encode the query once for every kind that will be searched.

        This used to live inside ``_hybrid``, which is called once per kind — so a query
        wanting both "memory" and "chunk" paid the same embedding forward pass twice. That
        pass is the dominant cost of a search: measured on this box, dense off is p50
        58.6 ms and dense on is p50 532.9 ms over an identical corpus, and the encoder alone
        is 178 ms mean. Hoisting it out is a pure refactor with no behavioural change.

        The query's script decides which dense spaces are encoded and searched: the English
        specialist only sees Latin-script text, so a Cyrillic or Thai question pays one
        encode, not two. The spaces it does need are encoded concurrently.
        """
        if self.cfg.retail_glossary:
            expanded = glossary.expand(query)
            # vectors cached for the text as asked are not the vectors of its expansion
            known = known if expanded == query else None
            query = expanded
        script = detect_script(query)
        late_encoder = self.indexer.late
        late_task = (
            asyncio.ensure_future(late_encoder.embed_query(query))
            if late_encoder is not None and self.cfg.dense
            else None
        )
        try:
            dense = (
                await self.indexer.spaces.embed_query(query, script=script, known=known)
                if self.cfg.dense
                else {}
            )
            late = await late_task if late_task is not None else None
        finally:
            if late_task is not None:
                _discard(late_task)
        sparse = self.indexer.sparse.encode_query(query) if self.cfg.bm25 else None
        return QueryVectors(dense=dense, sparse=sparse, script=script, late=late)

    async def _hybrid(
        self,
        query: str,
        visibility: VisibilitySpecification,
        *,
        kind: str,
        document_ids: Sequence[str] | None,
        encoded: QueryVectors | None = None,
        subject: str | None = None,
        observed: ObservedRange | None = None,
        at: PointInTime | None = None,
    ) -> list[SearchHit]:
        collection, flt = self._scope(kind, visibility, document_ids, observed, at, subject)
        vectors = encoded if encoded is not None else await self._encode(query)
        memory_depth = derived_k(self.cfg.memory_recall_k) if kind == "memory" else 0
        return await self.store.search_hybrid(
            collection,
            dense=vectors.dense,
            sparse=vectors.sparse,
            flt=flt,
            limit=max(self.cfg.fused_k, memory_depth),
            prefetch_limit=max(self.cfg.prefetch_k, memory_depth),
            rrf_k=self.cfg.hybrid_rrf_k,
            weights=self.cfg.hybrid_weights,
            late=vectors.late,
        )

    async def ensure_collections(self) -> None:
        """The collections this engine searches, once per index build: a fresh deployment
        answers "nothing yet" before anything was indexed, instead of failing on a missing
        collection (a search outside ``retrieve``, ``modules.context.standing``, too)."""
        if self.indexer.fingerprint not in self._ensured:
            await self.indexer.ensure_collections()
            self._ensured.add(self.indexer.fingerprint)

    def memory_scope(self, visibility: VisibilitySpecification) -> tuple[str, SearchFilter]:
        """The memories collection and the filter a current-memory search of ``visibility``
        applies (``modules.context.standing``)."""
        return self._scope("memory", visibility, None, None, None, None)

    def _scope(
        self,
        kind: str,
        visibility: VisibilitySpecification,
        document_ids: Sequence[str] | None,
        observed: ObservedRange | None,
        at: PointInTime | None,
        subject: str | None,
    ) -> tuple[str, SearchFilter]:
        """The collection a kind is searched in, and the filter the store applies first."""
        collection = self.indexer.collection(_COLLECTION_OF_KIND.get(kind, KNOWLEDGE))
        flt = visibility.search_filter(kind=kind)
        if observed is not None:
            flt = flt.model_copy(update={"within": {"observed_at": observed}})
        if kind == "memory":
            flt = point_in_time_filter(flt, at or PointInTime())
            if subject is not None:
                flt = flt.model_copy(update={"must": {**flt.must, "subject": subject}})
        elif kind in ("episode", "belief"):
            flt = flt.model_copy(update={"must": {**flt.must, "current": True}})
        if document_ids:
            flt = flt.model_copy(
                update={"must_any": {**flt.must_any, "document_id": list(document_ids)}}
            )
        return collection, flt


def _read_from(candidate: Candidate) -> tuple[str, ...]:
    """The messages a model's reading was read from, or () for anything else: a turn, a
    pattern's cut, a memory derived from memories, an exact lookup, a reading with any
    source that is not a message."""
    payload = candidate.payload
    refs = payload.get("source_refs") or []
    if (
        candidate.kind != "memory"
        or payload.get("provider") != "llm"
        or payload.get("category") in KEPT_AS_SAID
        or is_derived(candidate)
        or "exact" in candidate.retrievers
        or not refs
        or any(ref.get("source_type") != "message" or not ref.get("source_id") for ref in refs)
    ):
        return ()
    return tuple(str(ref["source_id"]) for ref in refs)


def _turns_held(candidates: Sequence[Candidate]) -> dict[str, Candidate]:
    """The turns kept as said among ``candidates``, by each message they keep."""
    return {
        str(ref["source_id"]): c
        for c in candidates
        if c.kind == "memory" and c.payload.get("category") in KEPT_AS_SAID
        for ref in c.payload.get("source_refs") or []
        if ref.get("source_type") == "message" and ref.get("source_id")
    }


def _turns_in_place(
    candidates: Sequence[Candidate], turns: Mapping[str, Candidate]
) -> tuple[list[Candidate], int]:
    """``candidates`` with each reading whose every message has a turn in ``turns`` replaced
    by those turns - each turn once, at the first place it or a reading it stands for stood -
    and how many readings went."""
    placed: dict[str, int] = {}
    out: list[Candidate] = []
    swapped = 0

    def put(turn: Candidate, reading: Candidate | None) -> None:
        """``turn`` at its first place: its own, or a reading's (and that reading's score);
        a reading it stands for is named among its ``duplicates``."""
        at = placed.get(turn.record_id)
        if at is None:
            placed[turn.record_id] = at = len(out)
            out.append(turn if reading is None else replace(turn, score=reading.score))
        if reading is not None:
            twins = [*(out[at].payload.get("duplicates") or ()), reading.record_id]
            out[at] = replace(out[at], payload={**out[at].payload, "duplicates": twins})

    for c in candidates:
        messages = _read_from(c)
        if messages and all(m in turns for m in messages):
            for m in messages:
                put(turns[m], c)
            swapped += 1
        elif c.kind == "memory" and c.payload.get("category") in KEPT_AS_SAID:
            put(c, None)
        else:
            out.append(c)
    return out, swapped


def _forms_of(candidate: Candidate) -> list[str]:
    """The record ids of a candidate's statement: its own, then its other forms."""
    if candidate.kind != "memory":
        return [candidate.record_id]
    return [candidate.record_id, *(candidate.payload.get("duplicates") or ())]


def _with_forms(pool: memory_ranking.ArmPool, rid: str) -> dict[str, Any]:
    """The hit's payload, naming the statement's other forms as its ``duplicates``
    (``memory_ranking.statements``), so an expansion that reaches one of them by id does not
    bring the statement back a second time (``in_hand``)."""
    payload = pool.hits[rid].payload
    others = [hit.record_id for hit in pool.forms.get(rid, ())[1:]]
    return {**payload, "duplicates": others} if others else payload


def _observed_within(candidate: Candidate, observed: ObservedRange) -> bool:
    raw = candidate.payload.get("observed_at")
    if not raw:
        return False
    when = datetime.fromisoformat(str(raw))
    start, end = observed
    return (start is None or when >= start) and (end is None or when <= end)


def by_standing(candidates: list[Candidate]) -> list[Candidate]:
    """Memories re-scored by their standing - confidence and reinforcement, which feedback and
    restatement move - within a bounded factor, and re-sorted (stable: ties keep the fused
    order). A memory's standing reorders near-ties; it never outweighs relevance."""
    for c in candidates:
        c.score *= standing_factor(c.payload.get("confidence"), c.payload.get("reinforcement"))
    return sorted(candidates, key=lambda c: -c.score)


def diverse_head(candidates: list[Candidate], *, limit: int, per_document: int) -> list[Candidate]:
    """O(n) soft document cap, stable within each tier, with no loss of result capacity.

    Diversity is for primary document discovery. Explicit identifiers and companions
    retain their positions; a single selected document bypasses this at the call site.
    """
    if per_document <= 0:
        return candidates[:limit]
    counts: dict[str, int] = {}
    preferred: list[Candidate] = []
    overflow: list[Candidate] = []
    for candidate in candidates:
        document = candidate.payload.get("document_id")
        if (
            candidate.kind != "chunk"
            or not document
            or candidate.expansion_edge
            or "exact" in candidate.retrievers
        ):
            preferred.append(candidate)
        elif counts.get(document, 0) < per_document:
            counts[document] = counts.get(document, 0) + 1
            preferred.append(candidate)
        else:
            overflow.append(candidate)
        if len(preferred) >= limit:
            return preferred
    return preferred + overflow[: limit - len(preferred)]


def _within_selection(
    candidates: list[Candidate], documents: frozenset[str], kinds: frozenset[str]
) -> list[Candidate]:
    """Apply the same source contract to every retrieval path in linear time.

    Summaries belong to documents. Relations accompany their selected source; a
    relation without source lineage is eligible only for an unrestricted source query.
    """
    unrestricted = {"chunk", "memory"} <= kinds
    out: list[Candidate] = []
    for candidate in candidates:
        payload = candidate.payload
        if documents and payload.get("document_id") not in documents:
            continue
        allowed = candidate.kind in kinds
        if candidate.kind == "summary":
            allowed = allowed or "chunk" in kinds
        elif candidate.kind == "fact":
            allowed = (
                allowed
                or unrestricted
                or ("chunk" in kinds and bool(payload.get("document_id")))
                or ("memory" in kinds and bool(payload.get("memory_id")))
            )
        if allowed:
            out.append(candidate)
    return out


def _cap_evidence(candidates: list[Candidate], limit: int) -> list[Candidate]:
    """Keep at most ``limit`` *ranked* evidence items (chunks/memories/episodes) after
    post-stages.
    Expansions, escalated companions, facts and summaries ride along uncounted: they are
    bounded by their own budgets and exist precisely to complete the ranked evidence."""
    out: list[Candidate] = []
    evidence = 0
    for c in candidates:
        if c.kind in ("chunk", "memory", "episode") and c.expansion_edge is None:
            if evidence >= limit:
                continue
            evidence += 1
        out.append(c)
    return out


def _discard(task: asyncio.Future[Any]) -> None:
    """Drop a task the request no longer needs: cancel it if it is still running, and if it
    already failed, take the exception so asyncio does not log it as never retrieved."""
    if not task.done():
        task.cancel()
    elif not task.cancelled():
        task.exception()


def _dedup_context(candidate: Candidate) -> tuple:
    """Equal words need equal attribution before memory evidence can be collapsed."""
    if candidate.kind != "memory":
        return (candidate.kind,)
    payload = candidate.payload
    refs = payload.get("source_refs") or []
    sources = tuple(
        sorted(
            (ref.get("source_type", ""), ref.get("source_id", ""))
            for ref in refs
            if ref.get("source_type") and ref.get("source_id")
        )
    )
    # Legacy/ephemeral hits without provenance cannot establish the same event.
    if not sources or len(sources) != len(refs):
        return (candidate.kind, candidate.record_id)
    subject = payload.get("subject")
    if not subject or (isinstance(subject, str) and subject.startswith(("thread:", "workspace:"))):
        # Native event/task extraction uses scope identifiers when no actor is parsed.
        # They do not name a different speaker from the same original observation.
        subject = payload.get("owner_principal")
        if not subject:
            return (candidate.kind, candidate.record_id)
    return (
        candidate.kind,
        subject,
        payload.get("owner_principal"),
        payload.get("observed_at"),
        sources,
    )


#: Subjects that name who spoke rather than what was spoken about.
_SPEAKER_SUBJECTS = ("user:", "agent:")


def _speaker(principal: object) -> object:
    """The person a principal speaks for: an agent bound to a user (``agent:<user>/<agent>``)
    relays that user's words, so it is ``user:<user>``; anything else is itself."""
    if isinstance(principal, str) and principal.startswith("agent:") and "/" in principal:
        return "user:" + principal.removeprefix("agent:").split("/", 1)[0]
    return principal


def _twin_context(context: tuple) -> tuple:
    """The provenance under which equal words are one statement: who said them (a topic
    subject counts as the writer, as a scope placeholder does in ``_dedup_context``; an agent
    bound to a user counts as that user), when, and from which source turns.

    A turn is kept verbatim beside what a rule read from it (``native.extract``), and a rule
    that parses the whole turn yields the same words twice: "The cage code is 8492" as a fact
    about the cage and as the turn its speaker said. Through an agent harness the turn names
    the user (``user:<u>``) and the fact's writer is the harness (``agent:<u>/<h>``); both are
    the user's words. Equal words from the same person, instant and source turns are one
    statement and take one slot. A different person still keeps equal words apart, and
    containment (``COLLAPSE_SUBSUMED``) still compares within the subject.
    """
    if len(context) != 5:  # not a memory with full provenance: its own context already
        return context
    kind, subject, owner, observed_at, sources = context
    if not (isinstance(subject, str) and subject.startswith(_SPEAKER_SUBJECTS)):
        subject = owner
    return (kind, _speaker(subject), _speaker(owner), observed_at, sources)


def _twin_key(candidate: Candidate) -> tuple | None:
    """The key ``_dedup`` collapses exact twins on, or None for what has no text."""
    digest = candidate.payload.get("text_hash") or (
        content_hash(candidate.text) if candidate.text else None
    )
    return (_twin_context(_dedup_context(candidate)), digest) if digest else None


def _carried_by_replaced(candidates: list[Candidate]) -> list[Candidate]:
    """A replacement the search found itself travels with the earlier value it replaced, as
    one found through it would: the relevance floor never drops it while the old value is
    served."""
    replaced = {
        str(c.payload["replaced_by"]): c.record_id
        for c in candidates
        if c.payload.get("earlier_value") and c.payload.get("replaced_by")
    }
    return [
        replace(c, expanded_from=replaced[c.record_id], expansion_edge="REPLACEMENT")
        if c.record_id in replaced and c.expanded_from is None
        else c
        for c in candidates
    ]


def _hopped(
    hits: Sequence[SearchHit], bridge: Candidate, candidates: list[Candidate]
) -> list[Candidate]:
    """The second hop's ``hits`` as candidates reached from ``bridge``, in the hits' order: a
    memory already in hand (not reached from elsewhere) is that candidate, marked as reached;
    any other a new one, unless a twin of it is in hand."""
    by_id = {c.record_id: c for c in candidates if c.kind == "memory"}
    held = in_hand(candidates)
    out: list[Candidate] = []
    for h in hits:
        mine = by_id.get(h.record_id)
        if mine is not None:
            if mine.expanded_from is None:
                out.append(
                    replace(mine, expanded_from=bridge.record_id, expansion_edge="SECOND_HOP")
                )
            continue
        if h.record_id in held:
            continue
        new = Candidate(
            record_id=h.record_id,
            kind="memory",
            text=str(h.payload.get("text", "")),
            score=bridge.score,
            retrievers=["second_hop"],
            payload=h.payload,
        )
        if not_in_hand([new], [*candidates, *out]):
            out.append(replace(new, expanded_from=bridge.record_id, expansion_edge="SECOND_HOP"))
    return out


#: Reads ``_follow_replacements`` makes at most per request (one per link of a chain), and the
#: replacements it adds at most per read.
REPLACEMENT_HOPS = 2
REPLACEMENTS_MAX = 4


#: The second hop (``RetrievalEngine._second_hop``): on, how many of the best memories are
#: read for a bridge, how many hits one keyword search returns, and how many join.
SECOND_HOP = True
SECOND_HOP_BRIDGES = 5
SECOND_HOP_K = 8
SECOND_HOP_ADDED = 2


def _said_at(candidate: Candidate) -> str:
    return str(candidate.payload.get("observed_at") or "")


#: For a question about now, the newest of a user's current statements of one slot - the
#: same speaker, subject and predicate, a different value - is the answer, and the older ones
#: are earlier values (lever 3 of ADR 0041). Replacement at write time (ADR 0038) decides most
#: of these; this is the read-time rule for a slot the writes did not tie.
LATEST_PER_SLOT = True
#: Predicates that name no slot: what a turn, a task or an event rule writes.
_NO_SLOT_PREDICATES = frozenset({"said", "task", "event", "instruction", "decided"})
#: Subjects that name no thing: deictics and pronouns the fact rule can take for one.
_NO_SLOT_SUBJECTS = frozenset(
    {
        "it",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "he",
        "she",
        "they",
        "we",
        "i",
        "you",
        "one",
        "everything",
        "something",
        "anything",
        "nothing",
        "someone",
        "everyone",
        "what",
        "which",
        "who",
    }
)


def _slot(candidate: Candidate) -> tuple | None:
    payload = candidate.payload
    if candidate.kind != "memory" or payload.get("earlier_value") or payload.get("derived"):
        return None
    subject = " ".join(str(payload.get("subject") or "").lower().split())
    predicate = str(payload.get("predicate") or "").lower()
    owner = payload.get("owner_principal")
    if (
        not subject
        or not predicate
        or not owner
        or not payload.get("object")
        or not payload.get("observed_at")
        or predicate in _NO_SLOT_PREDICATES
        or subject in _NO_SLOT_SUBJECTS
        or ":" in subject
        or subject.startswith(("thr_", "run_"))
    ):
        return None
    return (_speaker(owner), subject, predicate)


def latest_per_slot(candidates: Sequence[Candidate]) -> list[Candidate]:
    """``candidates`` with every current memory of a slot that a newer one in hand holds a
    different value for marked an earlier value, replaced by the newest
    (``LATEST_PER_SLOT``). Nothing else changes: order, and every other memory, as given."""
    newest: dict[tuple, Candidate] = {}
    for c in candidates:
        key = _slot(c)
        if key is not None and (
            key not in newest
            or str(c.payload["observed_at"]) > str(newest[key].payload["observed_at"])
        ):
            newest[key] = c
    out: list[Candidate] = []
    for c in candidates:
        key = _slot(c)
        latest = newest.get(key) if key is not None else None
        if (
            latest is not None
            and latest is not c
            and str(c.payload["observed_at"]) < str(latest.payload["observed_at"])
            and _normalised(str(c.payload.get("object")))
            != _normalised(str(latest.payload.get("object")))
        ):
            out.append(
                replace(
                    c,
                    payload={
                        **c.payload,
                        "earlier_value": True,
                        "replaced_by": latest.record_id,
                        "replaced_in_slot": True,
                    },
                )
            )
        else:
            out.append(c)
    return out


def restated_rules_first(candidates: Sequence[Candidate]) -> list[Candidate]:
    """``candidates`` with every current rule that a newer rule in hand restates with new
    values ("... prefixed with WO-E3" by "... prefixed with WO-K3") marked an earlier value of
    it, as a restated preference or fact is. Order kept. Read on the request path, so only
    statements that say exactly the same thing values aside (``standing.frame_of``) are
    compared, and only those are read for a rule (``standing.restated``)."""
    from memory_service.modules.context.standing import frame_of, is_rule, restated

    groups: dict[frozenset[str], list[Candidate]] = {}
    for c in candidates:
        if (
            c.kind == "memory"
            and not c.payload.get("earlier_value")
            and is_rule(
                {
                    "category": c.payload.get("category"),
                    "statement_kind": c.payload.get("statement_kind"),
                    "standing_instruction": c.payload.get("standing_instruction"),
                }
            )
        ):
            key = frame_of(c.text)
            if key:
                groups.setdefault(key, []).append(c)
    gone: set[str] = set()
    for same in groups.values():
        if len(same) > 1:
            gone |= restated((c.record_id, c.text, c.payload.get("observed_at")) for c in same)
    if not gone:
        return list(candidates)
    return [
        replace(c, payload={**c.payload, "earlier_value": True, "replaced_in_slot": True})
        if c.record_id in gone
        else c
        for c in candidates
    ]


def current_first(candidates: Sequence[Candidate]) -> list[Candidate]:
    """``candidates`` with every earlier value (``payload["earlier_value"]``: a later
    statement of the same user replaced it, ADR 0038) moved behind the current ones, each
    group in its own order."""
    earlier = [c for c in candidates if c.payload.get("earlier_value")]
    if not earlier:
        return list(candidates)
    return [c for c in candidates if not c.payload.get("earlier_value")] + earlier


def in_hand(candidates: Sequence[Candidate]) -> set[str]:
    """The record ids ``candidates`` already carry: their own, and every twin ranking
    collapsed into them (``_dedup`` records those as ``duplicates``). An expansion that adds
    records by id reads this, or a collapsed twin comes back as a second copy."""
    return {c.record_id for c in candidates} | {
        twin for c in candidates for twin in c.payload.get("duplicates") or ()
    }


def not_in_hand(added: Sequence[Candidate], present: Sequence[Candidate]) -> list[Candidate]:
    """``added`` without what ``present`` already says: an expansion (graph evidence, a
    derived memory's sources) can reach a statement's other copy - the fact when ranking
    kept the turn - and it would take a second slot. One pass over keys already computed,
    instead of re-ranking the whole list."""
    held = {key for c in present if (key := _twin_key(c)) is not None}
    out: list[Candidate] = []
    for candidate in added:
        key = _twin_key(candidate)
        if key is not None and key in held:
            continue
        if key is not None:
            held.add(key)
        out.append(candidate)
    return out


def _dedup(candidates: Sequence[Candidate]) -> list[Candidate]:
    """Collapse representations of the same evidence, preserving speaker and event.

    Other text collapses within its representation kind. Memories compare within a provenance
    group: equal words from different people, dates or source turns remain distinct.
    Normalization is linear in input text; containment costs O(sum(group_size**2)),
    bounded by the retrieval pool, rather than comparing every memory with every other.
    """
    out: list[Candidate] = []
    aliases: dict[tuple[str, str], Candidate] = {}
    by_hash: dict[tuple, Candidate] = {}
    groups: dict[tuple, list[tuple[str, Candidate]]] = {}
    with stage_seconds.labels("retrieval.dedup").time():
        for candidate in candidates:
            identity = (candidate.kind, candidate.record_id)
            twin = aliases.get(identity)
            context = _dedup_context(candidate)
            digest = candidate.payload.get("text_hash") or (
                content_hash(candidate.text) if candidate.text else None
            )
            hash_key = (_twin_context(context), digest)
            if twin is None and digest:
                twin = by_hash.get(hash_key)
            norm = _normalised(candidate.text) if COLLAPSE_SUBSUMED else ""
            if twin is None and COLLAPSE_SUBSUMED:
                twin = _subsumed_by(norm, candidate.record_id, groups.get(context, ()))
            if twin is None:
                twin = candidate
                out.append(candidate)
                groups.setdefault(context, []).append((norm, candidate))
            else:
                if twin.record_id != candidate.record_id and identity not in aliases:
                    twin.payload.setdefault("duplicates", []).append(candidate.record_id)
                twin.score = max(twin.score, candidate.score)
                twin.retrievers = sorted(set(twin.retrievers) | set(candidate.retrievers))
            aliases[identity] = twin
            if digest:
                by_hash[hash_key] = twin
    return out


#: Collapse a candidate whose text is wholly contained in one already kept. Enabled in the
#: shipped baseline; changes must be evaluated against that baseline.
#:
#: Identical-text dedup above collapses exact twins. It cannot see the shape this service
#: actually produces: since a turn is kept verbatim as well as extracted, one sentence yields
#: BOTH "Melanie prefers tea" and the turn "I prefer tea, and my name is Amit..." - different
#: text, different hash, two slots, one fact. A hundred-memory bundle can therefore carry
#: closer to fifty distinct things, and the distractor ratio behind every position argument is
#: twice as bad as the slot count suggests.
#:
#: That is not what the lost-in-the-middle work models - it assumes N distinct documents with
#: one gold among them - so the remedy is not a better position, it is fewer copies of the
#: same evidence competing for the positions there are.
#: Collapse a candidate that another already contains. Multi-hop needs evidence from two or
#: more DIFFERENT turns, and a relevance-only top-10 can be ten phrasings of one of them - on
#: the full set only 51.2% of multi_hop gold evidence reaches the head against 71.4% for
#: temporal. Dropping a subsumed candidate frees a slot for the hop that is missing.
COLLAPSE_SUBSUMED = True

#: Below this, containment is coincidence rather than subsumption ("tea" inside anything).
SUBSUMPTION_MIN_CHARS = 25


def _subsumed_by(
    text: str, record_id: str, kept: Sequence[tuple[str, Candidate]]
) -> Candidate | None:
    """An already-kept candidate whose text contains this one's, or None.

    Containment only, not similarity: the longer text carries everything the shorter one says,
    so dropping the shorter loses no information from the bundle. The reverse - a kept short
    fact and a longer arrival that subsumes it - is deliberately left alone, because replacing
    an accepted candidate would reorder a ranking the caller is entitled to.

    Takes ``text`` already normalised, and ``kept`` as ``(normalised body, candidate)`` pairs,
    because the caller is walking the same kept list for every candidate and normalising a
    body once per comparison rather than once per body is the whole cost of this scan.
    """
    if len(text) < SUBSUMPTION_MIN_CHARS:
        return None
    for body, other in kept:
        if other.record_id == record_id:
            continue
        if len(body) > len(text) and text in body:
            return other
    return None


def _normalised(text: str) -> str:
    return " ".join((text or "").lower().split())
