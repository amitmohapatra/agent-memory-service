"""Unit tests: native graph enrichment, in-memory store traversal (bounded, temporal,
visibility-filtered) and the retrieval stage's candidate mapping."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from memory_service.adapters.graph.memory_store import MemoryGraphStore
from memory_service.config.constants import MemoryIntelligenceSettings
from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.documents import Chunk, DocumentNode, DocumentVersion
from memory_service.domain.enums import ObservationKind, Representation
from memory_service.domain.evidence import EvidenceRef
from memory_service.domain.ids import content_hash
from memory_service.domain.observation import Observation
from memory_service.modules.graph.native import NativeGraphEnrichment, entity_id_for
from memory_service.modules.graph.retrieval import fact_candidate
from memory_service.modules.graph.service import query_terms
from memory_service.modules.ingestion.context_graph import canonical_entity
from memory_service.modules.memory.native import NativeMemoryIntelligence
from memory_service.modules.memory.pipeline import build_memory, keys_for, scope_for
from memory_service.ports.intelligence import Entity, Relation

pytestmark = pytest.mark.unit

CTX = MemoryExecutionContext(tenant_id="acme", user_id="u1", workspace_id="ws1", thread_id="thr_1")
#: Outside a thread, where the turn is also kept verbatim (inside one the archive already
#: holds every message, so _verbatim declines).
CTX_LOOSE = MemoryExecutionContext(tenant_id="acme", user_id="u1", workspace_id="ws1")
NOW = datetime(2026, 9, 15, tzinfo=UTC)


async def _memory(text: str, ctx=CTX):
    native = NativeMemoryIntelligence(MemoryIntelligenceSettings())
    obs = Observation(
        tenant_id=ctx.tenant_id,
        kind=ObservationKind.MESSAGE,
        content=text,
        content_hash=content_hash(text),
        user_id=ctx.user_id,
        thread_id=ctx.thread_id,
        workspace_id=ctx.workspace_id,
        principal_id=ctx.principal_id,
        message_id="msg_1",
        occurred_at=NOW,
    )
    # the rules' reading, else the turn as said (a person's message keeps only that, ADR 0055)
    made = await native.extract(obs, ctx) or await native.said(obs, ctx)
    cand = await native.classify(made[0], ctx)
    mem = build_memory(cand, ctx, now=NOW)
    mem.system_metadata["visibility_keys"] = keys_for(scope_for(cand, ctx), mem.visibility, ctx)
    return mem


async def test_memory_enrichment_yields_typed_fact_and_mentions() -> None:
    mem = await _memory("I work at ACME Corp.")
    entities, relations = await NativeGraphEnrichment().enrich_memory(mem, CTX)
    names = {e.canonical_name: e for e in entities}
    assert "user:u1" in names and "acme corp" in names
    assert names["user:u1"].entity_type == "USER" and names["acme corp"].entity_type == "ORG"
    fact = next(r for r in relations if r.predicate == "works_at")
    assert fact.subject_id == names["user:u1"].entity_id
    assert fact.object_id == names["acme corp"].entity_id
    assert fact.memory_id == mem.memory_id
    # the triple and its date, not the turn: the memories section of a bundle already
    # carries that turn verbatim, and a fact that repeats it spends ~60 tokens saying so
    assert fact.fact_text == "2026-09-15 u1 works at acme corp"
    assert fact.visibility_keys == mem.system_metadata["visibility_keys"]
    assert fact.evidence[0].message_id == "msg_1"
    # deterministic ids: re-enrichment produces the same ids (upsert, not duplicate)
    again_entities, again_relations = await NativeGraphEnrichment().enrich_memory(mem, CTX)
    assert {e.entity_id for e in again_entities} == {e.entity_id for e in entities}
    assert {r.relation_id for r in again_relations} == {r.relation_id for r in relations}
    assert names["acme corp"].entity_id == entity_id_for("acme", mem.scope.key(), "acme corp")


async def test_principal_entities_answer_to_their_bare_name() -> None:
    mem = await _memory("I work at ACME Corp.")
    entities, _ = await NativeGraphEnrichment().enrich_memory(mem, CTX)
    principal = next(e for e in entities if e.canonical_name == "user:u1")
    # a question says "u1", never "user:u1", and find_entities matches canonical forms
    # against canonical_name and aliases; without this the node every fact about the
    # principal hangs off is unreachable from any query
    assert principal.aliases == ["u1"]
    assert all(a == canonical_entity(a) for e in entities for a in e.aliases)


async def test_a_forwarded_transcript_header_mints_no_entities() -> None:
    mem = await _memory(
        "[1:56 pm on 8 May, 2023] Melanie: We went camping near Whistler.", CTX_LOOSE
    )
    # the header is stored with the turn - it is what was submitted - but it is not content
    assert mem.content.startswith("[1:56 pm on 8 May, 2023] Melanie:")
    entities, relations = await NativeGraphEnrichment().enrich_memory(mem, CTX_LOOSE)
    names = {e.canonical_name for e in entities}
    assert "whistler" in names
    # "Melanie" is the speaker, not a thing the turn talks about. As a THING entity she
    # resolved from a question naming her, in preference to her own principal node.
    assert "melanie" not in names and not any("2023" in n for n in names)
    mentions = next(r for r in relations if r.predicate == "mentions")
    assert mentions.fact_text == "2026-09-15 u1 mentions Whistler"


def _doc_fixture():
    version = DocumentVersion(document_id="doc_1", tenant_id="acme", parser="builtin")
    definition = DocumentNode(
        document_id="doc_1",
        document_version_id=version.document_version_id,
        tenant_id="acme",
        representation=Representation.PARAGRAPH,
        ordinal=0,
        depth=1,
        text="**Adjusted EBITDA** means earnings before interest, taxes, depreciation and amortisation.",
        page_start=1,
        page_end=1,
    )
    chunk_a = Chunk(
        node_id="nod_a",
        document_id="doc_1",
        document_version_id=version.document_version_id,
        tenant_id="acme",
        ordinal=0,
        text="Adjusted EBITDA increased to EUR 98 million. The increase reflects the Restructuring Programme savings.",
        text_hash="h1",
        contextual_text="x",
        page=11,
        entities=["Adjusted EBITDA", "Restructuring Programme"],
    )
    chunk_b = Chunk(
        node_id="nod_b",
        document_id="doc_1",
        document_version_id=version.document_version_id,
        tenant_id="acme",
        ordinal=1,
        text="The Restructuring Programme reduced headcount by 12%. Annualised savings are EUR 19 million.",
        text_hash="h2",
        contextual_text="y",
        page=14,
        entities=["Restructuring Programme"],
    )
    return version, [definition], [chunk_a, chunk_b]


async def test_document_enrichment_definitions_mentions_cooccurrence() -> None:
    version, nodes, chunks = _doc_fixture()
    entities, relations = await NativeGraphEnrichment().enrich_document(
        version,
        nodes,
        chunks,
        CTX,
        visibility_keys=["thread:acme/thr_1"],
        document_title="ACME FY26",
        scope_key="t=acme/l=THREAD/thread=thr_1",
    )
    names = {e.canonical_name: e for e in entities}
    assert {"adjusted ebitda", "restructuring programme", "doc:doc_1"} <= set(names)
    assert names["doc:doc_1"].entity_type == "DOCUMENT" and names["doc:doc_1"].name == "ACME FY26"
    preds = {
        (names_by_id := {e.entity_id: e.canonical_name for e in entities})[r.subject_id]: r
        for r in relations
        if r.predicate == "defined_in"
    }
    assert "adjusted ebitda" in preds and preds["adjusted ebitda"].evidence[0].page == 1
    co = next(r for r in relations if r.predicate == "co_occurs_with")
    assert {names_by_id[co.subject_id], names_by_id[co.object_id]} == {
        "adjusted ebitda",
        "restructuring programme",
    }
    assert co.evidence[0].chunk_id == chunks[0].chunk_id and co.evidence[0].page == 11
    mentioned = {names_by_id[r.subject_id]: r for r in relations if r.predicate == "mentioned_in"}
    assert mentioned["adjusted ebitda"].attributes["pages"] == [11]
    assert mentioned["restructuring programme"].attributes["pages"] == [11, 14]
    assert all(r.visibility_keys == ["thread:acme/thr_1"] for r in relations)
    # the factual layer: typed metric values with period/currency, and causes
    values = {
        (names_by_id[r.subject_id], names_by_id[r.object_id]): r
        for r in relations
        if r.predicate == "has_value"
    }
    ebitda = values[("adjusted ebitda", "eur 98 million")]
    assert ebitda.attributes["currency"] == "EUR" and ebitda.attributes["amount"] == 98_000_000
    assert ebitda.attributes["period"] == "FY26" and ebitda.evidence[0].page == 11
    assert names["eur 98 million"].entity_type == "MONEY"
    assert ("annualised savings", "eur 19 million") in values
    driven = next(r for r in relations if r.predicate == "driven_by")
    assert names_by_id[driven.subject_id] == "adjusted ebitda"
    assert names_by_id[driven.object_id] == "restructuring programme"
    reduced = next(r for r in relations if r.predicate == "reduced")
    assert names_by_id[reduced.subject_id] == "restructuring programme"
    assert names_by_id[reduced.object_id] == "headcount" and reduced.attributes["by"] == "12%"
    assert names["restructuring programme"].entity_type == "EVENT"
    assert names["adjusted ebitda"].entity_type == "METRIC"


async def test_memory_store_traversal_bounds_visibility_and_time() -> None:
    store = MemoryGraphStore()
    keys = ["user:acme/u1"]

    def ent(name: str) -> Entity:
        return Entity(
            entity_id=f"ent_{name}",
            tenant_id="acme",
            name=name,
            canonical_name=name,
            visibility_keys=keys,
        )

    def rel(
        s: str, p: str, o: str, *, keys_=None, valid_from=None, valid_to=None, status="CURRENT"
    ) -> Relation:
        return Relation(
            relation_id=f"rel_{s}_{p}_{o}",
            tenant_id="acme",
            subject_id=f"ent_{s}",
            predicate=p,
            object_id=f"ent_{o}",
            visibility_keys=keys_ or keys,
            valid_from=valid_from,
            valid_to=valid_to,
            observed_at=NOW,
            status=status,
            evidence=[EvidenceRef(source_type="memory", source_id="mem_1", observed_at=NOW)],
            fact_text=f"{s} {p} {o}",
        )

    await store.upsert_entities([ent(n) for n in "abcd"] + [ent("secret")])
    await store.upsert_relations(
        [
            rel("a", "knows", "b"),
            rel("b", "knows", "c"),
            rel("c", "knows", "d"),
            rel("a", "hides", "secret", keys_=["user:acme/u2"]),
            rel(
                "a",
                "lived_in",
                "b",
                valid_from=NOW - timedelta(days=400),
                valid_to=NOW - timedelta(days=100),
                status="SUPERSEDED",
            ),
        ]
    )
    one = await store.neighborhood("acme", ["ent_a"], scope_keys=keys, hops=1)
    assert {r.relation_id for r in one.relations} == {"rel_a_knows_b"}
    two = await store.neighborhood("acme", ["ent_a"], scope_keys=keys, hops=2)
    assert {r.relation_id for r in two.relations} == {"rel_a_knows_b", "rel_b_knows_c"}
    assert "ent_secret" not in {e.entity_id for e in two.entities}
    # bounded: max_visited caps the frontier
    capped = await store.neighborhood("acme", ["ent_a"], scope_keys=keys, hops=3, max_visited=2)
    assert capped.visited <= 2
    # temporal view: as_of inside the superseded interval sees the old fact, not the current one
    past = await store.neighborhood(
        "acme", ["ent_a"], scope_keys=keys, hops=1, as_of=NOW - timedelta(days=200)
    )
    assert {r.relation_id for r in past.relations} == {"rel_a_knows_b", "rel_a_lived_in_b"}
    # a reader without the keys sees nothing at all
    assert (
        await store.neighborhood("acme", ["ent_a"], scope_keys=["user:acme/u9"], hops=2)
    ).relations == []
    assert (await store.neighborhood("globex", ["ent_a"], scope_keys=keys, hops=2)).relations == []
    # upsert is idempotent and merges audiences
    await store.upsert_entities([ent("a").model_copy(update={"visibility_keys": ["ws:acme/ws1"]})])
    assert set(store.entities["ent_a"].visibility_keys) == {"user:acme/u1", "ws:acme/ws1"}
    assert store.entities["ent_a"].mention_count == 2
    assert await store.supersede_for_memories("acme", ["nope"], at=NOW) == set()


def test_query_terms_and_fact_candidate() -> None:
    terms = query_terms("Why did Adjusted EBITDA increase despite lower revenue?")
    assert "adjusted ebitda" in terms and "ebitda" in terms and "why" not in terms
    r = Relation(
        relation_id="rel_x",
        tenant_id="acme",
        subject_id="e1",
        predicate="works_at",
        object_id="e2",
        observed_at=NOW,
        evidence=[
            EvidenceRef(
                source_type="document_chunk",
                source_id="chk_1",
                chunk_id="chk_1",
                page=3,
                document_id="doc_1",
                observed_at=NOW,
            )
        ],
        fact_text="",
    )
    c = fact_candidate(r, {"e1": "Amit", "e2": "ACME"})
    assert c.kind == "fact" and c.text == "Amit works at ACME" and c.retrievers == ["graph"]
    assert c.payload["chunk_id"] == "chk_1" and c.payload["page"] == 3
    assert c.representation is Representation.RELATION


async def test_the_restatements_relations_link_the_turn_in_the_graph() -> None:
    ctx = MemoryExecutionContext(tenant_id="acme", user_id="caroline", workspace_id="ws1")
    mem = await _memory("Yes, we went with the kids, they loved it.", ctx)
    mem.system_metadata["restatement_relations"] = [
        ["Caroline", "went_camping_at", "the lake"],
        ["Caroline", "went_with", "the kids"],
        ["bad"],
    ]
    entities, relations = await NativeGraphEnrichment().enrich_memory(mem, ctx)
    names = {e.entity_id: e.canonical_name for e in entities}
    camping = next(r for r in relations if r.predicate == "went_camping_at")
    # the speaker the model named is the speaker's own node, not a THING called "caroline"
    assert names[camping.subject_id] == "user:caroline" and "caroline" not in names.values()
    assert names[camping.object_id] == "the lake" and camping.memory_id == mem.memory_id
    assert camping.confidence <= 0.6 and camping.attributes["extraction"] == "llm"
    assert any(r.predicate == "went_with" for r in relations)
    # the turn is reachable from what it is about, like any other entity it names
    assert any(r.predicate == "mentions" and names[r.object_id] == "the lake" for r in relations)
