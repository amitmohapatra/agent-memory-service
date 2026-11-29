"""ObservationPipeline: observation -> extract -> classify -> consolidate -> persist -> index.

Runs inside the ``memory.process_observation`` job. Everything the pipeline writes for one
observation is committed in a single unit of work together with the ``memory.index`` outbox
job, so a crash between steps leaves either nothing or a complete, indexable state (and the
job is retried from the durable observation either way).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from memory_service.config.constants import MemoryIntelligenceSettings
from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.enums import (
    ORIGIN,
    AdmissionVerdict,
    DedupDecision,
    Lifetime,
    MemoryType,
    MessageOrigin,
    ObservationKind,
    ScopeLevel,
    TemporalStatus,
    Visibility,
)
from memory_service.domain.fiscal import FiscalCalendar
from memory_service.domain.memory import (
    LASTING_TYPES,
    SELF_ANYWHERE,
    VERBATIM_TURN,
    AdmissionDecision,
    CanonicalMemory,
    Scope,
    TemporalState,
    lasting,
    unverified_representation,
)
from memory_service.domain.observation import AGENT_ROLES, Observation
from memory_service.modules.authz.visibility import readable_by
from memory_service.modules.jobs.names import TASK_MEMORY_INDEX, TASK_PROCESS_OBSERVATION
from memory_service.modules.llm.assist import LLMAssist
from memory_service.modules.llm.policy import identity_of
from memory_service.modules.memory.admission import AdmissionGate
from memory_service.modules.memory.consolidation import CONSOLIDATION_USE, schedule_for
from memory_service.modules.memory.ephemeral import EphemeralMemory
from memory_service.modules.memory.gapfill import (
    POOL,
    RECENT_TURNS,
    SOURCE_FACT,
    GapFill,
    Turn,
    persons_message,
    worth_asking,
)
from memory_service.modules.memory.gapfill import TYPES as GAP_TYPES
from memory_service.modules.memory.gapfill import candidate as gap_candidate
from memory_service.modules.memory.native import (
    follows_user,
    normalized_hash,
    said_by_user,
    split_sentences,
)
from memory_service.modules.memory.referred import referred_turn
from memory_service.modules.memory.replacement import CrossConversationReplacement
from memory_service.modules.memory.restatement import restate
from memory_service.modules.memory.revisions import bump_memory_revisions
from memory_service.modules.memory.subjects import SubjectMatcher
from memory_service.modules.memory.temporal import dated_mentions
from memory_service.observability.logging import get_logger
from memory_service.observability.metrics import (
    memory_decisions_total,
    memory_replacement_skipped_total,
    memory_replacements_total,
    memory_unread_total,
    stage_seconds,
)
from memory_service.observability.tracing import span
from memory_service.ports.intelligence import (
    ConsolidationOutcome,
    MemoryCandidate,
    MemoryIntelligenceProvider,
)
from memory_service.ports.tasks import JobSpec, Queue
from memory_service.ports.uow import UnitOfWork, UnitOfWorkFactory

log = get_logger(__name__)


SHORT_TERM_TTL = timedelta(days=7)

#: Observations whose statements are compared with the user's earlier ones (ADR 0038): a
#: message, and an event recorded for the user (ADR 0043). A decision, feedback, a file or an
#: import is not.
_REPLACING_KINDS = frozenset({ObservationKind.MESSAGE, ObservationKind.EVENT})


def context_from_observation(o: Observation) -> MemoryExecutionContext:
    return MemoryExecutionContext(
        tenant_id=o.tenant_id,
        workspace_id=o.workspace_id,
        user_id=o.user_id,
        thread_id=o.thread_id,
        session_id=o.session_id,
        turn_id=o.turn_id,
        work_id=o.work_id,
        task_id=o.task_id,
        agent_id=o.agent_id,
        agent_group_id=o.agent_group_id,
        agent_run_id=o.agent_run_id,
        parent_agent_run_id=o.parent_agent_run_id,
        trace_id=o.trace_id or "",
    )


def scope_for(candidate: MemoryCandidate, ctx: MemoryExecutionContext) -> Scope:
    """Anchor: where the memory belongs (distinct from who may read it)."""
    vis = candidate.visibility or Visibility.PRIVATE
    mt = candidate.memory_type
    if mt in (MemoryType.AGENT, MemoryType.TOOL, MemoryType.WORKING) and ctx.agent_id:
        level = ScopeLevel.AGENT
    elif mt in (MemoryType.USER, MemoryType.PREFERENCE) and ctx.user_id:
        level = ScopeLevel.USER
    elif vis is Visibility.AGENT_GROUP and ctx.agent_group_id:
        level = ScopeLevel.AGENT_GROUP
    elif vis is Visibility.THREAD and ctx.thread_id:
        level = ScopeLevel.THREAD
    elif vis is Visibility.WORKSPACE and ctx.workspace_id:
        level = ScopeLevel.WORKSPACE
    elif vis is Visibility.TENANT:
        level = ScopeLevel.TENANT
    elif ctx.agent_id and vis is Visibility.PRIVATE:
        level = ScopeLevel.AGENT
    elif ctx.thread_id:
        level = ScopeLevel.THREAD
    elif ctx.user_id:
        level = ScopeLevel.USER
    else:
        level = ScopeLevel.TENANT
    return Scope(
        level=level,
        tenant_id=ctx.tenant_id,
        workspace_id=ctx.workspace_id,
        user_id=ctx.user_id if level in (ScopeLevel.USER, ScopeLevel.AGENT) else None,
        thread_id=ctx.thread_id if level in (ScopeLevel.THREAD, ScopeLevel.AGENT) else None,
        agent_id=ctx.agent_id if level is ScopeLevel.AGENT else None,
        agent_group_id=ctx.agent_group_id if level is ScopeLevel.AGENT_GROUP else None,
    )


def _dedup_scopes(candidate: MemoryCandidate, ctx: MemoryExecutionContext) -> list[Scope]:
    """Where a candidate's duplicates can be: its own anchor, and for a statement whose
    audience is the user (``Visibility.USER``) anchored in a conversation, the user's anchor
    too - "Thai food is my favourite" (a fact, in the conversation) restates "My favourite
    cuisine is Thai" (a preference, the user's) to the same audience."""
    scope = scope_for(candidate, ctx)
    if (
        candidate.visibility is not Visibility.USER
        or scope.level is ScopeLevel.USER
        or not ctx.user_id
    ):
        return [scope]
    mine = scope_for(candidate.model_copy(update={"memory_type": MemoryType.USER}), ctx)
    return [scope, mine]


def keys_for(scope: Scope, visibility: Visibility, ctx: MemoryExecutionContext) -> list[str]:
    """Audience keys for a memory, from this write's execution context.

    The owner-key rule lives in ``readable_by`` rather than here. It used to be applied at
    this layer, which meant the security property test - which builds its objects with
    ``visibility_keys`` - was asserting over a key shape no stored row ever had.
    """
    return readable_by(
        ctx.tenant_id,
        visibility,
        owner_principal=ctx.principal_id,
        scope=scope,
        user_id=ctx.user_id,
        thread_id=ctx.thread_id,
        agent_group_id=ctx.agent_group_id,
        agent_run_id=ctx.agent_run_id,
        parent_agent_run_id=ctx.parent_agent_run_id,
    )


#: Evidence that only says "an agent said this". Everything else describes the world: a user
#: message, a file, a tool result, an import.
_ECHO_SOURCES = frozenset({"agent_result"})


def _is_echo(candidate: MemoryCandidate) -> bool:
    """True when nothing behind this candidate is independent of the agent's own output."""
    evidence = candidate.evidence
    return bool(evidence) and all(ev.source_type in _ECHO_SOURCES for ev in evidence)


def statement_metadata(candidate: MemoryCandidate) -> dict[str, str]:
    """What the statement labeller said about a candidate, as stored with its memory (read
    back by ``domain.memory.statement_kind_of``)."""
    out: dict[str, str] = {}
    if candidate.statement_kind is not None:
        out["statement_kind"] = candidate.statement_kind.value
    if candidate.rule_trigger:
        out["rule_trigger"] = candidate.rule_trigger
    if candidate.rule_exception:
        out["rule_exception"] = candidate.rule_exception
    if candidate.standing_instruction:
        out["standing_instruction"] = "yes"
    return out


def build_memory(
    candidate: MemoryCandidate,
    ctx: MemoryExecutionContext,
    *,
    now: datetime,
    fiscal: FiscalCalendar | None = None,
) -> CanonicalMemory:
    scope = scope_for(candidate, ctx)
    vis = candidate.visibility or Visibility.PRIVATE
    expires = now + SHORT_TERM_TTL if candidate.lifetime is Lifetime.SHORT_TERM else None
    if candidate.valid_to and (expires is None or candidate.valid_to < expires):
        expires = candidate.valid_to
    observed_at = (
        candidate.evidence[0].observed_at
        if candidate.evidence and candidate.evidence[0].observed_at
        else now
    )
    # "last Tuesday" resolved against the day it was said, once, here - the renderer and
    # the reader get the date beside the phrase instead of doing the arithmetic themselves
    dated = dated_mentions(candidate.content, base=observed_at, fiscal=fiscal)
    return CanonicalMemory(
        tenant_id=ctx.tenant_id,
        scope=scope,
        visibility=vis,
        owner_principal=ctx.principal_id,
        lifetime=candidate.lifetime,
        memory_type=candidate.memory_type,
        custom_type=candidate.custom_type,
        content=candidate.content,
        normalized_hash=normalized_hash(candidate.content),
        subject=candidate.subject,
        predicate=candidate.predicate,
        object=candidate.object,
        temporal=TemporalState(
            valid_from=candidate.valid_from,
            valid_to=candidate.valid_to,
            observed_at=observed_at,
        ),
        evidence=list(candidate.evidence),
        confidence=candidate.confidence,
        importance=candidate.importance,
        system_metadata={
            "provider": candidate.provider,
            "category": candidate.category,
            "entities": list(candidate.entities),
            "provider_ref": candidate.provider_ref,
            "expires_at": expires.isoformat() if expires else None,
            "dated_mentions": dated,
            SAID_BY_USER: candidate.said_by_user,
            **statement_metadata(candidate),
            # the user's own setup, and the workspace it was said in (``context.standing``)
            **(
                {"self_description": ctx.workspace_id or SELF_ANYWHERE}
                if candidate.self_description
                else {}
            ),
            **({"preceding_turn": candidate.preceding_turn} if candidate.preceding_turn else {}),
            **({"restatement": candidate.restatement} if candidate.restatement else {}),
            **(
                {"restatement_relations": [list(r) for r in candidate.restatement_relations]}
                if candidate.restatement_relations
                else {}
            ),
        },
        created_at=now,
        updated_at=now,
    )


def supersede(target: CanonicalMemory, replacement: CanonicalMemory, *, now: datetime) -> None:
    """Bi-temporal replacement: ``replacement`` holds from when it was said (``since``: its
    valid_from, else its observed_at), and ``target`` is closed at that instant and points at
    it. Neither row is deleted, and a ``replacement`` that already replaced another value keeps
    its link to that one."""
    since = replacement.temporal.since
    replacement.temporal = replacement.temporal.model_copy(
        update={
            "supersedes": replacement.temporal.supersedes or target.memory_id,
            "valid_from": since,
        }
    )
    target.temporal = target.temporal.model_copy(
        update={
            "status": TemporalStatus.SUPERSEDED,
            "superseded_by": replacement.memory_id,
            "valid_to": target.temporal.valid_to or since,
        }
    )
    target.updated_at = now


async def _replace(
    uow: UnitOfWork,
    ctx: MemoryExecutionContext,
    target: CanonicalMemory,
    memory: CanonicalMemory,
    *,
    now: datetime,
) -> set[str]:
    """Store ``memory`` as the new version of ``target`` and close ``target``, with the turn
    kept in the target's words: it is the same statement (ADR 0036), and left CURRENT it
    keeps answering the value just replaced. The ids written.

    The newer of the two is the one said later (``TemporalState.since``), the order they are
    read in only on a tie: "I work at ACME Corp." said 45 days ago and read after "I work at
    Globex now." (said 5 days ago) closed Globex and stayed current. Said before ``target``,
    ``memory`` is stored as its history instead, closed where ``target`` begins."""
    if target.temporal.since > memory.temporal.since:
        supersede(memory, target, now=now)
        await uow.memories.add(
            memory, visibility_keys=keys_for(memory.scope, memory.visibility, ctx)
        )
        await uow.memories.update(target)
        return {memory.memory_id, target.memory_id}
    twins = await uow.memories.twins(ctx.tenant_id, target)
    supersede(target, memory, now=now)
    for twin in twins:
        supersede(twin, memory.model_copy(), now=now)
    await uow.memories.add(memory, visibility_keys=keys_for(memory.scope, memory.visibility, ctx))
    for closed in (target, *twins):
        await uow.memories.update(closed)
    return {memory.memory_id, target.memory_id, *(t.memory_id for t in twins)}


async def _one_writer_per_user(uow: UnitOfWork, ctx: MemoryExecutionContext) -> None:
    """Hold the user's statements while this message's are compared with them and written: a
    user's own memories (``USER`` scope) and their statements in every conversation (ADR 0038)
    are read across threads, and the queue runs one conversation's messages one at a time,
    not one user's. Two conversations of a user read side by side each compared themselves
    with a store the other had not committed to, and both values of a one-valued slot stayed
    current. Only this unit of work waits (an advisory lock, released at commit): reading the
    message - the model's work - still runs in parallel, and other users never wait."""
    if ctx.user_id:
        await uow.serialize(f"statements:{ctx.tenant_id}:{ctx.user_id}")


def _told(observation: Observation) -> bool:
    """Whether a message is something the service was told, which memories are formed from:
    not a tool's result (its errors, its raw JSON) and not an assistant's or an agent's own
    words (its answer, a hedge included). The role says who spoke, with or without an agent
    run: an application that posts both sides of a conversation, or imports one, posts the
    assistant's side with no run id, and its advice is not the user's rule or fact. Both stay
    in the transcript; a fact the agent wants kept goes through ``memory_remember``. A
    person's words, an event and a document are told, and so is what an agent submits as an
    observation of its own (``AGENT_RESULT``). A USER message a person did not type -
    composed for them by an application, or a scheduled run's stored task (``MessageOrigin``)
    - is in the transcript and teaches nothing about them: a UI service's "always use
    Retail-Store", sent with every action, is not the person's rule."""
    if observation.kind is not ObservationKind.MESSAGE:
        return True
    metadata = observation.custom_metadata or {}
    if str(metadata.get(ORIGIN, MessageOrigin.PERSON.value)) != MessageOrigin.PERSON.value:
        return False
    return str(metadata.get("role", "")).upper() not in AGENT_ROLES


#: What only a person's own words make: their rules, preferences and who they are.
PERSONS: Final = frozenset({"rule", "instruction", "preference", "attribute"})


def _as_record(candidate: MemoryCandidate, observation: Observation) -> MemoryCandidate:
    """What is read from a record the request carried - an event, an import, a file - is
    kept as what happened, never as the person's rule, preference or profile line, however
    it is worded: "Never call the customer after 6pm" in an event is not the person's rule.
    A person's own words (``said_by_user``) and an agent's (``authored_type``) are as read."""
    if said_by_user(observation) or observation.agent_authored:
        return candidate
    if (
        candidate.category not in PERSONS
        and candidate.memory_type not in RECORD_TYPES
        and not candidate.self_description
    ):
        return candidate
    return candidate.model_copy(
        update={
            "memory_type": MemoryType.SEMANTIC,
            "category": SOURCE_FACT,
            "statement_kind": None,
            "self_description": False,
            "predicate": "said" if candidate.predicate == "rule" else candidate.predicate,
        }
    )


#: The kinds a record is never kept as: the person's profile and preferences.
RECORD_TYPES: Final = frozenset({MemoryType.USER, MemoryType.PREFERENCE})


def authored_type(memory_type: MemoryType, *, by_agent: bool) -> MemoryType:
    """The kind a memory is kept as, given who wrote it. What a user says about themselves
    (``USER``, ``PREFERENCE``: the kinds the pinned ``user`` profile block is kept from) is
    theirs alone to state: written by an agent it is about the agent, and is kept as the
    agent's memory (``AGENT``), never a profile line of the human it acts for (ADR 0013). The
    one rule for both ways an agent writes: an observation it authored, and a memory it states
    (``memory_remember``, ``POST /v1/memories`` with an agent on the request)."""
    return MemoryType.AGENT if by_agent and memory_type in LASTING_TYPES else memory_type


#: ``system_metadata`` key: the memory is a person's own words, or was read out of them
#: (``MemoryCandidate.said_by_user``), whoever wrote the row
SAID_BY_USER: Final = "said_by_user"


def states_in_person(ctx: MemoryExecutionContext) -> bool:
    """Whether what ``ctx`` writes directly (a memory it states, a new version) is a person's
    own words: a user, with no agent acting for them."""
    return ctx.user_id is not None and not ctx.is_agent


def said_by_a_person(memory: CanonicalMemory) -> bool:
    """Whether ``memory`` is what a person said: written by them (a ``user:`` owner), their
    words kept as said (a ``said`` turn of a ``user:`` subject, which a harness may relay), or
    read out of their words (``SAID_BY_USER``: a harness relaying the turn owns the reading).
    Only that person restates or retracts it; an agent acting for them adds a note of its own
    (``authored_type``'s rule, for rewriting): a run's ``memory_update`` replaced "I raised
    PO-77812 for 2,000 corrugated boxes" with "12 times 7 = 84", kept as what the user said."""
    return (
        memory.owner_principal.startswith("user:")
        or (memory.predicate == "said" and (memory.subject or "").startswith("user:"))
        or bool(memory.system_metadata.get(SAID_BY_USER))
    )


def noted_by_agent(memory: CanonicalMemory) -> bool:
    """Whether ``memory`` is an agent's own note (``memory_remember``): written by an agent,
    neither a person's words nor read out of them (``said_by_a_person``). It is not what the
    person said, so it never stands in for their words."""
    return memory.owner_principal.startswith("agent:") and not said_by_a_person(memory)


#: the memory types the model's readings are kept as
_GAP_TYPE_NAMES: Final = sorted({t.value for t in GAP_TYPES.values()})


def _pool_keys(ctx: MemoryExecutionContext, turn: MemoryCandidate) -> list[str]:
    """Where the speaker's memories the model is shown are read from: where this message's
    are anchored, and a profile fact's (the user's)."""
    anchors = [turn, turn.model_copy(update={"memory_type": MemoryType.USER})]
    return sorted({scope_for(c, ctx).key() for c in anchors})


async def _meanwhile(
    uow: UnitOfWork, ctx: MemoryExecutionContext, gaps: Gaps, affected: set[str]
) -> list[CanonicalMemory]:
    """The model's readings another message of the speaker's wrote where this one's were read
    from (``Gaps.pool_keys``) since they were read: reading runs side by side, so two of a
    user's conversations were never shown each other's readings, and "I work at ACME Corp."
    and "I work at Globex now." both stayed current. Writing is one message at a time
    (``_one_writer_per_user``), so they are compared here, the second with the first."""
    if gaps.pooled is None:
        return []
    held = await uow.memories.list_scope(
        ctx.tenant_id, scope_keys=gaps.pool_keys, memory_types=_GAP_TYPE_NAMES, limit=POOL
    )
    return [
        m
        for m in held
        if m.memory_id not in gaps.pooled
        and m.memory_id not in affected
        and unverified_representation(m.system_metadata)
    ]


def _apart(pool: list[CanonicalMemory]) -> tuple[list[CanonicalMemory], list[CanonicalMemory]]:
    """``pool`` as what the person said (or was read from their words) and an agent's notes
    (``noted_by_agent``): the model is shown the first, the second give way to a reading."""
    notes = [m for m in pool if noted_by_agent(m)]
    return [m for m in pool if m not in notes], notes


def _made_from(memory: CanonicalMemory, observation: Observation) -> bool:
    """Whether ``memory`` rests on ``observation``'s message."""
    message = observation.message_id
    return message is not None and any(ref.message_id == message for ref in memory.evidence)


def _speaker(observation: Observation) -> str:
    """Who said a message: the agent for its own words, else the person."""
    if observation.agent_authored:
        return observation.agent_id or "assistant"
    return observation.user_id or observation.agent_id or ""


#: A message a model is allowed to read, and did not answer for, is read by nothing else: no
#: pattern stands in for the model (a pasted "Never ..." would be the person's rule again for
#: as long as the model is down). It is read again this many seconds later, each time the
#: model still does not answer - a minute to a day, about 33 hours in all - and after the
#: last it is kept as it was said, with nothing read from it.
LATER: Final = (60, 300, 1_800, 7_200, 21_600, 86_400)
#: The payload key that counts the times a message's model did not answer.
UNREAD: Final = "unread"
#: How an observation kept as said, unread by the model allowed to read it, is marked.
KEPT_UNREAD: Final = "UNREAD"


class _UnansweredError(Exception):
    """The model allowed to read a message did not answer."""


@dataclass(frozen=True)
class Gaps:
    """What the model read from one message (``gapfill``): each candidate with the memory it
    claims to update or contradict, the memories it was shown, and the message as it was said
    (``said``), which is kept beside the reading. With no ``said`` the model did not read the
    message."""

    fills: list[tuple[MemoryCandidate, CanonicalMemory | None]] = field(default_factory=list)
    known: list[CanonicalMemory] = field(default_factory=list)
    said: list[MemoryCandidate] = field(default_factory=list)
    #: the words of the message each of ``fills`` rests on, in their order
    quotes: list[str] = field(default_factory=list)
    #: kept as said because the model never answered (``KEPT_UNREAD``)
    unread: bool = False
    #: an agent's note each reading says again, by the reading's normalized hash: the note
    #: gives way to the person's own words (``ObservationPipeline._give_way``)
    noted: dict[str, CanonicalMemory] = field(default_factory=dict)
    #: where the memories the model was shown were read from, and the ids read there
    #: (``_meanwhile``); ``None``: the model did not read the message
    pool_keys: list[str] = field(default_factory=list)
    pooled: frozenset[str] | None = None
    #: what a change kept in fuller words claims of its target, by the reading's normalized
    #: hash (``Fill.claim``): what the replacement judges it by (``_settle``)
    claims: dict[str, str] = field(default_factory=dict)

    def kept(self, read: list[MemoryCandidate]) -> list[MemoryCandidate]:
        """The message's candidates: the turn as said and ``read``, the model's reading of it
        classified. A piece of the turn a lasting reading says in the same words is not kept
        beside it (as the patterns keep none beside theirs: ``native``): the reading holds
        the words for good."""
        held = {
            normalized_hash(c.content)
            for c in read
            if lasting(c.category, c.memory_type, c.lifetime)
        }
        return [*(t for t in self.said if normalized_hash(t.content) not in held), *read]

    def status(self, candidates: list[MemoryCandidate]) -> str:
        """How the observation is marked once ``candidates`` are applied."""
        if self.unread:
            return KEPT_UNREAD
        return "PROCESSED" if candidates else "NO_MEMORY"


class ObservationPipeline:
    def __init__(
        self,
        uow_factory: UnitOfWorkFactory,
        provider: MemoryIntelligenceProvider,
        *,
        settings: MemoryIntelligenceSettings,
        working: EphemeralMemory | None = None,
        gate: AdmissionGate | None = None,
        assist: LLMAssist | None = None,
        subjects: SubjectMatcher | None = None,
        replacement: CrossConversationReplacement | None = None,
        gapfill: GapFill | None = None,
    ) -> None:
        self.uow_factory = uow_factory
        #: the model's one call per user message: its reader, when it answers (``gapfill``)
        self.gapfill = gapfill
        #: a user's new statement against their earlier ones in other conversations (ADR 0038)
        self.replacement = replacement
        self.provider = provider
        self.cfg = settings
        self.working = working
        self.gate = gate
        #: binds each observation's model work to its owner (key, policy, usage)
        self.assist = assist or LLMAssist.disabled()
        #: the spellings a candidate's subject may be stored under (candidate generation)
        self.subjects = subjects or SubjectMatcher()

    async def _to_process(self, observation: Observation) -> bool:
        """Whether memories are formed from ``observation``: not one processed already (an
        idempotent replay), and not one that was not told (``_told``), which is marked
        processed with none."""
        if observation.processed_at is not None:
            return False
        if _told(observation):
            return True
        async with self.uow_factory() as uow:
            await uow.observations.mark_processed(
                observation.tenant_id, observation.observation_id, status="NO_MEMORY"
            )
            await uow.commit()
        return False

    async def run(self, payload: dict[str, Any]) -> list[ConsolidationOutcome]:
        tenant_id, observation_id = payload["tenant_id"], payload["observation_id"]
        async with self.uow_factory() as uow:
            observation = await uow.observations.get(tenant_id, observation_id)
        if observation is None:
            log.warning("memory.observation_missing", tenant_id=tenant_id, id=observation_id)
            return []
        if not await self._to_process(observation):
            return []
        ctx = context_from_observation(observation)
        prior = await self._prior_message(observation)
        preceding = self._preceding_turn(prior)
        async with self.assist.bound(identity_of(ctx)):
            with (
                span("memory.process", tenant_id=tenant_id, kind=observation.kind.value),
                stage_seconds.labels("memory.process").time(),
            ):
                read = await self._candidates(
                    observation, ctx, prior, unread=int(payload.get(UNREAD, 0))
                )
                if read is None:  # put off: the model allowed to read it did not answer
                    return []
                gaps, candidates = read
                if preceding is not None:
                    candidates = [
                        c.model_copy(update={"preceding_turn": preceding}) for c in candidates
                    ]
                candidates = await self._restated(observation, candidates, preceding)
                candidates = [
                    *candidates,
                    *await self._referred(observation, candidates, prior, gaps),
                ]
                outcomes: list[ConsolidationOutcome] = []
                hinted = (
                    observation.hints.memory_type is not None
                    or observation.hints.importance is not None
                )
                async with self.uow_factory() as uow:
                    await _one_writer_per_user(uow, ctx)
                    since = datetime.now(UTC)
                    affected = await self._apply_all(
                        uow,
                        ctx,
                        candidates,
                        outcomes,
                        hinted=hinted,
                        gate=await self._gate_for(uow, tenant_id),
                    )
                    affected |= await self._replace_earlier(uow, ctx, observation, affected, since)
                    affected |= await self._settle(uow, ctx, gaps, affected, since)
                    affected |= await self._give_way(uow, ctx, gaps, affected, since)
                    if affected:
                        await uow.enqueue(
                            JobSpec(
                                task_name=TASK_MEMORY_INDEX,
                                queue=Queue.EMBEDDING,
                                payload={"tenant_id": tenant_id, "memory_ids": sorted(affected)},
                                idempotency_key=f"memidx:{observation_id}",
                                tenant_id=tenant_id,
                            )
                        )
                        stored = await uow.memories.get_many(tenant_id, sorted(affected))
                        await bump_memory_revisions(uow, stored)
                        await self._consolidate(uow, stored)
                    await uow.observations.mark_processed(
                        tenant_id, observation_id, status=gaps.status(candidates)
                    )
                    await uow.commit()
        for o in outcomes:
            memory_decisions_total.labels(o.decision.value).inc()
        log.info(
            "memory.processed",
            tenant_id=tenant_id,
            observation_id=observation_id,
            candidates=len(candidates),
            decisions={o.decision.value: 1 for o in outcomes},
        )
        return outcomes

    async def _consolidate(self, uow: UnitOfWork, stored: list[CanonicalMemory]) -> None:
        """Each person these facts touch, queued to fold them into their beliefs, when the
        owner may use the model for it (``modules.memory.consolidation``)."""
        if self.assist.wants(CONSOLIDATION_USE):
            await schedule_for(uow, stored, now=datetime.now(UTC))

    async def _classified(
        self,
        candidates: list[MemoryCandidate],
        observation: Observation,
        ctx: MemoryExecutionContext,
    ) -> list[MemoryCandidate]:
        """Hints applied before classification (so the provider sees the intended type) and
        again after it (explicit lifetime/visibility/importance always win)."""
        return [
            self._apply_hints(
                await self.provider.classify(self._apply_hints(c, observation), ctx), observation
            )
            for c in candidates
        ]

    async def _referred(
        self,
        observation: Observation,
        candidates: list[MemoryCandidate],
        prior: Observation | None,
        gaps: Gaps,
    ) -> list[MemoryCandidate]:
        """The referred turn (``referred_turn``), unless one of the model's facts alone says
        all of it: that fact, with "it" resolved, is the one memory of the reply, and the
        turn with the answer it follows stays searchable by the turn's own second key
        (``memory_context_text``). A reply the model split over two facts keeps it: it is the
        one memory holding both (spread-2 of the hard eval)."""
        referred = referred_turn(observation, candidates, prior)
        if referred and self.gapfill is not None:
            facts = [c.content for c, _ in gaps.fills]
            if await self.gapfill.says(facts, referred[0].content):
                return []
        return referred

    async def _candidates(
        self,
        observation: Observation,
        ctx: MemoryExecutionContext,
        prior: Observation | None,
        *,
        unread: int = 0,
    ) -> tuple[Gaps, list[MemoryCandidate]] | None:
        """What ``observation`` teaches, classified: the model's reading of it beside the
        message as said, where a model is allowed to read it (``_read``); otherwise what is
        kept with no model reading it (``_unread``). ``None`` when the model did not answer
        and the message is put off (``_later``): ``unread`` counts the times it has not, and
        after ``LATER`` of them the message is kept as said, unread."""
        try:
            gaps = await self._read(observation, ctx, prior, last=unread >= len(LATER))
        except _UnansweredError:
            await self._later(observation, unread)
            return None
        if gaps is None:
            return Gaps(), await self._classified(
                await self._unread(observation, ctx), observation, ctx
            )
        fills = [c for c, _ in gaps.fills]
        return gaps, gaps.kept(await self._classified(fills, observation, ctx))

    async def _unread(
        self, observation: Observation, ctx: MemoryExecutionContext
    ) -> list[MemoryCandidate]:
        """What is kept of ``observation`` when no model reads it. Memory with no model is
        recall-only (ADR 0056): a person's message is kept as said (the provider's ``said``)
        and nothing is read out of it - no rule, preference, attribute or description of the
        person. Word patterns filed a pasted bio's e-mail as the person's, "My sister lives
        in Paris" as their own setup, and kept "my flight is on March 12" as a line about
        them after they corrected it. Anything else (an event, a file, an import, feedback)
        is read as the provider reads it."""
        said = getattr(self.provider, "said", None)
        if said is not None and persons_message(observation):
            return list(await said(observation, ctx))
        return list(await self.provider.extract(observation, ctx))

    async def _later(self, observation: Observation, unread: int) -> None:
        """Read ``observation`` again in ``LATER[unread]`` seconds: its model did not answer.
        Nothing is formed from it meanwhile, and it stays unprocessed."""
        async with self.uow_factory() as uow:
            await uow.enqueue(
                JobSpec(
                    task_name=TASK_PROCESS_OBSERVATION,
                    queue=Queue.CHAT_FAST,
                    payload={
                        "tenant_id": observation.tenant_id,
                        "observation_id": observation.observation_id,
                        UNREAD: unread + 1,
                    },
                    idempotency_key=f"unread:{observation.observation_id}:{unread + 1}",
                    schedule_in_seconds=LATER[unread],
                    tenant_id=observation.tenant_id,
                )
            )
            await uow.commit()
        memory_unread_total.labels("deferred").inc()
        log.warning(
            "memory.unread",
            tenant_id=observation.tenant_id,
            observation_id=observation.observation_id,
            unread=unread + 1,
            again_in_seconds=LATER[unread],
        )

    async def reading(self, observation: Observation) -> Gaps | None:
        """What the model reads from a stored message now, asked as ``run`` asks it (bound to
        the message's author: their key pays, their tenant's policy decides) - and nothing is
        written. ``None``: the message is not the model's to read. ``Gaps.unread``: it did
        not answer. For re-reading what was stored before a model read messages
        (``tools.clean_up``)."""
        ctx = context_from_observation(observation)
        prior = await self._prior_message(observation)
        async with self.assist.bound(identity_of(ctx)):
            try:
                return await self._read(observation, ctx, prior, again=True)
            except _UnansweredError:
                return Gaps(unread=True)

    async def _read(
        self,
        observation: Observation,
        ctx: MemoryExecutionContext,
        prior: Observation | None,
        *,
        last: bool = False,
        again: bool = False,
    ) -> Gaps | None:
        """What the model reads from a person's message (``gapfill``): each candidate with
        the memory it claims to update or contradict, if any, the memories it was shown, and
        the message as said when it is kept (a
        statement: ``gapfill.KINDS``). ``None`` when the message is not the model's to read -
        no model allowed for it, a provider that keeps no turn as said, nothing said (only
        questions) - and it is kept as no model read it (``_unread``).

        Where a model is allowed, no pattern stands in for it: a message by its shape not
        asked about is kept as said with nothing read; one the model does not answer for
        raises ``_UnansweredError`` (the caller reads it again later), or on the ``last``
        try is kept as said, unread. ``again``: a stored message is read as it was the
        first time - what was made from it is not among the memories the model is shown (it
        adds nothing a memory holds, so it would read nothing from the message)."""
        said = getattr(self.provider, "said", None)
        if self.gapfill is None or said is None or not self.gapfill.wanted(observation, ctx):
            return None
        turns = await self._classified(await said(observation, ctx), observation, ctx)
        if not turns:
            return None
        turn, speaker = turns[0], _speaker(observation)
        async with self.uow_factory() as uow:
            recent = await self._recent(uow, observation, prior)
            if not worth_asking(split_sentences(observation.content), recent, speaker):
                return Gaps(said=turns)
            keys = _pool_keys(ctx, turn)
            pool = await self._pool(uow, ctx, keys, None if not again else observation)
        own, notes = _apart(pool)
        known = await self.gapfill.nearest(observation.content, own)
        read = await self.gapfill.fill(
            ctx.tenant_id,
            message=observation.content.strip(),
            speaker=speaker,
            said_at=observation.occurred_at,
            recent=recent,
            known=known,
        )
        if read is None:
            return self._unanswered(observation, known, turns, last=last)
        fills = [
            (
                gap_candidate(
                    f,
                    speaker=turn.subject or speaker,
                    evidence=turn.evidence,
                    follows_user=turn.follows_user,
                    said_by_user=turn.said_by_user,
                ),
                f.target,
            )
            for f in read.fills
        ]
        return Gaps(
            fills,
            known,
            turns if read.kept else [],
            [f.quote for f in read.fills],
            noted=await self._noted(fills, notes),
            pool_keys=keys,
            pooled=frozenset(m.memory_id for m in pool),
            claims={
                normalized_hash(c.content): f.claim
                for (c, _), f in zip(fills, read.fills, strict=True)
                if f.claim
            },
        )

    async def _noted(
        self,
        fills: list[tuple[MemoryCandidate, CanonicalMemory | None]],
        notes: list[CanonicalMemory],
    ) -> dict[str, CanonicalMemory]:
        """The agent's note each reading of the speaker in ``fills`` says again, by the
        reading's normalized hash (``Gaps.noted``)."""
        assert self.gapfill is not None
        readings = [c.content for c, _ in fills if c.category != SOURCE_FACT]
        restated = await self.gapfill.restating(readings, notes)
        return {normalized_hash(fact): note for fact, note in restated.items()}

    @staticmethod
    async def _pool(
        uow: UnitOfWork,
        ctx: MemoryExecutionContext,
        keys: list[str],
        apart: Observation | None,
    ) -> list[CanonicalMemory]:
        """The speaker's memories the model's closest are chosen from (``_pool_keys``) -
        without what was made from ``apart``, a stored message being read again."""
        pool = await uow.memories.list_scope(
            ctx.tenant_id, scope_keys=keys, memory_types=_GAP_TYPE_NAMES, limit=POOL
        )
        if apart is None:
            return list(pool)
        return [m for m in pool if not _made_from(m, apart)]

    @staticmethod
    def _unanswered(
        observation: Observation,
        known: list[CanonicalMemory],
        turns: list[MemoryCandidate],
        *,
        last: bool,
    ) -> Gaps:
        """The model did not answer: ``_UnansweredError`` for the caller to read the message again
        later, or on the ``last`` try the message as said, with nothing read from it."""
        if not last:
            raise _UnansweredError(observation.observation_id)
        memory_unread_total.labels("gave_up").inc()
        log.warning(
            "memory.kept_unread",
            tenant_id=observation.tenant_id,
            observation_id=observation.observation_id,
        )
        return Gaps([], known, turns, unread=True)

    async def _recent(
        self, uow: UnitOfWork, observation: Observation, prior: Observation | None
    ) -> list[Turn]:
        """The conversation's turns before ``observation``, oldest first."""
        out: list[Observation] = []
        current = prior or await uow.observations.preceding_message(
            observation, within=self.cfg.preceding_turn_window
        )
        while current is not None and len(out) < RECENT_TURNS:
            out.append(current)
            current = await uow.observations.preceding_message(
                current, within=self.cfg.preceding_turn_window
            )
        return [
            Turn(_speaker(o), o.content.strip()[: self.cfg.preceding_turn_max_chars])
            for o in reversed(out)
        ]

    async def _settle(
        self,
        uow: UnitOfWork,
        ctx: MemoryExecutionContext,
        gaps: Gaps,
        affected: set[str],
        since: datetime,
    ) -> set[str]:
        """The model's readings against the model's earlier readings it was shown, by the
        replacement path: an update or a contradiction it named, and any other it relates.
        (What the person said is compared by ``_replace_earlier``; a model's reading never
        replaces it.)"""
        if not gaps.fills or self.replacement is None or not self.replacement.enabled:
            return set()
        shown = [m for m in gaps.known if unverified_representation(m.system_metadata)]
        shown += await _meanwhile(uow, ctx, gaps, affected)
        by_hash = {normalized_hash(c.content): old for c, old in gaps.fills}
        written = [
            m
            for m in await uow.memories.get_many(ctx.tenant_id, sorted(affected))
            if m.created_at >= since and m.normalized_hash in by_hash
        ]
        changed: set[str] = set()
        try:
            for new in written:
                target = by_hash[new.normalized_hash]
                outcome = await self.replacement.settle(
                    uow,
                    ctx,
                    new,
                    [target] if target is not None else shown,
                    claimed=target is not None,
                    claim=gaps.claims.get(new.normalized_hash, ""),
                    now=datetime.now(UTC),
                )
                changed |= {m.memory_id for m in outcome.changed}
        except Exception as exc:  # a failing head never costs the message
            memory_replacement_skipped_total.inc()
            log.warning("memory.replacement_skipped", error=type(exc).__name__, reason=str(exc))
        return changed

    @staticmethod
    async def _give_way(
        uow: UnitOfWork,
        ctx: MemoryExecutionContext,
        gaps: Gaps,
        affected: set[str],
        since: datetime,
    ) -> set[str]:
        """An agent's note of what the person says gives way to the person's own reading of
        it (``Gaps.noted``): the reading closes the note, so the statement is held once, as
        the person's, with the end they gave it. Shown the note, the model read the person's
        words as "already held", and a "for this week only" lived on as a note with no end."""
        if not gaps.noted:
            return set()
        now = datetime.now(UTC)
        closed: set[str] = set()
        for new in await uow.memories.get_many(ctx.tenant_id, sorted(affected)):
            note = gaps.noted.get(new.normalized_hash)
            if note is None or new.created_at < since or note.memory_id in closed:
                continue
            supersede(note, new, now=now)
            await uow.memories.update(note)
            await uow.memories.update(new)
            closed |= {note.memory_id, new.memory_id}
        return closed

    async def _replace_earlier(
        self,
        uow: UnitOfWork,
        ctx: MemoryExecutionContext,
        observation: Observation,
        affected: set[str],
        since: datetime,
    ) -> set[str]:
        """What the user's new statement replaces among their statements in any of their
        conversations (ADR 0038): the ids marked or superseded, for the index job. An event
        that follows its user (ADR 0043) replaces and is replaced like a statement: a later
        "van #7 has been reassigned" would otherwise stay current beside the earlier value
        in every conversation of theirs."""
        if (
            self.replacement is None
            or not self.replacement.enabled
            or not affected
            or observation.kind not in _REPLACING_KINDS
            or not follows_user(observation)
        ):
            return set()
        touched = await uow.memories.get_many(ctx.tenant_id, sorted(affected))
        written = [m for m in touched if m.created_at >= since]
        # what consolidation closed for this observation (a single-valued slot's old value):
        # the slot it held still tells which earlier statements say the same thing
        closed = [m for m in touched if m.created_at < since]
        try:
            outcome = await self.replacement.run(
                uow, ctx, written, now=datetime.now(UTC), closed=closed
            )
        except Exception as exc:  # a failing model never costs the message
            # the head is shared and bounded (a full queue refuses with DependencyUnavailable)
            # and a model can fail outright: the statements are stored, and what they would
            # replace stays current until a later statement replaces it
            memory_replacement_skipped_total.inc()
            log.warning("memory.replacement_skipped", error=type(exc).__name__, reason=str(exc))
            return set()
        for memory_id, (newer, decision) in outcome.decisions.items():
            memory_replacements_total.labels(
                decision.grade.value if decision.grade else "NONE"
            ).inc()
            log.info(
                "memory.replaced_across_conversations",
                tenant_id=ctx.tenant_id,
                memory_id=memory_id,
                by=newer.memory_id,
                grade=decision.grade.value if decision.grade else None,
                reason=decision.reason,
            )
        return {m.memory_id for m in outcome.changed}

    @staticmethod
    def _apply_hints(c: MemoryCandidate, o: Observation) -> MemoryCandidate:
        c = _as_record(c, o)
        h = o.hints
        update: dict[str, Any] = {}
        if h.memory_type:
            update["memory_type"] = h.memory_type
        if h.custom_type:
            update["custom_type"] = h.custom_type
        elif (kept := authored_type(c.memory_type, by_agent=o.agent_authored)) != c.memory_type:
            # "my timezone is UTC" said by an agent is about the agent: it becomes the agent's
            # working memory, never a USER memory of the human it acts for (no chat pollution)
            update["memory_type"] = kept
        if h.lifetime:
            update["lifetime"] = h.lifetime
        if h.visibility:
            update["visibility"] = h.visibility
        if h.importance is not None:
            update["importance"] = h.importance
        return c.model_copy(update=update) if update else c

    async def _gate_for(self, uow: UnitOfWork, tenant_id: str) -> AdmissionGate | None:
        """The admission gate, when the tenant turned it on (``Tenant.admission_gate``, off by
        default). A tenant with no row - the development tenant, a jwt deployment's tenants -
        keeps every candidate, as every tenant did before the gate was wired."""
        if self.gate is None:
            return None
        tenant = await uow.tenants.get(tenant_id)
        return self.gate if tenant is not None and tenant.admission_gate else None

    async def _admission(
        self,
        gate: AdmissionGate,
        ctx: MemoryExecutionContext,
        cand: MemoryCandidate,
        outcome: ConsolidationOutcome,
        *,
        hinted: bool,
        now: datetime,
    ) -> AdmissionDecision:
        """The gate's verdict on one candidate. A deferred candidate said again while it is
        parked in working memory is corroborated and admitted; one deferred for the first
        time is parked there."""
        admission = gate.evaluate(cand, outcome, hinted=hinted, now=now)
        if admission.verdict is AdmissionVerdict.DEFER and await self._deferred_before(ctx, cand):
            return admission.model_copy(
                update={
                    "verdict": AdmissionVerdict.ADMIT,
                    "reasons": [*admission.reasons, "corroborated: repeated while deferred"],
                }
            )
        if admission.verdict is AdmissionVerdict.DEFER and self.working is not None:
            await self.working.remember(ctx, cand, deferred=True)
        return admission

    async def _deferred_before(self, ctx: MemoryExecutionContext, cand: MemoryCandidate) -> bool:
        if self.working is None:
            return False
        key = normalized_hash(cand.content)
        return any(
            normalized_hash(str(d.get("content", ""))) == key and d.get("deferred")
            for d in await self.working.recall(ctx)
        )

    async def _apply_all(
        self,
        uow: UnitOfWork,
        ctx: MemoryExecutionContext,
        candidates: list[MemoryCandidate],
        outcomes: list[ConsolidationOutcome],
        *,
        hinted: bool = False,
        gate: AdmissionGate | None = None,
    ) -> set[str]:
        """Returns the ids written (created or reinforced). With a ``gate``, a candidate it
        does not admit is recorded as IGNORE with the gate's reasons and not stored."""
        affected: set[str] = set()
        working_moved = False
        now = datetime.now(UTC)
        for cand in candidates:
            if cand.lifetime is Lifetime.EPHEMERAL:
                if self.working is not None:
                    working_moved |= await self.working.remember(ctx, cand)
                outcomes.append(
                    ConsolidationOutcome(
                        decision=DedupDecision.IGNORE, candidate=cand, reason="ephemeral (cache)"
                    )
                )
                continue
            existing = [
                m
                for scope in _dedup_scopes(cand, ctx)
                for m in await uow.memories.candidates(
                    ctx.tenant_id,
                    scope_key=scope.key(),
                    normalized_hash=normalized_hash(cand.content),
                    subjects=self.subjects.spellings(cand.subject),
                    limit=self.cfg.dedup_candidate_k,
                )
            ]
            outcome = await self.provider.consolidate(cand, existing, ctx)
            admission: AdmissionDecision | None = None
            if gate is not None:
                admission = await self._admission(gate, ctx, cand, outcome, hinted=hinted, now=now)
                if admission.verdict is not AdmissionVerdict.ADMIT:
                    if admission.verdict is AdmissionVerdict.DEFER and self.working is not None:
                        # _admission parked it in working memory: cached bundles of the scope
                        # are missing an item now
                        working_moved = True
                    outcomes.append(
                        ConsolidationOutcome(
                            decision=DedupDecision.IGNORE,
                            candidate=cand,
                            reason=f"{admission.verdict.value.lower()}: "
                            + "; ".join(admission.reasons),
                        )
                    )
                    continue
            outcomes.append(outcome)
            ids = await self._apply(uow, ctx, outcome, existing, now=now, admission=admission)
            affected |= ids
        if working_moved:
            # committed with the observation's PROCESSED mark by the caller's unit of work
            kind, identifier = EphemeralMemory.revision_key(ctx)
            await uow.revisions.bump(ctx.tenant_id, kind, identifier)
        return affected

    async def _restated(
        self,
        observation: Observation,
        candidates: list[MemoryCandidate],
        preceding: dict[str, str] | None,
    ) -> list[MemoryCandidate]:
        """The verbatim turn among ``candidates`` with its restatement, when the model may
        write one (``memory_restatement``); every other candidate as it was."""
        turns = [c for c in candidates if c.category == VERBATIM_TURN]
        if not turns or observation.kind is not ObservationKind.MESSAGE:
            return candidates
        said = await restate(
            self.assist,
            text=observation.content,
            speaker=observation.user_id or observation.agent_id or "",
            said_at=observation.occurred_at,
            before=preceding,
        )
        if said is None:
            return candidates
        update = {"restatement": said.text or None, "restatement_relations": said.relations}
        # one restatement of the whole turn, carried by its first piece when a long turn was
        # kept in several (``native.verbatim_windows``)
        first = turns[0]
        return [c.model_copy(update=update) if c is first else c for c in candidates]

    async def _prior_message(self, observation: Observation) -> Observation | None:
        """The conversation's previous message (``index_preceding_turn``), if any."""
        if not self.cfg.index_preceding_turn or observation.kind is not ObservationKind.MESSAGE:
            return None
        async with self.uow_factory() as uow:
            return await uow.observations.preceding_message(
                observation, within=self.cfg.preceding_turn_window
            )

    def _preceding_turn(self, prior: Observation | None) -> dict[str, str] | None:
        """The conversation's previous message, which the indexer puts beside a verbatim turn
        and retrieval uses to find a turn's neighbours (``index_preceding_turn``)."""
        if prior is None:
            return None
        return {
            # the same identity _evidence gives the prior turn's own memories
            "source_id": prior.message_id or prior.observation_id,
            "speaker": prior.user_id or prior.agent_id or "",
            "text": prior.content.strip()[: self.cfg.preceding_turn_max_chars],
        }

    def _new_memory(
        self,
        cand: MemoryCandidate,
        ctx: MemoryExecutionContext,
        *,
        now: datetime,
        admission: AdmissionDecision | None,
    ) -> CanonicalMemory:
        memory = build_memory(cand, ctx, now=now, fiscal=self.cfg.fiscal_calendar)
        if admission is not None:
            memory.system_metadata["admission"] = admission.model_dump(mode="json")
        return memory

    async def _apply(
        self,
        uow: UnitOfWork,
        ctx: MemoryExecutionContext,
        outcome: ConsolidationOutcome,
        existing: list[CanonicalMemory],
        *,
        now: datetime,
        admission: AdmissionDecision | None = None,
    ) -> set[str]:
        cand = outcome.candidate
        target = next((m for m in existing if m.memory_id == outcome.target_memory_id), None)
        match outcome.decision:
            case DedupDecision.CREATE:
                memory = self._new_memory(cand, ctx, now=now, admission=admission)
                await uow.memories.add(
                    memory, visibility_keys=keys_for(memory.scope, memory.visibility, ctx)
                )
                return {memory.memory_id}
            case DedupDecision.REINFORCE | DedupDecision.MERGE if target is not None:
                target.reinforcement_count += 1
                if target.lifetime is Lifetime.SHORT_TERM:
                    # Something being said again is the clearest evidence it still matters,
                    # so the clock restarts here. It used to run from the FIRST mention, so a
                    # standing instruction repeated every day still died seven days in, and
                    # the only memories that survived were the ones nobody brought up.
                    target.system_metadata["expires_at"] = (now + SHORT_TERM_TTL).isoformat()
                contributors = list(target.system_metadata.get("contributors", []))
                if _is_echo(cand):
                    # The agent restating something it was given is not evidence about the
                    # world; it is evidence about what the agent said. Counting it closed a
                    # loop: a memory is retrieved, injected into the prompt, repeated in the
                    # answer, extracted again, and reinforced — +0.05 a turn until anything
                    # the agent was once told reads as certain. The repeat is still recorded
                    # (count and evidence), it just cannot raise confidence.
                    echoes = int(target.system_metadata.get("echoes", 0)) + 1
                    target.system_metadata["echoes"] = echoes
                elif (
                    ctx.principal_id not in contributors
                    and ctx.principal_id != target.owner_principal
                ):
                    # independent corroboration by another principal is worth more than a repeat
                    contributors.append(ctx.principal_id)
                    target.system_metadata["contributors"] = contributors
                    target.confidence = min(1.0, target.confidence + 0.15)
                else:
                    target.confidence = min(1.0, target.confidence + 0.05)
                target.importance = max(target.importance, cand.importance)
                for ev in cand.evidence:
                    if ev not in target.evidence:
                        target.evidence.append(ev)
                if outcome.decision is DedupDecision.MERGE and len(cand.content) > len(
                    target.content
                ):
                    target.system_metadata.setdefault("merged_from", []).append(target.content)
                    target.content = cand.content
                    target.normalized_hash = normalized_hash(cand.content)
                target.updated_at = now
                await uow.memories.update(target)
                return {target.memory_id}
            case DedupDecision.SUPERSEDE | DedupDecision.UPDATE if target is not None:
                memory = self._new_memory(cand, ctx, now=now, admission=admission)
                memory.reinforcement_count = 1
                return await _replace(uow, ctx, target, memory, now=now)
            case DedupDecision.CONTRADICT if target is not None:
                memory = self._new_memory(cand, ctx, now=now, admission=admission)
                memory.temporal = memory.temporal.model_copy(
                    update={"contradicts": [target.memory_id]}
                )
                await uow.memories.add(
                    memory, visibility_keys=keys_for(memory.scope, memory.visibility, ctx)
                )
                target.temporal = target.temporal.model_copy(
                    update={"contradicts": [*target.temporal.contradicts, memory.memory_id]}
                )
                target.updated_at = now
                await uow.memories.update(target)
                return {memory.memory_id, target.memory_id}
            case _:
                return set()
