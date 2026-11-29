"""Repository ports for canonical state. Implemented by the PostgreSQL adapter.

Repositories speak domain models only. Identity/scope queries always hit indexed columns
(tenant_id + id / sequence); no repository ever returns rows outside the given tenant.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from memory_service.domain.conversation import AgentRun, Message, Session, Thread, Turn
from memory_service.domain.documents import (
    Chunk,
    ContextEdge,
    Document,
    DocumentNode,
    DocumentVersion,
)
from memory_service.domain.enums import ContextGraphEdge, StatementKind, TemporalStatus
from memory_service.domain.memory import CanonicalMemory
from memory_service.domain.observation import Observation
from memory_service.domain.revisions import RevisionKind
from memory_service.ports.tasks import JobSpec


class IdempotencyRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str
    key: str
    request_hash: str
    response_status: int | None = None
    response_body: dict[str, Any] | None = None
    expires_at: datetime


class OutboxEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    outbox_id: int
    spec: JobSpec
    attempts: int = 0
    dispatched_at: datetime | None = None
    job_id: str | None = None
    last_error: str | None = None


@runtime_checkable
class ThreadRepository(Protocol):
    async def add(self, thread: Thread) -> None: ...
    async def get(self, tenant_id: str, thread_id: str) -> Thread | None: ...
    async def any_in_workspace(self, tenant_id: str, workspace_id: str) -> bool:
        """Whether any thread carries this workspace id (a team may not be created over
        an anchor already in use)."""
        ...

    async def touch(
        self,
        tenant_id: str,
        thread_id: str,
        *,
        title: str | None = None,
        custom_metadata: dict[str, Any] | None = None,
    ) -> int:
        """Bump the thread revision/updated_at (and set what is given); returns the new
        revision."""
        ...

    async def soft_delete(self, tenant_id: str, thread_id: str) -> bool: ...
    async def owned_in(
        self,
        tenant_id: str,
        owner_user_id: str,
        workspace_id: str | None,
        thread_ids: Sequence[str],
    ) -> set[str]:
        """The ``thread_ids`` that ``owner_user_id`` owns in ``workspace_id`` (``None``: no
        workspace), none deleted: one indexed read."""
        ...


@runtime_checkable
class SessionRepository(Protocol):
    async def add(self, session: Session) -> None: ...
    async def get(self, tenant_id: str, session_id: str) -> Session | None: ...


@runtime_checkable
class TurnRepository(Protocol):
    async def add(self, turn: Turn) -> None: ...
    async def get(self, tenant_id: str, turn_id: str) -> Turn | None: ...
    async def next_sequence(self, tenant_id: str, thread_id: str) -> int:
        """Next 1-based turn sequence for the thread (row-locked to avoid gaps/dupes)."""
        ...

    async def latest(self, tenant_id: str, thread_id: str) -> Turn | None:
        """The thread's highest-sequence turn (one indexed read)."""
        ...


@runtime_checkable
class MessageRepository(Protocol):
    async def add(self, message: Message) -> None: ...
    async def get(self, tenant_id: str, message_id: str) -> Message | None: ...
    async def in_thread(
        self,
        tenant_id: str,
        thread_id: str,
        message_ids: Sequence[str],
        *,
        through: int | None = None,
    ) -> set[str]:
        """Of ``message_ids``, the ones that are messages of ``thread_id`` (with ``through``:
        at or before that position in it)."""
        ...

    async def delete_thread(self, tenant_id: str, thread_id: str) -> int:
        """Mark every message of the thread deleted; how many were live."""
        ...

    async def next_sequence(self, tenant_id: str, thread_id: str) -> int: ...
    async def list_thread(
        self,
        tenant_id: str,
        thread_id: str,
        *,
        limit: int = 50,
        before_sequence: int | None = None,
        include_internal: bool = False,
    ) -> list[Message]: ...
    async def list_window(
        self, tenant_id: str, thread_id: str, *, turns: int, limit: int
    ) -> list[Message]:
        """The messages a window replays - the visible ones and the tool results that name
        their call (INTERNAL TOOL with a ``tool_call_id``) - of the thread's newest ``turns``
        turns: from its ``turns``-th newest visible USER message on (all of them when it has
        fewer), at most the newest ``limit``, oldest first."""
        ...

    async def list_after(
        self, tenant_id: str, thread_id: str, *, after_sequence: int, limit: int
    ) -> list[Message]:
        """Visible messages after ``after_sequence``, oldest first, at most ``limit``."""
        ...

    async def by_time(
        self,
        tenant_id: str,
        *,
        thread_id: str | None = None,
        owner_user_id: str | None = None,
        workspace_id: str | None = None,
        newest: bool,
        limit: int,
        threads: int,
        role: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[Message]:
        """Visible messages by when they were said - the newest first (``newest``) or the
        oldest first - at most ``limit``: of ``thread_id`` alone when it is given, else of the
        ``threads`` most recently active threads ``owner_user_id`` owns in the workspace.
        ``role`` keeps one speaker's. No word of a query is read: this is the read for "the
        last thing said" and "the first", which no search by meaning answers."""
        ...

    async def owned_recent(
        self,
        tenant_id: str,
        owner_user_id: str,
        *,
        workspace_id: str | None,
        limit: int,
        threads: int,
        words: Sequence[str],
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[Message]:
        """Visible messages of the ``threads`` most recently active threads ``owner_user_id``
        owns in ``workspace_id`` (``None``: the threads of no workspace; none deleted) that
        contain one of ``words`` (case-insensitive; none: no message), newest first, at most
        ``limit``, observed within ``since``..``until`` when given."""
        ...

    async def find_by_source(
        self, tenant_id: str, source_system: str, source_message_id: str
    ) -> Message | None: ...
    async def list_staged(
        self,
        *,
        older_than: datetime | None = None,
        limit: int = 1000,
        tenant_id: str | None = None,
        thread_id: str | None = None,
    ) -> list[Message]: ...
    async def mark_archived(
        self, message_ids: Sequence[str], *, segment_id: str, archived_at: datetime
    ) -> int: ...
    async def purge_payloads(
        self, *, archived_before: datetime, min_bytes: int, limit: int = 1000
    ) -> int: ...


@runtime_checkable
class AgentRunRepository(Protocol):
    async def add(self, run: AgentRun) -> None: ...
    async def get(self, tenant_id: str, agent_run_id: str) -> AgentRun | None: ...
    async def complete(self, tenant_id: str, agent_run_id: str, *, status: str) -> None: ...


@runtime_checkable
class ObservationRepository(Protocol):
    async def add(self, observation: Observation) -> None: ...
    async def get(self, tenant_id: str, observation_id: str) -> Observation | None: ...
    async def mark_processed(self, tenant_id: str, observation_id: str, *, status: str) -> None: ...
    async def preceding_message(
        self, observation: Observation, *, within: timedelta
    ) -> Observation | None:
        """The message submitted just before ``observation`` in the same conversation: same
        tenant, workspace and thread, occurring no more than ``within`` before it."""
        ...


@runtime_checkable
class RevisionRepository(Protocol):
    async def bump(self, tenant_id: str, kind: RevisionKind, object_id: str = "") -> int: ...
    async def get_many(
        self, tenant_id: str, keys: Sequence[tuple[RevisionKind, str]]
    ) -> dict[str, int]: ...


@runtime_checkable
class IdempotencyRepository(Protocol):
    async def get(self, tenant_id: str, key: str) -> IdempotencyRecord | None: ...
    async def reserve(self, record: IdempotencyRecord) -> bool:
        """Insert if absent. Returns False when the key already exists."""
        ...

    async def complete(
        self, tenant_id: str, key: str, *, status: int, body: dict[str, Any]
    ) -> None: ...
    async def purge_expired(self, *, now: datetime, limit: int = 5000) -> int: ...


class ArchiveSegment(BaseModel):
    model_config = ConfigDict(frozen=True)

    segment_id: str
    tenant_id: str
    kind: str = "chat"
    thread_id: str | None = None
    document_id: str | None = None
    bucket: str
    key: str
    generation: str | None = None
    size_bytes: int
    raw_bytes: int = 0
    checksum_sha256: str
    message_count: int = 0
    first_sequence: int | None = None
    last_sequence: int | None = None
    first_at: datetime | None = None
    last_at: datetime | None = None
    status: str = "UPLOADING"
    manifest: dict[str, Any] = Field(default_factory=dict)
    verified_at: datetime | None = None
    last_error: str | None = None


@runtime_checkable
class ArchiveRepository(Protocol):
    async def add(self, segment: ArchiveSegment) -> None: ...
    async def get(self, segment_id: str) -> ArchiveSegment | None: ...
    async def mark_verified(
        self, segment_id: str, *, generation: str | None, verified_at: datetime
    ) -> None: ...
    async def mark_failed(self, segment_id: str, *, error: str) -> None: ...
    async def list_by_status(
        self, status: str, *, older_than: datetime | None = None, limit: int = 200
    ) -> list[ArchiveSegment]: ...
    async def list_for_thread(self, tenant_id: str, thread_id: str) -> list[ArchiveSegment]: ...
    async def list_verified(self, *, limit: int = 200, offset: int = 0) -> list[ArchiveSegment]: ...


@runtime_checkable
class DocumentRepository(Protocol):
    async def add(
        self, document: Document, *, visibility_keys: Sequence[str], message_id: str | None = None
    ) -> None: ...
    async def any_in_workspace(self, tenant_id: str, workspace_id: str) -> bool: ...
    async def get(self, tenant_id: str, document_id: str) -> Document | None: ...
    async def release_thread(
        self, tenant_id: str, thread_id: str
    ) -> list[tuple[Document, list[str]]]:
        """Mark deleted the live documents ``thread_id`` held - attached in it, or uploaded
        into it - that nothing else holds now: no wider audience than a thread (a ``user:``,
        ``workspace:`` or ``tenant:`` key), no live thread of their own, no live message of
        another live thread attaching them. Returns them, with their audience."""
        ...

    async def move_thread(self, tenant_id: str, thread_id: str) -> list[str]:
        """Move to the live threads that hold them the audience of the live documents the
        deleted ``thread_id`` held - attached in it, or uploaded into it - that another live
        thread still holds (a live message of it attaches them): the deleted thread's key is
        replaced by theirs. Returns the ids of the documents moved."""
        ...

    async def find_by_checksum(self, tenant_id: str, checksum: str) -> Document | None: ...
    async def set_status(
        self,
        tenant_id: str,
        document_id: str,
        *,
        status: str,
        current_version_id: str | None = None,
        error: str | None = None,
    ) -> None: ...
    async def stage_bytes(
        self, tenant_id: str, document_id: str, data: bytes, *, checksum: str
    ) -> None: ...
    async def staged_bytes(self, tenant_id: str, document_id: str) -> bytes | None: ...
    async def purge_staged_bytes(self, tenant_id: str, document_id: str) -> None: ...
    async def mark_archived(
        self, tenant_id: str, document_id: str, *, segment_id: str, archived_at: datetime
    ) -> None: ...
    async def add_version(self, version: DocumentVersion) -> None: ...
    async def get_version(
        self, tenant_id: str, document_version_id: str
    ) -> DocumentVersion | None: ...
    async def add_nodes(self, nodes: Sequence[DocumentNode]) -> None: ...
    async def add_chunks(self, chunks: Sequence[Chunk]) -> None: ...
    async def add_edges(self, edges: Sequence[ContextEdge]) -> None: ...
    async def replace_version_content(self, tenant_id: str, document_id: str) -> None:
        """Delete nodes/chunks/edges of previous versions (re-parse)."""
        ...

    async def list_nodes(
        self, tenant_id: str, document_id: str, *, version_id: str | None = None
    ) -> list[DocumentNode]: ...
    async def get_nodes(self, tenant_id: str, node_ids: Sequence[str]) -> list[DocumentNode]: ...
    async def list_chunks(
        self, tenant_id: str, document_id: str, *, unindexed_only: bool = False, limit: int = 5000
    ) -> list[Chunk]: ...
    async def get_chunks(self, tenant_id: str, chunk_ids: Sequence[str]) -> list[Chunk]: ...
    async def chunks_for_nodes(self, tenant_id: str, node_ids: Sequence[str]) -> list[Chunk]:
        """Chunks under the given nodes, ordered by node then ordinal."""
        ...

    async def set_node_summaries(self, tenant_id: str, summaries: dict[str, str]) -> None:
        """Store hierarchical summaries in ``system_metadata['summary']`` of each node."""
        ...

    async def node_summaries(self, tenant_id: str, node_ids: Sequence[str]) -> dict[str, str]: ...
    async def mark_chunks_indexed(
        self, chunk_ids: Sequence[str], *, fingerprint: str, indexed_at: datetime
    ) -> int: ...
    async def edges_from(
        self,
        tenant_id: str,
        source_ids: Sequence[str],
        *,
        kinds: Sequence[ContextGraphEdge] | None = None,
    ) -> list[ContextEdge]: ...
    async def visibility_keys(self, tenant_id: str, document_id: str) -> list[str]: ...


@runtime_checkable
class OutboxRepository(Protocol):
    async def add(self, spec: JobSpec) -> int | None:
        """Insert an outbox row. Returns None when ``idempotency_key`` already exists."""
        ...

    async def pending(
        self, *, limit: int = 200, older_than_seconds: int = 0
    ) -> list[OutboxEntry]: ...

    async def by_ids(self, outbox_ids: Sequence[int]) -> list[OutboxEntry]:
        """The undispatched rows among ``outbox_ids``.

        Distinct from ``pending`` on purpose. ``pending`` answers "what is owed?" - the
        oldest rows, for the periodic repair. ``by_ids`` answers "did MY rows go out?" - the
        post-commit fast path, which knows exactly which rows it wrote and must not be given
        a window that a backlog or a concurrent dispatcher can push them out of.
        """
        ...

    async def get(self, tenant_id: str, outbox_id: int) -> OutboxEntry | None:
        """The row ``tenant_id`` may read: its own, or one that belongs to no tenant (the
        service's own periodic work). Dispatched and dead rows included."""
        ...

    async def mark_dispatched(self, outbox_id: int, *, job_id: str) -> None: ...

    async def dispatcher_of(self, job_id: str) -> tuple[bool, str | None]:
        """``(dispatched_from_here, tenant_id)`` for a task-queue job id.

        A task-queue id carries no tenant: the queue's ids are sequential integers and the
        ``TaskQueue`` port has never modelled one, so a job's owner is only knowable from the
        outbox row that dispatched it. ``(False, None)`` means no row dispatched this id, and
        ``(True, None)`` means one did and it belongs to no tenant - the service's own
        periodic work, which is the same case the ``obx_`` read already lets through.
        """
        ...

    async def mark_failed(self, outbox_id: int, *, error: str, dead: bool) -> None: ...
    async def purge_dispatched(self, *, older_than_seconds: int) -> int:
        """Delete rows whose job was handed to the queue. Returns how many went.

        A dispatched row is a receipt, not state: the job is the queue's problem from that
        moment on. Nothing deleted them, so the table grew with every write forever - 734
        rows for 788 ingested turns on the benchmark tenant, beside a queue that had
        accumulated 20,800 succeeded jobs of its own. Rows that failed and were marked dead
        are kept: those are the ones somebody has to look at.
        """
        ...


class Neighbour(BaseModel):
    """A turn of a conversation next to a found one, with what a reader is checked against."""

    model_config = ConfigDict(frozen=True)

    #: who said it (``domain.memory.speaker_of``), when that is known
    speaker: str | None
    text: str
    keys: list[str]


@runtime_checkable
class MemoryRepository(Protocol):
    """Canonical memories (M7). Rows are never physically deleted by application code:
    ``forget`` soft-deletes and later purge is an operator task."""

    async def turns_around(
        self, tenant_id: str, *, said: Sequence[str], replying_to: Sequence[str]
    ) -> tuple[dict[str, Neighbour], dict[str, Neighbour]]:
        """The turns kept as said whose message (or observation) is one of ``said``, by that
        id; and the turns kept as said that reply to one of ``replying_to`` (their preceding
        turn), by the id replied to. One indexed read each, live turns only."""
        ...

    async def turns_of(self, tenant_id: str, messages: Sequence[str]) -> dict[str, str]:
        """The memory id of the live turn kept as said of each of ``messages`` (message or
        observation ids) that has one, by that id: where a model's reading of a message
        finds the message (``RetrievalEngine._said_for_readings``). One indexed read."""
        ...

    async def add(self, memory: CanonicalMemory, *, visibility_keys: Sequence[str]) -> None: ...
    async def current_with_hash(
        self, tenant_id: str, *, scope_key: str, owner_principal: str, normalized_hash: str
    ) -> CanonicalMemory | None:
        """The owner's live CURRENT memory with this normalized content in this scope, if
        any: an indexed lookup (tenant, normalized hash)."""
        ...

    async def current_derived(self, tenant_id: str, slot: str) -> CanonicalMemory | None:
        """Indexed lookup of the unique live derived slot; caller serializes slot writes."""
        ...

    async def twins(
        self, tenant_id: str, memory: CanonicalMemory, *, current_only: bool = True
    ) -> list[CanonicalMemory]:
        """The live (not forgotten) memories that are the same statement as ``memory``: its
        words (normalized hash), its owner and a source it was read from, in any scope - a turn
        kept verbatim and a rule's reading of it in the same words. ``current_only`` keeps the
        CURRENT ones (what a replacement closes); without it every status counts (what a
        forget removes, so an archived copy cannot be restored). An indexed lookup (tenant,
        normalized hash)."""
        ...

    async def statements_of(
        self,
        tenant_id: str,
        owner_principal: str,
        *,
        before: datetime,
        limit: int,
        after: datetime | None = None,
    ) -> list[CanonicalMemory]:
        """The owner's live CURRENT ``USER``-visible memories said at or before ``before``
        (and, given ``after``, strictly after it), newest first, in any conversation: what a
        new statement of theirs may replace, or what they said after it (ADR 0038, ADR 0040).
        An indexed range (tenant, owner, observed_at)."""
        ...

    async def replaced_by_any(
        self, tenant_id: str, memory_ids: Sequence[str]
    ) -> list[CanonicalMemory]:
        """The memories whose ``system_metadata["replaced_by"]`` names one of ``memory_ids``,
        whatever their status, and those consolidation closed for one of them (superseded by
        it, no mark, no reason given): what to reinstate when those go."""
        ...

    async def verbatim_turns(
        self,
        tenant_id: str,
        thread_ids: Sequence[str],
        *,
        replaced: bool | None = None,
        kind: StatementKind | None = None,
    ) -> list[CanonicalMemory]:
        """The live (not forgotten) verbatim turns of ``thread_ids``: with ``replaced``, those a
        later statement replaced (``system_metadata["replaced_by"]``, either grade), or
        without it the others; with ``kind``, those the statement labeller read as that kind
        (ADR 0037). What tells a search whether a message, or a whole earlier conversation,
        says only what was since replaced or corrected (ADR 0038). An indexed range (tenant,
        thread)."""
        ...

    async def get(self, tenant_id: str, memory_id: str) -> CanonicalMemory | None: ...
    async def get_many(
        self, tenant_id: str, memory_ids: Sequence[str]
    ) -> list[CanonicalMemory]: ...
    async def scope_users(
        self, tenant_id: str, memory_ids: Sequence[str], *, memory_types: Sequence[str]
    ) -> set[str]:
        """The users whose scope anchors one of ``memory_ids`` of ``memory_types``, forgotten
        or not: whose derived data (the profile) a change of those memories touches."""
        ...

    async def visibility_keys(self, tenant_id: str, memory_id: str) -> list[str]: ...
    async def update(self, memory: CanonicalMemory) -> None:
        """Persist content/temporal/evidence/counter changes; bumps ``revision``."""
        ...

    async def candidates(
        self,
        tenant_id: str,
        *,
        scope_key: str,
        normalized_hash: str | None = None,
        subjects: Sequence[str] = (),
        limit: int = 20,
    ) -> list[CanonicalMemory]:
        """Existing CURRENT memories that could be duplicates of a new candidate: same scope
        and (same hash OR a subject stored as one of ``subjects`` - the spellings the
        subject matcher allows - OR among the ``limit`` most recent readings, OR among the
        ``limit`` most recent verbatim turns). The two recent windows are apart because a
        statement's turn is kept beside its reading (ADR 0036): one window over both held half
        as many readings."""
        ...

    async def about_user(
        self,
        tenant_id: str,
        user_id: str,
        *,
        memory_types: Sequence[str],
        limit: int,
        status: TemporalStatus = TemporalStatus.CURRENT,
    ) -> list[CanonicalMemory]:
        """The user's own memories of these types in ``status`` (readable by the user, not an
        agent's private notes about them), newest first."""
        ...

    async def consolidation_facts(
        self,
        tenant_id: str,
        *,
        scope_keys: Sequence[str],
        person_key: str,
        name: str,
        after: datetime | None,
        limit: int,
    ) -> list[CanonicalMemory]:
        """A person's lasting asserted facts in these scopes written after ``after``, oldest
        write first: said by them, about them, or naming them (``name``)."""
        ...

    async def existing_subjects(self, tenant_id: str, subjects: Sequence[str]) -> set[str]:
        """Which of ``subjects`` some memory of the tenant is about."""
        ...

    async def list_scope(
        self,
        tenant_id: str,
        *,
        scope_keys: Sequence[str],
        audience_keys: Sequence[str] = (),
        memory_types: Sequence[str] | None = None,
        current_only: bool = True,
        before: tuple[datetime, str] | None = None,
        limit: int = 200,
    ) -> list[CanonicalMemory]:
        """The memories anchored at one of ``scope_keys``, and those whose audience holds one
        of ``audience_keys`` wherever they are anchored. Newest created first by (created_at,
        memory_id), a keyset that never moves; ``before`` is that keyset of the next page.
        Exactly ``limit`` rows come back unless the scope is exhausted."""
        ...

    async def forget(self, tenant_id: str, memory_id: str) -> bool: ...

    async def forget_many(self, tenant_id: str, memory_ids: Sequence[str]) -> list[str]:
        """``forget`` for a batch, in a fixed number of statements. The ids forgotten: not
        those already forgotten, another tenant's or unknown."""
        ...

    async def lock(self, tenant_id: str, memory_ids: Sequence[str]) -> None:
        """Hold these rows (deleted ones too) for writing until the transaction ends, taken
        in ``memory_id`` order so writers of overlapping rows never wait on each other in a
        cycle; later reads in the transaction see them as the lock found them."""
        ...

    async def is_forgotten(self, tenant_id: str, memory_id: str) -> bool:
        """True when the memory exists but was soft-deleted (forget is idempotent)."""
        ...

    async def mark_indexed(
        self, memory_ids: Sequence[str], *, fingerprint: str, indexed_at: datetime
    ) -> None: ...
    async def list_older_than(
        self, tenant_id: str, *, before: datetime, limit: int = 500
    ) -> list[CanonicalMemory]:
        """Live canonical memories created before ``before``, oldest first (retention)."""
        ...

    async def expire_due(self, *, now: datetime, limit: int = 500) -> list[tuple[str, str]]:
        """Mark memories past ``expires_at`` EXPIRED; returns (tenant_id, memory_id) pairs."""
        ...

    async def list_recent(
        self, *, since: datetime, limit: int = 1000, tenant_id: str | None = None
    ) -> list[CanonicalMemory]:
        """Live CURRENT memories updated at or after ``since``, newest first, in one tenant or
        across all of them (periodic jobs discover the scopes with fresh activity)."""
        ...

    async def reflection_pending(
        self, *, limit: int = 1000, tenant_id: str | None = None
    ) -> list[CanonicalMemory]:
        """Oldest live source revisions not yet successfully considered for reflection."""
        ...

    async def mark_reflected(self, sources: Sequence[CanonicalMemory], *, at: datetime) -> None:
        """Record exact considered revisions without modifying facts or index revisions."""
        ...

    async def related(
        self,
        tenant_id: str,
        *,
        scope_key: str,
        subject: str,
        exclude: Sequence[str] = (),
        limit: int = 8,
        owner_principal: str | None = None,
        visibility_keys: Sequence[str] | None = None,
        include_derived: bool = True,
        include_verbatim: bool = False,
    ) -> list[CanonicalMemory]:
        """CURRENT memories about ``subject`` in one scope, newest first (reflection and
        connections); bounded by ``limit``."""
        ...

    async def bump_access(self, tenant_id: str, memory_ids: Sequence[str], *, at: datetime) -> int:
        """Record recall hits: ``access_count + 1`` and ``last_accessed_at``; no revision bump,
        no re-index."""
        ...

    async def list_idle(
        self, *, idle_before: datetime, limit: int = 500, tenant_id: str | None = None
    ) -> list[CanonicalMemory]:
        """CURRENT memories neither updated nor accessed since ``idle_before`` (forgetting)."""
        ...

    async def set_status(
        self, tenant_id: str, memory_id: str, status: TemporalStatus, *, now: datetime
    ) -> bool:
        """Change the temporal status (archive / restore) and mark the row for re-indexing."""
        ...
