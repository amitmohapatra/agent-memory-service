"""Search: ranked items for a query, in the one shape ``POST /v1/recall`` and the
``memory_search`` agent tool both return.

An item is ``{id, kind, text, observed_on, citation, document_id?, page?}``: what a caller
needs to use a result and cite it, nothing else. Ranking detail (scores, retrievers,
attributes) is attached only when asked for (``debug``).

Kinds: ``memory`` (what was learned or stated), ``chunk`` (document passages), ``summary``
(document summaries), ``episode`` (earlier conversations, one per thread: its summary and a
digest of what followed, across every thread the caller's user owns in the request's
workspace) and ``message`` (the messages of this conversation and of the user's earlier ones
in the request's workspace, this conversation's first; another user's are never read, nor a
deleted conversation's) and ``fact`` (the relations the knowledge graph holds of what the
query names: "Coach tote short_at store 12"; found by the names in the query, where the query
is one the graph is read for). A time range keeps only what was observed within it, and it filters
before anything is ranked: the store applies it to memories, and a message outside it is never
scored.

``order``: a search is by meaning unless it says otherwise. ``newest`` or ``oldest`` reads the
messages by when they were said instead - "my last question", "the first thing I asked", "your
last answer" are questions about order, which no ranking by shared words answers (asked "what
was the last thing you answered?" in a new conversation, the ranking returned the user's first
message). Messages only; the query is not read; ``said_by`` keeps one speaker's and ``here``
this conversation's.

``earlier_chats`` is the pushed context's read of the same messages (ADR 0044): what the
assistant answered in the user's earlier conversations, for a question that points to one.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.context_bundle import EarlierChatLine
from memory_service.domain.conversation import Message
from memory_service.domain.enums import (
    MessageKind,
    MessageRole,
    QueryType,
    StatementKind,
    TemporalStatus,
)
from memory_service.domain.graph import BOOKKEEPING_LAYERS, layer_for
from memory_service.domain.memory import (
    VERBATIM_TURN,
    CanonicalMemory,
    resolved_dates,
    speaker_of,
    statement_kind_of,
)
from memory_service.domain.profile import PROFILE_MEMORY_TYPES
from memory_service.domain.text import SENTENCE_BREAK
from memory_service.modules.context.window import steps_list, turns, units
from memory_service.modules.conversation.service import ConversationService
from memory_service.modules.llm.assist import LLMAssist
from memory_service.modules.memory.replacement import anchors, relate
from memory_service.modules.rag.indexer import episode_id
from memory_service.modules.retrieval.engine import (
    Candidate,
    ObservedRange,
    PointInTime,
    RetrievalEngine,
    RetrievalResult,
)
from memory_service.modules.retrieval.router import points_to_earlier_chat
from memory_service.ports.repositories import Neighbour
from memory_service.ports.uow import UnitOfWork, UnitOfWorkFactory

SearchKind = Literal["memory", "chunk", "summary", "episode", "message", "fact", "belief"]
#: The kinds the index holds. A ``fact`` is no record of it: the knowledge graph gives the
#: relations of what the query names, beside whatever the index is searched for.
_INDEXED: Final = ("chunk", "memory", "summary", "episode", "belief")
#: How a search orders what it returns: by meaning, or the messages by when they were said.
Order = Literal["relevance", "newest", "oldest"]
#: Whose messages a search by time keeps.
Speaker = Literal["user", "assistant"]
_ROLES: Final = {"user": MessageRole.USER, "assistant": MessageRole.ASSISTANT}
#: What a search reads when the caller names no kinds. The order is the order the engine
#: interleaves the per-kind rankings in, so document passages lead (as /v1/recall always did).
DEFAULT_KINDS: Final[tuple[SearchKind, ...]] = ("chunk", "memory")
#: How many messages a search by time returns when no limit is given.
DEFAULT_BY_TIME: Final = 8
#: The newest messages of the thread one search scores (an indexed, bounded read).
HISTORY_SCAN: Final = 200
#: The newest messages of the user's earlier conversations that share a word with the query
#: one search scores (a time range moves the window: the bound applies within it), read from
#: the user's most recently active threads (every message appended makes its thread active).
OWNED_SCAN: Final = 200
OWNED_THREADS: Final = 100
#: The most messages read back from an earlier answer for the turn it ends (its question,
#: calls and results: a turn of 30 calls fits).
TURN_SCAN: Final = 64
#: The query's longest words the database filters earlier conversations by.
OWNED_WORDS: Final = 16
_WORD: Final = re.compile(r"\w+")
#: The kinds that carry what was said as said: marked when a later statement replaced it.
_SAID: Final = frozenset({"message", "episode"})
#: the user's newest profile memories read to tell a superseded value, and a conversation's
#: first messages read to tell whether it said anything else
_PROFILE_READ: Final = 200
_EPISODE_READ: Final = 50
#: The most of the assistant's earlier answers a pushed context carries for a question that
#: points to an earlier chat, and the share of the best answer's score one needs to be kept: a
#: line that shares only the question's commonest words with it is not what was asked about.
EARLIER_CHAT_LINES: Final = 3
EARLIER_CHAT_SHARE: Final = 0.5
#: Characters of one such answer: a longer one keeps its start and its end (a worked-out
#: answer states what it computes first and its result last).
EARLIER_CHAT_CHARS: Final = 1000
#: What a context carries beyond those pinned lines, only from the token budget its memories
#: leave (``builder._roomier``), so the pinned sections and the memories are what they are
#: without it: of a long answer the passage the question's words fall in, in place of its two
#: ends (:func:`_passage`), within the same cap and then within ``EARLIER_CHAT_MORE_CHARS``;
#: and further answers within the same share of the best, up to ``EARLIER_CHAT_MORE_LINES``
#: in all, read from the newest ``EARLIER_CHAT_SCAN`` messages that share a word with the
#: question instead of the newest ``OWNED_SCAN``. Measured on 51 LongMemEval questions whose
#: answer is in an assistant's reply of a conversation of about 490 messages: the reply
#: asked about was older than the newest 200 on 12 of them, and longer than the cap on 26.
EARLIER_CHAT_MORE_LINES: Final = 6
EARLIER_CHAT_MORE_CHARS: Final = 3000
EARLIER_CHAT_SCAN: Final = 1000


class EarlierAnswer(EarlierChatLine):
    """An earlier answer as :meth:`Searcher.earlier_chats` returns it: the line a context pins
    (the answer's two ends within the cap) and, beside it, what a context may carry in its
    place from the room its memories leave: the ``passage`` the question's words fall in,
    within the same cap, and a ``fuller`` one. ``further``: an answer beyond the pinned ones,
    carried only from that room. Not part of what a context carries."""

    passage: str = Field(default="", exclude=True)
    fuller: str = Field(default="", exclude=True)
    further: bool = Field(default=False, exclude=True)


class SearchItem(BaseModel):
    """One result: enough to use it and cite it."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(
        description="The item's id (mem_..., chk_..., a summary or a message id): what to "
        "cite and to fetch."
    )
    kind: SearchKind = Field(
        description="What the item is: memory (something learned or stated), chunk (a "
        "document passage), summary (a document summary), episode (an earlier conversation "
        "of this user), message (what was said, here or in an earlier conversation), fact "
        "(a relation the knowledge graph holds) or belief (what memory concluded about a "
        "person from what was said, current values only)."
    )
    text: str = Field(description="The item's text (clipped for long passages).")
    observed_on: str | None = Field(
        default=None, description="the day it was observed (YYYY-MM-DD), when known"
    )
    document_id: str | None = Field(
        default=None, description="The document it comes from, for a chunk or a summary."
    )
    page: int | None = Field(
        default=None,
        description="The 1-based page of the document it is on, when the document has pages.",
    )
    thread_id: str | None = Field(
        default=None,
        description="the conversation an episode is, or a message is in (its messages: "
        "/v1/threads)",
    )
    said_at: str | None = Field(
        default=None,
        description="for a message: when it was said, to the second, with its zone (RFC 3339)",
    )
    here: bool | None = Field(
        default=None,
        description="for a message: true when it is from the conversation the search is made "
        "from, false when from another; absent when the search names no conversation",
    )
    superseded: bool | None = Field(
        default=None,
        description="true when a later statement replaced or corrected what this says: a "
        "memory, the message that said it, an assistant reply the user's next message "
        "corrected, or an earlier conversation that holds nothing else of what its speaker "
        "said. Use the newer value; observed_on says when each was said.",
    )
    speaker: str | None = Field(
        default=None,
        description="who said it: the person's id, or assistant for an agent's reply (for "
        "a memory read from a message, who said the message) - whose it is",
    )
    dates: str | None = Field(
        default=None,
        description="the relative dates the text names, resolved against the day it was said "
        "('yesterday = 2023-05-07; last week = 2023-04-24..2023-04-30')",
    )
    before: str | None = Field(
        default=None,
        description="for a turn of a conversation: the turn it replies to (speaker: text), "
        "when the reader may read it - what 'yes', 'we' or 'that one' refers to",
    )
    after: str | None = Field(
        default=None,
        description="for a turn of a conversation: the reply to it (speaker: text), when the "
        "reader may read it - the answer to a question it asked, what came of it",
    )
    debug: dict[str, Any] | None = Field(
        default=None, description="ranking detail; only with debug=true"
    )


@dataclass
class SearchResult:
    items: list[SearchItem]
    query_type: QueryType
    diagnostics: dict[str, Any] = field(default_factory=dict)
    retrieval: RetrievalResult | None = None


def _words(text: str) -> set[str]:
    """Word tokens in any script (``\\w`` is Unicode-aware), casefolded."""
    return {w for w in _WORD.findall(text.casefold()) if len(w) > 1}


def _index_kinds(kinds: Sequence[str]) -> tuple[str, ...]:
    """What the index is searched for when a caller asks for ``kinds``: those it holds; and,
    for ``fact``, passages and memories too - the graph's relations come with a search of
    both (the engine's source contract), and the caller is given only the kinds it named."""
    indexed = [k for k in kinds if k in _INDEXED]
    if "fact" in kinds:
        indexed = list(dict.fromkeys(["chunk", "memory", *indexed]))
    return tuple(indexed)


def _asked_for(candidate: Candidate, wanted: set[SearchKind]) -> bool:
    """Whether a search for ``wanted`` returns ``candidate``: its kind is one of them, and a
    fact says something of what it names - not where a name appears or which tool touched it
    (``BOOKKEEPING_LAYERS``: "u1 mentions Dana"), which the graph keeps for its own
    traversal and a reader learns nothing from."""
    if candidate.kind not in wanted:
        return False
    if candidate.kind != "fact":
        return True
    return layer_for(str(candidate.payload.get("predicate") or "")) not in BOOKKEEPING_LAYERS


def default_kinds(query: str) -> tuple[SearchKind, ...]:
    """What a search reads when its caller (the model) names no kinds: what was said, too,
    when the question points to an earlier chat (ADR 0044) - the assistant's own answers are
    nowhere else."""
    return (*DEFAULT_KINDS, "message") if points_to_earlier_chat(query) else DEFAULT_KINDS


def _weights(wanted: set[str], said: Sequence[set[str]]) -> dict[str, float]:
    """Each query word's inverse document frequency over the messages read: a word most of
    them share ("the", "what") says little about which one was meant."""
    n = len(said)
    return {w: math.log(1 + (n + 1) / (1 + sum(w in words for words in said))) for w in wanted}


def _ends(text: str, chars: int) -> str:
    """``text``, or its start and its end within ``chars``."""
    if len(text) <= chars:
        return text
    half = (chars - 3) // 2
    return f"{text[:half].rstrip()} … {text[-half:].lstrip()}"


def _passage(text: str, weight: dict[str, float], chars: int) -> str:
    """``text``, or within ``chars`` the sentences of it the question's words fall in: the
    ones holding the heaviest of them first (``weight``: :func:`_weights`), then the earliest,
    whole, in the answer's own order, with what is left out marked. An answer that is one long
    sentence keeps its two ends (:func:`_ends`)."""
    if len(text) <= chars:
        return text
    parts = [p.strip() for p in SENTENCE_BREAK.split(text) if p.strip()]
    heaviest = sorted(
        range(len(parts)),
        key=lambda i: (-sum(weight.get(w, 0.0) for w in _words(parts[i])), i),
    )
    kept: set[int] = set()
    room = chars - 4  # the marks at both ends
    for i in heaviest:
        if len(parts[i]) + 3 <= room:
            kept.add(i)
            room -= len(parts[i]) + 3
    if not kept:
        return _ends(text, chars)
    out: list[str] = []
    last = -1
    for i in sorted(kept):
        if i != last + 1:
            out.append("…")
        out.append(parts[i])
        last = i
    if last != len(parts) - 1:
        out.append("…")
    return " ".join(out)


def _answers(
    wanted: set[str], read: Sequence[Message], words: Mapping[str, set[str]]
) -> tuple[list[Message], dict[str, float]]:
    """The assistant's messages of ``read`` within :data:`EARLIER_CHAT_SHARE` of the one that
    best matches the query, best first (the newest among equals), and the query words'
    weights over ``read``. ``words``: each message's words by its id, read once for both of
    a section's readings (its newest and its further messages)."""
    said = [words[m.message_id] for m in read]
    weight = _weights(wanted, said)
    answers = [
        (n, m)
        for n, m in (
            (sum(weight[w] for w in wanted & s), m) for s, m in zip(said, read, strict=True)
        )
        if n and m.role is MessageRole.ASSISTANT
    ]
    answers.sort(key=lambda nm: (-nm[0], -nm[1].occurred_at.timestamp()))
    best = answers[0][0] if answers else 0.0
    return [m for n, m in answers if n >= EARLIER_CHAT_SHARE * best], weight


def _day(raw: Any) -> str | None:
    return str(raw)[:10] if raw else None


def _clip(text: str, chars: int | None) -> str:
    return text if chars is None or len(text) <= chars else text[:chars] + "…"


def candidate_item(c: Candidate, *, debug: bool, text_chars: int | None = None) -> SearchItem:
    page = c.payload.get("page")
    return SearchItem(
        id=c.record_id,
        kind=cast(SearchKind, c.kind),
        text=_clip(c.text, text_chars),
        observed_on=_day(c.payload.get("observed_at")),
        document_id=c.payload.get("document_id"),
        page=int(page) if isinstance(page, int | float) else None,
        thread_id=c.payload.get("thread_id") if c.kind == "episode" else None,
        speaker=speaker_of(c.payload.get("subject"), c.payload.get("owner_principal"))
        if c.kind == "memory"
        else None,
        dates=resolved_dates(c.payload.get("dated_mentions")) or None,
        superseded=True
        if c.kind == "memory"
        and (c.payload.get("current") is False or c.payload.get("earlier_value"))
        else None,
        debug={
            "score": c.score,
            "retrievers": c.retrievers,
            "representation": c.representation.value,
            "section_path": c.payload.get("section_path"),
            "expanded_from": c.expanded_from,
            "expansion_edge": c.expansion_edge,
            "memory_type": c.payload.get("memory_type"),
            "subject": c.payload.get("subject"),
            "predicate": c.payload.get("predicate"),
        }
        if debug
        else None,
    )


def _message_item(
    m: Message,
    overlap: float,
    *,
    asking: str | None,
    debug: bool,
    text_chars: int | None,
) -> SearchItem:
    """``m`` as a search item: when it was said, and whether it is from the conversation
    ``asking`` (none: not said)."""
    return SearchItem(
        id=m.message_id,
        kind="message",
        text=_clip(f"{m.role.value}: {m.content}", text_chars),
        observed_on=m.occurred_at.date().isoformat(),
        said_at=m.occurred_at.isoformat(),
        here=m.thread_id == asking if asking else None,
        thread_id=m.thread_id,
        debug={"overlap": round(overlap, 3), "sequence": m.sequence} if debug else None,
    )


def _scored(wanted: set[str], read: Sequence[Message]) -> list[tuple[float, Message]]:
    """Each message with the weight of the query words it shares (:func:`_weights`)."""
    said = [_words(m.content) for m in read]
    weight = _weights(wanted, said)
    return [
        (sum(weight[w] for w in wanted & words), m) for words, m in zip(said, read, strict=True)
    ]


def _names_what(reply: str, change: CanonicalMemory) -> bool:
    """The change is of a thing the reply names: a name or an identifier both carry."""
    relation = relate(anchors(change.content, change.lang or None), anchors(reply))
    return (relation.shared_name or relation.shared_id) and not relation.apart


def _said_in(turns: Sequence[CanonicalMemory]) -> set[str]:
    """The messages ``turns`` were taken from."""
    return {e.message_id for m in turns for e in m.evidence if e.message_id}


async def _profile_values_moved_on(uow: UnitOfWork, tenant_id: str, user_id: str) -> set[str]:
    """The messages that said a profile value of the user a later one superseded, less those
    that also said one still current."""
    kinds = [t.value for t in PROFILE_MEMORY_TYPES]
    gone = await uow.memories.about_user(
        tenant_id,
        user_id,
        memory_types=kinds,
        limit=_PROFILE_READ,
        status=TemporalStatus.SUPERSEDED,
    )
    moved = _said_in([m for m in gone if m.temporal.superseded_by])
    if not moved:
        return moved
    live = await uow.memories.about_user(
        tenant_id, user_id, memory_types=kinds, limit=_PROFILE_READ
    )
    return moved - _said_in(live)


async def _said_only(uow: UnitOfWork, tenant_id: str, thread: str, moved: set[str]) -> bool:
    """Every message the user said in ``thread`` is one of ``moved``."""
    messages = await uow.messages.list_after(
        tenant_id, thread, after_sequence=0, limit=_EPISODE_READ
    )
    users = [m.message_id for m in messages if m.role is MessageRole.USER]
    return bool(users) and all(m in moved for m in users)


def _replaced_items(
    replaced: Sequence[CanonicalMemory], live: Sequence[CanonicalMemory]
) -> set[str]:
    """The search item ids that say only what was replaced, from the verbatim turns of their
    threads: a message none of whose turns is still live, and an episode (its id is
    ``episode_id(thread)``) of a thread in which no person whose words were replaced has a
    live turn left."""
    speakers = {(m.scope.thread_id, m.owner_principal) for m in replaced}
    still = {t for t, _ in speakers & {(m.scope.thread_id, m.owner_principal) for m in live}}
    ended = {t for t, _ in speakers if t and t not in still}
    return (_said_in(replaced) - _said_in(live)) | {episode_id(t) for t in ended}


def _within(when: datetime, observed: ObservedRange | None) -> bool:
    if observed is None:
        return True
    start, end = observed
    return (start is None or when >= start) and (end is None or when <= end)


class Searcher:
    def __init__(
        self,
        uow_factory: UnitOfWorkFactory,
        engine: RetrievalEngine,
        conversation: ConversationService,
        assist: LLMAssist,
    ) -> None:
        self.uow_factory = uow_factory
        self.engine = engine
        self.conversation = conversation
        self.assist = assist

    async def search(
        self,
        ctx: MemoryExecutionContext,
        query: str,
        *,
        kinds: Sequence[SearchKind] = DEFAULT_KINDS,
        limit: int | None,
        observed: ObservedRange | None = None,
        at: PointInTime | None = None,
        document_ids: Sequence[str] | None = None,
        debug: bool = False,
        text_chars: int | None = None,
        order: Order = "relevance",
        said_by: str | None = None,
        here: bool = False,
    ) -> SearchResult:
        if order != "relevance":
            return await self._by_time(
                ctx,
                order,
                _role(said_by),
                here,
                observed,
                limit or DEFAULT_BY_TIME,
                debug=debug,
                text_chars=text_chars,
            )
        wanted: set[SearchKind] = set(kinds)
        ranked = [k for k in kinds if k != "message"]
        items: list[SearchItem] = []

        async def ranked_search() -> RetrievalResult | None:
            if not ranked:
                return None
            async with self.assist.reading(ctx):
                return await self.engine.retrieve(
                    ctx,
                    query,
                    limit=limit,
                    kinds=_index_kinds(ranked),
                    document_ids=document_ids,
                    observed=observed,
                    at=at,
                    subject=_subject(ctx, said_by),
                )

        async def history() -> list[tuple[SearchItem, Message]]:
            if "message" not in wanted:
                return []
            return await self._messages(ctx, query, observed, debug=debug, text_chars=text_chars)

        # independent reads (the index and the messages): neither waits on the other
        retrieved, said = await asyncio.gather(ranked_search(), history())
        messages = [item for item, _ in said]
        replies = {m.message_id: m for _, m in said if m.role is MessageRole.ASSISTANT}
        if retrieved is not None:
            items = await self._in_workspace(
                ctx,
                [
                    candidate_item(c, debug=debug, text_chars=text_chars)
                    for c in retrieved.candidates
                    if _asked_for(c, wanted)
                ],
            )
        merged = _merged(items, messages, lambda item: _said_by(item, ctx, said_by))
        return SearchResult(
            items=await self._with_neighbours(
                ctx, await self._mark_replaced(ctx, merged[:limit], replies)
            ),
            query_type=retrieved.routed.query_type if retrieved else QueryType.CONVERSATION_HISTORY,
            diagnostics=retrieved.diagnostics if retrieved else {},
            retrieval=retrieved,
        )

    async def _with_neighbours(
        self, ctx: MemoryExecutionContext, items: list[SearchItem]
    ) -> list[SearchItem]:
        """``items`` with each turn of a conversation it holds beside the turn it replies to
        and the reply to it (``before``, ``after``, ``turns_around``), as a reader of the
        conversation has them: a found turn alone ("We went to the Tate Modern together.")
        does not say who "we" are or what came of it."""
        around = await turns_around(
            self.uow_factory,
            ctx,
            [i.id for i in items if i.kind == "memory"],
            lambda: self.engine.authz.visibility(ctx),
        )
        return [
            i.model_copy(
                update={"before": neighbour_line(sides[0]), "after": neighbour_line(sides[1])}
            )
            if (sides := around.get(i.id)) is not None
            else i
            for i in items
        ]

    async def _in_workspace(
        self, ctx: MemoryExecutionContext, items: list[SearchItem]
    ) -> list[SearchItem]:
        """``items`` less the earlier conversations (episodes) of another workspace of the
        user: an episode is the user's in every workspace by its key, as their words are
        (ADR 0036), but an earlier chat is recalled in its own workspace only (ADR 0044). One
        indexed read, only when an episode of another thread is among them."""
        other = sorted(
            {t for i in items if i.kind == "episode" and (t := i.thread_id) and t != ctx.thread_id}
        )
        if not other or not ctx.user_id:
            return items
        async with self.uow_factory() as uow:
            kept = await uow.threads.owned_in(ctx.tenant_id, ctx.user_id, ctx.workspace_id, other)
        return [
            i
            for i in items
            if i.kind != "episode" or i.thread_id in kept or i.thread_id == ctx.thread_id
        ]

    async def _mark_replaced(
        self, ctx: MemoryExecutionContext, items: list[SearchItem], replies: dict[str, Message]
    ) -> list[SearchItem]:
        """``items`` with what a later statement of the user replaced or corrected marked
        ``superseded``, as a replaced memory already is (ADR 0038): a message whose verbatim
        turn was replaced (every piece of a long one), an earlier conversation in which every
        verbatim turn of each person whose words were replaced there was, and an assistant's
        reply the user's next message corrected ("No, it's 55 Nm"). A conversation that also
        said something still current is not marked: it still answers."""
        threads = sorted({i.thread_id for i in items if i.kind in _SAID and i.thread_id})
        shown = [replies[i.id] for i in items if i.id in replies]
        if not threads:
            return items
        async with self.uow_factory() as uow:
            stale = await self._replaced(uow, ctx.tenant_id, threads)
            stale |= await self._corrected(uow, ctx.tenant_id, shown)
            stale |= await self._moved_on(uow, ctx, [i for i in items if i.id not in stale])
        return [i.model_copy(update={"superseded": True}) if i.id in stale else i for i in items]

    @staticmethod
    async def _moved_on(
        uow: UnitOfWork, ctx: MemoryExecutionContext, items: list[SearchItem]
    ) -> set[str]:
        """The messages, and the conversations, that said only a value of the user's profile
        a later one superseded ("I live in Seattle", then "I moved to Austin"). Such a
        statement is kept for the user, not the conversation, and no turn of it verbatim, so
        the threads' turns cannot tell (``_replaced``). Two indexed reads of the user's profile
        memories, a third of the threads' live turns and one per conversation shown, only when
        a superseded value is found."""
        said = [i for i in items if i.kind in _SAID and i.thread_id]
        if not said or not ctx.user_id:
            return set()
        moved = await _profile_values_moved_on(uow, ctx.tenant_id, ctx.user_id)
        if not moved:
            return set()
        threads = sorted({str(i.thread_id) for i in said})
        moved -= _said_in(await uow.memories.verbatim_turns(ctx.tenant_id, threads, replaced=False))
        out = {i.id for i in said if i.kind == "message" and i.id in moved}
        for thread in sorted({str(i.thread_id) for i in said if i.kind == "episode"}):
            if await _said_only(uow, ctx.tenant_id, thread, moved):
                out.add(episode_id(thread))
        return out

    @staticmethod
    async def _replaced(uow: UnitOfWork, tenant_id: str, threads: list[str]) -> set[str]:
        """The message and episode ids of ``threads`` that say only what was replaced: one
        indexed read, and a second only when the first finds a replacement."""
        replaced = await uow.memories.verbatim_turns(tenant_id, threads, replaced=True)
        if not replaced:
            return set()
        held = sorted({t for m in replaced if (t := m.scope.thread_id)})
        return _replaced_items(
            replaced, await uow.memories.verbatim_turns(tenant_id, held, replaced=False)
        )

    @staticmethod
    async def _corrected(uow: UnitOfWork, tenant_id: str, replies: list[Message]) -> set[str]:
        """The ``replies`` the next message of their conversation corrects: a turn of the
        user the statement labeller read as a CORRECTION (ADR 0037: "No, it's 55 Nm", "That's
        out of date ..."), or as a LIFECYCLE change of a thing the reply names ("We retired
        the Helpdesk Tool" after "Unlock it in the Helpdesk Tool"). The changes of the
        replies' threads are one indexed read; each reply's next message one more, only when
        its thread holds a change."""
        if not replies:
            return set()
        threads = sorted({m.thread_id for m in replies})
        turns = await uow.memories.verbatim_turns(tenant_id, threads)
        kinds = [statement_kind_of(t.system_metadata) for t in turns]
        fixes = _said_in(
            [t for t, k in zip(turns, kinds, strict=True) if k is StatementKind.CORRECTION]
        )
        ended = {
            e.message_id: t
            for t, k in zip(turns, kinds, strict=True)
            if k is StatementKind.LIFECYCLE
            for e in t.evidence
            if e.message_id
        }
        out: set[str] = set()
        for reply in replies:
            if not fixes and not ended:
                break
            after = await uow.messages.list_after(
                tenant_id, reply.thread_id, after_sequence=reply.sequence, limit=1
            )
            if not after or after[0].role is not MessageRole.USER:
                continue
            nxt = after[0].message_id
            if nxt in fixes or (nxt in ended and _names_what(reply.content, ended[nxt])):
                out.add(reply.message_id)
        return out

    async def _by_time(
        self,
        ctx: MemoryExecutionContext,
        order: Order,
        said_by: Speaker | None,
        here: bool,
        observed: ObservedRange | None,
        limit: int,
        *,
        debug: bool,
        text_chars: int | None,
    ) -> SearchResult:
        """The visible messages by when they were said, the newest or the oldest first: of
        this conversation (``here``, or a caller with no user) or of every conversation the
        caller's user owns in the request's workspace, this one included. Another user's are
        never read, nor a conversation the caller may not read."""
        since, until = observed or (None, None)
        own = None if here else ctx.user_id
        async with self.uow_factory() as uow:
            if own is None:
                if not ctx.thread_id or await uow.threads.get(ctx.tenant_id, ctx.thread_id) is None:
                    return SearchResult(items=[], query_type=QueryType.CONVERSATION_HISTORY)
                await self.conversation.authz.require(ctx, "can_read", "thread", ctx.thread_id)
            read = await uow.messages.by_time(
                ctx.tenant_id,
                thread_id=ctx.thread_id if own is None else None,
                owner_user_id=own,
                workspace_id=ctx.workspace_id,
                newest=order == "newest",
                limit=limit,
                threads=OWNED_THREADS,
                role=_ROLES[said_by].value if said_by else None,
                since=since,
                until=until,
            )
        items = [
            _message_item(m, 0.0, asking=ctx.thread_id, debug=debug, text_chars=text_chars)
            for m in read
        ]
        replies = {m.message_id: m for m in read if m.role is MessageRole.ASSISTANT}
        return SearchResult(
            items=await self._mark_replaced(ctx, items, replies),
            query_type=QueryType.CONVERSATION_HISTORY,
        )

    async def _messages(
        self,
        ctx: MemoryExecutionContext,
        query: str,
        observed: ObservedRange | None,
        *,
        debug: bool,
        text_chars: int | None,
    ) -> list[tuple[SearchItem, Message]]:
        """The visible messages sharing words with the query, most shared first, each with
        the message it is (its role and place in the conversation): this
        thread's newest, then the newest of the user's earlier conversations (newest first
        among equals); every message when the query shares nothing with any. Without a user,
        this thread's only."""
        wanted = _words(query)
        # independent reads: this thread and the user's earlier ones
        here, owned = await asyncio.gather(self._thread(ctx), self._owned(ctx, wanted, observed))
        earlier = [m for m in owned if m.thread_id != ctx.thread_id]
        read = [
            m
            for m in (*here, *earlier)
            if m.kind is MessageKind.VISIBLE and _within(m.occurred_at, observed)
        ]
        scored = _scored(wanted, read)
        hits = [(n, m) for n, m in scored if n] or scored

        def order(nm: tuple[float, Message]) -> tuple[float, bool, float]:
            shared, m = nm
            other = m.thread_id != ctx.thread_id
            # a thread's own order is its sequence; across threads, when it was said
            return (-shared, other, -(m.occurred_at.timestamp() if other else m.sequence))

        hits.sort(key=order)
        return [
            (_message_item(m, n, asking=ctx.thread_id, debug=debug, text_chars=text_chars), m)
            for n, m in hits
        ]

    async def earlier_chats(self, ctx: MemoryExecutionContext, query: str) -> list[EarlierChatLine]:
        """What the assistant answered in the user's earlier conversations of this workspace
        that best matches ``query`` (ADR 0044): at most :data:`EARLIER_CHAT_LINES`, each
        within :data:`EARLIER_CHAT_SHARE` of the best, best first, each with when and in
        which conversation it was said and whether the user's next message corrected it; then
        the further answers a context adds when it has room (:class:`EarlierAnswer`), read
        from further back. The user's own words there are memories already (ADR 0036): they
        are not repeated. Without a user, none."""
        wanted = _words(query)
        found = await self._owned(ctx, wanted, None, limit=EARLIER_CHAT_SCAN)
        # the pinned lines: from the newest OWNED_SCAN, as a search of the messages reads them
        newest, further = (
            [m for m in rows if m.thread_id != ctx.thread_id and m.kind is MessageKind.VISIBLE]
            for rows in (found[:OWNED_SCAN], found)
        )
        words = {m.message_id: _words(m.content) for m in further}
        pinned = _answers(wanted, newest, words)[0][:EARLIER_CHAT_LINES]
        answers, weight = _answers(wanted, further, words)
        ids = {m.message_id for m in pinned}
        more = [m for m in answers if m.message_id not in ids]
        kept = [*pinned, *more[: EARLIER_CHAT_MORE_LINES - len(pinned)]]
        if not kept:
            return []
        async with self.uow_factory() as uow:
            corrected = await self._corrected(uow, ctx.tenant_id, kept)
            steps = [await self._steps(uow, ctx.tenant_id, m) for m in kept]
        return [
            EarlierAnswer(
                message_id=m.message_id,
                role=m.role,
                text=_ends(m.content, EARLIER_CHAT_CHARS),
                thread_id=m.thread_id,
                said_at=m.occurred_at,
                corrected=m.message_id in corrected,
                steps=made,
                passage=_passage(m.content, weight, EARLIER_CHAT_CHARS),
                fuller=_passage(m.content, weight, EARLIER_CHAT_MORE_CHARS),
                further=m.message_id not in ids,
            )
            for m, made in zip(kept, steps, strict=True)
        ]

    @staticmethod
    async def _steps(uow: UnitOfWork, tenant_id: str, answer: Message) -> str:
        """The steps list of the turn ``answer`` ends (``window.steps_list``, each result
        named by its message: "which tools did you use?", "number 7 on that list"); empty
        when it made no call. One indexed read of its thread, newest first, up to it."""
        read = await uow.messages.list_thread(
            tenant_id,
            answer.thread_id,
            limit=TURN_SCAN,
            before_sequence=answer.sequence + 1,
            include_internal=True,
        )
        found = turns(units(read))
        return steps_list(found[-1], refs=True) if found else ""

    async def _thread(self, ctx: MemoryExecutionContext) -> list[Message]:
        if not ctx.thread_id:
            return []
        async with self.uow_factory() as uow:
            if await uow.threads.get(ctx.tenant_id, ctx.thread_id) is None:
                return []
            return await self.conversation.list_messages(
                uow, ctx, ctx.thread_id, limit=HISTORY_SCAN
            )

    async def _owned(
        self,
        ctx: MemoryExecutionContext,
        wanted: set[str],
        observed: ObservedRange | None,
        *,
        limit: int = OWNED_SCAN,
    ) -> list[Message]:
        """The newest messages of the threads the caller's user owns in the request's
        workspace: the user's own conversations there, which only that user (and the agents
        acting for them) reads. No user, none."""
        if not ctx.user_id:
            return []
        since, until = observed or (None, None)
        async with self.uow_factory() as uow:
            return await uow.messages.owned_recent(
                ctx.tenant_id,
                ctx.user_id,
                workspace_id=ctx.workspace_id,
                limit=limit,
                threads=OWNED_THREADS,
                words=sorted(wanted, key=lambda w: (-len(w), w))[:OWNED_WORDS],
                since=since,
                until=until,
            )


def _merged(
    items: Sequence[SearchItem], messages: Sequence[SearchItem], keep: Callable[[SearchItem], bool]
) -> list[SearchItem]:
    """The ranked items and the messages interleaved by rank, those ``keep`` accepts."""
    return [
        item
        for pair in itertools.zip_longest(items, messages)
        for item in pair
        if item is not None and keep(item)
    ]


def _role(said_by: str | None) -> Speaker | None:
    """``said_by`` as a role, for a search by time: only ``user`` and ``assistant`` are."""
    if said_by in (None, "user", "assistant"):
        return cast(Speaker | None, said_by)
    raise ValueError("with order newest or oldest, said_by is user or assistant")


def _subject(ctx: MemoryExecutionContext, said_by: str | None) -> str | None:
    """The subject a ranked search keeps for ``said_by``: the person asking for ``user``,
    another person by their id; none for ``assistant`` (an agent's reply is its user's
    subject), which ``_said_by`` keeps."""
    if said_by is None or said_by == "assistant":
        return None
    return f"user:{ctx.user_id if said_by == 'user' else said_by}"


def _said_by(item: SearchItem, ctx: MemoryExecutionContext, said_by: str | None) -> bool:
    """Whether ``item`` was said by ``said_by``: the person asking for ``user``, the
    assistant, or another person by their id; anything when no one is named."""
    if said_by is None:
        return True
    return item.speaker == (ctx.user_id if said_by == "user" else said_by)


async def turns_around(
    uow_factory: UnitOfWorkFactory,
    ctx: MemoryExecutionContext,
    memory_ids: Sequence[str],
    visibility: Callable[[], Awaitable[Any]],
) -> dict[str, tuple[Neighbour | None, Neighbour | None]]:
    """Of ``memory_ids``, each turn kept as said with the turn it replies to and the reply to
    it (``before``, ``after``), each only when the reader may read it (``visibility``, read
    only when a neighbour is found); empty when no turn has either. Two indexed reads."""
    if not memory_ids:
        return {}
    async with uow_factory() as uow:
        said_as, prior = _turns_of(await uow.memories.get_many(ctx.tenant_id, list(memory_ids)))
        before, after = await uow.memories.turns_around(
            ctx.tenant_id,
            said=sorted({p for p in prior.values() if p}),
            replying_to=sorted({s for s in said_as.values() if s}),
        )
    if not before and not after:
        return {}
    allowed = await visibility()

    def readable(n: Neighbour | None) -> Neighbour | None:
        return n if n is not None and allowed.allows(ctx.tenant_id, n.keys) else None

    return {
        mid: (
            readable(before.get(prior.get(mid) or "")),
            readable(after.get(said_as.get(mid) or "")),
        )
        for mid in said_as
    }


def neighbour_line(neighbour: Neighbour | None) -> str | None:
    """A neighbour turn as a reader is shown it: who said it, and what."""
    if neighbour is None:
        return None
    return f"{neighbour.speaker}: {neighbour.text}" if neighbour.speaker else neighbour.text


def _turns_of(
    found: Sequence[CanonicalMemory],
) -> tuple[dict[str, str | None], dict[str, str | None]]:
    """Of ``found``, the turns kept as said: what each was said as, and the turn each replies
    to (``preceding_turn``), by memory id."""
    turns = [m for m in found if (m.system_metadata or {}).get("category") == VERBATIM_TURN]
    said = {m.memory_id: _said_as(m) for m in turns}
    prior = {
        m.memory_id: ((m.system_metadata or {}).get("preceding_turn") or {}).get("source_id")
        for m in turns
    }
    return said, prior


def _said_as(memory: CanonicalMemory) -> str | None:
    """The message (or observation) a turn kept as said is: what the next turn's preceding
    turn names (``preceding_turn.source_id``)."""
    for ref in memory.evidence:
        if ref.message_id or ref.source_id:
            return ref.message_id or ref.source_id
    return None
