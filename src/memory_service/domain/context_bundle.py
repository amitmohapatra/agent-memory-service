"""ContextBundle: what an application receives to answer the current turn.

Built by the thin ContextBuilder from scope-filtered retrieval results. Follows the
context-engineering discipline: write / select / compress / isolate. It never contains
everything; it contains bounded, ranked, provenance-carrying evidence.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from memory_service.domain.conversation import MessageToolCall
from memory_service.domain.enums import (
    EvidenceStatus,
    MessageRole,
    QueryType,
    Representation,
    WindowFormat,
)
from memory_service.domain.evidence import EvidenceRef
from memory_service.domain.grounding import GroundingReport
from memory_service.domain.memory import (
    aggregate_statement,
    resolved_dates,
    speaker_of,
    unverified_representation,
)
from memory_service.domain.predicates import is_multi_valued
from memory_service.domain.tools import SkillView, ToolCandidate, ToolHints

#: What ``missing_sections`` may name, in the order it lists them: the parts of a context that
#: can be cut at its deadline, each by the name a caller reads it under (a ``profile`` block,
#: or a field of the full form). ``memories`` is everything ranked for the question - the
#: memories, their earlier values, graph facts and summaries - and is named too when only the
#: follow-up search was cut (the first ranking is in the context); ``knowledge`` the document
#: passages ranked with them. The API's schema takes this type; the tuple is its values.
MissingSection = Literal["standing_rules", "memories", "knowledge", "earlier_chats", "tools"]
MISSING_SECTIONS: tuple[MissingSection, ...] = get_args(MissingSection)
#: The parts whose absence leaves the read of memory for the question incomplete: a context
#: answered without them is INCOMPLETE, never COMPLETE (not all was read) and never
#: INSUFFICIENT (nothing read is not nothing held).
RANKED_SECTIONS: frozenset[MissingSection] = frozenset({"memories", "knowledge"})
#: The native graph's link between a memory's speaker and an entity it names.
MENTIONS = "mentions"
#: Tool candidates the rendered Tools section shows (the next step is shown even past it).
TOOLS_SHOWN_MAX = 3
#: The confidence from which a hinted tool is taken to answer the question: memory's own
#: evidence status is then not shown (an INSUFFICIENT drove the model to search memory in
#: loops on questions its tools answer).
TOOL_ANSWERS_CONFIDENCE = 0.5
#: The heading the rendered context gives the evidence status. The status is about what
#: long-term memory holds for the question (memories, documents, graph facts) and nothing
#: else: it was "Evidence status", and an INSUFFICIENT under it read as "nothing to answer
#: from" to a model whose own conversation held the answer (a follow-up asking where the
#: previous answer came from was answered "I do not know").
EVIDENCE_HEADING = "Evidence status (long-term memory)"
#: The heading of the user's pinned profile (rules, preferences, about the user). A caller
#: keys on it: the harness adds its note on using remembered rules only under it.
PROFILE_HEADING = "Profile"
#: How a tool hint or a learned skill's step says a standing rule of the user forbids it.
_FORBIDDEN = "a standing rule of the user forbids {tool} here"

#: What produced ``ContextItem.score``; the scales are not comparable across kinds.
ScoreKind = Literal["fusion", "exact"]
#: Handle prefix -> the bundle list it numbers (``ContextBundle.handles``).
#: What each handle is (keyed as ``HANDLE_PREFIXES``), said in a context's legend.
HANDLE_MEANINGS: dict[str, str] = {
    "m": "a memory: something said or learned",
    "f": "a fact from the knowledge graph",
    "s": "a summary",
    "d": "a passage of a document",
    "h": "an earlier value, since replaced",
}
#: The heading of a context's legend: how to read what it shows (``legend_section``).
LEGEND_HEADING = "How to read memory"
HANDLE_PREFIXES: dict[str, str] = {
    "m": "memories",
    "f": "graph_facts",
    "s": "summaries",
    "d": "knowledge",
    "h": "history",
}


class ContextItem(BaseModel):
    """One ranked piece of context."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    representation: Representation
    text: str
    #: The raw number the ranking stage produced. Kept for debugging; its meaning depends on
    #: ``score_kind``, so it is *not* comparable between items. Use ``relevance``.
    score: float = 0.0
    #: Comparable across every item in the bundle, 0..1, higher is better. This is the field
    #: to threshold and to show a user.
    relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    #: Where ``score`` came from: a fusion rank score or an exact identifier hit.
    score_kind: ScoreKind = Field(
        default="fusion",
        description=(
            "fusion is rank aggregation; exact is an identifier match."
            " Use relevance to compare across kinds."
        ),
    )
    retrievers: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    citation: str = Field(..., description="stable citation key")
    document_id: str | None = None
    page: int | None = None
    section_path: str | None = Field(default=None, description="e.g. 'Financial Results > EBITDA'")
    expanded_from: str | None = Field(default=None, description="item_id this was expanded from")
    expansion_edge: str | None = Field(default=None, description="PARENT | NEXT | DEFINED_BY | ...")
    token_estimate: int = 0
    attributes: dict[str, Any] = Field(
        default_factory=dict,
        description="structured extras: predicate/subject/object for facts and memories, "
        "fact attributes (period, currency, amount...), contradicts/contributors",
    )


class WindowMessage(BaseModel):
    """One message of the conversation window."""

    model_config = ConfigDict(frozen=True)

    message_id: str
    role: str
    text: str
    #: when it was said
    said_at: datetime | None = None
    #: an ASSISTANT message's tool calls; a TOOL message's call (``WindowFormat.MESSAGES``)
    tool_calls: list[MessageToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    #: what the caller's run record says of the message (``window.RUN_RECORD``), when it
    #: says anything (``WindowFormat.MESSAGES``)
    run_record: dict[str, Any] | None = None


class EarlierChatLine(BaseModel):
    """What the assistant answered in one of the user's earlier conversations, quoted as said
    (ADR 0044): given for a question that points to an earlier chat."""

    model_config = ConfigDict(frozen=True)

    message_id: str
    role: MessageRole
    text: str
    thread_id: str
    said_at: datetime
    #: the user's next message in that conversation corrected it (ADR 0037)
    corrected: bool = False
    #: the steps list of the turn it answered (``modules/context/window.steps_list``, each
    #: result named by its message); empty when that turn made no call
    steps: str = ""


#: The heading the rendered context gives the earlier conversations' lines, and what it says
#: of them: an answer worked out then is what was said then, not a value read now.
EARLIER_CHATS_HEADING = "Earlier conversations"
EARLIER_CHATS_NOTE = (
    "What you answered in this user's earlier conversations, as said then (worked out from "
    "that day's data):"
)


def earlier_chats_section(lines: Sequence[EarlierChatLine]) -> list[str]:
    """The earlier conversations' lines as the context's section, oldest first, each dated
    with its weekday, its conversation and who said it: one line each, then the steps that made
    an answer (indented under it)."""
    if not lines:
        return []
    shown = [
        f"- {c.said_at.date().isoformat()} {c.said_at.strftime('%A')}, conversation "
        f"{c.thread_id}, the {c.role.value.lower()} said: {' '.join(c.text.split())}"
        + (" (corrected by the user's next message: use the correction)" if c.corrected else "")
        + "".join(
            f"\n  {'Its steps: ' if n == 0 else ''}{step}"
            for n, step in enumerate(c.steps.splitlines())
        )
        for c in sorted(lines, key=lambda c: c.said_at)
    ]
    return [f"## {EARLIER_CHATS_HEADING}\n{EARLIER_CHATS_NOTE}\n" + "\n".join(shown)]


#: The heading the rendered context gives the window's run record, and what it says of it.
RUN_RECORD_HEADING = "Run record"
RUN_RECORD_NOTE = (
    "The tool calls behind the earlier answers in this conversation, from the run's journal: "
    "written by the harness, not by you or the user."
)


class ConversationWindow(BaseModel):
    """The thread's most recent messages that fit (rendered: those after its durable summary;
    messages: those its budget holds, the summary's turns among them - with all of them the
    context leaves the summary out: ``window.replays_summary``). ``form``:
    whether the rendered context shows them (``rendered``) or the caller replays them as its
    own conversation (``messages``)."""

    model_config = ConfigDict(frozen=True)

    thread_id: str | None = None
    message_ids: list[str] = Field(default_factory=list)
    messages: list[WindowMessage] = Field(default_factory=list)
    rendered: str = ""
    token_estimate: int = 0
    form: WindowFormat = WindowFormat.RENDERED
    #: The messages form only: the newest turn alone is over the conversation budget and is
    #: given whole anyway (a turn is never cut), for the caller to trim to its model.
    over_budget: bool = False
    #: The messages form only: the steps lists of the turns shown, oldest first (the run
    #: record, ``modules/context/window.py``), which the rendered context carries under
    #: :data:`RUN_RECORD_HEADING`: what the harness recorded, not what the model said.
    record: str = ""

    @property
    def shown(self) -> bool:
        """Whether the rendered context shows the window: not in the messages form, which
        the caller replays as its own conversation."""
        return bool(self.rendered) and self.form is WindowFormat.RENDERED


class ProfileBlockView(BaseModel):
    """A pinned profile block as the context carries it."""

    model_config = ConfigDict(frozen=True)

    block: str
    text: str
    version: int


class ThreadSummaryView(BaseModel):
    """The thread's durable summary: every message up to ``covers_to_sequence``."""

    model_config = ConfigDict(frozen=True)

    text: str
    covers_to_sequence: int
    version: int


class HeldView(BaseModel):
    """What memory found for the request, for a context that shows only the most related of
    it (``recall: "related"``): how many memories were ranked and how many are shown, who said
    them (the ids ``said_by`` takes) and over which days, and the document passages found and
    shown. It is what tells the reader whether a search is worth making."""

    model_config = ConfigDict(frozen=True)

    found: int
    shown: int
    speakers: list[str] = Field(default_factory=list)
    #: the first and the last day a found memory was said (year-month-day)
    first_said: str | None = None
    last_said: str | None = None
    passages_found: int = 0
    passages_shown: int = 0
    documents: int = 0


class UnusedEvidence(BaseModel):
    """Retrieved but not packed (ranked out or over budget): the grounding cascade scans
    these for contradictions with the answer."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    kind: str
    text: str


class EvidenceReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: EvidenceStatus
    required_groups: list[str] = Field(default_factory=list)
    satisfied_groups: list[str] = Field(default_factory=list)
    missing_groups: list[str] = Field(default_factory=list)
    escalations: list[str] = Field(default_factory=list, description="strategies attempted")
    notes: list[str] = Field(default_factory=list)
    unused: list[UnusedEvidence] = Field(
        default_factory=list, description="retrieved-but-unused evidence (bounded)"
    )
    grounding: GroundingReport | None = Field(
        default=None, description="per-claim verdicts when an answer was verified"
    )
    llm_tokens: int = Field(default=0, description="LLM tokens spent building this report")


#: How many of the highest-ranked memories are printed above the chronological timeline.
#:
#: Attention over a long context is measurably U-shaped: with the gold document first,
#: in the middle, or last, accuracy is 75.8 / 53.8 / 63.2 per cent (arXiv 2307.03172).
#: A strictly chronological list of a hundred memories drops the best-ranked evidence
#: wherever its date happens to fall, which for most questions is the trough. The timeline
#: keeps its full shape because each memory printed above stands there as a one-line pointer
#: (``SHOWN_ABOVE``) rather than a second copy: the ranking costs one short line per memory
#: (about 360 estimated tokens for the thirty on a LoCoMo context), not its body twice.
#:
#: Measured on the full 1986-question LoCoMo set: of the gold evidence that any single memory
#: carries, 69.6% sits at rank 0-9, 12.3% at 10-19, 7.2% at 20-29, 10.9% at 30-49 and NOTHING
#: beyond 50 - ``final_k`` is the ceiling. So a head of 10 leaves 30.4% of the evidence that
#: WAS retrieved below the fold, and widening to the retrieval ceiling puts all of it above.
#:
#: 30 and not 50, for a structural reason: ``render`` only emits the block when it is SMALLER
#: than the bundle (otherwise it would print the whole timeline twice), and ``final_k`` is 50.
#: A head of 50 therefore DELETES the ranked block and leaves a chronological list - which is
#: the arrangement measured to make the model anchor on position and fail date arithmetic. 30
#: keeps the block and still lifts 89.1% of the findable evidence above the fold (69.6 + 12.3
#: + 7.2), against 69.6% at ten.
#:
#: The alternative was reranking, and it was measured and rejected: ettin-17m at k=10 over the
#: same 1986 questions moved evidence_in_head 0.5968 -> 0.5940 and p99 351 -> 2018 ms. Widening
#: costs tokens, not milliseconds, and we render ~5,300 against Hindsight's ~36,000.
MOST_RELEVANT_MAX = 30

#: Share of the bundle promoted out of the timeline, and whether the block is repeated at the
#: end as well as the head.
#:
#: BOTH OFF. A share of 0.0 leaves the floor above (``MOST_RELEVANT_MAX``) as the whole rule.
#: 0.35 was shipped on the paper's argument and then measured: it costs about 10 per cent more
#: rendered characters - every promoted memory leaves a
#: pointer line behind, which I had wrongly called token-neutral - and it cannot be shown
#: to help, because the only instrument available without an answerer is evidence recall,
#: and that is saturated at 0.9785 across every cell of the ablation. A knob that has a
#: measured cost and an unmeasurable benefit does not belong on by default.
#:
#: The block was ten at first, chosen to stay inside the first screen, against a bundle that
#: is a hundred memories at judged depth - so ninety per cent of the ranked set existed only
#: inside a ~21,000 character chronological list, which is the trough the paper above
#: measures at 53.8 per cent.
#: Read directly, that is what the failures look like: sixteen of fifty-two misses declined
#: with the evidence present, and two pairs prove it was reachable - "which events has Jon
#: participated in" answered "networking events, one on 20 June 2023" while "when did Jon
#: visit networking events" answered "I don't know", in the same run over the same corpus.
#:
#: Two changes, both from the same figures. The block is now a share of what is actually in
#: the bundle, so it scales with depth instead of shrinking to a tenth of it. And it is
#: repeated immediately before the end of the prompt, because the paper's own numbers put the
#: tail at 63.2 per cent against the middle's 53.8 - the best evidence now sits at both peaks
#: of the U rather than only the first.
MOST_RELEVANT_SHARE = 0.0

#: What stands in the timeline for a memory printed in full under "Most relevant". Keeps
#: the date, the weekday and the speaker in their chronological place - which is what the
#: timeline is for - without paying for the body twice.
SHOWN_ABOVE = "(see Most relevant)"


def _observed(m: Any) -> tuple[str, str]:
    """``("2023-05-08", "Mon")`` from the memory's observed_at; empty when it has none.

    The weekday is what the model is worst at deriving and what LoCoMo's temporal questions
    ask for ("the Sunday before 25 May 2023"), and it costs one token.
    """
    raw = str(m.attributes.get("observed_at") or "")
    try:
        when = datetime.fromisoformat(raw)
    except ValueError:
        return raw[:10], ""
    return when.date().isoformat(), when.strftime("%a")


def _most_relevant_count(total: int) -> int:
    """How many memories are promoted out of the timeline.

    A share rather than a fixed count, so the block does not shrink to a tenth of the bundle
    the moment the depth doubles. Floored at ``MOST_RELEVANT_MAX`` so a small bundle keeps the
    behaviour it already had.
    """
    return max(MOST_RELEVANT_MAX, math.ceil(total * MOST_RELEVANT_SHARE))


#: Keep retrieved fragments of a source together in the head. This changes rendering,
#: not candidate recall; its effect on answer accuracy must be measured with a reader.
GROUP_BY_SOURCE = True


def _source_ids(m: Any) -> list[tuple[str, str]]:
    # Stable order matters for memories with multiple sources. A set makes the rendered
    # head depend on PYTHONHASHSEED; source type prevents unrelated id namespaces joining.
    return list(
        dict.fromkeys(
            (getattr(ref, "source_type", ""), sid)
            for ref in (getattr(m, "evidence", None) or [])
            if (sid := getattr(ref, "source_id", None))
        )
    )


def _head_with_siblings(memories: Sequence[Any], count: int) -> list[Any]:
    """The top ``count``, each followed by the memories extracted from the same turn."""
    if not GROUP_BY_SOURCE:
        return list(memories[:count])
    by_source: dict[tuple[str, str], list[Any]] = {}
    for m in memories:
        for sid in _source_ids(m):
            by_source.setdefault(sid, []).append(m)
    head: list[Any] = []
    seen: set[str] = set()
    for m in memories:
        if len(head) >= count:
            break
        if m.item_id in seen:
            continue
        head.append(m)
        seen.add(m.item_id)
        for sid in _source_ids(m):
            for sib in by_source.get(sid, ()):
                if len(head) >= count:
                    break
                if sib.item_id not in seen:
                    head.append(sib)
                    seen.add(sib.item_id)
    return head


#: The marker of what a model read from a message: in brackets, apart from the date and the
#: words (it ran into them: "unverified; source speaker summary created 2023-09-13 ...").
UNVERIFIED = "(model-extracted, unverified)"


def _memory_line(m: Any, ref: str, *, body: str | None = None) -> str:
    """One memory as one line: citation, date, weekday, speaker, text - each exactly once.

    The speaker is the subject's user id (``user:caroline`` -> ``caroline``). Its original
    casing is *not* recoverable here: the subject is written from the execution context's
    user id, which is an identifier, and nothing carries the display name the speaker was
    ingested under. Title-casing it would invent one and would mangle opaque ids, so the id
    is printed as it is stored.
    """
    day, weekday = _observed(m)
    who = speaker_of(m.attributes.get("subject"), m.attributes.get("owner_principal")) or ""
    parts = (
        f"- [{ref}]",
        UNVERIFIED if unverified_representation(m.attributes) else "",
        (
            "sources through"
            if m.attributes.get("source_observed_to")
            else "summary created"
            if m.attributes.get("derived")
            else ""
        ),
        day,
        weekday,
        # a later statement of the same user replaced it (ADR 0038): served, but as what it was
        "(earlier value, since replaced)" if m.attributes.get("earlier_value") else "",
        f"{who}:" if who else "",
        m.text if body is None else body,
        _resolved_dates(m) if body is None else "",
    )
    return " ".join(p for p in parts if p)


def _resolved_dates(m: Any) -> str:
    """``(three days ago = 2023-05-05)``: the relative dates the text names, resolved
    (``domain.memory.resolved_dates``). Named and counted offsets only, never weekday phrases
    like "last Tuesday" - see ``modules.memory.temporal`` for why guessing those is worse
    than leaving them."""
    dates = resolved_dates(m.attributes.get("dated_mentions"))
    return f"({dates})" if dates else ""


#: How many memories of one multi-valued slot it takes before they are gathered into a single
#: dated block rather than printed as separate lines.
#:
#: A bundle routinely holds several statements about the same slot - four "participated in"
#: memories about one person, said on four different days. Printed as four lines among forty
#: they read as four unrelated facts, and a question that needs all of them ("which events has
#: Jon been to") is answered from whichever line was read last. Fragmentation is the largest
#: loss bucket on LoCoMo: 226 of 416 misses (ADR 0024, D6 step 4). One block per (subject,
#: predicate) says these values are all current, and says it in the same words a consolidated
#: belief would use - so the read-side grouping and a write-path belief cannot disagree.
#:
#: Two is the floor because a "group" of one is just the memory's own line.
AGGREGATE_MIN_MEMBERS = 2
#: The predicate of a turn kept as said (``modules.memory``): never gathered as a slot.
SAID = "said"


def _aggregate_key(m: Any) -> tuple[str, str] | None:
    """``(subject, predicate)`` when this memory is one value of a multi-valued slot.

    ``None`` for anything that must keep its own line: a memory with no subject or predicate,
    a single-valued slot (where the newest value is the answer and older ones are superseded
    history, not a set), and a derived memory, which is already an aggregate of its sources.
    """
    if m.attributes.get("derived"):
        return None
    subject = str(m.attributes.get("subject") or "")
    predicate = str(m.attributes.get("predicate") or "")
    # a turn kept as said is no slot of the speaker: two unrelated sentences are not two
    # values of one thing ("said" accumulates everything they ever said)
    if not subject or predicate == SAID or not is_multi_valued(predicate):
        return None
    return subject, predicate


def _aggregate_line(
    subject: str, predicate: str, members: Sequence[Any], refs: dict[str, str]
) -> str:
    """Every gathered value of one slot as a single citable block, oldest first.

    Carries every member's citation, so the reader can still attribute each statement, and
    every member's resolved relative dates. The unverified warning is kept if it applies to
    any member: an aggregate is no more trustworthy than its least trustworthy source.
    """
    citations = "; ".join(dict.fromkeys(refs[m.item_id] for m in members))
    warning = UNVERIFIED if any(unverified_representation(m.attributes) for m in members) else ""
    dated = [
        (_observed(m)[0], " ".join(filter(None, (m.text, _resolved_dates(m))))) for m in members
    ]
    head = " ".join(filter(None, (f"- [{citations}]", warning)))
    return f"{head} {aggregate_statement(subject, predicate, dated)}"


def _timeline_lines(ordered: Sequence[Any], shown: set[str], refs: dict[str, str]) -> list[str]:
    """The chronological block, with each multi-valued slot gathered into one dated block.

    ``ordered`` is oldest first, so a gathered block is oldest first too and lands at its
    oldest member's place in the timeline. ``shown`` are the ids already printed in full under
    "Most relevant"; those stand here as a pointer and are never gathered, which keeps the
    invariant this renderer is built on: every memory body appears exactly once.
    """
    groups: dict[tuple[str, str], list[Any]] = {}
    for m in ordered:
        key = _aggregate_key(m)
        if key is not None and m.item_id not in shown:
            groups.setdefault(key, []).append(m)
    gathered = {
        m.item_id: key
        for key, members in groups.items()
        if len(members) >= AGGREGATE_MIN_MEMBERS
        for m in members
    }
    lines: list[str] = []
    done: set[tuple[str, str]] = set()
    for m in ordered:
        key = gathered.get(m.item_id)
        if key is None:
            body = SHOWN_ABOVE if m.item_id in shown else None
            lines.append(_memory_line(m, refs[m.item_id], body=body))
            lines += _around(m) if body is None else []
        elif key not in done:
            done.add(key)
            lines.append(_aggregate_line(*key, groups[key], refs))
    return lines


class ContextBundle(BaseModel):
    """Bounded, ranked context for one query in one execution context."""

    model_config = ConfigDict(frozen=True)

    query: str
    query_type: QueryType
    bundle_id: str = Field(
        default="", description="tenant-bound handle for /v1/verify while the bundle is cached"
    )
    conversation: ConversationWindow
    memories: list[ContextItem] = Field(default_factory=list)
    knowledge: list[ContextItem] = Field(default_factory=list)
    graph_facts: list[ContextItem] = Field(default_factory=list)
    summaries: list[ContextItem] = Field(default_factory=list)
    #: earlier values (ADR 0038): what a later statement of the same user replaced, kept apart
    #: from the current evidence and rendered under its own heading, never as current
    history: list[ContextItem] = Field(default_factory=list)
    #: what the assistant answered in the user's earlier conversations, for a question that
    #: points to one (ADR 0044): quoted as said, never evidence for a current claim
    earlier_chats: list[EarlierChatLine] = Field(default_factory=list)
    evidence: EvidenceReport
    #: the parts of the context not ready by the read's deadline, which it was answered
    #: without (:data:`MISSING_SECTIONS` names them): empty when it is whole, never cached
    missing_sections: list[MissingSection] = Field(default_factory=list)
    token_budget: int
    token_estimate: int
    cache_hit: bool = False
    revision_fingerprint: str = Field(
        default="", description="revisions this bundle was built from"
    )
    built_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    profile: list[ProfileBlockView] = Field(default_factory=list)
    thread_summary: ThreadSummaryView | None = None
    procedures: list[SkillView] = Field(default_factory=list)
    tools: ToolHints | None = None
    #: what memory found beside what is shown, when only the most related is (``HeldView``)
    held: HeldView | None = None

    def handles(self) -> dict[str, str]:
        """Short, per-bundle handles for what the bundle carries, handle -> item id: ``m1``..
        for memories, ``f1``.. for graph facts, ``s1``.. for summaries, ``d1``.. for
        document passages, ``h1``.. for earlier values, in bundle order. The rendered prompt
        cites by them, and the service resolves them back within the bundle (update, forget,
        verify)."""
        return {
            f"{prefix}{i}": item.item_id
            for prefix, items in HANDLE_PREFIXES.items()
            for i, item in enumerate(getattr(self, items), start=1)
        }

    def redundant(self) -> frozenset[str]:
        """Items the context would only repeat, left out of what it shows: a memory every
        source of which is a message the recent conversation already shows, a memory whose
        words another shown memory of the same message contains (a sentence read out of a
        turn that is shown whole), and a ``mentions`` fact whose object the shown text - the
        history section's included - already names. They stay in the bundle (handles,
        verification); only the rendering and the wire form omit them."""
        shown = set(self.conversation.message_ids)
        out: set[str] = set()
        for m in self.memories:
            sources = {e.message_id for e in m.evidence if e.message_id}
            if shown and sources and sources <= shown:
                out.add(m.item_id)
        out |= _contained(self.memories, out)
        said = " ".join(
            [
                self.conversation.rendered,
                *(m.text for m in self.memories if m.item_id not in out),
                *(m.text for m in self.history),
            ]
        ).casefold()
        for f in self.graph_facts:
            named = str(f.attributes.get("object") or "").casefold()
            if f.attributes.get("predicate") == MENTIONS and named and named in said:
                out.add(f.item_id)
        return frozenset(out)

    def render(self) -> str:
        """Plain-text rendering suitable for a system prompt, citing by handle. Nothing is
        shown twice: what ``redundant`` names is left out."""
        refs = {item_id: handle for handle, item_id in self.handles().items()}
        # the profile and the conversation summary, then the thread's own turns and the tools
        # they used, then the learned skills and the tools to use, then what memory found
        parts = [
            s for s in (profile_section(self.profile), summary_section(self.thread_summary)) if s
        ]
        if self.conversation.shown:
            parts.append(f"## Recent conversation\n{self.conversation.rendered}")
        parts += record_section(self.conversation)
        parts += [
            s for s in (skills_section(self.procedures, self.tools), tools_section(self.tools)) if s
        ]
        parts += earlier_chats_section(self.earlier_chats)
        repeated = self.redundant()
        memories = [m for m in self.memories if m.item_id not in repeated]
        parts += legend_section(memories, self.summaries, self.knowledge, self.history)
        parts += held_section(self.held)
        if memories:
            # ``memories`` is the retrieval ranking, best first; the timeline below is a
            # sorted copy, so both orders are available and neither is thrown away.
            #
            # Oldest first, each with its date and who it is about. Every system that scores
            # well on conversational memory renders this way; a rank-ordered list with no
            # time in it made the model anchor on position and fail date arithmetic. But
            # chronological alone discards the ranking entirely, and the position a memory
            # then lands in decides how well it is read, so the best-ranked few are repeated
            # above the timeline (see MOST_RELEVANT_MAX).
            ranked = _head_with_siblings(memories, _most_relevant_count(len(memories)))
            shown: set[str] = set()
            if len(ranked) < len(memories):  # otherwise the block is the whole timeline
                shown = {m.item_id for m in ranked}
                parts.append(
                    "## Most relevant\n"
                    + "\n".join(
                        line
                        for m in ranked
                        for line in (_memory_line(m, refs[m.item_id]), *_around(m))
                    )
                )
            ordered = sorted(memories, key=lambda m: str(m.attributes.get("observed_at", "")))
            parts.append("## Memories\n" + "\n".join(_timeline_lines(ordered, shown, refs)))
        if self.history:
            # replaced values, apart and under a heading that says so: a reader asked for the
            # current value never finds an old one among the current evidence
            parts.append(
                "## Earlier values (since replaced)\n"
                + "\n".join(
                    _memory_line(m, refs[m.item_id])
                    for m in sorted(
                        self.history, key=lambda m: str(m.attributes.get("observed_at", ""))
                    )
                )
            )
        # graph facts are not carried as lines: what they say is in the memories they were
        # read from, and a search asks for them (``kinds: ["fact"]``); the graph's work here
        # is the memories it brings in (``GRAPH_EVIDENCE``)
        if self.summaries:
            parts.append(
                "## Summaries\n"
                + "\n".join(f"- [{refs[s.item_id]}] {s.text}" for s in self.summaries)
            )
        if self.knowledge:
            parts.append(
                "## Knowledge\n"
                + "\n\n".join(
                    f"[{refs[k.item_id]}]"
                    + (f" ({k.section_path})" if k.section_path else "")
                    + f"\n{k.text}"
                    for k in self.knowledge
                )
            )
        if self.evidence.status is not EvidenceStatus.COMPLETE and not tool_answers(self.tools):
            # what long-term memory holds for the question - never the conversation, which the
            # window carries (and, in the messages form, the caller replays)
            parts.append(f"## {EVIDENCE_HEADING}\n{self.evidence.status}")
        return "\n\n".join(parts)


def legend_section(
    memories: Sequence[ContextItem],
    summaries: Sequence[ContextItem],
    knowledge: Sequence[ContextItem],
    history: Sequence[ContextItem],
) -> list[str]:
    """How to read what the context shows, said only for what it carries: what each handle
    is, what a memory line holds, and what each marker shown means. None when it shows no
    memory."""
    shown = {"m": memories, "s": summaries, "d": knowledge, "h": history}
    kinds = [prefix for prefix, items in shown.items() if items]
    if not kinds:
        return []
    lines = [
        "- "
        + "; ".join(f"[{prefix}1] {HANDLE_MEANINGS[prefix]}" for prefix in kinds)
        + ": cite it by that id, which the memory tools take."
    ]
    lined = [*memories, *history]
    if lined:
        lines.append(
            "- A memory line: the day it was said (year-month-day, weekday), who said it "
            "(their id; assistant for an agent's reply), what was said."
        )
    lines += [note for note, shows in _markers(lined) if shows]
    return [f"## {LEGEND_HEADING}\n" + "\n".join(lines)]


#: The heading of what memory found beside what a context shows (``held_section``).
HELD_HEADING = "What memory holds"
#: A memory's neighbour turns (``demand.related``): the turn it replied to and the reply to it.
AROUND: tuple[str, ...] = ("before", "after")


def held_section(held: HeldView | None) -> list[str]:
    """What memory found for the request and how much of it is shown (``HeldView``): the
    count, who said it and over which days, the document passages, and whether the rest is
    one search away. None when nothing was found or the context shows all of it as ranked."""
    if held is None:
        return []
    said = (
        ""
        if not held.first_said or not held.last_said
        else f", said on {held.first_said}"
        if held.first_said == held.last_said
        else f", said {held.first_said} to {held.last_said}"
    )
    by = f" by {', '.join(held.speakers)} (their ids as speaker)" if held.speakers else ""
    lines = [f"- Found for this request: {_count(held.found, 'memory')}{said}{by}."]
    if held.documents:
        lines.append(
            f"- Documents: {_count(held.passages_found, 'passage')} of "
            f"{_count(held.documents, 'document')}; {held.passages_shown} shown."
        )
    if held.shown >= held.found and held.passages_shown >= held.passages_found:
        lines.append("- Shown here: all of it.")
    else:
        lines.append(
            f"- Shown here: {held.shown} of {held.found}, the most related, each with the turns "
            "around it. The rest is one memory search away."
        )
    return [f"## {HELD_HEADING}\n" + "\n".join(lines)]


def _count(n: int, noun: str) -> str:
    plural = {"memory": "memories"}.get(noun, f"{noun}s")
    return f"{n} {noun if n == 1 else plural}"


def _around(m: ContextItem) -> list[str]:
    """The turns around ``m`` it carries (``AROUND``), each on its own line under it."""
    return [f"  {side}: {text}" for side in AROUND if (text := m.attributes.get(side))]


def frame() -> str:
    """What a context prints around its items whatever they are: the legend's handle and line
    lines and the heading of each ranked section and of the evidence status - what a build
    reserves of its budget before it packs items, each priced as printed. A marker the legend
    explains is said only for what is shown, and fitted after packing (``demand.printed``)."""
    plain = ContextItem(item_id="m", representation=Representation.MEMORY, text="", citation="m")
    headings = (
        "Most relevant",
        "Memories",
        "Earlier values (since replaced)",
        "Summaries",
        "Knowledge",
        EVIDENCE_HEADING,
    )
    return "\n\n".join(
        [
            *legend_section([plain], [plain], [plain], [plain]),
            *(f"## {h}\n" for h in headings),
            str(EvidenceStatus.INSUFFICIENT),
        ]
    )


def _markers(lined: Sequence[ContextItem]) -> list[tuple[str, bool]]:
    """Each marker a memory line can carry, and whether one of ``lined`` carries it."""
    return [
        (
            "- before / after under a memory: the turn it replied to and the reply to it, "
            "with who said each.",
            any(m.attributes.get(side) for m in lined for side in AROUND),
        ),
        (
            "- In brackets after it: the relative dates it names, worked out (a..b is from a "
            "to b, both days included).",
            any(m.attributes.get("dated_mentions") for m in lined),
        ),
        (
            "- model-extracted, unverified: a model read it from a message; it was not said "
            "in those words.",
            any(unverified_representation(m.attributes) for m in lined),
        ),
        (
            "- summary created / sources through: when a summary of messages was made, and "
            "the last message it covers.",
            any(
                m.attributes.get("source_observed_to") or m.attributes.get("derived") for m in lined
            ),
        ),
        (
            "- (earlier value, since replaced): what it said is no longer current.",
            any(m.attributes.get("earlier_value") for m in lined),
        ),
    ]


def _contained(memories: Sequence[ContextItem], out: set[str]) -> set[str]:
    """Memories whose whole text another shown memory of the same message contains."""
    norm = {m.item_id: " ".join(m.text.casefold().split()) for m in memories}
    sources = {m.item_id: {e.message_id for e in m.evidence if e.message_id} for m in memories}
    found: set[str] = set()
    for m in memories:
        if m.item_id in out or not sources[m.item_id] or not norm[m.item_id]:
            continue
        for other in memories:
            if (
                other.item_id != m.item_id
                and other.item_id not in out
                and other.item_id not in found
                and sources[m.item_id] & sources[other.item_id]
                and len(norm[other.item_id]) > len(norm[m.item_id])
                and norm[m.item_id] in norm[other.item_id]
            ):
                found.add(m.item_id)
                break
    return found


def record_section(window: ConversationWindow) -> list[str]:
    """The window's run record as the context's section, under a heading saying who wrote
    it; nothing when it holds none."""
    if not window.record:
        return []
    return [f"## {RUN_RECORD_HEADING}\n{RUN_RECORD_NOTE}\n\n{window.record}"]


def profile_section(profile: Sequence[ProfileBlockView]) -> str | None:
    return _blocks(PROFILE_HEADING, profile)


def _blocks(heading: str, blocks: Sequence[ProfileBlockView]) -> str | None:
    if not blocks:
        return None
    return f"## {heading}\n" + "\n".join(f"### {b.block}\n{b.text}" for b in blocks)


def summary_section(summary: ThreadSummaryView | None) -> str | None:
    return f"## Conversation summary\n{summary.text}" if summary else None


def _match(skill: SkillView) -> str:
    """``; task match 0.83``, or ``; task match by meaning only 0.41`` for a skill no word of
    the request names (the weaker match), or nothing for one not matched to a request."""
    if skill.match is None:
        return ""
    how = " by meaning only" if skill.matched_by == "meaning" else ""
    return f"; task match{how} {skill.match:.2f}"


def skills_section(skills: Sequence[SkillView], tools: ToolHints | None = None) -> str | None:
    """The learned skills that match the task, in full: their steps, what fixed a failing
    step, their track record and how closely their task matches this one (``_match``). One
    the agent's own skill was opened for says so. The one
    the Tools section lays out (``planned``) is not spelled out twice: its line names it,
    its track record and its fixes, and its steps are the tools listed first there. A step a
    standing rule of the user forbids for this task (``SkillView.forbidden``, with or without
    tool hints) says so, with the rule: what the runs did is no step to take against it."""
    if not skills:
        return None
    lines = []
    for skill in skills:
        steps = " -> ".join(skill.steps)
        what = f"adds to your skill {skill.with_skill}" if skill.with_skill else skill.name
        record = f"worked {skill.success_rate:.0%} of {skill.support} runs"
        lines.append(f"- {what}: {steps} ({record}{_match(skill)})")
        lines.extend(f"  - if {fix}" for fix in skill.fixes)
        lines.extend(
            f"  - but {_FORBIDDEN.format(tool=step)}: {skill.forbidden[step]}"
            for step in dict.fromkeys(skill.steps)
            if step in skill.forbidden
        )
    return "## Learned skills for this task\n" + "\n".join(lines)


def tool_answers(hints: ToolHints | None) -> bool:
    """Whether a hinted tool fits the question well enough to answer it."""
    return hints is not None and any(
        c.confidence >= TOOL_ANSWERS_CONFIDENCE for c in hints.candidates
    )


def planned(hints: ToolHints | None) -> bool:
    """Whether the Tools section lays out the learned plan: every step of it is a candidate."""
    if hints is None or hints.plan is None or not hints.plan.steps:
        return False
    return set(hints.plan.steps) <= {c.name for c in hints.candidates}


def tools_section(hints: ToolHints | None) -> str | None:
    """What the model's own tool list does not say of the tools that fit: the argument values
    already known, the required ones nothing found (and the question to ask), the next step,
    and a step a standing rule forbids. A tool with nothing to add is not listed: the model
    has its tools, with their descriptions, from its framework."""
    if hints is None or not hints.candidates:
        return None
    lines = [line for c in hints.candidates if (line := _tool_line(c, hints))]
    return "## Tools\n" + "\n".join(lines) if lines else None


def _tool_line(candidate: ToolCandidate, hints: ToolHints) -> str | None:
    prefix = f"{candidate.name}."
    found = {
        k.removeprefix(prefix): p.value for k, p in hints.prefill.items() if k.startswith(prefix)
    }
    absent = [m for m in hints.missing if m.tool == candidate.name]
    details = ["next step"] if candidate.name == hints.next else []
    details += [", ".join(f"{arg} = {value!r}" for arg, value in found.items())] if found else []
    details += [f"missing {m.arg}: {m.question}" for m in absent]
    if candidate.name in hints.forbidden:
        details.append(f"{_FORBIDDEN.format(tool='this')}: {hints.forbidden[candidate.name]}")
    return f"- {candidate.name}: " + "; ".join(details) if details else None


def pinned_sections(
    profile: Sequence[ProfileBlockView],
    summary: ThreadSummaryView | None,
    procedures: Sequence[SkillView],
    tools: ToolHints | None,
) -> list[str]:
    """The pinned sections: the profile, the thread summary, the learned skills and the tool
    hints (``ContextBundle.render`` prints the thread's own turns between the summary and the
    skills)."""
    sections = (
        profile_section(profile),
        summary_section(summary),
        skills_section(procedures, tools),
        tools_section(tools),
    )
    return [s for s in sections if s]
