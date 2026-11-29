"""Standing rules and preferences that apply to a request, as profile sections (ADR 0041).

A user's standing rule ("Never schedule a delivery on a public holiday", "Always answer weekly
reports as a table with columns item, branch, count; no prose", "Nie ...", "Nunca
...") and their stated preferences ("I care about fast-moving items with low stock", "Mir ist
eine kurze Lieferzeit wichtig") are lasting memories (ADR 0036/0037), and they reached a new
conversation only through the ``user`` profile block: one bounded block of all of them,
newest first, so under memory that is never cleared a rule said a month ago fell off its
end - and the ranked memories carried it only when it happened to rank among the answers.

Here every request reads the user's rules and preferences that apply to it, from the
memories collection, in one round trip beside the ranking (a dense search in the primary
space and a keyword search over those categories only, with the query's own vectors): a rule
applies when the encoder puts it close to the request (``RULE_SIMILARITY``) or it shares a
content word or code with it (``SHARED_STEMS``), in any language; a preference the same way at
``PREFERENCE_SIMILARITY``. A later rule on the same subject supersedes an earlier one
(``_superseded``), what was said with an applying one comes with it; an earlier value (ADR
0038) never applies. Each line says when it was said, and a rule or preference that superseded
another says the earlier one too ("(said 2026-11-03; earlier: ..., said 2026-11-02)"): the
superseding is read from the words, not said by the user, so the agent can tell the user which
rule it used and ask which holds. They come back as two profile sections, ``standing_rules`` and
``preferences``, in new conversations as in old ones, bounded (``RULES_MAX``,
``PREFERENCES_MAX``).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Collection, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from pydantic import Field

from memory_service.domain.context_bundle import ProfileBlockView, profile_section
from memory_service.domain.language import detect_language
from memory_service.domain.memory import SELF_ANYWHERE
from memory_service.domain.profile import PROFILE_MEMORY_TYPES
from memory_service.modules.authz.visibility import VISIBILITY_FIELD
from memory_service.modules.context.evidence import content_terms, stemmed_terms
from memory_service.modules.ingestion.hierarchy import estimate_tokens
from memory_service.modules.memory.replacement import _function_words
from memory_service.ports.search import SearchHit

#: The audience keys that are one person's own (``modules.authz.visibility``).
OWN_AUDIENCES: Final = ("user:", "principal:")
RULES_BLOCK: Final = "standing_rules"
PREFERENCES_BLOCK: Final = "preferences"
#: What the user said of their own lasting setup ("Our whole team is on MacBooks", "Our books
#: are in EUR"): in every request of theirs, whatever it asks, as an assistant's saved memories
#: are - a request that shares no word with it ("How do I install the VPN client?") is still
#: answered for that setup. Their own, in the workspace it was said in, current only (an
#: earlier value or a superseded statement never comes back), the nearest ``ABOUT_MAX``.
ABOUT_BLOCK: Final = "about_user"
#: The first lines of the section are pinned with the profile, within the pinned sections'
#: share of the budget: the nearest ``ABOUT_MAX`` of the ``ABOUT_SEARCH_K`` nearest, within
#: ``ABOUT_CHARS``.
ABOUT_MAX: Final = 4
#: how many of the nearest the pinned lines are read from: enough to drop superseded ones
ABOUT_SEARCH_K: Final = 12
#: what the pinned ``user`` block is kept from (``profile.refresh``): never listed here again
_IN_USER_BLOCK: Final = frozenset(t.value for t in PROFILE_MEMORY_TYPES)
#: the pinned lines' size in characters, and one line's
ABOUT_CHARS: Final = 600
ABOUT_LINE_CHARS: Final = 200
#: Room for what a person says of their work in a first conversation: the section's lines in
#: all, the pinned ones and the further ones, which are added only from the token budget the
#: memories leave (``with_more_about``), so the pinned sections and the memories are what
#: they are without them at every budget. With the four pinned lines alone, which statements
#: came back depended on the question: of twenty things a user said of their work, "I'm Alex.
#: I plan Coach Womens Bags for the Retail channel." was not among the four nearest "What do
#: you remember about how I work?" (cosine 0.15, under the ranking's relevance floor too), so
#: the new conversation had it nowhere. With 16 lines all ten statements only this section
#: carries are listed. Sixteen pinned lines, tried first, cost a 2,000-token context its
#: ``user`` block and a 1,000-token one its whole profile (``sections.within_budget``).
ABOUT_LINES: Final = 16
#: how many the about_user search returns (one dense search): three for each line shown, so
#: the superseded ones among them are still found and dropped
ABOUT_LINES_SEARCH_K: Final = 3 * ABOUT_LINES
RULE_CATEGORIES: Final = ("rule", "instruction")
#: a statement the labeller read as a rule (ADR 0037) is one whatever rule extracted it; a
#: correction of a fact ("Update: B replaced A as the buyer") is not, and reaches the bundle as
#: the memory it is; and so is a statement that gives an instruction it says is for every
#: time, which the labeller leaves to a model a no-model deployment does not have ("Formatiere
#: Berichte immer als Tabelle": ``standing_instruction``)
RULE_KINDS: Final = ("RULE", "CONDITIONAL_RULE")
#: (who the person is - an ``attribute`` - is the ``user`` block's, which the profile job
#: writes: listed here too, the same line reached the prompt twice)
PREFERENCE_CATEGORIES: Final = ("preference",)
#: how many of each a search returns, and how many are shown
SEARCH_K: Final = 24
RULES_MAX: Final = 6
PREFERENCES_MAX: Final = 4
#: Calibrated on the capability eval's dev split (the rules and preferences its scenarios
#: state, against their own dev questions and every other scenario's, five languages): the
#: primary space's query-to-statement cosines run low (own p50 0.29, others' p99 0.35); at 0.4
#: (with two shared words) a statement applies to 52% of its own questions and 4% of others',
#: most of either by the shared words. Higher floors add nothing but misses.
RULE_SIMILARITY: Final = 0.4
PREFERENCE_SIMILARITY: Final = 0.4
#: shared content words that make a rule apply whatever the encoder says. On the dev split
#: (as for the floors above): one shared word applies a statement to 69.5% of its own
#: questions and 14.9% of other scenarios', two to 49% and 3.9%. Missing a rule that applies
#: costs more than listing one that does not (the reader judges a rule's condition), and the
#: sections are bounded and ordered by shared words, then similarity.
SHARED_STEMS: Final = 1
#: two rules are about the same subject when this share of the shorter one's stems is shared
SAME_SUBJECT: Final = 0.5
#: the standing words that forbid what follows them: a rule with one is a "never" rule
NEVER_WORDS: Final = frozenset({"never", "nie", "niemals", "nunca", "أبدا", "أبدًا"})
#: the words that make a rule standing are not its subject
_STANDING_WORDS: Final = NEVER_WORDS | frozenset(
    {
        "always",
        "from",
        "now",
        "permanently",
        "every",
        "time",
        "whenever",
        "immer",
        "jedes",
        "mal",
        "siempre",
        "cada",
        "vez",
        "دائما",
        "دائمًا",
        "हमेशा",
        "कभी",
        "नहीं",
    }
)


#: a number or a code ("512", "PX-90") is a shared word too: the thing it names
_CODED = re.compile(r"(?<![\w-])[\w-]*\d[\w-]*")


def _frame(text: str, lang: str) -> set[str]:
    """What a statement says, without what it says it about: its content words but its codes,
    numbers and capitalised names ("I manage store JN4786 Lakeshore Arcade" and "I manage store
    ZB1871 Willow Creek Mall" say one thing; so do two "never before 06:50 / 06:20" rules)."""
    words = {
        w
        for w in content_terms(text)
        if w not in _function_words() and not any(c.isdigit() for c in w)
    } - _STANDING_WORDS
    named = {m.lower() for m in re.findall(r"(?<!^)(?<![.!?]\s)\b[A-Z][\w-]*", text)}
    return stemmed_terms(words - named, lang) - _STANDING_WORDS


def _stems(text: str, lang: str) -> set[str]:
    words = {w for w in content_terms(text) if w not in _function_words()} - _STANDING_WORDS
    coded = {c.lower().strip("-") for c in _CODED.findall(text) if len(c) > 1}
    return (stemmed_terms(words, lang) - _STANDING_WORDS) | coded


def applies(query_stems: set[str], hit_stems: set[str], similarity: float, floor: float) -> bool:
    return similarity >= floor or len(query_stems & hit_stems) >= SHARED_STEMS


#: the index writes "no end" as the end of time (``rag.indexer.TIME_MAX``): a year from here
#: on is no end
NO_END_YEAR: Final = 9000
#: what a listed line says after the statement: when it was said, and what it superseded
#: What a dated line says after its statement of where it was said, when that is the
#: conversation the context is for: a rule given here an hour ago and one given weeks ago
#: elsewhere are otherwise the same line.
HERE: Final = ", this conversation"
_DATED = re.compile(rf" \(said \d{{4}}-\d{{2}}-\d{{2}}(?:{HERE})?(?:;.*)?\)$")


def stated(line: str) -> tuple[str, str]:
    """What a listed line states, and the day it says it was said ("" when it says none):
    ``- Never ... (said 2026-11-03; earlier: ...)`` is ("Never ...", "2026-11-03")."""
    text = line.removeprefix("- ")
    dated = _DATED.search(text)
    if dated is None:
        return text, ""
    return text[: dated.start()], dated.group(0)[len(" (said ") :][:10]


def listed_rules(profile: Iterable[Any]) -> list[str]:
    """The rules the ``standing_rules`` section of ``profile`` lists (``standing_blocks``): the
    user's current rules that apply to the request, nothing replaced, superseded or
    forgotten (a line's date and earlier rule left out)."""
    return [
        _DATED.sub("", line.removeprefix("- "))
        for block in profile
        if getattr(block, "block", None) == RULES_BLOCK
        for line in str(block.text).splitlines()
        if line.strip()
    ]


def forbids(rule: str, action: str, values: Iterable[Any]) -> bool:
    """Whether the standing rule ``rule`` forbids ``action`` (a tool's name) on a call of
    ``values``: it is a "never" rule (``NEVER_WORDS``), it says every word of the action, as
    its stems ("Never create stock rules ..." says ``create_stock_rule``), and every code or
    number it names ("... at store S40") is one of the call's: a rule naming none is about
    every call, one naming another store is not about this one."""
    text = rule.replace("_", " ")
    if not content_terms(text) & NEVER_WORDS:
        return False
    said = _stems(text, detect_language(text))
    words = content_terms(action.replace("_", " "))
    if not words or not all(stemmed_terms({w}, "en") & said for w in words):
        return False
    return _codes(text) <= {code for value in values for code in _codes(str(value))}


def _codes(text: str) -> set[str]:
    return {c.lower().strip("-") for c in _CODED.findall(text)}


def is_rule(fields: Any) -> bool:
    """A memory's payload or system metadata says it is a rule: its category
    (``RULE_CATEGORIES``), the labeller's kind (``RULE_KINDS``), or a standing instruction a
    model would confirm (``standing_instruction``) - a turn kept verbatim carries its own."""
    return bool(
        fields.get("category") in RULE_CATEGORIES
        or str(fields.get("statement_kind") or "") in RULE_KINDS
        or fields.get("standing_instruction") in (True, "yes")
    )


def frame_of(text: str) -> frozenset[str]:
    """What ``text`` says, values aside (``_frame``), in its own language."""
    return frozenset(_frame(text, detect_language(text)))


def restated_rules(memories: Sequence[Any]) -> set[str]:
    """The ids of the rules (``is_rule``) of ``memories`` that a later rule on the same
    subject supersedes (``SAME_SUBJECT`` of the shorter one's words, codes, numbers and names
    aside): a rule restated with new values keeps only its newest form."""
    return restated(
        (m.memory_id, m.content, m.temporal.observed_at)
        for m in memories
        if is_rule(m.system_metadata or {})
    )


def restated(rules: Iterable[tuple[str, str, Any]]) -> set[str]:
    """Of (id, text, said at) rules, those a later one restates with new values."""
    framed = [
        (rid, _frame(text, detect_language(text)), when)
        for rid, text, when in rules
        if text and when is not None
    ]
    out: set[str] = set()
    for i, (a, fa, when_a) in enumerate(framed):
        for b, fb, when_b in framed[i + 1 :]:
            shorter = min(len(fa), len(fb))
            if not shorter or len(fa & fb) / shorter < SAME_SUBJECT or str(when_a) == str(when_b):
                continue  # another subject, or said at one instant: no order
            out.add(a if str(when_a) < str(when_b) else b)
    return out


def _superseded(chosen: Sequence[tuple[SearchHit, set[str]]]) -> dict[str, SearchHit]:
    """The rules a later one on the same subject supersedes (of two that share
    ``SAME_SUBJECT`` of the shorter one's stems, the earlier said), each with the latest that
    supersedes it."""
    out: dict[str, SearchHit] = {}
    for i, (a, sa) in enumerate(chosen):
        for b, sb in chosen[i + 1 :]:
            shorter = min(len(sa), len(sb))
            if not shorter or len(sa & sb) / shorter < SAME_SUBJECT:
                continue
            said_a, said_b = _said(a), _said(b)
            if said_a == said_b or said_a[1] == said_b[1]:
                continue  # one statement's forms, or two said at one instant: no order
            old, new = (a, b) if said_a[1] < said_b[1] else (b, a)
            if old.record_id not in out or _said(out[old.record_id])[1] < _said(new)[1]:
                out[old.record_id] = new
    return out


class AboutUser(ProfileBlockView):
    """The ``about_user`` section as ``standing_blocks`` returns it: its pinned lines as the
    text, and the further ones beside them, which the context adds from the room the memories
    leave (``with_more_about``). Not part of what the context carries."""

    more: tuple[str, ...] = Field(default=(), exclude=True)


async def standing_blocks(
    engine: Any,
    query: str,
    visibility: Any,
    vectors: Any,
    workspace_id: str | None = None,
    thread_id: str | None = None,
) -> list[ProfileBlockView]:
    """The ``standing_rules``, ``preferences`` and ``about_user`` sections for ``query`` (see
    the module doc). A rule the ``user`` block also lists is still listed here: this section
    is what applies to the request, the block everything the user keeps. ``thread_id``: the
    conversation the context is for; a rule or preference said in it says so (``HERE``)."""
    if vectors is None:
        return []
    lang = detect_language(query)
    query_stems = _stems(query, lang)
    places = sorted({workspace_id or SELF_ANYWHERE, SELF_ANYWHERE})
    rules, preferences, setup = await asyncio.gather(
        _search(
            engine,
            visibility,
            vectors,
            should_any={
                "category": list(RULE_CATEGORIES),
                "statement_kind": list(RULE_KINDS),
                "standing_instruction": ["yes"],
            },
        ),
        _search(engine, visibility, vectors, must_any={"category": list(PREFERENCE_CATEGORIES)}),
        # nearest only: no word rule reads it, so no keyword search, and a few more than shown
        _search(
            engine,
            visibility,
            vectors,
            must_any={"self_description": places},
            keyword=False,
            limit=ABOUT_LINES_SEARCH_K,
        ),
    )
    out: list[ProfileBlockView] = []
    shown: set[tuple] = set()
    picks = []
    for block, found, floor, most in (
        (RULES_BLOCK, rules, RULE_SIMILARITY, RULES_MAX),
        (PREFERENCES_BLOCK, preferences, PREFERENCE_SIMILARITY, PREFERENCES_MAX),
    ):
        picked, earlier = _choose(found, query_stems, lang, floor)
        chosen = [c for c in picked if _said(c[0]) not in shown]
        shown |= {_said(hit) for hit, _, _ in chosen}
        picks.append((block, chosen, earlier, most))
    here = await _said_here(
        engine, visibility, thread_id, [c[0] for _, chosen, _, _ in picks for c in chosen]
    )
    for block, chosen, earlier, most in picks:
        lines = _lines(chosen, earlier, here)[:most]
        if lines:
            out.append(ProfileBlockView(block=block, text="\n".join(lines), version=0))
    about, more = _about(setup, shown, lang)
    if about:
        out.append(AboutUser(block=ABOUT_BLOCK, text=about, version=0, more=tuple(more)))
    return out


def _about(
    found: Sequence[tuple[SearchHit, float]], shown: set[tuple], lang: str
) -> tuple[str, list[str]]:
    """The ``about_user`` section: the user's current self-descriptions nearest the request,
    whatever their similarity, one line each, without what another section already lists,
    what the pinned ``user`` block holds (a USER or PREFERENCE memory) or a later one on the
    same subject supersedes. Its pinned lines, read from the nearest ``ABOUT_SEARCH_K`` (at
    most ``ABOUT_MAX`` lines and ``ABOUT_CHARS``), and the further ones, from everything
    found, up to ``ABOUT_LINES`` in all."""

    def listed(hits: Sequence[tuple[SearchHit, float]]) -> list[str]:
        current = [
            (hit, _stems(_text(hit), lang), similarity)
            for hit, similarity in hits
            if not hit.payload.get("earlier_value")
            and hit.payload.get("memory_type") not in _IN_USER_BLOCK
            and _text(hit)
            and _said(hit) not in shown
            and not _ended(hit)
        ]
        gone = _superseded([(hit, _frame(_text(hit), lang)) for hit, _, _ in current])
        lines = _lines([c for c in current if c[0].record_id not in gone])
        return [line[:ABOUT_LINE_CHARS] for line in lines]

    pinned: list[str] = []
    size = 0
    for line in listed(found[:ABOUT_SEARCH_K]):
        if len(pinned) == ABOUT_MAX or size + len(line) > ABOUT_CHARS:
            break
        pinned.append(line)
        size += len(line) + 1
    more = [line for line in listed(found) if line not in pinned]
    return "\n".join(pinned), more[: ABOUT_LINES - len(pinned)]


def with_more_about(
    profile: Sequence[ProfileBlockView], room: int
) -> tuple[list[ProfileBlockView], int]:
    """``profile`` with the further lines of its ``about_user`` section (``AboutUser.more``)
    that fit ``room`` tokens added to that section, in order, and the tokens they take. A
    profile without the section (no pinned line, or the profile did not fit its share) gets
    none."""
    blocks = list(profile)
    at = next((n for n, block in enumerate(blocks) if isinstance(block, AboutUser)), None)
    if at is None:
        return blocks, 0
    more = blocks[at].more  # type: ignore[attr-defined]
    blocks[at] = ProfileBlockView(block=ABOUT_BLOCK, text=blocks[at].text, version=0)
    base = estimate_tokens(profile_section(blocks) or "")
    taken = 0
    for line in more:
        longer = blocks[at].model_copy(update={"text": f"{blocks[at].text}\n{line}"})
        cost = estimate_tokens(profile_section([*blocks[:at], longer, *blocks[at + 1 :]]) or "")
        if cost - base > room:
            break
        blocks[at], taken = longer, cost - base
    return blocks, taken


def _choose(
    found: Sequence[tuple[SearchHit, float]], query_stems: set[str], lang: str, floor: float
) -> tuple[list[tuple[SearchHit, set[str], float]], dict[str, SearchHit]]:
    """The current, not superseded statements that apply, best first, with what was said in
    the same turn as each ("I manage branch 512 in the north district. I care about
    fast-moving items."); and by a superseding one's id, the latest it superseded."""
    current = [
        (hit, _stems(_text(hit), lang), similarity)
        for hit, similarity in found
        if not hit.payload.get("earlier_value") and _text(hit) and not _ended(hit)
    ]
    gone = _superseded([(hit, _frame(_text(hit), lang)) for hit, _, _ in current])
    live = [c for c in current if c[0].record_id not in gone]
    hits = {hit.record_id: hit for hit, _, _ in current}
    chosen = sorted(
        (c for c in live if applies(query_stems, c[1], c[2], floor)),
        key=lambda c: (-len(query_stems & c[1]), -c[2]),
    )
    said = {_said(hit) for hit, _, _ in chosen}
    earlier: dict[str, SearchHit] = {}
    for old, new in ((hits[rid], new) for rid, new in gone.items()):
        if new.record_id not in earlier or _said(earlier[new.record_id])[1] < _said(old)[1]:
            earlier[new.record_id] = old
    return chosen + [c for c in live if c not in chosen and _said(c[0]) in said], earlier


async def _said_here(
    engine: Any, visibility: Any, thread_id: str | None, hits: Sequence[SearchHit]
) -> set[str]:
    """Of ``hits``, the ids of the statements said in conversation ``thread_id``: those read
    from one of its messages. A statement that follows the user is indexed under no
    conversation, so its message says where it was said (one indexed read, and none for a
    context with no conversation or no dated line)."""
    sources = {hit.record_id: _messages(hit) for hit in hits}
    asked = sorted({message for found in sources.values() for message in found})
    if not thread_id or not asked:
        return set()
    async with engine.uow_factory() as uow:
        said = await uow.messages.in_thread(visibility.tenant_id, thread_id, asked)
    return {record for record, found in sources.items() if found & said}


def _messages(hit: SearchHit) -> set[str]:
    """The messages a statement was read from (its evidence, as indexed)."""
    refs = hit.payload.get("source_refs") or []
    return {str(r["message_id"]) for r in refs if isinstance(r, dict) and r.get("message_id")}


def _lines(
    chosen: Sequence[tuple[SearchHit, set[str], float]],
    earlier: dict[str, SearchHit] | None = None,
    here: Collection[str] = (),
) -> list[str]:
    """One line per statement, in the order chosen, each in its fullest form: a sentence read
    from a turn that the turn itself also brings ("... with columns: Store, SKU, Style. No
    prose before the table.") is not listed apart, so a list or a format comes back whole.
    With ``earlier`` (by a statement's id, the one it superseded) each line says its date, and
    the earlier statement with its own; one of ``here`` (said in the conversation the context
    is for: ``_said_here``) says so."""
    texts: dict[tuple, list[str]] = {}
    for hit, _, _ in chosen:
        texts.setdefault(_said(hit), []).append(_text(hit))
    lines: list[str] = []
    for hit, _, _ in chosen:
        text, same = _text(hit), texts[_said(hit)]
        if not any(text != other and text in other for other in same):
            dated = (
                ""
                if earlier is None
                else _dated(hit, earlier.get(hit.record_id), here=hit.record_id in here)
            )
            lines.append(f"- {text}{dated}")
    return list(dict.fromkeys(lines))


def _dated(hit: SearchHit, old: SearchHit | None, *, here: bool = False) -> str:
    """`` (said <day>, this conversation; until <its last day>; earlier: <what it
    superseded>, said <day>)``, or nothing undated. ``this conversation`` (``here``): it was
    said in the conversation the context is for; an unmarked line was said in another.
    ``until``: a rule or preference given for a period (ADR 0049) says the last day
    it holds, so the reader knows it is not for every time."""
    day = _day(hit)
    if not day:
        return ""
    where = HERE if here else ""
    last = _last_day(hit)
    until = f"; until {last}" if last else ""
    before = _text(old)[:ABOUT_LINE_CHARS] if old is not None else ""
    was = f"; earlier: {before}, said {_day(old)}" if before and _day(old) else ""
    return f" (said {day}{where}{until}{was})"


def _ends(hit: SearchHit) -> datetime | None:
    """When a statement given for a period stops holding (the index's ``valid_to``; one
    with no end is indexed with the end of time)."""
    raw = str(hit.payload.get("valid_to") or "")
    try:
        ends = datetime.fromisoformat(raw)
    except ValueError:
        return None
    ends = ends if ends.tzinfo else ends.replace(tzinfo=UTC)
    return ends if ends.year < NO_END_YEAR else None


def _ended(hit: SearchHit) -> bool:
    """Whether its period is over: it is in no context from that moment, before the hourly
    expiry retires it from the index."""
    ends = _ends(hit)
    return ends is not None and ends <= datetime.now(UTC)


def _last_day(hit: SearchHit) -> str:
    """The last day it holds (it lapses when the next one starts); "" for no end."""
    ends = _ends(hit)
    return (ends - timedelta(seconds=1)).date().isoformat() if ends is not None else ""


def _day(hit: SearchHit | None) -> str:
    said = str((hit.payload if hit is not None else {}).get("observed_at") or "")[:10]
    return said if re.fullmatch(r"\d{4}-\d{2}-\d{2}", said) else ""


def _said(hit: SearchHit) -> tuple:
    """Where and when a statement was said: its source turns and its instant."""
    refs = hit.payload.get("source_refs") or []
    return (
        tuple(sorted(str(r.get("source_id")) for r in refs if isinstance(r, dict))),
        str(hit.payload.get("observed_at")),
    )


def _text(hit: SearchHit) -> str:
    return " ".join(str(hit.payload.get("text") or "").split())


async def _search(
    engine: Any,
    visibility: Any,
    vectors: Any,
    *,
    must_any: dict[str, list[str]] | None = None,
    should_any: dict[str, list[str]] | None = None,
    keyword: bool = True,
    limit: int = SEARCH_K,
) -> list[tuple[SearchHit, float]]:
    """The user's own current memories the filter admits, each with its dense similarity to
    the query (0 for one only the keyword search found), best first. Their own: what they
    said for themselves or wrote (``_own``), never what another person made readable to more
    people - that is something the other person said, a memory when it bears on the
    question, not the asker's rule, preference or setup."""
    own = _own(visibility)
    if not own:
        return []
    collection, flt = engine.memory_scope(visibility)
    flt = flt.model_copy(
        update={
            "must_any": {**flt.must_any, VISIBILITY_FIELD: own, **(must_any or {})},
            "should_any": should_any or {},
        }
    )
    primary = engine.indexer.spaces.primary_space.name
    dense = (
        (primary, vectors.dense[primary])
        if primary in vectors.dense
        else next(iter(vectors.dense.items()), None)
    )
    searches = []
    if dense is not None:
        searches.append(engine.store.search_dense(collection, dense[0], dense[1], flt, limit=limit))
    if keyword and vectors.sparse is not None and vectors.sparse.indices:
        searches.append(engine.store.search_sparse(collection, vectors.sparse, flt, limit=limit))
    results = await asyncio.gather(*searches)
    scored: dict[str, tuple[SearchHit, float]] = {}
    for n, hits in enumerate(results):
        for hit in hits:
            similarity = hit.score if n == 0 and dense is not None else 0.0
            if hit.record_id not in scored or similarity > scored[hit.record_id][1]:
                scored[hit.record_id] = (hit, similarity)
    return sorted(scored.values(), key=lambda pair: -pair[1])


def _own(visibility: Any) -> list[str]:
    """The asker's own audiences among those they may read: what they said for themselves
    (``user:``) and what they wrote (``principal:``) - not the tenant's, a workspace's or a
    thread's, which hold other people's words too."""
    return sorted(k for k in visibility.keys if k.startswith(OWN_AUDIENCES))
