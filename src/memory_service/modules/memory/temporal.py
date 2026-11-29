"""Relative dates a memory names, resolved against the moment it was observed.

"We met three days ago" is only a fact together with the date it was said on, and a reader
handed the line six weeks later has to do that arithmetic itself - which is the step LoCoMo's
temporal questions measure and the step a model is worst at. The observation carries the
date (``occurred_at`` becomes the memory's ``observed_at``), so the phrase is resolved once,
at ingest, and rendered beside the text: ``three days ago (2023-05-05)``.

``dateparser`` (BSD-3, 200 locales) does the resolving, with the observation's own moment as
``RELATIVE_BASE`` and only its relative-time parser enabled, so an absolute date in the text
("8 May 2023") is left as it is and a bare number is never read as a day. The cue words that
decide whether a text is worth parsing at all come from dateparser's own locale data, so the
pre-check and the parser cannot disagree about what a relative expression looks like.

**Weekday-relative phrases are deliberately NOT resolved.** ``relative-time`` covers named
offsets (``yesterday``, ``tomorrow``) and counted ones (``three days ago``, ``last week``) in
every language below, but not ``last Tuesday``. Reaching those needs dateparser's
``absolute-time`` parser, and measured on this base it resolves the weekday correctly while
also reading the word "we" as a Wednesday (``we`` -> 2023-05-03) and annotating the absolute
dates this module exists to leave alone. An unresolved phrase costs the reader one inference;
a phrase resolved to the wrong day silently corrupts the answer, so the parser stays narrow.
Same rule as the measurement protocol: unmeasured, never wrong.

Those that are unambiguous in English are resolved by rule instead (``_english``): "last
Friday" (the most recent Friday before the day it was said), "next Tuesday", "last weekend",
"this weekend", "this morning", "tonight", and the vague counts ("a few days ago", "a couple of
weeks ago") as the range they allow. A named period is a range, not a day: "last week" is the
Monday-to-Sunday before, "last month" the calendar month, "last year" the calendar year
(``2023-06-01..2023-06-30``), which is what a question naming that period is matched against
(``retrieval.periods``). A bare weekday ("on Friday"), "next weekend" and the seasons stay
unresolved: past or coming, and which hemisphere, is not in the words.

A count that says its direction ("three days ago", "hace dos semanas", "قبل 3 أيام", "2 हफ़्ते
पहले", "ten days from today") is read by rule too, in every pack language, from the words in
``counted.json`` (``_counted``): dateparser's locale data has no count in words in Spanish,
Hindi or Arabic ("dos", "एक"), no second word for "ago" or "week" (Arabic "قبل", Hindi
"हफ़्ता"), no Arabic dual ("أسبوعين", two weeks), and reads "ten days from today" as today.
The same words say where a count is from something else - "3 days before the meeting",
"शादी से 3 दिन पहले" (three days before the wedding), "قبل شهر رمضان" (before Ramadan) - and
such a count is no day, by the rule or by dateparser.

Nothing here is generated text: the phrase is the memory's own words and the date is
arithmetic on the observation's timestamp.

Cost, measured on this host (4 cores): 0.84 ms when the cue pre-check rejects the text (the
common case) and 6-27 ms when it parses, on the ingest path only. The read path never calls
this; the resolved pairs are already in the payload.
"""

from __future__ import annotations

import calendar
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any, Final

from memory_service.domain.fiscal import FiscalCalendar, resolve_fiscal_mentions
from memory_service.domain.script import Script, detect_script

#: The dateparser languages tried for a script: the twelve the service is measured in, plus
#: the other languages commonly written in the same script. Fewer languages is faster and
#: less ambiguous, so the list is per script rather than every locale dateparser knows.
LANGUAGES: dict[Script, tuple[str, ...]] = {
    Script.LATIN: ("en", "de", "es", "fr", "pt", "it", "ro", "tr", "vi", "nl"),
    Script.CYRILLIC: ("ru", "uk", "bg"),
    Script.GREEK: ("el",),
    Script.ARABIC: ("ar", "fa"),
    Script.HEBREW: ("he",),
    Script.DEVANAGARI: ("hi",),
    Script.BENGALI: ("bn",),
    Script.THAI: ("th",),
    Script.HAN: ("zh",),
    Script.KANA: ("ja",),
    Script.HANGUL: ("ko",),
}
#: relative expressions kept per text; a memory is one to three sentences
MAX_MENTIONS = 6


@dataclass(frozen=True)
class DatedMention:
    """A relative expression as written, and the calendar date it resolves to."""

    text: str
    date: str

    def as_dict(self) -> dict[str, str]:
        return {"text": self.text, "date": self.date}


@dataclass(frozen=True)
class _Cues:
    phrases: tuple[str, ...]
    patterns: tuple[re.Pattern[str], ...]
    #: the named expressions ("today", "tomorrow", "next week", "heute", "आज"): a day the
    #: words fix on their own, unlike a count ("in three weeks")
    named: frozenset[str]
    #: the connectives dateparser skips ("and", "on", "de"): a found phrase may start or
    #: end with one, and the mention rendered beside the text should not
    skip: frozenset[str]

    def found_in(self, text: str) -> bool:
        lowered = text.casefold()
        return any(phrase in lowered for phrase in self.phrases) or any(
            pattern.search(lowered) for pattern in self.patterns
        )


@cache
def _cues(languages: tuple[str, ...]) -> _Cues:
    """Every relative expression dateparser knows for these languages: the named ones
    (``yesterday``, ``last week``, ``今天``) and the numeric patterns (``3 days ago``)."""
    from dateparser.languages.loader import default_loader

    phrases: set[str] = set()
    patterns: list[re.Pattern[str]] = []
    named: set[str] = set()
    skip: set[str] = set()
    for language in languages:
        info = default_loader.get_locale(language).info
        phrases.update(word.casefold() for word in info.get("ago") or ())
        for words in (info.get("relative-type") or {}).values():
            named.update(word.casefold() for word in words)
        phrases.update(named)
        for expressions in (info.get("relative-type-regex") or {}).values():
            patterns.extend(re.compile(expression, re.IGNORECASE) for expression in expressions)
        skip.update(word.casefold() for word in info.get("skip") or () if word.strip().isalpha())
    return _Cues(
        tuple(sorted(phrases, key=len, reverse=True)),
        tuple(patterns),
        frozenset(named),
        frozenset(skip),
    )


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_VAGUE_DAYS = {  # how far back "a few days ago" and the like may reach: (most, least) days
    ("few", "days"): (6, 2),
    ("couple", "days"): (3, 2),
    ("few", "weeks"): (35, 14),
    ("couple", "weeks"): (21, 10),
    ("few", "months"): (150, 45),
    ("couple", "months"): (90, 45),
}
_ENGLISH = re.compile(
    r"\b(?:(?P<wd_dir>last|next)\s+(?P<wd>" + "|".join(_WEEKDAYS) + r")"
    r"|(?P<we_dir>last|this)\s+weekend"
    r"|(?P<today>this\s+(?:morning|afternoon|evening)|tonight|earlier\s+today)"
    r"|(?P<p_dir>last|next)\s+(?P<period>week|month|year)"
    r"|(?:a\s+)?(?P<vague>few|couple(?:\s+of)?|several)\s+(?P<unit>days|weeks|months)\s+ago)\b",
    re.IGNORECASE,
)


def _span(first: date, last: date) -> str:
    return first.isoformat() if first == last else f"{first.isoformat()}..{last.isoformat()}"


def _weekday(m: re.Match[str], day: date) -> str:
    wanted = _WEEKDAYS.index(m.group("wd").lower())
    if m.group("wd_dir").lower() == "last":
        at = day - timedelta(days=(day.weekday() - wanted) % 7 or 7)
    else:
        at = day + timedelta(days=(wanted - day.weekday()) % 7 or 7)
    return _span(at, at)


def _weekend(m: re.Match[str], day: date) -> str:
    if m.group("we_dir").lower() == "this":
        ahead = day.weekday() < 5
        saturday = (
            day + timedelta(days=5 - day.weekday())
            if ahead
            else day - timedelta(days=day.weekday() - 5)
        )
    elif day.weekday() >= 5:
        saturday = day - timedelta(days=day.weekday() - 5 + 7)
    else:
        saturday = day - timedelta(days=day.weekday() + 2)
    return _span(saturday, saturday + timedelta(days=1))


def _period(m: re.Match[str], day: date) -> str:
    step = -1 if m.group("p_dir").lower() == "last" else 1
    period = m.group("period").lower()
    if period == "week":
        monday = day - timedelta(days=day.weekday()) + timedelta(weeks=step)
        return _span(monday, monday + timedelta(days=6))
    if period == "month":
        month = day.month - 1 + step
        year, month = day.year + month // 12, month % 12 + 1
        return _span(date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1]))
    return _span(date(day.year + step, 1, 1), date(day.year + step, 12, 31))


def _vague(m: re.Match[str], day: date) -> str:
    vague = m.group("vague").lower()
    word = "few" if vague == "several" else vague.split()[0]
    most, least = _VAGUE_DAYS[(word, m.group("unit").lower())]
    return _span(day - timedelta(days=most), day - timedelta(days=least))


_RULES = (
    ("wd", _weekday),
    ("we_dir", _weekend),
    ("today", lambda _m, day: _span(day, day)),
    ("period", _period),
    ("vague", _vague),
)


def _english(text: str, base: datetime) -> list[DatedMention]:
    """The English relative expressions dateparser's relative-time parser leaves out, and
    the named periods as ranges (module docstring)."""
    day = base.date()
    out: list[DatedMention] = []
    for m in _ENGLISH.finditer(text):
        rule = next(fn for group, fn in _RULES if m.group(group))
        out.append(DatedMention(text=m.group(0), date=rule(m, day)))
    return out


#: The words of a counted offset that says its direction, per pack language (module docstring).
COUNTED: Final = Path(__file__).with_name("counted.json")
_UNITS: Final = ("day", "week", "month", "year")
#: where a clause ends: what a unit word that counts one on its own ("قبل شهر.") is followed by
_CLAUSE_END: Final = re.compile(r"\s*(?:$|[.!?;:,،؛؟।)\]\"'])")
#: the marks a word in the data may be written with or without: Arabic diacritics and the
#: tatweel, the Hindi nukta
_MARKS: Final = re.compile("[ً-ْٰـ़]")


def _folded(word: str) -> str:
    return _MARKS.sub("", unicodedata.normalize("NFKC", word).casefold())


@dataclass(frozen=True)
class _Counting:
    """One language's counted offsets (``counted.json``): the phrases that say their direction,
    each with it (-1 back from the day said, 1 ahead of it), a count and its unit alone, the
    words around a count that count it from something else, and the counts in words."""

    phrases: tuple[tuple[re.Pattern[str], int], ...]
    bare: re.Pattern[str]
    bare_after: re.Pattern[str] | None
    other_before: re.Pattern[str] | None
    other_after: re.Pattern[str] | None
    numbers: dict[str, int]
    dual: dict[str, int]
    singular: dict[str, int]

    def read(self, text: str, day: date) -> tuple[list[DatedMention], list[str]]:
        """The days ``text``'s counted offsets name, and the counts it names from something
        else (casefolded): no other reading may make those a day either."""
        found: list[DatedMention] = []
        refused: list[str] = []
        taken: list[tuple[int, int]] = []
        for pattern, step in self.phrases:
            for m in pattern.finditer(text):
                if not any(s < m.end() and m.start() < e for s, e in taken):
                    taken.append(m.span())
                    self._phrase(m, step, text, day, found, refused)
        for m in self.bare.finditer(text):
            inside = any(s <= m.start() and m.end() <= e for s, e in taken)
            if not inside and self._elsewhere(m, text, self.bare_after):
                refused.append(m.group(0).casefold())
        return found, refused

    def _phrase(
        self,
        m: re.Match[str],
        step: int,
        text: str,
        day: date,
        found: list[DatedMention],
        refused: list[str],
    ) -> None:
        unit = next(u for u in _UNITS if m.group(u) is not None)
        count = self._count(m, unit, text)
        if count is None:
            if _folded(m.group(unit)) in self.singular:
                refused.append(m.group(0).casefold())  # "قبل شهر رمضان": before Ramadan
        elif self._elsewhere(m, text, self.other_after):
            refused.append(m.group(0).casefold())
        else:
            at = _shifted(day, unit, step * count)
            found.append(DatedMention(text=m.group(0), date=at.isoformat()))

    def _count(self, m: re.Match[str], unit: str, text: str) -> int | None:
        said = m.group("count")
        if said is not None:
            return int(said) if said.isdecimal() else self.numbers.get(_folded(said))
        word = _folded(m.group(unit))
        if word in self.dual:
            return self.dual[word]
        return self.singular.get(word) if _CLAUSE_END.match(text, m.end(unit)) else None

    def _elsewhere(self, m: re.Match[str], text: str, after: re.Pattern[str] | None) -> bool:
        """The count is from something else: a word just before it, or just after its unit."""
        unit = next(u for u in _UNITS if m.group(u) is not None)
        start = m.start("count") if m.group("count") is not None else m.start(unit)
        before = self.other_before is not None and self.other_before.search(text, 0, start)
        return bool(before or (after is not None and after.match(text, m.end(unit))))


def _shifted(day: date, unit: str, count: int) -> date:
    """``day`` moved by ``count`` units; a month or a year onto a shorter month keeps its
    last day (a month before 31 March is 28 February), as dateparser does."""
    if unit in ("day", "week"):
        return day + timedelta(days=count * (7 if unit == "week" else 1))
    month = day.month - 1 + count * (12 if unit == "year" else 1)
    year, month = day.year + month // 12, month % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


@cache
def _countings() -> dict[str, _Counting]:
    """Every language's counted offsets, from ``counted.json``."""
    data = json.loads(COUNTED.read_text(encoding="utf-8"))["languages"]
    return {lang: _counting(lang, words) for lang, words in data.items()}


def _counting(lang: str, words: dict[str, Any]) -> _Counting:
    from memory_service.modules.memory.statements import _AFTER, _BEFORE, _compile_term

    def any_of(terms: list[str]) -> str:
        return "|".join(_compile_term(t, lang, ()) for t in sorted(terms, key=len, reverse=True))

    def whole(pattern: str) -> re.Pattern[str]:
        return re.compile(_BEFORE + pattern + _AFTER, re.IGNORECASE)

    def just_before(terms: list[str]) -> re.Pattern[str] | None:
        return re.compile(rf"{_BEFORE}(?:{any_of(terms)})\s+$", re.IGNORECASE) if terms else None

    def just_after(terms: list[str]) -> re.Pattern[str] | None:
        return re.compile(rf"\s+(?:{any_of(terms)}){_AFTER}", re.IGNORECASE) if terms else None

    count = rf"(?P<count>\d+|{any_of(list(words['numbers']))})"
    unit = "(?:" + "|".join(f"(?P<{u}>{any_of(words['units'][u])})" for u in _UNITS) + ")"
    back, ago, ahead, lead = (
        any_of(words[k]) for k in ("ago_before", "ago_after", "ahead_after", "ahead_lead")
    )
    lead = rf"(?:(?:{lead})\s+)?" if lead else ""
    shapes = (
        (back, rf"(?:{back})\s+(?:{count}\s+)?{unit}", -1),
        (ago, rf"(?:{count}\s+)?{unit}\s+(?:{ago})", -1),
        (ahead, rf"{lead}{count}\s+{unit}\s+(?:{ahead})", 1),
    )
    phrases = tuple((whole(shape), step) for said, shape, step in shapes if said)
    return _Counting(
        phrases=phrases,
        bare=whole(rf"{count}\s+{unit}"),
        # after a lone count, a word for "ago" that belongs before one counts from elsewhere too
        bare_after=just_after([*words["other_after"], *words["ago_before"]]),
        other_before=just_before(words["other_before"]),
        other_after=just_after(words["other_after"]),
        numbers={_folded(w): n for w, n in words["numbers"].items()},
        dual={_folded(w): n for w, n in words["dual"].items()},
        singular={_folded(w): n for w, n in words["singular"].items()},
    )


def _counted(
    text: str, base: datetime, languages: tuple[str, ...], ruled: list[DatedMention]
) -> tuple[list[DatedMention], list[str]]:
    """The counted offsets that say their direction, in every language of the script the data
    has words for, but those the English rules already read; and the refused counts."""
    found: list[DatedMention] = []
    refused: list[str] = []
    taken = [m.text.casefold() for m in ruled]
    for counting in filter(None, map(_countings().get, languages)):
        days, refusals = counting.read(text, base.date())
        found += [m for m in days if not any(_overlap(m.text.casefold(), t) for t in taken)]
        refused += refusals
    return found, refused


def _overlap(one: str, other: str) -> bool:
    return one in other or other in one


def resolve_dated_mentions(
    text: str, *, base: datetime, script: Script, limit: int = MAX_MENTIONS
) -> list[DatedMention]:
    """The relative dates ``text`` names, resolved against ``base``, in the order the text
    names them; empty for a script with no parser, a text with no relative cue, or a text
    that names none."""
    languages = LANGUAGES.get(script)
    if languages is None or not text.strip():
        return []
    out = _english(text, base) if script is Script.LATIN else []
    counted, refused = _counted(text, base, languages, out)
    out += counted
    seen = {m.text.casefold() for m in out}
    if _cues(languages).found_in(text):
        from dateparser.search import search_dates

        cues = _cues(languages)
        settings = {
            "PARSERS": ["relative-time"],
            "RELATIVE_BASE": base.replace(tzinfo=None),
            "PREFER_DATES_FROM": "past",
            "RETURN_AS_TIMEZONE_AWARE": False,
        }
        ruled = [*seen, *refused]
        found = search_dates(text, languages=list(languages), settings=settings) or ()
        for found_phrase, when in found:
            phrase = _as_a_day(
                found_phrase, when, text, base=base, languages=languages, named=cues.named
            )
            if phrase is None:
                continue  # a length of time
            phrase = _unbroken(phrase, when.date(), base, languages)
            cleaned = _trimmed(phrase, cues.skip).casefold()
            # a phrase the rules already read (the English ones as a range, a count as the day
            # it names) is not read again, nor a count the rules found counted from elsewhere
            if not cleaned or cleaned in seen or any(_overlap(cleaned, r) for r in ruled):
                continue
            seen.add(cleaned)
            out.append(DatedMention(text=_trimmed(phrase, cues.skip), date=when.date().isoformat()))
    lowered = text.casefold()
    out.sort(key=lambda m: lowered.find(m.text.casefold()))
    return out[:limit]


#: words before a found phrase it may be read with: the search can cut an expression short
_CONTEXT_WORDS = 3


def _as_a_day(
    phrase: str,
    when: datetime,
    text: str,
    *,
    base: datetime,
    languages: tuple[str, ...],
    named: frozenset[str],
) -> str | None:
    """``phrase`` as the day it names, or None when dateparser's own reading makes it a
    length of time.

    The relative-time parser reads a bare count ("32 Tage", "durante tres semanas", "32
    يومًا") as that long ago only because it was told to prefer the past: read again
    preferring the future, it moves, since its words fix no direction. A phrase that says its
    direction ("vor 3 Tagen", "hace 3 días", "3 दिन पहले") resolves the same either way.
    The search can cut that direction off ("il y a 3 jours" is reported as "a 3 jours"), so
    a phrase that moves is read once more with up to ``_CONTEXT_WORDS`` words before it, and
    the widest reading that names the same day either way is the phrase.

    A count ahead with nothing to count from ("in drei Wochen", "dans 2 mois", "2 महीने में")
    is how long something takes as often as the day it ends, so it is kept only when it is,
    or names, one of the locale's named days ("tomorrow", "next week", the "today" of "two
    weeks from today"). Every word here is dateparser's locale data, in each of its languages.
    """
    day = when.date()
    said = next(
        (
            candidate
            for candidate in _with_context(phrase, text)
            # the search already read ``phrase`` itself preferring the past: ``day``
            if (candidate is phrase or _read(candidate, "past", base, languages) == day)
            and _read(candidate, "future", base, languages) == day
        ),
        None,
    )
    if said is None:
        return None
    if day <= base.date() or any(word in said.casefold() for word in named):
        return said
    return None


def _with_context(phrase: str, text: str) -> list[str]:
    """``phrase``, then the same with one, two, ... of the words before it in ``text``,
    widest first after the phrase itself."""
    at = text.casefold().find(phrase.casefold())
    before = text[:at].split() if at > 0 else []
    widened = [
        " ".join([*before[-n:], text[at : at + len(phrase)]])
        for n in range(min(_CONTEXT_WORDS, len(before)), 0, -1)
    ]
    return [phrase, *widened]


def _read(phrase: str, prefer: str, base: datetime, languages: tuple[str, ...]) -> date | None:
    from dateparser import parse

    settings = {
        "PARSERS": ["relative-time"],
        "RELATIVE_BASE": base.replace(tzinfo=None),
        "PREFER_DATES_FROM": prefer,
        "RETURN_AS_TIMEZONE_AWARE": False,
    }
    read = parse(phrase, languages=list(languages), settings=settings)
    return read.date() if read is not None else None


#: Where a sentence breaks inside a found phrase: the search reads across it ("16: today").
_BREAK: Final = re.compile(r"[,:;]")


def _unbroken(phrase: str, day: date, base: datetime, languages: tuple[str, ...]) -> str:
    """``phrase`` from its last break in the sentence on, when that part names the same day
    alone: "Note 16: today" was found as "16: today"."""
    tail = _BREAK.split(phrase)[-1].strip()
    if tail and tail != phrase and _read(tail, "past", base, languages) == day:
        return tail
    return phrase


def _trimmed(phrase: str, skip: frozenset[str]) -> str:
    """The phrase without the connectives the search swept up around it.

    The search reports the words around an expression that *could* have belonged to a date
    ("yesterday and", "on last week"); the mention rendered beside the text should be the
    expression itself. Only dateparser's own skip words are removed, so "hace 2 días" keeps
    its "hace" and "three days ago" keeps its "ago".
    """
    words = phrase.split()
    while words and words[-1].casefold().strip(".,;:") in skip:
        words.pop()
    while words and words[0].casefold().strip(".,;:") in skip:
        words.pop(0)
    return " ".join(words)


def dated_mentions(
    text: str, *, base: datetime, fiscal: FiscalCalendar | None = None
) -> list[dict[str, str]]:
    """Every relative date ``text`` names, as the payload stores them: the fiscal phrases
    first when the deployment has a retail calendar ("last week" is then a fiscal week, not
    seven days back), then the calendar-date phrases they do not already cover."""
    out = (
        [m.as_dict() for m in resolve_fiscal_mentions(text, base=base, calendar=fiscal)]
        if fiscal is not None
        else []
    )
    covered = {m["text"].casefold() for m in out}
    for mention in resolve_dated_mentions(text, base=base, script=detect_script(text)):
        if mention.text.casefold() not in covered and len(out) < MAX_MENTIONS:
            out.append(mention.as_dict())
    return out
