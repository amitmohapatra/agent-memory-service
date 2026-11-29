"""What a read needs beyond the general search: the one owner of the two decisions that change
what is fetched or how it is arranged (ADR 0052).

Every question takes the general search (``router.QueryRouter`` with ``cues=False``: every
store, the same graph depth, summaries among the candidates; an exact identifier is still
looked up, since it reads a code, not wording). Two things the search alone cannot know:

* **past**: the question asks what was true before something changed. Then an earlier value
  answers it, and the read keeps earlier values where they rank instead of after every current
  one (ADR 0041, lever 3); otherwise the latest value of a slot leads.
* **earlier_chat** / **continues**: the message points to an earlier conversation with the
  assistant, or carries on from something said before it. Then what the assistant answered
  in the user's earlier conversations is read (ADR 0044, within the limit #128 set).

How they are decided is :data:`ReadNeedsMode` (``RetrievalSettings.read_needs``):

* ``words``: the English-and-some-languages word patterns of ``router`` (today's behaviour,
  kept so the two paths can be compared until the gate passes);
* ``nli``: the multilingual NLI head the repository owns (``FROZEN_MODELS.nli``): the question
  is the premise and each need a hypothesis, in any language the head reads;
* ``none``: no decision at all - replaced values always in their own section with the latest
  value leading, and earlier conversations always read.

The decision runs beside retrieval, never in front of it: :meth:`NeedsReader.start` begins it
and a reader awaits it only where it uses it. The engine and the context builder ask for the
same query's decision once (a small memo), so one question is classified once.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal

from memory_service.modules.retrieval import router

if TYPE_CHECKING:
    from memory_service.ports.models import NLIProvider

ReadNeedsMode = Literal["words", "nli", "none"]

#: The hypotheses the NLI head is asked, the question being the premise. English: the head is
#: trained cross-lingually (XNLI), so a premise in another language is read against them.
HYPOTHESES: Final[dict[str, str]] = {
    "past": "The question asks what something was before it changed.",
    "earlier_chat": "The message refers to something said in an earlier conversation.",
    "continues": "The message continues from something said just before it.",
}
#: How many queries' decisions are kept (the engine and the builder ask for the same one).
MEMO: Final = 256


@dataclass(frozen=True)
class ReadNeeds:
    """What one read needs beyond the general search, and how that was decided."""

    past: bool = False
    earlier_chat: bool = False
    continues: bool = False
    by: ReadNeedsMode = "words"
    #: the NLI head's entailment per need (``nli`` only)
    scores: dict[str, float] = field(default_factory=dict)


class NeedsReader:
    """Decides :class:`ReadNeeds` for a query, by :data:`ReadNeedsMode`."""

    def __init__(
        self,
        mode: ReadNeedsMode = "words",
        nli: NLIProvider | None = None,
        *,
        threshold: float = 0.5,
    ) -> None:
        if mode == "nli" and nli is None:
            raise ValueError("read_needs='nli' needs the NLI head")
        self.mode: ReadNeedsMode = mode
        self.nli = nli
        self.threshold = threshold
        self._memo: OrderedDict[str, asyncio.Task[ReadNeeds]] = OrderedDict()

    @property
    def cues(self) -> bool:
        """Whether the router's word cues still route (``words``) or every question takes the
        general search."""
        return self.mode == "words"

    def start(self, query: str) -> asyncio.Task[ReadNeeds]:
        """Begin deciding ``query`` (or join the decision already begun): await it where it is
        used, so it runs beside retrieval."""
        task = self._memo.get(query)
        if task is not None and not (task.done() and task.cancelled()):
            self._memo.move_to_end(query)
            return task
        task = asyncio.ensure_future(self._decide(query))
        self._memo[query] = task
        while len(self._memo) > MEMO:
            self._memo.popitem(last=False)
        return task

    async def read(self, query: str) -> ReadNeeds:
        return await asyncio.shield(self.start(query))

    async def _decide(self, query: str) -> ReadNeeds:
        if self.mode == "none":
            return ReadNeeds(earlier_chat=True, by="none")
        if self.mode == "words":
            return ReadNeeds(
                past=bool(router._HISTORY.search(query)),
                earlier_chat=router.points_to_earlier_chat(query),
                continues=router.continues(query),
                by="words",
            )
        assert self.nli is not None
        names = list(HYPOTHESES)
        scored = await self.nli.entail_groups([([query], HYPOTHESES[n]) for n in names])
        scores = {n: round(max(s.entailment for s in group), 4) for n, group in zip(names, scored, strict=True)}
        return ReadNeeds(
            past=scores["past"] >= self.threshold,
            earlier_chat=scores["earlier_chat"] >= self.threshold,
            continues=scores["continues"] >= self.threshold,
            by="nli",
            scores=scores,
        )
