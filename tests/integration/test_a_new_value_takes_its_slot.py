"""A new value of who the person is, read by a model, takes the old one's place: the old one
is no line of the profile's ``user`` block once replaced, the new one is filed where the old
one was, and the replacement is judged by what the model said of the old one. Found with
Haiku ("I work at ACME Corp." ... "Actually, I moved to Globex last month.", 2026-11-29): the
block listed both employers, or neither."""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest

from memory_service.domain.enums import TemporalStatus
from memory_service.modules.memory.gapfill import GapFill
from memory_service.modules.memory.replacement import CrossConversationReplacement
from memory_service.ports.models import NLIScore
from tests.integration.test_memory import _memories
from tests.integration.test_model_reads_first import Model, op
from tests.integration.test_replacement_across_conversations import ScriptedNLI
from tests.integration.test_statements_follow_the_user import _chat, _say

pytestmark = pytest.mark.integration

SAID = ("I work at ACME Corp.", "Actually, I moved to Globex last month.")
FIRST = {"kind": "statement", "ops": [op("u works at ACME Corp.", SAID[0], "profile")]}
MOVED = "I moved to Globex last month."
#: what the model claims of the old value, and the fuller words it also read
CLAIM, FULLER = "u works at Globex.", "u moved to Globex in October 2026."


def _change(kind: str, *extra: dict) -> dict:
    change = {**op(CLAIM, MOVED, kind), "op": "update", "target": 1}
    return {"kind": "statement", "ops": [change, *extra]}


class Head:
    """A trained head's interface, scripted as Haiku's run read it (the fp32 head's scores):
    the claim contradicts the old employer at 0.98; the fuller words, which name no employer,
    only at 0.53 (between the change and the earlier bars); the fuller words say the claim."""

    representative = True

    def __init__(self) -> None:
        self.asked: list[tuple[str, str, float]] = []

    async def entail_groups(
        self, groups: Sequence[tuple[Sequence[str], str]]
    ) -> list[list[NLIScore]]:
        out = []
        for premises, hypothesis in groups:
            row = []
            for premise in premises:
                c = self._contradiction(premise, hypothesis)
                e = 0.95 if (premise, hypothesis) == (FULLER, CLAIM) else 0.01
                self.asked.append((premise, hypothesis, c))
                row.append(NLIScore(entailment=e, neutral=max(0.0, 1 - c - e), contradiction=c))
            out.append(row)
        return out

    @staticmethod
    def _contradiction(a: str, b: str) -> float:
        pair = {a, b}
        if "u works at ACME Corp." not in pair:
            return 0.01
        other = (pair - {"u works at ACME Corp."}).pop() if len(pair) > 1 else ""
        return {CLAIM: 0.98, FULLER: 0.53}.get(other, 0.01)


async def _user_block(container, user_id: str) -> str:
    await container.services["profile"].refresh_user("acme", user_id)
    body = json.loads(
        await container.services["context_builder"].build_api(
            _chat(user_id), "Where do I work?", output="full"
        )
    )
    return "\n".join(b["text"] for b in body.get("profile") or [] if b["block"] == "user")


async def _told(container, uow_factory, second: dict, head) -> object:
    pipeline = container.services["observation_pipeline"]
    pipeline.replacement = CrossConversationReplacement(head)
    nli = head if isinstance(head, Head) else None
    pipeline.gapfill = GapFill(Model([FIRST, second]), nli=nli)  # type: ignore[arg-type]
    chat = _chat("job")
    await _say(container, uow_factory, chat, SAID[0])
    await _say(container, uow_factory, _chat(chat.user_id), SAID[1])
    return chat


async def test_an_attribute_marked_an_earlier_value_leaves_the_user_block(
    container, uow_factory
) -> None:
    """The model names the update; the head's doubt (between the change and the earlier
    bars) marks the old value earlier rather than closing it. The block listed both."""
    chat = await _told(
        container, uow_factory, _change("profile"), ScriptedNLI(0.5, ("ACME", "Globex"))
    )
    block = await _user_block(container, chat.user_id)
    assert "Globex" in block and "ACME" not in block, block


async def test_a_new_value_of_an_attribute_the_model_types_a_fact_keeps_its_place(
    container, uow_factory
) -> None:
    """The model names the update but types the new value a fact: the old attribute was
    closed, and the block said nothing of where the person works."""
    chat = await _told(
        container, uow_factory, _change("fact"), ScriptedNLI(0.97, ("ACME", "Globex"))
    )
    block = await _user_block(container, chat.user_id)
    assert "Globex" in block and "ACME" not in block, block


async def test_a_change_is_judged_by_what_the_model_claimed_and_kept_in_its_fuller_words(
    container, uow_factory
) -> None:
    """The model's update ("u works at Globex.") and its fuller reading of the same words
    ("u moved to Globex in October 2026.") are one change: the fuller words are kept, and the
    claim is what the old value is judged against. Judged by the fuller words, which name no
    employer, the head doubted (0.53) and the old value stayed current."""
    head = Head()
    chat = await _told(container, uow_factory, _change("profile", op(FULLER, MOVED, "event")), head)
    held = await _memories(uow_factory, chat, container, include_superseded=True)
    by_text = {m.content: m for m in held}
    assert FULLER in by_text and CLAIM not in by_text, sorted(by_text)
    old = by_text["u works at ACME Corp."]
    assert old.temporal.status is TemporalStatus.SUPERSEDED, old.system_metadata
    judged = [c for p, h, c in head.asked if {p, h} == {CLAIM, "u works at ACME Corp."}]
    assert judged and max(judged) >= 0.97, head.asked
    assert "Globex" in await _user_block(container, chat.user_id)
