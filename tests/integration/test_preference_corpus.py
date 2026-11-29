"""How a person's preferences get corrupted, as conversations: what is stored and what the
next context states. A person's rules, preferences and profile hold only what they stated of
themselves, current and once, and never another's.

With no model allowed to read a message, nothing decides whether it gives the speaker's rule
or preference: a pasted policy, "Keep it up!" said to a friend, "My manager says: always cc
her", "Call me when the report is ready" were each filed as the speaker's own by word
patterns. Such a message is kept as said - it still answers a question about it - and is no
rule, instruction or preference of theirs. Where a model is allowed, what it reads decides
(``test_model_reads_first``)."""

from __future__ import annotations

import json

import pytest

from memory_service.modules.context.standing import is_rule
from memory_service.modules.memory.gapfill import GapFill
from tests.integration.test_memory import _memories
from tests.integration.test_model_reads_first import Model, op
from tests.integration.test_statements_follow_the_user import _chat, _say
from tests.support_llm import reads

pytestmark = pytest.mark.integration

#: (what the person typed, a question its words bear on): none of it is how they want things
#: done, and each was filed as their rule, instruction or preference by the patterns
NOT_THEIRS = {
    "pasted": (
        "Summarise this policy for me:\n\nNever share prices with customers. "
        "Always copy legal on contracts.",
        "Can I share prices with the customer?",
    ),
    "chit_chat": ("Keep it up!", "Keep up the good work"),
    "third_person": (
        "My manager says: always cc her on reports.",
        "Who should I cc on the weekly report?",
    ),
    "request": ("Call me when the report is ready.", "When is the report ready?"),
}
#: how a person wants things done, as a memory files it
WISHES = ("rule", "instruction", "preference")
#: what the person said of how they want things done, with no model to read it
OWN = ("Always answer in German.", "Which language should you answer in?")


def _wishes(memories) -> list[str]:
    """What is held as how the person wants things done."""
    return [
        m.content
        for m in memories
        if m.system_metadata.get("category") in WISHES or is_rule(m.system_metadata)
    ]


async def _context(container, ctx, query: str) -> dict:
    return json.loads(
        await container.services["context_builder"].build_api(ctx, query, output="full")
    )


def _listed(body: dict) -> str:
    """The profile's rules and preferences."""
    return "\n".join(
        b["text"]
        for b in body.get("profile") or []
        if b["block"] in ("standing_rules", "preferences")
    )


@pytest.mark.parametrize("case", sorted(NOT_THEIRS))
async def test_with_no_model_a_message_is_no_rule_or_preference_of_the_speaker(
    container, uow_factory, case: str
) -> None:
    said, asked = NOT_THEIRS[case]
    chat = _chat(f"nm_{case}")
    await _say(container, uow_factory, chat, said)
    memories = await _memories(uow_factory, chat, container)
    assert _wishes(memories) == [], "no pattern files it as the speaker's own"
    assert said in [m.content for m in memories], "kept as it was said"
    assert _listed(await _context(container, _chat(chat.user_id), asked)) == ""


async def test_with_no_model_the_persons_own_rule_is_kept_as_said_and_found(
    container, uow_factory
) -> None:
    """Not promoted either - no pattern can tell it from the cases above - and not lost: a
    question its words bear on finds it among the memories."""
    said, asked = OWN
    chat = _chat("nm_own")
    await _say(container, uow_factory, chat, said)
    assert _wishes(await _memories(uow_factory, chat, container)) == []
    body = await _context(container, _chat(chat.user_id), asked)
    assert said in "\n".join(str(i.get("text")) for i in body.get("memories") or [])


async def test_a_preference_said_twice_is_held_once(container, uow_factory) -> None:
    said = "I prefer dark mode."
    chat = _chat("twice")
    fact = f"{chat.user_id} prefers dark mode."
    reading = {"kind": "statement", "ops": [op(fact, said, "preference")]}
    container.services["observation_pipeline"].gapfill = GapFill(Model([reading]))  # type: ignore[arg-type]
    await _say(container, uow_factory, chat, said)
    await _say(container, uow_factory, _chat(chat.user_id), said)
    held = [m.content for m in await _memories(uow_factory, chat, container)]
    assert held.count(fact) == 1, held
    listed = _listed(await _context(container, _chat(chat.user_id), "Which mode do I prefer?"))
    assert listed.count("dark mode") == 1, listed


async def test_another_persons_words_the_model_reads_are_a_fact_not_a_preference(
    container, uow_factory
) -> None:
    said = "My manager prefers weekly reports."
    chat = _chat("manager")
    reading = {
        "kind": "statement",
        "ops": [op(f"{chat.user_id}'s manager {said[11:]}", said, "fact")],
    }
    container.services["observation_pipeline"].gapfill = GapFill(Model([reading]))  # type: ignore[arg-type]
    await _say(container, uow_factory, chat, said)
    assert _wishes(await _memories(uow_factory, chat, container)) == []
    assert "weekly" not in _listed(
        await _context(container, _chat(chat.user_id), "How often do I want reports?")
    )


async def test_who_the_person_is_is_said_once_in_a_context(container, uow_factory) -> None:
    """A model's reading of who the person is goes to the ``user`` block; it was listed again
    among the preferences, so the same line reached the prompt twice (Haiku, 2026-11-29)."""
    said = "I work at ACME Corp."
    chat = _chat("once")
    reads(container, profiles=[said])
    await _say(container, uow_factory, chat, said)
    await container.services["profile"].refresh_user("acme", chat.user_id)
    rendered = json.loads(
        await container.services["context_builder"].build_api(
            _chat(chat.user_id), "Where do I work?"
        )
    )["rendered"]
    assert rendered.count(said.rstrip(".")) == 1, rendered
