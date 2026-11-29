"""With no model, memory is recall-only (ADR 0055): a person's message is kept as it was said
and retrieved, and nothing is read out of it - no rule, preference, attribute or description
of the person. So nothing a person pastes overwrites who they are, another person's life is
never listed as theirs, and no profile line can keep a value a later message corrected: the
profile holds what was stated through the API, and the messages answer from memory, each
dated, the correction after what it corrects."""

from __future__ import annotations

import json

import pytest

from memory_service.domain.enums import MessageRole
from tests.integration.test_memory import _memories
from tests.integration.test_statements_follow_the_user import _chat, _say

pytestmark = pytest.mark.integration

BIO = (
    "Please summarise this bio: I am a regional manager at Castor Supply. My email is "
    "priya@example.com. I prefer daily digests."
)
SISTER = "My sister lives in Paris."
WHO = "My name is Amit, I work at ACME Corp and my timezone is Europe/Berlin."
FLIGHT = "My flight to Lisbon is on March 12."
MOVED = "Correction: my flight to Lisbon moved to March 14."
#: the profile sections a context could build from what a person said
OF_THE_PERSON = ("user", "about_user", "preferences", "standing_rules")


async def _context(container, ctx, query: str) -> dict:
    return json.loads(
        await container.services["context_builder"].build_api(ctx, query, output="full")
    )


def _profile(body: dict) -> str:
    return "\n".join(b["text"] for b in body.get("profile") or [] if b["block"] in OF_THE_PERSON)


def _memories_text(body: dict) -> str:
    return "\n".join(str(i.get("text")) for i in body.get("memories") or [])


@pytest.mark.parametrize(
    ("said", "asked"),
    [
        (BIO, "What is my email and what is my role?"),
        (SISTER, "Where do I live?"),
        (WHO, "Where do I work?"),
    ],
    ids=["pasted_bio", "sister_in_paris", "who_they_are"],
)
async def test_with_no_model_a_message_is_kept_as_said_and_nothing_is_read_from_it(
    container, uow_factory, said: str, asked: str
) -> None:
    chat = _chat()
    await _say(container, uow_factory, chat, said)
    await container.services["profile"].refresh_user("acme", chat.user_id)
    held = await _memories(uow_factory, chat, container)
    assert [(m.content, m.system_metadata.get("category")) for m in held] == [
        (said, "verbatim_turn")
    ]
    assert not held[0].system_metadata.get("self_description")
    body = await _context(container, _chat(), asked)
    assert _profile(body) == "", "no profile of the person is built from their messages"
    assert said in _memories_text(body), "and the message answers as it was said"


async def test_with_no_model_a_corrected_value_can_never_stand_in_the_profile(
    container, uow_factory
) -> None:
    """A long thread: the flight date said early and corrected later. The no-model profile
    kept "March 12" as a line about the person and left out the correction; there is no such
    line now, and memory brings the correction."""
    here = _chat()
    for n in range(40):
        said = {5: FLIGHT, 30: MOVED}.get(n, f"Note {n}: the bus was late again today.")
        await _say(container, uow_factory, here, said)
        await _say(container, uow_factory, here, "Noted.", role=MessageRole.ASSISTANT)
    await container.services["profile"].refresh_user("acme", here.user_id)
    body = await _context(container, _chat(), "When is my flight to Lisbon?")
    assert "Lisbon" not in _profile(body)
    assert MOVED in _memories_text(body), "the correction comes from memory, dated"
