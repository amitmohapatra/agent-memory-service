"""A message a search returns says when it was said, to the second, and whether it is from the
conversation asking (``said_at``, ``here``). With two conversations open, "what was my previous
question?" got the user's messages of both with only their day: one run of two answered with
the other conversation's question, and the agent made a second call to learn a message's time."""

from __future__ import annotations

from datetime import datetime

import pytest

from memory_service.domain.enums import MessageRole
from tests.integration.test_statements_follow_the_user import _chat, _say

pytestmark = pytest.mark.integration


async def _two_open(container, uow_factory):
    a, b = _chat("u1"), _chat("u1")
    await _say(container, uow_factory, a, "A: what is the stock of the tote?")
    await _say(container, uow_factory, b, "B: when does store 12 open?")
    await _say(container, uow_factory, a, "A: and of the cardigan?")
    await _say(container, uow_factory, b, "B: who manages store 40?")
    await _say(container, uow_factory, _chat("u2"), "Another person's question.")
    return a, b


async def test_a_message_says_when_it_was_said_and_whether_it_is_from_here(
    container, uow_factory
) -> None:
    _, b = await _two_open(container, uow_factory)
    tools = container.services["agent_tools"]
    found = await tools.call(b, "memory_search", {"query": "my last question", "order": "newest"})
    said = {i["text"].split(": ", 1)[1][:1]: i for i in found if i["kind"] == "message"}
    assert all(i["here"] is True for i in found if "B:" in i["text"])
    assert all(i["here"] is False for i in found if "A:" in i["text"])
    assert {"A", "B"} <= set(said)
    assert not any("Another person" in i["text"] for i in found)
    for item in found:
        moment = datetime.fromisoformat(item["said_at"])
        assert moment.tzinfo is not None and moment.date().isoformat() == item["observed_on"]
    times = [i["said_at"] for i in found]
    assert times == sorted(times, reverse=True), "newest first, to the second"


async def test_only_this_conversation_when_asked_and_no_mark_without_one(
    container, uow_factory
) -> None:
    a, b = await _two_open(container, uow_factory)
    tools = container.services["agent_tools"]
    here = await tools.call(b, "memory_search", {"query": "q", "order": "newest", "here": True})
    assert here and all("B:" in i["text"] and i["here"] is True for i in here)
    nowhere = a.model_copy(update={"thread_id": None})
    found = await tools.call(nowhere, "memory_search", {"query": "q", "order": "newest"})
    assert found and all("here" not in i for i in found)


async def test_a_message_found_by_its_words_carries_both_too(container, uow_factory) -> None:
    _, b = await _two_open(container, uow_factory)
    await _say(container, uow_factory, b, "Thanks.", role=MessageRole.ASSISTANT)
    tools = container.services["agent_tools"]
    found = await tools.call(b, "memory_search", {"query": "cardigan", "kinds": ["message"]})
    [cardigan] = [i for i in found if "cardigan" in i["text"]]
    assert cardigan["here"] is False and cardigan["said_at"]
