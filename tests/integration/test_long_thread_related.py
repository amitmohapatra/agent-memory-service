"""One long thread (the owner's main use; LoCoMo does not test it): an early value asked about
hundreds of messages later comes back with a context of the most related few, and a later
correction of a value comes with it, after it in time. The window carries only the last
turns, so what was said early reaches the answer through memory alone."""

from __future__ import annotations

import pytest

from memory_service.domain.enums import MessageRole
from memory_service.modules.context.demand import RELATED
from tests.integration.test_statements_follow_the_user import _chat, _say

pytestmark = pytest.mark.integration

#: turns of the person's, each with the assistant's reply: 500 messages
TURNS = 250
LOCKER = "My gym locker code is 4417."
FLIGHT = "My flight to Lisbon is on March 12."
MOVED = "Correction: my flight to Lisbon moved to March 14."
#: What fills the thread between them: everyday talk, each line its own.
TOPICS = (
    "the weather on the walk to work",
    "a recipe for lentil soup",
    "the score of last night's match",
    "a podcast about city gardens",
    "the new bus timetable",
    "a book club pick about whales",
    "fixing a squeaky bike chain",
    "a birthday card for a colleague",
)


def _filler(n: int) -> str:
    return f"Note {n}: today I thought about {TOPICS[n % len(TOPICS)]} for a while."


async def _thread(container, uow_factory):
    here = _chat()
    for n in range(TURNS):
        said = {3: LOCKER, 60: FLIGHT, 215: MOVED}.get(n, _filler(n))
        await _say(container, uow_factory, here, said)
        await _say(container, uow_factory, here, "Noted.", role=MessageRole.ASSISTANT)
    return here


async def test_an_early_value_and_a_later_correction_reach_a_late_question(
    container, uow_factory
) -> None:
    here = await _thread(container, uow_factory)
    builder = container.services["context_builder"]

    locker = await builder.build(here, "What is my gym locker code?", recall=RELATED)
    # a statement about the person stands in the profile, as said, whatever is asked
    assert "4417" in locker.render()
    assert LOCKER not in locker.conversation.rendered, "past the window: from memory alone"

    flight = await builder.build(here, "When is my flight to Lisbon?", recall=RELATED)
    rendered = flight.render()
    assert MOVED in rendered
    if FLIGHT in rendered:  # the earlier value, when shown, comes before its correction
        assert rendered.index(FLIGHT) < rendered.index(MOVED)
    assert flight.held is not None and flight.held.shown <= flight.held.found
