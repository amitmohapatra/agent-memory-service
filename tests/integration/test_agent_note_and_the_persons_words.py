"""What a person says is theirs, whatever an agent noted of it. An agent that notes the
person's words with ``memory_remember`` before the service reads the message held the only
copy: the person's reading was dropped as "already held", so "for this week only, no Acme
orders" lived on as the agent's note with no end, and was followed after the week. The
person's reading is kept, with its end, and the agent's note of the same statement gives way
to it: one statement, the person's."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.enums import TemporalStatus, Visibility
from memory_service.domain.observation import ProcessingHints
from memory_service.modules.jobs.registry import register_handlers
from memory_service.modules.memory.gapfill import GapFill
from tests.integration.test_memory import _memories, _observe
from tests.integration.test_model_reads_first import Model, op

pytestmark = pytest.mark.integration

PERSON = MemoryExecutionContext(tenant_id="acme", user_id="priya", workspace_id="ws1")
AGENT = PERSON.model_copy(update={"agent_id": "planner"})
SAID = "For this week only, no Acme orders."
#: what the agent noted, and what the model reads from the message: the same statement
FACT = "priya wants no Acme orders this week."


async def test_the_persons_reading_is_kept_with_its_end_and_the_agents_note_gives_way(
    container, uow_factory
) -> None:
    register_handlers(container)
    tools = container.services["agent_tools"]
    noted = await tools.call(AGENT, "memory_remember", {"content": FACT, "kind": "TASK"})
    until = (datetime.now(UTC) + timedelta(days=3)).date().isoformat()
    reading = {"kind": "statement", "ops": [{**op(FACT, SAID, "rule"), "until": until}]}
    pipeline = container.services["observation_pipeline"]
    pipeline.gapfill = GapFill(Model([reading]))  # type: ignore[arg-type]
    await _observe(
        container, uow_factory, PERSON, SAID, hints=ProcessingHints(visibility=Visibility.USER)
    )
    memories = await _memories(uow_factory, PERSON, container, include_superseded=True)
    current = [
        m for m in memories if m.content == FACT and m.temporal.status is TemporalStatus.CURRENT
    ]
    assert len(current) == 1, [
        (m.content, m.owner_principal, m.temporal.status.value, m.memory_type.value)
        for m in memories
    ]
    kept = current[0]
    assert kept.memory_id != noted["id"], "the person's reading, not the agent's note"
    assert kept.temporal.valid_to is not None, "it ends when the person said it ends"
    async with uow_factory() as uow:
        note = await uow.memories.get("acme", noted["id"])
    assert note is not None, noted
    assert note.temporal.status is TemporalStatus.SUPERSEDED
