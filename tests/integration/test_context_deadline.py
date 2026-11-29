"""A context answers with what is ready at its deadline (``ContextSettings.ready_seconds``).

A part that can be slow - the ranked memories, the earlier conversations, the tool hints - and
is not done at the deadline is cancelled and named in ``missing_sections``, and the context is answered with the rest
instead of the read's 504 that a client retried to the same cost.
Each test holds one part on an event it never sets, so the part is slow by construction and
nothing here depends on how fast the host is; the deadline is a second, against parts that take
milliseconds on this store.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import orjson
import pytest

from memory_service.config.constants import CONTEXT
from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.enums import EvidenceStatus, MessageRole
from memory_service.domain.ids import new_id
from memory_service.modules.context.demand import printed
from memory_service.modules.context.sections import ToolsRequest
from memory_service.modules.jobs.registry import register_handlers

pytestmark = pytest.mark.integration

MONDAY = datetime(2026, 10, 26, 10, 0, tzinfo=UTC)
ASKED = "What reorder quantity should we place for the Merino Hoodie in the north region?"
WORKED_OUT = "For the Merino Hoodie in the north the reorder quantity works out to 137 units."
POINTS_BACK = "Do you remember the reorder quantity you worked out for the Merino Hoodie?"


@pytest.fixture
def container_overrides() -> dict:
    return {"context": CONTEXT.model_copy(update={"ready_seconds": 1.0})}


def _chat() -> MemoryExecutionContext:
    return MemoryExecutionContext(
        tenant_id="acme",
        user_id="ann",
        workspace_id="ws1",
        agent_id="analyst",
        agent_run_id="run_1",
        thread_id=new_id("thread"),
    )


async def _said(container, uow_factory) -> MemoryExecutionContext:
    """Monday's chat (the question and the assistant's figure), and a new chat that has said
    one thing so far: what its recent conversation carries."""
    register_handlers(container)
    monday, today = _chat(), _chat()
    for ctx, role, text in (
        (monday, MessageRole.USER, ASKED),
        (monday, MessageRole.ASSISTANT, WORKED_OUT),
        (today, MessageRole.USER, "Morning. The north region is on my list today."),
    ):
        async with uow_factory() as uow:
            await container.services["conversation"].append_message(
                uow, ctx, role=role, content=text, occurred_at=MONDAY
            )
            await uow.commit()
        await container.tasks.drain()
        await container.tasks.drain()
    return today


class _Held:
    """A part of the context held on an event the test never sets: it starts, and is then
    either cancelled or left running."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

    async def __call__(self, *_args, **_kwargs):
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


async def test_earlier_conversations_cut_at_the_deadline_leave_the_rest_and_are_named(
    container, uow_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = await _said(container, uow_factory)
    builder = container.services["context_builder"]
    held = _Held()
    monkeypatch.setattr(builder, "earlier_chats", held)

    bundle = await builder.build(today, POINTS_BACK)

    assert held.started.is_set() and held.cancelled
    assert bundle.missing_sections == ["earlier_chats"]
    assert not bundle.earlier_chats
    assert "north region is on my list" in bundle.render()

    # not kept as the answer to the same request: the next build is whole
    await builder.drain()
    monkeypatch.undo()
    again = await builder.build(today, POINTS_BACK)
    assert not again.cache_hit and not again.missing_sections
    assert any("137" in line.text for line in again.earlier_chats)
    # what was ready came as a whole context gives it, and so did the evidence status
    assert bundle.evidence.status is again.evidence.status
    assert bundle.conversation == again.conversation and bundle.profile == again.profile
    assert [m.item_id for m in bundle.memories] == [m.item_id for m in again.memories]
    await builder.drain()
    assert (await builder.build(today, POINTS_BACK)).cache_hit  # a whole one is kept


async def test_ranked_memories_cut_at_the_deadline_are_named_and_the_profile_and_chat_stay(
    container, uow_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = await _said(container, uow_factory)
    builder = container.services["context_builder"]
    held = _Held()
    monkeypatch.setattr(builder.engine, "retrieve", held)

    body = orjson.loads(await builder.build_api(today, "What is on my list for the north?"))

    assert held.started.is_set() and held.cancelled
    # answered (not a 504): the rules read beside the ranking need its vectors, so they were
    # not ready either; nothing ranked was read, so memory is not said to hold nothing
    assert body["missing_sections"] == ["standing_rules", "memories", "knowledge"]
    assert body["evidence_status"] == "INCOMPLETE"
    assert "INSUFFICIENT" not in body["rendered"]
    assert "memory_ids" not in body
    assert "north region is on my list" in body["rendered"]


async def test_a_context_ready_in_time_is_what_it_was(
    container, uow_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing held: the context names nothing missing and is the context built with no
    deadline at all (one far past any part)."""
    today = await _said(container, uow_factory)
    builder = container.services["context_builder"]
    builder.cache = builder.semantic_cache = None
    in_time = await builder.build_api(today, POINTS_BACK)
    monkeypatch.setattr(builder, "cfg", builder.cfg.model_copy(update={"ready_seconds": 3600.0}))
    unbounded = await builder.build_api(today, POINTS_BACK)

    def _same(raw: bytes) -> dict:
        body = orjson.loads(raw)
        body.pop("bundle_id")
        return body

    assert "missing_sections" not in orjson.loads(in_time)
    assert _same(in_time) == _same(unbounded)


async def test_tool_hints_cut_at_the_deadline_are_named_and_the_memories_stay(
    container, uow_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = await _said(container, uow_factory)
    builder = container.services["context_builder"]
    held = _Held()
    monkeypatch.setattr(builder.sections, "tools", held)
    tools = ToolsRequest(available=[f"tool_{n}" for n in range(6)], k=5)

    bundle = await builder.build(today, "What is on my list for the north?", tools=tools)

    assert held.cancelled and bundle.missing_sections == ["tools"]
    assert bundle.tools is None
    monkeypatch.undo()
    builder.cache = builder.semantic_cache = None
    whole = await builder.build(today, "What is on my list for the north?", tools=tools)
    assert [m.item_id for m in bundle.memories] == [m.item_id for m in whole.memories]
    assert bundle.evidence.status is whole.evidence.status


async def test_memories_whose_scoring_is_cut_are_left_out_whole(
    container, uow_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ranking came back but its similarity scoring, read beside the rules, did not: no
    candidate is shown unscored, and the rules read with it are named too."""
    today = await _said(container, uow_factory)
    builder = container.services["context_builder"]
    held = _Held()
    monkeypatch.setattr(builder.engine, "score_similarity", held)

    bundle = await builder.build(today, ASKED)

    assert held.cancelled and not bundle.memories
    assert bundle.missing_sections == ["standing_rules", "memories", "knowledge"]
    assert bundle.evidence.status is EvidenceStatus.INCOMPLETE
    assert "INSUFFICIENT" not in bundle.render()
    # priced as it prints, its INCOMPLETE line included
    assert bundle.token_estimate == printed(bundle).token_estimate
