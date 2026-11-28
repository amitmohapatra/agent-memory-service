"""Thread summaries and profile blocks against PostgreSQL: the jobs and their triggers."""

from __future__ import annotations

import json

import pytest

from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.enums import Lifetime, MemoryType, MessageRole
from memory_service.domain.errors import Conflict
from memory_service.domain.revisions import RevisionKind
from memory_service.modules.conversation.summary import SUMMARY_EVERY, ThreadSummaries
from memory_service.modules.profile.service import ProfileService
from tests.support_llm import MODEL, mocked_gateway, reads

pytestmark = pytest.mark.integration

ANN = MemoryExecutionContext(tenant_id="acme", user_id="ann", thread_id="thr_sum")


async def _say(container, uow_factory, n: int, start: int = 0) -> None:
    conversation = container.services["conversation"]
    for i in range(start, start + n):
        async with uow_factory() as uow:
            role = MessageRole.USER if i % 2 == 0 else MessageRole.ASSISTANT
            await conversation.append_message(uow, ANN, role=role, content=f"Message {i}. More.")
            await uow.commit()


async def test_every_summary_every_messages_the_summary_rolls_forward(
    container, uow_factory
) -> None:
    await _say(container, uow_factory, SUMMARY_EVERY - 1)
    async with uow_factory() as uow:
        assert await uow.summaries.latest("acme", "thr_sum") is None
    await _say(container, uow_factory, 1, start=SUMMARY_EVERY - 1)
    await container.tasks.drain()
    async with uow_factory() as uow:
        first = await uow.summaries.latest("acme", "thr_sum")
    assert first is not None and first.version == 1 and first.model == "extractive"
    assert first.covers_to_sequence == SUMMARY_EVERY
    assert first.text.splitlines()[0] == "user: Message 0. More."

    await _say(container, uow_factory, SUMMARY_EVERY, start=SUMMARY_EVERY)
    await container.tasks.drain()
    async with uow_factory() as uow:
        second = await uow.summaries.latest("acme", "thr_sum")
    assert second is not None and second.version == 2
    assert second.covers_to_sequence == 2 * SUMMARY_EVERY
    assert second.text.startswith(first.text), "rolled forward from the previous version"


async def test_with_a_model_the_previous_summary_and_the_new_messages_are_folded(
    container, uow_factory
) -> None:
    await _say(container, uow_factory, 3)
    with mocked_gateway([json.dumps({"summary": "Ann asked about three things."})]) as gateway:
        summaries = ThreadSummaries(uow_factory, gateway.assist(uses=["summaries"]))
        stored = await summaries.refresh("acme", "thr_sum", principal_id="user:ann")
        prompt = gateway.prompts()[0]["messages"][1]["content"]
    assert stored is not None and stored.text == "Ann asked about three things."
    assert stored.model == MODEL and "Previous summary:\n(none)" in prompt
    again = await summaries.refresh("acme", "thr_sum", principal_id="user:ann")
    assert again == stored, "nothing new: nothing written"


async def _remember(container, uow_factory, content: str, memory_type: MemoryType) -> None:
    async with uow_factory() as uow:
        await container.services["memory"].remember(
            uow, ANN, content=content, memory_type=memory_type, lifetime=Lifetime.LONG_TERM
        )
        await uow.commit()
    await container.tasks.drain()  # memory.index -> profile.refresh


async def test_the_user_block_is_kept_from_what_the_user_said_and_an_edit_is_kept(
    container, uow_factory
) -> None:
    await _remember(container, uow_factory, "I work on the email team", MemoryType.USER)
    profile: ProfileService = container.services["profile"]
    async with uow_factory() as uow:
        [block] = await profile.blocks(uow, ANN)
    assert block.block == "user" and block.text == "- I work on the email team"
    assert block.source == "learned"

    async with uow_factory() as uow:
        before = await uow.revisions.get_many("acme", [(RevisionKind.USER, "ann")])
        edited = await profile.edit(uow, ANN, "user", "email", "e-mail")
        await uow.commit()
        after = await uow.revisions.get_many("acme", [(RevisionKind.USER, "ann")])
    assert edited.text == "- I work on the e-mail team" and edited.version == 2
    assert after != before

    await _remember(container, uow_factory, "My desk is in Berlin", MemoryType.USER)
    # how they want things done is no line of who they are (``profile.service.identity``)
    await _remember(container, uow_factory, "I prefer email over phone", MemoryType.PREFERENCE)
    async with uow_factory() as uow:
        [block] = await profile.blocks(uow, ANN)
    assert block.text == "- I work on the e-mail team\n- My desk is in Berlin"
    assert block.source == "edited" and block.version == 3

    with pytest.raises(Conflict):
        async with uow_factory() as uow:
            await profile.edit(uow, ANN, "user", "phone number", "x")


async def test_an_agents_remembered_user_fact_never_becomes_the_users_profile(
    container, uow_factory
) -> None:
    """A help-desk run looked up an asset's owner and remembered it as the user's own USER
    fact ("omar (u-77)"): it became the pinned user block, so every later context told the
    model the user is Omar. What an agent states is its own; the user's word still counts."""
    agent = ANN.model_copy(update={"agent_id": "help-desk", "agent_run_id": "run_desk"})
    stored = await container.services["agent_tools"].call(
        agent, "memory_remember", {"content": "omar (u-77)", "kind": "USER", "scope": "user"}
    )
    await container.tasks.drain()  # memory.index -> profile.refresh
    profile: ProfileService = container.services["profile"]
    async with uow_factory() as uow:
        kept = await uow.memories.get("acme", stored["id"])
        assert await profile.blocks(uow, ANN) == [], "no profile block from an agent's word"
    assert kept is not None and kept.memory_type is MemoryType.AGENT

    await _remember(container, uow_factory, "My name is Ann", MemoryType.USER)
    async with uow_factory() as uow:
        [block] = await profile.blocks(uow, ANN)
    assert block.block == "user" and block.text == "- My name is Ann"


async def test_a_standing_rule_said_in_conversation_is_kept_and_not_pinned_in_the_user_block(
    container, uow_factory
) -> None:
    """ "Never suggest recipes with cilantro" said once is kept as the person's rule - a
    context lists it where it applies (``context.standing``) - and the pinned user block,
    which goes with every request, holds who they are, not their rules; a one-off
    instruction is neither."""
    from benchmark.common import submit_observation  # noqa: PLC0415 - test helper

    from memory_service.modules.jobs.registry import register_handlers  # noqa: PLC0415

    register_handlers(container)
    reads(container, rules=["Never suggest recipes with cilantro."])
    for said in ("Never suggest recipes with cilantro.", "Do not invent a sales number."):
        async with uow_factory() as uow:
            await submit_observation(uow, ANN, content=said)
            await uow.commit()
        for _ in range(3):  # process -> index -> profile.refresh
            await container.tasks.drain()
    profile: ProfileService = container.services["profile"]
    async with uow_factory() as uow:
        assert await profile.blocks(uow, ANN) == [], "no line of who they are was said"
    found = await container.services["context_builder"].build(ANN, "Suggest a recipe with cilantro")
    rules = "\n".join(b.text for b in found.profile if b.block == "standing_rules")
    assert "cilantro" in rules and "sales number" not in rules


async def test_a_standing_question_comes_due_again_every_refresh(container, uow_factory) -> None:
    """``source_query`` is answered now and every ``QUERY_REFRESH`` after: the periodic
    claim takes a due question once, moves it an interval on so a second claim leaves it,
    and takes it again when the interval has passed. A block with no question never comes
    due, and clearing the question stops it."""
    from datetime import UTC, datetime, timedelta

    from memory_service.modules.profile.service import QUERY_REFRESH

    profile = container.services["profile"]
    async with uow_factory() as uow:
        await profile.edit(uow, ANN, "user.releases", "", None, source_query="when is review?")
        await profile.edit(uow, ANN, "user.notes", "", "no question here")
        await uow.commit()
    await container.tasks.drain()
    now = datetime.now(UTC) + timedelta(seconds=1)
    assert await profile.schedule_due(now=now) == 1
    assert await profile.schedule_due(now=now) == 0, "claimed: not taken twice"
    assert await profile.schedule_due(now=now + QUERY_REFRESH - timedelta(seconds=2)) == 0
    assert await profile.schedule_due(now=now + QUERY_REFRESH + timedelta(seconds=1)) == 1
    async with uow_factory() as uow:
        await profile.edit(uow, ANN, "user.releases", "", None, source_query=None)
        await uow.commit()
    assert await profile.schedule_due(now=now + 3 * QUERY_REFRESH) == 0


async def test_a_profile_edit_is_bounded_and_needs_a_block_to_replace_in(
    container, uow_factory
) -> None:
    from memory_service.domain.errors import NotFound, ValidationFailed
    from memory_service.modules.profile.service import PROFILE_BLOCK_MAX_CHARS

    profile = container.services["profile"]
    async with uow_factory() as uow:
        with pytest.raises(NotFound):
            await profile.edit(uow, ANN, "user.missing", "old text", "new text")
        with pytest.raises(ValidationFailed, match=str(PROFILE_BLOCK_MAX_CHARS)):
            await profile.edit(uow, ANN, "user.long", "", "x" * (PROFILE_BLOCK_MAX_CHARS + 1))
        stored = await profile.edit(uow, ANN, "user.long", "", "x" * PROFILE_BLOCK_MAX_CHARS)
        assert len(stored.text) == PROFILE_BLOCK_MAX_CHARS
