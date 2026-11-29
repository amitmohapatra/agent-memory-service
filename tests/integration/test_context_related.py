"""A context that carries the most related few of what retrieval ranks (``recall: "related"``):
each shown turn with the turns around it, what memory found beside it said, the rest one
search away - between everything ranked and nothing ranked (ADR 0051)."""

from __future__ import annotations

import json

import pytest

from memory_service.modules.context.demand import NOTE, RELATED
from memory_service.modules.ingestion.hierarchy import estimate_tokens
from tests.integration.test_context_check import HEADERS, QUESTION, SHORT, TABLE, _read, _told
from tests.integration.test_search_neighbours import SAID
from tests.integration.test_statements_follow_the_user import _chat, _say

pytestmark = pytest.mark.integration


def _few(container, n: int) -> None:
    builder = container.services["context_builder"]
    builder.cfg = builder.cfg.model_copy(update={"related_memories": n})


async def test_the_most_related_are_carried_and_what_was_left_is_said(
    container, uow_factory
) -> None:
    await _told(container, uow_factory)
    pushed = await _read(container, None)
    _few(container, 1)
    few = await _read(container, None, recall=RELATED)
    assert [m["text"] for m in few["memories"]] == [SHORT]
    assert few["held"]["found"] == len(pushed["memories"]) > few["held"]["shown"] == 1
    assert few["diagnostics"][NOTE]["carried"] == RELATED
    assert few["evidence_status"] == pushed["evidence_status"]
    asked = await _read(container, None, recall=False)
    assert len({few["bundle_id"], pushed["bundle_id"], asked["bundle_id"]}) == 3


async def test_a_shown_turn_comes_with_the_turns_around_it(container, uow_factory) -> None:
    here = _chat()
    for said in SAID:
        await _say(container, uow_factory, here, said)
    _few(container, 1)
    few = await _read(container, None, "Who went to the Tate Modern?", recall=RELATED)
    [turn] = few["memories"]
    assert turn["text"] == SAID[1]
    assert SAID[0] in turn["before"] and SAID[2] in turn["after"], turn


async def test_a_turn_already_shown_is_not_said_again_beside_another(
    container, uow_factory
) -> None:
    here = _chat()
    for said in SAID:
        await _say(container, uow_factory, here, said)
    few = await _read(container, None, "Ana, the Tate Modern and the Rothko room", recall=RELATED)
    shown = {m["text"] for m in few["memories"]} & set(SAID)
    assert len(shown) >= 2, few["memories"]
    beside = [m.get(side, "") for m in few["memories"] for side in ("before", "after")]
    assert not any(said in text for text in beside for said in shown), beside


def test_the_route_takes_related(client) -> None:
    container = client.app.state.container
    said = client.post(
        "/v1/messages",
        headers=HEADERS,
        json={
            "scope": {"thread_id": "thread_told"},
            "messages": [{"role": "USER", "content": text} for text in (TABLE, SHORT)],
        },
    )
    assert said.status_code in (200, 201, 202), said.text
    client.portal.call(container.tasks.drain)
    client.portal.call(container.tasks.drain)
    few = client.post("/v1/context", headers=HEADERS, json={"query": QUESTION, "recall": RELATED})
    assert few.status_code == 200, few.text
    rendered = few.json()["rendered"]
    assert "Coach tote is short" in rendered and "## What memory holds" in rendered
    full = client.post(
        "/v1/context",
        headers=HEADERS,
        json={"query": QUESTION, "recall": RELATED, "format": "full"},
    )
    assert json.loads(full.text)["held"]["shown"] >= 1


async def test_the_turns_around_a_memory_are_within_the_budget_as_printed(
    container, uow_factory
) -> None:
    """The turns around a shown memory are added after the items are packed, so the packing
    does not price them; what keeps the bound is the last step, which prices the context as
    it prints and leaves out the lowest-ranked memories that do not fit."""
    here = _chat()
    for said in SAID:
        await _say(container, uow_factory, here, said)
    _few(container, 1)
    builder = container.services["context_builder"]
    elsewhere = _chat()
    roomy = await builder.build(elsewhere, "Who went to the Tate Modern?", recall=RELATED)
    [turn] = roomy.memories
    assert turn.attributes.get("before") and turn.attributes.get("after")
    printed = estimate_tokens(roomy.render())
    assert roomy.token_estimate == printed
    # one token short of that print: the memory and the turns around it do not fit
    tight = await builder.build(
        _chat(), "Who went to the Tate Modern?", recall=RELATED, token_budget=printed - 1
    )
    assert estimate_tokens(tight.render()) == tight.token_estimate <= printed - 1
    assert SAID[0] not in tight.render() or SAID[2] not in tight.render()
