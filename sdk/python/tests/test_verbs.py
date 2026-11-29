"""The per-turn verbs on a bound context: what each one sends and what it returns."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from pydantic import BaseModel

from trellis.memory import (
    ContextBundle,
    MemoryClient,
    Message,
    PromptContext,
    ToolCall,
    ToolHints,
)

BASE = "http://memory.test"


@pytest.fixture
def ctx():
    client = MemoryClient(BASE, api_key="k", max_retries=0)
    return client.bind(tenant_id="acme", user_id="u1", thread_id="thr_1").agent(
        "buyer", agent_run_id="run_1"
    )


def _body(route: respx.Route) -> dict:
    return json.loads(route.calls.last.request.content)


_BUNDLE = {
    "bundle_id": "b1",
    "evidence_status": "COMPLETE",
    "token_estimate": 10,
    "conversation": {
        "thread_id": "thr_1",
        "messages": [{"id": "msg_1", "role": "USER", "text": "Order paper."}],
    },
    "thread_summary": "Asked for a PO.",
    "profile": [{"block": "user", "text": "Prefers email."}],
    "skills": [
        {
            "id": "prc_1",
            "name": "order",
            "steps": ["erp-create_po"],
            "fixes": ["erp-create_po on Locked: ask the owner"],
            "success_rate": 1.0,
            "runs": 4,
        }
    ],
    "tools": [
        {
            "name": "erp-create_po",
            "confidence": 0.74,
            "success_rate": 1.0,
            "next": True,
            "args": {"amount": 700},
            "missing": [{"arg": "supplier_id", "question": "Which supplier id?"}],
        }
    ],
    "memories": [{"id": "mem_1", "text": "Prefers email.", "relevance": 0.4}],
    "graph_facts": [
        {
            "id": "rel_1",
            "subject": "u1",
            "predicate": "works_at",
            "object": "Acme",
            "relevance": 0.2,
        }
    ],
}


@respx.mock
async def test_context_is_the_prompt_by_default(ctx) -> None:
    route = respx.post(f"{BASE}/v1/context").respond(
        200,
        json={
            "rendered": "## Memories\n- [m1] Prefers email.",
            "bundle_id": "b1",
            "token_estimate": 12,
            "evidence_status": "COMPLETE",
            "tools": [{"name": "erp-create_po", "confidence": 0.74}],
        },
    )
    pushed = await ctx.context(
        "order paper", token_budget=2000, tools=["erp-create_po"], window=False
    )
    body = _body(route)
    assert body["tools"] == {"available": ["erp-create_po"], "k": 8}
    assert body["format"] == "prompt" and body["window"] is False and body["token_budget"] == 2000
    assert "use_llm" not in body and "since_revision" not in body
    assert isinstance(pushed, PromptContext)
    assert pushed.bundle_id == "b1" and pushed.tool_names == ["erp-create_po"]
    assert pushed.tools is not None and pushed.tools[0].confidence == 0.74
    assert "recall" not in body, "sent only when asked for: an earlier service knows no such field"
    await ctx.context("order paper", tools=["erp-create_po"], hints=False)
    assert _body(route)["tools"] == {"available": ["erp-create_po"], "k": 8, "hints": False}
    # an agent that searches memory itself asks for what stands alone
    await ctx.context("order paper", recall=False)
    assert _body(route)["recall"] is False
    # an agent that answers from the most related few and searches for the rest
    await ctx.context("order paper", recall="related")
    assert _body(route)["recall"] == "related"


@respx.mock
async def test_the_window_comes_as_messages_when_asked(ctx) -> None:
    route = respx.post(f"{BASE}/v1/context").respond(
        200,
        json={
            "rendered": "## Memories\n- [m1] Prefers email.",
            "bundle_id": "b1",
            "token_estimate": 12,
            "evidence_status": "COMPLETE",
            "conversation": {
                "thread_id": "thr_1",
                "messages": [
                    {"id": "msg_1", "role": "USER", "text": "Stock of a?"},
                    {
                        "id": "msg_2",
                        "role": "ASSISTANT",
                        "text": "",
                        "tool_calls": [{"id": "c1", "name": "stock", "arguments": {"sku": "a"}}],
                    },
                    {"id": "msg_3", "role": "TOOL", "text": "7", "tool_call_id": "c1"},
                ],
            },
        },
    )
    pushed = await ctx.context("and b?", window_format="messages")
    assert _body(route)["window_format"] == "messages" and _body(route)["window"] is True
    assert pushed.conversation is not None
    user, called, result = pushed.conversation.messages
    assert user.tool_calls == [] and user.tool_call_id is None
    assert called.tool_calls[0].name == "stock" and called.tool_calls[0].arguments == {"sku": "a"}
    assert result.tool_call_id == "c1"
    await ctx.context("and b?")
    assert "window_format" not in _body(route)  # the service's default, rendered
    assert pushed.conversation.over_budget is False  # absent on the wire: within the budget


@respx.mock
async def test_the_caller_sizes_the_window_and_hears_when_a_turn_is_over_it(ctx) -> None:
    route = respx.post(f"{BASE}/v1/context").respond(
        200,
        json={
            "rendered": "",
            "bundle_id": "b1",
            "token_estimate": 3,
            "evidence_status": "INSUFFICIENT",
            "conversation": {
                "thread_id": "thr_1",
                "messages": [{"id": "msg_1", "role": "USER", "text": "Quote ACME."}],
                "over_budget": True,
            },
        },
    )
    pushed = await ctx.context(
        "Where did you get that?", window_format="messages", conversation_token_budget=24_000
    )
    assert _body(route)["conversation_token_budget"] == 24_000
    assert pushed.conversation is not None and pushed.conversation.over_budget is True
    await ctx.context("Where did you get that?", window_format="messages")
    assert "conversation_token_budget" not in _body(route)  # the service's default


@respx.mock
async def test_a_message_carries_its_tool_calls(ctx) -> None:
    route = respx.post(f"{BASE}/v1/messages").respond(202, json={"messages": []})
    await ctx.history.add(
        [
            Message(
                role="ASSISTANT",
                content="",
                tool_calls=[ToolCall(id="c1", name="stock", arguments={"sku": "a"})],
            ),
            {"role": "TOOL", "kind": "INTERNAL", "content": "7", "tool_call_id": "c1"},
        ]
    )
    called, result = _body(route)["messages"]
    assert called["tool_calls"] == [{"id": "c1", "name": "stock", "arguments": {"sku": "a"}}]
    assert "tool_call_id" not in called and result["tool_call_id"] == "c1"
    assert "tool_calls" not in result


@respx.mock
async def test_the_full_bundle_reads_every_section(ctx) -> None:
    route = respx.post(f"{BASE}/v1/context").respond(200, json=_BUNDLE)
    bundle = await ctx.context("order paper", format="full", debug=True)
    assert _body(route)["format"] == "full" and _body(route)["debug"] is True
    assert isinstance(bundle, ContextBundle) and not bundle.insufficient
    assert bundle.conversation is not None and bundle.conversation.messages[0].id == "msg_1"
    assert bundle.thread_summary == "Asked for a PO." and bundle.profile[0].block == "user"
    assert bundle.skills[0].steps == ["erp-create_po"] and bundle.skills[0].runs == 4
    assert bundle.skills[0].fixes == ["erp-create_po on Locked: ask the owner"]
    tool = bundle.tools[0]
    assert tool.next and tool.args == {"amount": 700} and tool.missing[0].arg == "supplier_id"
    assert bundle.memories[0].relevance == 0.4 and bundle.graph_facts[0].object == "Acme"
    assert bundle.knowledge == [] and bundle.summaries == [], "an absent section is empty"


@respx.mock
async def test_tool_hints_names_the_available_tools(ctx) -> None:
    route = respx.post(f"{BASE}/v1/tools/hints").respond(
        200,
        json={
            "tools": [
                {
                    "name": "erp-create_po",
                    "confidence": 0.62,
                    "args": {"supplier": "Acme"},
                    "missing": [{"arg": "qty", "question": "How many?"}],
                }
            ],
            "plan": {"id": "prc_1", "steps": ["erp-create_po"], "success_rate": 1.0, "runs": 3},
        },
    )
    hints = await ctx.tool_hints("order paper", available=["erp-create_po"], k=3)
    assert _body(route)["available"] == ["erp-create_po"] and _body(route)["k"] == 3
    assert isinstance(hints, ToolHints) and hints.next is not None
    assert hints.next.args["supplier"] == "Acme" and hints.next.missing[0].arg == "qty"
    assert hints.plan is not None and hints.plan.steps == ["erp-create_po"]


@respx.mock
async def test_agent_tools_are_listed_and_called_in_scope_with_the_toolbox(ctx) -> None:
    respx.get(f"{BASE}/v1/agent-tools").respond(
        200,
        json={"tools": [{"name": "memory_search", "description": "d", "input_schema": {}}]},
    )
    call = respx.post(f"{BASE}/v1/agent-tools/memory_search").respond(
        200, json={"result": [{"id": "mem_1"}]}
    )
    search = respx.post(f"{BASE}/v1/agent-tools/tool_search").respond(
        200, json={"result": {"next": "erp-create_po"}}
    )
    tools = await ctx.agent_tools()
    assert [t.name for t in tools] == ["memory_search"]
    assert await ctx.call_agent_tool("memory_search", {"query": "paper"}) == [{"id": "mem_1"}]
    body = _body(call)
    assert body["args"] == {"query": "paper"} and body["scope"]["agent_run_id"] == "run_1"
    assert "toolbox" not in body
    await ctx.call_agent_tool("tool_search", {"task": "order"}, toolbox=["erp-create_po"])
    assert _body(search)["toolbox"] == ["erp-create_po"]
    assert _body(search)["args"] == {"task": "order"}


@respx.mock
async def test_record_tool_is_the_run_s(ctx) -> None:
    record = respx.post(f"{BASE}/v1/tools/invocations").respond(
        202, json={"invocation_id": "tiv_1", "step": 0, "args_hash": "h", "recorded": True}
    )
    await ctx.record_tool("erp-get_stock", {"sku": "A4"}, status="cancelled", task=None, step=0)
    assert _body(record)["status"] == "cancelled" and _body(record)["task"] == ""
    assert _body(record)["scope"]["agent_run_id"] == "run_1"


@respx.mock
async def test_profile_is_listed_and_edited(ctx) -> None:
    block = {"block": "user", "text": "Prefers email.", "version": 2}
    respx.get(f"{BASE}/v1/profile").respond(200, json={"blocks": [block]})
    patch = respx.patch(url__regex=rf"{BASE}/v1/profile/user.*").respond(
        200, json={**block, "version": 3}
    )
    assert (await ctx.profile())[0].text == "Prefers email."
    edited = await ctx.profile.edit("user", "phone", old="email")
    assert _body(patch)["old"] == "email" and _body(patch)["new"] == "phone"
    assert "source_query" not in _body(patch) and edited.version == 3
    await ctx.profile.edit("user", "Prefers email.")
    assert _body(patch)["old"] == "" and _body(patch)["new"] == "Prefers email."
    await ctx.profile.edit("user.suppliers", source_query="Which suppliers do we use?")
    assert _body(patch) == {
        "scope": _body(patch)["scope"],
        "old": "",
        "source_query": "Which suppliers do we use?",
    }
    await ctx.profile.edit("user.suppliers", source_query=None)
    assert _body(patch)["source_query"] is None


@respx.mock
async def test_history_reads_and_appends_the_thread(ctx) -> None:
    listed = respx.get(f"{BASE}/v1/threads/thr_1/messages").respond(
        200,
        json={
            "thread_id": "thr_1",
            "messages": [
                {
                    "message_id": "m1",
                    "role": "USER",
                    "kind": "VISIBLE",
                    "sequence": 1,
                    "content": "hi",
                }
            ],
        },
    )
    ack = {
        "message_id": "msg_1",
        "thread_id": "thr_1",
        "session_id": "s",
        "turn_id": "t",
        "sequence": 1,
    }
    added = respx.post(f"{BASE}/v1/messages").respond(
        202, json={"messages": [ack, {**ack, "message_id": "msg_2", "sequence": 2}]}
    )
    thread = respx.get(f"{BASE}/v1/threads/thr_1").respond(
        200,
        json={
            "thread_id": "thr_1",
            "tenant_id": "acme",
            "summary": {"text": "s", "covers_to_sequence": 20, "version": 1},
        },
    )
    titled = respx.patch(f"{BASE}/v1/threads/thr_1").respond(
        200, json={"thread_id": "thr_1", "tenant_id": "acme", "title": "Paper"}
    )
    assert [m.content for m in await ctx.history(limit=5)] == ["hi"]
    assert listed.calls.last.request.url.params["limit"] == "5"
    acks = await ctx.history.add(
        [("USER", "order paper"), Message(role="EVENT", content="stock checked")],
        idempotency_key="run_1:msgs:0",
    )
    assert [a.message_id for a in acks] == ["msg_1", "msg_2"]
    body = _body(added)
    assert [m["role"] for m in body["messages"]] == ["USER", "EVENT"]
    assert added.calls.last.request.headers["Idempotency-Key"] == "run_1:msgs:0"
    info = await ctx.history.thread()
    assert thread.called and info.summary is not None and info.summary.version == 1
    await ctx.history.update(title="Paper")
    assert _body(titled)["title"] == "Paper"


@respx.mock
async def test_a_run_without_a_thread_reads_the_thread_named_by_the_run(ctx) -> None:
    unthreaded = ctx.client.bind(tenant_id="acme", user_id="u1").agent("buyer", agent_run_id="r9")
    route = respx.get(f"{BASE}/v1/threads/r9/messages").respond(
        200, json={"thread_id": "r9", "messages": []}
    )
    assert await unthreaded.history() == [] and route.called


@respx.mock
async def test_verify_sends_the_bundle_and_reports_the_judge_s_feedback(ctx) -> None:
    route = respx.post(f"{BASE}/v1/verify").respond(
        200,
        json={
            "claims": [],
            "supported": 2,
            "unsupported": 1,
            "per_claim_hallucination_rate": 1 / 3,
            "feedback_id": "fb_judge",
        },
    )
    report = await ctx.verify("Paper ordered [m1].", bundle_id="b1")
    assert _body(route)["bundle_id"] == "b1" and "run_id" not in _body(route)
    assert report.feedback_id == "fb_judge" and report.score == pytest.approx(2 / 3)


@respx.mock
async def test_search_returns_items_and_sends_the_time_window(ctx) -> None:
    from datetime import UTC, datetime

    route = respx.post(f"{BASE}/v1/recall").respond(
        200,
        json={
            "items": [
                {
                    "id": "mem_1",
                    "kind": "memory",
                    "text": "Prefers email.",
                    "observed_on": "2026-09-01",
                }
            ]
        },
    )
    items = await ctx.search(
        "contact", kinds=["memory", "message"], time_from=datetime(2026, 9, 1, tzinfo=UTC)
    )
    assert items[0].id == "mem_1" and items[0].observed_on == "2026-09-01"
    body = _body(route)
    assert body["kinds"] == ["memory", "message"] and body["time_from"].startswith("2026-09-01")
    assert "threads" not in body

    route.respond(
        200,
        json={
            "items": [
                {"id": "msg_1", "kind": "message", "text": "USER: 4471", "thread_id": "thr_june"}
            ]
        },
    )
    items = await ctx.search("order 4471", kinds=["message"])
    assert items[0].thread_id == "thr_june"


class _ContractsFeedback(BaseModel):
    """The shape of ``trellis.contracts.Feedback``, as the harness hands it over."""

    feedback_id: str = "fb_1"
    tenant_id: str = "acme"
    target_kind: str = "tool_call"
    target_id: str = "call_1"
    verdict: str = "approve"
    metadata: dict = {"tool": "erp-create_po"}


@respx.mock
async def test_feedback_takes_a_contracts_record_or_its_fields(ctx) -> None:
    stored = {
        "feedback_id": "fb_1",
        "tenant_id": "acme",
        "target_kind": "tool_call",
        "target_id": "call_1",
        "verdict": "approve",
        "created_at": "2026-09-30T10:00:00Z",
    }
    route = respx.post(f"{BASE}/v1/feedback").respond(201, json=stored)
    listed = respx.get(f"{BASE}/v1/feedback").respond(200, json={"feedback": [stored]})
    await ctx.feedback(_ContractsFeedback())
    assert _body(route)["metadata"] == {"tool": "erp-create_po"}
    await ctx.feedback("run", "run_1", "confirm", score=0.9, source="system")
    assert _body(route)["agent_run_id"] == "run_1" and _body(route)["score"] == 0.9
    assert _body(route)["source"] == "system"
    page = await ctx.feedback.page_for("tool_call", "call_1")
    assert [f.feedback_id for f in page.items] == ["fb_1"]
    assert listed.calls.last.request.url.params["target_kind"] == "tool_call"
    with pytest.raises(ValueError):
        await ctx.feedback("run", "run_1")


@respx.mock
async def test_the_catalog_and_the_agent_s_model_key_are_advanced(ctx) -> None:
    listed = respx.get(f"{BASE}/v1/tools").respond(
        200,
        json={
            "tools": [
                {
                    "tool_id": "tool_1",
                    "name": "erp-get_stock",
                    "annotations": {"readOnlyHint": True},
                    "risk": "read",
                }
            ]
        },
    )
    put = respx.put(f"{BASE}/v1/tools/catalog").respond(200, json={"tools": []})
    key = respx.put(f"{BASE}/v1/agents/model-key").respond(
        200, json={"registered": True, "revoked": False, "revision": 1}
    )
    suggestions = respx.get(f"{BASE}/v1/tools/approval-suggestions").respond(
        200, json={"suggestions": []}
    )
    accepted = respx.post(f"{BASE}/v1/tools/approval-suggestions/s1/accept").respond(
        200, json={"tool_id": "tool_2", "name": "erp-create_po", "approve_when": "amount > 1"}
    )
    entries = await ctx.advanced.tools.catalog(names=["erp-get_stock"])
    assert entries[0].risk == "read" and entries[0].annotations == {"readOnlyHint": True}
    assert listed.calls.last.request.url.params.get_list("names") == ["erp-get_stock"]
    await ctx.advanced.tools.put_catalog([{"name": "erp-get_stock", "side_effects": "read"}])
    assert _body(put)["tools"][0]["name"] == "erp-get_stock"
    await ctx.advanced.model_keys.set(
        {"base_url": "https://models.test/v1", "api_key": "sk-1"}, idempotency_key="model-key:buyer"
    )
    assert key.calls.last.request.headers["Idempotency-Key"] == "model-key:buyer"
    assert await ctx.advanced.tools.approval_suggestions() == [] and suggestions.called
    assert (await ctx.advanced.tools.accept_suggestion("s1")).approve_when == "amount > 1"
    assert accepted.called


@respx.mock
async def test_learned_skills_are_listed_and_dismissed(ctx) -> None:
    skill = {
        "id": "prc_1",
        "agent_id": "support",
        "name": "refund-an-order",
        "status": "active",
        "pattern": "refund order {id}",
        "steps": ["find_order", "refund"],
        "with_skill": "refund-policy",
        "fixes": [],
        "success_rate": 1.0,
        "runs": 3,
        "users": 2,
        "updated_at": "2026-10-07T10:00:00+00:00",
    }
    listing = respx.get(f"{BASE}/v1/skills").respond(200, json={"skills": [skill]})
    dismiss = respx.post(f"{BASE}/v1/skills/prc_1/dismiss").respond(
        200, json={**skill, "status": "dismissed"}
    )
    [listed] = await ctx.advanced.skills.list(agent="support")
    assert (listed.id, listed.with_skill, listed.users) == ("prc_1", "refund-policy", 2)
    assert listing.calls.last.request.url.params["agent"] == "support"
    await ctx.advanced.skills.list()
    assert "agent" not in listing.calls.last.request.url.params
    dismissed = await ctx.advanced.skills.dismiss("prc_1", idempotency_key="d-1")
    assert dismissed.status == "dismissed"
    assert dismiss.calls.last.request.headers["Idempotency-Key"] == "d-1"


@respx.mock
async def test_the_catalog_is_read_again_only_when_it_changed(ctx) -> None:
    """``catalog_if_changed``: the first read keeps the ETag; asked with it, a 304 answers
    ``None`` (nothing changed) and the ETag to keep; a changed catalog answers in full."""
    entry = {"tool_id": "tool_1", "name": "erp-get_stock", "risk": "read"}
    route = respx.get(f"{BASE}/v1/tools").mock(
        side_effect=[
            httpx.Response(200, json={"tools": [entry]}, headers={"ETag": '"v1"'}),
            httpx.Response(304, headers={"ETag": '"v1"'}),
            httpx.Response(
                200, json={"tools": [entry, {**entry, "name": "x"}]}, headers={"ETag": '"v2"'}
            ),
        ]
    )
    first, tag = await ctx.advanced.tools.catalog_if_changed(["erp-get_stock"])
    assert [t.name for t in first or []] == ["erp-get_stock"] and tag == '"v1"'
    assert "if-none-match" not in route.calls[0].request.headers
    unchanged, kept = await ctx.advanced.tools.catalog_if_changed(["erp-get_stock"], etag=tag)
    assert unchanged is None and kept == '"v1"'
    assert route.calls[1].request.headers["if-none-match"] == '"v1"'
    changed, newer = await ctx.advanced.tools.catalog_if_changed(etag=kept)
    assert [t.name for t in changed or []] == ["erp-get_stock", "x"] and newer == '"v2"'


@respx.mock
async def test_a_message_says_its_origin_only_when_a_person_did_not_type_it(ctx) -> None:
    route = respx.post(f"{BASE}/v1/messages").respond(202, json={"messages": []})
    await ctx.history.add([("USER", "hello"), {"role": "USER", "content": "x", "origin": "app"}])
    sent = _body(route)["messages"]
    assert "origin" not in sent[0] and sent[1]["origin"] == "app"


def test_a_found_message_says_when_and_whether_it_is_from_here() -> None:
    from trellis.memory.models import SearchItem

    item = SearchItem.model_validate(
        {
            "id": "msg_1",
            "kind": "message",
            "text": "user: when does store 12 open?",
            "said_at": "2026-11-28T09:14:03+00:00",
            "here": False,
        }
    )
    assert item.said_at == "2026-11-28T09:14:03+00:00" and item.here is False
    assert SearchItem(id="m", kind="memory", text="x").here is None
