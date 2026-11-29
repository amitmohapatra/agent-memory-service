"""The pushed context as an agent gets it, section by section, from a realistic seeded scope:
the pinned profile, the thread's summary and its recent window, the memories, documents and
graph facts that answer the task, the procedure learned for it, and the tool hints (the next
tool, argument values, what is missing) - each present when it should be, and about the task.
"""

from __future__ import annotations

import pytest

from tests.agent.conftest import BOOTSTRAP, sdk

pytestmark = pytest.mark.e2e

TASK = "update quote Q-1183 with the EMEA price for SKU-22"
LOOKUP, UPDATE = "pricing-lookup_price", "crm-update_quote"
#: the agent's toolbox: five tools, the smallest the context hints tools for (two of them are
#: in the catalog; the others it was never told about)
TOOLBOX = [LOOKUP, UPDATE, "crm-read_quote", "erp-get_stock", "mail-send"]
CATALOG = [
    {
        "name": LOOKUP,
        "description": "Current list price for a SKU in a region",
        "input_schema": {
            "type": "object",
            "properties": {"sku": {"type": "string"}, "region": {"type": "string"}},
            "required": ["sku", "region"],
        },
        "side_effects": "read",
    },
    {
        "name": UPDATE,
        "description": "Write a price onto a quote",
        "input_schema": {
            "type": "object",
            "properties": {
                "quote": {"type": "string"},
                "price": {"type": "number"},
                "approver": {"type": "string"},
            },
            "required": ["quote", "price", "approver"],
        },
        "side_effects": "write",
    },
]
MEMORY = "The EMEA list price for SKU-22 was raised to 1200 EUR in September."
GRAPH = "Priya Raman owns quote Q-1183 for Globex GmbH."
POLICY = (
    b"EMEA pricing policy.\n\nQuotes for SKU-22 in the EMEA region use the EMEA list price. "
    b"A quote update above 1000 EUR needs a named approver from the pricing desk.\n"
)


async def _tenant(app, tenant_id: str = "acme"):
    platform = sdk(app, BOOTSTRAP)
    tenant = await platform.admin.create_tenant(tenant_id.title(), tenant_id=tenant_id)
    admin = sdk(app, tenant.admin_key.token)
    service = await admin.tenant.keys.issue("service", f"{tenant_id}-harness")
    return admin, sdk(app, service.token)


async def _learned_run(agent, admin, quote: str) -> None:
    """A run whose calls teach a skill: its own ``system`` confirm is its outcome only, a
    tenant admin's confirm (a person's verdict, applied as it arrives) is what teaches."""
    await agent.record_tool(
        LOOKUP, {"sku": "SKU-22", "region": "EMEA"}, output={"quote": quote}, task=TASK, step=0
    )
    await agent.record_tool(UPDATE, {"quote": quote, "price": 1200}, task=TASK, step=1)
    await agent.feedback("run", str(agent.scope.agent_run_id), "confirm", source="system")
    await admin.feedback("run", str(agent.scope.agent_run_id), "confirm")


async def _seeded(app):
    admin_key, harness = await _tenant(app)
    admin = admin_key.bind(tenant_id="acme")
    user = harness.bind(user_id="u1", thread_id="thr_push")
    await user.agent("quote-bot").advanced.tools.put_catalog(CATALOG)
    for quote in ("Q-1", "Q-2"):
        await _learned_run(user.agent("quote-bot"), admin, quote)
    agent = user.agent("quote-bot")
    await agent.profile.edit("user", "name: Ann\nregion: EMEA")
    await agent.remember(MEMORY, visibility="USER")
    await agent.remember(GRAPH, visibility="USER", entities=["Priya Raman", "Q-1183"])
    doc = await agent.advanced.documents.add(
        ("pricing-policy.txt", POLICY, "text/plain"), visibility="USER"
    )
    assert (await agent.advanced.documents.wait_ready(doc.document_id)).status == "READY"
    await agent.history.add(
        [("USER" if i % 2 == 0 else "ASSISTANT", f"Turn {i} about quotes.") for i in range(20)]
    )
    await agent.history.add([("USER", "Please reprice Q-1183 for the EMEA customer.")])
    return agent


@pytest.mark.covers("retrieval.context")
async def test_every_section_arrives_when_it_should_and_is_about_the_task(app, running) -> None:
    agent = await _seeded(app)

    bundle = await agent.context(TASK, token_budget=6000, tools=TOOLBOX, format="full")
    # the pinned sections
    assert [b.block for b in bundle.profile] == ["user"]
    # no summary without a model (pieced from the turns it is the turns again): the window
    # carries the latest of them
    assert bundle.thread_summary is None
    # the window carries what the summary does not cover yet
    assert bundle.conversation is not None and bundle.conversation.messages
    assert any("reprice Q-1183" in m.text for m in bundle.conversation.messages)
    # what answers the task
    assert any("1200 EUR" in m.text for m in bundle.memories), bundle.memories
    assert any("approver" in k.text for k in bundle.knowledge), bundle.knowledge
    # what the graph knows of the task, said once: as the memory it was read from, a fact
    # beside it only when it says something the context does not (no "mentions" fact)
    assert any("owns quote Q-1183" in m.text for m in bundle.memories), bundle.memories
    shown = " ".join(m.text.casefold() for m in bundle.memories)
    assert not any(
        f.object and f.object.casefold() in shown
        for f in bundle.graph_facts
        if f.subject and f.subject.casefold() in shown and f.predicate == "mentions"
    )
    # what the agent learned to do
    assert bundle.skills[0].steps == [LOOKUP, UPDATE]
    lookup = bundle.tools[0]
    assert lookup.name == LOOKUP and lookup.next and 0.0 <= lookup.confidence <= 1.0
    assert lookup.args == {"region": "EMEA", "sku": "SKU-22"} and not lookup.missing
    # every number is 0..1, and nothing is said twice
    items = (*bundle.memories, *bundle.knowledge, *bundle.graph_facts, *bundle.summaries)
    assert all(0.0 <= i.relevance <= 1.0 for i in items)
    assert len({i.id for i in items}) == len(items)

    # The prompt form is the same context, rendered, with the tools that fit.
    prompt = await agent.context(TASK, token_budget=6000, tools=TOOLBOX)
    assert prompt.bundle_id == bundle.bundle_id and prompt.tool_names[0] == LOOKUP
    rendered = prompt.rendered
    # the thread's turns come before the learned skills and the tools
    order = [
        "## Profile",
        "## Recent conversation",
        "## Learned skills for this task",
        "## Tools",
    ]
    assert [rendered.index(h) for h in order] == sorted(rendered.index(h) for h in order)
    # a Facts section only for what the memories above do not already say
    assert "## Knowledge" in rendered

    # A framework that keeps its own history asks without the window (a summary would stay;
    # this one, pieced together without a model, is not carried at all).
    own = await agent.context(TASK, token_budget=6000, window=False, format="full")
    assert own.conversation is None, "an absent section is none"
    assert own.thread_summary is None and own.tools == [] and own.skills == []
    bare = await agent.context(TASK, token_budget=6000, window=False)
    assert "## Recent conversation" not in bare.rendered and bare.tools is None

    # An edit to the profile is in the next context: nothing stale is served from cache.
    await agent.profile.edit("user", "APAC", old="EMEA")
    moved = await agent.context(TASK, token_budget=6000, tools=TOOLBOX)
    assert "APAC" in moved.rendered and "region: EMEA" not in moved.rendered


@pytest.mark.covers("retrieval.context")
async def test_the_arguments_nothing_can_fill_are_asked_for(app, running) -> None:
    agent = await _seeded(app)
    await agent.record_tool(
        LOOKUP,
        {"sku": "SKU-22", "region": "EMEA"},
        output={"price": 1200, "quote": "Q-1183"},
        task=TASK,
        step=0,
    )
    bundle = await agent.context(TASK, token_budget=6000, tools=TOOLBOX, format="full")
    update = next(t for t in bundle.tools if t.next)
    assert update.name == UPDATE and update.args["quote"] == "Q-1183"
    # an identifier's digits are no price ("SKU-22" once filled price = -22); with no source
    # for a price it is asked for, beside the approver
    assert update.args.get("price") != -22
    assert "approver" in [m.arg for m in update.missing] and update.missing[0].question
    prompt = await agent.context(TASK, token_budget=6000, tools=TOOLBOX)
    assert "missing approver" in prompt.rendered
