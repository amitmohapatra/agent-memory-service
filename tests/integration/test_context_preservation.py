"""Context preservation end to end: expansion over the Document Context Graph, hierarchical
summaries, evidence-group verification with escalation, honest abstention, and a bundle
whose evidence report reflects what fit in the budget."""

from __future__ import annotations

from pathlib import Path

import pytest

from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.enums import EvidenceStatus, MessageRole, QueryType, WindowFormat
from memory_service.domain.ids import new_id
from memory_service.modules.context.expansion import ExpansionStage, chunk_candidate
from memory_service.modules.conversation.summary import SUMMARY_EVERY
from memory_service.modules.jobs.registry import register_handlers

pytestmark = pytest.mark.integration

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "acme_fy26_annual_report.md"
U1 = MemoryExecutionContext(tenant_id="acme", user_id="u1", workspace_id="ws1")
Q = "Why did Adjusted EBITDA increase despite lower revenue?"


async def _ingest(container, uow_factory, ctx=U1):
    register_handlers(container)
    async with uow_factory() as uow:
        ack = await container.services["ingestion"].accept_file(
            uow,
            ctx,
            filename="acme_fy26_annual_report.md",
            media_type="text/markdown",
            data=FIXTURE.read_bytes(),
            title="ACME FY26",
        )
        await uow.commit()
    await container.tasks.drain()
    await container.tasks.drain()
    return ack.document_id


async def test_expansion_and_verification_complete_the_cross_page_chain(
    container, uow_factory
) -> None:
    await _ingest(container, uow_factory)
    engine = container.services["retrieval"]
    res = await engine.retrieve(U1, Q)
    assert res.diagnostics["stages"] == ["graph", "expansion", "verify"]
    report = res.diagnostics["evidence"]
    assert report["status"] == "COMPLETE", report
    names = set(report["required_groups"])
    assert {"defined_by:Adjusted EBITDA", "footnote:3", "cross_reference:Section 8"} <= {
        name.rsplit(":", 1)[0] for name in names
    }
    assert report["missing_groups"] == [] and set(report["satisfied_groups"]) == names
    # expansions are marked and come from the same document; the parent summary rides along
    expanded = [c for c in res.candidates if c.expansion_edge]
    assert expanded and {c.expansion_edge for c in expanded} >= {"PARENT"}
    assert all(c.retrievers in (["expansion"], ["graph"]) for c in expanded)
    summaries = [c for c in res.candidates if c.kind == "summary"]
    assert summaries and all(c.record_id.startswith("sum_nod_") for c in summaries)
    assert any("Adjusted EBITDA" in c.text for c in summaries)


async def test_escalation_fetches_missing_companions(container, uow_factory) -> None:
    await _ingest(container, uow_factory)
    engine = container.services["retrieval"]
    # without graph/expansion help and a tiny limit, the Section-8 chunk is not in the
    # ranked set: verification must escalate and fetch it directly
    stages = dict(engine.post_stages)
    engine.post_stages = {"verify": stages["verify"]}
    try:
        res = await engine.retrieve(U1, Q, limit=1)
    finally:
        engine.post_stages = stages
    report = res.diagnostics["evidence"]
    assert report["status"] == "COMPLETE", report
    assert report["escalations"] and "fetched" in report["escalations"][0]
    escalated = [c for c in res.candidates if c.expansion_edge == "ESCALATION"]
    assert escalated and 14 in {c.payload["page"] for c in escalated}
    # evidence items stay capped at the limit; companions ride along explicitly
    ranked = [c for c in res.candidates if c.kind == "chunk" and c.expansion_edge is None]
    assert len(ranked) == 1


async def test_golden_definition_ablation_and_verification_recovery(container, uow_factory):
    """A flat final score does not mean the definition arm is disconnected.

    Isolate its contribution on the real cross-page golden document, then demonstrate
    the independent verifier recovering the missing evidence when that arm is disabled.
    """
    document_id = await _ingest(container, uow_factory)
    engine = container.services["retrieval"]
    async with uow_factory() as uow:
        chunks = await uow.documents.list_chunks(U1.tenant_id, document_id)
        visibility = await container.services["authz"].visibility(U1, revisions=uow.revisions)
    seed_chunk = next(c for c in chunks if c.page == 11 and "Adjusted EBITDA" in c.text)
    seed = chunk_candidate(seed_chunk, score=1.0, edge="", source="")
    seed.expansion_edge = None
    seed.expanded_from = None
    cfg = engine.cfg.model_copy(update={"parent_expansion": False, "neighbor_expansion": False})
    enabled = ExpansionStage(uow_factory, settings=cfg)
    disabled = ExpansionStage(
        uow_factory, settings=cfg.model_copy(update={"definition_expansion": False})
    )
    on = await enabled.expand(U1, [seed], [seed], budget=8)
    off = await disabled.expand(U1, [seed], [seed], budget=8)
    assert any(c.expansion_edge == "DEFINED_BY" for c in on)
    assert not any(c.expansion_edge == "DEFINED_BY" for c in off)
    assert 1 not in {c.payload.get("page") for c in off}
    routed = engine.router.routed(Q, QueryType.DOCUMENT_MULTI_HOP, identifiers=[], signals={})
    diagnostics = {}
    recovered = await engine.post_stages["verify"](
        U1, routed, [seed, *off], visibility, diagnostics
    )
    assert diagnostics["evidence"]["status"] == "COMPLETE"
    assert diagnostics["evidence"]["escalations"]
    assert any(c.expansion_edge == "ESCALATION" and c.payload.get("page") == 1 for c in recovered)


async def test_expansion_does_not_spend_its_budget_on_a_passage_already_in_hand(
    container, uow_factory
):
    """Two copies of one report: a copy's definition, already ranked, is not added again
    from the other copy (it would take a companion's place in the budget); a companion the
    reader does not have yet still is, and verification fetches the other copy's own
    definition node when that node is the required companion."""
    first = await _ingest(container, uow_factory)
    async with uow_factory() as uow:
        ack = await container.services["ingestion"].accept_file(
            uow,
            U1,
            filename="acme_copy.md",
            media_type="text/markdown",
            data=FIXTURE.read_bytes() + b"\n\nA second copy.\n",
            title="ACME FY26 copy",
        )
        await uow.commit()
    await container.tasks.drain()
    await container.tasks.drain()
    engine = container.services["retrieval"]
    async with uow_factory() as uow:
        own = await uow.documents.list_chunks(U1.tenant_id, ack.document_id)
        other = await uow.documents.list_chunks(U1.tenant_id, first)
        visibility = await container.services["authz"].visibility(U1, revisions=uow.revisions)
    seed_chunk = next(c for c in own if c.page == 11 and "Adjusted EBITDA" in c.text)
    definition = next(c for c in other if c.page == 1 and "Adjusted EBITDA" in c.text)
    seed = chunk_candidate(seed_chunk, score=1.0, edge="", source="")
    in_hand = chunk_candidate(definition, score=0.9, edge="", source="")
    seed.expansion_edge = in_hand.expansion_edge = None
    cfg = engine.cfg.model_copy(update={"parent_expansion": False, "neighbor_expansion": False})
    stage = ExpansionStage(uow_factory, settings=cfg)
    alone = await stage.expand(U1, [seed], [seed], budget=8)
    with_twin = await stage.expand(U1, [seed], [seed, in_hand], budget=8)
    assert any(c.expansion_edge == "DEFINED_BY" for c in alone)
    assert not any(c.payload["text_hash"] == definition.text_hash for c in with_twin)
    assert {c.expansion_edge for c in with_twin} >= {"FOOTNOTE"}
    routed = engine.router.routed(Q, QueryType.DOCUMENT_MULTI_HOP, identifiers=[], signals={})
    diagnostics: dict = {}
    await engine.post_stages["verify"](
        U1, routed, [seed, in_hand, *with_twin], visibility, diagnostics
    )
    assert diagnostics["evidence"]["status"] == "COMPLETE", diagnostics["evidence"]


async def test_abstention_and_no_evidence(container, uow_factory) -> None:
    await _ingest(container, uow_factory)
    engine = container.services["retrieval"]
    unrelated = "Who won the 1998 football championship?"
    res = await engine.retrieve(U1, unrelated)
    assert res.diagnostics["evidence"]["status"] == "INSUFFICIENT"
    assert "content term" in res.diagnostics["evidence"]["notes"][0]
    bundle = await container.services["context_builder"].build(U1, unrelated)
    assert bundle.evidence.status is EvidenceStatus.INSUFFICIENT
    assert "## Evidence status (long-term memory)\nINSUFFICIENT" in bundle.render()
    # nothing at all for a stranger -> INSUFFICIENT with 'no evidence retrieved'
    stranger = MemoryExecutionContext(tenant_id="globex", user_id="u9")
    res = await engine.retrieve(stranger, Q)
    assert res.diagnostics["evidence"]["status"] == "INSUFFICIENT"
    assert res.diagnostics["evidence"]["notes"] == ["no evidence retrieved"]
    assert res.candidates == []


#: The budget the seed and its companions fit as printed.
TIGHT = 500
#: A budget that holds the print around the items and the best-ranked passage, not the unit
#: that passage needs (90 was under the print around the items alone).
SMALL = 140


async def test_bundle_report_reflects_budget(container, uow_factory) -> None:
    await _ingest(container, uow_factory)
    builder = container.services["context_builder"]
    full = await builder.build(U1, Q)
    assert full.evidence.status is EvidenceStatus.COMPLETE
    assert {k.page for k in full.knowledge} >= {1, 11, 14, 20}
    assert full.summaries and "## Summaries" in full.render()
    assert all(s.expansion_edge == "PARENT" for s in full.summaries)
    # a seed travels with its companions: a tight budget still yields a COMPLETE bundle
    # (seed + definition + footnote + cross-reference packed together) ...
    # (the unit as printed - handles, sections, the headings and the legend around it - needs
    # about 500: 260 held its text, never its print)
    tight = await builder.build(U1, Q, token_budget=TIGHT)
    assert tight.token_estimate <= TIGHT and tight.evidence.status is EvidenceStatus.COMPLETE
    assert {k.page for k in tight.knowledge} >= {1, 11, 14, 20}
    # ... and a budget that cannot hold the unit leaves the seed out and says so:
    # INCOMPLETE with the missing groups, never a seed without its companions
    small = await builder.build(U1, Q, token_budget=SMALL)
    assert small.token_estimate <= SMALL
    assert small.evidence.status is EvidenceStatus.INCOMPLETE
    assert "token budget" in " ".join(small.evidence.notes)
    assert small.evidence.missing_groups
    seed_pages = {11}
    assert not ({k.page for k in small.knowledge} & seed_pages) or small.evidence.missing_groups


async def test_a_context_that_leaves_out_the_best_passage_for_the_budget_is_not_complete(
    container, uow_factory
) -> None:
    """The best-ranked passage for the question (page 11) needs its definition, footnote and
    cross-reference (pages 1, 20, 14). At 200 tokens that unit does not fit and a lower
    passage that needs only the definition does: the context must not report COMPLETE, as
    if memory covered the question, while the passage that answers it is left out; it is
    INCOMPLETE, with the companion the bundle lacks missing."""
    await _ingest(container, uow_factory)
    bundle = await container.services["context_builder"].build(U1, Q, token_budget=200)
    assert bundle.token_estimate <= 200
    assert 11 not in {k.page for k in bundle.knowledge}
    assert bundle.evidence.status is EvidenceStatus.INCOMPLETE
    # a missing group names a companion that is not in the bundle: the cross-reference only
    # the best passage needed (page 14); the definition and the footnote (pages 1 and 20) came
    # with the lower passage and are carried
    pages = {k.page for k in bundle.knowledge}
    assert {1, 20} <= pages and 14 not in pages
    missing = bundle.evidence.missing_groups
    assert [g.split(":")[0] for g in missing] == ["cross_reference"]
    assert any("best-ranked passage" in note for note in bundle.evidence.notes)


async def test_global_summary_and_the_durable_thread_summary(
    container, uow_factory, monkeypatch
) -> None:
    # the summary and window mechanics, whoever wrote the summary (one pieced together without
    # a model is not carried: ``ContextSections._summary``)
    monkeypatch.setattr("memory_service.modules.context.sections.EXTRACTIVE", "-")
    await _ingest(container, uow_factory)
    engine = container.services["retrieval"]
    res = await engine.retrieve(U1, "give me a summary of the main points of the report")
    assert res.routed.query_type is QueryType.GLOBAL_SUMMARY
    summaries = [c for c in res.candidates if c.kind == "summary"]
    assert summaries and any(c.text.startswith("ACME FY26:") for c in summaries)
    exact = await engine.retrieve(U1, f"show {summaries[0].record_id}")
    assert exact.candidates[0].record_id == summaries[0].record_id  # the exact hit leads
    # conversation: the thread's durable summary covers the older turns; the window follows it
    thread = new_id("thread")
    ctx = U1.model_copy(
        update={"thread_id": thread, "session_id": new_id("session"), "turn_id": new_id("turn")}
    )
    conv = container.services["conversation"]
    async with uow_factory() as uow:
        for i in range(SUMMARY_EVERY + 2):
            await conv.append_message(
                uow, ctx, role=MessageRole.USER, content=f"Turn {i}: a short detail."
            )
        await uow.commit()
    await container.tasks.drain()  # summary.refresh: everything committed by then
    small_window = container.tuning.context.model_copy(update={"conversation_token_budget": 200})
    builder = container.services["context_builder"]
    builder.cfg = small_window
    bundle = await builder.build(ctx, "what did I say earlier in this thread?")
    assert bundle.thread_summary is not None
    assert bundle.thread_summary.text.startswith("user: Turn 0")
    assert bundle.thread_summary.covers_to_sequence == SUMMARY_EVERY + 2
    assert bundle.conversation.message_ids == [], "only the turns after the summary"
    assert "## Conversation summary" in bundle.render()


async def test_a_summary_the_replayed_turns_say_word_for_word_is_left_out(
    container, uow_factory, monkeypatch
) -> None:
    """A caller that replays the thread as its model's own conversation (the messages form)
    is sent the turns the summary covers too, word for word: the summary would say them a
    second time, so it is left out - only when every message it was folded from is replayed.
    The rendered form, whose window starts after the summary, keeps it as it always did."""
    # the summary and window mechanics, whoever wrote the summary (one pieced together without
    # a model is not carried: ``ContextSections._summary``)
    monkeypatch.setattr("memory_service.modules.context.sections.EXTRACTIVE", "-")
    register_handlers(container)
    thread = new_id("thread")
    ctx = U1.model_copy(
        update={"thread_id": thread, "session_id": new_id("session"), "turn_id": new_id("turn")}
    )
    conv = container.services["conversation"]
    async with uow_factory() as uow:
        for i in range(SUMMARY_EVERY // 2 + 1):
            await conv.append_message(uow, ctx, role=MessageRole.USER, content=f"Question {i}?")
            await conv.append_message(
                uow, ctx, role=MessageRole.ASSISTANT, content=f"Answer {i}: a short detail."
            )
        await uow.commit()
    await container.tasks.drain()  # summary.refresh
    builder = container.services["context_builder"]
    query = "what did you answer first?"

    replayed = await builder.build(
        ctx, query, window_format=WindowFormat.MESSAGES, conversation_token_budget=50_000
    )
    assert len(replayed.conversation.message_ids) == SUMMARY_EVERY + 2  # every message
    assert replayed.thread_summary is None
    assert "## Conversation summary" not in replayed.render()

    # a window cut short of the first turns: the summary still says what it does not
    cut = await builder.build(
        ctx, query, window_format=WindowFormat.MESSAGES, conversation_token_budget=60
    )
    assert 0 < len(cut.conversation.message_ids) < SUMMARY_EVERY + 2
    assert cut.thread_summary is not None and "## Conversation summary" in cut.render()

    rendered = await builder.build(ctx, query)
    assert rendered.thread_summary is not None
    assert rendered.thread_summary.covers_to_sequence == SUMMARY_EVERY + 2
    assert "## Conversation summary" in rendered.render()
