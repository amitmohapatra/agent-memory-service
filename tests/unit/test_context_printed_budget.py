"""What a context prints counts against the budget it was given: each memory's line (its handle,
day, weekday, speaker and resolved dates), the pointer a memory shown above leaves in the
timeline, the headings and the legend - not only the memories' text. A LoCoMo push context
reported 4,880 tokens on average and printed 6,483 by the same estimate."""

from __future__ import annotations

from memory_service.domain.context_bundle import (
    ContextBundle,
    ContextItem,
    ConversationWindow,
    EvidenceReport,
)
from memory_service.domain.enums import EvidenceStatus, QueryType, Representation
from memory_service.modules.context.demand import NOTE_PRINTED, printed
from memory_service.modules.ingestion.hierarchy import estimate_tokens
from memory_service.modules.retrieval.engine import UNUSED_MAX


def _bundle(n: int, budget: int) -> ContextBundle:
    memories = [
        ContextItem(
            item_id=f"mem_{i}",
            representation=Representation.MEMORY,
            text=f"memory {i} about the stock count",
            citation=f"memory_id:mem_{i}",
            token_estimate=estimate_tokens(f"memory {i} about the stock count"),
            attributes={
                "observed_at": f"2023-05-{1 + i % 28:02d}T10:00:00+00:00",
                "subject": "user:caroline",
            },
        )
        for i in range(n)
    ]
    return ContextBundle(
        query="q",
        query_type=QueryType.GENERAL_SEMANTIC,
        conversation=ConversationWindow(),
        memories=memories,
        evidence=EvidenceReport(status=EvidenceStatus.COMPLETE),
        token_budget=budget,
        token_estimate=sum(m.token_estimate for m in memories),
    )


def test_the_estimate_is_what_the_context_prints() -> None:
    bundle = printed(_bundle(40, 8000))
    assert bundle.token_estimate == estimate_tokens(bundle.render())
    assert len(bundle.memories) == 40, "everything fitted as printed: nothing dropped"
    assert NOTE_PRINTED not in bundle.diagnostics


def test_what_does_not_fit_as_printed_goes_from_the_bottom_of_the_ranking() -> None:
    before = _bundle(60, 0)
    text_only = before.token_estimate
    budget = text_only + 50  # the texts fit; their lines and the pointers do not
    after = printed(before.model_copy(update={"token_budget": budget}))
    assert estimate_tokens(after.render()) == after.token_estimate <= budget
    kept = [m.item_id for m in after.memories]
    assert kept == [f"mem_{i}" for i in range(len(kept))] and 0 < len(kept) < 60
    assert after.diagnostics[NOTE_PRINTED] == {"left": 60 - len(kept)}
    left = [f"mem_{i}" for i in range(len(kept), 60)]
    assert [u.item_id for u in after.evidence.unused] == left[:UNUSED_MAX]


def test_every_section_printed_is_in_the_estimate() -> None:
    """Memories, a passage, a summary, the window, an earlier conversation's answer and the
    pinned sections together: the estimate is what all of it prints."""
    from datetime import UTC, datetime

    from memory_service.domain.context_bundle import (
        EarlierChatLine,
        ProfileBlockView,
        ThreadSummaryView,
    )
    from memory_service.domain.enums import MessageRole

    full = _bundle(5, 8000).model_copy(
        update={
            "knowledge": [
                ContextItem(
                    item_id="chk_1",
                    representation=Representation.CHUNK,
                    text="Adjusted EBITDA rose to EUR 98m.",
                    citation="chunk_id:chk_1",
                    section_path="Results > EBITDA",
                )
            ],
            "summaries": [
                ContextItem(
                    item_id="sum_1",
                    representation=Representation.SUMMARY,
                    text="The report covers FY26.",
                    citation="summary_id:sum_1",
                )
            ],
            "conversation": ConversationWindow(rendered="USER: and the margin?", message_ids=["m"]),
            "earlier_chats": [
                EarlierChatLine(
                    message_id="msg_1",
                    role=MessageRole.ASSISTANT,
                    text="The margin was 12%.",
                    thread_id="thread_old",
                    said_at=datetime(2026, 11, 1, tzinfo=UTC),
                )
            ],
            "profile": [ProfileBlockView(block="user", text="name: Priya", version=1)],
            "thread_summary": ThreadSummaryView(
                text="FY26 review.", covers_to_sequence=3, version=1
            ),
        }
    )
    shown = printed(full)
    assert shown.token_estimate == estimate_tokens(shown.render())
    for part in (
        "Adjusted EBITDA",
        "The report covers",
        "and the margin",
        "12%",
        "Priya",
        "FY26 review",
    ):
        assert part in shown.render()
