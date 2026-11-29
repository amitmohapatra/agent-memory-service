"""``demand.related``: a context that carries the most related few of what retrieval ranked, and
says what it left (``recall: "related"``): how many memories were found for the request, who
said them and when, how many are shown, and that the rest is one search away. Between carrying
everything ranked (about a hundred memories where one or two answer) and nothing ranked."""

from __future__ import annotations

from datetime import UTC, datetime

from memory_service.domain.context_bundle import (
    HELD_HEADING,
    ContextBundle,
    ContextItem,
    ConversationWindow,
    EarlierChatLine,
    EvidenceReport,
    HeldView,
    ProfileBlockView,
    UnusedEvidence,
)
from memory_service.domain.enums import EvidenceStatus, MessageRole, QueryType, Representation
from memory_service.domain.evidence import EvidenceRef, EvidenceSource
from memory_service.modules.context.demand import NOTE, related
from memory_service.modules.context.views import full_view


def _item(
    item_id: str,
    text: str,
    *,
    day: int = 8,
    who: str = "caroline",
    message: str | None = None,
    **attributes: object,
) -> ContextItem:
    return ContextItem(
        item_id=item_id,
        representation=Representation.MEMORY,
        text=text,
        citation=f"memory_id:{item_id}",
        token_estimate=10,
        evidence=[
            EvidenceRef(
                source_type=EvidenceSource.MESSAGE,
                source_id=message or f"msg_{item_id}",
                message_id=message or f"msg_{item_id}",
                observed_at=datetime(2023, 5, day, tzinfo=UTC),
            )
        ],
        attributes={
            "observed_at": f"2023-05-{day:02d}T10:00:00+00:00",
            "subject": f"user:{who}",
            **attributes,
        },
    )


def _passage(item_id: str, document: str) -> ContextItem:
    return ContextItem(
        item_id=item_id,
        representation=Representation.CHUNK,
        text=f"passage {item_id}",
        citation=f"chunk_id:{item_id}",
        token_estimate=100,
        document_id=document,
    )


def _bundle(**sections: object) -> ContextBundle:
    return ContextBundle(
        query="When did Caroline go to the support group?",
        query_type=QueryType.GENERAL_SEMANTIC,
        conversation=ConversationWindow(),
        evidence=EvidenceReport(
            status=EvidenceStatus.COMPLETE,
            unused=[UnusedEvidence(item_id="mem_out", kind="memory", text="ranked out")],
        ),
        token_budget=8000,
        token_estimate=1000,
        profile=[ProfileBlockView(block="standing_rules", text="- Answer briefly.", version=1)],
        **sections,  # type: ignore[arg-type]
    )


def _ranked(n: int) -> list[ContextItem]:
    """``n`` memories, best first, said over n days by two people."""
    return [
        _item(f"mem_{i}", f"memory {i}", day=1 + i % 28, who=("caroline", "melanie")[i % 2])
        for i in range(n)
    ]


def test_the_most_related_few_are_carried_best_first_and_the_rest_left() -> None:
    before = _bundle(memories=_ranked(40))
    after = related(before, memories=10, passages=3)
    assert [m.item_id for m in after.memories] == [f"mem_{i}" for i in range(10)]
    # what was left is still what an answer is checked against
    assert [u.item_id for u in after.evidence.unused][:3] == ["mem_out", "mem_10", "mem_11"]
    assert after.evidence.status is EvidenceStatus.COMPLETE, "what memory holds, not shows"
    assert after.profile == before.profile and after.conversation == before.conversation
    assert after.token_estimate == before.token_estimate - 30 * 10
    assert after.diagnostics[NOTE] == {"carried": "related", "left": {"memories": 30}}


def test_a_memory_keeps_what_else_was_read_from_its_message() -> None:
    """The head is the renderer's: each of the best is followed by the memories of the same
    message, so a turn and what was read from it are not parted."""
    ranked = [
        _item("mem_a", "turn a", message="msg_1"),
        _item("mem_b", "turn b", message="msg_2"),
        _item("mem_c", "read from a", message="msg_1"),
    ]
    after = related(_bundle(memories=ranked), memories=2, passages=3)
    assert [m.item_id for m in after.memories] == ["mem_a", "mem_c"]


def test_it_says_what_memory_found_and_how_much_is_shown() -> None:
    passages = [_passage("chk_1", "doc_a"), _passage("chk_2", "doc_b"), _passage("chk_3", "doc_a")]
    after = related(_bundle(memories=_ranked(40), knowledge=passages), memories=10, passages=2)
    assert after.held == HeldView(
        found=40,
        shown=10,
        speakers=["caroline", "melanie"],
        first_said="2023-05-01",
        last_said="2023-05-28",
        passages_found=3,
        passages_shown=2,
        documents=2,
    )
    assert [k.item_id for k in after.knowledge] == ["chk_1", "chk_2"]


def test_what_is_not_shown_beside_the_memories_is_left_and_counted() -> None:
    said = EarlierChatLine(
        message_id="msg_e",
        role=MessageRole.ASSISTANT,
        text="It was on the 7th.",
        thread_id="thread_old",
        said_at=datetime(2026, 11, 1, tzinfo=UTC),
    )
    before = _bundle(
        memories=_ranked(3),
        history=[_item("mem_h", "an earlier value")],
        graph_facts=[_item("f_1", "caroline attended support group")],
        summaries=[_item("sum_1", "a summary")],
        earlier_chats=[said],
    )
    after = related(before, memories=10, passages=3)
    assert after.history == after.graph_facts == after.summaries == []
    # what the assistant answered in an earlier conversation is found for a question that
    # points to one, and stays as it is
    assert after.earlier_chats == [said]
    assert after.diagnostics[NOTE]["left"] == {"history": 1, "graph_facts": 1, "summaries": 1}
    assert after.held is not None and after.held.found == after.held.shown == 3


def test_nothing_found_holds_nothing_to_say() -> None:
    after = related(_bundle(), memories=10, passages=3)
    assert after.held is None
    assert HELD_HEADING not in after.render()


def test_the_rendered_context_says_how_much_is_shown_before_the_memories() -> None:
    after = related(_bundle(memories=_ranked(40)), memories=10, passages=3)
    rendered = after.render()
    held = rendered.split(f"## {HELD_HEADING}\n", 1)[1].split("\n\n", 1)[0]
    assert "40 memories" in held and "10" in held
    assert "2023-05-01" in held and "2023-05-28" in held
    assert "caroline" in held and "melanie" in held
    assert "search" in held
    assert rendered.index(HELD_HEADING) < rendered.index("## Memories")


def test_everything_found_shown_says_so_and_asks_no_search() -> None:
    rendered = related(_bundle(memories=_ranked(3)), memories=10, passages=3).render()
    held = rendered.split(f"## {HELD_HEADING}\n", 1)[1].split("\n\n", 1)[0]
    assert "3 memories" in held and "all" in held and "search" not in held


def test_a_memory_shown_with_the_turns_around_it_says_them_under_it() -> None:
    turn = _item("mem_a", "We went to the Tate Modern together.", before="melanie: Where?")
    shown = related(_bundle(memories=[turn]), memories=10, passages=3)
    lines = shown.render().split("## Memories\n", 1)[1].splitlines()
    assert lines[0].endswith("caroline: We went to the Tate Modern together.")
    assert lines[1] == "  before: melanie: Where?"
    assert "before / after" in shown.render()


def test_the_documents_are_said_only_when_some_were_found() -> None:
    rendered = related(
        _bundle(memories=_ranked(12), knowledge=[_passage("chk_1", "doc_a")]),
        memories=10,
        passages=3,
    ).render()
    held = rendered.split(f"## {HELD_HEADING}\n", 1)[1].split("\n\n", 1)[0]
    assert "1 passage" in held and "1 document" in held
    plain = related(_bundle(memories=_ranked(12)), memories=10, passages=3).render()
    assert "document" not in plain.split(f"## {HELD_HEADING}\n", 1)[1].split("\n\n", 1)[0]


def test_the_full_form_carries_what_memory_holds_and_the_turns_around() -> None:
    turn = _item("mem_a", "We went to the Tate Modern together.", before="melanie: Where?")
    body = full_view(related(_bundle(memories=[turn, *_ranked(12)]), memories=1, passages=3))
    assert body["held"] == {
        "found": 13,
        "shown": 1,
        "speakers": ["caroline", "melanie"],
        "first_said": "2023-05-01",
        "last_said": "2023-05-12",
    }
    assert body["memories"][0]["before"] == "melanie: Where?"
    assert "after" not in body["memories"][0]
    assert "held" not in full_view(_bundle(memories=[turn]))


def test_memories_found_on_one_day_say_that_day_once() -> None:
    rendered = related(
        _bundle(memories=[_item("mem_a", "a"), _item("mem_b", "b")]), memories=1, passages=3
    ).render()
    assert "said on 2023-05-08" in rendered and "to 2023-05-08" not in rendered
