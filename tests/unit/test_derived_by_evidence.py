"""``is_derived``: a memory derived from memories is told by what it rests on, not by the type
a model gave a reading. A belief read from one message is a reading; one resting on memories, or
an index record from before the explicit flag, is derived."""

from __future__ import annotations

from memory_service.modules.retrieval.engine import Candidate, is_derived


def _memory(**payload: object) -> Candidate:
    return Candidate(record_id="mem_1", kind="memory", text="x", score=0.1, payload=payload)


def test_a_belief_read_from_a_message_is_no_derived_memory() -> None:
    refs = [{"source_type": "message", "source_id": "msg_1"}]
    assert not is_derived(_memory(memory_type="BELIEF", derived=False, source_refs=refs))


def test_what_rests_on_memories_or_says_it_is_derived_is() -> None:
    assert is_derived(_memory(derived=True))
    assert is_derived(_memory(source_refs=[{"source_type": "memory", "source_id": "mem_0"}]))
    # an index record written before the flag existed: its type is all there is to go on
    assert is_derived(_memory(memory_type="ENTITY_SUMMARY"))
    assert not is_derived(_memory(memory_type="SEMANTIC", derived=False))
