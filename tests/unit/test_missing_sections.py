"""``missing_sections``: the parts a context was answered without at its deadline, from a
closed set every caller can look up (ADR 0055)."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

from memory_service.api.schemas.context import (
    ContextResponse,
    MissingSection,
    PromptContextResponse,
)
from memory_service.domain.context_bundle import MISSING_SECTIONS
from memory_service.modules.context.views import full_view, prompt_view
from tests.unit.test_bundle_records import _bundle

DOCS = Path(__file__).resolve().parents[2] / "docs" / "api" / "context.md"


def test_every_name_the_service_can_emit_is_documented_and_in_the_contract() -> None:
    documented = DOCS.read_text(encoding="utf-8")
    assert all(f"`{name}`" in documented for name in MISSING_SECTIONS)
    assert get_args(MissingSection) == MISSING_SECTIONS


def test_a_whole_context_says_nothing_and_a_cut_one_names_its_parts_in_both_forms() -> None:
    whole = _bundle()
    assert "missing_sections" not in prompt_view(whole)
    assert "missing_sections" not in full_view(whole)
    cut = whole.model_copy(update={"missing_sections": ["memories", "earlier_chats"]})
    for view, response in ((prompt_view, PromptContextResponse), (full_view, ContextResponse)):
        body = view(cut)
        assert body["missing_sections"] == ["memories", "earlier_chats"]
        assert response.model_validate(body).missing_sections == ["memories", "earlier_chats"]
        assert body["evidence_status"] == view(whole)["evidence_status"]
