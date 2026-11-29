"""/version must describe the service that is running, not the one that was requested."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from memory_service.api.app import create_app

pytestmark = pytest.mark.integration

HEADERS = {"X-API-Key": "test-key", "X-Trellis-Tenant": "acme"}


def test_version_reports_the_parser_that_is_actually_running(make_settings, make_overrides) -> None:
    """The parser is docling, which is absent in an image built without the extra — the
    builtin does the work and the endpoint used to report "docling" anyway."""
    settings = make_settings()
    overrides = make_overrides(document_parser=None)
    with TestClient(
        create_app(settings, overrides=overrides), raise_server_exceptions=False
    ) as client:
        body = client.get("/version", headers=HEADERS).json()

    running = body["providers"]["document_parser"]
    if running != "docling":
        assert any("document_parser" in note for note in body["degraded"]), (
            f"running {running!r} instead of the configured parser, and /version does not say so"
        )


def test_a_service_that_is_what_it_was_asked_to_be_reports_nothing_degraded(
    make_settings, make_overrides
) -> None:
    settings = make_settings()
    overrides = make_overrides(document_parser="builtin")
    with TestClient(
        create_app(settings, overrides=overrides), raise_server_exceptions=False
    ) as client:
        body = client.get("/version", headers=HEADERS).json()
    assert body["providers"]["document_parser"] == "builtin"
    assert not [n for n in body["degraded"] if "document_parser" in n]


def test_a_stand_in_classifier_is_declared_degraded(make_settings, make_overrides) -> None:
    """The lexical NLI stand-in keeps grounding running, with verdicts that mean much less.
    Nothing else in the system says so."""
    settings = make_settings()
    overrides = make_overrides(nli="lexical")
    with TestClient(
        create_app(settings, overrides=overrides), raise_server_exceptions=False
    ) as client:
        body = client.get("/version", headers=HEADERS).json()
    assert any("nli" in note for note in body["degraded"]), body["degraded"]


@pytest.mark.parametrize("endpoint", [None, "http://127.0.0.1:9/v1"])
def test_a_service_with_no_model_says_its_memory_is_recall_only(
    make_settings, make_overrides, endpoint
) -> None:
    """With no model memory keeps each message as said and reads nothing from it (ADR 0056):
    an operator reads that where the service says what it runs, not in a design document."""
    settings = make_settings(**({"LLM_BASE_URL": endpoint} if endpoint else {}))
    with TestClient(
        create_app(settings, overrides=make_overrides()), raise_server_exceptions=False
    ) as client:
        body = client.get("/version", headers=HEADERS).json()
    noted = [n for n in body["degraded"] if n.startswith("memory: recall-only")]
    if endpoint is None:
        assert body["providers"]["llm"] == "disabled" and noted, body["degraded"]
    else:
        assert body["providers"]["llm"] != "disabled" and not noted, body["degraded"]


def test_a_service_whose_only_model_an_agent_may_bring_says_it_is_recall_only_until_then(
    make_settings, make_overrides
) -> None:
    """The product's default: no endpoint of its own, and an agent or its tenant may register
    one. Until one does, nothing reads a message, and the service said nothing of it."""
    settings = make_settings(models={"llm": {"accept_agent_endpoints": True}})
    with TestClient(
        create_app(settings, overrides=make_overrides()), raise_server_exceptions=False
    ) as client:
        body = client.get("/version", headers=HEADERS).json()
    noted = [n for n in body["degraded"] if n.startswith("memory: recall-only")]
    assert noted and "registers a model endpoint" in noted[0], body["degraded"]
