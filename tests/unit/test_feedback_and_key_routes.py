"""Feedback, model keys, paging and authentication against the hermetic app."""

from __future__ import annotations

import secrets
from collections.abc import Iterator
from datetime import UTC, datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from memory_service.api.app import create_app
from memory_service.api.validation import METADATA_MAX_BYTES, METADATA_MAX_KEYS, TOOL_JSON_MAX_BYTES
from tests.conftest import v1_routes
from tests.unit.test_agent_credential_cipher import TEST_KEY

#: The unit database is shared across runs, so every run administers tenants of its own.
TENANT = f"acme-{secrets.token_hex(3)}"
OTHER = f"globex-{secrets.token_hex(3)}"
ADMIN = {"X-API-Key": "test-key", "X-Trellis-Tenant": TENANT}
USER = {**ADMIN, "X-Trellis-User": "alice", "X-Trellis-Workspace": "fin"}
BOB = {**ADMIN, "X-Trellis-User": "bob"}
#: a tenant of its own, whose levels no other test has registered or revoked
FOLLOWING = f"following-{secrets.token_hex(3)}"
FOLLOWING_ADMIN = {"X-API-Key": "test-key", "X-Trellis-Tenant": FOLLOWING}
FOLLOWING_USER = {**FOLLOWING_ADMIN, "X-Trellis-User": "alice"}


@pytest.fixture
def app_client(make_settings, overrides) -> Iterator[TestClient]:
    settings = make_settings(
        agent_credentials={"active_key_id": "test", "encryption_keys": {"test": TEST_KEY}},
    )
    app = create_app(settings, overrides=overrides)
    with TestClient(app) as client:
        _onboard(client, TENANT, OTHER)
        yield client


def _onboard(client: TestClient, *tenants: str) -> None:
    """Administrative routes act on tenants somebody onboarded; the dev key is the platform."""
    for tenant_id in tenants:
        created = client.post(
            "/v1/admin/tenants",
            headers={"X-API-Key": "test-key"},
            json={"tenant_id": tenant_id, "name": tenant_id.title()},
        )
        assert created.status_code in (201, 409), created.text


def _problem(response: httpx.Response, status: int) -> dict:
    assert response.status_code == status, response.text
    assert response.headers["content-type"].startswith("application/problem+json")
    return response.json()


# --------------------------------------------------------------------------- feedback


def test_feedback_is_stored_once_per_id_and_bound_to_the_headers(app_client: TestClient) -> None:
    body = {
        "feedback_id": "fb_route_1",
        "target_kind": "run",
        "target_id": "run_1",
        "verdict": "confirm",
        "score": 0.9,
        "reviewer": "alice",
        "metadata": {"channel": "ui"},
        "trace_id": "0af7651916cd43dd8448eb211c80319c",
        "created_at": "2020-01-01T00:00:00Z",
    }
    before = datetime.now(UTC)
    first = app_client.post("/v1/feedback", headers=USER, json=body)
    after = datetime.now(UTC)
    assert first.status_code == 201, first.text
    record = first.json()
    assert record["feedback_id"] == "fb_route_1" and record["tenant_id"] == TENANT
    # provenance is the request's, never the body's
    assert record["trace_id"] == first.headers["X-Trace-ID"] != body["trace_id"]
    # when the service stored it, never the body's 2020 (and no calendar year that expires)
    assert before <= datetime.fromisoformat(record["created_at"]) <= after
    assert record["workspace_id"] == "fin" and record["user_id"] == "alice"
    assert record["projection"] is None  # the 201 body precedes the projector
    again = app_client.post("/v1/feedback", headers=USER, json=body)
    assert again.status_code == 200 and again.json()["feedback_id"] == "fb_route_1"
    replay = app_client.post(
        "/v1/feedback", headers={**USER, "Idempotency-Key": "fb-k1"}, json=body
    )
    assert replay.status_code == 200  # the stored record: feedback_id wins before the key
    listed = app_client.get(
        "/v1/feedback", headers=USER, params={"target_kind": "run", "target_id": "run_1"}
    )
    assert listed.status_code == 200
    assert [f["feedback_id"] for f in listed.json()["feedback"]] == ["fb_route_1"]
    assert listed.json()["next_cursor"] is None and "link" not in listed.headers
    one = app_client.get("/v1/feedback/fb_route_1", headers=USER)
    assert one.status_code == 200 and one.json()["verdict"] == "confirm"
    # after the inline projector ran, a verdict on a run is the run's explicit outcome
    projection = one.json()["projection"]
    assert projection["action"] == "run_labelled" and projection["run_id"] == "run_1"


def test_feedback_claiming_another_identity_is_refused(app_client: TestClient) -> None:
    base = {"target_kind": "run", "target_id": "run_1", "verdict": "confirm"}
    for field, value in (("tenant_id", OTHER), ("user_id", "mallory"), ("workspace_id", "ops")):
        problem = _problem(
            app_client.post("/v1/feedback", headers=USER, json={**base, field: value}), 422
        )
        assert problem["code"] == "VALIDATION" and field in problem["detail"]
    problem = _problem(
        app_client.post("/v1/feedback", headers=USER, json={**base, "verdict": "correct"}), 422
    )
    assert problem["code"] == "VALIDATION"
    unknown_memory = app_client.post(
        "/v1/feedback", headers=USER, json={**base, "target_kind": "memory", "target_id": "mem_x"}
    )
    assert unknown_memory.status_code == 404


def test_feedback_on_other_targets_is_visible_to_its_author_and_workspace(
    app_client: TestClient,
) -> None:
    body = {
        "feedback_id": "fb_vis_1",
        "target_kind": "run",
        "target_id": "run_vis_1",
        "verdict": "reject",
    }
    assert app_client.post("/v1/feedback", headers=USER, json=body).status_code == 201
    assert app_client.get("/v1/feedback/fb_vis_1", headers=USER).status_code == 200
    teammate = {**ADMIN, "X-Trellis-User": "carol", "X-Trellis-Workspace": "fin"}
    assert app_client.get("/v1/feedback/fb_vis_1", headers=teammate).status_code == 200
    assert app_client.get("/v1/feedback/fb_vis_1", headers=BOB).status_code == 404
    listed = app_client.get(
        "/v1/feedback", headers=BOB, params={"target_kind": "run", "target_id": "run_vis_1"}
    )
    assert listed.status_code == 200 and listed.json()["feedback"] == []


def test_a_decision_on_a_call_with_nested_arguments_is_accepted(app_client: TestClient) -> None:
    """The harness sends a decision's call arguments unchanged at ``metadata.args``; an
    OpenAI shell call (``{"commands": [...]}``) or a function tool taking an object nests
    deeper than custom_metadata's two levels, and was refused with a 422 and lost. The
    arguments are bounded as a recorded call's are (64 KiB, any depth); the rest of the
    metadata keeps custom_metadata's bounds."""
    base = {
        "target_kind": "tool_call",
        "target_id": "call_nested_1",
        "verdict": "approve",
        "source": "interrupt",
        "reviewer": "user:alice",
    }

    def decision(feedback_id: str, **metadata: object) -> httpx.Response:
        body = {**base, "feedback_id": feedback_id, "metadata": metadata}
        return app_client.post("/v1/feedback", headers=USER, json=body)

    shell = {"commands": ["ls -la", "cat README.md"], "env": {"CI": "1"}}
    deep = {"order": {"lines": [{"sku": "SKU-22", "tags": [["a"]]}]}}
    for i, args in enumerate((shell, deep)):
        r = decision(f"fb_nested_{i}", tool="shell", args=args, interrupt_id=f"int_n{i}")
        assert r.status_code == 201, r.text
        assert r.json()["metadata"]["args"] == args
    # larger than custom_metadata's 8 KiB, within a recorded call's 64 KiB
    big = {"patch": "x" * (TOOL_JSON_MAX_BYTES - 1024), "files": ["a.py"]}
    assert decision("fb_nested_big", tool="apply_patch", args=big).status_code == 201
    # what a recorded call's arguments may not be, the decision's may not be either
    huge = {"patch": "x" * TOOL_JSON_MAX_BYTES}
    problem = _problem(decision("fb_nested_huge", tool="apply_patch", args=huge), 422)
    assert problem["code"] == "VALIDATION"
    assert "metadata.args may serialise to at most 65536 bytes" in str(problem["details"])
    # every other key keeps custom_metadata's bounds: depth, size and key count
    for bad in (
        {"args": shell, "extra": {"a": {"b": 1}}},
        {"args": shell, "note": "x" * METADATA_MAX_BYTES},
        {"args": shell, **{f"k{i}": i for i in range(METADATA_MAX_KEYS)}},
    ):
        problem = _problem(decision("fb_nested_bad", **bad), 422)
        assert problem["code"] == "VALIDATION"
        assert problem["details"]["errors"][0]["loc"] == ["body", "metadata"]


def test_a_malformed_cursor_is_a_problem_not_a_500(app_client: TestClient) -> None:
    for path, params in (
        ("/v1/feedback", {"target_kind": "run", "target_id": "r", "cursor": "!!"}),
        ("/v1/memories", {"cursor": "!!"}),
        ("/v1/keys", {"cursor": "!!"}),
    ):
        problem = _problem(app_client.get(path, headers=USER, params=params), 422)
        assert problem["code"] == "VALIDATION" and "cursor" in problem["detail"]


# --------------------------------------------------------------------------- model keys


def _endpoint(key: str, **fields: object) -> dict[str, object]:
    return {"base_url": "http://models.test/v1", "model": "gpt-4.1-mini", "api_key": key, **fields}


def test_tenant_and_agent_model_keys_are_administered_without_showing_secrets(
    app_client: TestClient,
) -> None:
    status = app_client.get("/v1/model-key", headers=ADMIN)
    assert status.status_code == 200
    assert status.json() == {
        "registered": False,
        "revoked": False,
        "revision": 0,
        "updated_at": None,
        "endpoint": None,
        "source": "none",
        "reason": status.json()["reason"],
    }
    assert "accept_agent_endpoints is false" in status.json()["reason"]
    tenant = app_client.put(
        "/v1/model-key", headers=ADMIN, json={"endpoint": _endpoint("vk-tenant-test")}
    )
    assert tenant.status_code == 200 and tenant.json()["registered"], tenant.text
    assert "vk-tenant-test" not in tenant.text
    assert tenant.json()["endpoint"] == {
        "base_url": "http://models.test/v1",
        "gateway": "openai-compatible",
        "auth": "bearer",
        "model": "gpt-4.1-mini",
        "has_api_key": True,
        "profile": {
            "reasoning_output": False,
            "temperature": True,
            "max_output_tokens": None,
            "tool_calling": True,
        },
    }
    rotated = app_client.put(
        "/v1/model-key", headers=ADMIN, json={"endpoint": _endpoint("vk-tenant-2")}
    )
    assert rotated.json()["revision"] == 2
    assert app_client.get("/v1/model-key", headers=ADMIN).json()["endpoint"]["has_api_key"]
    revoked = app_client.delete("/v1/model-key", headers=ADMIN)
    assert revoked.status_code == 204 and revoked.content == b""
    after = app_client.get("/v1/model-key", headers=ADMIN).json()
    assert after["revoked"] and after["endpoint"] is None
    for invalid in (
        {"endpoint": _endpoint("has space")},
        {"endpoint": _endpoint("k", base_url="ftp://models.test")},
        {"endpoint": _endpoint("k", model="deepseek/deepseek-chat")},
        {"virtual_key": "vk-old-shape"},
    ):
        refused = app_client.put("/v1/model-key", headers=ADMIN, json=invalid)
        assert refused.status_code == 422, invalid
    # the agent's endpoint: registered without a user (the harness at startup), read with one
    service = {**ADMIN}
    put = app_client.put(
        "/v1/agents/model-key",
        headers=service,
        json={"scope": {"agent_id": "ref"}, "endpoint": _endpoint("vk-agent-test")},
    )
    assert put.status_code == 200, put.text
    assert "vk-agent-test" not in put.text
    own = app_client.get("/v1/agents/model-key", headers=USER, params={"agent_id": "ref"})
    assert own.status_code == 200 and own.json()["registered"], "the same agent-level row"
    assert own.json()["revision"] == put.json()["revision"]
    assert own.json()["endpoint"]["model"] == "gpt-4.1-mini"
    other = app_client.get("/v1/agents/model-key", headers=USER, params={"agent_id": "other"})
    assert not other.json()["registered"]


@pytest.fixture
def following_client(make_settings, make_overrides) -> Iterator[TestClient]:
    """The product's defaults: registered endpoints are called, the service has one of its own
    for agents that registered none, and a registration is probed for real."""
    settings = make_settings(
        agent_credentials={"active_key_id": "test", "encryption_keys": {"test": TEST_KEY}},
        models={"llm": {"accept_agent_endpoints": True}},
        LLM_BASE_URL="http://own-endpoint.test/v1",
    )
    app = create_app(settings, overrides=make_overrides(endpoint_probe=None))
    with TestClient(app) as client:
        _onboard(client, FOLLOWING)
        yield client


def test_the_status_says_which_endpoint_an_agent_s_calls_use_and_why(
    following_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memory_service.adapters.models import llm

    before = following_client.get(
        "/v1/agents/model-key", headers=FOLLOWING_USER, params={"agent_id": "follower"}
    )
    assert before.json()["source"] == "service", before.text
    assert "neither the agent nor its tenant registered" in before.json()["reason"]

    # an address only the harness's machine resolves: the service probes it and refuses
    unreachable = {"base_url": "http://127.0.0.1:9/v1", "api_key": "sk-local"}
    refused = following_client.put(
        "/v1/agents/model-key",
        headers=FOLLOWING_ADMIN,
        json={"scope": {"agent_id": "follower"}, "endpoint": unreachable},
    )
    problem = _problem(refused, 422)
    assert "cannot reach http://127.0.0.1:9/v1/models" in problem["detail"]
    assert "sk-local" not in refused.text

    seen: list[str] = []

    def reachable(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url} {request.headers['authorization']}")
        return httpx.Response(200, json={"data": [{"id": "gpt-4.1-mini"}]})

    monkeypatch.setattr(
        following_client.app.state.container.services["endpoint_probe"],
        "http",
        httpx.MockTransport(reachable),
    )
    assert isinstance(
        following_client.app.state.container.services["endpoint_probe"], llm.HttpEndpointProbe
    )
    harness = {"base_url": "https://api.openai.com/v1", "model": "gpt-4.1-mini", "api_key": "sk-h"}
    put = following_client.put(
        "/v1/agents/model-key",
        headers=FOLLOWING_ADMIN,
        json={"scope": {"agent_id": "follower"}, "endpoint": harness},
    )
    assert put.status_code == 200, put.text
    assert seen == ["GET https://api.openai.com/v1/models Bearer sk-h"]
    assert (put.json()["source"], put.json()["reason"]) == (
        "agent",
        "the endpoint the agent registered (revision 1)",
    )
    after = following_client.get(
        "/v1/agents/model-key", headers=FOLLOWING_USER, params={"agent_id": "follower"}
    )
    assert after.json()["source"] == "agent" and after.json()["endpoint"]["model"] == "gpt-4.1-mini"
    other = following_client.get(
        "/v1/agents/model-key", headers=FOLLOWING_USER, params={"agent_id": "follower-2"}
    )
    assert other.json()["source"] == "service"
    assert (
        following_client.delete(
            "/v1/agents/model-key", headers=FOLLOWING_USER, params={"agent_id": "follower"}
        ).status_code
        == 204
    )
    revoked = following_client.get(
        "/v1/agents/model-key", headers=FOLLOWING_USER, params={"agent_id": "follower"}
    )
    assert revoked.json()["source"] == "none" and "revoked" in revoked.json()["reason"]
    version = following_client.get("/version").json()
    assert version["providers"]["llm"] == "registered+service:openai-compatible"


def test_the_tenant_policy_names_uses_read_assist_and_the_model_per_use(
    app_client: TestClient,
) -> None:
    default = app_client.get("/v1/model-key/policy", headers=ADMIN).json()
    assert default["stored"] is False and default["read_assist"] is True and default["models"] == {}
    body = {
        "uses": ["summaries", "grounding_judge"],
        "read_assist": False,
        "models": {"grounding_judge": "gemini/gemini-3.8-flash"},
    }
    stored = app_client.put("/v1/model-key/policy", headers=ADMIN, json=body)
    assert stored.status_code == 200, stored.text
    assert stored.json()["models"] == body["models"] and stored.json()["revision"] == 1
    assert app_client.get("/v1/model-key/policy", headers=ADMIN).json()["uses"] == [
        "grounding_judge",
        "summaries",
    ]
    refused = app_client.put(
        "/v1/model-key/policy",
        headers=ADMIN,
        json={**body, "models": {"summaries": "deepseek/deepseek-chat"}},
    )
    assert refused.status_code == 422, "an excluded model origin is refused"


async def test_the_sdk_body_is_what_the_service_accepts(app_client: TestClient) -> None:
    """The SDK is exercised against the real request model: the contracts record shape,
    evidence references without ``observed_at``, a comment, and nothing else of the scope."""
    from trellis.memory import EvidenceRef, MemoryClient

    transport = httpx.ASGITransport(app=app_client.app)
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as http,
        MemoryClient("http://testserver", api_key="test-key", http_client=http) as client,
        client.bind(
            tenant_id=TENANT, user_id="alice", workspace_id="fin", agent_id="ref", thread_id="thr_1"
        ) as ctx,
    ):
        record = await ctx.feedback(
            "run",
            "run_sdk",
            "confirm",
            score=0.7,
            comment="looked right",
            evidence_refs=[EvidenceRef(source_type="message", source_id="msg_1")],
            feedback_id=f"fb_sdk_{secrets.token_hex(3)}",
        )
        assert record.comment == "looked right" and record.agent_id == "ref"
        assert record.evidence_refs[0].source_id == "msg_1"
        assert [f.feedback_id for f in (await ctx.feedback.page_for("run", "run_sdk")).items]
        page = await ctx.feedback.page_for("run", "run_sdk", limit=1)
        assert page.items[0].feedback_id == record.feedback_id


def test_a_policy_naming_query_expansion_is_accepted_and_warned_about_once(
    app_client: TestClient,
) -> None:
    """``query_expansion`` stays a value the policy accepts (the contract), is stored as sent,
    and is ignored: one warning per process says so, not one per request."""
    from structlog.testing import capture_logs

    from memory_service.api.routers.v1 import model_keys

    model_keys.ignored_use_warned.cache_clear()
    body = {"uses": ["query_expansion", "summaries"], "read_assist": True, "models": {}}
    with capture_logs() as events:
        for _ in range(2):
            stored = app_client.put("/v1/model-key/policy", headers=ADMIN, json=body)
            assert stored.status_code == 200, stored.text
    assert "query_expansion" in stored.json()["uses"]
    warned = [e for e in events if e["event"] == "model_policy.use_ignored"]
    assert len(warned) == 1 and warned[0]["use"] == "query_expansion"


def test_every_public_route_refuses_a_missing_credential(app_client: TestClient) -> None:
    """Authentication is a dependency each route declares; a route that forgets it is open.
    Dependencies are solved before the body is validated, so no body is needed here."""
    routes = v1_routes()
    published = app_client.get("/openapi.json").json()["paths"]
    methods = {"get", "post", "put", "patch", "delete"}
    operations = sum(
        len(methods & set(ops)) for path, ops in published.items() if path.startswith("/v1")
    )
    assert len(routes) == operations, "every published /v1 operation is checked, none skipped"
    unguarded = []
    for method, template, _ in routes:
        path = template.replace("{", "x").replace("}", "")
        response = app_client.request(method, path, headers={"X-Trellis-Tenant": TENANT})
        if response.status_code != 401:
            unguarded.append(f"{method} {template} -> {response.status_code}")
    assert not unguarded, unguarded


def test_a_forged_cursor_value_is_a_validation_problem(app_client: TestClient) -> None:
    from memory_service.api.pagination import encode_cursor

    forged = {
        "/v1/feedback": (
            {"target_kind": "run", "target_id": "r"},
            {"created_at": "garbage", "feedback_id": "fb_1"},
        ),
        "/v1/keys": ({}, {"created_at": "2026-09-28T07:00:00", "key_id": "k"}),  # naive
        "/v1/reads": ({}, {"before": 12}),
        "/v1/memories": ({}, {"created_at": "x", "memory_id": "m"}),
        "/v1/threads/thr_x/messages": ({}, {"before_sequence": "1"}),
    }
    for path, (params, position) in forged.items():
        problem = _problem(
            app_client.get(
                path, headers=USER, params={**params, "cursor": encode_cursor(position)}
            ),
            422,
        )
        assert problem["code"] == "VALIDATION" and "cursor" in problem["detail"], path


def test_admin_lists_page_one_row_at_a_time(app_client: TestClient) -> None:
    for n in range(2):
        assert (
            app_client.post(
                "/v1/workspaces", headers=ADMIN, json={"name": f"W{n}", "workspace_id": f"w{n}"}
            ).status_code
            == 201
        )
        assert (
            app_client.post(
                "/v1/keys", headers=ADMIN, json={"role": "service", "name": f"K{n}"}
            ).status_code
            == 201
        )
    for path, key in (
        ("/v1/workspaces", "workspace_id"),
        ("/v1/keys", "key_id"),
    ):
        first = app_client.get(path, headers=ADMIN, params={"limit": 1})
        assert first.status_code == 200 and len(first.json()) == 1, path
        assert 'rel="next"' in first.headers["link"], path
        cursor = first.headers["link"].split("cursor=")[1].split(">")[0]
        second = app_client.get(path, headers=ADMIN, params={"limit": 1, "cursor": cursor})
        assert second.status_code == 200 and len(second.json()) == 1
        assert second.json()[0][key] != first.json()[0][key]
        seen = {first.json()[0][key], second.json()[0][key]}
        rest = app_client.get(path, headers=ADMIN, params={"limit": 100})
        assert seen <= {row[key] for row in rest.json()} and "link" not in rest.headers
    tenants = app_client.get(
        "/v1/admin/tenants", headers={"X-API-Key": "test-key"}, params={"limit": 1}
    )
    assert (
        tenants.status_code == 200
        and len(tenants.json()) == 1
        and 'rel="next"' in tenants.headers["link"]
    )


def test_messages_page_backwards_through_the_cursor(app_client: TestClient) -> None:
    # no workspace header: writes into a workspace need membership, and another test in
    # this module creates the workspace the shared headers name
    writer = {**ADMIN, "X-Trellis-User": "alice"}
    thread = f"thr_page_{secrets.token_hex(3)}"
    scope = {"thread_id": thread, "session_id": f"ses_{thread}", "turn_id": f"trn_{thread}"}
    r = app_client.post(
        "/v1/messages",
        headers=writer,
        json={
            "scope": scope,
            "messages": [{"role": "USER", "content": t} for t in ("one", "two", "three")],
        },
    )
    assert r.status_code == 202, r.text
    newest = app_client.get(
        f"/v1/threads/{scope['thread_id']}/messages", headers=writer, params={"limit": 2}
    )
    assert newest.status_code == 200, newest.text
    page = newest.json()
    assert [m["content"] for m in page["messages"]] == ["two", "three"]
    assert page["next_cursor"] and 'rel="next"' in newest.headers["link"]
    older = app_client.get(
        f"/v1/threads/{thread}/messages",
        headers=writer,
        params={"limit": 2, "cursor": page["next_cursor"]},
    )
    assert [m["content"] for m in older.json()["messages"]] == ["one"]
    assert older.json()["next_cursor"] is None and "link" not in older.headers
    exact = app_client.get(
        f"/v1/threads/{scope['thread_id']}/messages", headers=USER, params={"limit": 3}
    )
    assert len(exact.json()["messages"]) == 3 and "link" not in exact.headers


def test_feedback_pages_skip_rows_the_caller_may_not_see(app_client: TestClient) -> None:
    target = f"run_hidden_{secrets.token_hex(3)}"
    order = []
    for who, n in (("alice", 0), ("bob", 1), ("alice", 2), ("bob", 3), ("bob", 4)):
        headers = USER if who == "alice" else BOB
        r = app_client.post(
            "/v1/feedback",
            headers=headers,
            json={
                "feedback_id": f"fb_{target}_{n}",
                "target_kind": "run",
                "target_id": target,
                "verdict": "confirm",
            },
        )
        assert r.status_code == 201, r.text
        order.append((who, f"fb_{target}_{n}"))
    seen, cursor = [], None
    while True:
        params = {"target_kind": "run", "target_id": target, "limit": 1}
        if cursor:
            params["cursor"] = cursor
        page = app_client.get("/v1/feedback", headers=BOB, params=params).json()
        seen += [f["feedback_id"] for f in page["feedback"]]
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == [fid for who, fid in reversed(order) if who == "bob"]
