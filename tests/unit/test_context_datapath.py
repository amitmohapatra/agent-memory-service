"""The query path's round trips, its bookkeeping and its serialisation.

Three things are asserted here, each of which was a per-request cost nobody was buying
anything with:

* the revisions are read once, and the authorization scope and the bundle are fetched in one
  cache read - and a cache hit resolves no scope at all;
* served-memory bookkeeping is buffered and flushed in bulk, and ``drain()`` still flushes
  (``tests/integration/test_access_tracking.py`` depends on exactly that);
* a cache hit is the stored bytes, not a parse followed by a re-serialisation.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import orjson
import pytest

from memory_service.adapters.authz.memory_provider import MemoryAuthorizationProvider
from memory_service.adapters.cache.memory_cache import MemoryCache
from memory_service.api.schemas.context import ContextResponse
from memory_service.application.services import Services
from memory_service.config.constants import CONTEXT, FROZEN_MODELS, RETRIEVAL
from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.context_bundle import ContextBundle, ConversationWindow
from memory_service.domain.enums import EvidenceStatus, QueryType
from memory_service.modules.authz.service import AuthorizationService
from memory_service.modules.authz.visibility import VisibilitySpecification
from memory_service.modules.context.builder import (
    FRAME_TOKENS,
    ContextBuilder,
    _Cut,
    candidate_to_item,
)
from memory_service.modules.context.views import full_view
from memory_service.modules.llm.assist import LLMAssist
from memory_service.modules.retrieval.engine import Candidate, RetrievalResult
from memory_service.modules.retrieval.router import QueryRouter
from memory_service.ports.authorization import AuthorizedScope

CTX = MemoryExecutionContext(tenant_id="acme", user_id="u1")
VISIBILITY = VisibilitySpecification(tenant_id="acme", keys=frozenset({"tenant:acme"}))
QUERY = "who owns the rollback plan?"

# ---------------------------------------------------------------------------
# fakes: a builder with no database, no store and no models
# ---------------------------------------------------------------------------


class _Revisions:
    def __init__(self) -> None:
        self.calls = 0
        self.values: dict[str, int] = {}

    async def get_many(self, tenant_id: str, keys: Any) -> dict[str, int]:
        self.calls += 1
        return {
            f"{kind.value}:{obj}": self.values.get(f"{kind.value}:{obj}", 0) for kind, obj in keys
        }

    async def bump(self, tenant_id: str, kind: Any, object_id: str = "") -> int:
        key = f"{kind.value}:{object_id}"
        self.values[key] = self.values.get(key, 0) + 1
        return self.values[key]


class _Memories:
    def __init__(self) -> None:
        #: one entry per bump_access call: the ids it was given
        self.bumps: list[list[str]] = []

    async def bump_access(self, tenant_id: str, memory_ids: Any, *, at: datetime) -> int:
        self.bumps.append(list(memory_ids))
        return len(self.bumps[-1])


class _Threads:
    """No thread exists: the conversation window is empty."""

    async def get(self, tenant_id: str, thread_id: str) -> None:
        return None


class _UoW:
    def __init__(self, revisions: _Revisions, memories: _Memories) -> None:
        self.revisions = revisions
        self.memories = memories
        self.threads = _Threads()
        self.commits = 0

    async def __aenter__(self) -> _UoW:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    async def commit(self) -> None:
        self.commits += 1


class _Factory:
    def __init__(self) -> None:
        self.revisions = _Revisions()
        self.memories = _Memories()
        self.opened = 0

    def __call__(self) -> _UoW:
        self.opened += 1
        return _UoW(self.revisions, self.memories)


class _Indexer:
    fingerprint = "fp"


class _Engine:
    """Shaped like RetrievalEngine: an authz service, an indexer fingerprint, a retrieve."""

    def __init__(self, authz: AuthorizationService, memories: int = 2) -> None:
        self.authz = authz
        self.indexer = _Indexer()
        self.calls = 0
        self.count = memories

    #: the frozen multilingual encoder's floor
    relevance_floor = FROZEN_MODELS.dense_ml.relevance_floor

    async def score_similarity(self, result: RetrievalResult) -> None:
        """The fixture's memories carry no vectors: nothing to score."""

    async def retrieve(
        self, ctx: MemoryExecutionContext, query: str, **kwargs: Any
    ) -> RetrievalResult:
        self.calls += 1
        return RetrievalResult(
            routed=QueryRouter().routed(
                query,
                QueryType.USER_MEMORY,
                identifiers=[],
                signals={},
                has_thread=False,
            ),
            candidates=[
                Candidate(
                    record_id=f"mem_{i}",
                    kind="memory",
                    text=f"Priya owns the rollback plan, note {i}.",
                    score=0.9,
                    retrievers=["dense"],
                )
                for i in range(self.count)
            ],
            visibility=VisibilitySpecification(tenant_id="acme", keys=frozenset({"tenant:acme"})),
        )


class _Conversation:
    pass


def _builder(
    cache: MemoryCache | None = None, memories: int = 2, *, assist: LLMAssist | None = None
) -> ContextBuilder:
    authz = AuthorizationService(MemoryAuthorizationProvider(), cache)
    factory = _Factory()
    builder = ContextBuilder(
        factory,  # type: ignore[arg-type]
        _Engine(authz, memories),  # type: ignore[arg-type]
        _Conversation(),  # type: ignore[arg-type]
        cache,
        settings=CONTEXT,
        retrieval=RETRIEVAL,
        assist=assist,
    )
    return builder


@pytest.mark.parametrize(
    ("change", "models"),
    [
        ({"base_url": "http://another-gateway.test/v1"}, None),
        ({"api_key": "rotated-operator-key"}, None),
        ({}, {"query_expansion": "gemini/gemini-3.8-pro"}),
    ],
)
async def test_a_policy_allowing_query_expansion_still_reads_the_context_cache(change, models):
    """No read use shapes a bundle any more (``query_expansion`` is accepted and ignored), so
    the cache serves it whatever the gateway, the key or the model the policy names: the
    engine runs once. It used to be skipped for every tenant that allowed the use."""
    from types import SimpleNamespace

    from tests.support_llm import bound_to, llm_settings

    cache = MemoryCache()
    provider = SimpleNamespace(enabled=True)
    first = _builder(cache, assist=LLMAssist(provider, llm_settings()))
    changed = _builder(cache, assist=LLMAssist(provider, llm_settings(**change)))
    try:
        with bound_to("acme", "user:u1", uses=["query_expansion"]):
            await first.build_api(CTX, QUERY, output="full")
            await first.drain()
        with bound_to("acme", "user:u1", uses=["query_expansion"], models=models):
            assert (await changed.build(CTX, QUERY)).cache_hit
        assert first.engine.calls == 1 and changed.engine.calls == 0
        assert "operator-key" not in changed._fingerprint
    finally:
        await first.close()
        await changed.close()


def test_unused_model_configuration_does_not_fragment_native_cache():
    from types import SimpleNamespace

    from tests.support_llm import llm_settings

    provider = SimpleNamespace(enabled=True)
    first = _builder(assist=LLMAssist(provider, llm_settings()))
    changed = _builder(assist=LLMAssist(provider, llm_settings(base_url="http://other.test/v1")))
    assert first._fingerprint == changed._fingerprint


def _parts(builder: ContextBuilder) -> tuple[_Factory, _Engine]:
    return builder.uow_factory, builder.engine  # type: ignore[return-value]


async def test_promoted_context_packs_100_memories_and_respects_a_smaller_budget():
    builder = _builder(memories=120)
    result = await builder.engine.retrieve(CTX, QUERY)
    bundle = builder._assemble(
        QUERY, result, ConversationWindow(), CONTEXT.token_budget, "revision"
    )
    assert [m.item_id for m in bundle.memories] == [f"mem_{i}" for i in range(100)]
    assert bundle.token_estimate <= CONTEXT.token_budget

    tight = builder._assemble(QUERY, result, ConversationWindow(), 200, "revision")
    assert 0 < len(tight.memories) < 100
    assert tight.token_estimate <= 200


@pytest.mark.parametrize("edge", ["GRAPH_EVIDENCE", "DERIVED_SOURCE"])
async def test_memory_companions_survive_a_full_primary_cap_but_obey_tokens(edge):
    builder = _builder(memories=3)
    builder.cfg = builder.cfg.model_copy(update={"memories_max": 2})
    result = await builder.engine.retrieve(CTX, QUERY)
    companion = Candidate(
        record_id="mem_bridge",
        kind="memory",
        text="The missing bridge evidence.",
        score=0.4,
        retrievers=["graph"],
        expansion_edge=edge,
        expanded_from="graph",
    )
    result.candidates.append(companion)
    bundle = builder._assemble(QUERY, result, ConversationWindow(), 500, "revision")
    assert [m.item_id for m in bundle.memories] == ["mem_0", "mem_1", "mem_bridge"]
    # the print around the items is reserved first (``FRAME_TOKENS``), then the two as printed
    budget = sum(m.token_estimate for m in bundle.memories[:2]) + FRAME_TOKENS
    tight = builder._assemble(QUERY, result, ConversationWindow(), budget, "revision")
    assert [m.item_id for m in tight.memories] == ["mem_0", "mem_1"]
    assert sum(m.token_estimate for m in tight.memories) <= budget - FRAME_TOKENS


# ---------------------------------------------------------------------------
# 2. round trips
# ---------------------------------------------------------------------------


async def test_the_revisions_are_read_once_for_the_bundle_and_the_scope() -> None:
    """The scope cache key and the bundle cache key both depend on revisions. They were two
    reads of the same table in two units of work; one read now answers both."""
    cache = MemoryCache()
    builder = _builder(cache)
    factory, _ = _parts(builder)
    await builder.build(CTX, QUERY)
    assert factory.revisions.calls == 1, "the revisions were read more than once"


async def test_the_scope_and_the_bundle_are_one_cache_read() -> None:
    cache = MemoryCache()
    builder = _builder(cache)
    reads: list[list[str]] = []
    original = cache.mget

    async def spy(keys: Any) -> list[bytes | None]:
        reads.append(list(keys))
        return await original(keys)

    cache.mget = spy  # type: ignore[method-assign]
    gets: list[str] = []
    plain = cache.get

    async def spy_get(key: str) -> bytes | None:
        gets.append(key)
        return await plain(key)

    cache.get = spy_get  # type: ignore[method-assign]

    await builder.build(CTX, QUERY)
    # one read: the scope, the bundle, and the near-identical question's bundle (a question
    # with no route of its own may be answered from one)
    assert len(reads) == 1 and len(reads[0]) == 3, reads
    assert reads[0][0].startswith("authz:scope:acme:") and reads[0][1].startswith("ctx:acme:")
    assert reads[0][2].startswith("semantic-context:")
    assert gets == [], "the authorization scope was fetched a second time on its own"


async def test_a_cache_hit_resolves_no_authorization_scope() -> None:
    """On a hit the caller is served from the bundle, so the scope is never needed. Resolving
    it - a list-objects call when the scope cache is cold - was work for nobody."""
    cache = MemoryCache()
    builder = _builder(cache)
    _, engine = _parts(builder)
    provider = engine.authz.provider
    await builder.build(CTX, QUERY)
    await builder.drain()
    before = provider.check_calls, engine.calls

    again = await builder.build(CTX, QUERY)
    assert again.cache_hit is True
    assert (provider.check_calls, engine.calls) == before


async def test_the_bundle_write_is_off_the_request_path() -> None:
    """The response must not wait on a 30-80 KB cache write for the *next* caller."""
    cache = MemoryCache()
    builder = _builder(cache)
    key_before = len(cache._data)
    await builder.build(CTX, QUERY)
    # the scope was written by authz inline; the bundle has not been written yet
    assert not any(k.startswith("ctx:") for k in cache._data), cache._data.keys()
    await builder.drain()
    assert any(k.startswith("ctx:") for k in cache._data)
    assert len(cache._data) > key_before


async def test_the_three_bundle_forms_are_written_in_one_pipelined_call() -> None:
    """The record and both API forms were three sequential SETs - three round trips per
    miss on the cache the hot path reads; they are one ``mset`` now."""
    cache = MemoryCache()
    builder = _builder(cache)
    writes: list[list[str]] = []
    original = cache.mset

    async def spy(items: Any, *, ttl_seconds: int | None = None) -> None:
        writes.append(sorted(items))
        assert ttl_seconds == builder.cache_ttl
        await original(items, ttl_seconds=ttl_seconds)

    plain = cache.set

    async def no_set(key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
        # the forms only: the handles record (``ctxrec``) and the run's latest bundle
        # (``ctxrun``) are their own keys, written before the bundle is returned
        form = key.split(":", 1)[0]
        assert form not in {"ctx", "ctxf", "ctxp"}, f"a bundle form was written on its own: {key}"
        await plain(key, value, ttl_seconds=ttl_seconds)

    cache.mset = spy  # type: ignore[method-assign]
    cache.set = no_set  # type: ignore[method-assign]
    await builder.build(CTX, QUERY)
    await builder.drain()
    bundle_writes = [w for w in writes if any(k.startswith("ctx") for k in w)]
    assert len(bundle_writes) == 1, writes
    assert [k.split(":", 1)[0] for k in bundle_writes[0]] == ["ctx", "ctxf", "ctxp"]


async def test_a_config_fingerprint_is_computed_once() -> None:
    builder = _builder(MemoryCache())
    computed = 0
    original = builder._config_fingerprint

    def spy() -> str:
        nonlocal computed
        computed += 1
        return original()

    builder._config_fingerprint = spy  # type: ignore[method-assign]
    await builder.build(CTX, QUERY)
    await builder.build(CTX, QUERY + " again")
    assert computed == 0, "the fingerprint is fixed at construction; nothing may recompute it"


# ---------------------------------------------------------------------------
# 3. coalesced access bumps
# ---------------------------------------------------------------------------


async def test_access_bumps_are_buffered_and_drain_flushes_them() -> None:
    """``tests/integration/test_access_tracking.py`` builds one bundle, calls ``drain()`` and
    asserts the counter moved. Buffering must not break that contract."""
    builder = _builder(MemoryCache())
    factory, _ = _parts(builder)
    bundle = await builder.build(CTX, QUERY)
    served = [item.item_id for item in bundle.memories]
    assert served, "nothing was served, so the rest of this proves nothing"
    assert factory.memories.bumps == [], "the bump was on the request path"
    await builder.drain()
    assert factory.memories.bumps == [served]


async def test_many_builds_become_one_statement_per_tenant() -> None:
    builder = _builder(MemoryCache())
    factory, _ = _parts(builder)
    for i in range(5):
        await builder.build(CTX, f"{QUERY} {i}")
    await builder.drain()
    assert len(factory.memories.bumps) == 1, factory.memories.bumps
    assert sorted(factory.memories.bumps[0]) == ["mem_0", "mem_1"], (
        "an id served by several queries in one window is bumped once"
    )


async def test_a_full_buffer_flushes_before_the_timer() -> None:
    """At ``access_flush_max_ids`` the buffer flushes immediately: the window is a latency
    budget, not a licence to hold an unbounded list of ids."""
    per_bundle = CONTEXT.memories_max
    builder = _builder(MemoryCache(), memories=per_bundle)
    factory, _ = _parts(builder)
    for i in range(CONTEXT.access_flush_max_ids // per_bundle):
        await builder.build(CTX, f"{QUERY} {i}")
    for _ in range(20):
        if factory.memories.bumps:
            break
        await asyncio.sleep(0)
    assert len(factory.memories.bumps) == 1, "the buffer filled and nothing flushed it"
    assert len(factory.memories.bumps[0]) == per_bundle
    await builder.drain()


async def test_two_tenants_are_bumped_separately() -> None:
    builder = _builder(MemoryCache())
    factory, _ = _parts(builder)
    await builder.build(CTX, QUERY)
    await builder.build(MemoryExecutionContext(tenant_id="globex", user_id="u2"), QUERY)
    await builder.drain()
    assert len(factory.memories.bumps) == 2, "a bump statement is per tenant"


async def test_a_failing_bump_never_reaches_the_caller() -> None:
    builder = _builder(MemoryCache())
    factory, _ = _parts(builder)

    async def boom(*args: Any, **kwargs: Any) -> int:
        raise RuntimeError("database down")

    factory.memories.bump_access = boom  # type: ignore[method-assign]
    await builder.build(CTX, QUERY)
    await builder.drain()  # must not raise


async def test_the_decision_cache_switch_still_disables_the_scope_cache() -> None:
    """``decision_cache=False`` is the switch reached for during a stale-permission incident.

    The builder reads ``authz:scope:*`` from its own cache handle and hands the bytes to
    ``scope()``, which used to trust them before it ever looked at ``self.cache`` - so on the
    context path, the one path where the scope cache matters, turning the decision cache off
    would have changed nothing.
    """
    stale = AuthorizedScope(tenant_id="acme", principal="u1", thread_ids=["thr_stale"])
    provider = MemoryAuthorizationProvider()
    off = AuthorizationService(provider, MemoryCache(), decision_cache=False)
    resolved = await off.scope(
        CTX, revision_fingerprint="fp", cached_scope=stale.model_dump_json().encode()
    )
    assert resolved.thread_ids != ["thr_stale"], "the cached scope was used with the cache off"

    on = AuthorizationService(provider, MemoryCache(), decision_cache=True)
    trusted = await on.scope(
        CTX, revision_fingerprint="fp", cached_scope=stale.model_dump_json().encode()
    )
    assert trusted.thread_ids == ["thr_stale"]


async def test_container_shutdown_flushes_what_is_buffered() -> None:
    """``close()`` existed and nothing called it.

    ``Container.close()`` walks the dependencies, and the builder is a service, so at SIGTERM
    every worker silently dropped up to ``access_flush_seconds`` of served-memory ids - the
    counter the forgetting policy reads - plus whatever bundle write was in flight. A window
    per worker on every rolling deploy.
    """
    from memory_service.application.container import Container
    from memory_service.config.settings import Settings

    builder = _builder(MemoryCache())
    factory, _ = _parts(builder)
    container = Container(settings=Settings(_env_file=None), version="test")  # type: ignore[call-arg]
    container.services["context_builder"] = builder
    container.add_closer("context_builder", builder.close)

    await builder.build(CTX, QUERY)
    assert factory.memories.bumps == [], "the bump was on the request path"
    await container.close()
    assert factory.memories.bumps, "shutdown dropped the buffered access ids"


async def test_a_service_that_fails_to_close_does_not_stop_the_shutdown() -> None:
    from memory_service.application.container import Container
    from memory_service.config.settings import Settings

    closed: list[str] = []

    async def boom() -> None:
        raise RuntimeError("flush failed")

    async def fine() -> None:
        closed.append("second")

    container = Container(settings=Settings(_env_file=None), version="test")  # type: ignore[call-arg]
    container.add_closer("second", fine)
    container.add_closer("first", boom)
    await container.close()
    assert closed == ["second"]


def test_the_wiring_registers_the_builder_for_shutdown() -> None:
    """The test above proves the flush happens when something calls it; this proves the
    composition root is what calls it."""
    from memory_service.adapters.wiring import _wire_retrieval
    from memory_service.application.container import Container
    from memory_service.config.settings import Settings
    from memory_service.modules.rag.spaces import DenseSpaces

    container = Container(settings=Settings(_env_file=None), version="test")  # type: ignore[call-arg]
    container.services["uow_factory"] = _Factory()
    container.services["conversation"] = _Conversation()
    container.services["llm_assist"] = LLMAssist.disabled()
    container.services["authz"] = AuthorizationService(MemoryAuthorizationProvider(), None)

    class _Model:
        def fingerprint(self) -> str:
            return "fp"

    container.dense_spaces = DenseSpaces.single(_Model())  # type: ignore[arg-type]
    container.embedding = container.dense_spaces.primary
    container.sparse = _Model()
    _wire_retrieval(container)

    assert container.closers["context_builder"] == container.services["context_builder"].close


async def test_close_flushes_what_is_buffered() -> None:
    builder = _builder(MemoryCache())
    factory, _ = _parts(builder)
    await builder.build(CTX, QUERY)
    await builder.close()
    assert factory.memories.bumps


# ---------------------------------------------------------------------------
# 4. one serialisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output", ["prompt", "full"])
async def test_a_cache_hit_returns_the_stored_bytes(output) -> None:
    cache = MemoryCache()
    builder = _builder(cache)
    first = await builder.build_api(CTX, QUERY, output=output)
    await builder.drain()
    prefix = "ctxp:" if output == "prompt" else "ctxf:"
    stored = next(v for k, (v, _) in cache._data.items() if k.startswith(prefix))

    again = await builder.build_api(CTX, QUERY, output=output)
    assert again is stored, "a hit must be the stored bytes, not a parse and a re-serialisation"
    assert orjson.loads(again) == orjson.loads(first)
    # the prompt form is the rendering; the full form is the same content as data, not both
    assert ("rendered" in orjson.loads(again)) is (output == "prompt")


async def test_the_prompt_form_is_five_fields_and_debug_is_never_a_cache_hit() -> None:
    cache = MemoryCache()
    builder = _builder(cache)
    prompt = orjson.loads(await builder.build_api(CTX, QUERY))
    # evidence_status: a caller that reads only the prompt form can still abstain
    assert set(prompt) == {
        "rendered",
        "bundle_id",
        "token_estimate",
        "evidence_status",
        "memory_ids",
    }
    # the memories it shows, by id: what a person's verdict on the answer cites
    full = orjson.loads(await builder.build_api(CTX, QUERY, output="full"))
    assert prompt["memory_ids"] == [m["id"] for m in full["memories"]]
    assert prompt["evidence_status"] in {"COMPLETE", "INCOMPLETE", "INSUFFICIENT"}
    await builder.drain()
    debug = orjson.loads(await builder.build_api(CTX, QUERY, output="full", debug=True))
    assert "timings_ms" in debug["diagnostics"], "a debug answer is always a fresh build"
    assert "diagnostics" not in orjson.loads(await builder.build_api(CTX, QUERY, output="full"))
    await builder.close()


async def test_the_bytes_are_the_full_view_of_the_bundle() -> None:
    """``build_api`` sends ``full_view`` of the bundle ``build`` makes, and it is a valid
    ContextResponse: no field the schema does not declare, every number in 0..1."""
    builder = _builder(MemoryCache())
    payload = orjson.loads(await builder.build_api(CTX, QUERY, output="full"))
    fresh = _builder(MemoryCache())
    assert payload == full_view(await fresh.build(CTX, QUERY))
    ContextResponse.model_validate(payload)
    assert all(0.0 <= m["relevance"] <= 1.0 for m in payload["memories"])
    assert "rendered" not in payload and "handles" not in payload


async def test_a_built_bundle_leaves_its_handles_and_evidence_for_later_calls() -> None:
    """``/v1/verify`` and the handle-taking calls read what a bundle carried by its id: the
    record is kept for the scope the bundle was built for, and only for it."""
    cache = MemoryCache()
    builder = _builder(cache)
    payload = orjson.loads(await builder.build_api(CTX, QUERY, output="full"))
    prompt = orjson.loads(await builder.build_api(CTX, QUERY, output="prompt"))
    await builder.drain()
    record = await builder.records.load(CTX, payload["bundle_id"])
    assert record is not None
    assert record.handles == {f"m{i}": m["id"] for i, m in enumerate(payload["memories"], start=1)}
    assert [e.citation for e in record.evidence] == list(record.handles)
    other = MemoryExecutionContext(tenant_id="acme", user_id="u2")
    assert await builder.records.load(other, payload["bundle_id"]) is None
    assert "[m1]" in prompt["rendered"] and "memory_id:" not in prompt["rendered"]


async def test_the_two_entry_points_share_one_cache() -> None:
    cache = MemoryCache()
    builder = _builder(cache)
    bundle = await builder.build(CTX, QUERY)
    await builder.drain()

    async def no_second_build(*_: object, **__: object) -> None:
        raise AssertionError("served from the cache the first build filled")

    builder._fresh = no_second_build  # type: ignore[method-assign]
    assert orjson.loads(await builder.build_api(CTX, QUERY, output="full")) == full_view(bundle)
    assert (await builder.build(CTX, QUERY)).cache_hit is True


# ---------------------------------------------------------------------------
# 4. the verification rules tokenise each record once
# ---------------------------------------------------------------------------


async def test_content_terms_are_computed_once_per_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """``overlaps`` walks the evidence once, ``unsupported_subject`` walks it again per name
    and a third time for the other-terms check. Each walk re-tokenised the full text of every
    item - a few hundred regex passes over text that had not changed since the first one."""
    from memory_service.modules.context import evidence as ev

    seen: list[str] = []
    original = ev.content_terms

    def counted(text: str) -> set[str]:
        seen.append(text)
        return original(text)

    monkeypatch.setattr(ev, "content_terms", counted)
    memories = [
        Candidate(
            record_id=f"mem_{i}",
            kind="memory",
            text=f"Priya told Ravi that Acme owns the rollback plan, note {i}.",
            score=0.9,
        )
        for i in range(6)
    ]
    routed = QueryRouter().routed(
        "what did Priya and Ravi decide about the Acme rollback plan?",
        QueryType.USER_MEMORY,
        identifiers=[],
        signals={},
        has_thread=False,
    )
    stage = ev.VerificationStage(_Factory(), settings=RETRIEVAL)  # type: ignore[arg-type]
    await stage(CTX, routed, list(memories), VISIBILITY, {})

    repeated = {m.record_id: seen.count(m.text) for m in memories if seen.count(m.text) != 1}
    assert not repeated, f"tokenised more than once: {repeated}"


# ---------------------------------------------------------------------------
# 5. the route sends those bytes
# ---------------------------------------------------------------------------


async def test_the_bytes_still_satisfy_the_documented_response_contract() -> None:
    """``/v1/context`` returns the builder's bytes, so FastAPI no longer validates them.

    ``ContextResponse`` and the bodies under it forbid extra fields, and that validation was
    the only thing keeping the domain models from silently growing a field into the public
    contract. The check moves here: what the route sends must still be exactly a
    ContextResponse.
    """
    from memory_service.api.routers.v1.retrieval import ContextResponse, PromptContextResponse

    builder = _builder(MemoryCache())
    ContextResponse.model_validate(orjson.loads(await builder.build_api(CTX, QUERY, output="full")))
    debug = await builder.build_api(CTX, QUERY, output="full", debug=True)
    ContextResponse.model_validate(orjson.loads(debug))
    PromptContextResponse.model_validate(orjson.loads(await builder.build_api(CTX, QUERY)))


def test_the_context_route_sends_the_builder_bytes(settings: Any, overrides: Any) -> None:
    """The route is the consumer this change exists for.

    It used to parse the cached bundle, dump it, validate the dump into ContextResponse and
    serialise that - four passes over 30-80 KB for content the cache already held in exactly
    the form the caller wanted. The route now sends ``build_api``'s bytes; this asserts they
    reach the client unchanged, ``cache_hit`` and all.
    """
    from fastapi.testclient import TestClient

    from memory_service.api.app import create_app
    from memory_service.api.deps import get_container
    from memory_service.modules.auth.authentication import ServicePrincipal

    builder = _builder(MemoryCache())
    sent: list[bytes] = []

    class _Authenticator:
        async def authenticate(self, headers: dict[str, str]) -> ServicePrincipal:
            return ServicePrincipal(service_id="svc", mode="trusted_dev", claims={})

    class _Builder:
        async def build_api(self, ctx: Any, query: str, **kwargs: Any) -> bytes:
            payload = await builder.build_api(ctx, query, **kwargs)
            sent.append(payload)
            return payload

        async def build(self, *args: Any, **kwargs: Any) -> ContextBundle:
            raise AssertionError("the unverified arm must not build a ContextBundle")

    app_settings = settings

    class _Container:
        # `settings` because build_context reads authentication.tenant_claim to decide
        # whether the asserted tenant has to agree with the credential presenting it
        services = Services(
            authenticator=_Authenticator(),
            context_builder=_Builder(),
            llm_assist=LLMAssist.disabled(),
        )
        settings = app_settings

    app = create_app(settings, overrides=overrides)
    app.dependency_overrides[get_container] = _Container
    with TestClient(app, raise_server_exceptions=False) as c:
        response = c.post(
            "/v1/context",
            headers={"X-API-Key": "test-key", "X-Trellis-Tenant": "acme", "X-Trellis-User": "u1"},
            json={"scope": {"thread_id": "thr_1"}, "query": QUERY},
        )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert response.content == sent[0], "the route re-serialised what the builder had built"
    assert set(response.json()) == {
        "rendered",
        "bundle_id",
        "token_estimate",
        "evidence_status",
        "memory_ids",
    }


def _scored(builder: ContextBuilder, similarities: dict[str, float]) -> None:
    """The fixture's memories with these similarities to the question; the last an exact hit."""
    _, engine = _parts(builder)

    async def score(result: RetrievalResult) -> None:
        for c in result.candidates:
            c.similarity = similarities.get(c.record_id)
        result.candidates[-1].retrievers = ["exact"]
        result.candidates[-1].similarity = 0.01

    engine.score_similarity = score  # type: ignore[method-assign]


async def test_a_ranked_memory_under_the_relevance_floor_is_not_packed() -> None:
    """A fusion score always fills the budget; the dense similarity decides what is worth a
    slot. Exact hits and companions are judged by what brought them in."""
    builder = _builder(memories=4)
    floor = _parts(builder)[1].relevance_floor
    _scored(builder, {"mem_0": 0.39, "mem_1": 0.05, "mem_2": floor})
    bundle = await builder.build(CTX, "who owns the rollback plan?")
    packed = {m.item_id: m.relevance for m in bundle.memories}
    assert set(packed) == {"mem_0", "mem_2", "mem_3"}, "mem_1 is under the floor"
    assert packed["mem_0"] == pytest.approx(0.39), "relevance is the similarity"
    assert packed["mem_3"] == 1.0, "an exact hit is exempt"
    assert bundle.diagnostics["below_relevance_floor"] == 1
    await builder.close()


async def test_the_next_ranked_under_the_floor_follow_the_rest_when_the_best_memory_is_close():
    """The question's best memory is at ``related_evidence_relevance``: the question is about
    something the store holds, so the first few ranked memories under the floor are packed
    after everything above it (``UNDER_FLOOR_MAX``), and the rest are left out and counted."""
    builder = _builder(memories=10)
    under = {f"mem_{i}": 0.19 - i / 100 for i in range(1, 8)}
    _scored(builder, {"mem_0": RETRIEVAL.related_evidence_relevance, **under, "mem_8": 0.3})
    bundle = await builder.build(CTX, "who owns the rollback plan?")
    packed = [m.item_id for m in bundle.memories]
    assert packed == ["mem_0", "mem_8", "mem_9", "mem_1", "mem_2", "mem_3", "mem_4", "mem_5"]
    assert bundle.diagnostics["below_relevance_floor"] == 2, "mem_6 and mem_7"
    await builder.close()


def test_the_relevance_floor_belongs_to_the_encoder_that_measured_it() -> None:
    from memory_service.adapters.models.embeddings import HashEmbedding

    assert FROZEN_MODELS.dense_ml.relevance_floor == 0.2
    assert FROZEN_MODELS.dense.relevance_floor == 0.0, "never the space every query reads"
    assert HashEmbedding().relevance_floor == 0.0, "a stand-in has no calibrated cosine"


async def test_a_learned_skill_says_which_rule_forbids_its_step_with_the_hints_off() -> None:
    """N5: a caller that asks for no tool hints (``hints=False``) still gets the learned
    skills, and a step the context's standing rule forbids for this task says so: the skill
    is no step to take against the rule, with or without the Tools section."""
    from memory_service.domain.context_bundle import ProfileBlockView, pinned_sections
    from memory_service.domain.tools import SkillView
    from memory_service.modules.context.sections import Pinned, ToolsRequest
    from memory_service.observability.timings import Timings

    rule = "Never create a stock rule at store S40"
    builder = _builder()
    result = await builder.engine.retrieve(CTX, QUERY)
    pinned = Pinned(
        profile=[ProfileBlockView(block="standing_rules", text=f"- {rule}", version=0)],
        procedures=[
            SkillView(
                id="prc_s12",
                name="create-a-stock-rule",
                steps=["create_stock_rule"],
                success_rate=1.0,
                support=3,
            )
        ],
    )
    unhinted = ToolsRequest(available=[f"tool_{i}" for i in range(8)], hints=False)
    task = "Create a stock rule for ST-101 at S40, min 1 max 3."
    await builder._add_extras(
        CTX, task, unhinted, VISIBILITY, result, pinned, Timings(), _Cut(float("inf"))
    )
    assert pinned.tools is None
    rendered = "\n".join(pinned_sections(pinned.profile, None, pinned.procedures, None))
    assert f"  - but a standing rule of the user forbids create_stock_rule here: {rule}" in (
        rendered.splitlines()
    )
    await builder.close()


# ---------------------------------------------------------------------------
# a seed passage and its unit, when the unit does not fit the budget


def _passage(node: str, words: int, score: float) -> Candidate:
    return Candidate(
        record_id=f"chk_{node}",
        kind="chunk",
        text=" ".join(["revenue"] * words),
        score=score,
        retrievers=["dense"],
        payload={"node_id": node, "document_id": "doc_1", "page": 1},
    )


def _two_seeds(best_companion: int, lower_companion: int) -> RetrievalResult:
    """Two seed passages, each needing one companion of the given length: the best-ranked
    seed ``a`` (group ``ga``) and a lower-ranked one ``b`` (group ``gb``)."""
    candidates = [
        _passage("a", 20, 0.9),
        _passage("b", 20, 0.8),
        _passage("ta", best_companion, 0.3),
        _passage("tb", lower_companion, 0.3),
    ]
    return RetrievalResult(
        routed=QueryRouter().routed(
            QUERY, QueryType.DOCUMENT_LOCAL, identifiers=[], signals={}, has_thread=False
        ),
        candidates=candidates,
        visibility=VisibilitySpecification(tenant_id="acme", keys=frozenset({"tenant:acme"})),
        diagnostics={
            "evidence": {
                "status": "COMPLETE",
                "required_groups": ["ga", "gb"],
                "satisfied_groups": ["ga", "gb"],
                "missing_groups": [],
            },
            "evidence_targets": {"ga": ["ta"], "gb": ["tb"]},
            "evidence_seed_groups": {"a": ["ga"], "b": ["gb"]},
        },
    )


def _budget_for(builder: ContextBuilder, result: RetrievalResult, *nodes: str) -> int:
    """The budget that holds the frame and the passages of ``nodes`` as printed, no more."""
    priced = {c.payload["node_id"]: candidate_to_item(c).token_estimate for c in result.candidates}
    return FRAME_TOKENS + sum(priced[n] for n in nodes)


async def test_the_best_passage_left_out_for_the_budget_leaves_the_context_incomplete():
    """The best-ranked seed's unit does not fit and a lower seed's does: what the context
    carries does not answer what the best passage answers, so its groups still apply - they
    are missing, the context is INCOMPLETE, and the note names the best-ranked passage."""
    builder = _builder(memories=0)
    result = _two_seeds(best_companion=400, lower_companion=10)
    budget = _budget_for(builder, result, "b", "tb")
    bundle = builder._assemble(QUERY, result, ConversationWindow(), budget, "revision")
    assert {k.item_id for k in bundle.knowledge} == {"chk_b", "chk_tb"}
    assert bundle.evidence.status is EvidenceStatus.INCOMPLETE
    assert "ga" in bundle.evidence.missing_groups
    assert any("best-ranked passage" in n for n in bundle.evidence.notes)


async def test_a_lower_passage_left_out_for_the_budget_keeps_the_context_complete():
    """The mirror: the best-ranked seed and its unit fit, a lower seed's unit does not. What
    the context carries is whole; the lower seed's groups no longer apply, and the note says
    a lower-ranked passage was left out."""
    builder = _builder(memories=0)
    result = _two_seeds(best_companion=10, lower_companion=400)
    budget = _budget_for(builder, result, "a", "ta")
    bundle = builder._assemble(QUERY, result, ConversationWindow(), budget, "revision")
    assert {k.item_id for k in bundle.knowledge} == {"chk_a", "chk_ta"}
    assert bundle.evidence.status is EvidenceStatus.COMPLETE
    assert bundle.evidence.required_groups == ["ga"]
    assert any("lower-ranked passage" in n for n in bundle.evidence.notes)


async def test_the_best_passage_alone_left_out_is_incomplete_with_nothing_missing():
    """The best-ranked seed's companion is carried on its own (it ranks above the seed) and the
    seed alone does not fit: no companion is missing, yet what best answers the question is
    not there. INCOMPLETE, with no missing group (a missing group names a companion that is
    not in the bundle), and the note names the best-ranked passage."""
    builder = _builder(memories=0)
    result = _two_seeds(best_companion=10, lower_companion=10)
    seed = next(c for c in result.candidates if c.payload["node_id"] == "a")
    seed.text = " ".join(["revenue"] * 400)
    companion = next(c for c in result.candidates if c.payload["node_id"] == "ta")
    companion.score = 0.95
    result.candidates.sort(key=lambda c: -c.score)
    budget = _budget_for(builder, result, "ta", "b", "tb")
    bundle = builder._assemble(QUERY, result, ConversationWindow(), budget, "revision")
    assert {k.item_id for k in bundle.knowledge} == {"chk_ta", "chk_b", "chk_tb"}
    assert bundle.evidence.status is EvidenceStatus.INCOMPLETE
    assert bundle.evidence.missing_groups == []
    assert any("best-ranked passage" in n for n in bundle.evidence.notes)
