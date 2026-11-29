"""Shared fixtures. Real backing stores are used when reachable; otherwise tests that need
them are skipped with a clear reason (never silently passed)."""

from __future__ import annotations

import os
import zlib
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

#: The suite configures the service in code, not from the developer's shell.
#:
#: ``MEMORY__*`` is the service's own settings prefix, and a local ``.env`` fills it in. That
#: file can reach os.environ before this module is imported — a shell that sourced it, or a
#: pytest plugin that loads it — so "the environment is empty in tests" was never true: four model paths were being
#: inherited from it, pointing at directories that do not exist. They were harmless only
#: because the stand-in providers never load a model, which is exactly the kind of latency a
#: latent bug has. Strip them, so a test run means the same thing on every machine.
#:
#: ``MEMORY_TEST_*`` is the suite's own namespace and is deliberately kept, as is everything
#: when ``MEMORY_TEST_PROVIDERS=env`` asks for the real components on purpose.
#:
#: The model endpoint is read before the strip for the opt-in live tests alone
#: (``MEMORY_TEST_LIVE_LLM=1``, ``live_llm_settings``): stripped, they could never reach it.
LLM_VARIABLES = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_GATEWAY", "LLM_AUTH")
_LIVE_GATEWAY = {k: os.environ.get(k) for k in LLM_VARIABLES}
if os.environ.get("MEMORY_TEST_PROVIDERS") != "env":
    for _leaked in [
        k
        for k in os.environ
        if k.startswith("MEMORY__") or k in (*LLM_VARIABLES, "OTEL_EXPORTER_OTLP_ENDPOINT")
    ]:
        del os.environ[_leaked]

from memory_service.api.app import create_app  # noqa: E402 - after the environment is cleaned
from memory_service.application.container import Overrides  # noqa: E402
from memory_service.config.constants import DATABASE, GRAPH, LLM, LLMTuning  # noqa: E402
from memory_service.config.settings import (  # noqa: E402
    LLMSettings,
    Settings,
    reset_settings_cache,
)


def shard_of(node_id: str, shards: int) -> int:
    """A test's shard: a stable hash of its file, so a file's tests stay together, in order,
    sharing its module's fixtures as in one run."""
    return zlib.crc32(node_id.partition("::")[0].encode()) % shards + 1


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """``TEST_SHARD=i/n`` runs the i-th of n shards of what the command line selects, so CI
    can split a suite across jobs: every test is in exactly one shard
    (``scripts/check_shards.py``)."""
    chosen = os.environ.get("TEST_SHARD", "").strip()
    if not chosen:
        return
    index, _, total = chosen.partition("/")
    which, shards = int(index), int(total)
    if not 1 <= which <= shards:
        raise pytest.UsageError(f"TEST_SHARD={chosen}: i/n with 1 <= i <= n")
    kept, dropped = [], []
    for item in items:
        (kept if shard_of(item.nodeid, shards) == which else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def live_llm_settings() -> LLMSettings:
    """The endpoint the shell named for the live tests, else the local ``.env``'s."""
    return Settings(**{k: v for k, v in _LIVE_GATEWAY.items() if v}).llm  # type: ignore[arg-type]


def live_llm_tuning(**changes: object) -> LLMTuning:
    """``constants.LLM`` calling the model ``MEMORY_TEST_LIVE_LLM_MODEL`` names for every use;
    unset, the one ``auto`` chooses from the endpoint's ``/models`` (which needs a listing
    that says what its models are, or a single model)."""
    from dataclasses import replace

    model = os.environ.get("MEMORY_TEST_LIVE_LLM_MODEL")
    pinned = {"model": model, "fast_model": model} if model else {}
    return replace(LLM, **pinned, **changes)  # type: ignore[arg-type]


#: The suite gets a database of its own.
#:
#: Tests truncate tables and hold locks; the dev stack's worker polls the same database and
#: claims jobs out from under them. Sharing "memory" with a running `docker compose` made the
#: suite fail in ways that had nothing to do with the code: a multi-agent test that runs in
#: 1.2 s idle timed out at 120 s waiting on a lock, and queue tests had their jobs stolen.
#:
#: Read from MEMORY_TEST_DATABASE_URL and *deliberately not* from MEMORY__DATABASE__URL.
#: That one is the service's own variable, `.env` sets it to the dev database, and a
#: shell or plugin can load `.env` into os.environ before this module is imported — so
#: an `os.environ.get("MEMORY__DATABASE__URL", ...)` here is not a default with an escape
#: hatch, it is the dev database every time, and the suite truncated it on every run.
DB_URL = os.environ.get(
    "MEMORY_TEST_DATABASE_URL", "postgresql+psycopg://memory:memory@localhost:5432/memory_tests"
)


def _test_settings(**overrides: object) -> Settings:
    base = {
        "service": {"environment": "test", "log_json": False, "log_level": "WARNING"},
        "authentication": {"trusted_dev_api_keys": ["test-key"]},
        "database": {"url": DB_URL},
        # Model-free unless a test names an endpoint: the product's default accepts an
        # agent's registered endpoint, which makes a model reachable (and the worker's
        # topology the model one) in every deployment. The suite's flows are the model-free
        # ones; a test of registered endpoints turns acceptance on itself.
        "models": {"llm": {"accept_agent_endpoints": False}},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}  # type: ignore[dict-item]
        else:
            base[key] = value
    if os.environ.get("MEMORY_TEST_PROVIDERS") == "env":
        # Real-component runs: the environment's stores and gateway (Qdrant server, cache,
        # OpenFGA, LLM) replace the hermetic stand-ins for these sections only; tasks/blob
        # stay test-local so drain() and tmp_path semantics hold.
        env = Settings()
        env_only = env.model_dump(exclude_unset=True)
        for section in ("search", "authorization", "cache"):
            if isinstance(env_only.get(section), dict):
                base[section] = _deep_merge(base.get(section, {}), env_only[section])  # type: ignore[arg-type]
        base.setdefault("LLM_BASE_URL", env.llm_base_url)
        base.setdefault("LLM_API_KEY", env.llm_api_key)
        base.setdefault("LLM_GATEWAY", env.llm_gateway)
        base.setdefault("LLM_AUTH", env.llm_auth)
        base["models"] = {"llm": {"accept_agent_endpoints": True}}
    # ``_env_file=None`` disables the dotenv source. Stripping MEMORY__* from os.environ is
    # not enough on its own: pydantic-settings also reads ./.env directly, so a suite run from
    # the repo root still inherited it. Both doors have to be shut for a run to be hermetic.
    return Settings(_env_file=None, **base)  # type: ignore[arg-type]


#: The in-process stand-ins the hermetic suite runs on. They are not settings: a deployment
#: cannot be pointed at a dict-backed cache, a hash embedding or an in-memory queue by an env
#: file, so the suite names them in code when it builds a container
#: (``build_container(overrides=...)``).
#: The graph budget is a production latency policy (150 ms of PostgreSQL time per
#: retrieval-time traversal), and a busy test host's database misses it on a warm fixture:
#: measured with the suite beside three other agents' stacks, a 10 ms traversal took 90-340
#: ms. The suite asserts what the graph contributes, so it runs the traversal to the
#: database's own statement timeout; the budget's behaviour is tested on its own terms
#: (tests/integration/test_graph_entities.py stops a 1 ms-budget walk on the server,
#: tests/unit/test_graph_budget.py covers the stage's answer without facts).
UNHURRIED_GRAPH = GRAPH.model_copy(update={"prefetch_budget_ms": DATABASE.statement_timeout_ms})

HERMETIC = Overrides(
    cache="memory",
    search="memory",
    tasks="inline",
    authorization="memory",
    blob="memory",
    embedding="hash",
    embedding_dimension=64,
    nli="lexical",
    document_parser="builtin",
    graph=UNHURRIED_GRAPH,
    endpoint_probe="accept",
)


def _test_overrides(**changes: object) -> Overrides:
    """``HERMETIC`` with fields replaced; under ``MEMORY_TEST_PROVIDERS=env`` the real stores,
    weights and parser take over while the queue and blob store stay in-process so ``drain()``
    and tmp_path semantics hold."""
    from dataclasses import replace

    base = HERMETIC
    if os.environ.get("MEMORY_TEST_PROVIDERS") == "env":
        base = replace(
            base,
            cache=None,
            search=None,
            authorization=None,
            embedding=None,
            nli=None,
            document_parser=None,
        )
    return replace(base, **changes) if changes else base  # type: ignore[arg-type]


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


#: Where to connect to create the databases above; "postgres" always exists.
ADMIN_URL = os.environ.get(
    "MEMORY_TEST_ADMIN_URL", "postgresql://memory:memory@localhost:5432/postgres"
)


def v1_routes() -> list[tuple[str, str, object]]:
    """``(method, "/v1/...", APIRoute)`` for every public operation, from the routers the app
    includes (``api.routers.v1.routers()``). Not ``app.routes``: FastAPI 0.141 nests included
    routes behind a private ``_IncludedRouter``, so a walk of ``app.routes`` for ``APIRoute``
    finds none and a check over it passes having checked nothing."""
    from fastapi.routing import APIRoute

    from memory_service.api.routers import v1

    found = []
    for router in v1.routers():
        for route in router.routes:
            assert isinstance(route, APIRoute), route
            for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
                found.append((method, "/v1" + route.path, route))
    return found


def pg_reachable() -> bool:
    """Whether the *server* is up. The suite's own databases are created on demand."""
    import psycopg

    try:
        with psycopg.connect(ADMIN_URL, connect_timeout=2):
            return True
    except Exception:
        return False


PG_AVAILABLE = pg_reachable()

#: Queue tests get a database of their own.
#:
#: Procrastinate jobs are claimed by whichever worker polls first, so a queue test sharing
#: the application database with a running ``docker compose`` stack has its jobs stolen by
#: the dev worker — which does not know ``test.echo`` and fails it instantly. The tests then
#: pass only while the stack is *down*, which is the wrong way round. A separate database
#: no worker is pointed at makes them independent of what happens to be running.
QUEUE_DB_NAME = os.environ.get("MEMORY_TEST_QUEUE_DB", "memory_queue_tests")
QUEUE_DB_URL = DB_URL.rsplit("/", 1)[0] + "/" + QUEUE_DB_NAME


#: The same reasoning applies to the one test that kills a worker mid-job: it needs the
#: application tables *and* an uncontested queue, so it gets a full database of its own.
APP_DB_NAME = os.environ.get("MEMORY_TEST_APP_DB", "memory_failure_tests")
APP_DB_URL = DB_URL.rsplit("/", 1)[0] + "/" + APP_DB_NAME


def _create_database(name: str) -> None:
    """Create a database if it is not there yet. Safe to call from every session."""
    import psycopg

    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
        if not exists:
            conn.execute(f'CREATE DATABASE "{name}"')


@pytest.fixture(scope="session")
def isolated_app_database() -> str:
    """A fully migrated application database no other process is polling."""
    if not PG_AVAILABLE:
        pytest.skip("PostgreSQL is not reachable")
    import asyncio

    from alembic import command
    from alembic.config import Config

    from memory_service.adapters.tasks.procrastinate_queue import ProcrastinateTaskQueue

    _create_database(APP_DB_NAME)
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", APP_DB_URL)
    command.upgrade(cfg, "head")

    async def _schema() -> None:
        q = ProcrastinateTaskQueue(APP_DB_URL.replace("postgresql+psycopg://", "postgresql://"))
        try:
            await q.ensure_schema()
        finally:
            await q.close()

    asyncio.run(_schema())
    return APP_DB_URL


@pytest.fixture(scope="session")
def queue_database() -> str:
    """A Procrastinate schema in a database of this suite's own. Returns its DSN."""
    if not PG_AVAILABLE:
        pytest.skip("PostgreSQL is not reachable")
    import asyncio

    from memory_service.adapters.tasks.procrastinate_queue import ProcrastinateTaskQueue

    _create_database(QUEUE_DB_NAME)
    dsn = QUEUE_DB_URL.replace("postgresql+psycopg://", "postgresql://")

    async def _schema() -> None:
        q = ProcrastinateTaskQueue(dsn)
        try:
            await q.ensure_schema()
        finally:
            await q.close()

    asyncio.run(_schema())
    return dsn


@pytest.fixture(scope="session", autouse=True)
def _migrated_database() -> None:
    """Apply Alembic + Procrastinate schemas once per session when PostgreSQL is reachable."""
    if not PG_AVAILABLE:
        return
    import asyncio

    from alembic import command
    from alembic.config import Config

    _create_database(DB_URL.rsplit("/", 1)[-1])
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", DB_URL)
    command.upgrade(cfg, "head")
    from memory_service.adapters.tasks.procrastinate_queue import ProcrastinateTaskQueue

    async def _schema() -> None:
        q = ProcrastinateTaskQueue(DB_URL.replace("postgresql+psycopg://", "postgresql://"))
        try:
            await q.ensure_schema()
        finally:
            await q.close()

    asyncio.run(_schema())


@pytest.fixture(autouse=True)
def _reset_settings() -> Iterator[None]:
    reset_settings_cache()
    yield
    reset_settings_cache()


@pytest.fixture
def settings() -> Settings:
    return _test_settings()


@pytest.fixture
def make_settings():
    return _test_settings


@pytest.fixture
def overrides() -> Overrides:
    return _test_overrides()


@pytest.fixture
def make_overrides():
    return _test_overrides


@pytest.fixture
def client(settings: Settings, overrides: Overrides) -> Iterator[TestClient]:
    app = create_app(settings, overrides=overrides)
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
