"""The deployment profiles that actually exist, each built and exercised end to end.

The declared provider space is ~1.3 million combinations, which is neither testable nor
meaningful: most of it is nonsense (a GCS blob store with an in-memory authorization store),
and much of the rest is test stand-ins rather than deployment choices. What is worth pinning
is the handful of shapes a real deployment takes, plus the degraded ones we promise to
survive — cache gone, graph enrichment off, no LLM.

Each profile is wired with ``build_container`` and then made to do real work: submit an
observation, run the pipeline, and read the memory back. A profile that wires but cannot
answer is not a working profile.
"""

from __future__ import annotations

import uuid
from dataclasses import replace

import pytest
from benchmark.common import submit_observation
from sqlalchemy import text

from memory_service import __version__
from memory_service.application.container import Overrides, build_container
from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.enums import MemoryType, ObservationKind
from memory_service.modules.jobs.registry import register_handlers
from tests.conftest import DB_URL
from tests.integration.conftest import PG_AVAILABLE, TABLES
from tests.support_llm import reads

pytestmark = [pytest.mark.contract]

#: name -> (settings sections, stand-ins). Everything not named stays at the suite's default.
#: The stand-ins are ``build_container`` overrides, not settings: a deployment cannot reach
#: the in-memory queue or the dict cache through an env file, only a test can.
PROFILES: dict[str, tuple[dict, Overrides]] = {
    # what CI and a laptop run: nothing outside the process
    "all-in-process": (
        {},
        Overrides(cache="memory", tasks="memory", search="memory", blob="memory"),
    ),
    # the dev stack shape: real cache and real vector store
    "server-backed": ({}, Overrides(tasks="memory", blob="memory")),
    # a cache outage must degrade, not fail: the canonical store still answers
    "no-cache": ({}, Overrides(cache="disabled", tasks="memory", search="memory", blob="memory")),
    # graph enrichment is optional; memories must still land without it
    "no-graph": (
        {},
        Overrides(
            cache="memory",
            tasks="memory",
            search="memory",
            blob="memory",
            graph_enrichment="disabled",
        ),
    ),
    "llm-ingestion": (
        {
            "models": {
                "llm": {
                    "enabled": True,
                    "base_url": "http://bifrost.test/v1",
                    "model": "test/strong",
                    "fast_model": "test/fast",
                    "max_retries": 0,
                    "uses": ["contextual_extraction", "reflection"],
                }
            }
        },
        Overrides(cache="memory", tasks="memory", search="memory", blob="memory"),
    ),
    # no generative model at all: memory is recall-only (ADR 0055), each message kept as said
    "no-llm": (
        {"models": {"llm": {"enabled": False}}},
        Overrides(cache="memory", tasks="memory", search="memory", blob="memory"),
    ),
}


@pytest.fixture(params=sorted(PROFILES), ids=lambda n: n)
def profile(request: pytest.FixtureRequest) -> tuple[str, dict, Overrides]:
    return (request.param, *PROFILES[request.param])


async def test_the_profile_wires_and_can_answer(profile, make_settings, tmp_path) -> None:
    if not PG_AVAILABLE:
        pytest.skip("PostgreSQL not reachable")
    name, profile_sections, stand_ins = profile
    sections: dict = {
        "database": {"url": DB_URL},
        "blob": {"filesystem_root": str(tmp_path / "blob")},
    }
    for key, value in profile_sections.items():  # the profile wins over the defaults above
        sections[key] = {**sections.get(key, {}), **value} if isinstance(value, dict) else value
    settings = make_settings(**sections)
    # the suite's model stand-ins apply to every profile; the profile decides the stores
    stand_ins = replace(
        stand_ins,
        authorization="memory",
        embedding="hash",
        nli="lexical",
        document_parser="builtin",
    )

    container = await build_container(settings, __version__, overrides=stand_ins)
    try:
        async with container.database.engine.begin() as conn:
            # a reset, not a hot path: on a loaded host it may outlast the statement timeout
            await conn.execute(text("SET LOCAL statement_timeout = 0"))
            await conn.execute(text("TRUNCATE " + ", ".join(TABLES) + " RESTART IDENTITY CASCADE"))

        # every mandatory dependency must actually answer, not merely be constructed
        for dependency in container.dependencies.values():
            if dependency.mandatory and dependency.ping is not None:
                assert await dependency.ping(), (
                    f"{name}: mandatory dependency {dependency.name} is down"
                )

        register_handlers(container)
        ctx = MemoryExecutionContext(
            tenant_id="acme", user_id=f"u-{uuid.uuid4().hex[:6]}", workspace_id="ws1"
        )
        fact = "My timezone is Europe/Berlin."
        if name != "no-llm":
            # a model reads who the person is (the scripted one: no endpoint is reachable
            # here); with none, memory is recall-only (ADR 0055) and nothing is read
            reads(container, profiles=[fact])
        uow_factory = container.services["uow_factory"]
        async with uow_factory() as uow:
            await submit_observation(uow, ctx, kind=ObservationKind.MESSAGE, content=fact)
            await uow.commit()
        await container.tasks.drain()
        await container.tasks.drain()

        async with uow_factory() as uow:
            memories = await container.services["memory"].list_memories(uow, ctx)
        assert memories, f"{name}: an observation produced no memory"
        if name == "no-llm":
            assert [(m.content, m.system_metadata.get("category")) for m in memories] == [
                (fact, "verbatim_turn")
            ], f"{name}: the message is kept as said, and nothing is read from it"
            return
        # a model's reading is kept in its words, not as a pattern's slot (``object``)
        assert any(
            m.memory_type is MemoryType.USER and "berlin" in m.content.lower() for m in memories
        ), f"{name}: the fact was stored but not read"
    finally:
        await container.close()
