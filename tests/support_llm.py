"""Test helpers for LLM-assisted paths: the endpoint adapter pointed at a respx-mocked
OpenAI-compatible endpoint.

Usage::

    with mocked_gateway(['{"worthy": true}', '{"worthy": false}']) as gw:
        assist = gw.assist(uses=["query_expansion"])     # what bound work may use
        ...
        assert gw.route.call_count == 1
        assert gw.prompts()[0]["messages"][1]["content"].startswith("...")

Each string in ``replies`` is served, in order, as the assistant content of one chat
completion; ``failing=True`` makes the gateway answer 503 so the native fallback is
exercised.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, replace
from typing import Any

import httpx
import respx

from memory_service.adapters.models.llm import EndpointLLM
from memory_service.config.constants import LLMTransport
from memory_service.config.settings import LLMSettings, LLMUse
from memory_service.modules.llm.assist import LLMAssist
from memory_service.modules.llm.policy import DEFAULT_ACCESS, ModelAccess, ModelBinding, bind
from memory_service.ports.credentials import ModelIdentity
from trellis.contracts import Endpoint

BASE = "http://endpoint.test/v1"
#: retries without sleeping: these tests count calls, not seconds
NO_BACKOFF = LLMTransport(retry_backoff_seconds=0.0)
#: what the mocked endpoint lists on /models: two text models with prices, so ``auto``
#: chooses the cheaper one
MODEL = "gemini/gemini-3.8-flash"
CATALOG = {
    "data": [
        {
            "id": "gemini/gemini-3.8-pro",
            "architecture": {"output_modalities": ["text"]},
            "pricing": {"completion": "0.00001"},
        },
        {
            "id": MODEL,
            "architecture": {"output_modalities": ["text"]},
            "pricing": {"completion": "0.0000025"},
        },
    ]
}


def llm_settings(**endpoint: Any) -> LLMSettings:
    """The service's own endpoint at ``BASE`` with a key (so an unbound call is served);
    ``endpoint`` replaces its fields."""
    fields: dict[str, Any] = {"base_url": BASE, "api_key": "vk-test", **endpoint}
    return LLMSettings(endpoint=Endpoint(**fields))


class StaticPolicies:
    """What ``ModelPolicies`` resolves, fixed: these uses, reads assisted, a key that pays.
    Stands in for the tenant policy a test would otherwise have to store."""

    def __init__(
        self,
        uses: Sequence[str],
        *,
        read_assist: bool = True,
        has_key: bool = True,
        models: dict[str, str] | None = None,
    ) -> None:
        self.access_value = ModelAccess(frozenset(uses), read_assist, has_key, dict(models or {}))

    async def access(self, identity: ModelIdentity) -> ModelAccess:
        return self.access_value

    async def tenants_with_keys(self) -> list[str]:
        return []


def chat_response(content: str, *, model: str = MODEL) -> dict[str, Any]:
    return {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10},
    }


@dataclass
class Gateway:
    route: respx.Route
    bindings: ExitStack

    def assist(self, uses: Sequence[LLMUse], *, own: bool = True, **endpoint: Any) -> LLMAssist:
        """An assist over the mocked endpoint that may call the model for ``uses`` only: the
        work the code binds resolves that policy, and the test's own work is bound to it
        until the endpoint closes (what a tenant policy naming ``uses`` does). ``own=False``:
        the service has no endpoint of its own, so only a registered one serves a call."""
        settings = llm_settings(**endpoint) if own else LLMSettings()
        policies = StaticPolicies(uses)
        self.bindings.enter_context(
            bind(ModelBinding(ModelIdentity("test", "service:test"), policies.access_value))
        )
        return LLMAssist(EndpointLLM(settings, transport=NO_BACKOFF), settings, policies)

    def prompts(self) -> list[dict[str, Any]]:
        """Request bodies sent to the endpoint, in order."""
        return [json.loads(call.request.content) for call in self.route.calls]


@contextmanager
def mocked_gateway(
    replies: Sequence[str | dict[str, Any]] = (), *, failing: bool = False
) -> Iterator[Gateway]:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(f"{BASE}/models").mock(return_value=httpx.Response(200, json=CATALOG))
        route = mock.post(f"{BASE}/chat/completions")
        if failing:
            route.mock(return_value=httpx.Response(503, text="down"))
        elif replies:
            responses = [
                httpx.Response(
                    200,
                    json=chat_response(r if isinstance(r, str) else json.dumps(r)),
                )
                for r in replies
            ]
            # keep serving the last reply once the scripted ones are used up
            route.side_effect = [*responses, *([responses[-1]] * 50)]
        else:
            route.mock(return_value=httpx.Response(200, json=chat_response("{}")))
        with ExitStack() as bindings:
            yield Gateway(route=route, bindings=bindings)


def bound_to(
    tenant_id: str,
    principal_id: str,
    *,
    has_key: bool = True,
    uses: Sequence[str] | None = None,
    models: dict[str, str] | None = None,
) -> AbstractContextManager[None]:
    """Bind model work to an identity without resolving it from the database: the default
    policy (or ``uses``/``models``), and (by default) a key that can pay - what
    ``LLMAssist.bound`` yields for an owner that registered one."""
    access = replace(
        DEFAULT_ACCESS,
        has_key=has_key,
        uses=frozenset(uses) if uses is not None else DEFAULT_ACCESS.uses,
        models=dict(models or {}),
    )
    return bind(ModelBinding(ModelIdentity(tenant_id, principal_id), access))


class Reads:
    """The model reading a person's messages, scripted: where a message says one of the
    sentences given it reads it as that kind - ``rules`` the speaker's lasting rule,
    ``preferences`` their preference, ``profiles`` who they are (an attribute), ``facts`` a
    fact, ``plans`` something to do - in the words they gave it (as the reader is asked to). ``updates`` maps a sentence
    to words of the memory it gives a newer value for: shown that memory among KNOWN, the
    reader names it (``update n``), as the model does. Any other message is a statement it
    reads nothing more from. With no model a message is kept as said and nothing is read from
    it (ADR 0055): a test of what a value does once held gets it the way a deployment does."""

    def __init__(
        self,
        rules: Sequence[str] = (),
        preferences: Sequence[str] = (),
        *,
        profiles: Sequence[str] = (),
        facts: Sequence[str] = (),
        plans: Sequence[str] = (),
        updates: dict[str, str] | None = None,
    ) -> None:
        kinds = {
            "rule": rules,
            "preference": preferences,
            "profile": profiles,
            "fact": facts,
            "plan": plans,
        }
        self.said = [(s, kind) for kind, said in kinds.items() for s in said]
        self.updates = updates or {}

    def wants(self, use: str) -> bool:
        return True

    async def structured(self, use: str, *, user: str, **_: Any) -> dict[str, Any]:
        sent = json.loads(user)
        message, known = sent["message"], sent["known"]
        ops = []
        for sentence, kind in self.said:
            if sentence not in message:
                continue
            op = read(sentence, kind)
            old = self.updates.get(sentence)
            target = next((k["n"] for k in known if old and old in k["text"]), 0)
            if target:
                op.update(op="update", target=target)
            ops.append(op)
        return {"kind": "statement", "ops": ops}


def read(sentence: str, kind: str, *, until: str = "") -> dict[str, Any]:
    """One op of the reader's answer: ``sentence`` read as ``kind``, quoting itself."""
    return {
        "op": "add",
        "fact": sentence,
        "quote": sentence,
        "type": kind,
        "subject": "",
        "date": "",
        "until": until,
        "confidence": 0.9,
        "target": 0,
    }


def reads(
    container: Any, rules: Sequence[str] = (), preferences: Sequence[str] = (), **more: Any
) -> Reads:
    """Give ``container``'s pipeline the scripted reader (``Reads``)."""
    from memory_service.modules.memory.gapfill import GapFill

    reader = Reads(rules, preferences, **more)
    container.services["observation_pipeline"].gapfill = GapFill(reader)  # type: ignore[arg-type]
    return reader


@contextmanager
def reading(
    container: Any, rules: Sequence[str] = (), preferences: Sequence[str] = (), **more: Any
) -> Iterator[Reads]:
    """``reads`` for the messages said inside the block only; the pipeline reads as before
    after it (a test whose other messages are what the deployment without a model keeps)."""
    pipeline = container.services["observation_pipeline"]
    before = pipeline.gapfill
    try:
        yield reads(container, rules, preferences, **more)
    finally:
        pipeline.gapfill = before


@contextmanager
def as_the_patterns_stored(container: Any) -> Iterator[None]:
    """The pipeline as it read a person's message with no model before memory was
    recall-only (ADR 0053, 0055): what the word patterns read of it, and the turn as said
    marked with what the labeller read of the whole message (its kind, a standing
    instruction, a description of the speaker) - a store kept from then, which the clean-up
    of ADR 0050 is for and the context still reads."""
    from memory_service.domain.memory import lasting
    from memory_service.modules.memory.native import (
        normalized_hash,
        self_description,
        split_sentences,
        standing_instruction,
    )
    from memory_service.modules.memory.statements import most_salient

    pipeline = container.services["observation_pipeline"]
    provider = pipeline.provider

    async def read(observation: Any, ctx: Any) -> list[Any]:
        made = list(await provider.extract(observation, ctx))
        sentences = split_sentences(observation.content.strip())
        labels = await provider.labeller.label(sentences)
        held = {
            normalized_hash(c.content)
            for c in made
            if lasting(c.category, c.memory_type, c.lifetime)
        }
        marks = {
            "statement_kind": most_salient(label.kind for label in labels),
            "standing_instruction": any(standing_instruction(label) for label in labels),
            "self_description": any(
                self_description(s, label) for s, label in zip(sentences, labels, strict=True)
            ),
        }
        turns = [
            t.model_copy(update=marks)
            for t in await provider.said(observation, ctx)
            if normalized_hash(t.content) not in held
        ]
        return [*made, *turns]

    pipeline._unread = read
    try:
        yield
    finally:
        del pipeline._unread
