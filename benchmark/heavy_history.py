"""A user with a long history, written through a running service's API: many chats of long
turns, optionally with the tool calls and large results a harness records with each answer.

Deterministic: the same arguments write the same text, and a rerun is stored once (each write
has its idempotency key). No model: the messages go through ``POST /v1/messages`` as a chat
records them. Used to measure the read path against accumulated history (``/v1/context``,
``/v1/recall``, ``memory_search``); a light user with a few chats is the control::

    uv run python -m benchmark.heavy_history --url http://127.0.0.1:8080 --threads 200 --turns 40
    uv run python -m benchmark.heavy_history --user light --threads 3 --turns 6 --seed 11
    uv run python -m benchmark.heavy_history --user tooly --threads 100 --turns 20 \
        --tools 3 --tool-chars 20000 --seed 13
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time
from datetime import UTC, datetime, timedelta

from trellis.memory import MemoryClient

TOPICS = [
    ("replenishment", ["reorder point", "safety stock", "lead time", "weeks of supply", "on-hand"]),
    ("pricing", ["markdown", "margin", "price elasticity", "promo calendar", "competitor price"]),
    ("logistics", ["carrier", "dock schedule", "pallet count", "cross-dock", "freight invoice"]),
    ("staffing", ["shift plan", "overtime", "onboarding", "headcount", "rota"]),
    ("finance", ["budget variance", "accrual", "capex request", "quarter close", "forecast"]),
    ("travel", ["flight", "hotel booking", "visa appointment", "itinerary", "per diem"]),
    ("health", ["physio session", "sleep log", "running plan", "blood test", "meal prep"]),
    ("software", ["deploy pipeline", "flaky test", "database index", "latency budget", "cache"]),
    ("home", ["boiler service", "garden fence", "insurance renewal", "mortgage rate", "paint"]),
    ("vendors", ["contract renewal", "SLA breach", "invoice dispute", "onboarding form", "audit"]),
]
NAMES = ["Priya", "Marco", "Aiko", "Lena", "Tomas", "Fatima", "Jonah", "Ines", "Ravi", "Olu"]
PLACES = ["Leeds", "Austin", "Porto", "Osaka", "Lyon", "Pune", "Denver", "Gdansk", "Accra"]
VERBS = ["checked", "moved", "raised", "flagged", "approved", "rejected", "reviewed", "noted"]
FILLER = [
    "The numbers from last week did not line up with what the dashboard showed.",
    "I want a short summary I can paste into the weekly update without editing.",
    "We agreed to revisit this after the next planning cycle closes.",
    "Please keep the earlier constraints in mind when you suggest an option.",
    "Nothing changed on the supplier side, as far as I can tell from the emails.",
    "There is a dependency on the team in the other region that we keep forgetting.",
    "The figure everybody quotes comes from a spreadsheet nobody owns any more.",
    "My concern is that the plan assumes the best case for every input at once.",
]


def paragraph(rng: random.Random, topic: str, terms: list[str], chars: int) -> str:
    out: list[str] = []
    size = 0
    while size < chars:
        term = rng.choice(terms)
        sentence = rng.choice(
            [
                f"{rng.choice(NAMES)} {rng.choice(VERBS)} the {term} for {topic} in "
                f"{rng.choice(PLACES)}: it is now {rng.randint(2, 990)} against "
                f"{rng.randint(2, 990)} last time.",
                f"Code {rng.choice('ABCDEFGHJK')}{rng.choice('LMNPRSTVWX')}-{rng.randint(100, 9999)} "
                f"covers the {term}; {rng.choice(FILLER).lower()}",
                f"On the {term}, {rng.choice(FILLER).lower()}",
                f"Can we compare the {term} with the {rng.choice(terms)} before "
                f"{rng.choice(['Monday', 'Friday', 'month end', 'the review', 'the audit'])}?",
                rng.choice(FILLER),
            ]
        )
        out.append(sentence)
        size += len(sentence) + 1
    return " ".join(out)


async def seed_user(
    client: MemoryClient,
    *,
    tenant: str,
    user: str,
    threads: int,
    turns: int,
    low: int,
    high: int,
    seed: int,
    start: datetime,
    concurrency: int,
    tools: int = 0,
    tool_chars: int = 0,
) -> int:
    rng = random.Random(seed)
    plan = []
    for t in range(threads):
        topic, terms = TOPICS[rng.randrange(len(TOPICS))]
        when = start + timedelta(hours=t * 7 + rng.randint(0, 5))
        messages = []
        for i in range(turns):
            role = "USER" if i % 2 == 0 else "ASSISTANT"
            at = when + timedelta(minutes=2 * i)
            if role == "ASSISTANT" and tools:
                # a harness-recorded turn: the calls, their (large) results, then the answer
                calls = [
                    {
                        "id": f"c{t}-{i}-{k}",
                        "name": f"{topic}_lookup_{k}",
                        "arguments": {"q": rng.choice(terms)},
                    }
                    for k in range(tools)
                ]
                step = [
                    {"role": "ASSISTANT", "content": "", "tool_calls": calls, "occurred_at": at}
                ]
                for call in calls:
                    rows = []
                    while sum(len(r) for r in rows) < tool_chars:
                        rows.append(
                            f'{{"sku": "{rng.choice("ABCDEFGHJK")}{rng.randint(1000, 99999)}", '
                            f'"site": "{rng.choice(PLACES)}", "qty": {rng.randint(0, 5000)}, '
                            f'"note": "{rng.choice(FILLER)}"}}'
                        )
                    step.append(
                        {
                            "role": "TOOL",
                            "kind": "INTERNAL",
                            "tool_call_id": call["id"],
                            "content": "[" + ", ".join(rows) + "]",
                            "occurred_at": at,
                        }
                    )
                messages.append(step)
            text = paragraph(rng, topic, terms, rng.randint(low, high))
            messages.append({"role": role, "content": text, "occurred_at": at})
        plan.append((f"{user}-t{t:04d}", messages))

    gate = asyncio.Semaphore(concurrency)
    total = 0

    async def one(thread: str, messages: list[dict]) -> None:
        nonlocal total
        async with gate:
            ctx = client.bind(tenant_id=tenant, user_id=user, thread_id=thread)
            # one request per exchange, as a chat records it
            batch: list[dict] = []
            for m in messages:
                batch.extend(m if isinstance(m, list) else [m])
                if not isinstance(m, list) and m["role"] == "ASSISTANT":
                    await ctx.history.add(batch, idempotency_key=f"{thread}-{total}")
                    total += len(batch)
                    batch = []

    await asyncio.gather(*(one(t, m) for t, m in plan))
    return total


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--key", default="dev-key")
    p.add_argument("--tenant", default="default")
    p.add_argument("--user", default="heavy")
    p.add_argument("--threads", type=int, default=200)
    p.add_argument("--turns", type=int, default=40)
    p.add_argument("--low", type=int, default=1500)
    p.add_argument("--high", type=int, default=4000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--tools", type=int, default=0, help="tool calls per assistant turn")
    p.add_argument("--tool-chars", type=int, default=0, help="characters of each tool result")
    a = p.parse_args()
    start = datetime(2026, 6, 1, 9, tzinfo=UTC)
    began = time.perf_counter()
    async with MemoryClient(a.url, api_key=a.key, timeout=120) as client:
        n = await seed_user(
            client,
            tenant=a.tenant,
            user=a.user,
            threads=a.threads,
            turns=a.turns,
            low=a.low,
            high=a.high,
            seed=a.seed,
            start=start,
            concurrency=a.concurrency,
            tools=a.tools,
            tool_chars=a.tool_chars,
        )
    print(f"seeded {n} messages for {a.user} in {time.perf_counter() - began:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())
