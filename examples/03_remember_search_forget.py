"""03 · Memories: what the service learns, what you state, how a fact changes, and recall.

A user message is kept as it was said, in the background; with a model the service also reads
what it says of the user ("my timezone is ..."), and with none it reads nothing (recall-only,
ADR 0055). ``remember`` states a memory directly. When a fact changes, the old one is superseded, not
deleted: it stays readable in a temporal view and is never served as current. ``search``
(``POST /v1/recall``) returns ranked items without assembling a bundle, and ``forget`` takes
one out of everything.

    uv run python examples/03_remember_search_forget.py
"""

from __future__ import annotations

import asyncio

from _support import run_id, service


async def main() -> None:
    async with service() as svc, svc.client() as memory:
        ctx = memory.bind(user_id=f"u-{run_id()}", thread_id=f"thr-{run_id()}")

        # kept as said (the job ran inline, so it is there when this returns); this example
        # runs with no model, so nothing is read from it
        await ctx.history.add([("USER", "My timezone is Europe/Berlin.")])
        # stated directly, verbatim
        preference = await ctx.remember(
            "Always answer in British English.", memory_type="PREFERENCE"
        )
        task = await ctx.remember("The brief is due on Friday.", memory_type="TASK")

        memories = [m async for m in ctx.advanced.memories.iter()]
        for m in memories:
            print(f"{m.memory_type:<11} {m.temporal_status:<10} {m.content}")
        assert any(m.content == "My timezone is Europe/Berlin." for m in memories)

        # a fact changes: the new version is current, the old one is closed and kept
        moved = await ctx.update(task.memory_id, "The brief is due on Monday.", reason="moved")
        old = await ctx.advanced.memories.get(task.memory_id)
        assert old.temporal_status == "SUPERSEDED" and old.superseded_by == moved.memory_id
        print("superseded:", task.memory_id, "->", moved.memory_id)

        items = await ctx.search("when is the brief due", kinds=["memory"])
        print("recall:", [(i.kind, i.text) for i in items[:3]])
        assert any("Monday" in i.text for i in items)
        assert not any(i.id == task.memory_id for i in items), "a superseded fact is not served"

        await ctx.forget(preference.memory_id)
        left = {m.memory_id async for m in ctx.advanced.memories.iter()}
        assert preference.memory_id not in left
        print("forgotten:", preference.memory_id)


if __name__ == "__main__":
    asyncio.run(main())
