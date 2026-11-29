"""The shards of a test selection partition it: every test the selection collects is in exactly
one ``TEST_SHARD=i/n`` shard (``tests/conftest.py``), so a test that no shard runs cannot pass CI
unseen.

    python scripts/check_shards.py N -- PYTEST_ARGS...

Collects the selection whole and each of its N shards (``--collect-only``, all at once), then
fails when the shards' union differs from the whole or two shards share a test.
"""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def collected(args: list[str], shard: str | None) -> set[str]:
    env = {key: value for key, value in os.environ.items() if key != "TEST_SHARD"}
    if shard is not None:
        env["TEST_SHARD"] = shard
    done = subprocess.run(  # noqa: S603 - this interpreter's pytest, the arguments make passes
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        sys.exit(f"collecting shard {shard or 'whole'} failed:\n{done.stdout}\n{done.stderr}")
    return {line for line in done.stdout.splitlines() if "::" in line}


def main(argv: list[str]) -> int:
    shards = int(argv[0])
    args = argv[2:] if argv[1:2] == ["--"] else argv[1:]
    names = [None, *(f"{i}/{shards}" for i in range(1, shards + 1))]
    with ThreadPoolExecutor(len(names)) as pool:
        whole, *parts = pool.map(lambda name: collected(args, name), names)
    problems = []
    union: set[str] = set()
    for i, part in enumerate(parts, 1):
        shared = union & part
        if shared:
            problems.append(f"shard {i}/{shards} repeats {len(shared)}: {sorted(shared)[:5]}")
        union |= part
    if missing := whole - union:
        problems.append(f"in no shard, {len(missing)}: {sorted(missing)[:5]}")
    if extra := union - whole:
        problems.append(f"only in a shard, {len(extra)}: {sorted(extra)[:5]}")
    if not whole:
        problems.append("the selection collects no test")
    sizes = ", ".join(str(len(part)) for part in parts)
    print(f"{len(whole)} tests; {shards} shards of {sizes}")  # noqa: T201 - the script's output
    for problem in problems:
        print(problem, file=sys.stderr)  # noqa: T201
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
