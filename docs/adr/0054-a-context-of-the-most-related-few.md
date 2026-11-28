# ADR 0054: A context of the most related few, with what memory found beside it

Date: 2026-11-28. Status: accepted; measured on LoCoMo conversations 0-1 (see Measurements).

## Context

`/v1/context` had two choices for what retrieval ranks (ADR 0051): all of it (`recall:
true`, about a hundred memories and some 5,000 tokens where one or two answer) or none
(`recall: false`, the agent searches). All of it matches the reader's ceiling on LoCoMo and
costs the tokens; none of it is small and leaves every answer to a search the model has to
think of, and the model does not know whether a search is worth making beyond the evidence
status.

## Decision

`recall` takes a third value, `"related"` (`demand.related`):

- **The most related few are carried:** the ten best-ranked memories, each with the memories
  read from the same message (the renderer's head), the three best document passages, and
  what the assistant answered in earlier conversations. The rest of what is ranked - the
  other memories and passages, earlier values, graph facts, summaries - is left to a search,
  kept as evidence an answer is checked against, and counted in the diagnostics.
- **Each shown turn comes with the turns around it** (`before`, `after`), as a search hit
  has them: one read, `search.turns_around`, shared with `memory_search`. A neighbour the
  context shows itself is not said again; one the reader may not read is not shown.
- **"What memory holds"** (`HeldView`, `held` in the full form): how many memories were
  found for the request, over which days, who said them (the ids `said_by` takes), the
  document passages, and how many are shown - "the rest is one memory search away", or "all
  of it". From the ranked set the build already has: no other read. It says nothing about
  the conversation itself (its message count, the previous conversation).
- **Cached apart**, like the other two; it works with and without a model (nothing in it
  calls one).

The size is a setting (`ContextSettings.related_memories`, `related_passages`) chosen by a
replay with no model: LoCoMo conversations 0-1, the 231 questions with gold turns, the store
without a model. Every gold turn attached: 61% at 3 memories, 77% at 10, 83% at 20, 85% at
30; with the neighbours, 70 / 82 / 86 / 87%; within one search in the question's own words,
96%. Ten is where a larger head stops paying for itself; what it misses is mostly an answer
spread over many turns, which a search finds.

Also: the marker of a model's reading is said once, in brackets, apart from the date and the
words - "(model-extracted, unverified) summary created 2023-09-13 Wed ..." - where it ran
into them ("unverified; source speaker summary created ...") and named no speaker.

## Measurements

MEASUREMENTS

## Consequences

- An agent asking for the few must be able to search (the harness asks for them only where
  the run offers `memory_search`), and is told when to: the counts say how much more there
  is.
- What the few miss and the model does not search for is not in the answer; lists spread
  over many conversations are where that shows.
