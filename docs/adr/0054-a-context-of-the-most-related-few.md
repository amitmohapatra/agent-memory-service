# ADR 0054: A context of the most related few, with what memory found beside it

Date: 2026-11-28. Status: accepted; measured on LoCoMo conversations 0-1 (see Measurements): within a few
points of everything ranked at a quarter of its memory tokens, not above it.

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

LoCoMo conversations 0-1 (304 questions, 233 real), the harness's agent (ReAct) with Haiku
answering and judging, the strict judge; memory tokens are the context's characters beyond
what an on-demand context carries, divided by four. A repeated arm moved 2.6 points
(86.3 -> 83.7), so read differences under about 3 points as noise.

| store | arm | real, strict | overall | memory tokens | searches/q |
|---|---|---|---|---|---|
| no model | everything ranked | 89.3 | 83.2 | ~5,450 | 0.06 |
| no model | related (10) | 87.6 (87.6 again, other note wording) | 81.6 / 83.2 | ~1,510 | 0.40 / 0.51 |
| no model | on demand | 88.8 | 84.2 | 0 | 2.02 |
| model | everything ranked | 89.3 | 83.9 | ~6,240 | 0.07 |
| model | related (10) | 86.3, 83.7 | 82.9, 79.6 | ~1,470 | 0.58 |
| model | related (20) | 83.7 | 78.6 | ~2,510 | 0.40 |
| model | on demand | 86.3 | 80.9 | 0 | 2.04 |

The whole conversation in the prompt scored 89.3 for this reader (ADR 0052's round). Read
by hand against the conversation (LoCoMo's own gold errors and dated ranges the judge failed
counted right): everything ranked, model's store, 91.8; related, 89.3. What related loses
is the answer spread over many turns that the model did not search for (lists of events,
"what has she painted", "what do they share"); twenty memories did not recover it. Neither
store is measured after ADR 0053 (the no-model store was built before it).

## Consequences

- An agent asking for the few must be able to search (the harness asks for them only where
  the run offers `memory_search`), and is told when to: the counts say how much more there
  is.
- What the few miss and the model does not search for is not in the answer; lists spread
  over many conversations are where that shows.
