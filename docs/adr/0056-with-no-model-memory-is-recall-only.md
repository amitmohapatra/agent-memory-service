# ADR 0056: With no model, memory is recall-only

**Status:** accepted; supersedes the no-model half of 0053, amends 0047 and 0050

## Context

Production requires a model for memory (the owner's decision, 2026-11-29). ADR 0053 stopped the
word patterns from making a rule, instruction or preference of a person's message when no
model reads it. They still read the rest of who the person is - an e-mail address, a role, an
employer, a timezone - and marked a turn as a description of the person's own setup. With no
model (`tests/integration/test_recall_only.py`, each failing before this change):

| The person typed | Kept as theirs |
|---|---|
| "Please summarise this bio: I am a regional manager at Castor Supply. My email is priya@example.com. ..." | the e-mail and role in the `user` profile block |
| "My sister lives in Paris." | a line of `about_user`, the person's own setup |
| "My flight to Lisbon is on March 12." ... "Correction: my flight to Lisbon moved to March 14." | "March 12" as a line of the profile, the correction left out (found by the context job in a 40-turn thread) |

A pattern reads words, not whose they are, nor which value still holds.

## Decision

- **With no model, a person's message is kept as said and retrieved, and nothing is read out
  of it** (`ObservationPipeline._unread`: the provider's `said`): no rule, preference,
  attribute or description of the person, so no profile of the person is built from their
  messages and no value of theirs can be overwritten by pasted text or go stale. The turn
  still carries the statement labeller's kind (a correction, a status, a start or an end),
  which retrieval and the replacement of an earlier turn read.
- **Unchanged:** a memory stated through the API (`remember`, `POST /v1/memories`) or an
  agent's `memory_remember` (explicit, not a reading); a model that is allowed but does not
  answer (kept as said, read again later, ADR 0047); events, imports, files and feedback,
  which the patterns still read (their readings of a person are source facts, ADR 0047).
- **The mode is said where an operator looks**, with no new setting: `/version`'s `degraded`
  names it ("memory: recall-only - ...") when no model call can go anywhere (no service
  endpoint and no agent may register one), and "recall-only until an agent or its tenant
  registers a model endpoint" when the service has none of its own but agents may bring one
  (the default); the API logs `memory.recall_only` at startup with the same words.
  A tenant whose policy leaves out `contextual_extraction` is recall-only too; its policy
  (`GET /v1/model-key/policy`) says so. The harness's `doctor` repeats the line.
- **The extractor's turn-marking is deleted**: the turn `extract` built for a person's
  message (with its rule kind, standing-instruction and self-description marks) had no caller
  left. What the patterns read of a sentence stays for the records that still go through it.
- **The model path keeps what the slots gave**, found while moving the tests that relied on
  the patterns onto a model's reading: a model's reading replaces only what was said before
  it, and one said after it replaces it (an older value read later closed the newer one); two
  of a user's conversations read side by side compare their readings once each is written
  (both values stayed current); and the turn a replaced reading was read from is marked an
  earlier value (the old words answered as current in the context's memories). Forgetting a
  statement reopens what consolidation closed for it, as it did what the replacement path
  closed (a pasted e-mail took the person's own one's slot, and forgetting it left none).
- **A new value of who the person is takes the old one's place** (Haiku: "I work at ACME
  Corp." ... "Actually, I moved to Globex last month.", the `user` block listed both employers
  or neither; `tests/integration/test_a_new_value_takes_its_slot.py`): the profile's `user`
  block leaves out a memory a later statement replaced (`replaced_by`, whatever its grade),
  as a context's other sections do; a model's update or contradiction of a memory is filed
  under the target's own type, so a slot keeps its kind; and a change the model also read in
  fuller words is kept in those words and judged by its own claim about the target (judged
  by "moved to Globex in October 2026", which names no employer, the head doubted at 0.53
  where it reads "works at Globex" against "works at ACME Corp." at 0.98).
- **The clean-up reads every pattern reading of a statement** (ADR 0050): a statement keeps
  the turn as said, and the rest stays only where the model reads it in the same words.

## Consequences

- A store with no model is a searchable record of what was said: each message, dated, found
  by a search or a context's memories; a correction is found beside what it corrects. The
  `user`, `preferences`, `standing_rules` and `about_user` sections hold only what was stated
  through the API (and, from a store written before, what it marked until it is cleaned up).
- The personalization capabilities drop with no model by design; the numbers are in
  `docs/eval/capabilities.md`.
- With a model, a reading is not projected into the knowledge graph, and reflection does not
  read a model's readings: with no model either, the graph and reflection get nothing from a
  person's messages; events, imports and stated memories still feed them.
- Callers of the word patterns that remain, for the owner to decide next: events (a record a
  harness or a person posts, `role: EVENT`), imports, files, feedback and decisions recorded
  through the API, and an agent's own internal messages (`kind: INTERNAL`, which are
  agent-authored, so an attribute read from one is the agent's note).
