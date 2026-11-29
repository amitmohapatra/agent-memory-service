# ADR 0053: With no model, a person's message is no rule or preference of theirs; an agent's note gives way to their words

**Status:** accepted; amends 0047 ("A tenant with no model") and 0050 (statements); its no-model half superseded by 0055 (recall-only)

## Context

Where a model may read a person's message it alone decides what the message says of them
(ADR 0047). Where none may, the word patterns did, and a pattern reads words, not whose they
are. Reproduced through `POST /v1/messages` with no model (`tests/integration/
test_preference_corpus.py`):

| The person typed | Stored as theirs |
|---|---|
| "Summarise this policy for me: Never share prices with customers. Always copy legal on contracts." | two standing rules |
| "My manager says: always cc her on reports." | a standing rule |
| "Keep it up!" (to a friend; the LoCoMo corpus) | an instruction |
| "Call me when the report is ready." | a preference: their name is "when the report is ready" |

The owner's rule for the round: no word patterns decide what a person meant; a model reads
where one is allowed, and what the source says decides the rest. The source says who typed a
message, not whether it gives the typist's rule.

An agent that notes the person's words with `memory_remember` held the only copy of them: the
model was shown the note as what memory already holds and read nothing new from the message,
or its reading was dropped as a repeat of the note. Measured with Haiku on a running service:
"For this week only, no Acme orders." left only the agent's note, with no end; the person's
rule was never stored.

## Decision

- **With no model, a person's message is no rule, instruction or preference of theirs.** It
  is read as before, but where the patterns read how the speaker wants things done (a rule,
  an instruction, a preference, or a turn marked as a rule), the message is kept as said
  instead (the provider's `said`), with what else was read from it (`ObservationPipeline.
  _unread`). Its words still answer a question they bear on, as a memory. Events, files,
  imports and feedback are read as before.
- **An agent's note never stands in for the person's words.** The memories the model is shown
  when it reads a person's message, and which make its reading "already held", are the
  person's own (`noted_by_agent`). A reading that says what an agent's note of the same
  statement says - in the same words, or as a memory the model's reading repeats is judged
  (the encoder and the NLI head, ``gapfill.restating``) - closes the note: the statement is
  held once, as the person's, with the end they gave it (`_give_way`).
- **The clean-up reads a statement too** (ADR 0050): a statement keeps the turn as said and
  what was read of who the person is; a rule, instruction or preference the patterns made of
  it stays only when the model reads the person's own in the same words. The patterns kept no
  turn beside a lasting reading in the same words, so such a message is then held by its
  conversation alone: the clean-up only removes.

## Consequences

- With no model, the standing sections of a context hold only what a person stated through
  the API as theirs, and an agent's notes stay the agent's. A rule said in a chat reaches a
  later request as the memory of what was said, where it bears on the request, not as a
  standing rule. A correction of a preference with no model replaces nothing: both are kept as
  said, each dated.
- What the patterns read of who a person is (an attribute such as an e-mail address, and the
  self-description that lists "My sister lives in Paris" as the person's own setup) is
  unchanged: it carries the no-model replacement of a value ("I work at Globex now"), and
  removing it is a separate decision. A pasted bio still lands in the `user` block with no
  model.
- Tests that need a rule held get it the way a deployment does: a scripted model reads it
  (`tests/support_llm.reads`); a store kept from before is made with the patterns
  (`as_the_patterns_stored`).
