# ADR 0055: A context answered at its deadline names what it was answered without

Date: 2026-11-29. Status: accepted.

## Context

A context past the read deadline (5 s, `OVERLOAD.read_deadline_seconds`) was answered 504 with
`Retry-After: 5`, and the SDK sent it again: up to four attempts and three waits, 35 s or more,
and then no context at all (measured with the harness and the deadline lowered: four 504s, 16.5
s at a 0.25 s deadline). Each attempt did the same work again. What makes a context slow is a
part that grows with a user's history (the earlier conversations' read, ADR 0044, measured at
2-2.6 s for long chats), the ranking under load, or the tool hints; the profile, the
conversation and its summary are reads by key.

## Decision

1. **Answered with what is ready.** The build waits for the parts that can be slow until
   `ContextSettings.ready_seconds` (the read's deadline less the second it keeps for assembling
   and sending), then cancels what is still running - and waits until it has stopped, so
   nothing it started outlives the response - and answers 200 with the rest. The profile, the
   conversation and its summary and the learned skills are always waited for. The earlier
   conversations are waited for last, since only the assembly needs them.
2. **Named in a list, `missing_sections`, on both forms of `/v1/context`**, absent when the
   context is whole. Its names are the ones a caller already reads those parts under:
   `standing_rules` (the profile block), `memories` (with the earlier values, graph facts and
   summaries ranked with them; named too when only the follow-up search was cut), `knowledge`,
   `earlier_chats`, `tools`. The set is closed and written once (`context_bundle.MissingSection`,
   which the API's schema takes), and a test holds every name to the documentation.
3. **Not an `evidence_status` value.** A new value in an existing enum breaks every client
   that validates it (an older SDK, a harness pinned to one), and the status would stop
   meaning one thing: what memory holds for the question. It keeps that meaning, computed from
   what was read; the list says what was not read. A list also says which parts, which a single
   value cannot, and a caller that knows nothing of it is unchanged. One rule joins them: with
   `memories` or `knowledge` missing (the ranking, or the follow-up search, cut), the status is
   `INCOMPLETE`, never `COMPLETE` and never `INSUFFICIENT`. Computed from the nothing that was
   read it came out `INSUFFICIENT`, and a reader was told "memory holds nothing about this
   question - do not guess" beside the line saying memory was not read in time; one of the two
   was false, and the false one told the model to give up. Any other part missing leaves the
   status as read.
4. **Never cached.** A context answered without some of its parts is not kept for the next
   request (`_cacheable`), which is built again.
5. **The SDK does not send a timed-out context again** (`transport.ANSWERED_BY_DEADLINE`): it
   would take as long again. A context the service could not take (503, a refused connection)
   is still retried, as every other call's retries are unchanged.

## Consequences

- A context ready in time is the same, byte for byte (104 rendered contexts compared on a
  seeded store).
- The read deadline's 504 stays as the backstop for work that does not yield to the event loop
  (a long synchronous ranking step cannot be cancelled until it awaits), and for the other read
  routes (`/v1/recall`, `/v1/tools/hints`, the agent tools), which have no parts to answer
  without: a search is one ranking.
- A caller reads `missing_sections` and searches memory for what it names (`memory_search`).
