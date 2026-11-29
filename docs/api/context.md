# Context: what goes into the prompt, and whether the answer followed from it

One call assembles everything relevant to this turn, ranked, deduplicated, inside a token budget,
with an evidence report saying what it could *not* find. That is the call an agent should be
making — `POST /v1/context`. The rest of this area exists for when you need a part of it: the
ranked items alone (`recall`), the conversation alone (`threads`/`messages`), a standing question
kept warm (a profile block with a `source_query`), or a check on the answer you produced (`verify`).

## One turn

```mermaid
sequenceDiagram
  participant A as Agent
  participant C as POST /v1/context
  participant R as Retrievers
  participant G as Grounding
  A->>C: {query, scope, token_budget?, window?, window_format?, conversation_token_budget?, tools?, format?}
  C->>R: conversation window · memories · document chunks · graph facts · summaries
  Note over R: audience-filtered in the store#59; memories: weighted RRF of BM25, two dense spaces and ColBERT arms, then session/speaker/time/period rules (ADR 0026)
  R-->>C: candidates
  C->>C: dedupe · rank · pack to the budget · render with citations
  C->>C: evidence report: required / satisfied / missing groups
  C-->>A: format=prompt: {bundle_id, rendered, token_estimate, evidence_status, tools?} · format=full: the same content as data
  A->>A: prompt the model with rendered
  A->>G: POST /v1/verify {answer, bundle_id} — did each claim follow?
  G-->>A: per-claim verdicts: supported · unsupported · contradicted · borderline
```

The evidence status is the part people skip and then wish they had not. `evidence_status` is
`COMPLETE`, `INCOMPLETE` or `INSUFFICIENT`: the service is telling you whether it found what an
answer to *this* question needs, and `format="full"` adds `missing_evidence`, the companion
passages that are not there. `INCOMPLETE` can come with no missing companion: the passage that
best answers the question did not fit the token budget itself, and the evidence notes say so.
The status is about long-term memory — memories, documents, graph facts — and never about the
conversation: the rendered heading says so
(`## Evidence status (long-term memory)`), and a follow-up the conversation answers ("where did
you get that?") is answered from the conversation whatever the status. Nothing raises on
`INSUFFICIENT` — there is no `require_evidence` flag — so check it yourself and, unless the
conversation answers it, say that you do not know rather than answer from a context that cannot
support it.

A context is answered within its deadline (`ContextSettings.ready_seconds`, a second inside the
read's 5 s; [ADR 0055](../adr/0055-a-context-answered-at-its-deadline-names-what-it-was-answered-without.md)).
A part that is not ready by then is cancelled, and the context comes back 200 with the rest and
`missing_sections`, the parts it was answered without, in this order:

| name | the part |
|---|---|
| `standing_rules` | the profile block of the user's rules and preferences that apply |
| `memories` | the memories ranked for the question, with their earlier values, graph facts and summaries; also named when only the follow-up search was cut and the first ranking is in the context |
| `knowledge` | the document passages ranked with them |
| `earlier_chats` | what the assistant answered in the user's earlier conversations |
| `tools` | the tool hints |

`missing_sections` is absent when the context is whole. `evidence_status` keeps its meaning and
is computed from what was read, with one rule: when `missing_sections` names `memories` or
`knowledge`, the read of memory for the question is incomplete, and `evidence_status` is
`INCOMPLETE` — never `COMPLETE`, and never `INSUFFICIENT` (nothing read is not nothing held).
Any other part missing (`standing_rules` alone, `earlier_chats`, `tools`) leaves it as read. The profile, the conversation and its summary, and the learned
skills are always waited for. Use what came and search memory for the rest (`memory_search`):
asking again for the same context costs the same time again, and the SDK does not (a timed-out
context call is not retried). A context answered without some of its parts is never cached.

## Routes

| Route | Purpose | SDK |
| --- | --- | --- |
| `POST /v1/context` | the context for this turn: rendered for a prompt (`format="prompt"`, the default) or the same content as structured data (`format="full"`); `window_format="messages"` gives the conversation window verbatim, for the caller to replay | `ctx.context(query, token_budget=…, tools=[names], window=…, window_format=…, document_ids=…, format=…, debug=…, conversation_token_budget=…)` |
| `POST /v1/recall` | ranked, scope-filtered items, no bundle assembly | `ctx.search(query, limit=…, kinds=[…], time_from=…, time_to=…, as_of=…, known_at=…, document_ids=…)`; kinds: `memory`, `chunk`, `summary`, `episode`, `message` (this conversation's messages, then the user's earlier ones: [past conversations](../guide/04-retrieval.md#past-conversations)) |
| `POST /v1/verify` | verify an answer claim by claim against the context it was given; with a run, recorded as the judge's RUN feedback | `ctx.verify(answer, bundle_id=…, run_id=…)` |
| `GET /v1/threads/{id}` | one thread, with its durable `summary` once it has one | `ctx.history.thread()` |
| `PATCH /v1/threads/{id}` | title and metadata (creates the thread when it does not exist yet) | `ctx.history.update(title=…, metadata=…)` |
| `DELETE /v1/threads/{id}` | soft-delete a thread, its messages and the documents only it held (no other live thread attaches them, no audience wider than the thread), with the graph facts and entities learned only from those documents: no read returns them again. Its grant ends too, so nothing kept for that conversation alone (a `THREAD` memory, the graph facts made from it) is read again from any thread; what the user said for themselves (`USER`) stays. A document another live thread still holds keeps its facts: its audience moves from the deleted thread to the live threads that hold it, and its passages and graph facts are read there | `ctx.history.delete()` |
| `POST /v1/messages` | append a batch of messages; `role: "EVENT"` is something that happened | `ctx.history.add([...])` |
| `GET /v1/threads/{id}/messages` | the window, newest page last | `ctx.history(limit=…, include_internal=…)` |
| `GET /v1/messages/{id}` | one message | `ctx.history.message(id)` |

## The two forms

Each form holds only what its reader uses, and nothing twice. Every number is in 0..1, a field
or list with nothing in it is absent, and ranking internals (the raw fusion score, which
retrievers found an item) are not sent: `debug=true` adds them as `diagnostics`.

**`format="prompt"`** (the default) is what an agent puts in front of its model:

```json
{
  "bundle_id": "6f1c0e2a9b",
  "rendered": "## Recent conversation\nUSER: …\n\n## Tools\n- erp-create_po: next step; amount = 700, cost_centre = 'CC-7'; missing supplier_id: erp-create_po needs 'supplier id': what should it be?\n\n## Memories\n- [m1] …",
  "token_estimate": 180,
  "evidence_status": "COMPLETE",
  "tools": [{"name": "erp-create_po", "confidence": 0.74}, {"name": "erp-get_budget", "confidence": 0.74}]
}
```

`tools` is there only when the request sent `tools`; a caller offers its model only those.

**`format="full"`** is the same content as data, for a caller that builds its own prompt. It
has no `rendered`: that would be the same content twice.

```json
{
  "bundle_id": "ee0d62d9ae",
  "evidence_status": "INCOMPLETE",
  "token_estimate": 277,
  "missing_evidence": ["PAGE11"],
  "conversation": {"thread_id": "thread-po", "messages": [{"id": "msg_…", "role": "USER", "text": "…"}]},
  "thread_summary": "Priya runs procurement for the Berlin office.",
  "profile": [{"block": "user", "text": "name: Priya"}],
  "skills": [{"id": "prc_…", "name": "order-supplies", "steps": ["erp-search_supplier", "erp-create_po"], "success_rate": 1.0, "runs": 3, "match": 0.83, "matched_by": "words"}],
  "tools": [{"name": "erp-create_po", "confidence": 0.74, "success_rate": 1.0, "next": true, "args": {"amount": 700, "cost_centre": "CC-7"}, "missing": [{"arg": "supplier_id", "question": "erp-create_po needs 'supplier id': what should it be?"}]}],
  "memories": [{"id": "mem_…", "text": "…", "relevance": 0.32, "observed_at": "2026-10-04T11:17:47Z", "subject": "user:u-priya", "dates": [{"text": "Last week", "date": "2026-09-21..2026-09-27"}], "sources": ["msg_…"]}],
  "knowledge": [{"id": "chk_…", "text": "…", "relevance": 0.61, "document_id": "doc_…", "page": 11, "section": "Results > Revenue"}],
  "graph_facts": [{"id": "rel_…", "subject": "Priya", "predicate": "works_at", "object": "Acme", "relevance": 0.4, "observed_at": "…"}],
  "summaries": [{"id": "sum_…", "text": "…", "relevance": 0.5}]
}
```

```python
prompt = await ctx.context("how did revenue develop?", token_budget=4000, tools=tool_names)
prompt.rendered, prompt.bundle_id, prompt.evidence_status, prompt.token_estimate
prompt.tools, prompt.tool_names  # the tools that fit, with confidence (only with tools=[...])

bundle = await ctx.context("how did revenue develop?", tools=tool_names, format="full")
bundle.memories, bundle.knowledge, bundle.graph_facts, bundle.summaries
bundle.conversation, bundle.thread_summary, bundle.profile, bundle.skills, bundle.tools
bundle.missing_evidence, bundle.insufficient  # evidence_status == "INSUFFICIENT"
```

**An earlier value is history, apart from the current evidence.** When a later statement of
the same user replaced a memory in another of their conversations and the service was not sure
enough to close it (ADR 0038), the memory is not among `memories`: it is in `history`
(`format="full"`, oldest first, each `"superseded": true`, at most four) and under "## Earlier
values (since replaced)" in `rendered`, after the current memories, with handles `h1`, `h2`...
It is no evidence for `/v1/verify`. It never comes alone: the statement that replaced it is in
`memories`, even when the search found only the old one. A memory the service was sure about is
closed and served only by a temporal read. A `search` result that is an earlier value carries
`"superseded": true`.

**What the assistant answered in an earlier chat comes with a question that points to one**
(ADR 0044). "What was that number you worked out on Monday?", "last time you said...", "I told
you..." (English, German, Spanish, Arabic and Hindi cue words), or a conversation's first question
that carries on from something ("And for the cotton one in that same colour?"): the user's memories hold their
own words, never the assistant's, so the best matching answers of the assistant in the user's
earlier conversations are added under "## Earlier conversations" in `rendered` and as
`earlier_chats` (`format="full"`: `id`, `role`, `text`, `thread_id`, `said_at`, `corrected`, and `steps`: the steps list of the turn it answered, each result as `result msg_...`):
at most three, each within half the best match's score, oldest first in `rendered`, each with
its date and weekday, its conversation and "the assistant said", and "corrected by the user's
next message" when it was. A long answer keeps its start and its end (1,000 characters). They
take at most half of what is left of `token_budget` after the pinned sections. When the
context still has room once its evidence is packed, a long answer is quoted where the
question's words fall instead (whole sentences, what is left out marked "…", up to 3,000
characters), and up to three further answers within the same share of the best are added,
read from further back (the newest 1,000 messages that share a word with the question, not
200); a context whose evidence fills its budget carries the section as it was. They are no evidence
for `/v1/verify` (an earlier answer is not proof), and only the user's own conversations of the
request's workspace are read, never a deleted one. Any other question reads nothing more. A
conversation the harness ran without memory (`without=["memory"]`, a temporary chat) was never
sent here, so it is never read.

**Nothing is shown twice.** A memory whose every source is a message the recent conversation
already shows, a sentence read out of a turn that is shown whole, and a `mentions` fact whose
object the shown text (the history included) already names, are left out of both forms. They stay in the bundle the service keeps under `bundle_id`, so `/v1/verify` and
the handles still see them.

The pinned sections — profile, thread summary, learned skills ([skills.md](skills.md)), tool hints, in that order — open
`rendered` and may take at most half of `token_budget` (in that priority); ranked evidence fills
the rest - but only evidence that clears the encoder's relevance floor: every ranked memory,
chunk and summary carries its dense similarity to the question as `relevance` (0..1), and one
under the floor (0.20 for the shipped multilingual encoder) is not packed, so a question the
store cannot answer comes back nearly empty instead of full of whatever ranked next
(`diagnostics.below_relevance_floor` counts them). Exact identifier hits and expansion
companions are exempt. When the question's best memory is close to it (a similarity of 0.40
or more), the next five ranked memories under the floor are packed after everything above
it: a question over several conversations is far from some of the turns that answer it. They are one indexed read each and run concurrently with retrieval; none of them calls
a model. `window=False` leaves the conversation window out, for a framework that keeps its own
history. The cache key includes the `tools` request.

A turn of the conversation the context is for, kept as said, is not repeated among the
memories when the conversation already carries it: it is in the window or the thread summary
covers it, or the caller keeps its own conversation (`window=False`). A turn past the window
that no summary covers (none is written without a model) comes back as a memory when it bears
on the question.

A line of `standing_rules` or `preferences` ends with when it was said, and what else a reader
needs to weigh it: `- Answer stock questions as a table. (said 2026-11-27, this conversation;
until 2026-11-30; earlier: Answer in prose., said 2026-10-02)`. `this conversation` is there
when the statement was said in the conversation the context is for (a line without it was
said in another); `until` when it was given for a period
([ADR 0049](../adr/0049-what-is-said-for-a-period-ends-with-it.md)); `earlier` when it
replaced another statement. The conversation's id is not printed: a search
(`/v1/recall`, `memory_search`) returns each item's source.

**The window as the conversation itself (`window_format="messages"`).** An agent whose
framework replays a conversation as messages — LangGraph, the OpenAI Agents SDK — takes the
window verbatim instead of as a `## Recent conversation` section: `conversation.messages`, oldest
first, each `{id, role, text}`, an `ASSISTANT` message with the `tool_calls` it made
(`{id, name, arguments}`) and each result as a `TOOL` message naming its call
(`tool_call_id`), and `rendered` leaves the window out. It is the thread as written, read from
the store: a message appended before the call is in it however far the worker is behind.

It is cut in **turns, in layers**: a turn is a `USER` message and everything after it up to the
next one — the tool calls made to answer it, their results and the answer. A follow-up about an
answer ("where did you get that?", "which steps did you take?") needs what was done, so every
turn that made calls comes with a **steps list**: the turn's question (`For "…" (2 calls):`)
and a numbered line per call — the tool, its arguments in short, and the facts the caller
recorded on its result (below). The steps lists are not messages: they are the context's
**run record**, a `## Run record` section of `rendered` saying they were written by the
harness, not by the model or the user (replayed as an `ASSISTANT` message, a model read the
list as its own claim and disowned it). A chat template that does not render tool calls still
shows them.
Each turn has three layers, each kept longer than the next: its steps list; its text (the
question and what the agent said); and the calls and their results themselves, from the newest
turn back while they fit (each result carries when it was fetched and its tool's age in `run_record`, for you to mark the
ones out of date). The messages form is cut by its budget alone: it reaches back over the
turns the thread's summary covers too. When it replays, from the thread's first message, every
message the summary was folded from (the visible ones with text), the summary would say them a
second time and `thread_summary` is left out; a window cut short of one keeps it. The budget is
`conversation_token_budget` (100-1000000 tokens; omitted: the service's 2,000), spent from the
newest turn back layer by layer: every turn's steps list (a turn without calls: its text) back
to the first that does not fit, then the turns' text from the newest back, then the turns'
calls and results from the newest back; at most 20 turns (`conversation_max_messages`). Short of space the
results go first and the steps lists last. The newest turn's question, answer and steps list
are always given, even when they alone are over the budget: `conversation.over_budget` is then
`true` (absent otherwise), and the caller trims them to its model's context with its own
library — LangChain's `trim_messages`, for one. A caller that keeps a run record writes its
facts with the turn, under `custom_metadata.run_record`, as plain values (custom metadata
nests two levels at most): on a `TOOL` result its `status`, `seconds`, `sources` (text),
`fetched` (when the call returned, ISO 8601 UTC) and `max_age` (the seconds its value stays
current), on the turn's last message the run's `status`, `seconds` and `approvals` (text); the
steps list says what is there and nothing else — the fetch time on the call's line, the one
place it is said, and `from step N` on a call whose argument an earlier result returned — and
each window message carries its own record as `run_record`. A recorded turn's steps list ends
with its evidence for "why" and "how sure": the calls that succeeded, the sources and how many
calls name each, the values out of date by now (past `max_age`), and a grade from those alone:
`high` (every call succeeded, a source named, nothing out of date), `low` (no call succeeded,
or the run failed), else `medium`. A tool call never comes
without its result nor a result without its call (a call left without its result, by a run
stopped between them, comes without the call; a result whose call is not in the window, without
the result). Size the budget from the model: its context window, less the system prompt,
`token_budget` and the reply. The window is the caller's to replay, so it takes no more of
`token_budget` than the default conversation share (2,000): a larger one never crowds the
memories out. Write the tool steps with the turn: the `ASSISTANT` message's `tool_calls` and
each result as an `INTERNAL` `TOOL` message with its `tool_call_id` (`POST /v1/messages`).

```python
found = await ctx.context(question, window_format="messages", conversation_token_budget=24_000)
if found.conversation is not None and found.conversation.over_budget:
    ...  # the newest turn alone is over 24,000 tokens: trim it before replaying it
```

`rendered` presents memory as evidence to weigh with ids to cite — not as instructions to follow.
That framing is deliberate: a retrieved passage is data, and an agent that treats it as a command
is one prompt-injection away from a problem.

## Reads call a model only when the tenant's policy says so

Whether a read consults a model is the tenant's model policy, `read_assist`
(`PUT /v1/model-key/policy`); a request cannot override it — there is no per-request
`use_llm`. Even then only the read uses the policy's `uses` name run (`context_check` on
`/v1/context`, `entity_resolution` on the graph route, `grounding_judge` for borderline
claims in `/v1/verify`); `query_expansion`
is still accepted in a policy and ignored (a warning is logged once), and goes with the next
contract version, and only when a model key can pay
([tenancy.md](tenancy.md)); the response header `X-Trellis-LLM-Tokens` says what the request
spent. Query decomposition was removed in 0.3.0. The pinned sections never call a
model: summaries, profiles and learned-skill titles are written in the background. With no key,
the deterministic path answers.

## A model checks what the context attaches from memory

A context is built by similarity, and what is near a request is not always about it. Where
the policy allows `context_check` (it does by default) and `read_assist` is on, each context
that is built is read once by the fast model before it is cached or sent: the request,
today's date, the end of the recent conversation, and what memory would attach, numbered.
The model names what does not help with the request, and the service removes those from
every place of the context that states them
([ADR 0048](../adr/0048-a-model-checks-what-a-context-attaches.md)).

| | |
|---|---|
| it can remove | lines of `standing_rules`, `preferences`, `about_user` and of the `user` block the profile job wrote; learned skills; memories; earlier values; graph facts |
| it cannot remove | a profile block a person or an agent wrote or edited; the conversation and its summary; earlier conversations' answers; document passages and their summaries; working memory |
| what goes with a removal | every place that states the same thing; a sentence listed on its own, with the turn that says it; the marks a removed rule made on tools (`forbidden`); the plan of a removed skill |
| it cannot | add, reword or reorder anything; store or forget anything |
| when it does not answer in 2.5 s (or what the read's deadline leaves), or not in the schema | the context is sent as built |
| what it costs | one model call for each context that is built; a cached context is not checked again |

`debug: true` shows what happened under `diagnostics.context_check`: `outcome` (`checked`,
`late`, `no_answer`, `no_time`), `listed`, `ms` and `dropped` (the section and the text of
each item removed). What must reach every context whatever a model says - an agent's defaults,
a hard rule - belongs in a profile block a person writes
(`PATCH /v1/profile/{block}`): the check never reads it. A tenant turns it off by leaving `context_check` out of its policy's
`uses`; a tenant whose stored policy lists its uses adds it to get the check.

## A context for an agent that searches on demand

`recall: false` (`ctx.context(query, recall=False)`) is for an agent that has the
`memory_search` tool and decides itself what to look up. The context then carries what stands
for every request and leaves what is ranked for this one to be asked for
([ADR 0051](../adr/0051-a-context-carries-what-stands-and-leaves-what-is-ranked-to-be-asked-for.md)):

| Carried | Left to a search (`/v1/recall`, `memory_search`) |
| --- | --- |
| the profile blocks | memories (`kinds: ["memory"]`) |
| the standing rules, preferences and what the person said of themselves that apply to the request | earlier values of a memory |
| the conversation window and the thread's summary | graph facts (`kinds: ["fact"]`) |
| the learned skills and the tool hints | document passages and summaries (`kinds: ["chunk", "summary"]`) |
| | what was said in earlier conversations (`kinds: ["message", "episode"]`, or `order: "newest"` / `"oldest"`) |

`evidence_status` keeps its meaning of "what memory holds for the query": `INSUFFICIENT`
says there is nothing to search for, anything else that a search is worth making. The memories
the build found are still what `/v1/verify` checks an answer against. Retrieval runs either
way (the standing sections and the tool hints read it), so this changes what a prompt holds,
not the read's latency. The two forms of a context are cached apart. The default (`recall:
true`) is the context as described above; an agent that answers from uploaded documents
should keep it.

## A context of the most related few

`recall: "related"` (`ctx.context(query, recall="related")`) is between the two: for an
agent that has `memory_search` and should answer from a small context when it holds the
answer ([ADR 0054](../adr/0054-a-context-of-the-most-related-few.md)). It carries what
stands, as above, and of what is ranked:

- the ten best-ranked memories, each with the memories read from the same message, and
  each turn with the turn it replied to and the reply to it (`before`, `after`: "speaker:
  text"; left out when the context shows that turn itself);
- the three best document passages, and the earlier conversations' answers;
- **What memory holds** (`held` in the full form): how many memories were found for the
  query, over which days, who said them (the ids `said_by` takes), the document passages, and
  how many are shown - "the rest is one memory search away", or "all of it".

The other memories and passages, earlier values, graph facts and summaries are left to a
search, as with `recall: false`; the memories left are still what `/v1/verify` checks an
answer against, and the three forms are cached apart.

## Verifying an answer

```python
report = await ctx.verify(answer_text, bundle_id=prompt.bundle_id)  # run_id= to record it on a run
print(report.supported, report.unsupported, report.contradicted, report.borderline)
print(report.per_claim_hallucination_rate, report.nli_provider, report.representative)
for verdict in report.claims:
    print(verdict.verdict, verdict.claim)  # supported | unsupported | contradicted | borderline
```

The cascade is deterministic first: citations are resolved, then an NLI head scores each claim
against its best premises, and a contradiction scan runs. Only the borderline band is a candidate
for a model, and only when the policy allows `grounding_judge` with `read_assist` on and a key
can pay. With a run (`run_id`, or the scope's agent run) the verdict is recorded as RUN feedback
from the service's own judge (`source="judge"`, pending until a tenant admin approves it —
[feedback.md](feedback.md)); `report.feedback_id` names it. This is the same endpoint the
harness's grounded judge uses before it is willing to spend anything on an LLM judge.

## Conversation

```python
thread = await ctx.history.update(title="Q3 planning")  # optional; messages also create one
await ctx.history.add(
    [
        ("USER", "Revenue was EUR 412 million in FY26."),
        ("ASSISTANT", "Noted — that's up 4% year on year."),
        {"role": "AGENT", "content": "plan: check the FY25 figure", "kind": "INTERNAL"},
    ]
)
for message in await ctx.history(limit=20):
    print(message.role, message.content[:60])
```

`history.*` needs a `thread_id` (without one, an agent run's messages go to the thread
named by its run id). `session_id` and `turn_id` are optional and are the application's
own ids when given: a `turn_id` belongs to the session that created it, and a session belongs
to a thread. Without them a message joins the thread's own session, a USER message opens the
thread's next turn and any other message joins its latest turn; the acknowledgement returns the
ids used. Without a turn the SDK sends a fresh idempotency key per call, so two identical
messages ("ok") are two messages. `remember`, `observe`, `recall` and `context` need none of
that — a tenant is enough.
Internal messages stay out of the window unless `include_internal=True`.

## A standing question, kept warm

```python
block = await ctx.profile.edit(
    "user.suppliers", source_query="Which suppliers does this team buy from, and on what terms?"
)
```

A profile block with a `source_query` is that question's answer. The `profile.query` job builds a
context for it in the scope that set it and writes the answer into the block (by the tenant's
model under the `summaries` use when a key is registered, the best evidence line by line
otherwise) — when the question is set and hourly after. Reading it is reading the profile: it is
pinned into every bundle and never generates text on the read path. `source_query=None` clears
the question and keeps the last answer.
