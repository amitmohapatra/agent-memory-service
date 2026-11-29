# Changelog

What changed in the service (`trellis-memory-service`) and its SDK (`trellis-memory`), newest
first. The service and the SDK carry separate versions ([versioning.md](docs/versioning.md));
each entry says which one moved. Decisions behind each change are in the
[ADRs](docs/adr/README.md).

## Unreleased

### Changed (service): with no model, memory is recall-only (ADR 0056)

- **A person's message with no model is kept as said and retrieved, and nothing is read from
  it** - no e-mail, role, employer, timezone or description of the person either, on top of
  the rules and preferences ADR 0053 stopped. No profile of the person is built from their
  messages: a pasted bio's e-mail was the person's, "My sister lives in Paris" their setup,
  and "my flight is on March 12" stayed a profile line after they corrected it. Production
  needs a model; `/version`'s `degraded` and the startup log (`memory.recall_only`) say when
  the service runs without one.
- **The model path keeps the said order and the slot's one value.** A model's reading
  replaces only what was said before it (an older value read later closed the newer one);
  two of a user's conversations read side by side compare their readings (both values stayed
  current); the turn a replaced reading was read from is marked an earlier value (its old
  words answered as current).
- **Forgetting a statement reopens what consolidation closed for it**, as it did what the
  replacement path closed: a pasted e-mail had taken the person's own e-mail's slot.
- **A new value of who the person is takes the old one's place.** The `user` block leaves
  out a memory a later statement replaced (an earlier value is no line of it); a model's
  update keeps the type of what it updates ("works at Globex", typed a fact, left the block
  with no employer); and a change kept in the model's fuller words is judged by its own claim
  (the old employer stayed current at the head's 0.53 for "moved to Globex in October 2026").
- **The clean-up reads every pattern reading of a statement**: an attribute too stays only
  where the model reads it in the same words.

### Changed (service, SDK 0.6.18): a context answers with what is ready at its deadline (ADR 0055)

- **A context that reaches its deadline is answered 200 with the parts that are ready**,
  instead of the read deadline's 504, which a client retried after its 5 s `Retry-After` to the
  same cost: a context over 5 s cost a caller 35 s and then nothing. The deadline
  (`ContextSettings.ready_seconds`) is the read's 5 s less the second a read keeps for what
  follows. The profile, the conversation and its summary and the learned skills are always
  waited for; the parts that can be slow are cancelled at it, and waited for until they have
  stopped.
- **`missing_sections` (new, optional, both forms) names what it was answered without**:
  `standing_rules`, `memories`, `knowledge`, `earlier_chats`, `tools`; absent when the context
  is whole. `evidence_status` keeps its meaning, computed from what was read: a list, not a
  new status value, so a client that validates the status is unchanged.
- **A context answered without some of its parts is never cached**: the next request for it is
  built again.
- **A context ready in time is unchanged**, byte for byte (104 contexts compared on a seeded
  store).
- SDK: `PromptContext.missing_sections` and `ContextBundle.missing_sections`. A context call
  that times out (the client's timeout, or the service's 504) is not sent again: it would take
  as long again (`transport.ANSWERED_BY_DEADLINE`). A context the service could not take (503,
  a refused connection) is still retried, and every other call's retries are as they were.

### Changed (service): the thread's turns come before the learned skills and tools

- **The rendered context prints the profile, the conversation summary, the thread's own turns
  (`## Recent conversation`, then `## Run record`), then the learned skills and the tools, then
  what memory found**; the turns used to come after the skills and tools. Same sections, same
  words, same token count; the full form is unchanged.

### Fixed (service): a context that leaves out the best passage for its budget is INCOMPLETE

- **When the best-ranked passage that needs companion evidence does not fit the token
  budget, the context is `INCOMPLETE`**, and its notes say the best-ranked passage was left
  out; it used to read `COMPLETE` as soon as a lower passage with its companions fitted, and a
  harness then told its model nothing was missing. `missing_evidence` still lists only the
  companions that are not there, so `INCOMPLETE` can come with none. A lower-ranked passage
  left out is as before. The budget a caller gives is now what the context prints (the
  legend, headings, handles and pointer lines counted), and the reported estimate is the
  rendered text's.

### Fixed (service): the earlier-chat read no longer grows with the length of a user's chats

- **The words of a question are compared with the newest messages until enough match**,
  not with every message of the user's hundred newest chats before they are sorted: the
  read behind the context's "Earlier conversations" (ADR 0044) and a `memory_search` that
  reads messages. Each message's text is lowered once, not once per word, and the section
  reads each message's words once. Same messages, same order, same context (compared byte
  for byte on a seeded store of 200 chats). Measured on a user with 200 chats of 40 turns
  of ~11,000 characters: the section went from 1.9-2.5 s to 0.85-1.05 s, and on turns of
  ~2,800 characters from 0.34-0.60 s to 0.11-0.24 s.

### Added (service, SDK 0.6.17): a found message says when it was said and whether it is from here

- **`said_at` and `here` on a message `memory_search` returns** (by time or by its words;
  SDK `SearchItem.said_at`, `SearchItem.here`): when it was said, to the second, with its
  zone (RFC 3339), beside `observed_on`; and `true` when it is from the conversation the
  search is made from, `false` when from another, absent when the search names none. With
  two conversations open, "what was my previous question?" got both conversations' messages
  with only their day: one Haiku run of two answered with the other conversation's question,
  and the agent made a second call (`past_result`) to learn a message's time.

### Fixed (service): a model's reading typed a belief comes as the turn it was read from

- **A reading is told by its evidence, not its type** (`is_derived`): what the model read
  from one message and typed a belief ("Melanie loves pottery and finds it relaxing") was
  taken for a memory derived from memories, stamped derived, and never folded into its turn
  (ADR 0052). On the model's LoCoMo store, 529 of 3,309 items on the first search pages were
  such readings, 361 of them with their turn kept but not on the page; after the fix, 169,
  166 of which have no turn kept. A search page and a context now hold the turn once, and the
  freed places go to the next-ranked items. The free replay of the context's gold coverage
  is unchanged (every gold turn within the ranked list: 95.2% before and after).
- **A relative date does not reach back across a break in the sentence**: "Note 16: today"
  was read as "16: today" and rendered "(16: today = ...)"; the part after the colon or comma
  is the mention when it names the same day alone.

### Changed (service): `memory_search` returns the best page, and pages on (`offset`)

- **Without `k`, the best 20** (each turn with the turns around it), not everything ranked:
  `offset` reads the next page of the same search, and `k` (up to 100) widens it; the tool
  says a full page means there is more. A search returned a hundred items, some 5,700 tokens,
  a second copy of the pushed context: replaying an on-demand agent's own searches on LoCoMo
  (conversations 0-1, the model's store), every gold turn came back for 91% of questions and
  the answers were still 3 points under push, reading twice its tokens; its best 20 held every
  gold turn for 85%. On the 57 questions where the arms disagreed, on demand went from 37 to
  41 right reading 18,400 tokens a question instead of 29,100 (push: 44, 16,000).

### Added (service, SDK 0.6.16): a context of the most related few (`recall: "related"`)

- **`recall` takes `"related"`** beside `true` (everything ranked) and `false` (nothing
  ranked, ADR 0051): the context carries the ten best-ranked memories (each with what was
  read from the same message), the three best document passages and the earlier
  conversations' answers, and leaves the rest to a search, kept as evidence an answer is
  checked against. Ten was chosen by a replay with no model (LoCoMo conversations 0-1, 231
  questions with gold turns): every gold turn attached for 77% at ten memories against 85%
  at thirty and 61% at three; with the neighbours below, 82%; within one search, 96%.
  Everything ranked was about a hundred memories, some 5,000 tokens, where one or two answer.
- **Each shown turn comes with the turns around it** (`before`, `after`: the turn it replied
  to and the reply, "speaker: text"), as a search hit has them (`search.turns_around`, one
  read shared with `memory_search`), but for a turn the context shows itself. The legend says
  what they are.
- **"What memory holds"** before the memories: how many memories were found for the request
  and over which days, who said them (the ids `said_by` takes), the document passages, and
  how many are shown - "the rest is one memory search away", or "all of it". In the full
  form, `held`. It states nothing about the conversation itself (its messages, the previous
  conversation).
- SDK: `context(recall="related")`; `Recall` names the three choices.
- Measured (LoCoMo 0-1, Haiku, harness agent, strict judge, real questions; ADR 0054): with
  the model's store 86.3 and 83.7 (two runs) against 89.3 for everything ranked, at about a
  quarter of the memory tokens (~1,470 against ~6,240); without a model 87.6 against 89.3.
  Not above everything ranked: what it loses is answers spread over many turns the model
  did not search for.
- **The marker of a model's reading stands apart**: "(model-extracted, unverified) summary
  created 2023-09-13 Wed ..." where it ran into the line ("unverified; source speaker summary
  created ...") and named no speaker.

### Changed (service): a person's preferences hold only what they stated (ADR 0053)

- **With no model, a person's message is no rule, instruction or preference of theirs.**
  Where the word patterns read one, the message is kept as said instead, and still answers a
  question its words bear on. A pasted policy ("Never share prices with customers"), "My
  manager says: always cc her on reports", "Keep it up!" said to a friend and "Call me when
  the report is ready" (a name preference) each became the typist's own.
- **An agent's note never stands in for the person's words.** The model reading a person's
  message is shown their own memories, not an agent's `memory_remember` notes, and a reading
  that says what such a note says closes it. "For this week only, no Acme orders" noted by
  the agent first was kept only as the note, with no end (measured with Haiku); it is now the
  person's rule, ending with the week.
- **The clean-up (`tools/clean_up.py`) reads a statement's pattern rules too**: a rule,
  instruction or preference the patterns made of a statement stays only when the model reads
  the person's own in the same words. On a statement it forgot nothing before.

### Changed (service): a context says how to read what it shows

- **A legend before the memories** ("How to read memory"): what each handle is (`[m1]` a
  memory, `[s1]` a summary, `[d1]` a document passage, `[h1]` an earlier value), what a memory
  line holds (the day it was said, who said it, what was said) and what each marker shown
  means (worked-out dates and `a..b` ranges, "model-extracted, unverified", "summary created",
  "earlier value, since replaced") - only for what that context carries, from the table that
  makes the handles. None of it was explained; a model had to guess what "[h1]" was.
- **A context line names its speaker by the rule a search item uses** (`speaker_of`): an
  agent's reply is `assistant`, not the id of the user it answered.

### Changed (service): `memory_search` keeps one speaker's words in a ranked search too

- **`said_by` takes another person's id** (as items name them in `speaker`) as well as
  `user` and `assistant`, and applies to a ranked search, not only one by time: the subject
  is filtered in the store before ranking, and each item is checked by its speaker. A
  conversation of two people about one thing gave one's words to the other, and the agent
  could not ask for one person's alone. By time (`newest`, `oldest`) it stays `user` or
  `assistant`.

### Changed (service, SDK 0.6.15): a found memory says the dates it names; a fetched turn keeps them

- **`dates` on a search item** (`memory_search`, `/v1/recall`; SDK `SearchItem.dates`): the
  relative dates the text names, resolved against the day it was said ("yesterday =
  2023-05-07"), as a context line prints them. An agent searching on demand worked them out
  itself from the day alone.
- **A turn fetched by id keeps its resolved dates** (what a model's reading finds, a
  replacement, a derived memory's source): the context printed "(yesterday = ...)" for a turn
  the search found and nothing for the same turn fetched. One formatter for both
  (`domain.memory.resolved_dates`).

### Changed (service, internal): one definition of each turn category

- `verbatim_turn`, `referred_turn` and the set of both are defined once
  (`domain.memory.VERBATIM_TURN`, `REFERRED_TURN`, `KEPT_AS_SAID`); the ranking, the context
  builder and checks, the memory pipeline, the indexer and the maintenance tools named their
  own copies in five constants and twenty literals. The turn lookups share one statement, and
  the search tool's limits come from the settings they mirror (`memory_recall_k`, the
  context's token budget).

### Changed (service): the turn lookups read indexes (migration 0041)

- **`ix_memories_turn_messages`** (GIN over the message and observation ids a live turn
  keeps) and **`ix_memories_turn_replies`** (the turn a live turn replies to): a search's
  neighbours and what a model's reading finds (ADR 0052) looked turns up inside JSON no
  index covered, reading every live turn of the tenant per search. Built online
  (`CREATE INDEX CONCURRENTLY`).

### Changed (service, SDK 0.6.14): a search says who said each item and returns what a context would carry

- **`speaker` on a search item** (`memory_search`, `/v1/recall`; SDK `SearchItem.speaker`):
  the person's id, or `assistant` for an agent's reply, as a context line names them. An
  agent searching on demand gave Melanie's "I'm a fan of Bach and Mozart" to Caroline and
  said why: "the entry doesn't name the speaker".
- **`memory_search` without `k` returns what memory ranks for the request, as deep as a
  context carries it** (up to 100 items, within 32,000 characters with the turns around
  each); `k` only narrows (at most 100, was 20; the default was 8). On LoCoMo, an agent
  searching on demand saw 20 lines in two searches where the pushed context carried a
  hundred, and found every piece of a many-part answer for 49% of questions against 81%.

### Changed (service): what a model read from a message finds the message (ADR 0052)

- **A reading found without its turn comes as the turn kept as said**, in the reading's
  place, and a context shows the message as said rather than its readings. A context with
  the model on carried 32 readings in 136 lines ("model-extracted, unverified"), three of
  them one thing said twice, while the turns that said them whole were left out; and
  `said_once` dropped a turn when a reading of it was shown, the opposite of ranking's rule.

### Added (service, SDK 0.6.13): a found turn comes with the conversation around it

- **`before` and `after` on a search item** (`memory_search`, `/v1/recall`; SDK
  `SearchItem`): for a turn of a conversation, the turn it replies to and the reply to it
  (speaker: text), as a reader of the conversation has them - only those the reader may
  read. An agent searching on demand got isolated lines ("We went to the Tate Modern
  together.") where the attached context had the conversation.

### Changed (service): the memory tools say what each kind and option gives

- **Every memory tool describes when to use it and when not, what it returns, and every
  argument and value** (each search kind, memory kind, scope and order) with what it gives;
  a test holds each value to being explained. `memory_search` says to search for each piece
  of a several-part request, and to ask the agent's own tools for what can change now.
- **`memory_remember` takes `valid_to`:** a note for a period ("this week only") ends with
  it - the note's expiry, retired by the hourly expiry (ADR 0049). It also says that what
  the person says is kept on its own, so the agent does not store it a second time.

### Added (service, SDK 0.6.12): an agent searches beliefs

- **`kinds: ["belief"]`** on `memory_search` and `/v1/recall` (SDK `SearchKind` gains
  `"belief"`): what memory concluded about a person from what was said, current values only,
  and only those a reader may see (a belief citing a memory hidden from the reader is hidden
  too). A context no longer carries beliefs, so a search is how an agent reaches them.

### Changed (service): the context is the agreed sections, each statement once

- **No People section and no beliefs in a context:** a person's beliefs are still written and
  searched (`kinds: ["belief"]`), but a context no longer pins a page per person or adds
  recalled beliefs under `## Summaries`. They said again what the profile and the memories
  said ("Priya runs allocation for the Northeast district" five times in one context).
- **One of a message kept as said and what was read from it:** where a model's reading of a
  message is shown (as a memory, or as a dated profile line), the message itself is not shown
  again; where word patterns cut a sentence out of a message that is shown, the sentence is
  left out (the message says it, with what was said around it). A profile `field: value`
  line states its value, so the memory with the same words goes too.
- **Profile rules, preferences and setup are the asker's own:** read only from what they said
  for themselves or wrote, never from what another person made readable to the tenant (a
  shared conversation listed one speaker's "Keep it up!" as whoever asked's rule).
- **A tool call in the recent conversation is the step it took:** `ASSISTANT: called
  stock_level(sku="SKU-2210", store="Boston")`, where an empty `ASSISTANT:` line said nothing.
- **The LoCoMo scorer runs again:** it named its judge with a `model_for` the model client no
  longer has, and stopped on the first row; it now asks the client (`resolve_model`), and a
  test holds it to the client's real interface.

### Changed (service): the prompt form carries what the model needs, dated, and nothing it has

- **Recent conversation is timed:** the day on a line of its own when it changes, each
  message with the time it was said (UTC). A window message carries `said_at`.
- **No `## Facts` lines:** a fact says what the memory it was read from says; the structured
  form keeps them, and a search asks for them (`kinds: ["fact"]`).
- **`## Tools` says only what the tool list does not:** argument values already known, the
  ones missing with the question to ask, the next step, a step a rule forbids. No tool by name
  alone, no confidence numbers; a learned skill spells out its own steps.
- **This conversation's own turns are not repeated as memories:** only the ones it already
  carries are left out: those in its window and those its summary covers, or all of them for a
  caller that keeps its own conversation (`window: false`). A turn past the window that no
  summary covers comes back as a memory when it bears on the question. What was read from
  any turn, and every other conversation's turns, still come.
- **No summary written without a model:** pieced together from the turns it was the turns
  again; the window carries the latest, a search the rest.
- **An identifier's digits are never an amount:** "SKU-22" filled a price of -22 (a currency
  code counts only standing apart from the number, "EUR 1,200").

### Changed (service): a context says each statement once, one line each

A context could carry one statement three ways: as a memory, as a graph fact read from it
("[f3] u1 prefers answers as a table ..."), and as a profile line; it carried the graph's
bookkeeping ("u1 mentions Priya"); and turns kept as said were gathered under one header
("user:u1 - said (source statements):") as if "said" were a slot, so unrelated sentences
read as values of one thing. Now a fact read from a memory the context carries, or whose
words a line of it holds, is not shown again; bookkeeping facts are left out, as a search
leaves them out; and a turn as said is its own line. Values of a real slot ("went to",
"likes") are still gathered, which LoCoMo's multi-hop questions need (ADR 0024).

### Fixed (service): an event or a file never becomes the person's rule, preference or profile line

What was read from an event ("Never call the customer after 6pm", posted with `role: EVENT`)
or a file could be stored as the person's standing rule, preference or profile fact: the
reading went by the words. The source decides now: only a person's own words make their
rules, preferences and profile; what a record says is kept as what happened (a fact).

### Removed (service): the Hindsight extraction preview

An optional Hindsight server could read a person's English messages in place of the model
(`MEMORY__HINDSIGHT__*`, the `[hindsight]` extra). It ran on a model of its own, so it helped
no deployment without one, and it was in no test or benchmark that is run. Removed: its
adapter, settings, extra and tests. A person's message is read by the model allowed for the
tenant (ADR 0047), or, with none, as before.

### Changed (service): an agent replaces a whole profile block only after it has read it

`profile_edit` with an empty `old` replaced a block whatever it held, and a context no longer
carries a block's every line. On a block that holds text it is now refused, and the refusal
shows the text (`details.text`); the agent passes the text it replaces. A block that holds
nothing is written as before.

### Changed (service): the profile says who the person is; their rules and preferences come where they apply, once

The stored `user` block, sent with every context, was composed from every rule, preference
and fact the person stated. A preference that applied was then in the prompt three times
(the `preferences` section, the block, a ranked memory), and a rule about something else went
with every request. The block is now composed only from what says who the person is (name,
role, team, place); their rules and preferences reach a context only where they apply
(`standing_rules`, `preferences`), dated. A ranked memory a profile line already states word
for word is not listed again (it stays evidence an answer is checked against). A block a
person or an agent edited is kept as written. Blocks stored before change at their next
refresh.

### Added (service; trellis-memory 0.6.11): only what a person types in chat becomes their memory

Everything posted as a USER message was read as the person's words. An application posts
more than the person types: a UI service's action ("always use Retail-Store"), a WebMCP
page's tool call, a form, a harness notification, a scheduled run's stored task sent every
time it fires. Each became the person's rule, preference or profile line. A message now says
who put its words together: `origin` is `person` (typed in the chat, the default), `app` or
`schedule`. Only a person's own message is read for their memory; the others are kept in the
conversation as posted (its window, a search of its messages) and teach nothing about them.
The SDK's `Message.origin` (trellis-memory 0.6.11) sends it only when it is not `person`. Messages stored before this
carry no origin; what was made of them is for `tools.clean_up` (ADR 0050).

### Added (service; trellis-memory 0.6.10): a learned skill says how closely its task matches the request

A learned skill is offered when its task is close to the request, and the closeness was
thrown away: sales steps offered for an allocation request looked exactly like a skill
learned for it. Each skill of a context now carries its match - `match` (0..1) and
`matched_by`: `words` (the share of the task's words the request has) or `meaning` (the
encoder's cosine alone, when no word names it: the weaker match). Its line says so:
`(worked 75% of 4 runs; task match 0.83)`, or `task match by meaning only 0.41`. The two are
not one scale, so the number is read with what it measures. `tool_search`'s plan, offered for
no request of its own, carries none. The SDK's `SkillView` has both fields (trellis-memory
0.6.10).

### Added (service): a rule or preference says when it was said in this conversation

A standing line said when it was said, not where: a rule given an hour ago in this
conversation and one given weeks ago in another were the same line, and a model asked "what
did I tell you in this chat?" could not tell them apart. A line of `standing_rules` or
`preferences` whose statement was said in the conversation the context is for now says so:
`(said 2026-11-27, this conversation)`. A line from another conversation is unchanged. A rule
follows its user and is indexed under no conversation, so the mark is read from the message
the statement was read from (one indexed read, for the lines shown, when the context has a
conversation). The context check and `listed_rules` read the statement as before.

### Added (service; trellis-memory 0.6.9): a context for an agent that searches on demand

A context was all or nothing: everything retrieval ranked near the request came with it, or
(the caller not asking for one) no profile, rule or preference came at all. `/v1/context`
takes `recall`: `true` (the default) is the context as it was; `false` is for an agent that
searches memory itself. It then carries what stands for every request - the profile with
the rules and preferences that apply, the conversation and its summary, the learned skills
and the tool hints - and leaves out what is ranked for this one: memories, earlier values,
graph facts, document passages and summaries, earlier conversations' answers. Each of those
is a kind `/v1/recall` and the `memory_search` tool return. `evidence_status` still says
whether memory holds something for the query (`INSUFFICIENT`: nothing to search for), and
the memories found are still what `/v1/verify` checks an answer against. The two contexts
are cached apart. The SDK's `context()` takes `recall` (trellis-memory 0.6.9)
([ADR 0051](docs/adr/0051-a-context-carries-what-stands-and-leaves-what-is-ranked-to-be-asked-for.md)).

### Added (service): a clean-up of what was stored before a model read messages

Reading new messages with a model (ADR 0047) changed nothing about what was stored before:
a skill's text pasted into a chat was still its user's standing rule, "for now skip the
consent stage" still a memory in every later conversation. `python -m
memory_service.tools.clean_up --tenant <id> [--user <id>] [--before <day>] [--limit N]
[--apply]` reads the stored messages again with the model, as ingest now would, and forgets
what the word patterns made of the ones it says are a request or shared material - the turn
as said, and the rules, preferences and attributes read from it - the way a person's own
"forget this" does: the profile is rebuilt and a rule the forgotten one had replaced holds
again. What the model itself reads from the same words stays (a rule given inside a
request). Without `--apply` it only reports. It only removes; a message the model does not
answer for is left as it is and counted
([ADR 0050](docs/adr/0050-what-was-stored-before-a-model-read-messages-is-read-again.md)).

### Added (service): what is said for a period is kept until its last day, and no longer

"For today only, use the outlet channel" was either kept for good (no model: the patterns
read no end) or not kept at all (a model reading it as an instruction for the moment). The
model's reading of a message now names the last day of a rule, preference or plan the speaker
limits to a period (`until`); the day is checked in code (a day, on or after the day it was
said), the memory expires when the next day starts, the standing sections leave it out from
that moment and its line says so: `(said 2026-11-27; until 2026-11-27)`. A search returns a
memory's `valid_to`, which the sections read. An instruction for now with no period named is
still not memory. No model: as before
([ADR 0049](docs/adr/0049-what-is-said-for-a-period-ends-with-it.md)).

### Added (service; trellis-memory 0.6.8): the knowledge graph's facts, on demand

A context shows graph facts only when its question names something the graph holds, and a
search returned none at all: `/v1/recall` and the `memory_search` agent tool read the index,
and a fact is no record of it. `kinds` now takes `fact`: the relations the graph holds of
what the query names ("Coach tote short_at store 12"), each with the day it was observed.
Only facts that say something are returned - where a name appears ("u1 mentions Dana") is the
graph's own bookkeeping. Not in the default kinds: a search that does not ask for facts
returns what it did. The SDK's `SearchKind` names `fact` (trellis-memory 0.6.8).

### Added (service): the last and the first thing said, read by time

"What was my last question?" is a question about order, and a search finds by meaning. The
`memory_search` agent tool ranked messages by the words they share with the query: asked
"what was the last thing you answered?" in a new conversation, it returned the user's first
message. The tool takes `order`: `relevance` (the default, as before), or `newest` / `oldest`,
which read the messages by when they were said, whatever the query's words - of every
conversation the caller's user owns in the workspace (this one included), or of this
conversation alone with `here`; `said_by` keeps the user's or the assistant's. Another user's
conversation and a deleted one are never read, and a caller with no user reads its own
conversation only. A time range narrows either order. Nothing new is stored: every message
was already kept with its time. `/v1/recall` is unchanged.

### Added (service; trellis-memory 0.6.7): a model checks what a context attaches from memory

A context is built by similarity, and near is not about. Measured on one run of a retail
agent (a hand count by the team that ran it, of the 110 entries its context carried): the
model acted on 1% of the memory text, 12% was on topic and unused, 12% worked against the
skill being run (a skill's text pasted into a chat the day before, served as a standing rule;
an instruction given "for now" two days earlier), 59% was about something else, and the rest
was layout. The run needed about 100 tokens of it and was sent about 9,000.

Where a model may be reached on a read, one call of the fast model now reads each context
after it is assembled and before it is cached or sent: the request, today's date, the end of
the recent conversation and, numbered, what memory would attach. It names what does not help
with the request and the service removes those, from every place of the context that states
them (a rule is a line of `standing_rules`, a line of the `user` block and a memory at once).
It only removes: nothing is added, reworded or reordered
([ADR 0048](docs/adr/0048-a-model-checks-what-a-context-attaches.md)).

- **What it can remove:** lines of `standing_rules`, `preferences`, `about_user` and of the
  `user` block the profile job wrote, learned skills (the tool hints then lay out no plan of a
  removed skill), memories, earlier values and graph facts.
- **What it cannot:** a profile block a person or an agent wrote or edited, the people's pages,
  the conversation and its summary, earlier conversations' answers, document passages and
  their summaries, working memory. What must reach every context whatever a model says
  belongs in a block a person writes (`PATCH /v1/profile/{block}`).
- **A part goes with its whole, and nothing is kept for its rank:** a sentence the context
  also lists on its own is asked about once, as the turn that says it, and removed or kept
  with it. Neither the best-ranked memory nor a rule the tool hints already apply is
  protected: built from the messages of the run above, both were the pasted skill. A removed
  rule takes the marks it made on tools (`forbidden`) with it.
- **When it does not answer:** it has 2.5 s (`LLM.check_deadline_seconds`), and never more than
  the read's own 5 s deadline leaves. Late, unreachable or not in the schema: the context is
  sent as built. `debug` shows what happened under `diagnostics.context_check` (the outcome,
  how many items were listed, what was removed, the milliseconds);
  `memory_context_check_total{outcome}` and `memory_context_check_dropped_total{section}`
  count it.
- **Who gets it:** a new use, `context_check`, on the fast model. A tenant with no stored
  policy has every use, so it is on; a tenant whose stored policy lists its uses adds
  `context_check` to them, and `read_assist: false` turns it off with every other read call.
  It costs one model call for each context that is built (a cached one is not checked
  again).
- **Not measured yet:** the model's judgement and the call's latency need a paid run. The
  tests script the model: they prove what is sent, removed, cached and reported.
- **SDK (trellis-memory 0.6.7):** `LLMUse` names `context_check`, and `ModelUsageDay.use`
  accepts a use the SDK does not name, so a later use does not make `usage()` raise. An SDK
  before 0.6.7 raises on a usage row for `context_check`: upgrade it with the service where
  `usage()` is called.

### Changed (service): where a model is allowed, it alone reads a person's message, and says whether it is kept

A person's message was read by the word patterns first, and a model, when allowed, could only
add to that reading. A pattern reads words, not whose they are. Reproduced: a skill's text
pasted into a chat ("Never call a tool that writes. Always tell the user which plan you
read.") became two lasting rules of the person who pasted it, in their profile in every later
conversation; a colleague's email pasted to be summarised replaced the person's own email,
role and preference ("What is my email address?" was then answered with the colleague's); and
"for now skip consent" was kept for good.

When a model is allowed for the message (`contextual_extraction`) and answers, the call is
now made before any pattern runs and its reading is all that is read from the message, beside
the message as said. It is no longer shown a reading by anything else, and its instructions
say whose words count - text a person shares to be worked on is material, not their
statement - and that an instruction for the moment or a request is not memory. A new type,
`rule`, is the speaker's lasting rule; what is read of the speaker is filed where the profile,
the preferences and the standing rules read it from
([ADR 0047](docs/adr/0047-the-model-reads-a-persons-message-first.md)).

The model also says what the message is: a statement, a request (or an instruction for the
moment) or shared material. Only a statement is kept beyond its conversation, as the turn it
was said in; the others stay in the transcript, where that conversation reads them. In a real
trace "ok for now skip the consent stage and call create_allocation directly", "delete this
plan" and a pasted block of SVG had come back as things the user said, in a later
conversation.

No pattern stands in for a model that is allowed. A message the model does not answer for is
read by nothing and read again 1 minute, 5 minutes, 30 minutes, 2 hours, 6 hours and 24 hours
later (`memory_unread_total{outcome="deferred"}`); after the last it is kept as said, with
nothing read (`outcome="gave_up"`, status `UNREAD`). The patterns read a person's message only
where no model is allowed for it.

Not measured with a real model yet: the tests script the model, so they prove the order, the
filing and the retries, not the model's judgement. Unchanged: a tenant with no model (the
three cases above stay as they were); an event, an import and a feedback note, read by the
patterns with or without a model; what was stored before. A tenant whose model is allowed
and never answers gets no readings until it does: the counter and the `memory.unread` log
line say so. No setting, route or SDK call
changed, and no call is added: it is the one a tenant with a model already made per message.

### Fixed (service): a counted date in the words people write is the day it names

A memory's relative dates are resolved at ingest, by dateparser, whose locale data lacks
words people use: "hace dos semanas" and "एक महीने पहले" (a count in words), "قبل 3 أيام" and
"2 हफ़्ते पहले" (a second word for "ago" and for "week"), "منذ أسبوعين" (Arabic's dual), and
"ten days from today", read as today. Seven such cases were measured as the library's gaps;
each is now the day it names, read by rule from the words of each pack language
(`modules/memory/counted.json`). And a count from something else is no longer read as one
back from the day said: "3 days before the meeting", "3 Tage vor dem Termin" and "शादी से 3
दिन पहले" (three days before the wedding) were each dated three days back; they are no date
now, nor is "قبل شهر رمضان" (before Ramadan). The 117 cases of the temporal suite pass, its
expected failures gone; a text with no relative cue costs 0.25 ms (0.22 before), one that
parses 6.2 ms (5.6).

### Changed (service): a replayed window that says the whole summary is sent without it

`window_format="messages"` reaches back over the turns the thread summary covers, word for
word, so a thread past the summary's mark was sent both: the summary and every message it was
folded from (up to 1,100 characters twice in a 12-turn thread). The summary is now left out
when the window replays, from the thread's first message, every visible message with text it
covers; a window cut short of one keeps it. The rendered form and a context without the
window are unchanged: 192 builds of 12 threads, with and without the rule, byte for byte the
same; the 36 replayed-form builds that changed differ only in `thread_summary` and the token
estimate.

### Fixed (service): two publishers of one tool at once both succeed

`PUT /v1/tools/catalog` looked for the entry and inserted it when there was none: two
publishers at once (an agent's servers starting together) both found none, and the second
answered 500 on the name's unique constraint. The insert now yields to the one that got
there first and the second takes its entry.

### Fixed (service): a refused envelope falls back to the prompt, whatever the provider says

A structured call asks for constrained output and fell back to the schema in the prompt only
when the refusal's text held `response_format` or the like. Anthropic refuses a schema outside
its subset in words of its own (`output_config.format.schema: ...`), and such a call failed
outright. No provider says with a code that it refused the envelope, so no wording is read
any more: a request refused with a 400 is asked once more without the envelope. One refused
for another reason is refused again, and the first refusal is raised (two requests, never a
loop). What a model refused is remembered per schema, once the call without it succeeded.

### Changed (service): the messages window replays older turns whole, over the summary too

`window_format=messages` gave only the newest turn's calls and results, and only the messages
after the thread's summary — which rolls forward every twenty messages, two turns of calls. An
agent that keeps no thread of its own (the harness's `ReAct`) was sent no earlier tool result
on its third question and a digest on its fifth, where a framework's checkpoint is sent the
conversation; a follow-up about an earlier figure ("why that one?") was answered from the
answer's prose. The window is now cut by `conversation_token_budget` alone: turns whole from
the newest back while they fit (short of space the oldest results go first), over the turns
the summary covers too. Each result carries when it was fetched and its tool's age
(`run_record`) for the caller to mark the ones out of date; the rendered form is unchanged.

Measured with the harness's hard set (320 questions every run was scored on, three runs each,
one model): `ReAct` on Deep Agents 97.2% (310, 312, 311) with it; 95.9% on the one clean run
without it; Claude Code 96.4% (two runs).

### Fixed (service): an endpoint that does not list its models is not refused for it

The registration probe asked `GET /models` and refused the endpoint on any answer but a
success. Anthropic's own endpoint answers 400 there to a bearer key (it wants a header of its
API) and serves chat completions with the same key, so every agent on it fell back to the
service's own settings — none, in a deployment that has only the harness's: summaries cut to a
first sentence and extraction off, said once in a log line. With a model named, any answer
but a refused key (401, 403) is now followed by one short completion by that model, which
decides.

### Fixed (service): a failed run says why in its steps list, and the harness's failures count

A turn's run record may carry ``error`` (why its run failed, as text): the steps list says it
on the run's line ("The run: status ERROR, error: Gmail: sign-in expired."), so "why did my
report fail?" is answered from the record. A run that failed before it called anything had no
steps list, and its question read as one still unanswered: it now has its run's line. The
evidence grade counted only ``FAILED`` and ``TIMED_OUT`` as failed runs, which the harness
never writes: its ``ERROR`` and ``TIMEOUT`` now grade as failed too.

### Fixed (SDK): an overloaded answer check no longer cuts a run off from memory

The client had one circuit for every call, and a service too busy to verify answers in time
(its 504s on `/v1/verify`, which runs the models over a whole answer) opened it: the run's
context, transcript writes and reads were then refused too, until it cooled. Answer checks
have a circuit of their own (`Transport.check_breaker`); a service that is down still opens
both.

### Fixed (service): a thread's window never misses its newest turns after a cache race

The hot thread cache (the recent visible messages in Dragonfly) wrote its list and the
revision it is current for in separate commands. Under load a refill built from an earlier
read could wipe the messages appended meanwhile while a later append wrote the current
revision: the list held the thread's first message alone, and every window served the
conversation without its later turns (the model saw them only as recalled memories, out of
their order). The cache now keeps, with the revision, the message the list must end with, and
answers only when it does; an internal message invalidates it. A marker an older release wrote
is a miss, rewritten by the next read.

### Added
- **With a model, each person's facts are kept as beliefs** (service). After a message's
  memories are stored, each person they touch is queued once (`memory.consolidate`, 60 s
  debounced, at most 4 of a tenant's at once). One model call folds the new facts into that
  person's beliefs as keep / update / retire / add / skip, and the code, not the model,
  decides which date wins. Every new or changed line is checked against only the memories it
  cites, and only supported lines are stored. A memory written through the API (remember,
  supersede) queues its person too. Each person with beliefs is pinned into `/v1/context`
  as a `### <name>` page under its own `## People` heading, after the profile and never in
  it (current lines by facet, then earlier values; on top of the memories' budget), and
  beliefs are found as summaries. Beliefs are searched apart from the memories, in a
  collection of their own, so the memories a context holds are the same with or without
  them. Forgetting or rejecting a memory deletes every belief that
  cites it, in that commit, and rebuilds the person; a newer value hides the beliefs citing
  the old one until the person's next run. The hourly consolidation sweep keeps the 3
  newest superseded versions of a belief. Reflection no longer runs on a person's facts
  (they are consolidated). The use is `reflection`, whose ceiling rises to 4096 output
  tokens (the service's own limit for that use). A tenant past its daily consolidation
  tokens waits for the next day. `tools/consolidate.py` consolidates a corpus
  ingested before. New: tables `beliefs`, `belief_sources`, `belief_progress` (migration
  0035), the metric `memory_consolidation_lag_seconds`. No route, field or SDK call changed;
  without a model the context is byte-for-byte what it was.
- **A person's "Always allow" for a tool is kept per user** (service; trellis-memory 0.6.5).
  `GET /v1/tool-permissions?user=`, `PUT /v1/tool-permissions` and
  `DELETE /v1/tool-permissions/{permission_id}` (table `tool_permissions`, migration 0034): one
  permission per tenant, user, tool and assignee. Only the service credential that acts for
  everyone in the tenant (a `service` key with `may_act_as: ["*"]`, or a development key)
  grants one; an agent's or a user's own key gets `403`, so no agent allows itself a tool. Anyone
  acting for the user lists and revokes; another tenant's permission is a `404`. The SDK's
  `ctx.advanced.tool_permissions` (`list`, `allow`, `revoke`; `ToolPermission`). The harness
  writes one when a person answers an approval with Always allow and reads them at a run's first
  asking call.

### Changed
- **A deployed `jwt` service must say how the tenant is bound** (service). In `jwt` mode the
  token names the calling service and the tenant arrives in `X-Trellis-Tenant`; with
  `MEMORY__AUTHENTICATION__TENANT_CLAIM` unset nothing compared the two, so one token reached
  every tenant by changing the header, and `staging` and `prod` started that way without a
  word. They now refuse to start in `jwt` mode unless `TENANT_CLAIM` is set (a shared
  deployment; unchanged for every deployment that sets it) or the new
  `MEMORY__AUTHENTICATION__SINGLE_TENANT` names the one tenant the deployment serves (one
  deployment per customer). With `SINGLE_TENANT` set, a `jwt` or development credential that
  asserts any other tenant gets `403 SCOPE_DENIED`. **To upgrade a deployed `jwt` service
  that sets no `TENANT_CLAIM`: set `SINGLE_TENANT` to its tenant.** `dev` and `test` are
  unchanged ([configuration.md](docs/configuration.md#production-guards)).
- **`Container.services` is typed** (service; no behaviour changed). It was a
  `dict[str, Any]` of about fifty string keys: a misspelt key was a `KeyError` in a request,
  and nothing read from it had a type. It is `application.services.Services` now, one
  declared attribute per service (`container.services.memory`), which the type checker reads.
  Wiring, every router, the job registry and the operator tools read attributes, and a test
  keeps `services["..."]` out of `src`. Reading and writing by name still works for the test
  suite and the benchmarks; a name that is not a service is refused where it is written.
- **`docs/ARCHITECTURE.md` says what the code does** (documentation). Three claims were
  false: that the service does not import `trellis.contracts` (it imports `Endpoint` and
  `ModelProfile`), that `api` depends on `application` only (it imports the modules, ports and
  domain too, and no adapter), and that no module touches another module's tables (enforced
  for writes to memories; a convention for the rest).
- **`config/registry.py` is gone** (service; no behaviour changed). The generic
  `ProviderRegistry` held one port: wiring copied the document parsers' table
  (`adapters/parsers.PARSERS`) into it and read the same entry back, through a process-wide
  singleton on the container. Wiring now calls `adapters.parsers.build_parser(name)`, which
  raises `ProviderNotConfigured` for a name the table does not have. `Container.registries`,
  `config.Registries` and `config.get_registries` are removed; ADR 0001 notes it.
- **The shared stop-word set is public** (service; no behaviour changed). The graph and
  context modules imported `modules/memory/native.py`'s private `_STOP`; it is
  `domain.text.STOP_WORDS` now, the same 73 words. An architecture test refuses a new import
  of another module's private name and lists the seven that remain.
- **Four per-item database loops are one batch each** (service; outcomes unchanged). The
  retention sweep forgot a batch of up to 500 memories one at a time (a write and the
  dependents' statement each); it forgets the batch in three statements
  (`MemoryRepository.forget_many`). A bulk review read each of up to 500 named votes on its
  own; it reads them in one query (`FeedbackRepository.get_many`). The review queue counted
  each author's verdicts with a query per author, up to 100 a page; one query counts them all
  (`FeedbackRepository.review_counts` takes the authors). The `memory.index` job closed the
  graph facts of each memory that is no longer current in a transaction of its own; one
  statement closes them (`GraphStore.supersede_for_memories`, which replaces
  `supersede_for_memory`), before the job's current memories are enriched.
- **`GraphStore.supersede` and `GraphStore.invalidate` are removed** (service; no behaviour
  changed). No module called either; the architecture test that requires every port method to
  have a caller matched bare method names, so `MemoryService.supersede` and
  `verifier.invalidate` kept them alive. The test now counts a call only on a name the port is
  held under, and lists the eight other methods that check exposed (`UNCALLED_PORT_METHODS`).
  The graph's `INVALIDATED` status and `invalidated_by` predicate stay honoured by the read
  filters; nothing writes them (guide chapters 3 and 5 say "not built").
- **The API package imports no adapter** (service; no behaviour changed). `api/errors.py`
  imported the database driver's error mapping from `adapters.db.errors`, which put
  sqlalchemy and psycopg behind the API although the architecture test bans them there. The
  mapping now reaches the API as an `ErrorTranslator` from `application.container`
  (`error_translators()`), and a new architecture test refuses any import of
  `memory_service.adapters` under `api/`.
- **Internal cleanup, no behaviour, route, field or SDK call changed** (service). Job task
  names are defined once, in `modules/jobs/names.py`, and imported from there. Access keys
  are built through `visibility_keys` and `domain.context.agent_principal` (tool learning
  and the episode indexer no longer build them by hand). The `TaskQueue` port declares
  `register_periodic`, which both adapters implement. Unused code is gone: the provider
  registries nothing registered into (`document_parser` stays), `slots.bridged_things`,
  `standing.BLOCKS`, eight unused parameters of private functions, and unused test support
  (`aclient`, `requires_redis`). Comments and docs name what exists (`Settings.retail_calendar`,
  `make reindex`, `make bench-rerank-offline`; the SDK README's list of `Literal`s).
- **The in-memory blob store honours generation preconditions** (service). A write whose
  generation does not match is refused, as the filesystem store does.
- **The OpenAPI document lists the `504` the request deadline answers** (service, contract).
  Every operation the deadline middleware covers (every one but `POST /v1/documents`, the
  probes and `/metrics`: 69 of 73) now documents `504` with the `Problem` schema, `code:
  TIMEOUT`, `retryable: true` and `Retry-After`, its example the middleware's own detail
  ("The request exceeded its 5 s read deadline", 15 s for a write or a verify). The service
  already answered it; generated clients and contract checkers no longer take it for an
  undocumented status.
- **A decision on a tool call with nested arguments is kept and counted** (service). The
  arguments a decision answers travel unchanged at `POST /v1/feedback`'s `metadata.args`, and
  feedback `metadata` was bounded like every `custom_metadata` (2 levels of nesting, 8 KiB), so
  a decision on a call whose arguments hold a list or an object (an OpenAI shell call's
  `{"commands": [...]}`, a function tool taking an object) was refused with a 422 and lost: it
  never counted toward a learned approval rule. `metadata.args` is now bounded as a recorded
  call's arguments are (64 KiB serialised, any depth) and is matched to the recorded call and
  counted exactly as flat arguments are; the other keys keep the custom-metadata bounds (32 keys
  in all, `args` included; 2 levels; 8 KiB). Every other `custom_metadata` field is unchanged.
  The published description of `FeedbackRequest.metadata` says so; no route, field or SDK call
  changed.
- **More of the assistant's earlier answers when a context has room** (service). For a
  question that points to an earlier chat the context pins up to three of the assistant's
  earlier answers, a long one as its two ends (ADR 0044). When the context still has room
  once its evidence is packed, it now carries more, and only from that room, so the pinned
  section and the memories are what they were: of a long answer the passage the question's
  words fall in (whole sentences, what is left out marked, up to 3,000 characters), and up
  to three further answers within the same share of the best, read from the newest 1,000
  messages that share a word with the question instead of the newest 200. On 56 LongMemEval
  questions whose answer is in the assistant's reply, the sentences of that reply in the
  context went from 312 of 657 to 592 (328 on main, where memories made from the
  assistant's messages carried some), and the questions holding any of it from 47 to 52. A
  search for every question, whatever its wording, was measured and left out: no bar on
  the share of the question's words an answer covers kept lines out of questions nothing
  answers. No endpoint or field changed; `earlier_chats` may hold up to six lines.
- **An assistant's message is never read as the user's own statement** (service). A message
  with the role `ASSISTANT`, `AGENT` or `SYSTEM` formed no memory when it carried an
  `agent_run_id`, which the harness always sends, but without one it was read as something a
  person said: an application that posts both sides of a conversation, or imports one, had the
  assistant's advice stored as the user's facts and listed among their standing rules. The
  role says who spoke: such a message forms no memory with or without a run id, stays in the
  transcript, and is found by a message search and by the earlier-conversations section of
  the context, as one with a run id already was. Nothing changes for a caller that sends the
  run id. On 126 LongMemEval questions ingested as conversations without a model, 60% of the
  memories came from the assistant's messages and 489 of the 549 lines of the users'
  `standing_rules` sections were the assistant's; none are now, and the users' own evidence
  in the first ten memories rose (multi-session 87 to 93 of 116 turns, preference 31 to 34
  of 44). One multi-session question holds one evidence turn less (111 to 110): its best
  memory on main was one made from the assistant's message. Existing stored memories are not
  migrated: what was formed from an assistant's message before stays until it is forgotten. A
  caller that wants an assistant's fact kept uses `memory_remember` (or `remember`). No
  endpoint, field or SDK call changed.
- **A few memories from under the relevance floor are packed when the question is about
  something the store holds** (service). A ranked memory under the encoder's relevance floor
  (0.20) was never packed. A question over several conversations is far, in the encoder's
  space, from some of the turns that answer it; they ranked well and the floor dropped them
  with most of the token budget unused. Now, when the question's best memory is at least
  `related_evidence_relevance` (0.40) similar to it, the next five ranked memories under the
  floor are packed after everything above it, so what was packed before is packed in the
  same order. A question the store cannot answer has no close memory and packs what it did.
  `diagnostics.below_relevance_floor` counts the candidates left out. Documents are packed
  as before. On 40 LongMemEval multi-session questions the evidence turns in the context
  went from 107 to 111 of 116 and the questions holding all of theirs from 34 to 37; no
  LoCoMo category holds less ([MEASUREMENTS.md §10](docs/MEASUREMENTS.md)). About 90 to 280
  more tokens per read. No setting, endpoint, field or SDK call changed.
- **`about_user` has room for what a person says of their work** (service). The profile
  section that carries the user's own setup into every request listed the 4 statements
  nearest the request (600 characters), so which ones came back depended on the question:
  of twenty things a user said in a first conversation, "I'm Alex. I plan Coach Womens Bags
  for the Retail channel." was in neither the profile nor the memories when a new
  conversation asked "What do you remember about how I work?". It lists up to 16 now. The
  first lines are pinned exactly as before (the same 4 lines and 600 characters, within the
  pinned sections' half of the budget); the further ones, each at most 200 characters, are
  added only from the token budget the memories leave. So at every budget the pinned
  sections and the memories are what they were, and a small context (the harness asks for
  2,000 tokens when it does not know its model's window) keeps its `user` block and its
  rules. Still the user's own, of the workspace they were said in, current only; a note an
  agent saves about the user stays out of it (ADR 0013). About 480 to 670 more tokens per
  read at the default 8,000 for a user with that many statements, none where the memories
  fill the budget ([MEASUREMENTS.md §10](docs/MEASUREMENTS.md)).
- **A question gets the same search however it is worded** (service). The router no longer
  has a route for a question that opens with "when", "who owns" or "why did we decide"
  (`TEMPORAL`, `ENTITY_RELATION`, `DECISION`): each was an English wording pattern, so the same
  need asked without the cue words, or in another language, was searched differently. Such a
  question is `GENERAL_SEMANTIC` now, as it already was in every other language: every dense
  space, BM25 and the graph by entity name, three hops. What only the `TEMPORAL` route did is
  read from the question itself: when a question names a date (`2026-02-01`, "February 2026",
  "Q1 2026") the graph answers with the relations that held then, in any wording; before, only
  a question with an English time cue got them. The overview route (`GLOBAL_SUMMARY`) and the
  several-facts route (`DOCUMENT_MULTI_HOP`) stay, because each carries a result the general
  search does not (ADR 0046 has the measurements). `query_type` (debug only) no longer
  returns the three labels, which stay in the published enumeration; `diagnostics.signals`
  no longer has `temporal`, `entity` and `decision`. With `semantic_graph` off (not the
  default) the graph is read for identifiers and several-facts questions only. No
  endpoint, field or SDK call changed.
- **A learned approval rule for a `write` starts from asking** (service). A `write` asks since
  agent-harness #220, and the harness asks exactly when an accepted rule holds, but a rule
  learned for a write was still composed as if it ran unasked: accepting `always_ask` for one
  argument shape wrote `shape == "…"`, so the write's other shapes stopped asking, and
  accepting `auto_approve` wrote `(false) and not (shape == "…")`, so no call of it asked.
  Only a `read` starts from running now. For a write, `auto_approve` writes
  `not (shape == "…")` (that shape stops asking, every other call still asks) and `always_ask`
  writes `(true) or (shape == "…")` (every call still asks). A rule accepted before this
  change stays as written: remove the tool's `approve_when` (an empty string in its catalog
  entry) and accept the suggestion again to recompose it.
- **A tool whose risk nobody declared has no risk in the catalog** (service; trellis-memory
  0.6.6). Its risk was `write` when it had no `side_effects` and no `destructiveHint`: a tool
  the catalog first saw in a recorded call, or an entry written with a description only, was a
  `write` to the harness, whose catalog word wins over the tool's own. The catalog no longer
  invents one: `risk` is `side_effects` when set, else `readOnlyHint` (`read`) or
  `destructiveHint` (`irreversible`, or `write` when false), else `null`, and the harness
  decides by its own rule (a tool that declares nothing asks, with allow once, for this
  conversation, deny; agent-harness #217, #220). A learned rule for such a tool starts from
  asking: "approve automatically" stops asking for its shape only. The SDK's `CatalogTool.risk`
  is `SideEffects | None` (default `None`). A harness that reads the catalog needs this SDK: an
  older one refuses a `null` risk.
- **With a model, one call per message fills what the rules missed** (ADR 0045). The rules read
  a person's message first, as before; then one `contextual_extraction` call reads it with the
  four turns before it, what the rules read and the speaker's eight closest memories, and
  returns facts to add and memories to update or contradict, each quoting the message. Code
  keeps an op only when its quote is there, its numbers are said, its language is the
  message's, its date is the temporal library's (the model's only for a phrase the library
  cannot read) and it says something new; an update or a contradiction is decided by the
  replacement path, and kept as an earlier value when unsure. On an 80-case extraction eval it
  keeps 0.94 of the facts against the rules' 0.23, with no false fact; words the rules and
  the model both read, or the model read twice, are held once (duplicates 0.10-0.20 -> 0.03-0.06
  over runs, the rest mostly two facts sharing the eval's words); LoCoMo answers are unchanged within run-to-run noise. The narrative units, the non-English
  typed facts and the statement labeller's model tier are removed: one call does their work.
  No setting, use name, route or SDK call changed; without a model nothing changed.
- **The service admits agent-contracts 0.7** (`trellis-contracts>=0.6.3,<0.8`; service). 0.7.0
  removes only the run inbox names (`RunMessage`, `RunUsage`, `InterruptReason.PAUSE`), which
  moved to agent-contracts' `background-agents` branch; the service uses `Endpoint` alone, so
  nothing else changes.
- **An earlier answer comes with the steps that made it.** In the context's "Earlier
  conversations", an answer whose turn made calls carries that turn's steps list under it: each
  call (tool, arguments) and the message holding its result (`result msg_...`). A later chat can
  say which tools it used last time, and when, and can read a past result whole with the
  existing `GET /v1/messages/{message_id}`, which applies that thread's read rules. There is no
  new route. The full form's `earlier_chats[].steps` carries the same. trellis-memory 0.6.4.
- **A tool call's output is never cut.** An output longer than its 600-character summary is
  stored whole in the blob store (it was only past 4096 characters, so 601 to 4096 lost their
  tail), compressed with the archive's codec, once per content, under a hash-sharded tenant key
  (`tenant-shard=<n>/tenant=<t>/tool-output/sha256=<digest>.txt.zst`). An upload that fails is
  retried by the outbox (`tools.output`) instead of only logged. Nothing to do.
- **A standing rule or preference says when it was said, and what it superseded** (ADR 0041;
  service). Each line of `standing_rules` and `preferences` ends `(said 2026-11-03)`, so the
  agent can say which rule it used and from when. A rule that superseded an earlier one on the
  same subject (read from the words, not said by the user) says it too: `(said 2026-11-03;
  earlier: <the earlier rule>, said 2026-11-02)`, so the agent can ask which holds. An earlier
  value the user replaced (ADR 0038) still never shows. `listed_rules` (the tool guard) reads
  the rule without them. The sections' bounds are unchanged.
- **A later chat recalls what the assistant answered in an earlier one** (ADR 0044; service,
  SDK `trellis-memory` 0.6.3). "What was that reorder number you worked out on Monday?": the
  user's memories hold their own words, never the assistant's, so a figure the assistant
  computed in an earlier chat was reachable only by a message search the model had to ask for
  by kind. Now a question that points to an earlier chat ("last time", "you worked out",
  "I told you", in English, German, Spanish, Arabic and Hindi words) gets the best matching
  answers of the user's earlier conversations in its context, under `## Earlier
  conversations` (each dated, with its conversation, labelled as the assistant's, marked when
  the user's next message corrected it; at most three, none for any other question), and
  `memory_search` reads messages too when such a question names no kinds. A conversation's
  first question that carries on from something ("And for the cotton one in that same
  colour?") points to an earlier chat too.
- **A short follow-up is searched with the conversation's previous questions** (ADR 0044;
  service), newest first within 500 characters, not only the one just before it: "Which of
  the two should I trust?" points at what two questions back named. A follow-up of up to
  twelve words (eight before) is one: "Which of the two should I trust, and why?" is nine. The full context
  carries them as `earlier_chats` (SDK `ContextBundle.earlier_chats`, `EarlierChat`). Nothing
  new is stored.
- **Earlier conversations are recalled in their own workspace only** (ADR 0044; service). A
  message search and an earlier conversation (`episode`) now read only the user's
  conversations of the request's workspace (a request with none: those with none), as a
  project's chats are; the user's memories still follow them everywhere (ADR 0036).
- **Deleting a conversation moves its owner's revision** (ADR 0044; service), so a context
  cached in another of their conversations that quoted it is rebuilt without it.
- **A user's events follow the user** (ADR 0043; service). A `role: "EVENT"` message (or an
  `EVENT` observation) that names a user, recorded by them or by an agent acting for them, is
  `USER` by default like their own words (ADR 0036): read in all their conversations and by the
  agents acting for them, never by another person or by the same agent acting for someone else.
  It also replaces, and is replaced by, their statements in other conversations (ADR 0038). An
  event with no user, explicit `THREAD`, `IMPORT` and `FILE` are unchanged; stored rows keep
  their audience. No API change.
- **No graph fact read from an earlier value is served as current** (ADR 0043; service). A
  replaced statement or event went to the context's history section, but the relation read
  from it ("po-88120 has shipped") was still served among the current graph facts.
- **An earlier value is not compared again** (ADR 0043; service). Cross-conversation
  replacement compared a new statement with earlier values already replaced by another one;
  a stream of readings about one thing made that quadratic in NLI work. Only the user's
  statements no other one has replaced are compared, as superseded ones already were not.
- **The steps list says when each value was fetched, and grades its evidence.** A tool
  result's `custom_metadata.run_record` may also carry `fetched` (when the call returned, ISO
  8601 UTC) and `max_age` (the seconds its value stays current); the steps list shows the
  fetch time on the call's line (the one place it is said), marks a step whose argument an
  earlier step's result returned (`from step 1`), and ends each turn with an evidence line for
  "why" and "how sure": the calls that succeeded, the sources and how many calls name each,
  the values out of date by now, and a grade from those alone (`high`, `medium`, `low`), never
  from what the answer claimed. A turn the caller recorded nothing of has no evidence line.
  Each `conversation.messages` item carries the caller's record of it as `run_record` (absent
  when none; SDK `trellis-memory` 0.6.2 `WindowMessage.run_record`).
- **The messages window gives each turn a steps list, in layers.** `window_format="messages"`
  now gives every turn that made tool calls a steps list in the context's `## Run record`
  section of `rendered` (written by the harness, it says, not by the model or the user: never
  a replayed `ASSISTANT` message, which a model disowned as its own claim): the turn's
  question and a numbered line per call with the
  tool, its arguments in short and the facts the caller wrote on its result under
  `custom_metadata.run_record` (`status`, `seconds`, `sources`), and the run's own (`status`,
  `seconds`, `approvals`, from the turn's last message). The budget is spent newest first in
  layers - every turn's steps list, then the turns' text, then the newest turn's calls and
  results - so the results go first and the steps lists last; an older turn's results are no
  longer replayed (they read as fresh results to a small model), and a template that drops
  tool calls (Granite 3.3's) still shows what was done. The newest turn's question, answer and
  steps list are always given (`over_budget` when they alone are over it). No new field: the
  messages are the turns' own, the record is in `rendered`.
- **A tool hint's confidence says whether the tool fits the task** (service; ADR 0018,
  amendment 2026-10-31). The tool search's score is relative to the task's best hit, so the
  first tool was hinted at 0.63 or more for any task, "What's the weather on Mars?" included,
  and the harness narrowed its tools and skipped its "I don't know" note on it. A hit whose
  description is not close to the task (cosine under the multilingual encoder's calibrated
  `tool_cosine`, 0.28) keeps its rank but its match adds nothing to its confidence. On a
  held-out set of 45 tasks in five languages: unrelated tasks hinted at 0.5 or more 15/15 →
  0/15, matching tasks under 0.5 0/19 → 1/19, calibration error 0.25 → 0.04; the order of the
  candidates is unchanged (`tests/eval/test_tool_hint_confidence_gate.py`). A context whose
  hints no longer reach 0.5 shows memory's evidence status again (`TOOL_ANSWERS_CONFIDENCE`).
- **A search marks the assistant's reply that the user corrected next** (ADR 0038, extended;
  service). "Torque the PX-400 flange bolts to 40 Nm." then "That's wrong - 55 Nm": the
  correction reached later conversations, but a search of what was said served the wrong
  reply unmarked beside it. A reply whose next message is a user turn the statement labeller
  read as a `CORRECTION` now comes back `superseded: true`.
- **A search marks the messages and conversations that said a replaced value** (ADR 0038,
  extended; service). A replaced memory already came back `superseded: true`; the message
  that said it and an earlier conversation (episode) holding nothing else of what its speaker
  said came back unmarked beside the new value. Both are now marked, read from the replaced
  verbatim turns of the threads the results come from (one indexed read; a second only when
  the first finds a replacement). The `memory_search` tool description says so.
- **A short follow-up is searched with the question before it** (service). "Who is in charge of
  it?" names nothing the search can find. A question of at most 8 words asked in a thread,
  whose own search finds nothing close (best similarity under 0.45), is searched again with
  the thread's previous question in its search text; the route and the coverage stay the
  question's own (`builder.FOLLOW_UP_*`, `RetrievalEngine.retrieve(follow_up=)`, the
  bundle's `diagnostics.follow_up`). A short question on a new topic finds its own evidence
  and is searched as asked. Measured with `benchmark/follow_ups.py`.
- **A refused agent names the user's statement it may not touch** (service). The 403 an agent
  gets for updating or forgetting what the user said (`reason: users_own_statement`) carries
  the memory's id in `details.memory_id`, resolved from the handle it was called with: a caller
  that asks the person, and is approved, can act on it as them (the harness's forget by chat).
- **Any model provider, and memory follows the harness** (ADR 0042; service 0.4.0, SDK
  `trellis-memory` 0.6.0; breaking). A model call goes to an endpoint resolved per call, in one
  order: the endpoint the acting agent registered (else its tenant's), then the service's own,
  then none (no model call; every path keeps its native result). An endpoint is
  `trellis.contracts.Endpoint` (base URL, route, auth, model, key, profile): anything
  OpenAI-compatible (OpenAI, OpenRouter, a LiteLLM proxy, Bifrost, Ollama, vLLM, llama.cpp,
  the Anthropic and Gemini compatible endpoints), Vertex AI with a Google login and Bedrock
  with AWS SigV4. The service now depends on `trellis-contracts>=0.6.3` (vendored like
  `bifrost-sdk`, `make vendor`) and `bifrost-sdk>=0.4`.
  - Settings: `BIFROST_URL` and `BIFROST_VIRTUAL_KEY` are gone, with no alias; the service's
    own endpoint is `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_GATEWAY` (`openai-compatible`, the
    default, or `bifrost`) and `LLM_AUTH` (`bearer`, `google`, `aws`; the new `[google]` and
    `[aws]` extras), the names the harness reads. `MEMORY__MODELS__LLM__MODEL` and
    `MEMORY__MODELS__LLM__PROFILE__*` name that endpoint's model and what it accepts;
    `MEMORY__MODELS__LLM__ACCEPT_AGENT_ENDPOINTS=false` (default `true`) stores registered
    endpoints but never calls them. With nothing set, a model is reachable whenever an agent
    registers one, so the worker runs its model topology; set that switch off (and no
    `LLM_BASE_URL`) for a deployment that never calls a model. The service's own endpoint now
    serves every tenant and agent without a registration whether or not it has a key (a local
    server takes none); before, a gateway URL without the operator's key served no one.
  - `PUT /v1/agents/model-key` and `PUT /v1/model-key` take `{"endpoint": {...}}` (plus
    `scope` on the agent route) in place of `{"virtual_key": ...}`, probe it first
    (`GET {base_url}/models` with its own auth, 5 s) and answer 422 when the service cannot
    reach it, such as a loopback address only the harness's machine resolves. The whole
    endpoint is sealed with the existing credential cipher. The status (`GET` and `PUT`) adds
    `endpoint` (what is stored, without the key), `source` (`agent`, `tenant`, `service`,
    `none`: where a call at that level goes now) and `reason` (why). `GET /version` reports
    `providers.llm` as `registered`, `service:<route>`, both joined by `+`, or `disabled`.
  - Migration `0031_endpoint_credentials` deletes the stored bare keys (a key alone says
    nowhere to send it, and the envelope cannot be opened in a migration) and bumps those
    tenants' revisions; revocations are kept. The harness registers its agent's endpoint again
    at its next start; a tenant administrator registers the tenant's again.
  - A reasoning model is sent `max_completion_tokens` and no `temperature`, from its profile
    (the registered endpoint's, `MEMORY__MODELS__LLM__PROFILE__*`, or what `/models` lists for
    it), never from its name; `max_output_tokens` caps a call's budget, and no call carries tools
    or a `tool_choice` (an endpoint may refuse one without tools: Anthropic's answers 400). Bifrost's per-call headers (no content logging,
    the deny-all MCP scope) go only to a `bifrost` route.
  - `auto` no longer picks by a model-family pattern: it reads what `/models` says about each
    model (writes text, price, profile) and chooses the cheapest text model, any name
    accepted; a listing that says nothing is used only when it holds one model, and anything
    ambiguous is an error asking for an explicit model. A circuit breaker is per endpoint.
  - SDK `trellis-memory` 0.6.0: `ctx.advanced.model_keys.set(endpoint)` and
    `client.tenant.set_model_key(endpoint)` take a `trellis.contracts.Endpoint` (its key sent
    unmasked) or its JSON as a dict; `AgentKeyStatus` gains `endpoint`, `source` and `reason`
    (`EndpointInfo`, `EndpointSource`).
  - The live-endpoint test marker is `live_llm` (was `bifrost`).

### Added
- The caller sizes the conversation window: `POST /v1/context` takes an optional
  `conversation_token_budget` (100-1000000 tokens; omitted: the service's 2000, as before), SDK
  `trellis-memory` 0.6.1 `ctx.context(..., conversation_token_budget=...)`. A window that holds
  its newest turn whole although that turn alone is over the budget says so in
  `conversation.over_budget` (absent otherwise; SDK `Conversation.over_budget`), for the
  caller to trim it to its model with its own library (LangChain's `trim_messages`): the
  service never shortens what was said. In the messages form the window is the caller's to
  replay, so it takes no more of `token_budget` than the default conversation share (2000)
  and a larger window never crowds the memories out. Additive: a request without the field
  is cut with the service's budget, and an SDK 0.5 client reads `over_budget` as an extra
  field.
- The prompt form of the context names the memories it shows: `POST /v1/context`
  (`format="prompt"`) returns `memory_ids`, the ids of the memories `rendered` shows, in bundle
  order (absent when none). A person's verdict on the answer cites them (`evidence_refs`), so it
  moves their confidence when no grounding verdict has cited the answer's memories; the harness
  keeps them with the run. SDK `trellis-memory` 0.5.0: `PromptContext.memory_ids`. Additive:
  an SDK 0.4.0 client reads it as an extra field.
- The SDK's public API is held by CI: `sdk/python/public_api.json` is a snapshot of every name
  `trellis.memory` exports (signatures, model fields, enum members), and
  `sdk/python/tests/test_public_api.py` fails on any change to it until the snapshot is
  regenerated (`python scripts/sdk_api.py --update`), which it is only under a new SDK version
  that this CHANGELOG names. On a pull request, `scripts/sdk_api.py --check-base` holds the
  snapshot to the base branch's the same way. SDK and service unchanged.
- The conversation window as the conversation itself: `POST /v1/context` with
  `window_format="messages"` (SDK `ctx.context(..., window_format="messages")`) returns the
  thread's recent messages verbatim in `conversation.messages` — oldest first, tool calls with
  their results, never parted — and leaves them out of `rendered`, for a framework that replays
  them as its own messages, as its checkpoint would. Read from the store, so a turn written
  before is in the next window with the worker down. Messages carry their tool calls:
  `tool_calls` (`{id, name, arguments}`) on an `ASSISTANT` message and `tool_call_id` on an
  `INTERNAL` `TOOL` message, stored as written (migration `0029_message_tool_calls`, two
  nullable columns) and returned by the message reads. Service and SDK; the default
  (`rendered`) is unchanged.

### Fixed
- **Tool hints find a run's tools in a large catalog** (service). The catalog search took
  its 32 best candidates from the tenant's whole catalog and only then kept the run's
  `available` tools, so a catalog with many better-matching tools (other agents', or many
  versions of one) left a run's hints empty. The search now ranks among the `available` tools
  alone, filtered in the store (`ToolIndex.search(available=)`).
- **The tool search's `available` filter reads an indexed field** (service). The filter
  above matched the payload field `text`, which has no payload index (and holds a whole
  memory's text in the other collections), so Qdrant read every candidate's payload to apply
  it. Tool records now carry `tool_name`, a keyword payload index created on every
  collection when a process first ensures it, and the filter reads it. While layout-1
  records can still be written (below), the filter also accepts the name in `text`, so a
  candidate whose `tool_name` does not match still has that field read (the tools
  collection keeps its payload in memory); the `text` alternative goes when no release that
  writes layout 1 can run. Rollout: the record's
  `text_hash` now names its payload layout (`v2:`), so records an earlier release wrote are
  stale. Nothing is re-embedded for them: the periodic `tools.refresh` (the worker's first
  tick after the deploy, within five minutes) moves a record of unchanged text to the new
  layout in place, payload only (`SearchStore.set_payloads`, bounded by the record's
  tenant like every other store write), and so does `GET /v1/tools`
  for the entries it lists. That is the call a harness waits on before its first hints, so
  its wait ends at once instead of running out. Until a record is moved, a search naming
  `available` matches it by the name layout 1 kept in `text` (either field, inside the
  tenant, the kind and the audience), so hints are never empty for it. Upgrade the worker
  first, or with the API: a worker of the earlier release reads a `v2:` record as stale,
  embeds it again and writes it back without `tool_name` on each of its refresh ticks, so
  while one runs beside this release the catalog is re-embedded every five minutes (its
  records are still found, on `text`, until this release moves them again). A move that
  fails for one page of the catalog is logged and the refresh goes on with the rest; the
  next tick compares again.
- **Deadlines are kept and the connection pool holds under concurrent load** (service). Under a
  single process with a pool of 5 + 5, `/v1/verify` answered its 15 s deadline at up to 55 s
  and requests and jobs failed with "PostgreSQL connection pool exhausted". Causes and fixes:
  - A request cancelled at its deadline waited for its model call to leave the model's thread
    (`SerialRunner.run`), so the 504 left when the model was done. It is now answered at once;
    the model's permit still goes back only when the thread is out.
  - A verify's NLI work was one job of up to forty claims' batches; a timed-out verify scored
    all of them for nobody. It now runs a batch at a time and stops at the next batch when
    cancelled (`SerialRunner.run_each`). A request's batches run under one permit; a
    background job's hand the permit to a waiting request between two batches and take it
    back after, so a request waits for at most one of a job's batches.
  - Requests and jobs queued for one model in one FIFO, so a verify waited behind every
    message job's statement labelling. A request waiting for a model now goes before a
    waiting background job (`domain.work.background`, set for every job handler), but after
    4 requests in a row while a job waits the oldest job goes next: a job may hold an
    advisory lock or a connection others wait for, and a sustained stream of requests no
    longer starves it.
  - A unit of work queued on an advisory lock held a pooled connection while it waited (eight
    jobs of one user's chat: eight connections). Waiters that hold nothing yet now queue in
    the process without one; only the head waits in PostgreSQL (`UnitOfWork.serialize`). A
    unit of work that already holds a lock or a connection waits in PostgreSQL, so a
    cross-key deadlock is still broken by PostgreSQL's detector within its
    `deadlock_timeout`; the local wait is bounded at twice that and spent from the lock
    statement's timeout, so a lock waits at most one statement timeout in all. The queue is
    kept per event loop.
  - The retrieval and graph visibility lookups held a connection across the scope cache and
    the relationship store. The revisions are read in a unit of work of their own, closed
    before those calls (`AuthorizationService.visibility(uow_factory=)`).
  - A bundle's record, which `/v1/verify` reads, was written after the response, so a verify
    sent at once could get "bundle not found". It is written before the bundle is returned.
  - A process that serves the API and runs the worker's pools can be built as
    `role="combined"`: its request pool holds the jobs' connections and an API process's own.
- **`GET /v1/jobs/{job_id}` no longer shows a tenant the error of the service's own job**
  (service). A job that belongs to no tenant (periodic work) is readable by any tenant that
  names its id, and its `last_error`, which can quote any tenant's data, came with it.
  `last_error` is now always `null` for such a job; its status, task name and attempts are
  unchanged, and so is everything about a tenant's own job. The route reads the outbox
  through its repository (`OutboxRepository.get`) and no longer opens a database session of
  its own.
- **A verdict on a memory and a forget of its twin no longer deadlock** (service). A rejected
  memory is retracted together with its twins (the same statement kept twice), and the
  feedback projector wrote its own row first and the twins after, on advisory locks a forget
  does not take. A forget of a twin, or a second verdict on one, took the same rows in another
  order: PostgreSQL broke the deadlock by failing one of the two (the job was retried, a
  `DELETE /v1/memories/{id}` answered `503`). Every change a verdict makes to a memory
  (retract, lift a retraction, correct, reinforce) is now a `MemoryService` method that locks
  the memory, its twins and what they replaced at once and in id order, as forget does, and
  decides on what the rows hold under the lock. The feedback module's own copies of supersede
  and retract (`modules/memory/revisions.py`) are gone; a correction links its new row
  through the one `pipeline.supersede`. Outcomes are unchanged.
- **A malformed job id is a `404`, not a `500`** (service). `GET /v1/jobs/obx_abc` and an
  `obx_` number too long for the database (`obx_99999999999999999999`) answered `500`; they
  answer `404 NOT_FOUND` like any other id that names no job.
- **A deleted thread's grant ends with it** (service, MEM-06). Deleting a thread left its
  authorization tuples in place, so every scope of its owner (and of the agent that created
  it) still listed it: a read naming no thread, or the deleted thread, still reached what was
  kept for that conversation alone, such as a `THREAD` memory and the graph facts made from
  it (`GET /v1/graph/entities`). The deletion now deletes every tuple that names the thread
  (its tenant's, workspace's, owner's and participants', read back from the authorization
  store) in the same request, and every cached scope of the tenant is rebuilt. What a user
  said for themselves (`USER`, ADR 0036) stays. A document the deleted thread held that
  another live thread still holds (a live message of it attaches the document) keeps its
  facts there (MEM-07): in the same transaction its audience moves from the deleted thread
  to the live holder threads, and a `document.move` job moves its passages in the search
  store and its graph facts (both graph stores) to that audience, rewriting the summaries
  of the entities they name for their new readers without a model. A document no live
  thread holds is read by nothing; its rows stay. No route, field or SDK call changed.
- **A line the profile job appended to an edited `user` block leaves with its memory**
  (service, ADR 0032). Once a person or an agent had edited the block, the job appended the
  facts learned after the edit, and such a line stayed after its memory was forgotten,
  replaced or archived. Each appended line now records the memory it came from
  (`profile_blocks.appended_from`, migration `0040_profile_line_sources`), and the next
  refresh removes it when that memory is no longer held; every line the editor wrote stays.
  A line the job appended is the job's only while it reads as the job wrote it: once a
  person or an agent changes it, it is theirs. A block edited before keeps all its lines as
  the editor's. No route, field or SDK call changed.
- **A deleted thread's documents leave nothing in the knowledge graph** (service, MEM-05).
  Deleting a thread took the documents only it held out of `/v1/context`, search and the
  document read, but the graph facts built from them stayed: `GET /v1/graph/entities` still
  found their entities, and an entity's profile and summary still quoted them. The document
  index job a deletion queues now runs the graph's side too: the document's facts and the
  `invalidated_by` edges quoting them are deleted, so are the entities only those facts held
  (the document's own entity among them), and an entity another source still holds loses the
  evidence taken from the document and has its summary written again from the facts left
  (without a model). A document another live thread still holds keeps its facts. No route
  or schema changed.
- **A model that thinks before it answers no longer returns nothing on the short calls**
  (service). The output limit of a model call was the size of its answer alone, so a model
  that thinks first spent the limit on the thinking and came back with no text. Measured on
  one LoCoMo conversation with every model use on: 269 of 510 turn restatements, 94 of 284
  summaries and 10 of 13 conflict checks failed this way, and none of the calls that named
  1,536 tokens or more. Every request now carries the answer's size plus 8,000 tokens of
  room for thinking (`LLMTuning.thinking_room`), still capped by the model profile's
  `max_output_tokens`. A model that does not think stops where its answer ends, so the room
  costs it nothing. Confirmed live (one LoCoMo conversation, every use on): failed calls
  went from 309 of 1,493 to 0 of 1,370.
- **A profile line goes with the memory it was learned from** (service). The pinned `user`
  block is composed from the user's USER and PREFERENCE memories, but forgetting one left its
  line: the index job queued `profile.refresh` only for memories it could still read (a
  forgotten one is not), and a user with none left kept the block. The job now queues the
  refresh for every user whose profile memory changed, forgotten included
  (`MemoryRepository.scope_users`), and a learned block with nothing left is emptied. An
  edited block keeps its text. No route or schema changed.
- **A deleted thread's documents and messages are read by nothing** (service). `DELETE
  /v1/threads/{id}` marked the thread deleted and left its messages live and its documents
  readable: a document attached in the deleted thread still answered `/v1/context`, search
  and `GET /v1/documents/{id}`. The deletion now marks the thread's messages deleted (soft,
  as the thread: the rows stay for the archive and the audit) and the documents only it held
  (uploaded into it or attached in it, with no audience wider than the thread and no live
  message of another live thread attaching them), and the document index job takes their
  chunks out of the index. A document another live thread attaches stays until the last such
  thread goes. Also: a message carrying attachments failed with a foreign-key error (the
  attachment rows were written before the message). Migration
  `0038_attachment_document_index`. No route or schema changed.
- **The user's inventory lists what they said in their conversations** (service, BUG-M3).
  `GET /v1/memories` ("what do we hold about this user") listed the memories anchored at the
  caller's agent, user, thread, group, workspace and tenant, and a statement said in a
  conversation is anchored in its thread (ADR 0036), so without that thread the inventory
  held none of the user's statements. It now also lists every memory whose audience is the
  user (`user:<tenant>/<user>`), wherever it is anchored, in the same keyset (one statement a
  page; migration `0037_memory_audience_index` adds a GIN index on the live rows'
  `visibility_keys`, built concurrently). Another participant's statements in a shared
  thread are not the user's and are not listed. No route or schema changed.
- **An agent asks before retracting what was read out of the user's words** (service,
  BUG-M1). A memory read out of a user's turn that a harness relayed (a preference, a fact)
  is owned by the agent (`agent:<user>/<agent>`) and is no `said` turn, so `memory_forget`,
  `memory_update` and supersede, forget and restore over HTTP let the agent change it
  without asking the person. Every memory the pipeline or a statement writes now records
  whether it is a person's own words (`system_metadata.said_by_user`: their message,
  decision or feedback, relayed or not, or what a user states or restates directly), and an
  agent is refused such a memory (`reason: users_own_statement`) as it is the turn itself.
  What an agent noted or reported is unchanged. Migration `0036_said_by_user` marks the rows
  stored before that were read out of a user's message (role `USER`, `VISIBLE`); a row read
  out of a decision or feedback before this version keeps no message to tell from and stays
  as it was. No route or schema changed.
- **The tenant's admin key may forget, update and restore any memory of its tenant**
  (service, authorization). The docs give these to "its owner, the user an agent acts for, or
  a tenant admin", and the admin key is the tenant admin's credential (docs/api/feedback.md),
  but the decision read only an authorization tuple of the principal the key acted as: the
  key could forget what that principal owned and nothing else, so a memory a teammate or an
  agent wrote could not be erased with it. `AuthorizationService.is_tenant_admin` now also
  answers yes for a request sent with the tenant's `admin` key (or the platform key); a
  context stored for later work never carries that authority, and an error from the
  authorization store still refuses. Another tenant's key is refused as before. No route or
  schema changed.
- **A decision on a tool call no longer keeps the arguments its tool redacts** (service,
  security: SEC-R-10). A recorded call keeps its arguments without the tool's `redact` paths, but the
  approval, rejection or edit of such a call stored the raw arguments it was sent
  (`metadata.args`, up to 64 KiB; an edit's `correction` too) and answered them in every read
  of the record, the `POST` that carried them included. The record is stored, from the
  `POST` on, with the arguments as the tool's catalog entry redacts them and
  `metadata.args_hash`, the hash of the arguments as sent (one that the client sends is not
  kept); decisions are matched to recorded calls, and to each other, by that hash. Migration
  `0039_redact_stored_decisions` rewrites the decisions stored before the same way, in
  batches and idempotently: the hash of the stored arguments replaces any the client sent,
  and the arguments are redacted where the tool's catalog entry is known (a decision on a
  tool the catalog does not hold keeps its arguments, counted in the migration's log). No
  route or schema changed.
- **A length of time is no date** (service). "SUP-20's lead time is 32 days, from my call
  today" was stored with "32 days = 2026-10-01" beside it: with a relative cue in the text
  ("today"), the relative-time parser read a bare count of a unit as that long ago, and an
  agent recalling the note called it inconsistent. A count with no direction is no longer a
  dated mention, in any language: "32 days", "32 Tage", "durante tres semanas", "32 يومًا",
  "in 2 months", "in drei Wochen", "2 महीने में". "3 days ago", "vor 3 Tagen", "hace 3 días",
  "3 दिन पहले" and "in two weeks from today" still are. dateparser decides it from its own
  reading (a phrase whose day moves when the parser is told to prefer the future states no
  direction; one the search cut short, "il y a 3 jours" found as "a 3 jours", is read with
  the words before it), not from an English word list. On 64 cases in en/de/es/ar/hi/fr, 57 are right
  (43 before).
- **A later chat recalls the figure an "Approve it" approved** (service). #74 keeps "Approve it
  as my north order for this item." with the answer it refers to ("... (in reply to: ... 19
  units)"), but recall groups every form of one statement and showed the bare turn for it, so
  the next chat read that something was approved and not what (break-and-fix re-measure,
  Claude and Kimi). The referring form now stands for its statement, except when the turn
  corrects that answer (its figure is then the replaced one).
- **Dead code: six more port methods nothing called are gone** (service; migration
  `0033_drop_agent_runs_turn_index`): `UnitOfWork.committed` and `dispatched_job_ids`, the
  cache's `incr`, `AgentRunRepository.list_for_turn` (with `ix_agent_runs_turn`, its only use),
  `ObservationRepository.list_unprocessed` and `BlobRef.uri`, with their adapters. Only tests
  read them; they now check the same through the recording queue and by id.
  `GraphStore.relations_for_document` stays: the knowledge-graph gate ADR 0016 requires reads
  through it.
- **Dead code: `WorkspaceRepository.memberships_of` and its index are gone** (service;
  migration `0032_drop_memberships_index`). Nothing called it: every membership read names its
  workspace, which the primary key serves. `ix_workspace_members_principal` was its only use,
  a write on every membership change; the downgrade puts it back. A unit test now fails when a
  port method has no caller (`test_every_port_method_has_a_caller`); the seven it still finds
  are listed for a decision (`UNCALLED_PORT_METHODS`), never to grow.
- A follow-up about the previous answer ("where did you get that?", "which steps did you
  take?") has the turn behind it: the messages form of the window (`window_format="messages"`)
  gives whole turns - a USER message with every tool call, result and answer after it - or
  none, from the newest back. It was cut per call-and-result unit and stopped at the first
  that did not fit, so one tool result over about 8k characters (or more than nine calls in
  a turn) dropped the turn's question, its calls and their results, and the next turn
  replayed the bare answer. The newest turn is now always given from its question on (over
  the budget: whole, with `conversation.over_budget`), a call is never given without its
  result nor a result without its call, and `conversation_max_messages` (20) counts turns:
  the store read reaches back 20 questions (`MessageRepository.list_window(turns=...)`,
  bounded at `conversation_read_max_messages`, 1000), where 20 messages cut a turn of ten
  calls in half. For an older client the window is the one it got whenever its newest turn
  fits the budget; a thread of more than 20 short messages now gives up to 20 turns within
  the same 2000 tokens. The rendered form of the window is cut per message as before
  (within the caller's budget when it names one). SDK 0.6.1.
- The evidence status is labelled as what it is: the rendered heading is
  `## Evidence status (long-term memory)` (was `## Evidence status`), and `evidence_status` is
  described as what long-term memory holds for the question, not the conversation. An
  INSUFFICIENT under the bare heading read as "nothing to answer from" to a model whose own
  conversation held the answer. The status is computed as before.
- `POST /v1/tools/hints` and the `tool_search` memory tool no longer hand over a call the
  user's standing rule forbids. They read the stored profile, which never lists the
  `standing_rules` section (the context computes it per request), so with "Never create a stock
  rule at store S40" said in an earlier conversation, a task at S40 still got
  `create_stock_rule` as `next`, with its arguments filled. Given the caller's visibility, the
  hints now read the rules that apply to the task themselves (`ToolHintsService._standing`:
  `standing.standing_blocks`, the read the context makes, on the task's one encoding, which the
  tool index and the memories share, beside the catalog search and the procedures); the context
  passes its profile, which already lists them, and reads them once. The guard is the one the
  context has: no `next`, `args` or `missing` for the forbidden call, and a rule about another
  store, an "always" rule, or one superseded, replaced or forgotten forbids nothing. A tool
  choice now carries the rule as `forbidden` (`POST /v1/tools/hints`, `tool_search`, and
  `format=full` contexts): additive, an SDK client reads it as an extra field. A deployment
  with no memory indexed yet reads no rule rather than failing on the missing collection
  (`RetrievalEngine.ensure_collections`). Service only; the SDK is unchanged.
- A learned skill says which standing rule forbids its step with the tool hints off too. With
  `tools.hints=false` (no `ToolHints`), "Never create a stock rule at store S40" in the
  context's `standing_rules` and a task at S40, the skill line read only
  "create-a-stock-rule...: create_stock_rule (worked 100% of 3 runs)", and the model called it:
  the note came only from the hints (`ToolHints.forbidden`). Each skill's steps are now checked
  against the section's rules with or without hints (`hints.ruled`, the same `standing.forbids`
  test the hints apply, on the task's values; with hints, their verdict for a step they hinted
  stands), carried as `SkillView.forbidden` and rendered under the skill. A rule about another
  store or an "always" rule adds no note. Service only; the wire form of a skill is unchanged.
- A tool that changes something gets no argument values and no "missing" question when the task
  is a question. Asked "How many units of style ZZ999999 do we hold?", the Tools section listed
  `create_stock_rule` with `store='S12', style='ZZ999999'`, in another run `min_units = 1,
  max_units = 3`, and the model created a rule nobody asked for. Such a tool may still be listed
  as a candidate (it was already never the next step, `hints._may_lead`); a read tool is
  prefilled as before, and a write tool on a request to act is too. The question marks are the
  ones the hints already read (`?`, `？`, `؟`). Service only.
- An earlier request's values no longer fill another call's arguments. The `min_units = 1,
  max_units = 3` above came from the memory of the earlier request "Create a stock rule for
  ST-101 at S40, min 1 max 3.", whose words "min 1 max 3" the memory-text source
  (`hints._from_memory_text`) read as labelled values for any task. A memory's labelled value
  now fills an argument only when the memory is about what the task is about: it names an
  identifier or name the task names ("Acme Steel"), or nothing but the value itself ("their
  supplier id is SUP-40"). Service only.
- Of two values of a one-valued slot, the one said later stays current, whatever order they are
  read in. "I work at Globex now." (`occurred_at` 5 days ago) sent first, then "I work at ACME
  Corp." (45 days ago) in a separate call: consolidation closed Globex and kept ACME current, so
  "where do I work?" answered ACME. When each was said decides (`TemporalState.since`: the date
  the statement names, else its `occurred_at` - when it was stored if none was given), the order
  of reading only on a tie; a value said before the current one is stored as its history
  (`SUPERSEDED`, `superseded_by` the current one, `valid_to` where that one begins), the event-time
  rule ADR 0040 set for replacement across conversations, now on the consolidation path too. A
  replacement holds from when it was said, not from when it was read, on both paths, so a search
  as of six weeks ago (`as_of`) reads ACME and one as of yesterday Globex. And two conversations of
  one user read at the same time each compared themselves with a store the other had not
  committed to, and both values stayed current (2 of 6 users' batches under load): the queue runs
  one conversation's messages one at a time (#57), and now one user's statements are compared and
  written one message at a time too (a transaction-scoped advisory lock on the user, taken by the
  write of an observation only: reading the message - the model's work - still runs in parallel,
  and other users never wait). No new setting; service only.
- An agent run can no longer rewrite or forget what the user said. Asked "What is 12 times 7?",
  a run called `memory_update` on the user's "I raised PO-77812 for 2,000 corrugated boxes; it's
  late." and replaced it with "12 times 7 = 84"; the new version kept the user as its owner and
  `user:<u> said` as its subject and predicate, so every later context presented the agent's
  words as the user's. A memory a person said (a `user:` owner, or a `said` turn of a `user:`
  subject, which a harness may relay; `pipeline.said_by_a_person`) is refused to an agent by
  `memory_update`, `memory_forget`, `POST /v1/memories/{id}/supersede`, `DELETE
  /v1/memories/{id}` and restore, whatever its rights (403: "... is the user's own statement:
  an agent cannot supersede it; use memory_remember to add your note"). An agent still updates
  and forgets its own memories, and a version it writes is its own: its owner, a kind an agent
  states (`authored_type`), no person as subject. The user's and a tenant admin's updates are
  unchanged. Service only.
- Two values of a one-valued slot sent in one `history.add` batch ("I work at ACME Corp.", "I
  work at Globex now.") no longer both stay current. Each message's memories are formed by its
  own job, and the jobs of one batch ran side by side: each compared its statement with the
  store before the other had committed, so neither replaced the other, where two calls did. A
  conversation's messages are now read one at a time, in the order they were stored (the
  queue's `lock` on `memory.process_observation`, per thread; the post-commit dispatch defers
  them in outbox order); other conversations run beside them. Service only.
- A learned skill no longer hands over a call the user's standing rule forbids. With "Never
  create a stock rule at store S40" in the context's `standing_rules` section, a skill learned
  from three runs at S12 made `create_stock_rule` the hints' next step, prefilled at S40, and
  the model called it twice. A candidate a current "never" rule of the section forbids
  (`standing.forbids`: the rule says every word of the tool's name, as stems, and names no code
  or number the call does not have: the task's values and those found for its arguments) is
  no next step and gets no next-step bonus, nothing is prefilled or asked for it, and the
  Tools section and the learned skill's line say which rule forbids it
  (`ToolHints.forbidden`). A rule about another store, an "always" rule, and one replaced,
  superseded or forgotten (not in the section) forbid nothing. The "never" words are the
  standing words the section already reads (`standing.NEVER_WORDS`: English, German, Spanish,
  Arabic); a rule in another language matches a tool it names (`create_stock_rule`). The
  `/v1/tools/hints` endpoint and the `tool_search` memory tool read the stored profile, which
  has no such section, and are unchanged. Service only.
- A value of the wrong type is never prefilled. Asked "How many units of style ZZ999999 do
  we hold?", the hints prefilled `min_units = 'ST-101'` and `max_units = 'ST-101'` from the
  memory "S12 should never hold fewer than 2 or more than 6 units of ST-101": only the
  task's own values were held to the argument's declared type. Every source (a learned
  binding, the graph, the profile, a memory, the task) now goes through one check
  (`hints._as_declared`): a value that is no number for a `number` or `integer` argument, or
  no whole one for an `integer`, is no value of it, and the next source is read. Service
  only.
- An agent no longer writes the user's profile. A memory an agent states (`memory_remember`,
  `POST /v1/memories` with an agent on the request) as `USER` or `PREFERENCE` is kept as the
  agent's own `AGENT` memory, by the rule that already re-typed an agent-authored observation's
  readings (ADR 0013, now one function, `pipeline.authored_type`), so it is never a line of the
  pinned `user` block: a help-desk run that remembered an asset's owner ("omar (u-77)",
  `kind="USER"`) had every later context say the user is Omar. It keeps the audience it was
  given and is still retrieved. The user's own statements (no agent on the request, or their
  turn relayed by a harness) state their profile as before. Service only.
- A user's question no longer becomes a memory, and a statement said again no longer replaces
  itself. A question behind a heading with no question mark ("For employee e-401: how many
  trips this year ...") was read as a statement and kept as a lasting turn; the question word
  after a heading now opens a question (`statements._HEADING`). A turn whose every sentence
  asks still forms nothing, in any language and with `?`, `？` or `؟`, and a turn that also
  states something ("I moved to Pune. Which store is nearest?") keeps it. A user's turn in the
  same words in a later conversation was compared with the earlier copy as a replacement, and a
  request repeated in four runs had three copies served under "Earlier values (since
  replaced)": the same words replace nothing (ADR 0038). The copies stay one per conversation;
  said twice in one conversation it is one memory, as before. Service only.
- A learned skill reaches a task worded otherwise: a procedure was offered (the context's
  skills, the hints' plan) only when the task's pattern shared 60% of its words with the
  procedure's, so "MFA lockout again" or "Re-enrol two-factor for a user who is locked out"
  got nothing from a skill learned on "reset multi-factor authentication for a locked-out
  user" (the context abstained). A procedure the words miss now matches by meaning: the
  cosine of the task's vector to its pattern's, in the space every query is searched in (so
  every script), at the encoder's own `DenseModel.procedure_cosine` (0.45 for the
  multilingual encoder, 0.86 for the English one where it is the only space; 0, words alone,
  for the hash stand-in). Calibrated on the capability eval's MFA skill: 32 of 50 phrasings
  in five languages match, none of the other 450 procedural queries, nor "reset a store's
  POS terminal" (0.36). The word match stays the fast path and ranks first. The task is
  encoded once per request - the context hands the procedures the retrieval's own vectors,
  the tool hints share theirs with the tool search - and each pattern once per process (an
  in-process cache behind the embedding cache): about 1 ms per request for 100 visible
  procedures. One matcher (`modules/tools/matching.py`) serves the context and the hints.
  Service only; the SDK is unchanged.
- The grounding judge (`/v1/verify`) no longer rejects a run that called tools only because
  its claims are not in the context: the judge never sees the tool results, so every
  tool-built answer read as unsupported and a live test put a false reject in the review
  queue for 40 of 40 correct answers. Such a run gets no verdict unless a claim is
  contradicted; a fully supported answer still confirms, and a run without tools is judged
  as before.
- Concurrent forgets of related memories (twins, and what one replaced) no longer deadlock,
  refuse a memory a twin's forget had just removed as "not visible in this scope", or reopen
  a forgotten old value as CURRENT: a forget locks the memory, its twins and what they
  replaced in one statement, in id order, and decides under that lock; a memory forgotten
  meanwhile is a success (204), a memory outside the caller's scope is still refused.
- The capability eval's harness mode (`--mode harness`) wraps its agent with
  `h.wrap(..., run_timeout=)`: the harness had removed `timeout=`, so the mode failed with a
  `TypeError` before asking anything. Its grounding sampling is turned off with
  `without={"grounding"}` on that wrap: the `grounding_sample` it set on the harness's
  `Settings` is no field there and was silently ignored. Its runs no longer pass
  `without={"records"}` (the harness has no such name now: it refused the run); instead each
  question is asked as a user of its own, the scenario written for it, so what a run records
  stays in that question's scope. A scenario is written once per question. Service and SDK
  unchanged.
- What the service learns from, after a live learning test (memory, procedures, hints,
  approvals):
  - the grounding judge's verdict waits for a tenant admin's review and is never a person's
    vote; a reject cites only the memories behind contradicted claims, a confirm none, and a
    run that called tools moves no memory; a passage about something else no longer
    contradicts a claim (`CONTRADICTION_MIN_COVERAGE`, same script only);
  - an agent run's own words, its tools' errors and raw tool output form no memory;
  - an unlabelled run whose calls all worked is no evidence for a procedure, however old (the
    24-hour weak positive is gone), and neither is a `system` failure of a run whose calls all
    worked (a time limit, a model error);
  - a failed call and its retry are one procedure step; a value is a learned literal only when
    it is the same across runs of different tasks, and is never prefilled for a task naming
    another; Code Mode's meta-tools are no steps;
  - tool hints fill an argument only from the task's words that match it (its label, its
    spelling, its documented example's shape), read no number out of an identifier ("ST-101"),
    rank a general view (overview, summary, dashboard) below a specific tool, never make a tool
    that changes something the next step of a question, and offer no candidates when nothing is
    relevant and no plan is learned; a learned plan is spelled out once in the context;
  - a tool-call decision counts only on an interrupt of the calling run, naming its reviewer,
    once per interrupt, and an approval only once the run recorded that call; a learned rule
    never relaxes an administrator's `approve_when`;
  - `GET /v1/tools` says whether each entry is indexed (`indexed`), so a client can wait for
    tool search before its first hints; and the context leaves out its "Evidence status"
    section when a hinted tool answers the question.
- A learned "approve automatically" rule needs at least 2 different reviewers: one reviewer's
  approvals of a tool's calls, however many, no longer make it a suggestion (the reviewers are
  read from the counted decisions; no new table). And each call a run recorded backs one counted
  approval: the interrupt id is the client's, so naming a new one made one call back any number.
  `GET /v1/tools/approval-suggestions` may list fewer suggestions; accepting one that fewer
  than 2 reviewers support is a 409.
- The capability eval's learned-procedure scenarios learn again: the runner labels its recorded
  tool runs as a person (`source="human"`) through the tenant's administrator credential, so the
  label is applied as it arrives and taught from; it labelled them `system`, a run's own report of
  success, which teaches no procedure. Eval only; service and SDK unchanged.
- Tool search reads the arguments' descriptions: a catalog entry is embedded with what its input
  schema says each argument is (`properties.<arg>.description`, nested objects and array items
  included, three levels deep), each distinct text once and at most 4,000 characters, so a tool
  whose purpose only a parameter's description names is found. Each tool record carries the
  hash of the text it was embedded from, and `periodic.tools_refresh` re-indexes the records an
  earlier build wrote, so an existing deployment picks the new text up by itself. No new
  setting.
- `memory-reindex --prune` dropped the live tool-search collection: it counted only the
  knowledge and memories collections as live. The tools collection is live now.
- After a model change tool search stayed empty until each catalog entry changed: the reindex
  tool never rebuilt the tools collection. It now re-embeds every catalog entry (of the
  `--tenant` only, when given; `tools` in its report), and `periodic.tools_refresh` also
  indexes any entry that has no record.
- A tool first seen in a recorded call (a bare catalog entry `record` creates) was never
  indexed; `periodic.tools_refresh` indexes it, so tool search can offer it by name.
- Accumulated memory (ADR 0041, decision 10): statements that are links of a chain about one
  code ("Store 6474 belongs to Region G10" / "Region G10 is replenished from ...") no longer
  replace one another; a rule restated with a new code is stored, listed once and ranked
  newest; "Only list ..." and its translations are standing rules; a question about a code no
  evidence names, of a form the store holds others of, is INSUFFICIENT (a code the user
  supplies to a request is not); the backfill retires the graph facts of what it replaced.
- The backfill brings a store an earlier build wrote to what a fresh store holds: it marks
  the standing instructions an earlier build never marked (a rule restated with a new value
  was two current rules), keeps the rules the NLI head confirmed (it made them facts),
  turns a rule reading this build reads no rule in, left alone by its message, into the turn
  this build keeps, and composes each user's profile block again.

### Added
- Memory that is never cleared reads right (ADR 0041). Of a user's statements of the slot a
  question about now asks for, the newest is current and the older ones are history, in five
  languages ("Who is my regional manager?", "What's the reorder point for PX-90?", "What was
  the last order I raised?"); a question about what was keeps them. A bounded second hop
  follows the evidence to the thing it names ("Branch 512 is in District D7" -> District D7's
  dispatcher), keeping one name for two things apart by its qualifier ("this week" / "last
  week"). The user's standing rules, corrections and preferences that apply to a request come
  back as profile sections `standing_rules` and `preferences` in any conversation, a later rule
  superseding an earlier one, a format rule or a list whole. A turn and what the rules read
  from it rank as one document. Time words are read anchored to a named day, by season, and in
  German, Spanish, Arabic and Hindi. The abstention overlap reads stems; disarming an alarm,
  logging in and the German verb to mail ask for a value. "I care about ..." is a
  lasting preference ("I manage ..." stays a statement a later one replaces); "From now on, always ..." is a rule. No model anywhere.
- `make backfill` (`memory_service.tools.backfill`): brings a store an earlier build wrote up
  to this one in place while serving - replacement across each user's conversations in event
  time, then the index again; idempotent, resumable (`--state`), nothing deleted
  (docs/deploy/database.md). No new setting. Compose runs it on every `up` (the one-shot
  `memory-backfill` service, beside the API, its checkpoint on the `backfill` volume), so an
  upgrade is pull, then `docker compose up -d --build`; the checkpoint records
  `BACKFILL_REVISION`, and one from an earlier revision starts over. With no user left to
  bring up it exits 0 before loading a model.
- A question asking for a phone number, an e-mail address or a code or password that no
  evidence about what it names states - "the alarm code for Store 33" when only Store 31's is
  known - or for a month the evidence never names (an item naming no month is about the month
  it was said in, or its relative dates name), is INSUFFICIENT; the evidence stays in the
  bundle, a note says what is missing (`RetrievalSettings.coverage_check`). A memory-only
  bundle that shares no word with the question but carries a memory at a relevance of
  0.4 or more is no longer INSUFFICIENT (`related_evidence_relevance`). A user's "I
  finished Dune" replaces their "I'm reading Dune at the moment" as an earlier value in all
  five languages, whatever the NLI head reads. A message stored out of order (a model reads
  messages in parallel) is compared with what the user said after it too: event time
  decides which statement is newer (ADR 0040).
- A value a user replaces in a later conversation is no longer served as current. Since a
  user's words follow the user (ADR 0036) the old and the new statement were both current in
  every conversation, and the same-session update and recency cells fell to 0.04 and 0.33. A
  new statement is now compared with the user's own statements in all their conversations:
  same thing by a shared name or identifier (two things of one kind, "bike #3" / "bike #4",
  never), by one subject's single-valued slot read from both with two values (`lives_in`),
  or by the multilingual encoder; the NLI head decides. At 0.9 the old statement and every
  form of it (turn, fact, event, twins) are superseded; at 0.85, or 0.4 for a stated change
  (a correction, a lifecycle or status cue - now also a handover or a return, in five
  languages) about the same named thing or slot, it stays current as an **earlier value**. A
  fact a model misread as a standing rule is compared like a fact. With the tenant's
  `conflict_adjudication`, the model settles at most three related pairs per message that the
  head leaves in its unsure band. Forgetting or retracting the newer statement reinstates what
  it replaced. A failing head or model never costs the message
  (`memory_replacement_skipped_total`; decisions in `memory_replacements_total`). Migration
  0028 adds two partial indexes, online (ADR 0038).
- Current and history apart in the context: an earlier value is never among the current
  memories. It is served in a `history` section of its own (full context `history[]`, each
  `superseded: true`; "## Earlier values (since replaced)" in the rendered context; handles
  `h1`..), is no evidence for `/v1/verify`, and never comes without what replaced it: a search
  that finds an earlier value brings its replacement, before it, past the relevance floor. A
  sentence shown whole in its turn is not shown again beside it. New in the API and the SDK:
  `ContextBundle.history`, `ContextMemory.superseded` (ADR 0038).
- Replacement in the languages the NLI head reads weakly (ADR 0038): where the speaker lives,
  or that they moved, is read from the words in German, Spanish, Arabic and Hindi as English's
  rules read it, so "Ich wohne in Leeds" and "Ich bin nach Bristol gezogen" relate without a
  model; with the tenant's `conflict_adjudication`, a stated change whose first named thing the
  older statement names is put to the model whatever the head read ("Maria Lopez is back from
  leave" scores 0.02 against "is on leave" in Arabic). The lexicon reads first-person "finished"
  in Spanish ("terminé") and Arabic ("أنهيت") and German "zu Ende", and a Hindi cue matches with
  or without the nukta ("ख़त्म" / "खत्म").
  Without a model, a stated change that leads with a name or identifier the older statement
  carries, and that the encoder puts at 0.5 or closer to it, marks it as an earlier value
  whatever the head read (never a supersession).
  In German, a single capitalised word both statements use bare (no determiner, no number
  beside it) is a shared name ("Ich lese gerade Dune" / "Ich habe Dune zu Ende gelesen").
- Feedback review by target (ADR 0039, amends 0028): `GET /v1/feedback?review=pending&group=target`
  lists the queue one row per target with `votes`, `thumbs_up`, `thumbs_down`, distinct
  `voters` and `latest_at`; `POST /v1/feedback/approve` and `POST /v1/feedback/dismiss` decide
  in bulk by `feedback_ids` (1 to 500) or by target (every vote pending on it), with the admin
  key, idempotently (a vote no longer pending is returned in `unchanged`, never applied twice;
  an id the tenant does not have refuses the whole call with 404). `review=` also takes
  `approved` and `dismissed`, for reporting. SDK: `ctx.feedback.pending(group="target",
  review=...)`, `approve_many`, `dismiss_many`, `FeedbackTargetGroup`, `FeedbackBulkReview`.
  No migration.
- The capability eval suite (`benchmark/capabilities/`): eleven memory capabilities -
  single-fact recall, multi-hop, recency, update, abstention, forgetting, scale, procedures,
  corrections, implicit and explicit personalization - as 105 scenarios over five domains,
  1,110 phrasings in each of English, German, Spanish, Arabic and Hindi plus code-switched
  ones, with a deterministic dev/held-out split. It drives the running service through the SDK
  (`nollm`, `llm` and agent-harness modes), waits on the service's own readiness signals,
  scores the pushed context, the agent's search and the harness's answers, and records the
  baseline in `benchmark/results/capability_gate.json` as a ratchet: each cell's threshold is
  its best recorded accuracy, and a drop beyond the cell's own measured noise, or a context p95
  rise over 10 %, fails `make eval-capabilities-gate`. A PR is gated on the core set
  (`SET=core`, nollm) and the `llm_core` set (llm mode), each run on a store of its own that
  is dropped afterwards; scale and the full set run nightly. Every run forgets what it wrote when it ends, through the API
  (`--keep` to keep it) ([the capability eval suite](docs/eval/capabilities.md)). Measures;
  changes no behaviour.
- Statement kinds: every sentence a user says is labelled at write with what it does - a
  `FACT`, a standing `RULE`, a `CONDITIONAL_RULE` (an exception or a trigger about the world),
  a `STATUS` of a thing, a `CORRECTION`, or a `LIFECYCLE` change - and the kind is stored on
  the memories it produced (`system_metadata["statement_kind"]`, with a rule's
  `rule_trigger` and `rule_exception` as said). Cue words are data: a generic pack and a
  retail pack (`modules/memory/lexicon/`) in English, German, Spanish, Arabic and Hindi; what
  they leave open goes to the NLI head the service already loads (one pair for a sentence
  the packs are unsure of, none for one they settle), and to the tenant's model only when the
  head is unsure and only if the head confirms it. Retrieval is unchanged
  ([concepts](docs/guide/02-concepts.md#what-a-statement-does), ADR 0037). No migration.
  Only a rule that says it is for every time (a standing word, a recurring trigger, a
  universal obligation) is kept as a lasting rule; any other conditional instruction ("Tell me
  if the price drops") keeps its kind as metadata and is stored as before. A failing NLI head
  keeps the lexicon's labels (`memory_statement_labeller_fallback_total`). Measured on
  sentences a local language model wrote to order (`tests/eval/golden/statement_kinds_blind.json`,
  blind set 2): macro-F1 0.829 over the six kinds against 0.105 for the extractor before it,
  below it in no kind, language or cell, and no non-rule kept as a lasting rule.
- Learned skills: an agent learns from all of its users (its own tool records, whichever user it
  ran for, under one audience) and is offered what it learned in its context on its own -
  "Learned skills for this task", in full, matched to the task; nothing is published or
  approved. A learned skill reaches the agent's other users once two users produced it, and
  one whose runs opened the agent's own skill is shown as what it adds to it. Administrators
  list them (`GET /v1/skills?agent=`) and dismiss one (`POST /v1/skills/{id}/dismiss`)
  ([learned skills](docs/api/skills.md), ADR 0034, superseding 0033's drafts). Migration
  `0026_procedure_agent`. SDK: `ctx.advanced.skills.list()`, `.dismiss()`; `LearnedSkill`,
  `SkillView`.
- Search past conversations by message: `kinds=["message"]` (`POST /v1/recall`, the
  `memory_search` agent tool, `ctx.search`) reads this conversation's messages and then the
  user's earlier conversations', this conversation's first among equal matches; each item
  carries its `thread_id`. Another user's threads are never read; without a user, this thread
  only ([past conversations](docs/guide/04-retrieval.md#past-conversations)).

- Same-subject matching on the write path (ADR 0035, [concepts](docs/guide/02-concepts.md#when-two-statements-are-about-the-same-thing)):
  a subject respelled ("FORKLIFT-4", "forklift #4"), abbreviated ("PO-4471", "purchase order
  4471"; "DC 3", "Distribution Centre 3") or written in another script's digits ("المستودع
  رقم ٣") reinforces the memory it names instead of duplicating it. Candidates are also looked
  up by a few stored spellings of the subject (case, the first identifier's joins, pack
  aliases), so some older rows are found beyond the newest ones consolidation reads.
  Differing identifiers, short codes ("Store LA" / "Store AL", "C#" / "C++", "Sales SE" /
  "Sales"), their order ("Dock 3 door 4" / "Dock 4 door 3"), units, signs and decimal commas
  ("5 kg" / "5 lb", "1,5 kg" / "15 kg", "Level -1" / "Level 1"), dates, titles ("Mrs Patel" /
  "Mr Patel"), directions ("to" / "from Berlin") and legal forms ("Acme Inc" / "Acme Ltd")
  never merge, and a match that needs a plural folded, a title or connective dropped or the
  words reordered ("John Roberts" / "John Robert") is never merged by the service itself; with
  `conflict_adjudication` on, it is what the model is asked about. Abbreviations come from two
  vocabulary packs (data, `domain/vocabulary/`: generic and retail, always on) and from a
  tenant's own text where it defines one ("hazardous materials (hazmat)", "OOS stands for out
  of stock"), the tenant's definition winning over a pack's; nothing to configure.
  576 labelled pairs in five languages: no false merge (0 of 322 hard negatives, 0 in every
  class), merge F1 0.84 (exact subject strings before: 0.13).

### Fixed
- A document is `READY` only once it is findable. The parse job set `READY` before the index job
  it chains had embedded a chunk, so `wait_ready` returned while `search` and `context` still
  found nothing; with the worker busy (LLM-assisted enrichment on a slow model), the index job
  ran seconds later and the question asked at `READY` answered "Memory holds nothing". The
  document now stays `STAGED` through parsing and indexing, and the index job marks it `READY`
  after the embeddings are written, before graph enrichment
  ([documents](docs/api/documents.md)). When the index job gives up (its retries spent, or past
  the job timeout on a large file) the document is `FAILED` with `last_error` "index failed:
  ...", and `memory-reindex` indexes such documents, and `STAGED` ones with a parsed version,
  and makes them `READY`.
- The job worker's queue pool is sized for its four Procrastinate workers (two connections
  each), and their four LISTEN connections count against `connection_budget`; with four
  connections for all of them, pool checkouts timed out under load. Its request pool has a
  connection for every job it runs at once, and in `staging` and `prod` a `connection_budget`
  below what the worker needs stops it at start instead of being exceeded with a warning
  ([database](docs/deploy/database.md)). A worker starting no
  longer takes the jobs of one silent for 30 s (Procrastinate's default) but for 145 s
  (`TASKS.stalled_after_seconds`, derived from the heartbeat, the 90 s a worker rides a
  database outage out, its last try's pool timeout and the shutdown grace, plus a heartbeat of
  margin; a worker killed with -9 waits that long too),
  so a job no longer runs twice.
- `/v1/verify` records no verdict on a run whose context held no evidence. Against an empty
  context every claim is "unsupported" - one the run's own tools returned too - so the judge
  rejected such runs, their outcome became a failure, and an agent sampled for grounding
  (`TRELLIS_GROUNDING_SAMPLE`, 10 % by default) never learned a skill from them
  ([trust](docs/guide/06-trust.md)).
- The worker runs the `chat-fast` queue and the `embedding` queue - the jobs that make a
  memory, a document's chunks or a tool findable - on slots no parse, archive or graph job
  (nor, with a model, a summary; without one summaries are short and take them after
  indexing) can take, and the `graph` queue on slots of its own, in four pools whose computing
  slots come to about one per CPU (`tasks.worker_concurrency`): half are chat's (indexing's
  when no chat job waits), up to `tasks.indexing_concurrency` (2, a new setting; at most a
  quarter) indexing's, one the graph queue's and the rest every other queue's, chat and
  indexing first. Chat and indexing share their slots by priority, chat first, except that
  with a model indexing keeps its own (a chat job then waits on the model); the graph pool's
  slots wait on the model too, and it gets half the CPUs (at least 2) on top. With a slow model, observation extraction
  and graph enrichment held every slot, and a tool catalog published just before a question
  waited 14 s to be searchable; and a graph backlog - an import queues thousands of enrichment
  jobs, which outrank parsing, archiving, reconciliation and summaries - held every slot until
  it drained ([operations](docs/guide/11-operations.md#workers-and-periodic-jobs)).
- The job worker rides out a database that cannot do its queue statements for up to 90 s: no
  connection free in the queue pool, a full disk or no memory, a server shutting down or
  starting, a lost LISTEN connection (a connection lost mid-statement still ends the worker).
  Each is retried with a growing pause, logged (`worker.db_retry`) and counted
  (`memory_worker_db_retries_total`; `memory_worker_db_unavailable_seconds` says for how long).
  Under memory pressure one pool timeout in a heartbeat made Procrastinate stop the worker and
  the process exited 0, so a supervisor restarting on failure left it down; and a job-status
  write to a full disk stopped it too. Past the 90 s, or when a pool stops on its own, it now
  logs `worker.failed` and exits non-zero, and compose restarts it (`restart: on-failure`). A
  log line that cannot be written is lost and counted (`memory_log_lines_dropped_total`)
  instead of raising into the code that logged it
  ([operations](docs/guide/11-operations.md#observability)). The API is unchanged: its
  enqueue goes through the outbox, whose sweep dispatches what a failed enqueue missed.
- A write is findable within seconds while the graph is enriched by a slow model. Graph
  enrichment ran inside `memory.index` and `document.index`, and with an LLM enabled each such
  job held a worker slot for the model's calls (up to minutes on a small CPU model): with every
  slot taken, indexing, parsing and the other jobs waited up to six minutes, and a memory
  remembered just before a question was not in its context. With a model, enrichment is now a
  job of its own, `graph.enrich_memories` / `graph.enrich_document`, queued once the source is
  indexed, on the `graph` queue below indexing, in a pool of its own - never inside the index
  job - and never one at a time per tenant (so serialised, the capability eval's LLM run still
  had 552 enrichment jobs queued when its questions began, and they met a graph without their
  facts). Without a model the index job still enriches, once the source is findable: there it
  is tens of milliseconds, and as separate jobs the capability eval's writes settled 30 s later
  ([operations](docs/guide/11-operations.md#workers-and-periodic-jobs)).
- A Hindi statement that begins "आज से" ("from today": when a value took effect) was read as a
  standing rule, stored as a lasting preference and never compared with what it replaced. It
  is a fact now, as "from today", "ab heute", "desde hoy" and "اعتبارًا من اليوم" already were;
  "अब से" ("from now on") still makes a rule (ADR 0038).
- Same-subject lookup: an older statement past the window of recent rows consolidation reads
  was missed when its subject was spelled with different punctuation ("forklift-4" stored,
  "forklift 4" said): the spelling variants were derived only when the subject was not
  already lower-case, which the fact rule's subjects always are. Every word-and-identifier
  pair is now joined every way (a space, nothing, a hyphen, "#", "no."; "Nr.", "núm." and "nº"
  are read as joins too), for the lower-cased and the as-written forms, in any script
  (Devanagari and Arabic vowel signs included); another identifier is never produced, and
  "Forklift 3" and "Forklift 4" still never merge (ADR 0035). Both sides are compared
  case-folded (`lower(subject)`, index `ix_memories_scope_subject_lower`, migration 0027), so
  "Forklift 4" stored through the API is found by "forklift-4" said in a turn. Both sides are
  folded by PostgreSQL (Python's lower() and the database's differ, e.g. "ΟΔΟΣ"); an identity
  ("user:Alice") still matches only as written, and one in another case ("User:Alice") matches
  neither "user:alice" nor "user:Alice". The exact matches are read per kind like the
  recent window: a user's newest turns, all about "user:<id>", crowded their older facts out
  of one shared limit, so a person fact past the window was never replaced - the test that
  claimed it never left the window, and now does.
- "When I ask for a stock audit, always use a table" opened like a question, so nothing was
  stored; a "when"/"if" followed by a subject now opens a condition, and the rule is kept with
  its trigger. A standing rule is recognised wherever its "never"/"always" sits ("For weekly
  overviews, never include ..."), not only first in the sentence, and in German, Spanish,
  Arabic and Hindi as well; its exception clause ("unless I type 'include out of stock'") is
  kept with it (ADR 0037).
- Single-fact recall across conversations: "The master lock code for the hazardous materials
  cage in Warehouse 3 is 8492." said in one chat is answered in the user's next one. What a
  user says - their messages, decisions, feedback and their own `remember` - now defaults to
  `USER` (every conversation of theirs and every agent acting for them, never another person)
  instead of the thread it was said in; `visibility="THREAD"` keeps a statement to its
  conversation and `"WORKSPACE"` shares it with a team, as before. A user's turn relayed by an
  agent harness is the user's, no longer the agent's private note. Existing rows keep their
  audience ([concepts](docs/guide/02-concepts.md#scope-and-visibility-are-separate-on-purpose),
  ADR 0036).
- A user's sentence is no longer lost when a rule reads all of it: the turn is kept verbatim
  beside any reading that can lapse, merge or fade (a fact, a task, a procedure, an event, a
  decision) - "All seasonal merchandise must go to Facility B" survived only as a seven-day
  task - and the two take one slot in a bundle; forgetting, updating, retracting or
  correcting either one acts on both, as does a value replaced later in the conversation. A
  turn longer than 2000 characters is kept in sentence-cut pieces, up to six (about 12,000
  characters), instead of truncated after the first. The fact rule reads noun-phrase subjects
  of up to twelve words ("the master lock code for the hazardous materials cage in
  Warehouse 3"), not five; a longer clause or event is left to the event rule (ADR 0036).
- A key restricted with `may_act_as` to a user now reads that user's statements from all of
  their threads, and the other participants of a shared thread no longer read a user's
  default memories from it (ADR 0036).
- A document uploaded into a thread that did not exist yet reached `READY` but was never
  returned by `search` or `context`: its THREAD audience named a thread nobody had been
  granted. The upload now creates the thread for the uploader, as a first message does
  ([documents](docs/api/documents.md)); examples 04 and 06 no longer send a message first.
- A document chunk's text is now an exact slice of the parsed document. A long paragraph's
  sentences were re-joined with one space, which erased the source's own whitespace (two
  spaces after a full stop in PDFs), so chunk text no longer matched the document; the overlap
  between parts is a slice too. A long list is split between items first, so an item that
  fits is never broken across two chunks. Only a split table's parts, which repeat the header
  row, are not slices ([concepts](docs/guide/02-concepts.md#documents), ADR 0007).
- A footnote is indexed with the sentence that cites it (`Footnote to:` in the chunk's
  header): a note marked `*`, `†`, `‡`, `§`, `¶` (or doubled, superscript digits, `[^n]`)
  such as "§§ Butenafine, butoconazole, …" names neither its subject nor the analysis it
  belongs to, so no question about it found it. On the public PDF gate the CDC footnote moved
  from rank 36 to rank 4 for "Which drugs were included in the topical antifungal analysis?".
  Documents indexed before need a reindex to pick it up.
- A chunk's embedding was cached under the hash of its body, but the string embedded is the
  body with its header; the same passage under another title, section or situating context
  reused a vector of a different string. The key is now the hash of the embedded text.
- Context expansion and the graph's evidence chunks no longer add a passage that is already
  among the candidates under another record (a copy of the same document): ranking collapses
  such twins on `text_hash`, but these stages re-added them and spent their small budgets
  on them, crowding out companions the reader did not have. Expansion now also follows the
  best-ranked seed's edges first within an edge kind, and graph evidence keeps the facts'
  order, instead of the database's row order. Verification still fetches a twin when its
  own node is the required companion.

### Changed
- An end user's thumbs-down on a memory now waits for the administrator like any other vote,
  the owner's included (it retracted the memory on the spot before), and any reader of the
  memory may cast one (it was owner-only; a rewrite still is); an owner's `correct`/`edit`
  carrying new text is still applied at once, as are a run's own status, tool-call decisions,
  `/v1/verify` and the administrator's own word, and `DELETE /v1/memories/{id}`. One vote per
  voter per target: a voter's newer vote replaces their earlier pending one, which is kept with
  `review.state = "dismissed"`, `review.note = "replaced by a newer vote from the same user"`
  and `review.replaced_by` naming the newer vote, never applied, so repeated clicks count once
  (ADR 0039). No new review state: SDK 0.4.0 reads every record (it ignores `replaced_by`), and
  `author_record` and the grouped counts leave replaced clicks out. The rule holds across
  approvals: the same thumb as the voter's approved vote is stored dismissed with
  `replaced_by` naming the vote that counts, and an approved flip first undoes the vote that
  was actually applied (`projection.reversed`; an approved vote not yet applied is closed
  instead). Whether a record is a vote is decided by who sent it (`feedback.is_vote`), never
  by the `source` it claims.
  A `system` verdict on the caller's own run applies at once only when the credential may
  act as that agent (a bearer token naming a person waits), and an agent acting for a tenant
  admin edits only its own user's memories. Migration
  `0027_votes_replaced_by_subject` adds `feedback.review_replaced_by` (and the subject index under Fixed).
- The conflict adjudicator (`conflict_adjudication`) is asked about the closest stored memory
  on the same - or possibly the same - subject, instead of the closest sharing half its words:
  a fact restated in other words now reaches it, and a fact about another subject that merely
  shares words ("billing service" / "shipping service") no longer does. A pair the words leave
  undecided is scored by the multilingual encoder only when the model is enabled.
- The retail glossary's acronyms are read from the retail vocabulary pack, which adds `ASN`,
  `BOL`, `RTV`, `POG`, `BOPIS`, `WMS`, `3PL`, `FIFO`, `SOH`, `EDI`, `FC` and `LP` to its query
  expansion.
- The context's `procedures` (with `format=full`) is `skills` (`id`, `name`, `steps`,
  `with_skill`, `fixes`, `success_rate`, `runs`), and `tool_search`'s and `POST /v1/tools/hints`'
  `plan` has the same shape. Tool hints are computed for five or more tools (or the catalog);
  any toolbox gets the learned skills. SDK: `PromptContext.skills` replaces `procedures`.
- The service requires `bifrost-sdk>=0.3`: model calls send the gateway's deny-all MCP scope,
  which 0.3.0 introduced.
- The model-adapter contract tests that build or load a model carry the `models` marker and
  check for torch/sentence-transformers themselves, so CI (without the `models` extra)
  deselects them instead of skipping the whole module; the pure fingerprint test still runs.

### Removed
- Two learning features that never fed anything (migration `0030_drop_dead_learning`):
  - **Prefetch learning.** `/v1/context` pre-included memories an agent's earlier tool calls
    kept using for requests of the same pattern, from counts the `periodic.prefetch_learn` job
    folded every 5 minutes. On a live stack 0 of 60 runs pre-included anything and no counted
    item was ever eligible: a pull was keyed by the model's own query wording, which differs
    every run. Gone with it: the agent-tool pull log (a row per memory agent-tool call), which
    nothing else read - `POST /v1/verify` and a confirmed run's feedback only marked pulls
    used. Tables `agent_tool_pulls` and `prefetch_stats` are dropped. The context's
    `diagnostics.prefetched` key is no longer set.
  - **Procedure distillation.** With the `procedure_abstraction` model use the tool-learning
    job had the tenant's model write a procedure's title and strategy; no read path showed
    them. The use is removed from the model policy vocabulary (`LLMUse`): stored policies drop
    it, and its usage rows go with it. Columns `procedures.title`, `strategy`, `distilled` and
    `owner_principal` (whose key paid for it) are dropped. A learned skill is named from its
    task pattern, as it already was without a model. SDK `trellis-memory` 0.5.1: `LLMUse`
    loses `procedure_abstraction`.
- The `MEMORY__BLOB__PROVIDER` setting. The blob store follows from where the service runs:
  GCS when `MEMORY__SERVICE__ENVIRONMENT` is `staging` or `prod`, or when a GCS emulator is
  configured (`STORAGE_EMULATOR_HOST`); the filesystem otherwise. A leftover
  `MEMORY__BLOB__PROVIDER` is ignored ([configuration](docs/configuration.md#blob-storage-archives-documents-large-tool-outputs)).
- **SDK, breaking:** `ctx.advanced.memories.list()`. It took a cursor but dropped the next
  one, so it could not page: use `memories.iter()` for every memory, or `memories.page()` for
  one page and its cursor.
- **SDK, breaking:** `ctx.feedback.list_for()`, for the same reason: use
  `ctx.feedback.page_for(kind, id)` (`.items`, `.next_cursor`).
- **SDK, breaking:** `record_tool(output_summary=, sub_calls=)`. Nothing sent them: the
  service derives the summary from `output`. `POST /v1/tools/invocations` still accepts both.
- **SDK, breaking:** `MemoryClient(circuit_failure_threshold=, circuit_open_seconds=)`. The
  breaker opens after 5 failed calls in a row for 30 s
  (`trellis.memory.breaker.FAILURE_THRESHOLD`, `OPEN_SECONDS`).

### Documentation
- A Start-here README; the high-level design with the five Trellis repositories
  ([ARCHITECTURE.md](docs/ARCHITECTURE.md)); a sequence diagram per key flow
  ([flows.md](docs/flows.md)); a [configuration reference](docs/configuration.md) with every
  setting, kept in step with the code by a test; [troubleshooting](docs/troubleshooting.md),
  [versioning](docs/versioning.md) and this changelog.
- Numbered [examples](examples/README.md), simple to complex, that run offline against an
  in-process service: `make examples`, run in CI.
- `make docs-check`: every relative link and anchor resolves, and every snippet calls SDK
  methods and keywords that exist. Run in CI.
- Dated reports moved out of the user docs to `benchmark/reports/`, design records to
  `design/`; superseded handoffs, plans and logs deleted (git history keeps them). The model
  uses page merged into [chapter 8](docs/guide/08-models.md#the-twelve-uses).
- ADR headers carry their amendments (0004, 0009, 0021, 0022, 0023); ADR 0017 is closed as
  superseded by 0024-0026.
- `.env.example` lists `MEMORY__RETAIL_CALENDAR`, the one setting it was missing.

## 2026-10-04: SDK `trellis-memory` 0.4.0 (service unchanged at 0.3.0)

### Changed
- Lean context, tool-hint and recall responses (ADR 0029): the prompt form of `/v1/context`
  carries the rendered text and the tools that fit, `{name, confidence}`; the full form is
  structured data only; every number is in 0..1; empty keys are absent. Recall items no
  longer carry a citation string. SDK 0.4.0 models follow.
- The API surface (ADR 0030): database outages are a retryable `503`/`504` with
  `Retry-After`; every `413` is `PAYLOAD_TOO_LARGE`; every write honours `Idempotency-Key`;
  `201`/`202` carry `Location`; one cursor convention for every list; conditional GETs on the
  tool catalog and the agent tools; every schema field described.
- The runtime (ADR 0031): cache freshness by the audience a write changes; overload bounds and
  request deadlines; one connection budget per pod and PgBouncer support; readiness decided by
  PostgreSQL and the process; the job worker's lifecycle and metrics; Qdrant layout from
  settings; the tenant registry's invalidation channel.
- SDK resilience and dev defaults (ADR 0032): `Retry-After`, full-jitter backoff, retries of
  the read-only POSTs, status-classed errors, a circuit breaker, `MEMORY_URL` and
  `TRELLIS_API_KEY` defaults; `may_act_as` checks agents too; the admission gate behind a
  tenant switch, off by default; the forget cascade moves readers' revisions; a development
  tenant and a development envelope key in `dev` and `test`.
- A vote waits for the tenant administrator before it changes anything (ADR 0028).
- A conversation turn can be restated at ingest and searched with the turn, opt-in per tenant
  (ADR 0027); memories are ranked by a general fusion and four rules (ADR 0026); late
  interaction over two keys per memory (ADR 0025); a retailer's fiscal calendar
  (`MEMORY__RETAIL_CALENDAR`).

## 0.3.0: 2026-09-30 (service and SDK)

### Removed
- The one-release aliases 0.2.0 kept: `POST /v1/files` and the `X-Memory-*` header spellings
  (`POST /v1/tools/record` had gone before), and the SDK's `ctx.files`. One route per
  operation, one spelling per header.
- `query_decomposition` as a model use: a model call on the read path took 3.2-12.2 s against
  a 300 ms budget.

### Changed
- The SDK's surface: the per-turn verbs are on the bound context (`context`, `remember`,
  `update`, `forget`, `search`, `history`, `feedback`, `record_tool`, `tool_hints`, `verify`,
  ...), the conversation is `ctx.history` (`add`, `thread`, `update`, `delete`) where it was
  `chat.*`, and everything else is under `ctx.advanced`.
- The multilingual runtime (ADR 0024): every query and record in every language is encoded
  in a multilingual dense space beside the English one, with a multilingual grounding model.

## 0.2.0: 2026-09-28 (service and SDK)

### Changed
- Trellis names and API conventions (ADR 0022): the SDK is `trellis.memory` (was
  `universal_memory`); the scope headers are `X-Trellis-Tenant`, `-Workspace` and `-User`;
  errors are RFC 9457 problem documents; W3C `traceparent` is continued and `X-Trace-ID`
  returned; operation ids are `<tag>.<function>`. The old spellings were kept as aliases for
  one release.
- Tenants, API keys and workspaces are the service's own (ADR 0021); feedback, cursor
  pagination and agent model keys (ADR 0023).
