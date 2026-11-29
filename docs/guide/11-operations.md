# 11 · Operations

> Everything an operator needs to run the service: what `docker compose up` starts and in
> which order, the short list of settings that are deployment facts and the long list of
> values that are deliberately constants, what hardware it has been measured on and what it
> is sized for, every background job and its schedule, migrations and reindexing, and what to
> watch.

**Previous:** [10 · Architecture](10-architecture.md) · **Next:** [12 · Testing and gates](12-testing-and-gates.md) · **Up:** [Documentation](../README.md)

---

## Deploying

### The compose stack

`docker compose up -d` on a fresh checkout reaches a working service with no manual steps
(`docker-compose.yml`): it fetches the model weights, applies both database schemas, then
starts the API and the worker, and beside them brings any memory an earlier build stored up
to this one (`memory-backfill`). Upgrading is the same command after a pull (`git pull`, then
`docker compose up -d --build`).

```mermaid
flowchart LR
  PG[("postgres:16-alpine")] --> FDB["openfga-db-init<br/>(creates the openfga database)"]
  FDB --> FM[openfga-migrate] --> FGA["openfga v1.18.1"]
  PG --> MIG["db-migrate:<br/>alembic upgrade head +<br/>ensure_queue_schema"]
  MF["model-fetch:<br/>download_models into ./models"]
  QD[("qdrant v1.18.2")]
  DF[("dragonfly v1.40.1<br/>--maxmemory=1gb")]
  PG & QD & DF & MF & MIG --> API["memory-api :8080<br/>(healthcheck start_period 600 s)"]
  FGA -.->|started| API
  PG & QD & DF & MF & MIG --> WK["memory-worker<br/>(2 CPUs, one math thread)"]
  PG & QD & DF & MF & MIG --> BF["memory-backfill<br/>(one-shot, beside the API)"]
  subgraph profiles[Optional profiles]
    VAL["memory-validate (validation)"]
    OT["otel-collector, prometheus (observability)"]
  end
```

| Service | Role | Notes |
|---|---|---|
| `postgres` | the source of truth and the job queue | `max_connections=200`, `shared_buffers=256MB` |
| `qdrant` | the search index | REST on 6333, gRPC on 6334 (the client queries over gRPC) |
| `dragonfly` | the cache | Redis protocol; `--maxmemory=1gb` |
| `openfga` (+ `openfga-migrate`, `openfga-db-init`) | relationship tuples | its own database on the same PostgreSQL |
| `model-fetch` | one-shot: the frozen model set into `./models` | about 1 GB the first time, skipped afterwards |
| `db-migrate` | one-shot: Alembic, then Procrastinate's own schema | `tools/ensure_queue_schema.py` — neither schema is created on boot |
| `memory-api` | the HTTP service | `start_period: 600s`: loading the models takes minutes on a cold start, and without it the stack reported unhealthy while it was still legitimately loading (ADR 0019 context recorded ~6 minutes) |
| `memory-backfill` | one-shot: `tools/backfill.py` brings memory an earlier build stored up to this one, while the API serves | its checkpoint is the `backfill` volume: the next `up` of the same release skips every user finished and exits before loading a model; a release that changes the backfill (`BACKFILL_REVISION`) starts over; nothing waits for it ([deploy/database.md](../deploy/database.md#upgrading-a-store-an-earlier-build-wrote-no-clearing)) |
| `memory-worker` | background jobs | `cpus: '2'`, `OMP_NUM_THREADS=1`: ingestion must not bid for the cores the query path is measured on |
| `memory-validate` | profile `validation`: runs `make validate` against the real services with the repository bind-mounted | chapter 12 |
| `otel-collector`, `prometheus` | profile `observability` | `deploy/otel/collector.yaml`, `deploy/prometheus.yml` |

**No model endpoint is in the stack.** Configure the harness only and memory follows: the
harness registers each agent's endpoint and the service calls that agent's model. The
service's own endpoint, for agents that registered none, is any OpenAI-compatible API (a
Bifrost gateway: `deploy/bifrost/README.md`), given by `LLM_BASE_URL` and the other `LLM_*`
(chapter 8). With neither, the service runs, recall-only: it keeps each message as said and
retrieves it, and reads nothing from it (ADR 0056). Production needs a model.

**The image** (`deploy/Dockerfile`): `runtime` is Python 3.12 slim with the extras named by
the `EXTRAS` build argument — `gcp models docling` by default, because the default parser is
Docling and a default build must be able to honour a default setting; text-only deployments can
build with `EXTRAS="gcp models"`. It swaps OpenCV for its headless build and installs
Tesseract when Docling is included. `validation` adds the dev tooling and every extra.

### What a production deployment changes

| In dev compose | In production |
|---|---|
| blobs on the filesystem (`/data/blob`) | GCS — chosen by itself when `service.environment` is `staging` or `prod`; set the buckets |
| `.env.example`'s `TRUSTED_DEV_API_KEYS=["dev-key"]` (`trusted_dev` mode) | remove it; set `MEMORY__AUTHENTICATION__BOOTSTRAP_ADMIN_KEY` (at least 32 characters), onboard tenants, then unset it — refused otherwise (`_production_guards`) |
| every store in the compose network | external PostgreSQL, Qdrant, Dragonfly and OpenFGA; the target is a single VM with external stores (ADR 0019 status) |
| `.env.example`'s `LLM_BASE_URL` pointing at a local gateway | your endpoint's URL, or unset to call only the endpoints agents register |

Onboarding after deployment: `POST /v1/admin/tenants` with the bootstrap key returns the
tenant's first admin key once ([api/admin.md](../api/admin.md)). `tools/onboard.py` is an
operator tool that grants a user tenant membership or tenant admin directly in the
authorization store.

---

## Configuration: deployment facts only

`config/settings.py` is "the operator's surface, and nothing else": where the stores and the
gateway are, the secrets, ports and worker counts. Sources, highest first: environment
variables (`MEMORY__SECTION__KEY`), then `.env`, then `secrets.env` (git-ignored), then
defaults. Every credential is a `SecretStr`, and `/version` shows a redacted snapshot.

**Every setting** (45 under `MEMORY__`, plus `WEB_CONCURRENCY`, `LLM_BASE_URL`,
`LLM_API_KEY`, `LLM_GATEWAY`, `LLM_AUTH` and `OTEL_EXPORTER_OTLP_ENDPOINT`), with its default, a working example
and whether the service works it out for itself, is in the
[configuration reference](../configuration.md); a test keeps that page, `.env.example` and the
code in step. The ones a deployment always sets:

| Variable | Why |
|---|---|
| `MEMORY__SERVICE__ENVIRONMENT=prod` | turns on the production guards (no development keys, a long bootstrap key) and stores blobs in GCS |
| `MEMORY__DATABASE__URL`, `__DIRECT_URL`, `__CONNECTION_BUDGET` | PostgreSQL, behind PgBouncer when there is one ([deploy/database.md](../deploy/database.md)) |
| `MEMORY__SEARCH__QDRANT_URL`, `MEMORY__CACHE__URL`, `MEMORY__AUTHORIZATION__OPENFGA_API_URL` | the other stores |
| `MEMORY__BLOB__CHAT_BUCKET`, `__FILE_BUCKET` | the archive (GCS) |
| `MEMORY__AUTHENTICATION__BOOTSTRAP_ADMIN_KEY` (then unset), or `__JWT_JWKS_URL` | how callers authenticate |
| `MEMORY__AGENT_CREDENTIALS__*` | before any model endpoint is registered |
| `LLM_BASE_URL` (optional) | the service's own model endpoint; unset, only registered endpoints are called |

What is **derived** is derived: the model is available when an endpoint can resolve, the
authentication mode follows from the credentials configured, tracing follows from its
endpoint, worker counts follow the CPUs the container may use. Domain code never reads
environment variables.

### What is deliberately a constant

Everything that makes the product what it is lives in `config/constants.py`, and "nothing here
is read from the environment. Changing a value is a code change, reviewed like one." The
reason is recorded at the top of the file: three value sets and three mechanisms used to
configure the same retriever, "so the service that was benchmarked and the service that
shipped were never the same artefact".

| Constant group | Examples |
|---|---|
| `FROZEN_MODELS` | the encoders, ColBERT, NLI, revisions, runtimes, graph files, the relevance floor (chapter 8) |
| `RetrievalSettings`, `FINAL_K`, `DEPTH_RATIO` | depth, arm weights, timeouts for entity search and query expansion, expansion budget |
| `ContextSettings` | token budget 8,000, conversation window 20 turns (messages form; 20 messages rendered) and 2,000 tokens unless the request names its own, a read bound of 1,000 messages, access-counter flush |
| `MemoryIntelligenceSettings` | dedup thresholds, verbatim turns, preceding-turn key, forgetting half-life and threshold |
| `GraphSettings` | the 150 ms traversal budget, pool sizes, entity-route limits, summary bounds |
| `NLISettings` | grounding thresholds and band |
| `LLMTuning`, `LLMTransport` | model tiers (`auto`), timeout, retries, breaker |
| `CacheTuning`, `DatabaseTuning`, `TaskTuning`, `AuthorizationTuning` | TTLs, pool recycling, job retries and timeouts, outbox and audit retention, OpenFGA timeouts |
| service | `RATE_LIMIT_PER_MINUTE` 6,000 + `RATE_LIMIT_BURST` 200, `MAX_BODY_BYTES` 25 MB, `LOG_SOURCE_TEXT = False` |

There are no `MEMORY__MODELS__*` variables. A tenant's rate limit and retention are per-tenant
data set through the admin API, not settings. Tests and benchmarks replace values through
`Overrides` in code.

---

## Hardware

**What it is sized for.** A single 8 vCPU VM with external stores (ADR 0019 status). The
arithmetic in the code is three uvicorn workers with two intra-op model threads each, and a
worker capped at two CPUs (`DenseModel.threads`, `_model_threads`, `docker-compose.yml`). CPU
only (chapter 8).

**What it has been measured on.** A 2015 Intel i5 laptop with no AVX2 in the Docker VM, VM
memory limited to 5.8 GB, shared with other workloads (`docs/MEASUREMENTS.md`). On it, model
off: `/v1/context` p50 305 ms / p95 525 ms, of which two encodes and two hybrid searches are
about three quarters (§8.7). Every latency and throughput figure there is specific to that
box; quality figures are not. **The 300 ms p95 target is set for the 8 vCPU VM and has not been
measured there**; `make bench-model-throughput` exists to be run on the target and
`make load-test` from a separate machine.

**Disk and ingest.** The late-interaction vectors are the largest thing a point holds: about
5 KB for a memory and 65 KB for a 512-token chunk at half precision, on disk (ADR 0025); the
context key's own ColBERT vectors add about 22 KB per memory (ADR 0026, 169.9 MB for 7,787
memories). Each memory is encoded under two keys by two dense encoders and by ColBERT, which
ADR 0025 puts at roughly three times the per-turn ingest cost of the single-key layout; the
second late encode adds 30 ms CPU per memory on its host (ADR 0026). Raw chat and files are
archived as zstd segments; level 6 compressed a synthetic chat 5.6× (ADR 0006, synthetic data —
re-measure on a real corpus).

---

## Workers and periodic jobs

Every job is registered in one place, `modules/jobs/registry.py`, and every enqueued task name
must have a handler there (`tests/unit/test_job_registration.py`). Jobs run on named queues;
interactive work is prioritised over indexing, summaries and imports (`QUEUE_PRIORITY` in
`ports/tasks.py`). The worker runs four pools (`worker_pools`), whose slots that compute come
to about one per CPU (`tasks.worker_concurrency`): every job of the process shares its CPUs,
its GIL and its event loop, and each model serves one call at a time.

| Pool | Queues, first first | Slots (1 / 2 / 4 / 8 CPUs) | Why |
|---|---|---|---|
| chat | `chat-fast`, `embedding`; without a model then `summary` | half the CPUs, at least 1 (1 / 1 / 2 / 4) | a remember's job, which a write waits for; no parse, archive or graph job (nor, with a model, a summary) can take these slots, and indexing runs there only when no chat job waits |
| indexing | `embedding`; without a model `chat-fast` first and `summary` last | up to `tasks.indexing_concurrency` (2), at most a quarter (1 / 1 / 1 / 2) | with a model, chat jobs wait on it and these slots stay indexing's, so a write turns findable; without one, chat jobs are short and go first, as in one pool |
| graph | `graph` | with a model, half the CPUs and at least 2, on top (2 / 2 / 2 / 4); 1 without one | enrichment waits on the model; without one the index job enriches, and the slot only drains jobs queued while a model was configured |
| shared | `chat-fast`, `embedding`, then every other queue | what is left, at least 1 (1 / 1 / 1 / 1; with a model 1 / 1 / 1 / 2) | parsing, archiving, feedback, learning, summaries |

So chat and indexing share their slots by priority, chat first, as they did in one pool:
during a burst of writes chat has them, after it indexing does. Parsing, archiving, a graph
backlog and, with a model, summaries run beside them, never in their slots; without a model
summaries are short (under 0.2 s at p95) and take those slots after indexing, as in one pool:
on the shared pool's one slot the capability eval's summaries finished 11 s after main's. Every pool has at least one slot,
so below 4 CPUs four slots compute: the bulkhead wins, and the extra slots wait their turn on a
model. In one pool, jobs waiting on a slow model held every slot and indexing waited minutes
behind them, and a graph backlog (an import queues thousands of enrichment jobs, which outrank
parsing, archiving, reconciliation and summaries) held every slot until it drained. With pools
that kept chat and indexing apart (a chat slot of its own, 2 indexing slots, as many graph
slots as CPUs), the capability eval's writes, which wait for their `memory.process_observation`
jobs, took 340 s instead of 230 s on 4 CPUs. Each pool keeps one listening connection outside
the queue pool.

| Job | Queue | Triggered by | Retries | Does |
|---|---|---|---|---|
| `memory.process_observation` | `chat-fast` | each message | 5 | the memory pipeline (chapter 10) |
| `memory.index` | `embedding` | every memory change | 5 | index or remove, bump revisions, queue a profile refresh; the graph enrichment, queued with a model and run here without one |
| `graph.enrich_memories` | `graph` | `memory.index`, with a model | 5 | the memories' entities and relations |
| `document.parse` | `document-parse` | upload | 3 | parse, hierarchy, chunks, Document Context Graph |
| `document.index` | `embedding` | parse | 5 | index chunks and summaries, mark the document `READY`, then the graph enrichment (queued with a model, run here without one); when it gives up, the document is `FAILED` ("index failed: ...") for `make reindex` (`python -m memory_service.tools.reindex`) to finish |
| `graph.enrich_document` | `graph` | `document.index`, with a model | 5 | the document's entities and relations |
| `archive.stage_message` | `archive` | each message, 60 s coalesced per thread | 10 | compress, upload, verify, manifest (ADR 0006) |
| `feedback.project` | `reconcile` | an applied verdict | 3 | apply it (chapter 6) |
| `summary.refresh` | `summary` | every 20 messages | 3 | the thread's durable summary, then its searchable episode |
| `episode.index` | `summary` | a message's window closing; a thread deleted | 3 | re-index the episode, or remove it once the thread is gone |
| `profile.refresh`, `profile.query` | `summary` | user facts; due standing questions | 3, 1 | the pinned profile blocks |
| `tools.index` | `embedding` | catalog upsert | 5 | the tools search collection |
| `memory.consolidate` | `graph` (the model-waiting pool) | new facts about a person, 60 s debounced, one job per person while they wait; at most 4 of a tenant's at once | 3 | fold the person's new facts into their beliefs: one model call (use `reflection`), then the citation check; queues itself again for facts it left (`modules/memory/consolidation.py`) |
| `belief.index` | `embedding` | a belief change; a forgotten source | 5 | index current beliefs for recall (`kind=belief`), remove the rest |

```mermaid
flowchart TB
  subgraph minute[Every minute]
    OS["periodic.outbox_sweep<br/>re-dispatch outbox rows the fast path missed"]
  end
  subgraph five[Every 5 minutes]
    RC["periodic.reconcile: outbox sweep, archive repair,<br/>re-queue jobs whose worker stopped heartbeating (145 s)"]
    PQ["periodic.profile_queries: due standing questions"]
    TL["periodic.tools_learn: procedures and procedural edges"]
    TR["periodic.tools_refresh: index catalog entries with no record or older text<br/>(once per worker process per 6 h)"]
  end
  subgraph hourly[Hourly]
    EX["periodic.memory_expire (:29)"]
    AP["periodic.archive_purge (:17)"]
    IP["periodic.idempotency_purge (:43)"]
    OP["periodic.outbox_purge (:53): dispatched rows over 24 h"]
    RA["periodic.read_audit_purge (:07): rows over 400 days"]
    CP["periodic.consolidate_pending (:41): people waiting over an hour, with a gateway; belief history past 3 versions"]
  end
  subgraph six[Every 6 hours, only with a gateway configured]
    RF["periodic.memory_reflect (:53): groups not about a person"]
    CN["periodic.memory_connect (:19)"]
  end
  subgraph daily[Daily]
    RT["periodic.retention (03:37): tenant retention_days"]
    FG["periodic.memory_forget (04:11): archive idle, low-scoring memories"]
  end
```

Times are the cron expressions in the registry. Two notes that came from incidents, recorded
in the registry itself: the outbox sweep used to be registered but never scheduled, which left
writes answered `202` that never became memories — it now runs every minute and is "the floor
on how late a write can become a memory when the fast path misses it"; and outbox rows were
never deleted until `periodic.outbox_purge` was added (dead rows are kept).

Every job runs inside its own LLM accounting scope, so a job's model tokens are logged per job
(`job.llm_tokens`) and never leak into a request that ran it inline.

---

## Migrations and reindexing

**Schema.** Alembic owns the application tables (`migrations/versions/`, 0001 to 0022);
Procrastinate owns its own and installs them through its API (`tools/ensure_queue_schema.py`).
`make migrate` and the compose `db-migrate` step run both. CI applies every migration, rolls
all of them back and applies them again (chapter 12). Some migrations must land before new
code starts: ADR 0021's rollout note says migration 0014 had to be applied before the first
new-code instance because the request path read the new tables, and that its partial index was
built without `CONCURRENTLY`, holding writes to `memories` for the build. Read each ADR's
rollout section before upgrading across it.

**OpenFGA model.** The provider rolls the authorization model forward itself: when the store's
latest model differs from this build's, the build's model is written and used, reusing any
model in the history with the same meaning (ADR 0021).

**The search index.** Qdrant is derived from PostgreSQL. `make reindex` (`tools/reindex.py`)
rebuilds every `READY` document's chunks and summaries and every `CURRENT` memory, per tenant
or all; `REINDEX_ARGS="--drop"` deletes the current collections first; `--prune-dry-run` then
`--prune` retires an old collection generation; `make reindex-image` runs the same inside the
runtime image on a host without the model runtime's wheels. A reindex is required whenever a
fingerprint changes — an encoder, a graph file, the key layout (`mk2`, `mk3` in ADR 0025 and
0026) — and until `--prune` runs the previous generation keeps serving, so a rollback is a
revert of the build ([MULTILINGUAL-RUNTIME.md](../MULTILINGUAL-RUNTIME.md#moving-an-existing-tenant-the-reindex-path)).

**Backfills.** After an upgrade, `tools/backfill.py` brings the memory an earlier build stored
up to the new one, in place and while serving: compose runs it on every `up`
(`memory-backfill`), elsewhere `make backfill BACKFILL_ARGS="--state <file>"`
([deploy/database.md](../deploy/database.md#upgrading-a-store-an-earlier-build-wrote-no-clearing)).
A tenant that opts into `memory_restatement` restates earlier turns with
`python -m memory_service.tools.restate --tenant <id> [--limit N] [--force]` (ADR 0027).

**Clean-up after turning a model on.** Messages stored before a model read them were read by
the word patterns: pasted text became its user's rules and profile ("Please summarise this
bio: ... My email is ..." its e-mail), a friend's "Keep it up!" an instruction, and requests
were kept as things they said. A recall-only service (ADR 0056) adds no more of them, and
keeps what it holds until this runs. `python -m memory_service.tools.clean_up --tenant <id> [--user <id>] [--before
YYYY-MM-DD] [--limit N]` reads them again with the model and reports what it would forget;
`--apply` forgets it, through the same path as a person's "forget this". One model call per
message, on the tenant's own policy and the author's key; run it again for the messages it
counts as `unread`
([ADR 0050](../adr/0050-what-was-stored-before-a-model-read-messages-is-read-again.md)).

---

## Observability

**Probes** ([api/admin.md](../api/admin.md#operations)). `GET /health/live` is always `200`
while the process is up and checks nothing outside it. `GET /health/ready` is `200` when every
dependency answered (`ready`) or one other than PostgreSQL is down (`degraded`), and `503`
when PostgreSQL is down or the process has begun shutting down (`not_ready`). Mandatory:
`postgres`, `process`. Reported but never failing readiness: `qdrant`, `openfga`, `blob`,
`task_queue`, `cache`, `llm` - a shared dependency blinking used to take every pod out of
rotation at once, and the routes that need a missing store answer 503 themselves (ADR 0031).
The answer is reused for 3 s and each ping is bounded at 2 s. Wire the load balancer to
`ready`. `GET /version` reports which provider is
**running** per port and lists every place it differs from what was configured under
`degraded` — check it before believing a benchmark.

**Metrics.** Prometheus at `/metrics` (`observability/metrics.py`): request counts and
latency, per-stage timings (`memory_stage_seconds`), jobs, cache operations, authorization
denials, dependency up, evidence status, memory decisions, LLM requests, tokens and latency,
grounding claims, graph budget expiries, archive bytes, reconciler repairs, dropped audit
entries, and the overload signals: `memory_model_queue_waiters` and
`memory_model_queue_rejected_total` per model, `memory_request_deadline_exceeded_total` per
route class, `memory_db_pool_checked_out` / `memory_db_pool_capacity` per pool. `memory-api`
with more than one worker sets `PROMETHEUS_MULTIPROC_DIR` (emptied at start), so a scrape
is every worker's values summed (`# SCOPE: all N API worker processes`); started any other
way with several workers, the banner says the series are one worker's share
(`docs/MEASUREMENTS.md` §5c).

**The job worker** serves its own series on `MEMORY__TASKS__METRICS_PORT` (9464):
`memory_queue_depth` and `memory_queue_oldest_lag_seconds` per queue,
`memory_outbox_backlog`, `memory_consolidation_lag_seconds` (how long the person waiting
longest for consolidation has waited), `memory_jobs_failed_terminal` per queue,
`memory_worker_running_jobs`
and `memory_worker_last_sample_timestamp_seconds` (sampled every 15 s; a stale value is a
worker that cannot reach its database), `memory_worker_db_retries_total` per operation
(`query`, `listen`) and `memory_worker_db_unavailable_seconds`. The compose healthcheck reads
that port. On SIGTERM the worker stops fetching, gives running jobs 30 s, then aborts and
releases the rest for a retry; compose's `stop_grace_period` for it is 45 s. A database that
cannot do a queue statement - no connection free in the queue pool, a full disk or no memory
(SQLSTATE class 53), a server shutting down or starting (57P01-57P03), the LISTEN
connection lost - is ridden out for 90 s (`TASKS.worker_db_outage_seconds`): each retry is
logged (`worker.db_retry`) and counted, after a pause growing from 0.5 s to 10 s, and the
gauge says for how long. Those statements did not take effect (never ran, or rolled back), so a retry
never applies one twice. A connection lost mid-statement is not retried (whether it committed
is unknown): the worker exits non-zero. A worker starting prunes only workers silent for 145 s
(`TASKS.stalled_after_seconds`, derived: a heartbeat's 10 s + the 90 s outage + the 5 s its last
try waits for a pool connection + the 30 s shutdown grace, and a heartbeat's 10 s of margin),
so it never takes the jobs of one that is riding an outage out; the price is that the jobs of a
worker killed with -9 are re-queued after 145 s, not 30 s. Past 90 s (`worker.db_unavailable`), or when one of its pools
stops on its own, the worker logs `worker.failed` and exits non-zero for its supervisor to
restart it (compose: `restart: unless-stopped`, which also brings it back after a reboot). One pool timeout in a heartbeat, or one job-status
write to a full disk, used to stop it, and the process exited as if asked to. A log line that
cannot be written (stdout's disk full) is lost and counted (`memory_log_lines_dropped_total`),
never raised into the code that logged it.

**Overload.** A read (GET, `/v1/context`, `/v1/recall`, `/v1/tools/hints`) that runs past
5 s, a write past 15 s, `/v1/verify` past 15 s is answered `504` `TIMEOUT` (retryable);
uploads and probes have no deadline. A model queue past 32 waiters answers `503` at once.
The 504 leaves at the deadline even when the request's model batch is in the model's thread:
the batch finishes there and the model's permit goes back when it does, and a cancelled
request scores none of its remaining batches. A request waiting for an in-process model is
served before a background job waiting for it (the verify path and the statement labeller
share the NLI head).
uvicorn refuses past 128 concurrent connections per worker and keeps idle keep-alive
connections for 65 s (above the SDK's 30 s and the usual 60 s load-balancer idle timeout;
uvicorn's own default of 5 s closed connections clients were about to reuse). The values are
`constants.OVERLOAD` (ADR 0031).

**Traces.** OpenTelemetry spans per stage, exported over OTLP/HTTP when
`OTEL_EXPORTER_OTLP_ENDPOINT` is set; W3C `traceparent` is continued from the caller and
returned on every response with `X-Trace-ID` (ADR 0022). The worker reports as
`trellis-memory-worker`.

**Logs.** Structured JSON with tenant, thread, session, turn, agent run, request, correlation
and trace fields. Source text — prompts, model output, message bodies — is never logged
(`LOG_SOURCE_TEXT = False`).

**Not built:** OpenLineage events for processing lineage. Nothing under `src/` emits them
(the name appears only in a docstring of `domain/evidence.py`). Claim provenance is
`EvidenceRef` and execution is traced; processing lineage is not exported.

---

## Runbook: the questions that come up

| Symptom | Look at |
|---|---|
| a write was acknowledged but nothing is retrievable | `GET /v1/jobs/{id}`; outbox rows still pending (the sweep runs every minute); `memory_jobs_total` |
| readiness is `degraded` | which dependency is down in the body; requests that need it answer 503, the rest are served |
| clients see 503 / 504 under load | `memory_model_queue_rejected_total`, `memory_request_deadline_exceeded_total`, `memory_db_pool_checked_out` against `memory_db_pool_capacity` |
| jobs pile up | the worker's `memory_queue_depth` and `memory_queue_oldest_lag_seconds`; `memory_outbox_backlog` rising means the relay, not the worker |
| a benchmark number looks wrong | `/version` → `degraded`; any `representative: false` in the artifact (chapter 12) |
| graph facts are missing under load | `memory_graph_budget_expired_total`: the 150 ms budget is stopping traversals |
| a model use is not running | `GET /v1/agents/model-key` (`source` and `reason`: which endpoint, and why), the tenant's policy (`GET /v1/model-key/policy`), `memory_llm_assist_total` |
| search returns nothing after a model change | the collection fingerprint changed: `make reindex` |

---

## What to read next

- How the gates that guard all of this are produced and checked → [chapter 12](12-testing-and-gates.md)
- Install and the twenty-line agent → [README](../../README.md#install-and-run)
- Onboarding and probes, with response bodies → [api/admin.md](../api/admin.md)
