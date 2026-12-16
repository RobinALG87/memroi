# Graphiti arm (`graphiti`)

[Graphiti](https://github.com/getzep/graphiti) (Zep, Apache-2.0) is a
temporal knowledge-graph memory. Its developer's integration for coding
agents is the **Graphiti MCP server** (`mcp_server/` in the same repo).
The arm runs Graphiti the way that server does, with the server's own
code from a pinned checkout wherever the server has code for it.

## What is pinned

| Piece | Pin |
| --- | --- |
| MCP server | tag `mcp-v1.1.5`, commit `231ebdcf6409c7e9bcf57bea328108cd64297777` |
| graphiti-core | `0.32.0` (what `mcp-v1.1.5/mcp_server/uv.lock` pins; `pip install '.[graphiti]'`) |
| Graph database | FalkorDB, the server's default, `falkordb/falkordb:v4.24.0` by digest |
| Server files the adapter loads | sha256 per file in `configs/graphiti.json` (`mcp_server.file_sha256`) |

A different checkout or graphiti-core version fails at start, not
silently.

## What comes from the developer, unchanged

- LLM, embedder and cross-encoder clients: built by the server's
  `services/factories.py` from the server's
  `mcp_server/src/config/schema.py`. For an
  OpenAI-compatible endpoint that is not api.openai.com the factory
  picks `OpenAIGenericClient` (`structured_output_mode: json_schema`).
  Temperature is the schema default, `null`: the request carries
  `"temperature": null` (checked on the request body; the provider
  accepts it, live probe 2026-12-13). `max_tokens` 4096 is the server
  default. Two graphiti-core calls pass their own value: edge extraction
  16384 (`edge_operations.py`) and node deduplication `min(4096, 16384)` =
  4096 (`node_operations.py`). Every other LLM call in `add_episode` passes
  none and gets the client's 4096 (`client.py`, `openai_generic_client.py`).
  The provider accepts both values (live probe 2026-12-13).
- Retries, three layers. (1) The OpenAI SDK inside graphiti-core's
  `AsyncOpenAI` client: default `max_retries` 2, so 3 HTTP attempts, on
  408, 409, 429, 5xx, timeouts and connection errors. The MCP config's
  `max_retries` (`mcp_server/src/config/schema.py`, 3) is never passed to it.
  It obeys the `x-should-retry` response header (`openai/_base_client.py`,
  lines 797-805). A 5xx the
  SDK gives up on surfaces as `openai.InternalServerError`, and
  graphiti-core does not retry that. (2) graphiti-core's tenacity wrapper
  around its LLM call (`graphiti_core/llm_client/client.py`, lines 119-132):
  4 attempts, waiting `wait_random_exponential(multiplier=10, min=5, max=120)`
  seconds, on its own `RateLimitError` (an SDK 429 after its retries),
  `EmptyResponseError`,
  `JSONDecodeError` and httpx 5xx errors (`is_server_or_retry_error`); the
  httpx 5xx branch never fires on the OpenAI path. (3) The benchmark route
  (`retry_rate_limited`, `harness/metering_proxy.py`), on the LLM leg only:
  429 up to 6 retries (`_RATE_LIMIT_MAX_RETRIES`), each after the upstream's
  `Retry-After` (seconds or an HTTP date), or after 1, 2, 4 ... s (2^n) when
  there is none, capped at 60 s (`_retry_after_delay`,
  `harness/metering_proxy.py`);
  500/502/503/504 up to 5 retries (`_OVERLOAD_MAX_RETRIES`) on exponential
  pauses from a 2 s base (2, 4, 8, 16, 32 s; a valid `Retry-After` is
  honoured exactly, capped at 60 s), each taken only if its pause fits in
  the route's request timeout; the proxy does not retry the embedding leg.
  Reranker calls use the
  SDK directly with layers 1 and 3; the embedder has layer 1 only. Checked
  offline with `httpx.MockTransport`: a 429 through `generate_response`
  made 12 HTTP requests (3 SDK attempts x 4 tenacity attempts), a 500 made
  3 and was not retried by tenacity. The proxy's own retries come on top.
- Cross-encoder: for `provider="openai"` the server's
  `CrossEncoderFactory` returns graphiti-core's `OpenAIRerankerClient`
  pointed at the same metering proxy (core default model
  `gpt-4.1-mini` while its config model is unset; this adapter pins
  the client's model to the run model). The RRF paths used here —
  `add_episode` candidate search and `search`/`search_nodes` — never
  call its `rank()`, so no reranker calls are made or metered and the
  local BGE fallback weights are never downloaded. Startup asserts
  this client type, so a factory-default change fails loud instead of
  silently downloading BGE.
- Entity types: the ten listed in the server's `config/config.yaml`
  (Preference, Requirement, Procedure, Location, Event, Organization,
  Document, Topic, Person, Object), built by the server's
  `build_entity_types` (its rich models from `models/entity_types.py`).
  No edge types (none shipped).
- Writes: the `add_memory` tool path, `Graphiti.add_episode` with
  `source=message`, sequential per `group_id` like the server queue,
  `update_communities=false`. Contradicting facts are invalidated inside
  `add_episode` (Graphiti's temporal edges); there is no separate
  reflection step. The calls run synchronously (see below).
- Reads: facts first, then nodes — `search_memory_facts`
  (`EDGE_HYBRID_SEARCH_RRF`, 10 facts, the tool default) plus
  `search_nodes` (`NODE_HYBRID_SEARCH_RRF`, 10 nodes, tool default; no
  node-label/type filter is set). Rendering is per item in
  graphiti-core's key layout — `FACT` lines (`fact`/`valid_at`/
  `invalid_at`), then `ENTITY` lines (`entity_name`/`summary`) — under
  the core's FACTS/ENTITIES preamble only: no EPISODES/COMMUNITIES
  sections and no core context-string section headers. Whole items
  are injected with no benchmark cap (the tool defaults `max_facts` 10
  and `max_nodes` 10 are the only limits).
- `SEMAPHORE_LIMIT` 10 (server default) as `max_coroutines`.

## Start check and counters

- **Embedding width (start check).** Before any ingest, each family makes
  one embedding request through its own client (the same route, model and
  request shape graphiti-core's embedder uses) and reads the raw vector
  width, before graphiti-core keeps the first `embedding.dimensions`
  values. The width must equal `embedding.dimensions` (2048 in
  `configs/graphiti.json`, the Nemotron width); otherwise the run stops
  with `SessionActionError` before any ingest. The server's shipped
  default is 1536, so a forgotten setting would otherwise be cut silently.
  The call is metered and counted in the family's first stage row, so the
  per-stage rows add up to the family's total.
- **Where the values live.** A family's counts are in that family's stage
  rows (each stage row is the backend's counter delta for that stage).
  `memory_extraction` in the run's metrics holds the arm totals, the sum
  over the families, with the `_unattributed` counts beside them. Where a
  counter below says `(per family)`, its value is in the stage rows.
- **`edge_timestamp_failures` (per family).** graphiti-core catches a
  failed per-edge timestamp extraction, logs `Failed to extract timestamps
  for edge %s` (`graphiti_core/utils/maintenance/edge_operations.py`) and
  keeps the edge without `valid_at` / `invalid_at`. The arm counts that
  warning per family, in that family's stage rows: the family is set in a
  context variable around each
  `add_episode`, so parallel families do not mix. It is a data-quality
  counter; the run goes on and the family is not failed.
- **`edge_timestamp_failures_unattributed` (arm).** Warnings with no family
  in context. None are expected. `add_episode` does not run on the calling
  thread: `LiveGraphitiClient` hands it to the family's loop thread with
  `run_coroutine_threadsafe` (`_LoopThread.run`). The context still
  arrives: `call_soon_threadsafe` makes a `Handle` that copies the calling
  thread's context at that moment, the callback runs in that copy, and the
  task it creates copies it again.
- **`edge_date_parse_failures` (per family).** graphiti-core drops an
  unparseable `valid_at` or `invalid_at` from the LLM output and keeps the
  edge. Four log sites record it. `extract_edges` (`edge_operations.py`)
  logs `Error parsing valid_at date, skipping` and `WARNING: Error parsing
  invalid_at date: ...`. `apply_extracted_timestamps`
  (`temporal_edge_utils.py`) logs `Error parsing valid_at: ...` and
  `Error parsing invalid_at: ...` at DEBUG, which graphiti-core's default
  logging does not emit. The arm counts all four per family, in the stage rows, the
  same way as `edge_timestamp_failures`. The DEBUG lines are counted by a filter on
  that module's logger and never reach a handler; the module's WARNING
  records pass unchanged. It is a data-quality counter; the run goes on and
  the family is not failed.
- **`edge_date_parse_failures_unattributed` (arm).** Date drops from any of
  the four sites with no family in context. None are expected.
- **`edges_dropped` (per family).** graphiti-core drops a whole edge in
  `extract_edges` (`edge_operations.py`) when its source or target entity
  name is empty (WARNING 'Skipping edge with empty source or target entity
  name', line 260) or its source or target node is not found (WARNING
  'Could not find source or target node for extracted edge', line 324). One
  warning is one dropped edge. The arm counts both per family, in the stage
  rows, as the date counters are counted. It is a data-quality counter; the
  run goes on and the family is not failed.
- **`edges_dropped_unattributed` (arm).** Drops with no family in context.
  None are expected.
- **`edges_dropped_empty_fact` (per family).** graphiti-core also drops an
  edge whose `fact` is empty, with no log line (`if not
  edge_data.fact.strip()`, `edge_operations.py`, line 263). The harness
  counts these from the LLM answer. `install_empty_fact_counter`
  (`harness/graphiti_backend.py`) wraps the client's `generate_response`,
  forwards every call and answer unchanged, and for each `ExtractedEdges`
  answer counts the edges that the loop skips for an empty fact. The wrapper
  follows the loop's order: an edge with an empty endpoint name is skipped
  earlier, as a WARNING, and is counted only in `edges_dropped`.
  `extract_edges` makes one `ExtractedEdges` call per episode, so each answer
  is read once. A failed attempt is retried inside the client (see the
  retries above) and is counted only if its answer is returned. It is a
  data-quality counter; the run goes on and the family is not failed.
- **`edges_dropped_empty_fact_unattributed` (arm).** Counted with no family
  in context. None are expected.
- **Not counted (declared).** A drop for a relation type outside a strict
  ontology logs only at DEBUG, which is not counted; it cannot occur here,
  because `strict_edge_types` stays False (the `add_episode` default; the
  harness does not pass it).
- **Not a loss, not counted.** An exact duplicate edge is skipped by the
  dedupe (`find_exact_duplicate_edge`, `edge_operations.py`: called at line
  505, defined at lines 666-694): an edge with the same normalized fact
  between the same two nodes, or between them reversed with the same name,
  is already kept. A WARNING that the LLM returned invalid
  `duplicate_facts` or `contradicted_facts` indices (lines 996 and 1013)
  keeps the edge. The 'Materialized ... dangling edge endpoint node(s)'
  WARNING (line 396) keeps the edge too.
- **Logger levels (side effects).** The counters change two graphiti-core
  loggers and no others. In the shipped logger setup, `edge_operations` is
  raised to WARNING if it is quieter, so its WARNINGs are emitted.
  `temporal_edge_utils` is lowered to DEBUG, with a filter on that logger
  that counts its DEBUG date drops and drops the records below the level it
  had before. In the shipped setup that level is WARNING (the default root
  level), so those DEBUG lines reach no handler, root included. If the
  caller had preset a level above DEBUG or WARNING, the filter drops more
  records (everything that preset level would have dropped), because it
  passes exactly the records the previous effective level passed. WARNING
  records from that module pass unchanged, and propagation is not touched.
- **Memory injection budget.** The overlay's `memory_injection_budget_tokens`
  (4096) does not apply to this arm. Memory arms get no benchmark cap
  (owner rule, 2026-12-11; `MEMORY_ARM_INJECTION_BUDGET` is `None`, so the
  runner passes `budget_tokens=None`). The field stays in every overlay
  as part of the shared template; it is the sqlite_fts5 baseline's cap.

## Limits (this benchmark's config)

From `configs/graphiti.json` (`limits`): `max_episodes_per_family` 240,
`max_episodes_per_run` 4000, `episode_timeout_s` 900, `search_timeout_s`
120, `startup_timeout_s` 120.

## Where the benchmark differs from a live MCP session

- No MCP transport and no agent choosing what to store: every recorded
  round becomes one episode (`user: …` / `assistant: …` lines) with its
  real recorded time as `reference_time`.
- Tool calls and tool results are not fed.
- Ingest is synchronous, not the server's background queue. The server
  answers `add_memory` once the episode is queued, and its worker logs a
  failed episode and moves on. Here each `add_episode` is awaited before
  the next one and before the stage's ingest returns (the stage barrier);
  an ingest error fails the family, so a failure is never only a log
  line. Episodes and their order are the server's.
- Communities are not built (`build_communities` is a separate tool and
  the server's search tools never read communities). Set
  `graphiti.build_communities_after_stage: true` to build them after
  each stage.
- One FalkorDB graph per scenario family (`memroi-<run>-<scenario>`).
- Every LLM and embedding call goes through a memroi metering proxy
  (one gateway route per family) for exact cost and the run-wide rate
  limit; the shared `memory_reasoning_effort` is applied there in the
  provider's own style (`reasoning_style` derived from the resolved
  base_url).

## Running it

```bash
# 1. Pinned MCP server checkout (only read, never run as a server).
#    MEMROI_ENV_ROOT below is only this snippet's chosen checkout
#    location (default $HOME/memroi-env); the arm itself never reads
#    it. The arm learns the path from the exported GRAPHITI_MCP_ROOT;
#    without that variable, configs/graphiti.json's own default applies.
MEMROI_ENV_ROOT="${MEMROI_ENV_ROOT:-$HOME/memroi-env}"
git clone --branch mcp-v1.1.5 https://github.com/getzep/graphiti "$MEMROI_ENV_ROOT/graphiti-mcp-1.1.5"
# On the benchmark host, memroi-env/env.sh exports GRAPHITI_MCP_ROOT for
# that checkout. Set it yourself for any other checkout:
export GRAPHITI_MCP_ROOT="$MEMROI_ENV_ROOT/graphiti-mcp-1.1.5/mcp_server"

# 2. FalkorDB
docker run -d --name memroi-falkordb -p 6379:6379 \
  falkordb/falkordb:v4.24.0@sha256:d5352cbd4059f7fe38cf04c431f5507510e22f4bde8057675ede323c6a96d7ec

# 3. Python deps
pip install -e '.[graphiti]'

# 4. Run (model key, embeddings endpoint and token as for the other arms)
python tools/run_session_baselines.py --config configs/scenarios/all-graphiti.json
```

`pytest tests/test_graphiti_backend.py` checks the checkout at
`GRAPHITI_MCP_ROOT` (or the default path above) against the pinned
digests. That check runs whenever either exists, and is skipped with the
reason otherwise.
