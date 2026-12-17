# loom arm (`loom`)

[ClickHouse Loom](https://github.com/ClickHouse/loom) (Apache-2.0) is a
self-hosted memory server for coding agents: a Loom server backed by
ClickHouse, a document-extractor sidecar, native Codex/Claude Code
plugins whose lifecycle hooks capture each session, and an MCP server
over Streamable HTTP. memroi runs it the way it runs under Codex:
through the pinned plugin's own hook scripts (`node <script> <Event>
codex`, Codex-shaped JSON on stdin) against a real pinned local stack,
plus the server's read-only MCP tools during probes. Nothing here uses
a cloud service; all model egress goes through the run's metering
route `/loom/`.

**Phase status (A).** The arm is built and registered against the
**1.4.2** pin, but live runs through the runner are mechanically
gated until the pin reaches **1.5.0** (`validate_config` refuses a
live `loom` run below `LOOM_MIN_LIVE_VERSION = (1, 5, 0)`; the direct
backend smoke on 1.4.2 is the only live exercise allowed for now).
The unpublished-surface facts below were frozen in phase 0 (gates
G0–G6; report:
`.opencode/analysis/loom-phase0-verification-2026-12-17.md`). The
1.5.0 bump is mechanical (tags/digests in `configs/loom.json`, see the
checklist at the end); vendor review of this adapter happens before
any live benchmark run (phase C), and only then phase D.

## Pins

- Server `ghcr.io/clickhouse/loom:1.4.2@sha256:4996cff…` and extractor
  `ghcr.io/clickhouse/loom-extractor:1.4.2@sha256:c89d189…`
  (image revision `40732fbd…`, the `v1.4.2` tag).
- ClickHouse `clickhouse/clickhouse-server:26.9.18.11@sha256:e5bc0bf…`
  — the vendor's own shipped pairing (helm values in the same
  checkout). The compose default `latest` is a moving tag and
  currently breaks loom 1.4.2 boot migrations (phase-0 G1); never pin
  `latest` here. This pin is **independent of the Loom version**: it
  moves only when the vendor's compose/helm pairing moves it, not on
  a Loom 1.5.0 bump. The ClickHouse deploy configs these containers
  mount (`deploy/clickhouse-config/*.xml`, the template, lemmagen3)
  are sha256-pinned in `configs/loom.json`
  (`server.clickhouse_config.file_sha256`) and verified at server
  start; `named_collections.xml` is synthesized from the pinned
  template rather than the checkout's bootstrapped copy.
- Plugin `integrations/codex-plugin` **1.2.158** from the same tag:
  sha256 of every executed file (`hooks/*.mjs`, `lib/*.mjs`,
  `.codex-plugin/plugin.json`) plus `hooks/hooks.json` separately, all
  checked at `prepare()` before any spend
  (`configs/loom.json: plugin.file_sha256`).

## Setup (once per machine)

```bash
git clone https://github.com/ClickHouse/loom ~/Проекты/loom-1.4.2
cd ~/Проекты/loom-1.4.2 && git checkout v1.4.2
docker pull ghcr.io/clickhouse/loom:1.4.2
docker pull ghcr.io/clickhouse/loom-extractor:1.4.2
docker pull clickhouse/clickhouse-server:26.9.18.11
```

Requirements: Docker, `node` ≥ 18 on `PATH` (or `MEMROI_NODE`), and
the usual live-run key (`MODEL_API_KEY` or the provider token file)
plus the local embedding service token as for the other arms. Set
`LOOM_PLUGIN_ROOT` if the checkout lives elsewhere (default:
`~/Проекты/loom-1.4.2/integrations/codex-plugin`). No Python
dependencies: the harness is stdlib-only.

Smoke on the 1.4.2 pin (direct backend, bypasses the runner gate by
construction; the direct construction must receive the run's
`memory_reasoning_effort` from `provider.json`, as the runner passes
it — without it the metering route forwards Loom's own
`reasoning_effort=none`, which the OpenRouter Meta endpoint rejects
with 400 "Reasoning is mandatory"):

```bash
MEMROI_LOOM_LIVE=1 python -m pytest tests/test_loom_live.py -q -m live_loom
```

## What runs

One Loom stack per run (`harness/loom_server.py`, started by
`docker run` on its own networks — no compose CLI): ClickHouse
(pinned configs bind-mounted read-only from the plugin checkout's
`deploy/` tree: lemmatizers, the embedded Keeper, access control,
system logs, the `loom_reader` profile, lemmagen3; generated
`named_collections.xml` defines nothing, as shipped), the Loom server
(loopback publication only, `127.0.0.1:<free>:7777`), and the
extractor on an internal network shared with the server alone
(read-only, capabilities dropped). Isolation is per-family
namespaces (`memroi-loom-{run_token}-{scenario_id}`); the plugin
resolves org/namespace/agent from the family's synthesized
`~/.loom/config.json` (0600) plus hook env.

**Auth.** The server runs with real JWT auth. At start the server
module mints, via the vendor operator path (`docker exec … loom
mint-token`): a writer token for the hooks and the barrier (org-wide
within the run org — disposable, stack-lifetime), a platform-admin
token (7-day TTL) for `GET /v1/admin/workers.status`, and one
viewer token per family (`--namespace-role <ns>=viewer`) for the
probe MCP connection — the server defaults the namespace from that
token and refuses foreign namespaces. Tokens live only in host memory
and the 0600 per-family config; they are never written to a bundle
or manifest. Generated per-run secrets (JWT signing key, extractor
token, ClickHouse password, the metering dummy key) live in 0600 env
files in the run workdir and are deleted at `close()`; containers
never see the real upstream keys.

**Server env (the measured names).** `LOOM_MODE=memory` is a
plugin-side knob (hook env); the server gets
`LOOM_CODE_INTEL_ENABLED=false` (code plane off),
`LOOM_ADOPTION_TELEMETRY_ENABLED=false` (telemetry off),
`LOOM_ASSISTANT_ENABLED=false`, `LOOM_BIND_HOST=127.0.0.1` (the server
refuses a non-loopback bind without a public URL). LLM:
`LOOM_LLM_PROVIDER=local` with
`LOOM_LOCAL_LLM_BASE_URL=http://host.docker.internal:<gw>/loom/v1` and
`LOOM_LLM_MODEL` = the run model (the gateway-required validator also
requires both hosted roots — `LOOM_OPENAI_BASE_URL` and
`LOOM_ANTHROPIC_BASE_URL` — to sit on gateway hosts even with the local
provider selected, so both name the route too; phase-A smoke finding);
job-model defaults that would
otherwise name vendor models are emptied onto the run model
(`LOOM_SESSION_BRIEF_LLM_MODEL=`, `LOOM_RETRIEVAL_JUDGE_MODEL=`,
code/tracker rerank jobs likewise — those paths have the protected
fallback to the deployment model), and
`LOOM_MEMORY_EXTRACT_VERIFY_MODELS` names the run model so the
durability verify stays on. The one exception is the conflict
resolver (auto-enabled for non-fake providers): it gets
`LOOM_CONFLICT_RESOLVER_MODEL=<run_model>` explicitly, because its
client (`get_llm_client_without_fallback`) does not implement the
catalogued `""` = `llm_model` semantics and sent `model=""` (400s in
the prelim full run — a vendor defect, question 9 below). The
resolver stays enabled as shipped; it is not disabled. Embeddings:
`LOOM_EMBEDDING_PROVIDER=compatible` at the same route base,
`nemotron-3-embed-1b-bf16`, 2048 dims, no `dimensions` parameter sent.
The metering dummy key reaches both legs through the vendor's
gateway-bearer mode (`LOOM_INFERENCE_WORKLOAD_TOKEN_MODE=bearer` +
token file bind-mounted at `/run/loom/inference-token` +
`LOOM_INFERENCE_GATEWAY_REQUIRED=true` +
`LOOM_INFERENCE_GATEWAY_HOSTS=host.docker.internal`); the local LLM
client sends no key of its own. Phase 0 verified the local client
never streams and the compatible embedding client sends
`encoding_format=float` itself, so the `/loom/` route needs **no**
proxy normalization.

## Writes, barrier, probe

Replay is per-stage: each planner stage is its own seed session
(`memroi-loom-{run}-{scenario}-stage{n}`) in the family's namespace,
because live Codex hands off extraction only at SessionEnd while
memroi stages are probeable mid-family (phase 0 measured the primer
cannot see a stage's facts before that stage's hand-off ran).

| Recorded | Hook(s) fired | Pinned script(s) |
|---|---|---|
| stage start | `SessionStart{source:startup}` | `loom-session-start.mjs` (output discarded while seeding) |
| user text | `UserPromptSubmit{prompt}` | `loom-run.mjs` (journals the turn) |
| tool call + result | `PostToolUse{tool_name, tool_input, tool_response, tool_use_id}` (or `PostToolUseFailure` for error results) | `loom-capture.mjs` |
| final assistant text | `Stop{last_assistant_message}` | `loom-capture.mjs` (crystallize), then `loom-conversation.mjs` (journaled turns) |
| stage end | `SessionEnd` subset | `loom-capture.mjs`, `loom-run.mjs`, `loom-session-memory.mjs` (deferred `memory.set_from_messages` hand-off) |

Not fired: `PreCompact`, `loom-session-brief.mjs`, and every
code-plane reporter (shunt/file-context/blast-radius/test-gate/
mentor-hint/prompt-pack/prompt-recall — memory mode, and no live
agent prompt exists while seeding). `turn_id` (the planner round id)
rides in payloads but the pinned scripts ignore it; no timestamps are
sent (the plugin and server stamp their own clocks). Extraction runs
server-side in the `extraction_queue` worker; the hooks make no model
calls.

**Barrier.** After the stage hand-off, the adapter polls
`POST /v1/memory.extraction_status` in the stage seed-session scope
until `pending == 0 && failed == 0` holds for `settle_polls` polls —
with at least one batch seen when the stage produced extractable
turns, so an empty scope before enqueue cannot pass — and
`extraction_queue` stays effective in `GET /v1/admin/workers.status`.
`failed > 0`, a worker unhealthy past
`worker_unhealthy_timeout_s`, or the barrier timeout poisons the
family; transport poll failures are counted, while 401/403 and
malformed status shapes fail fast. There is no global-quiet
condition: sibling families legitimately load the shared queue.

**Probe.** One `SessionStart` primer (`loom-session-start.mjs`) in a
fresh probe session — its stdout is plain text (not
`additionalContext` JSON), injected whole with no benchmark injection
cap; the query argument is unused (SessionStart has no prompt field;
search is the MCP tools' job). Phase 0 verified the primer queues no
extraction in its probe scope. Plus the server's own read-only MCP
tools over `POST /mcp?toolset=readonly&mode=memory` on the per-family
viewer connection, initialized per the Streamable HTTP handshake
(`Mcp-Session-Id`); every listed tool must carry
`readOnlyHint: true` or the probe fails loud, capped at 8 calls per
probe. Capture/write hooks never fire for a probe.

**Accounting.** One `/loom/` metering route (run model for LLM,
local Nemotron for embeddings; `memory_reasoning_effort` from
`provider.json` in the provider's style). Telescoping settle as in
the hindsight arm: `baseline0` predates the containers (the server
embedding preflight is inside the settled total), overlapping family
windows partition the route ledger exactly once under the run lock,
`guard.reserve()` ×1 per segment, metered-zero judged run-wide, and a
final settle after probes books the primer/MCP embedding tail.

Canonical deviations live in `LOOM_RENDER_DEVIATION`
(`harness/loom_backend.py`) and are recorded in every bundle manifest
(`loom.deviations`); the server-side knobs above are part of the
measured run configuration.

## Commands

```bash
# offline tests
python -m pytest tests/test_loom_backend.py tests/test_loom_server.py \
  tests/test_scenario_configs.py tests/test_run_cycle.py -q
python -m pytest tests/ -q
python3 tools/run_cycle.py --dry-run        # 14 invocations / 16 arms

# live smoke on the shipped 1.4.2 pin (direct backend; images + keys needed)
MEMROI_LOOM_LIVE=1 python -m pytest tests/test_loom_live.py -q -m live_loom
```

Until the pin bump, a full `run_cycle` stops at the loom step's
config gate (no spend on loom; `--resume` continues after the bump),
and `load_config("configs/scenarios/all-loom.json")` refuses at the
same gate — resolution is proven on a tmp 1.5.0 copy in
`tests/test_scenario_configs.py`.

## Bump checklist 1.4.2 → 1.5.0 (phase B)

1. `docker pull` the three new images; record digests.
2. Update only pin fields in `configs/loom.json`: `server.version`,
   the loom and extractor `*.tag`/`*.digest`, `LOOM_VERSION` in
   `harness/loom_backend.py`, and plugin pins if the plugin
   revision moved (re-checkout at the new tag; regenerate
   `file_sha256`/`hooks_json_sha256`). The ClickHouse pin
   (`clickhouse-server:26.9.18.11`) is version-independent of Loom and
   does **not** move with a Loom bump — it changes only when the
   vendor's compose/helm pairing changes it.
3. Re-run the offline suite and the live smoke; re-verify the wire
   forms the adapter assumes (`tools/list` under the canonical
   parameters — names/effects may have moved — `extraction_status` /
   `workers.status` shapes, hook payload fields, model env names,
   first-start timing). Any form drift is an adapter fix *before*
   live runs, recorded as a deviation change.
4. `git diff` on the bump should touch pin fields only (plus version
   mentions in this page / `THIRD_PARTY_NOTICES.md`).


## Vendor review questions (phase C)

For the issue-thread review of this adapter (no live run before it):

1. Per-stage seed sessions with a SessionEnd hand-off at every stage
   end (instead of one continuous session handing off once at the
   real SessionEnd): acceptable host emulation, or is there a
   supported mid-session extraction flush we should use instead?
2. ClickHouse pin 26.9.18.11 (from your helm values) vs the compose
   `latest` default, which breaks 1.4.2 boot migrations today: is the
   pinned pairing the intended support matrix?
3. The gateway-required validator needs both hosted roots
   (`LOOM_OPENAI_BASE_URL`, `LOOM_ANTHROPIC_BASE_URL`) on gateway hosts
   even with `LOOM_LLM_PROVIDER=local` — intended, or should the
   unused roots be exempt when the provider is local?
4. The extractor replica has no telemetry knob in our env (`LOOM_*
   ` adoption telemetry is set only on the server): does
   `loom-extractor` emit adoption telemetry, and if so, how is it
   disabled?
5. Probe primer: we fire `SessionStart` with `source=startup` in a
   fresh session (pack lists pinned+newest, no query) and inject it
   whole; the vendor-recommended shape, or should the probe instead
   rely on `loom-prompt-recall` at a synthetic prompt?
6. Probe MCP URL is `?toolset=readonly&mode=memory` *without*
   `schema_profile=plugin` (listings measured identical on 1.4.2):
   confirm for 1.5.0, or should the plugin profile be canonical?
7. `observe_extract` is off by default, so crystallized observations
   never become facts in the stock stack — our replay relies on the
   session-memory deferred extraction only. Intended?
8. As shipped, Loom defaults its reasoning effort to `none` (the
   lowest of `EFFORT_ORDER`, `server/llm/openai.py: effort_for`, with
   `llm_openai_reasoning_effort` unset) and only learns otherwise from
   400 refusals. Not every model/gateway accepts `none`: the
   OpenRouter Meta endpoint answers 400 "Reasoning is mandatory for
   this endpoint and cannot be disabled" (measured in our live smoke
   when the effort override was absent). In MemROI the `/loom/`
   metering route replaces the effort with the benchmark's single
   `memory_reasoning_effort` from `provider.json` in the provider's
   style (currently OpenRouter nested), and the ledger keeps
   `reasoning_effort_original` (`none` from Loom) per row. Is the
   `none` default intended — and should deployments pin
   `LOOM_LLM_OPENAI_REASONING_EFFORT` (or should `none` leave the
   default)?
9. Conflict resolver empty-model path (measured in our full prelim
   run: 25 ledger rows with `model=""` → upstream 400):
   (a) `get_llm_client_without_fallback("")` builds a client with an
   empty model and sends `model:""`; `model_missing()` does not
   recognise it — while the catalog promises `""` = `llm_model`
   (`catalog.py:4220-4224`). Product bug?
   (b) The resolver's thresholds are calibrated on `gpt-6.1-sol`
   (`catalog.py:4277-4279`); under the benchmark's shared-model rule
   the job runs on the run model (`meta/muse-ember-1.1`), so its
   verdicts apply on that model. Confirm this is acceptable /
   recommended, or name the setting you would use instead.
