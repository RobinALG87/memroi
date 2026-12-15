# claude-mem arm (`claude_mem`)

[claude-mem](https://github.com/thedotmack/claude-mem) (npm `claude-mem`,
Apache-2.0) is a persistent-memory plugin for coding agents with official
Codex CLI support. memroi runs it the way it runs under Codex: through the
hooks it registers with Codex, its own local worker and its local Chroma
vector search. In addition to the hook injection, the agent gets claude-mem's
own read-only MCP search tools (`search`, `timeline`, `get_observations`,
`dumb_search`, `get_tool_uses`), capped per probe like the other tool-backed
arms. Nothing here uses a
cloud service; at run time the only network egress is the memroi metering
route to the run's model endpoint (plus the one-time Chroma download below).

## Pins

- npm `claude-mem` **17.3.5**, tarball sha256
  `430e03e7b0f57a3ec1433172e077d9c5019229913ec2ac2b6651e23706514e7c`.
  The tarball pin is enforced at prepare when the tarball is present
  at its expected path beside the unpacked tree
  (`<dir>/claude-mem-17.3.5.tgz` next to `package/`; see Setup) — a
  present-but-wrong tarball stops the run before any worker starts.
  When the tarball is absent (only the unpacked tree was kept) the
  pin is recorded in the manifest only, and the three plugin-file pins
  below are the enforced integrity check.
- sha256 of every plugin file the adapter runs, checked at prepare:
  `scripts/worker-service.cjs`, `scripts/bun-runner.js`,
  `hooks/codex-hooks.json`
  (`configs/claude_mem.json`). A different build
  stops the run before any spend. The worker's `/api/health` version must
  also be 17.3.5.
- Hook timeouts are read from the pinned `codex-hooks.json` (what Codex
  itself enforces): SessionStart 20 s, UserPromptSubmit 20 s,
  PostToolUse 5 s, Stop 60 s.
- Chroma runs in the environment the pinned worker itself asks uvx for:
  Python 3.13, `chroma-mcp==0.2.6`, `chromadb==1.5.9`, `onnxruntime>=1.20`,
  `protobuf<7`, `pydantic<2.14`, packages no newer than
  2026-11-25T00:00:00Z. memroi checks these pins are in the pinned worker
  before it downloads anything.

## Setup (once per machine)

```bash
mkdir -p ~/.cache/memroi/claude-mem-17.3.5 && cd ~/.cache/memroi/claude-mem-17.3.5
npm pack claude-mem@17.3.5
sha256sum claude-mem-17.3.5.tgz   # must print 430e03e7…514e7c
tar xzf claude-mem-17.3.5.tgz     # -> package/plugin
```

Requirements: `node` (22+) and `bun` on `PATH` (claude-mem's own
`bun-runner.js` starts the worker with bun), and
[uv](https://docs.astral.sh/uv/) (`uvx` on `PATH` or `~/.local/bin`, or set
`MEMROI_UVX`) for Chroma. The plugin's `node_modules` are
not needed: `worker-service.cjs` is a self-contained bundle. Set
`CLAUDE_MEM_PLUGIN_ROOT` if you unpack elsewhere, `MEMROI_NODE` for a
non-default node, `CLAUDE_MEM_CACHE_DIR` to move the Chroma download cache
(default `~/.cache/memroi/claude-mem-17.3.5/cache`), and `MODEL_API_KEY` (or
the provider token file) as for every live run.

Before the families start, the runner downloads claude-mem's chroma-mcp
environment (about 500 MB) and Chroma's default ONNX embedding model
(`all-MiniLM-L6-v2`, about 170 MB unpacked) once into that cache. Later runs
reuse it. Every family links its `~/.cache/chroma` to the cached model and
shares uv's cache, so parallel workers never download at the same time.

```bash
python tools/run_session_baselines.py --config configs/scenarios/all-claude-mem.json
```

## What runs

One local claude-mem install per scenario family: its own `HOME`,
`CLAUDE_MEM_DATA_DIR` (SQLite) and worker port under
`<out_dir>/<name>/claude_mem_work/<run_token>/<scenario>/`. The worker is
started with claude-mem's own `start` command and stopped at the end of the
family.

**Writes.** The recorded session is replayed through the shipped Codex
hooks, in the order Codex fires them, with one Codex session per family:

| Recorded | Codex hook | claude-mem command |
|---|---|---|
| family start | `SessionStart` (`source: startup`) | `hook codex context` |
| user message | `UserPromptSubmit` (`prompt`) | `hook codex session-init` |
| assistant tool call + its recorded result | `PostToolUse` (`tool_name`, `tool_input`, `tool_response`, `tool_use_id`) | `hook codex observation` |
| assistant text that ends the turn | `Stop` (`last_assistant_message`) | `hook codex summarize` |

claude-mem's observer LLM then turns each tool use into an observation and
each turn into a summary, with its own prompts and defaults. After every
stage memroi waits until the worker is idle: `/api/processing-status` not
processing with an empty queue, the hook spool empty, no
`pending_messages` rows and every row indexed in Chroma, on consecutive
polls. The Chroma check is claude-mem's own index-lag rule: per project,
rows above the watermark in `chroma-sync-state.json` plus its pending ids.

**Pacing.** Before each `PostToolUse` and `Stop` hook (the two that queue
observer work) the replay waits until `queueDepth` in
`/api/processing-status` is at most `observer_backlog_max` (4), and gives up
after `observer_backlog_timeout_s` (600 s), or at once when the status lists an
abandoned stall session (see Losses). `queueDepth` counts the observer
inputs the worker holds that are not parked, claimed or not. A live session's
tool calls arrive seconds apart, so the observer keeps up with them; a replay
fires them back to back. claude-mem drops observer inputs beyond 128 per
session or 1024 in all, and expires unclaimed ones older than five minutes, so
an unpaced replay loses input silently. The family metrics carry the total
wait (`backpressure_wait_s`) and `backlog_peak`, the highest `queueDepth` among
the status polls (not the true peak between them). Each wait is outside
`barrier_timeout_s`: a stage's time is bounded by the barrier timeout plus one
wait per paced hook.

**Losses.** Growth of any of the four cumulative loss counters on
`/api/processing-status` during a stage fails the family:
`discardedObserverInputs`, `expiredObserverInputs`,
`evictedParkedObserverInputs` and `skippedFullBufferObserverInputs`. The status
also lists `abandonedStallSessions`, one `{sessionDbId, pendingCount}` entry per
session whose queued inputs no generator or timer will process. The worker
starts that generator again on the session's next input (the enqueue calls
`ensureGeneratorRunning`), unless a start guard holds it back, such as the
overflow cooldown. So the two places that read the list act differently. At the
pacing gate a non-empty list ends the wait at once; the replay goes on, and the
next input restarts the generator. Each such release adds one to
`stall_releases`, so the counter grows on every pacing round while a session
stays stalled: it counts releases, not sessions. At the stage barrier no input
follows the last hook, so a non-empty list fails the family at once, and the
error names the sessions. The metric
`abandoned_stall_sessions` is the longest list seen over all polls. An
unreadable status or database, a missing database, or a field in another shape
is an error, not a zero, so no check is skipped.

**Reads.** A probe opens a fresh Codex session in the same project: only
`SessionStart` fires, and its `additionalContext` (claude-mem's context
index: recent sessions, observations and the last summary, under the
shipped context settings) is the memory the agent sees, injected whole with
no benchmark cap. claude-mem's own budget for this body is 10,000 characters:
the only call site of its `LXn` in the pinned bundle passes no budget, so the
default applies, and the Codex `context` hook gets the same body. A body that
does not fit is replaced by claude-mem's notice, `[claude-mem] Recent context
omitted because it exceeds the session output limit. Use memory search to
retrieve it.`, or dropped when that notice does not fit either. It is not cut
to 10,000 characters: the only part claude-mem cuts is a TeamBrain brief (with
an ellipsis), and TeamBrain is off here (`CLAUDE_MEM_TEAMBRAIN_URL` is empty).
The probe checks `/api/health` before and after its
hook: a down worker's hook answers with no context and exit 0, which would
read as "no memory", so an unhealthy worker fails the probe. This hook only
reads (row counts are recorded before and after each probe).

**Memory LLM.** `CLAUDE_MEM_PROVIDER=openai-compatible`, pointed at the
family's metering route (`claude-mem-<scenario>`), with the run's model and
endpoint. The route forwards claude-mem's requests as it builds them
(`reasoning_effort` is not set on this arm), so the run's
`memory_reasoning_effort` reaches the first call only through claude-mem's
own settings: `CLAUDE_MEM_OPENAI_COMPAT_REASONING_EFFORT`, or the `EXTRA_BODY`
knob for an effort it does not list, such as `minimal`, which is this run's
value. claude-mem retries once with reasoning disabled when a reply is empty
and cut at `finish_reason=length`. Its retry form is the preset's:
`reasoning: {enabled: false}` for the generic `custom` preset this run uses
(a preset declaring `effort-none` retries with `reasoning_effort: "none"`,
and a product effort such as `low` does too). The route does not rewrite the
retry back to the run's effort, so the retry really runs with reasoning off.
That form was not probed live against the endpoint. The route's egress ledger
does not record the reasoning setting of these requests yet (`reasoning_effort`
is None on this route); a ledger field is planned, not implemented. The worker
only sees the route's per-start client key. claude-mem asks for streaming
first (`stream` and `stream_options` on every endpoint except its own cloud
origin). The metering route answers a streamed request with a 400 before any
upstream call, so the refusal costs nothing and is not an upstream failure.
The pinned bundle (`scripts/worker-service.cjs`) then drops the stream fields
and resends the same request at once, and keeps that endpoint non-streamed for
the rest of the worker process: one refused call per worker. The refusal is
counted as `rejected_stream_calls` in the arm's metrics; no work is lost.

**Output cap.** The observer's reply cap is `CLAUDE_MEM_OBSERVER_MAX_OUTPUT_TOKENS`
= 16384, set in the worker's environment from `llm.max_output_tokens` in
`configs/claude_mem.json` (the product default is 4096). In the bundle
`scripts/worker-service.cjs`, the environment overrides the settings file
(`applyEnvOverrides`, line 89), and the observer reads the cap with `mm()`
(line 4083), which accepts 256 to 1,000,000 (`jT`, line 4083), so 16384 is used
as set. The reason is the cut-off case: when a reply ends at
`finish_reason=length`, claude-mem keeps only its complete blocks, the
unfinished tail is lost, and its log advises "Raise
CLAUDE_MEM_OBSERVER_MAX_OUTPUT_TOKENS if this repeats" (line 4123). One smoke
reply hit the 4096 cap that way.

On the openai-compatible route `max_tokens` is the cap itself, with nothing
added. `queryChatCompletions` (line 4150) sets `f = mm()` and passes it on to
the request, and `Yte` (line 4136) sends it unchanged as `max_tokens` (or as
`max_completion_tokens` in its second form; its stream-field stripping, `djn`,
leaves the cap alone). The cap plus a reasoning budget belongs to the OpenRouter
builder (`Qte`, line 4136). That budget (`gLe`, line 4136) is 0 for any host
other than openrouter.ai (`ls`, line 89), so on this route `max_tokens` is
exactly 16384.

Field compression takes the same value. `CLAUDE_MEM_FIELD_CONDENSE_ENABLED` is
`true` by default (line 89), and `fieldCompressionMaxOutputTokens()` returns
`mm()` (lines 4129 and 4132; the openai-compatible class inherits the second).
Its calls at lines 4131 and 4134 pass that function to the field-compression
helpers (`sZ`, line 4101, and `jSt`, line 4095), which call it to budget each
compression call. So 16384 applies to those calls too.

The same ceiling is set for LedgerMind's memory route
(`generation.max_output_tokens` in `configs/ledgermind.json`). claude-mem's own
presets are 3072 (lower-cost), 4096 (standard) and 8192 (thorough, line 4083),
so 16384 is above them.

## Deviations (also in the manifest)

- Observer output cap 16384 (see Output cap above) instead of the product
  default 4096: a reply cut at the cap loses its unfinished tail, and the owner
  chose the ceiling that LedgerMind's memory route uses.
- Tool-backed memory: the probe agent also gets the plugin's own read-only
  MCP search tools (`.mcp.json`, `scripts/mcp-server.cjs`), started like the
  plugin does, while write tools and the plugin's skills are not offered.
  The injected context does not read Chroma: claude-mem's semantic
  injection is off by default (`CLAUDE_MEM_SEMANTIC_INJECT=false`), so
  Chroma stays on as shipped but does not change what the agent sees.
- Hooks take no timestamps: claude-mem stamps events with its own clock, so
  the dates in its index are run dates, not the corpus' dates.
- `PreToolUse` (`file-context`) is not fired during replay: it only injects
  file history into a live agent and stores nothing.
- The hook command is the last line of the registered command
  (`node scripts/bun-runner.js scripts/worker-service.cjs hook codex <event>`
  with `CLAUDE_MEM_CODEX_HOOK=1`); the registered `/bin/sh` wrapper only
  finds the plugin under `~/.claude`.
- Chroma is on, as shipped. Its first download happens once per machine
  before the families start (see Setup), not inside a family.
- Telemetry off (`DO_NOT_TRACK=1`, `CLAUDE_MEM_TELEMETRY=0`).
- The probe does not fire `UserPromptSubmit`: with the shipped settings it
  returns no context and would store the probe question in memory.
- Auto-update is off (`CLAUDE_MEM_AUTO_UPDATE=false`; the product default is
  on), so the pinned version does not change during a run.
- Replay pacing (see Pacing above) is the benchmark's choice, not a product
  setting: the product's own sessions are paced by the agent's tool calls.
- `PostCompact` and `SubagentStart` are not replayed. `PostCompact` only sets
  claude-mem's `codex-compaction-pending` flag, which the next `PostToolUse`
  takes to re-inject the context; `SubagentStart` builds the context and clears
  that flag on Codex, except for a forked transcript, where the vendor returns
  before either step and the flag stays set. Neither writes observations or
  summaries. The corpus does
  contain events for them: one recorded context compaction (a handoff message
  opening scenario E1, history boundary `recorded_context_compaction`) and one
  subagent launch (a `delegate_task` call in E1). Both are replayed as their
  recorded messages and tool calls, and the two hooks are not fired.

## Cost and limits

Observer calls settle into the run's budget guard after every stage; one
guard slot is reserved per stage, plus up to 8 agent calls per probe for
searches. Caps: 600 hook events per family, 3000
per run (the corpus plans about 2080), barrier timeout 2400 s; observer
queue wait up to 600 s per paced hook on top of it (Pacing). The arm
refuses to continue if tool uses were replayed but the metering route saw
no observer call.
