# Hook scripts: contract

External hooks are subprocess commands declared in a registry JSON file
(`configs/hooks.json` is the empty default; `hooks.example.json` here is a
full example) and referenced from a scenario config by `hooks_file`.

## Invocation

- One subprocess per hook invocation, `shell=False`, `cwd` = repository root.
- The event payload arrives as one JSON object on **stdin** (compact, one
  line). Envelope fields (built in `HookDispatcher._payload`,
  `harness/hooks.py`): `event`, `schema_version`, `seq`, `probe_id`,
  `task_id`, `arm`, `scenario_id`, `step`, `tool_call_id`, `action`, plus
  per-event fields. Memory text, prompts, conversation and raw provider
  replies never enter the payload — only digests and counters. Action
  `parameters` do (in `pre_tool_call`).
- The script answers with one JSON object on **stdout** and exits 0.

## Events

`HOOK_EVENTS` in `harness/hooks.py`, in probe order:

| Event | When | Extra payload fields | Effect |
|---|---|---|---|
| `session_start` | probe session starts | — (envelope only) | observe |
| `memory_recalled` | after recall, in the runner | per-event fields at the call site | observe |
| `pre_tool_call` | before the simulator executes an action | `parameters`, `summary`, `remaining_after`, `recorded_fields` | may `allow`/`block` (see Decisions) |
| `post_tool_call` | after the simulator actually executed | per-event fields at the call site | observe |
| `provider_error` | exactly once per failed provider act | `error` (secret-scrubbed, capped at 500 chars) | observe |
| `session_end` | once per session (idempotent) | — (envelope only) | observe |

`TOOL_EVENTS = (pre_tool_call, post_tool_call)`: only those two match on
the action name (`match` is an `fnmatchcase` glob; for other events
`match` must be `"*"`).

## Minimal working example

Add one key to a **copy** of a scenario config (the shipped configs are
not modified for examples), pointing `hooks_file` at the full example
registry shipped here:

```json
{
  "hooks_file": "examples/hooks/hooks.example.json"
}
```

Verified offline (2026-12-15) against the recording mock on the mini
fixture: copy `configs/offline-mini.json` to `/tmp/offline-mini-hooks.json`,
add the key above (and an `out_dir` under `/tmp` if you prefer), then run

```bash
python3 tools/run_session_baselines.py --config /tmp/offline-mini-hooks.json
```

The run's manifests then carry `hooks_enabled: true` and
`hooks_file_sha256`, and hook invocations are recorded as `hook_events`
in the bundle. The example scripts are `audit_log.py` (append-only JSONL
logger) and the two `guard_*.py` pre-tool guards in this directory.

## Decisions

- `pre_tool_call`: `{"decision": "allow"}` or
  `{"decision": "block", "reason": "..."}`. `reason` is optional, collapsed
  to one line and capped at 500 chars; it becomes the model's `role=tool`
  observation. Blocking does **not** call the simulator: the step is a
  synthetic reject (`diagnostic_code="hook_blocked"`), `seen`/`state`/
  `finished` are untouched, and a blocked `finish` is not terminal.
  There is **no `modify` of parameters and no `additional_context`** in
  this contract (deferred phase; parameters on the wire are exactly what
  the model sent).
- All other events are observe-only: any JSON object is accepted and
  ignored (empty stdout counts as `{}`). A `decision` there is recorded
  (`returned_decision`) but has no effect.
- Several hooks on one event run in registry order. The first pre-tool
  block (or fail-closed error) short-circuits the rest of the chain.

## Errors and timeouts

Non-zero exit, timeout (default 5 s per call, registry ceiling 60 s),
spawn failure, non-JSON/non-object stdout, an invalid `decision` at
`pre_tool_call`, or stdout over 64 KiB are a `hook_error` record. At
`pre_tool_call` with `fail_closed: true` (the default there) that blocks
the step (`diagnostic_code="hook_error"`); with explicit
`fail_closed: false` the step executes normally. Observe events always
fail open. `fail_closed: true` on an observe event is a registry load
error.

## Environment and determinism

The subprocess environment is an allowlist: `PATH`, `LANG`, `LC_ALL`,
`TZ`, `TMPDIR` (when set) plus `MEMROI_HOOK_ID` / `MEMROI_HOOK_EVENT`.
Provider secrets (`MODEL_API_KEY`, `*_API_KEY`, `*_TOKEN`, `*SECRET*`)
never reach hook processes.

Scripts must be deterministic and idempotent for a given payload if the
run is meant to be reproducible; the manifest pins `hooks_file_sha256`
and each declared `script_sha256`; any argv token resolving to a
local file under the repository root, the registry directory or the
cwd must be declared via `script` (absolute paths outside those
bases, such as system interpreters, are exempt and not pinned).
Stateful hooks are legal, but
their state lives outside the manifest. The examples in this directory
are stateless.

Hooks are trusted operator code, like the run config itself: no sandbox
is promised. The 64 KiB output cap is checked after the process ends
(an audit guard, not isolation), and grandchildren of a timed-out hook
may outlive it.

## Exit codes

Exit 0 with a valid JSON object is the only success. Anything else is
recorded as an error (see above); the harness never retries a hook.
