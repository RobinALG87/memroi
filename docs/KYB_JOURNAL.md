# KYB Session Journal (`kyb_journal`)

`kyb_journal` runs the Session Journal of [KYB](https://github.com/alex09x/kyb)
(`alex09x/kyb`, MIT, Rust). KYB's Codex hooks append every prompt, tool
call, edit and reply to a private Git store inside the project. A SQLite
index (full text plus local IBM Granite embeddings) is read through a
stdio MCP server. The shared KYB server and KYB's agent skill are not
part of the arm.

## Pin and setup

- **Source pin:** tag `v0.10.9`, commit
  `1d9f0f5a1e30553a9f10663d722dd47b3899c739`.
- **Model pin:** IBM Granite Embedding 97M Multilingual R2, int8 ONNX.
  The SHA-256 sums of `model.onnx` (`704c1ebc…`) and `tokenizer.json`
  (`8708349e…`) come from `scripts/journal-model.sh:15-16` at the tag and
  are written out in `configs/kyb_journal.json`.
- **Config template:** `configs/kyb_journal.json`
- **Scenario config:** `configs/scenarios/all-kyb-journal.json`
- **No Python extra, container or external service.** Building memory
  makes no LLM call and no paid embedding call.

KYB 0.10.9 has no Linux archive, so the arm runs a source build. On
Debian 13 or Ubuntu 24.04, with a Rust toolchain from rustup:

```bash
sudo apt-get install git curl ca-certificates python3 perl \
  build-essential pkg-config libssl-dev
KYB=~/.cache/memroi/kyb-0.10.9
git clone --depth 1 --branch v0.10.9 https://github.com/alex09x/kyb "$KYB/source"
cd "$KYB/source"
bash scripts/journal-model.sh "$KYB/granite" --fetch
cargo build --release --locked --bin kyb-server
```

`KYB_SOURCE_DIR` and `KYB_JOURNAL_MODEL_DIR` point the config at other
locations. Both systems were checked with rustc 1.100.0. The build links
an ONNX Runtime library that needs glibc 2.38 or newer, so it fails on
Ubuntu 22.04 (glibc 2.35) with undefined `__isoc23_*` symbols.

Before the first provider call the arm checks that the checkout is at the
pinned commit without local changes, that the release binary exists, and
that both model files match their sums. The binary is compiled on the
benchmark machine and has no digest to pin. Its SHA-256 goes into the run
manifest, and the MCP server must identify itself as `kyb-journal`
`0.10.9`.

## Shipped wiring (`v0.10.9`)

- **Hooks:** `UserPromptSubmit`, `PostToolUse` and `Stop`, the events KYB
  registers for Codex (`src/journal/agent_hooks.rs:17,216-246`). Each one
  runs `kyb-server journal hook codex <Event>` with the Codex payload on
  stdin and KYB's own 10-second timeout. A recorded message time is
  passed as `--at UNIX_SECONDS` (`README.md:231-238`,
  `src/journal/mod.rs:126-141`). `Stop` carries the text that ends a turn.
  Codex passes no hook the text that comes with a tool call, so the text
  of 189 such messages in the corpus is not in the journal.
- **Barrier:** `kyb-server journal wait --timeout 60` before every probe
  (`README.md:240-253`, `src/journal/wait.rs:89-180`). A stage passes on
  exit code 0 with `ready: true`, `pending: 0`, `skipped: 0` and exactly
  as many `events` as hooks have run in the family. Any other answer, a
  failed hook or a timeout ends this probe and the rest of the family as
  `memory_error`.
- **Probe tools (5):** `journal_search`, `journal_recent`, `journal_show`,
  `journal_why` and `journal_digest` from `kyb-server journal mcp`
  (`src/journal/mcp.rs:60-111`), with the names, descriptions and schemas
  the server lists. The arm refuses a server that lists other tools or
  leaves out `readOnlyHint: true` on any of them.
- **Tool cap:** `DEFAULT_MEMORY_TOOL_MAX_CALLS = 8` per probe via
  `CallableMemoryTools`.
- **Settings:** factory defaults. KYB's processes get a private `HOME`,
  `PATH`, `TZ=UTC`, `GIT_CONFIG_NOSYSTEM=1` and `KYB_JOURNAL_MODEL`, which
  is the documented way to give a source install its model
  (`README.md:270-280`). They do not inherit `KYB_JOURNAL_*` variables
  from the caller.

## Declared deviations

1. **No injection:** KYB's Codex integration adds nothing to a prompt.
   `recall()` returns an empty `MemoryContext`, and memory is read with
   the tools. The MCP server's `instructions` text and KYB's agent skill
   are not added to the probe prompt.
2. **Probe turns are not recorded:** no hook runs while a probe does, so
   probes stay read-only and cannot see each other.
3. **One session per family:** each family is one Codex session in its
   own fresh Git repository with one empty commit. Recorded shell commands
   and edits are stored as events and never executed.
4. **No `journal install`:** the arm calls the hook commands that it would
   register. It installs no Git hooks and imports no history, so
   `journal_why` has no committed line to trace.
5. **Timestamps:** `--at` takes whole seconds, so recorded times lose
   their fraction. Logical-clock families (`drop_timestamps=True`) have no
   recorded times, and their events carry the run's clock.
6. **Age weighting:** search weighs a match by its age against the run's
   clock (`src/journal/search.rs:32-39`), so the run date can change the
   order of turns with close scores. The recorded times run from 23 June
   to 5 August 2026, which gives every recorded turn a weight between 0.70
   and 0.72 in late December 2026.
7. **Embeddings and cost:** vectors come from Granite inside KYB's own
   local process, and the benchmark's shared embedding service is not
   used. `memory_cost_status` stays `"not_applicable"`, as for
   `mnemocore`.
8. **One stage at a time:** all families share one private `HOME` and with
   it KYB's one embedding process, which serves one request at a time
   (`src/journal/daemon.rs:197`). A hook gives it 3 seconds
   (`src/journal/vectors.rs:29`). The arm therefore replays one stage at a
   time, as for one developer, and still runs probes in parallel. When
   twelve families were replayed at once on a busy 32-thread host, six of
   them failed at the 60-second barrier. One at a time on the same host,
   none did.

Repositories and journals of every run stay under `work_dir`
(`KEEP_STORE_DEFAULT = "always"`).

## Defaults measured on MemROI

KYB's developer used this public corpus while building the journal, and
several of its defaults were chosen on it. Scores below are mean correct
fields of 110 after the judge over five repeats, from the developer's own
runs on macOS. They explain a default and are not official results.

| Default at `v0.10.9` | Value | Measurement |
|---|---|---|
| Tool output kept per event, `KYB_JOURNAL_TOOL_CHARS` (`src/journal/capture.rs:50-54`) | 20,000 characters | not kept 90.2; 2,000: 97.6; 6,000: 98.4; 20,000: 100.8, measured only together with the answer layout below |
| Unit of a search result (`src/journal/turns.rs:211-261`) | whole turn, from a prompt to the next | single events 88.0; turns with request and reply cut at 4,000 characters 89.0; cut at 12,000 90.2 |
| Size of a search answer, `KYB_JOURNAL_SEARCH_CHARS` (`src/journal/turns.rs:36-38`) | 18,000 characters | 98.4 → 100.8, set in one step with the next row and the 20,000 characters above. Answers had reached 54,000 to 62,000 characters, and the developer's lab adapter cut them at 20,000 |
| Layout inside a turn (`src/journal/turns.rs:26,33-34`) | request 800, window around a match 2,400, neighbouring event 700 characters | the same step; no value was varied on its own |
| Escaped JSON in excerpts is unescaped (`src/journal/turns.rs:46-54`) | always | 100.8 → 101.0, within the spread of repeats |
| Index chunks (`src/journal/index.rs:28-30`) | 1,200 characters, 150 overlap | added after a probe missed a setting inside a long tool output; no other size was tried. Prototype without chunks 107.8, Rust version with them 108.0 † |
| Tool input kept per event (`src/journal/capture.rs:48`) | 2,000 characters | raised from 800 in the Rust version, not measured on its own. Edits keep as much as tool output, so that `journal_why` can find a line (`src/journal/capture.rs:277-280`) |
| Automatic context injection | none | five matching turns added before the first call: 97.6 → 86.2 |
| Order of two edits when the later one replaces text of the earlier (`src/journal/revisions.rs:68-97`) | later edit first | 0.10.7: 107.2 with 5 stale fields of 550. 0.10.8, with this order and the retries below: 109.2, none stale † |
| Missing embeddings are retried, `journal wait` (`src/journal/wait.rs`) | on | 0.10.7 left 37 vectors missing in two families after the 3-second hook budget; one of its six runs lost four probes to that and is not in the 107.2 † |

Rows marked † used `muse-ember-1.1` as agent and judge. The other rows
come from a Python prototype with Claude Haiku 5.5 in both roles, whose
replay left out the arguments of tool calls. With the arguments restored
the last prototype scored 104.6.

The remaining defaults were not chosen on this corpus. Rank fusion (24
candidates per side, k = 5, vector weight 0.8) repeats the KYB server
(`src/main.rs:1972`, `src/embed.rs:697-704`), which was tuned on its own
question set. On MemROI, adding vectors to text search moved the
prototype from 87.8 to 88.0. The age weight (floor 0.70, half-life 30
days), the `journal_show` limit (40,000 characters) and the result count
(5, at most 8) were set by judgement. Granite replaced an English-only
model so that the journal can be searched in other languages, with MemROI
as the regression check (108.8 → 108.0 †). MemROI replays were also used
to time the embedding batch (4) and the budgets (3 seconds per hook, 5
per search), without comparing other values.

## Local verification

```bash
python3 -m pytest tests/test_kyb_journal_backend.py -q
python3 -m compileall -q harness tools examples/mini-15-rounds
python3 tools/check_data.py
```

The tests run offline against a stand-in for `kyb-server`. One more test
replays a synthetic session through the real binary and model when the
pinned install is present, and is skipped otherwise.

A complete replay of the corpus runs 2,067 hooks (322 `UserPromptSubmit`,
1,431 `PostToolUse`, 314 `Stop`), 1,650 of them with a recorded time, and
ends with 5,325 embedded chunks. The 27 `skipped_messages` are assistant
messages with neither text nor a tool call. `memory_extraction` in
`metrics.json` holds these counts for every run.
