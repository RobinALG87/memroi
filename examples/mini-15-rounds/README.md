# Mini quick start — Lumen Freight (synthetic, CC0)

A fully fictional history for the Lumen Freight rollout: 18 source
events in `corpus.json` (9 per stage, 18 `sources` entries) and
23 messages in `sessions.json` — the 18 events expanded to Chat
messages, including 5 synthetic placeholder tool calls (`__placeholder__`)
for tool results whose calls are not in the source. It contains three
fact changes — `deployment_window`, `owner` and `budget_usd` — and
three read-only probes P1–P3. `agent_view` contains only the goal,
context and response fields; gold is not exposed to the agent.

`corpus.json` and `rubric.json` are **CC0 1.0**. No real names, paths or
customer data appear here. The same action-task harness and evaluator are
used as for the real corpus; only the corpus flag `synthetic: true`
changes validation (no hardcoded 12/24 counts). The mini corpus is
schema 4 (`sessions.json` schema 3, `rubric.json` schema 1) with rubric
v3 under protocol v9 (wire contract unchanged since v5):
`closed_literal`/`quantity` fields only, no `forbidden` keys at the
rubric-field level (probe-level guard values are a corpus feature —
see the root `README.md`), `unknown` is the only canonical refusal, and
each probe carries a `memory_necessity` block. This fixture's tasks are
derived from the public rubric (`task_derived: true`), so results on it
are harness self-tests, never accuracy claims.

`sessions.json` is the OpenCode-shaped view of this fixture: one session
(`LF`), 23 messages and three probes kept outside the history.
`checkpoints` records the history prefix visible to each probe (P1 sees
12 messages, after the first stage; P2/P3 see all 23). It is a committed
fixture; the runner loads it directly.

## Run

The shipped `configs/scenarios/mini.json` is a **live** smoke config
for this fixture — six of the fifteen arms (`no_memory`, `raw_history`,
`sqlite_fts5`, `mem0_oss`, `ledgermind`, `reme`), requiring a provider
key and the live gates. See "Running live" in the root `README.md`:

```bash
python3 tools/run_session_baselines.py \
  --config configs/scenarios/mini.json
```

Offline checks for this fixture live in the test suite instead:
`python3 -m pytest tests/` builds mock configs in memory on these data,
and `configs/offline-mini.json` runs the three built-in arms offline on
this fixture.
