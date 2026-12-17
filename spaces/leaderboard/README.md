---
title: MemROI Leaderboard
emoji: 📊
sdk: static
license: apache-2.0
colorFrom: blue
colorTo: indigo
tags:
  - benchmark
  - agent-memory
  - evaluation
  - leaderboard
---

# MemROI Leaderboard

Public display of the published MemROI benchmark snapshot (`v9-season1`, benchmark 1.0.1, reissued 2026-12-17):
15 agent-memory arms (3 built-in, 12 external), 5 repeats each, scored over
110 fields by independent rubric review. The Space has two static pages:

- **`index.html` — the leaderboard** (main page): compact hero, λ/w controls,
  §01 MemROI Index, §02 Build & Agent efficiency and §03 Accuracy & cost.
- **`details.html` — Method & calculations** (details page): §04 Method,
  §05 Data & links, snapshot specification, raw simulated-cost table and the
  data cards. The details page has no controls or charts and reads the saved
  λ and w from `localStorage` (defaults λ=10, w=0.5) only to render its raw
  table; it works independently of the main page.

The leaderboard presents three dimensionless MemROI indices — `S_build`,
`S_agent` and their geometric aggregate `I_final` — and two independent
efficiency planes, plus a stacked accuracy chart and two cost tables for the
13 memory arms.

Accuracy on this Space comes solely from the independent rubric review of
recorded values (reviewer model: `opencode/deepseek-v4.1-flash`, 2026-12-15; honcho re-runs 2026-12-17),
averaged over the 5 repeats. The judged rows were reviewed by a language
model against the rubric's field definitions and accepted values (scope:
all 75 bundles, 650 judged field rows — 443 judge upgrades and 207 judge
refusals); this is not a human judge audit, and a separate human judge
audit has not been conducted. Every field has three outcomes — correct,
wrong or unknown — carried by the derived snapshot `data/field-outcomes.json`
(means and per-repeat counts for all 15 arms × 5 repeats × 110 fields,
derived from the published judge-audit sidecars in the dataset; the JSON
key `manual_fields_correct_mean` keeps its original name).

## Page structure

**Main page (`index.html`)**

1. **01 MemROI Index** — three dimensionless indices over the 13 memory
   arms at the current λ and w: `S_build` (Build Efficiency), `S_agent`
   (Agent Efficiency) and their geometric aggregate `I_final`. A short intro
   and a compact legend state that 13 memory arms are sorted by `I_final`
   descending (best left), that whiskers are the 5-repeat `min–max` range
   (not a confidence interval), and that negative values below the −10 floor
   are capped with a break marker (exact values in the label, tooltip and
   aria). A vertical histogram shows `I_final`: each vertical column is a
   single arm colour on a signed scale from the zero line, with a thin
   whisker and end caps showing the descriptive 5-repeat `min–max` range of
   `I_final_r`. Horizontal reference lines mark `raw_history` at the current
   w and `no_memory = 0.0`. Under the chart is the sortable main table
   (default `I_final` descending, best left first; `aria-sort` on column
   headers; model ranks 1..13 do not change): `Rank`, `Arm`, `MemROI Index
   (I_final)`, `Build Index (S_build)`, `Agent Index (S_agent)`, `Accuracy %`,
   `Errors %`, `Unknown %`, `Q %`, `Build (×median)`, `Agent (×median)` and
   `% of raw` (Agent % of raw_history = `C_agent / C_agent(raw_history) ×
   100%`). Reference anchors `raw_history` (baseline) and `no_memory`
   (calibration) sit in a compact muted `#index-references` block titled
   `Reference anchors — not ranked`, are not ranked and are excluded from
   the medians and cost tables. The main page has no Method, Limitations,
   specification sheet or data grid; those live on `details.html`.
2. **02 Build & Agent efficiency** — two compact vertical charts side by
   side, `Build Efficiency — S_build` and `Agent Efficiency — S_agent`, for
   the same 13 memory arms. Each plane is sorted independently by its own
   index descending (best left first): Build Efficiency by `S_build`
   descending and Agent Efficiency by `S_agent` descending; the orders can
   differ from each other and from the §01 `I_final` order. The charts use
   5-repeat min–max whiskers, zero line, the same negative cap rules and
   exact values in tooltips/aria; plane columns do not display a model rank
   (an explicit `I_final rank` in a tooltip/aria label is the §01 model
   rank, not a plane rank). Hovering or focusing an arm highlights the same
   arm (`.is-hot`) in both planes, in §01 and in §03; leaving removes the
   highlight. Both planes react live to λ and w (w changes `I_final` only,
   not the S_build/S_agent values or plane orders).
3. **03 Accuracy & cost** — a stacked accuracy histogram and two cost tables
   for the 13 memory arms only (`role === "memory"`; reference anchors
   `raw_history`/`no_memory` are excluded). Accuracy is stacked `P / W / U`
   with `P + W + U = 110` fields, sorted by accuracy descending (best left;
   tie-break errors ascending, unknown ascending, then arm name), with
   `X / 110` and percentage labels, a three-segment legend and an axis
   0–110. Tooltips/aria show accuracy, `P / 110`, errors, unknown and the
   5-repeat accuracy `min–max` from the per-repeat outcomes (not a
   confidence interval). The `Memory formation cost` table (`C_build`) lists
   `Arm`, `Mean`, `5-repeat min–max`, `× median`; `sqlite_fts5` shows
   `$0 · local build (no API charge)`. The `Agent work cost` table
   (`C_agent`) lists `Arm`, `Mean`, `5-repeat min–max`, `× median`,
   `% of raw`. Both cost tables show only the 13 memory arms, are sorted by
   ascending mean cost (tie-break arm name), use the same `fmtMoney` format
   and simulated empty-cache prices (cold-start prefix-cache simulation,
   mean of 5 repeats, judge excluded), and stay independent of λ and w.

Visible text on the hero, controls, §01 and §02 contains no `$`; §03 shows
simulated dollar amounts, and tooltips/aria labels in §01/§02/§03 use
compact facts with `$` via `fmtMoney` (formulas, `M/D`, medians, per-repeat
arrays and raw costs are on `details.html#method` and in the raw block on
`details.html#data`). Tooltips are short fact lines (no formulas or
per-repeat arrays) and aria labels are a single compact line; `data-tip` is
HTML-escaped and `aria-label` carries the same facts.

The sticky controls panel sits directly after the Hero on `index.html`
(sticky on wide screens, in flow on narrow screens), followed by a short
caption linking to `details.html#method`. **Controls:** λ (presets
`2 / 5 / 10 / 20`, default `10`; custom input accepts λ ≥ 1; readout
`t = 1 − 1/λ`, so λ=10 gives `t = 90%` and λ=1 gives `t = 0%`) and w
(index weight of S_agent in I_final; presets `Balanced 50/50` (w=0.5,
default), `Expensive agent 25/75` (w=0.75) and `Build-heavy 75/25`
(w=0.25)). Values persist in `localStorage` under `memroi-index-lambda`
and `memroi-index-w`; the legacy key `memroi-roi-lambda` is read only once
during initialization when the new key is absent, then the value is stored
under the new key (an invalid new key resets to 10 and the legacy key is
not read). Both λ and w update §01–§02 live; §03 does not depend on λ or w.
All calculations use simulated empty-cache prices from
`data/cost-simulated.json`; the static `data/leaderboard.csv` is a derived
Space snapshot offered for download, with provider-reported cost fields
omitted; the canonical CSV in the dataset is the source, not an export of
the current view. Legacy
`index.html#method` and `index.html#data` anchors redirect to
`details.html#method` and `details.html#data`.

**Details page (`details.html`)**

- **04 Method** — protocol, three outcomes, formulas of the three indices,
  λ/w assumptions, per-repeat whiskers, sorting rules, reference anchors,
  cold-start prefix-cache simulation source/provenance, full chart and
  controls definitions, and limitations.
- **05 Data & links** — canonical dataset files, derived Space snapshots,
  the historical dataset field note, the snapshot specification sheet, the
  collapsed **Raw data (simulated costs, 5 repeats)** table computed with
  `assets/model.js` at the saved λ and w (defaults λ=10, w=0.5) and 14 data
  cards. The raw table is closed by default and contains simulated dollar
  amounts (`$`). On data errors the matching notice is shown, the raw block
  is cleared and hidden, and the static Method/Data sections stay visible.

## Cost model, formulas and assumptions

`data/cost-simulated.json` is a derived snapshot generated by
`tools/cost_snapshot.py` from the 5 published `summary.json` v4 files per
arm (summary v4 via `harness/run_summary.py` and
`harness/cache_cost_sim.py`). The cost model is a **cold-start
prefix-cache simulation**: an empty prompt cache on every run × arm × leg
× model, deterministic (no sampling); memory = simulated memory leg +
decision API reported cost; agent = simulated agent leg; the judge is
excluded. The file carries per-repeat arrays, repeat ids, relative
source-run paths and provenance (`generated_by`, `cost_model`,
`derived_from`, `dataset_revision`, `source_tree`, `source_runs`,
`repeat_ids`). Regenerate with `python3 tools/cost_snapshot.py --source
<runs dir>`; verify with `python3 tools/cost_snapshot.py --check`. The
snapshot is comparable and reproducible across arms (an empty cache for
every run, judge excluded). It is not a transcribed table and does not
update automatically. Means and 5-repeat min–max whiskers are computed
over the 5 published repeats. Local computation and storage are not
billed as an API charge: `sqlite_fts5` (and the other built-in arms) have
a local build (no API charge) priced at $0, and that $0 enters the
formulas as its `C_build`.

## Three indices (§01–§02): S_build, S_agent, I_final

The indices are computed from the base snapshots (`field-outcomes.json`
and `cost-simulated.json`) at the current λ and w. With
`P = correct_mean`, `W = incorrect_mean`, `U = unknown_mean` and
`F = 110`:

- `Q = (F − U − λ·W) / F` (a fraction; `Q % = 100·Q`);
- `M_build = median(C_build)` and `M_agent = median(C_agent)` over the
  **13 `role === "memory"` arms only**, using the mean fields
  (`raw_history` and `no_memory` anchors are excluded);
- `D_build = 1 + C_build / M_build` and `D_agent = 1 + C_agent / M_agent`
  (median normalisation `1 + C/median(C)`, robust to outliers and
  zero-cost arms; signs are preserved);
- `S_build = Q ≥ 0 ? 100·Q / D_build : 100·Q·D_build`, and `S_agent` the
  same with `D_agent` (sign-safe: scores stay negative when `Q < 0`);
- `I_final = Q === 0 ? 0 : sign(Q) · |S_build|^(1−w) · |S_agent|^w`
  (geometric aggregation with agent weight w).

The headline `S_build`, `S_agent` and `I_final` are computed from the
mean fields and are **not** replaced by the mean of the per-repeat
values. For each repeat r the same fixed medians `M_build`/`M_agent`
from the mean fields are used: `Q_r = (F − U_r − λ·W_r)/F`,
`D_*_r = 1 + C_*_r/M_*`, `S_*_r` with the same sign-safe formulas and
`I_final_r` with the same w. The whisker over each column is the
descriptive 5-repeat `min–max` range of `I_final_r` (or `S_build_r`,
`S_agent_r` in §02), not a confidence interval; because the aggregation
is nonlinear, `mean(I_final_r)` can differ slightly from the headline.

Rankings use unrounded mean-field values: the §01 vertical histogram and
main table default to `I_final` descending (best left first), with
tie-break `S_build` descending, then `S_agent` descending, then arm name;
ranks 1..13 only for memory arms. The main table can be sorted by any
column and keeps its sort across λ/w changes. Each §02 plane is sorted
independently by its own index descending (best left first): `S_build`
for Build Efficiency and `S_agent` for Agent Efficiency, with the same
arm-name tie-break; this order is independent of the §01 model rank.
`raw_history` and `no_memory` are not ranked, are excluded from the
medians, and are shown in a muted reference block (their exact scores are
also in tooltips/aria).

With P/W/U the three means from the outcomes snapshot and the error
penalty λ (a wrong field costs λ× an unknown field; main presets 2 / 5 /
10 / 20, default 10 as a coding-agent assumption, not a measurement;
custom input accepts λ ≥ 1; `t = 1 − 1/λ`, equivalently `λ = 1/(1−t)`,
λ=10 → t=90%). The weight `w` in the geometric aggregate is the agent
share of `I_final` (default 0.5; presets Balanced 50/50, Expensive agent
25/75, Build-heavy 75/25) and is an editorial choice, not a measurement.
When `Q < 0` the sign-safe formula keeps `S_build`, `S_agent` and
`I_final` negative; at `Q = 0` `I_final` is defined as 0. The baseline
`raw_history` (110 correct · 0 wrong · 0 unknown, Q = 1, no build cost)
and calibration `no_memory` (0 correct · 0 wrong · 110 unknown, Q = 0,
I_final = 0) are reference anchors only. The simulated empty-cache prices
are a deterministic cold-start simulation model result, not a provider
bill; latency is not measured. Limitations are listed in §04 on
`details.html`.

The light theme uses per-arm lightness values chosen to stay at least
3:1 against the light backgrounds; the dark theme keeps its palette.
Tables use `table-layout: fixed` with `colgroup` and internal horizontal
scroll on narrow screens (the 390px layout scrolls the wide tables and
charts inside their wrappers, not the page). The control panel is sticky
only on wide screens of `index.html`; `details.html` has a sticky masthead
only and no sticky-control scroll offset.

## Error states

Both pages load three JSON snapshots with `Promise.allSettled` and show a
page-specific notice if a file is missing, malformed or fails validation:
`#load-error`, `#field-outcomes-error`, `#cost-simulated-error` on
`index.html`; `#details-load-error`, `#details-outcomes-error`,
`#details-cost-simulated-error` on `details.html`. On the main page the
dynamic §01/§02/§03 containers (`#index-chart`, `#index-references`,
`#index-table-body`, `#plane-build-chart`, `#plane-agent-chart`,
`#accuracy-chart`, `#build-cost-body`, `#agent-cost-body`) are cleared, the
§03 tables lose all rows and no unhandled exceptions escape;
on the details page the raw block is cleared and hidden while Method and
Data remain visible (the specification sheet keeps its static fallback
values if `leaderboard.json` failed). Controls, theme toggle and
navigation continue to work in error states.

## Source of truth

**Source of truth is the dataset**, not this site:
[`memroi/memroi-benchmark`](https://huggingface.co/datasets/memroi/memroi-benchmark)
at revision
[`v9-season1`](https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1).
The leaderboard copies under `data/` on this Space are derived display
snapshots of that revision with the unused provider-reported cost fields
omitted, while the complete canonical files remain in the dataset;
`data/field-outcomes.json` and
`data/cost-simulated.json` are derived snapshots of the same revision
(not canonical dataset files). The immutable JSON snapshots keep the
historical field `"dataset": "memroi/memroi-runs"`; the canonical dataset
name is now `memroi/memroi-benchmark` (renamed from `memroi/memroi-runs`
on 2026-12-16; old links redirect), and the page displays the canonical
name and explains the historical field. This is a **snapshot**: the
numbers do not update automatically and change only together with a new
dataset revision.

- Code: <https://github.com/sl4m3/memroi> (`spaces/leaderboard/`)
- Dataset: <https://huggingface.co/datasets/memroi/memroi-benchmark>
- Generator for the simulated snapshot: `tools/cost_snapshot.py`
- Scoring protocol: `docs/EVALUATION_INTEGRITY.md` in the repository
- Governance: `GOVERNANCE.md` in the repository

Licensing: the Space code is Apache-2.0; the benchmark data follows the
dataset card (CC BY 4.0).

## Local preview and checks

Serve the Space directory locally (both pages and relative paths work
from the Space root):

```bash
python3 -m http.server 8765 --directory spaces/leaderboard
# open http://127.0.0.1:8765/index.html and http://127.0.0.1:8765/details.html
```

Static and model checks:

```bash
node --check spaces/leaderboard/assets/app.js
node --check spaces/leaderboard/assets/details.js
node --check spaces/leaderboard/assets/model.js
node tests/test_leaderboard_model.js
pytest tests/test_leaderboard_space.py -q
python3 tools/cost_snapshot.py --check
python3 tools/check_data.py
```
