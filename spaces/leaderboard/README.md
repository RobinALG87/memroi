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

Public display of the published MemROI benchmark snapshot through an
economic, ROI lens: 15 agent-memory arms (3 built-in, 12 external),
5 repeats each, scored over 110 fields by independent rubric review.

Accuracy on this page comes solely from the independent rubric review of
recorded values (reviewer model: `opencode/deepseek-v4.1-flash`, 2026-12-15),
averaged over the 5 repeats. The judged rows were reviewed by a language
model against the rubric's field definitions and accepted values (scope:
all 75 bundles, 658 judged field rows — 451 judge upgrades and 207 judge
refusals); this is not a human judge audit, and a separate human judge
audit has not been conducted. Every field has three outcomes — correct,
wrong or unknown — carried by the derived snapshot `data/field-outcomes.json`
(means and per-repeat counts for all 15 arms × 5 repeats × 110 fields,
derived from the published judge-audit sidecars in the dataset; the JSON
key `manual_fields_correct_mean` keeps its original name).

## Page structure

1. **01 Main ranking — MemROI Index** — three dimensionless indices over
   the 13 memory arms at the current λ and w: `S_build` (Build Efficiency),
   `S_agent` (Agent Efficiency) and their geometric aggregate `I_final`.
   A vertical histogram shows `I_final` sorted descending: each vertical
   column is a single arm colour on a signed scale from the zero line,
   with a thin whisker and end caps showing the descriptive 5-repeat
   `min–max` range of `I_final_r` (not a confidence interval). Horizontal
   reference lines mark `raw_history` at the current w and `no_memory =
   0.0`. Negative values below the visual −10 floor are drawn capped with
   a break marker; the exact value is shown in the column label, tooltip
   and aria label. Under the chart is the sortable main table (default
   `I_final` descending; `aria-sort` on column headers; model ranks 1..13
   do not change): `Rank`, `Arm`, `MemROI Index (I_final)`, `Build Index
   (S_build)`, `Agent Index (S_agent)`, `Accuracy %`, `Errors %`,
   `Unknown %`, `Q %`, `Build (×median)`, `Agent (×median)` and `% of raw`
   (Agent % of raw_history = `C_agent / C_agent(raw_history) × 100%`).
   There are no visible absolute dollars in §01/§02: `$C_build`,
   `$C_agent`, `P/W/U`, medians, formulas and per-repeat arrays are in
   tooltips, aria labels and the collapsed `<details id="index-raw">`
   “Raw data (simulated costs, 5 repeats)”. `local build (no API charge)`
   is kept for `sqlite_fts5`. Reference anchors `raw_history` (baseline)
   and `no_memory` (calibration) sit in a muted `#index-references` block,
   are not ranked and are excluded from the medians. Fixed at simulated
   empty-cache mean fields (`k = 1×`, 5 repeats, cold-start prefix-cache
   simulation, judge excluded); reactive to λ and w, independent of N, k
   and the filter.
2. **02 Two independent planes — Build and Agent efficiency** — two
   compact vertical charts side by side, `Build Efficiency — S_build` and
   `Agent Efficiency — S_agent`, for the same 13 memory arms in the same
   order as §01, with 5-repeat min–max whiskers, zero line, the same
   negative cap rules and exact values in tooltips/aria. Hovering or
   focusing an arm highlights the same arm (`.is-hot`) in both planes and
   in §01; leaving removes the highlight. Both planes react live to λ and
   w; ROI, N*, λ* and booked economics are in §03–§04.
3. **03 Why: accuracy, build, agent** — ROI definitions and the sortable
   “triangle” table (Identity / Accuracy / Price / Return / Payback:
   Rank, Memory, Correct, Wrong, Unknown, Q, C_build, C_agent(k),
   Agent % of raw, ROI@1, ROI@N, ROI@∞, N*), expanding each row to the 5
   published repeats with direct per-repeat outcomes, costs and ROI; ROI
   bars with baseline `raw_history` and calibration `no_memory` strips;
   and the preserved Performance & Cost sub-block (mean correct fields
   with actual min–max range; mean C_total(k) with actual min–max range
   of the 5 published simulated repeats).
4. **04 Robustness & economics** — λ sensitivity table (`ROI@N and rank
   at different λ` with the λ = 1, 2, 5, 10, 20 axis and λ*), `N* at
   different λ` table, variation over the 5 repeats (Q per repeat,
   ROI@N min…max and rank range), cost stack and ROI(N) curves for
   N = 1…20, and the booked-vs-simulated comparison table at fixed Layer 1
   assumptions (λ=10, N=10, k=1×), computed live from `leaderboard.json`
   and `cost-simulated.json`.
5. **05 Method** — protocol, three outcomes, formulas (ROI and the three
   indices), assumptions, cold-start prefix-cache simulation
   source/provenance, direct per-repeat spread and limitations.
6. **06 Data & links** — canonical dataset files, derived Space
   snapshots and links.

The sticky controls panel sits directly after the Hero (sticky on wide
screens, in flow on narrow screens). **Index controls:** λ (presets
`2 / 5 / 10 / 20`, default `10`; custom input accepts λ ≥ 1; readout
`t = 1 − 1/λ`, so λ=10 gives `t = 90%` and λ=1 gives `t = 0%`) and w
(index weight of S_agent in I_final; presets `Balanced 50/50` (w=0.5,
default), `Expensive agent 25/75` (w=0.75) and `Build-heavy 75/25`
(w=0.25); `localStorage` key `memroi-index-w`). λ updates §01–§04
(shared with the ROI model); w updates §01–§02 only. **ROI controls:**
N, k, arm filter and CSV affect §03–§04 only and do not change the §01
index or the §02 planes. The filter applies only to the §03 triangle
table, ROI bars and CSV — not to the §03 Performance & Cost detail or
§04. Controls persist in `localStorage`. All calculations use simulated
empty-cache prices from `data/cost-simulated.json`; booked prices from
`leaderboard.json` are used only in the §04 comparison table.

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
`derived_from`, `dataset_revision`, `source_tree`). Regenerate with
`python3 tools/cost_snapshot.py --source <runs dir>`; verify with
`python3 tools/cost_snapshot.py --check`. It is not a transcribed table
and does not update automatically. Means and 5-repeat min–max whiskers
are computed over the 5 published repeats. Local computation and storage
are not billed as an API charge: `sqlite_fts5` (and the other built-in
arms) have a local build priced at $0 (no API charge), and that `$0`
enters the formulas as its `C_build`.

## Three indices (§01–§02): S_build, S_agent, I_final

The indices are computed from the base snapshots (`field-outcomes.json`
and `cost-simulated.json`) at the current λ and w, independent of N, k,
filter and sort controls. With `P = correct_mean`, `W = incorrect_mean`,
`U = unknown_mean` and `F = 110`:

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
Rankings use unrounded mean-field values: `I_final` descending,
tie-break `S_build` descending, then `S_agent` descending, then arm name;
ranks 1..13 only for memory arms. `raw_history` and `no_memory` are not
ranked, are excluded from the medians, and are shown in a muted reference
block (their exact scores are also in tooltips/aria).

With P/W/U the three means from the outcomes snapshot and the error
penalty λ (a wrong field costs λ× an unknown field; main presets 2 / 5 /
10 / 20, default 10 as a coding-agent assumption, not a measurement;
custom input accepts λ ≥ 1; `t = 1 − 1/λ`, equivalently `λ = 1/(1−t)`,
λ=10 → t=90%), the effective fields are Q = 110 − U − λW. For the
baseline `raw_history` (110 correct · 0 wrong · 0 unknown · Q 110 · build
0), the simulated empty-cache baseline price of one field is
V(k) = C_R(k)/110 with C_R(k) = k · C_R0. The agent price multiplier k
(default 1, presets 0.5 / 1 / 2 / 5 / 10) scales the agent cost of every
arm and the baseline: C_agent(k) = k · cost_agent_usd_mean,
C_R(k) = k · C_R0, V(k) = C_R(k)/110, while C_build is fixed and is not
scaled. It assumes unchanged token usage and accuracy and is not a
re-run of the benchmark. Relative indicators do not depend on k:
C_agent(k)/C_R(k) = agent0/C_R0 and Δ correct = P − 110.

ROI formulas:
`C_build = memory_usd_mean`; `C_agent(k) = k · agent_usd_mean`;
`C_total(k) = C_build + C_agent(k)`;
`C(N,k) = C_build/N + C_agent(k)`;
`ROI(N) = Q·V(k)/C(N,k) − 1`;
`ROI@1 = Q·V(k)/(C_build + C_agent(k)) − 1`;
`ROI@∞ = Q·V(k)/C_agent(k) − 1` (no build);
`D(k) = Q·V(k) − C_agent(k)`;
`N* = C_build/D(k)` if D(k) > 0 else never (0 when C_build = 0 and
D(k) > 0);
`Δ$(N) = N·D(k) − C_build`;
`λ*(N) = (F − U − C(N,k)/V(k))/W` (— when W = 0);
`CPCF@N = C(N,k)/P` (details/CSV only).

N* is the continuous break-even reuse count; the verdict rounds it up
(ceil). `Q ≤ 0` destroys value at this λ; `D(k) ≤ 0` is never;
C_build = 0 with D(k) > 0 is “pays back from the 1st use; C_build = $0”;
0 < N* ≤ 1 is “pays back from the 1st use”; N* > N is “not yet at N”.
N = 10 is the default reuse horizon: one use is one task / session run
with the memory already built, without rebuilding; the memory is built
once and reused N times at constant agent cost and accuracy (a reuse
model, not a forecast). `no_memory` is the calibration arm (0 correct ·
0 wrong · 110 unknown, Q = 0, ROI = −100%, not ranked); `raw_history`
and `no_memory` are never ranked.

Per-repeat build/agent/total values are the direct simulated values from
the 5 published summaries (aligned by `repeat_ids`), not a normalised
spread. The older derived normalised spread from booked per-repeat data
is retired and is not used for any simulated chart. Per-repeat ROI/ranks
use paired repeat outcomes and costs: Q_r = F − U_r − λW_r,
C_agent_r(k) = k·agent_usd_per_repeat[r], and
ROI_r(N) = Q_r·V(k)/(C_build_r/N + C_agent_r(k)) − 1 with V(k) from the
baseline mean (repeats are not paired with the baseline). Booked
per-repeat costs are not published as a separate bill; the booked
comparison uses means only. Components are rounded independently to 4
decimals; totals and CSV use unrounded values.

## Booked vs simulated

Simulated prices are the main and comparable, reproducible source:
empty cache for every arm, judge excluded. Booked prices depend on a
warmed provider cache and run order; the §04 comparison table shows
both at the fixed Layer 1 assumptions. The baseline and the count of
profitable arms change with the price source (for example, `graphiti`
and `letta` swap places, and `letta`'s build cost is much lower on
booked prices because of the warmed cache). This is a transparent
sensitivity comparison, not a claim that simulated is universally
“correct”.

The light theme uses per-arm lightness values chosen to stay at least
3:1 against the light backgrounds; the dark theme keeps its palette.
Tables use `table-layout: fixed` with `colgroup` and internal horizontal
scroll on narrow screens (the 390px layout scrolls the wide tables and
charts inside their wrappers, not the page). The control panel is
sticky only on wide screens.

## Source of truth

**Source of truth is the dataset**, not this page:
[`memroi/memroi-benchmark`](https://huggingface.co/datasets/memroi/memroi-benchmark)
at revision
[`v9-season1`](https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1).
The leaderboard copies under `data/` on this Space are byte-identical
snapshots of that revision; `data/field-outcomes.json` and
`data/cost-simulated.json` are derived snapshots of the same revision
(not canonical dataset files). The immutable JSON snapshots keep the
historical field `"dataset": "memroi/memroi-runs"`; the canonical dataset
name is now `memroi/memroi-benchmark` (renamed from `memroi/memroi-runs`
on 2026-12-16; old links redirect), and the page displays the canonical
name and explains the historical field. This is a **snapshot**: the
numbers do not update automatically and change only together with a new
dataset revision.

Economic model sources: Zellinger & Thomson, arXiv:2507.03834
(<https://arxiv.org/abs/2507.03834>); DolphinBench, arXiv:2609.24971
(<https://arxiv.org/abs/2609.24971>); incremental cost-effectiveness
ratio (<https://en.wikipedia.org/wiki/Incremental_cost-effectiveness_ratio>);
cost-effectiveness analysis
(<https://en.wikipedia.org/wiki/Cost-effectiveness_analysis>).

- Code: <https://github.com/sl4m3/memroi> (`spaces/leaderboard/`)
- Dataset: <https://huggingface.co/datasets/memroi/memroi-benchmark>
- Generator for the simulated snapshot: `tools/cost_snapshot.py`
- Scoring protocol: `docs/EVALUATION_INTEGRITY.md` in the repository

Licensing: the Space code is Apache-2.0; the benchmark data follows the
dataset card (CC BY 4.0).
