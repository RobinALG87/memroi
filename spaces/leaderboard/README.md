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
recorded values (reviewer: opencode/deepseek-v4.1-flash, 2026-12-15),
averaged over the 5 repeats. Every field has three outcomes — correct, wrong or
unknown — carried by the derived snapshot `data/field-outcomes.json`
(means and per-repeat counts for all 15 arms × 5 repeats × 110 fields,
derived from the published judge-audit sidecars in the dataset).
With P/W/U the three means and the error penalty λ (a wrong field costs
λ× an unknown field; λ = 1, 2, 5, 10 or 20, default 10 as an assumption),
the effective fields are Q = 110 − U − λW and the headline metric is
ROI(N) = Q·V(k) / (C_build/N + C_agent(k)) − 1 against the baseline
`raw_history` (110 correct · 0 wrong · 0 unknown · Q 110), where
V(k) = C_R(k)/110 is the baseline price of one field and the agent price
multiplier k (default 1, presets 0.5 / 1 / 2 / 5 / 10) scales agent cost:
C_agent(k) = k·cost_agent_usd_mean, C_R(k) = k·C_R0, while C_build is
fixed and is not scaled. ROI, N*, Δ$ and λ* are all recomputed at the
current k and horizon N. The break-even reuse count
N* = C_build / (Q·V(k) − C_agent(k)) (never when the denominator is not
positive) and the saving Δ$(N) = N·(Q·V(k) − C_agent(k)) − C_build sit
alongside; arms with Q ≤ 0 are destructive (ROI ≤ −100%, N* never).
Thirteen memory arms are ranked; `raw_history` (baseline) and
`no_memory` (calibration, 0 correct · 0 wrong · 110 unknown · Q 0) are
shown as reference rows outside the ranking.

The page is organized into six sections:

1. **01 Efficiency / ROI** — controls for N, λ, agent price × k, the arm
   filter and the view CSV; baseline strip, diverging ROI bars and the
   calibration strip.
2. **02 Performance & Cost** — two full-width tables for all 15 arms:
   Performance ranked by mean correct fields (with the min–max range of
   actual correct fields over the 5 repeats and Δ vs raw_history) and
   Cost ranked by mean C_total(k) (with the derived per-repeat cost range,
   C_build, C_agent(k) and C_agent vs raw_history). Only the 13 memory
   arms are ranked; `raw_history` and `no_memory` are reference rows
   without a rank. The filter does not apply here; Performance does not
   depend on N, λ or k, and Cost depends only on k.
3. **03 Economics** — stacked build/agent cost bars for all 15 arms and
   ROI(N) curves for the 13 memory arms at N = 1…20, recomputed from the
   current λ and k. The filter is not applied here.
4. **04 Memory arms** — sortable table of the memory arms (filtered by
   the §01 filter), expandable to all 5 repeats with outcome counts and
   derived per-repeat build/agent/total cost lines.
5. **05 Method** — formulas, assumptions, relative indicators and the
   derived per-repeat cost spread.
6. **06 Data & links** — canonical dataset files and links.

`Agent price ×` (k) is a scenario what-if for a different agent token
price on the same arms; it uniformly scales agent token cost for every
arm and the baseline, assumes unchanged token-usage patterns and
unchanged accuracy, and is not a re-run of the benchmark. Memory build
cost is held fixed and is not re-priced. Relative indicators do not
depend on k: C_agent(k)/C_R(k) = agent0/C_R0 and Δ correct = P − 110.

Per-repeat build/agent/total cost ranges are a derived spread, not
measured per-repeat bills: `cost_usd_per_repeat − memory_cost_usd_per_repeat`
is normalized so its mean equals `C_agent` at k = 1, and the build array
is normalized to `C_build`. The normalization removes the level of
third-party scoring costs outside the agent+memory model while keeping
the shape of the variation; at the current k the per-repeat agent cost
is multiplied by k and the means equal C_build, k·C_agent and
C_total(k). Correct ranges are the direct min–max of `correct_per_repeat`.
The light theme uses per-arm lightness values chosen to stay at least
3:1 against the light backgrounds; the dark theme keeps its palette.

**Source of truth is the dataset**, not this page:
[`memroi/memroi-benchmark`](https://huggingface.co/datasets/memroi/memroi-benchmark)
at revision
[`v9-season1`](https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1).
The leaderboard copies under `data/` on this Space are byte-identical
snapshots of that revision; `data/field-outcomes.json` is a derived
snapshot of the same revision. The snapshots keep the historical
field `"dataset": "memroi/memroi-runs"`; the canonical URL is now
`memroi/memroi-benchmark`, and old links redirect. This is a **snapshot**: the numbers do
not update automatically and change only together with a new dataset
revision.

Economic model sources: Zellinger & Thomson, arXiv:2507.03834
(<https://arxiv.org/abs/2507.03834>); DolphinBench, arXiv:2609.24971
(<https://arxiv.org/abs/2609.24971>); incremental cost-effectiveness
ratio (<https://en.wikipedia.org/wiki/Incremental_cost-effectiveness_ratio>);
cost-effectiveness analysis
(<https://en.wikipedia.org/wiki/Cost-effectiveness_analysis>).

- Code: <https://github.com/sl4m3/memroi> (`spaces/leaderboard/`)
- Dataset: <https://huggingface.co/datasets/memroi/memroi-benchmark>
- Scoring protocol: `docs/EVALUATION_INTEGRITY.md` in the repository

Licensing: the Space code is Apache-2.0; the benchmark data follows the
dataset card (CC BY 4.0).
