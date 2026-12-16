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
5 repeats each, scored over 110 fields by manual verification.

Accuracy on this page comes solely from manual verification, averaged
over the 5 repeats. Every field has three outcomes — correct, wrong or
unknown — carried by the derived snapshot `data/field-outcomes.json`
(means and per-repeat counts for all 15 arms × 5 repeats × 110 fields,
derived from the published manual-review sidecars in the dataset).
With P/W/U the three means and the error penalty λ (a wrong field costs
λ× an unknown field; λ = 1, 2, 5, 10 or 20, default 10 as an assumption),
the effective fields are Q = 110 − U − λW and the headline metric is
ROI(N) = Q·V / (C_build/N + C_agent) − 1 against the baseline
`raw_history` (110 correct · 0 wrong · 0 unknown · Q 110), where
V = C_R/110 is the baseline price of one field, at a chosen horizon N
of reuses of the built memory. The break-even reuse count
N* = C_build / (Q·V − C_agent) (never when the denominator is not
positive) and the saving Δ$(N) = N·(Q·V − C_agent) − C_build sit
alongside; arms with Q ≤ 0 are destructive (ROI ≤ −100%, N* never).
Thirteen memory arms are ranked; `raw_history` (baseline) and
`no_memory` (calibration, 0 correct · 0 wrong · 110 unknown · Q 0) are
shown as reference rows outside the ranking. The page carries diverging
ROI bars, a sortable table with all five repeats, stacked build/agent
cost bars, and ROI(N) curves for N = 1…20 at the current λ.

**Source of truth is the dataset**, not this page:
[`memroi/memroi-runs`](https://huggingface.co/datasets/memroi/memroi-runs)
at revision
[`v9-season1`](https://huggingface.co/datasets/memroi/memroi-runs/tree/v9-season1).
The leaderboard copies under `data/` on this Space are byte-identical
snapshots of that revision; `data/field-outcomes.json` is a derived
snapshot of the same revision. This is a **snapshot**: the numbers do
not update automatically and change only together with a new dataset
revision.

Economic model sources: Zellinger & Thomson, arXiv:2507.03834
(<https://arxiv.org/abs/2507.03834>); DolphinBench, arXiv:2609.24971
(<https://arxiv.org/abs/2609.24971>); incremental cost-effectiveness
ratio (<https://en.wikipedia.org/wiki/Incremental_cost-effectiveness_ratio>);
cost-effectiveness analysis
(<https://en.wikipedia.org/wiki/Cost-effectiveness_analysis>).

- Code: <https://github.com/sl4m3/memroi> (`spaces/leaderboard/`)
- Dataset: <https://huggingface.co/datasets/memroi/memroi-runs>
- Scoring protocol: `docs/EVALUATION_INTEGRITY.md` in the repository

Licensing: the Space code is Apache-2.0; the benchmark data follows the
dataset card (CC BY 4.0).
