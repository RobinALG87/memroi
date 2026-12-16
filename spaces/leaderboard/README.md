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
over the 5 repeats. The headline metric is ROI(N) against the baseline
`raw_history` (reuse the raw history, 110/110 fields) at a chosen horizon
N of reuses of the built memory, with the break-even reuse count N* and
the saving Δ$(N) alongside. Thirteen memory arms are ranked;
`raw_history` (baseline) and `no_memory` (calibration, 0/110) are shown
as reference rows outside the ranking. The page carries diverging ROI
bars and a sortable table with all five repeats, stacked build/agent
cost bars, and ROI(N) curves for N = 1…20.

**Source of truth is the dataset**, not this page:
[`memroi/memroi-runs`](https://huggingface.co/datasets/memroi/memroi-runs)
at revision
[`v9-season1`](https://huggingface.co/datasets/memroi/memroi-runs/tree/v9-season1).
The copies under `data/` on this Space are byte-identical snapshots of
that revision. This is a **snapshot**: the numbers do not update
automatically and change only together with a new dataset revision.

- Code: <https://github.com/sl4m3/memroi> (`spaces/leaderboard/`)
- Dataset: <https://huggingface.co/datasets/memroi/memroi-runs>
- Scoring protocol: `docs/EVALUATION_INTEGRITY.md` in the repository

Licensing: the Space code is Apache-2.0; the benchmark data follows the
dataset card (CC BY 4.0).
