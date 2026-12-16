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

Public display of the published MemROI benchmark snapshot: 15 agent-memory
arms (3 built-in, 12 external), 5 repeats each, scored over 24 probes /
110 fields — performance bars, cost bars (log scale), a Pareto frontier,
the sortable per-arm table with all five repeats, and the manual-audit
summary of the judge.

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
