#!/usr/bin/env python3
"""Derive the simulated-cost snapshot for the leaderboard Space.

The canonical ``leaderboard.json`` carries the provider-reported cost
fields, which depend on the cache state left behind by earlier runs
(arm order, warm cache). The comparative, empty-cache price is the
simulated one written by ``summarize_run`` (summary v4,
``harness/run_summary.py`` / ``harness/cache_cost_sim.py``). This tool
collects it from the run summaries and writes
``spaces/leaderboard/data/cost-simulated.json``:

- ``memory_usd`` -- memory formation: simulated memory leg
  (``memory_cache_cost.simulated_usd``, 0 where the leg is not metered)
  plus the decision API's reported cost (``decision_reported_usd``);
- ``agent_usd`` -- simulated agent leg (``agent_cache_cost.simulated_usd``);
- ``total_usd`` -- ``memory_usd + agent_usd`` (cross-checked against the
  summary's ``total_simulated_usd``). The judge never enters any of them.

Every arm has one ``summary.json`` per published repeat (5 repeats per
arm). Each repeat is identified from the run directory name (an ``rN``
token) or an explicit repeat field in the summary, never from an
arbitrary sort of paths; the mapping is stored as ``repeat_ids`` and
``source_runs`` in the snapshot. The leaderboard file read for the
cross-check (by default the Space copy, which omits the
provider-reported cost fields) is only read, never modified, by this
tool.

Usage::

    python3 tools/cost_snapshot.py --source <runs dir>   # generate snapshot
    python3 tools/cost_snapshot.py --check               # verify committed snapshot
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEADERBOARD = ROOT / "spaces" / "leaderboard" / "data" / "leaderboard.json"
DEFAULT_OUTPUT = ROOT / "spaces" / "leaderboard" / "data" / "cost-simulated.json"
DEFAULT_SOURCE_TREE = "published runs/ at revision v9-season1 (local read-only checkout used for generation)"

SUMMARY_NAME = "summary.json"
MIN_SUMMARY_VERSION = 4
SCHEMA_VERSION = 1
CANONICAL_DATASET = "memroi/memroi-benchmark"
HISTORICAL_DATASET = "memroi/memroi-runs"
DATASET_ALIASES = (CANONICAL_DATASET, HISTORICAL_DATASET)
GENERATED_BY = "tools/cost_snapshot.py"
COST_MODEL = (
    "harness/cache_cost_sim.py via summarize_run (summary v4): empty prompt "
    "cache per run x arm x leg x model; memory = simulated memory leg + "
    "decision API reported cost; agent = simulated agent leg; judge excluded"
)
DERIVED_FROM_TEMPLATE = (
    "summary.json (summary v4) of the {repeats} published runs per arm at dataset "
    "revision {revision}; regenerate with tools/cost_snapshot.py --source <runs dir>"
)


def _derived_from(leaderboard, repeats):
    return DERIVED_FROM_TEMPLATE.format(
        repeats=repeats, revision=leaderboard.get("dataset_revision")
    )


REPEAT_TOKEN = re.compile(r"(?:^|[-_])r(\d+)(?:[-_]|$)", re.IGNORECASE)
MEAN_TOLERANCE = 1e-6
TOTAL_TOLERANCE = 1e-8
SUMMARY_TOTAL_TOLERANCE = 1e-6
NOT_METERED_REASON = "no metered memory leg"


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _num(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what}: expected a number, got {value!r}")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{what}: non-finite cost {value!r}")
    if number < 0:
        raise ValueError(f"{what}: negative cost {value}")
    return number


def _optional_num(value, what):
    if value is None:
        return 0.0
    return _num(value, what)


def row_costs(row, where):
    """Split one summary v4 arm row into (memory, agent, total) USD."""
    arm = row.get("arm")
    total = row.get("total_simulated_usd")
    reason = row.get("total_simulated_reason")
    if total is None:
        reason = reason or "no reason recorded"
        raise ValueError(f"{where}: {arm}: no simulated price ({reason})")
    if reason is not None and str(reason).strip():
        raise ValueError(
            f"{where}: {arm}: total_simulated_reason is set ({reason}) "
            "even though a simulated price is present"
        )
    agent_block = row.get("agent_cache_cost")
    if not isinstance(agent_block, dict):
        raise ValueError(f"{where}: {arm}: missing agent_cache_cost")
    agent = _num(agent_block.get("simulated_usd"), f"{where}: {arm} agent")
    memory_block = row.get("memory_cache_cost")
    if not isinstance(memory_block, dict):
        raise ValueError(f"{where}: {arm}: missing memory_cache_cost")
    sim_memory = memory_block.get("simulated_usd")
    if sim_memory is None:
        reason = memory_block.get("reason")
        if memory_block.get("complete") is True and reason == NOT_METERED_REASON:
            sim_memory = 0.0
        else:
            hint = reason or "no reason recorded"
            raise ValueError(f"{where}: {arm}: simulated memory price missing ({hint})")
    memory = _num(sim_memory, f"{where}: {arm} memory") + _optional_num(
        row.get("decision_reported_usd"), f"{where}: {arm} decision_reported_usd"
    )
    memory = round(memory, 8)
    total = _num(total, f"{where}: {arm} total")
    if abs(memory + agent - total) > SUMMARY_TOTAL_TOLERANCE:
        raise ValueError(
            f"{where}: {arm}: memory + agent ({memory + agent}) != total_simulated_usd ({total})"
        )
    return memory, agent, round(memory + agent, 8)


def repeat_id_from_path(path, source, summary):
    """Return the 1-based repeat id of one summary, or raise if ambiguous."""
    explicit = summary.get("repeat_id", summary.get("repeat"))
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit < 1:
            raise ValueError(f"{path}: invalid repeat id {explicit!r}")
        return explicit
    relative = path.relative_to(source)
    found = set()
    for part in relative.parts[:-1]:
        for match in REPEAT_TOKEN.finditer(part):
            found.add(int(match.group(1)))
    if len(found) != 1:
        detail = "no rN token" if not found else f"ambiguous rN tokens {sorted(found)}"
        raise ValueError(
            f"{path}: cannot determine the repeat id from the run path ({detail}); "
            "add a repeat_id to summary.json or use unambiguous run directories"
        )
    return next(iter(found))


def build_snapshot(source_dir, leaderboard=None, source_tree=None):
    if leaderboard is None:
        leaderboard = load_json(DEFAULT_LEADERBOARD)
    source = Path(source_dir)
    if not source.is_dir():
        raise ValueError(f"source directory does not exist: {source}")
    expected = [a["arm"] for a in leaderboard.get("arms", [])]
    repeats = int(leaderboard.get("repeats_per_arm") or 5)
    if repeats < 1:
        raise ValueError(f"invalid repeats_per_arm: {repeats}")
    grouped = {arm: {} for arm in expected}
    seen_paths = set()
    for path in sorted(source.rglob(SUMMARY_NAME)):
        summary = load_json(path)
        version = summary.get("summary_version") or 0
        if version < MIN_SUMMARY_VERSION:
            raise ValueError(
                f"{path}: summary_version {version} < {MIN_SUMMARY_VERSION}"
            )
        repeat_id = repeat_id_from_path(path, source, summary)
        if repeat_id < 1 or repeat_id > repeats:
            raise ValueError(f"{path}: repeat id {repeat_id} is outside 1..{repeats}")
        relative = path.relative_to(source).as_posix()
        if relative in seen_paths:
            raise ValueError(f"duplicate summary path {relative}")
        seen_paths.add(relative)
        rows = summary.get("arms")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{path}: summary has no arms list")
        for row in rows:
            arm = row.get("arm")
            if arm not in grouped:
                raise ValueError(f"{path}: unexpected arm {arm!r}")
            if repeat_id in grouped[arm]:
                raise ValueError(
                    f"{path}: duplicate summary for {arm} repeat {repeat_id}"
                )
            grouped[arm][repeat_id] = (relative, row_costs(row, path))
    arms = []
    for arm in expected:
        found = grouped[arm]
        missing = [r for r in range(1, repeats + 1) if r not in found]
        if missing:
            raise ValueError(
                f"{arm}: missing summaries for repeats {missing} "
                f"(expected {repeats} summaries, got {len(found)})"
            )
        ordered = [found[r] for r in range(1, repeats + 1)]
        memory_per = [round(costs[0], 8) for _, costs in ordered]
        agent_per = [round(costs[1], 8) for _, costs in ordered]
        total_per = [round(memory_per[i] + agent_per[i], 8) for i in range(repeats)]
        memory_mean = round(sum(memory_per) / repeats, 8)
        agent_mean = round(sum(agent_per) / repeats, 8)
        total_mean = round(memory_mean + agent_mean, 8)
        source_runs = [relative for relative, _ in ordered]
        if len(set(source_runs)) != len(source_runs):
            raise ValueError(f"{arm}: duplicate source_runs entries")
        arms.append(
            {
                "arm": arm,
                "repeats": repeats,
                "memory_usd_mean": memory_mean,
                "agent_usd_mean": agent_mean,
                "total_usd_mean": total_mean,
                "memory_usd_per_repeat": memory_per,
                "agent_usd_per_repeat": agent_per,
                "total_usd_per_repeat": total_per,
                "source_runs": source_runs,
                "repeat_ids": list(range(1, repeats + 1)),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": CANONICAL_DATASET,
        "dataset_revision": leaderboard.get("dataset_revision"),
        "generated_by": GENERATED_BY,
        "cost_model": COST_MODEL,
        "derived_from": _derived_from(leaderboard, repeats),
        "source_tree": source_tree or DEFAULT_SOURCE_TREE,
        "arms": arms,
    }


def _check_provenance(snapshot):
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version {snapshot.get('schema_version')!r} != {SCHEMA_VERSION}"
        )
    dataset = snapshot.get("dataset")
    if dataset not in DATASET_ALIASES:
        raise ValueError(f"dataset {dataset!r} is not {CANONICAL_DATASET!r}")
    if snapshot.get("generated_by") != GENERATED_BY:
        raise ValueError(f"generated_by must be {GENERATED_BY!r}")
    for key in ("cost_model", "derived_from", "source_tree"):
        value = snapshot.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"snapshot is missing {key}")
    provenance_blob = " ".join(
        str(snapshot.get(key)) for key in ("cost_model", "derived_from")
    ).lower()
    if "transcribed" in provenance_blob or "table" in provenance_blob:
        raise ValueError("derived_from/cost_model must not cite a transcribed table")
    if "summary v4" not in provenance_blob:
        raise ValueError("derived_from/cost_model must cite summary v4")
    if str(snapshot.get("dataset_revision") or "") not in provenance_blob:
        raise ValueError("derived_from/cost_model must cite the dataset revision")


def check_snapshot(snapshot, leaderboard=None):
    """Raise ``ValueError`` when the snapshot is inconsistent."""
    if leaderboard is None:
        leaderboard = load_json(DEFAULT_LEADERBOARD)
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot must be a JSON object")
    _check_provenance(snapshot)
    if snapshot.get("dataset_revision") != leaderboard.get("dataset_revision"):
        raise ValueError("dataset_revision differs from leaderboard.json")
    expected = [a["arm"] for a in leaderboard.get("arms", [])]
    repeats = int(leaderboard.get("repeats_per_arm") or 5)
    arms = snapshot.get("arms")
    if not isinstance(arms, list):
        raise ValueError("snapshot has no arms list")
    names = [a.get("arm") if isinstance(a, dict) else None for a in arms]
    if names != expected:
        raise ValueError(
            f"arms differ from leaderboard.json (expected order {expected}, got {names})"
        )
    for entry in arms:
        arm = entry["arm"]
        if entry.get("repeats") != repeats:
            raise ValueError(f"{arm}: repeats {entry.get('repeats')!r} != {repeats}")
        means = {}
        for key in ("memory", "agent", "total"):
            mean = _num(entry.get(f"{key}_usd_mean"), f"{arm} {key}_usd_mean")
            values = entry.get(f"{key}_usd_per_repeat")
            if not isinstance(values, list) or len(values) != repeats:
                raise ValueError(
                    f"{arm}: {key}_usd_per_repeat must be a list of {repeats} prices"
                )
            parsed = [_num(v, f"{arm} {key}_usd_per_repeat") for v in values]
            if abs(sum(parsed) / repeats - mean) > MEAN_TOLERANCE:
                raise ValueError(
                    f"{arm}: {key}_usd_mean does not match per-repeat values"
                )
            means[key] = mean
        ids = entry.get("repeat_ids")
        if not isinstance(ids, list) or sorted(ids) != list(range(1, repeats + 1)):
            raise ValueError(f"{arm}: repeat_ids must be 1..{repeats}, got {ids!r}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{arm}: duplicate repeat_ids")
        sources = entry.get("source_runs")
        if not isinstance(sources, list) or len(sources) != repeats:
            raise ValueError(f"{arm}: source_runs must list {repeats} paths")
        if not all(isinstance(s, str) and s.strip() for s in sources):
            raise ValueError(f"{arm}: source_runs must be non-empty strings")
        if any(
            Path(s).is_absolute() or s.startswith("/") or s.startswith("\\")
            for s in sources
        ):
            raise ValueError(f"{arm}: source_runs must be relative paths")
        if len(set(sources)) != len(sources):
            raise ValueError(f"{arm}: duplicate source_runs entries")
        if abs(means["memory"] + means["agent"] - means["total"]) > TOTAL_TOLERANCE:
            raise ValueError(
                f"{arm}: memory_usd_mean + agent_usd_mean != total_usd_mean"
            )
        for index in range(repeats):
            mem = _num(entry["memory_usd_per_repeat"][index], f"{arm} memory")
            agent = _num(entry["agent_usd_per_repeat"][index], f"{arm} agent")
            total = _num(entry["total_usd_per_repeat"][index], f"{arm} total")
            if abs(mem + agent - total) > TOTAL_TOLERANCE:
                raise ValueError(
                    f"{arm}: total_usd_per_repeat[{index}] != memory + agent"
                )
    by_arm = {entry["arm"]: entry for entry in arms}
    for arm in ("raw_history", "no_memory", "sqlite_fts5"):
        if arm not in by_arm:
            continue
        entry = by_arm[arm]
        memory_values = entry.get("memory_usd_per_repeat") or []
        if _num(entry.get("memory_usd_mean"), f"{arm} memory_usd_mean") != 0.0:
            raise ValueError(f"{arm}: memory_usd_mean must be 0")
        if any(_num(v, f"{arm} memory") != 0.0 for v in memory_values):
            raise ValueError(f"{arm}: memory_usd_per_repeat must be 0")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--source", type=Path, help="tree holding the runs' summary.json"
    )
    group.add_argument(
        "--check", action="store_true", help="verify the committed snapshot"
    )
    parser.add_argument("--leaderboard", type=Path, default=DEFAULT_LEADERBOARD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-tree", default=DEFAULT_SOURCE_TREE)
    args = parser.parse_args(argv)
    leaderboard = load_json(args.leaderboard)
    try:
        if args.check:
            check_snapshot(load_json(args.output), leaderboard)
            print(f"{args.output}: OK")
            return 0
        snapshot = build_snapshot(args.source, leaderboard, args.source_tree)
        check_snapshot(snapshot, leaderboard)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(snapshot['arms'])} arms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
