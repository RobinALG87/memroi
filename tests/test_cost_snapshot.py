"""Simulated-cost snapshot: collection from summaries, validation, committed copy."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.cost_snapshot import (  # noqa: E402
    CANONICAL_DATASET,
    DEFAULT_OUTPUT,
    build_snapshot,
    check_snapshot,
    load_json,
)

SPACE_DATA = ROOT / "spaces" / "leaderboard" / "data"


def _leaderboard(arms, repeats=2, revision="test-rev", dataset="memroi/memroi-runs"):
    return {
        "dataset": dataset,
        "dataset_revision": revision,
        "repeats_per_arm": repeats,
        "arms": [{"arm": arm} for arm in arms],
    }


def _row(arm, memory, decision, agent):
    total = (memory or 0.0) + (decision or 0.0) + agent
    return {
        "arm": arm,
        "agent_cache_cost": {"simulated_usd": agent},
        "memory_cache_cost": {
            "simulated_usd": memory,
            "complete": True,
            "reason": None if memory is not None else "no metered memory leg",
        },
        "decision_reported_usd": decision,
        "total_simulated_usd": total,
        "total_simulated_reason": None,
    }


def _write(root: Path, name: str, rows, version=4):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(
        json.dumps({"summary_version": version, "arms": rows}), encoding="utf-8"
    )


def _tree(root: Path, per_run):
    for name, rows in per_run:
        _write(root, name, rows)


def test_build_splits_memory_agent_and_orders_by_repeat_id(tmp_path):
    lb = _leaderboard(["raw_history", "lm"], repeats=3)
    _tree(
        tmp_path,
        [
            (
                "run-r3-x",
                [_row("raw_history", None, None, 0.6), _row("lm", 0.3, 0.03, 0.03)],
            ),
            (
                "run-r1-x",
                [_row("raw_history", None, None, 0.2), _row("lm", 0.1, 0.02, 0.01)],
            ),
            (
                "run-r2-x",
                [_row("raw_history", None, None, 0.4), _row("lm", 0.2, 0.0, 0.02)],
            ),
        ],
    )
    snap = build_snapshot(tmp_path, lb, "test-tree")
    assert snap["dataset"] == CANONICAL_DATASET
    assert snap["generated_by"] == "tools/cost_snapshot.py"
    assert snap["dataset_revision"] == "test-rev"
    lm = next(a for a in snap["arms"] if a["arm"] == "lm")
    assert lm["repeat_ids"] == [1, 2, 3]
    assert lm["memory_usd_per_repeat"] == [0.12, 0.2, 0.33]
    assert lm["agent_usd_per_repeat"] == [0.01, 0.02, 0.03]
    assert lm["total_usd_per_repeat"] == [0.13, 0.22, 0.36]
    assert lm["source_runs"] == [
        "run-r1-x/summary.json",
        "run-r2-x/summary.json",
        "run-r3-x/summary.json",
    ]
    assert lm["memory_usd_mean"] == pytest.approx(0.65 / 3, abs=1e-8)
    assert lm["agent_usd_mean"] == pytest.approx(0.02)
    assert lm["total_usd_mean"] == pytest.approx(
        lm["memory_usd_mean"] + lm["agent_usd_mean"], abs=1e-8
    )
    raw = next(a for a in snap["arms"] if a["arm"] == "raw_history")
    assert raw["memory_usd_mean"] == 0.0
    assert raw["memory_usd_per_repeat"] == [0.0, 0.0, 0.0]
    assert raw["agent_usd_mean"] == pytest.approx(0.4)
    check_snapshot(snap, lb)


def test_explicit_repeat_field_is_used(tmp_path):
    lb = _leaderboard(["lm"], repeats=1, revision="r-x")
    _write(tmp_path, "opaque", [_row("lm", 0.1, None, 0.01)])
    path = tmp_path / "opaque" / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["repeat_id"] = 1
    path.write_text(json.dumps(data), encoding="utf-8")
    snap = build_snapshot(tmp_path, lb)
    assert snap["arms"][0]["repeat_ids"] == [1]
    check_snapshot(snap, lb)


def test_missing_simulated_price_is_an_error(tmp_path):
    row = _row("lm", 0.1, None, 0.01)
    row["total_simulated_usd"] = None
    row["total_simulated_reason"] = "memory cache cost incomplete"
    _write(tmp_path, "r1", [row])
    with pytest.raises(ValueError, match="no simulated price"):
        build_snapshot(tmp_path, _leaderboard(["lm"], repeats=1))


def test_total_simulated_reason_is_an_error_even_with_total(tmp_path):
    row = _row("lm", 0.1, None, 0.01)
    row["total_simulated_reason"] = "memory cache cost incomplete"
    _write(tmp_path, "r1", [row])
    with pytest.raises(ValueError, match="total_simulated_reason"):
        build_snapshot(tmp_path, _leaderboard(["lm"], repeats=1))


def test_missing_memory_price_without_not_metered_reason_is_an_error(tmp_path):
    row = _row("lm", None, None, 0.01)
    row["memory_cache_cost"] = {
        "simulated_usd": None,
        "complete": False,
        "reason": "incomplete",
    }
    row["total_simulated_usd"] = 0.01
    _write(tmp_path, "r1", [row])
    with pytest.raises(ValueError, match="simulated memory price missing"):
        build_snapshot(tmp_path, _leaderboard(["lm"], repeats=1))


def test_summary_total_mismatch_is_an_error(tmp_path):
    row = _row("lm", 0.1, 0.0, 0.01)
    row["total_simulated_usd"] = 0.5
    _write(tmp_path, "r1", [row])
    with pytest.raises(ValueError, match="memory \\+ agent"):
        build_snapshot(tmp_path, _leaderboard(["lm"], repeats=1))


def test_old_summary_version_is_rejected(tmp_path):
    _write(tmp_path, "r1", [_row("lm", 0.1, None, 0.01)], version=3)
    with pytest.raises(ValueError, match="summary_version"):
        build_snapshot(tmp_path, _leaderboard(["lm"], repeats=1))


def test_repeat_count_must_match(tmp_path):
    _write(tmp_path, "r1", [_row("lm", 0.1, None, 0.01)])
    with pytest.raises(ValueError, match="missing summaries for repeats"):
        build_snapshot(tmp_path, _leaderboard(["lm"], repeats=2))


def test_duplicate_repeat_is_rejected(tmp_path):
    _tree(
        tmp_path,
        [
            ("run-r1-a", [_row("lm", 0.1, None, 0.01)]),
            ("run-r1-b", [_row("lm", 0.2, None, 0.01)]),
        ],
    )
    with pytest.raises(ValueError, match="duplicate summary"):
        build_snapshot(tmp_path, _leaderboard(["lm"], repeats=1))


def test_unexpected_arm_is_rejected(tmp_path):
    _write(tmp_path, "r1", [_row("other", 0.1, None, 0.01)])
    with pytest.raises(ValueError, match="unexpected arm"):
        build_snapshot(tmp_path, _leaderboard(["lm"], repeats=1))


def test_ambiguous_repeat_path_is_rejected(tmp_path):
    _write(tmp_path, "opaque", [_row("lm", 0.1, None, 0.01)])
    with pytest.raises(ValueError, match="cannot determine the repeat id"):
        build_snapshot(tmp_path, _leaderboard(["lm"], repeats=1))


def test_negative_and_boolean_prices_are_rejected(tmp_path):
    _tree(
        tmp_path,
        [("r1", [_row("lm", 0.1, None, 0.01)]), ("r2", [_row("lm", 0.1, None, 0.01)])],
    )
    snap = build_snapshot(tmp_path, _leaderboard(["lm"], repeats=2))
    bad = copy.deepcopy(snap)
    bad["arms"][0]["memory_usd_mean"] = -0.1
    with pytest.raises(ValueError, match="negative"):
        check_snapshot(bad, _leaderboard(["lm"], repeats=2))
    bad2 = copy.deepcopy(snap)
    bad2["arms"][0]["agent_usd_per_repeat"][0] = True
    with pytest.raises(ValueError, match="expected a number"):
        check_snapshot(bad2, _leaderboard(["lm"], repeats=2))


def test_check_rejects_inconsistent_total_and_means(tmp_path):
    _tree(
        tmp_path,
        [("r1", [_row("lm", 0.1, None, 0.01)]), ("r2", [_row("lm", 0.1, None, 0.01)])],
    )
    lb = _leaderboard(["lm"], repeats=2)
    snap = build_snapshot(tmp_path, lb)
    bad = copy.deepcopy(snap)
    bad["arms"][0]["total_usd_mean"] = 0.5
    with pytest.raises(
        ValueError, match="does not match per-repeat|memory_usd_mean \\+ agent_usd_mean"
    ):
        check_snapshot(bad, lb)
    bad2 = copy.deepcopy(snap)
    bad2["arms"][0]["memory_usd_per_repeat"][0] = 0.5
    with pytest.raises(ValueError, match="does not match per-repeat"):
        check_snapshot(bad2, lb)
    bad3 = copy.deepcopy(snap)
    bad3["arms"][0]["total_usd_per_repeat"][0] = 0.5
    with pytest.raises(
        ValueError, match="does not match per-repeat|total_usd_per_repeat"
    ):
        check_snapshot(bad3, lb)


def test_check_rejects_provenance_and_schema_problems(tmp_path):
    _tree(
        tmp_path,
        [("r1", [_row("lm", 0.1, None, 0.01)]), ("r2", [_row("lm", 0.1, None, 0.01)])],
    )
    lb = _leaderboard(["lm"], repeats=2)
    snap = build_snapshot(tmp_path, lb)
    bad = copy.deepcopy(snap)
    bad["derived_from"] = "transcribed from table"
    with pytest.raises(ValueError, match="transcribed"):
        check_snapshot(bad, lb)
    bad2 = copy.deepcopy(snap)
    bad2["generated_by"] = "someone"
    with pytest.raises(ValueError, match="generated_by"):
        check_snapshot(bad2, lb)
    bad3 = copy.deepcopy(snap)
    bad3["schema_version"] = 2
    with pytest.raises(ValueError, match="schema_version"):
        check_snapshot(bad3, lb)
    bad4 = copy.deepcopy(snap)
    bad4["dataset"] = "memroi/other"
    with pytest.raises(ValueError, match="dataset"):
        check_snapshot(bad4, lb)
    bad5 = copy.deepcopy(snap)
    bad5["arms"][0]["source_runs"] = ["/abs/path/summary.json", "b/summary.json"]
    with pytest.raises(ValueError, match="relative"):
        check_snapshot(bad5, lb)
    bad6 = copy.deepcopy(snap)
    bad6["arms"][0]["repeat_ids"] = [1, 1]
    with pytest.raises(ValueError, match="repeat_ids"):
        check_snapshot(bad6, lb)


def test_check_rejects_arm_order_repeats_sources_and_means(tmp_path):
    _tree(
        tmp_path,
        [("r1", [_row("lm", 0.1, None, 0.01)]), ("r2", [_row("lm", 0.1, None, 0.01)])],
    )
    lb = _leaderboard(["lm"], repeats=2)
    snap = build_snapshot(tmp_path, lb)
    bad = copy.deepcopy(snap)
    bad["arms"].append(copy.deepcopy(bad["arms"][0]))
    with pytest.raises(ValueError, match="arms differ"):
        check_snapshot(bad, lb)
    bad2 = copy.deepcopy(snap)
    bad2["arms"][0]["source_runs"] = ["a/summary.json", "a/summary.json"]
    with pytest.raises(ValueError, match="duplicate source_runs"):
        check_snapshot(bad2, lb)
    bad3 = copy.deepcopy(snap)
    bad3["arms"][0]["repeats"] = 1
    with pytest.raises(ValueError, match="repeats"):
        check_snapshot(bad3, lb)


def test_check_requires_zero_build_for_reference_and_builtin(tmp_path):
    lb = _leaderboard(["raw_history", "sqlite_fts5"], repeats=1)
    _write(
        tmp_path,
        "r1",
        [_row("raw_history", None, None, 0.2), _row("sqlite_fts5", None, None, 0.02)],
    )
    snap = build_snapshot(tmp_path, lb)
    check_snapshot(snap, lb)
    for arm in ("raw_history", "sqlite_fts5"):
        bad = copy.deepcopy(snap)
        entry = next(a for a in bad["arms"] if a["arm"] == arm)
        entry["memory_usd_mean"] = 0.01
        entry["memory_usd_per_repeat"] = [0.01]
        entry["total_usd_mean"] = round(
            entry["memory_usd_mean"] + entry["agent_usd_mean"], 8
        )
        entry["total_usd_per_repeat"] = [entry["total_usd_mean"]]
        with pytest.raises(ValueError, match="memory"):
            check_snapshot(bad, lb)


def test_committed_snapshot_matches_leaderboard_and_plan_facts():
    snapshot = load_json(DEFAULT_OUTPUT)
    leaderboard = load_json(SPACE_DATA / "leaderboard.json")
    check_snapshot(snapshot, leaderboard)
    assert snapshot["schema_version"] == 1
    assert snapshot["dataset"] == "memroi/memroi-benchmark"
    assert snapshot["dataset_revision"] == "v9-season1"
    assert snapshot["generated_by"] == "tools/cost_snapshot.py"
    assert "summary v4" in snapshot["derived_from"]
    assert "transcribed" not in json.dumps(snapshot).lower()
    arms = {a["arm"]: a for a in snapshot["arms"]}
    assert len(arms) == 17
    assert [a["arm"] for a in snapshot["arms"]] == [
        a["arm"] for a in leaderboard["arms"]
    ]
    for entry in snapshot["arms"]:
        assert entry["repeats"] == 5
        assert entry["repeat_ids"] == [1, 2, 3, 4, 5]
        assert len(entry["memory_usd_per_repeat"]) == 5
        assert len(entry["agent_usd_per_repeat"]) == 5
        assert len(entry["total_usd_per_repeat"]) == 5
        assert len(entry["source_runs"]) == 5
        assert all(not Path(p).is_absolute() for p in entry["source_runs"])
        assert all(not p.startswith("/") for p in entry["source_runs"])
        assert entry["source_runs"][0].endswith("summary.json")
    for arm in ("raw_history", "no_memory", "sqlite_fts5"):
        assert arms[arm]["memory_usd_mean"] == 0.0
        assert arms[arm]["memory_usd_per_repeat"] == [0.0] * 5
    assert arms["honcho"]["total_usd_per_repeat"][0] == pytest.approx(
        arms["honcho"]["memory_usd_per_repeat"][0]
        + arms["honcho"]["agent_usd_per_repeat"][0],
        abs=1e-8,
    )
    assert arms["honcho"]["total_usd_mean"] == pytest.approx(
        arms["honcho"]["memory_usd_mean"] + arms["honcho"]["agent_usd_mean"], abs=1e-8
    )
    # Cross-check means against the reviewed four-decimal reference table (<= $0.0001).
    expected = {
        "ledgermind": (0.1722, 0.0163),
        "langmem": (0.3350, 0.0185),
        "hindsight": (0.2261, 0.0131),
        "claude_mem": (0.4143, 0.0287),
        "mem0_oss": (0.0224, 0.0166),
        "honcho": (0.2612, 0.0271),
        "reme": (0.2695, 0.0207),
        "graphiti": (0.4946, 0.0341),
        "letta": (0.3984, 0.0254),
        "memobase": (0.0526, 0.0155),
        "sqlite_fts5": (0.0, 0.0203),
        "cognee": (0.5218, 0.0267),
        "supermemory": (1.0032, 0.0568),
    }
    for arm, (build, agent) in expected.items():
        assert abs(arms[arm]["memory_usd_mean"] - build) <= 0.0001
        assert abs(arms[arm]["agent_usd_mean"] - agent) <= 0.0001
    assert abs(arms["raw_history"]["agent_usd_mean"] - 0.2441) <= 0.0001
    assert abs(arms["no_memory"]["agent_usd_mean"] - 0.0103) <= 0.0001


def test_cli_check_ok():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "cost_snapshot.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout
