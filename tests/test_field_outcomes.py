"""Three-outcome snapshot: counting, validation and committed-copy check."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.field_outcomes import (  # noqa: E402
    FIELDS_TOTAL,
    STATUSES,
    build_snapshot,
    check_snapshot,
    count_bundle,
)

SPACE_DATA = ROOT / "spaces" / "leaderboard" / "data"


def _statuses(correct, incorrect, unknown):
    seq = ["correct"] * correct + ["incorrect"] * incorrect + ["unknown"] * unknown
    assert len(seq) == FIELDS_TOTAL
    return {f"f{i}": status for i, status in enumerate(seq)}


def _bundle(arm, repeat, correct, incorrect, unknown):
    rest = FIELDS_TOTAL - correct - incorrect
    return {
        "arm": arm,
        "repeat": repeat,
        "probes": [{"field_statuses": _statuses(correct, incorrect, rest)}],
    }


def _write_tree(root: Path, per_arm):
    """per_arm: {arm: [(correct, incorrect), ...] over repeats 1..5}."""
    for arm, repeats in per_arm.items():
        for index, (correct, incorrect) in enumerate(repeats, start=1):
            unknown = FIELDS_TOTAL - correct - incorrect
            bundle = _bundle(arm, index, correct, incorrect, unknown)
            folder = root / arm / f"r{index}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "manual_judge_audit.json").write_text(
                json.dumps(bundle), encoding="utf-8"
            )


def _synthetic_leaderboard(arms_spec):
    return {
        "dataset": "memroi/memroi-benchmark",
        "dataset_revision": "v9-season1",
        "arms": [
            {"arm": arm, "manual_fields_correct_mean": correct_mean}
            for arm, correct_mean in arms_spec
        ],
    }


def _full_synthetic(tmp_path):
    """17 arms x 5 repeats; correct varies per arm and repeat."""
    per_arm = {}
    spec = []
    for i in range(17):
        arm = f"arm{i:02d}"
        repeats = [
            (
                100 - i + r,
                3,
            )
            for r in range(5)
        ]  # (correct, incorrect)
        per_arm[arm] = repeats
        spec.append((arm, sum(c for c, _ in repeats) / 5))
    _write_tree(tmp_path, per_arm)
    return per_arm, _synthetic_leaderboard(spec)


def test_count_bundle_splits_probes():
    bundle = {
        "probes": [
            {"field_statuses": _statuses(60, 10, 40) | {}},
        ],
    }
    # 60/10/40 in a single probe of 110 fields.
    assert count_bundle(bundle) == {"correct": 60, "incorrect": 10, "unknown": 40}


def test_count_bundle_accepts_list_statuses():
    seq = ["correct"] * 110
    bundle = {"probes": [{"field_statuses": seq}]}
    assert count_bundle(bundle)["correct"] == 110


def test_count_bundle_rejects_bad_status():
    bundle = {"probes": [{"field_statuses": {"f0": "maybe"}}]}
    with pytest.raises(ValueError, match="unexpected field status"):
        count_bundle(bundle)


def test_count_bundle_rejects_wrong_total():
    bundle = {"probes": [{"field_statuses": {"f0": "correct", "f1": "unknown"}}]}
    with pytest.raises(ValueError, match="sum to 2"):
        count_bundle(bundle)


def test_build_snapshot_means_and_order(tmp_path):
    per_arm, leaderboard = _full_synthetic(tmp_path)
    snapshot = build_snapshot(tmp_path, leaderboard)
    assert snapshot["arms_total"] == 17
    assert snapshot["fields_total"] == FIELDS_TOTAL
    assert [a["arm"] for a in snapshot["arms"]] == [
        a["arm"] for a in leaderboard["arms"]
    ]
    first = snapshot["arms"][0]
    assert first["correct_per_repeat"] == [c for c, _ in per_arm["arm00"]]
    assert first["incorrect_mean"] == 3.0
    assert first["unknown_mean"] == 110 - first["correct_mean"] - 3.0
    for status in STATUSES:
        assert len(first[f"{status}_per_repeat"]) == 5


def test_build_snapshot_rejects_correct_mean_mismatch(tmp_path):
    _, leaderboard = _full_synthetic(tmp_path)
    leaderboard["arms"][2]["manual_fields_correct_mean"] += 1.0
    with pytest.raises(ValueError, match="correct mean"):
        build_snapshot(tmp_path, leaderboard)


def test_check_snapshot_rejects_tampered_mean(tmp_path):
    _, leaderboard = _full_synthetic(tmp_path)
    snapshot = build_snapshot(tmp_path, leaderboard)
    snapshot["arms"][0]["correct_mean"] += 1.0
    with pytest.raises(ValueError):
        check_snapshot(snapshot, leaderboard)


def test_committed_snapshot_matches_leaderboard():
    snapshot = json.loads(
        (SPACE_DATA / "field-outcomes.json").read_text(encoding="utf-8")
    )
    leaderboard = json.loads(
        (SPACE_DATA / "leaderboard.json").read_text(encoding="utf-8")
    )
    check_snapshot(snapshot, leaderboard)
    arms = {a["arm"]: a for a in snapshot["arms"]}
    assert len(arms) == 17
    assert (
        arms["raw_history"]["correct_mean"],
        arms["raw_history"]["incorrect_mean"],
        arms["raw_history"]["unknown_mean"],
    ) == (110.0, 0.0, 0.0)
    assert (
        arms["no_memory"]["correct_mean"],
        arms["no_memory"]["incorrect_mean"],
        arms["no_memory"]["unknown_mean"],
    ) == (0.0, 0.0, 110.0)
