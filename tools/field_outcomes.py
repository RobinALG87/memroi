#!/usr/bin/env python3
"""Derive the three-outcome field snapshot for the leaderboard Space.

Reads the published manual-review sidecars
(``analysis/manual_judge_audit/**/manual_judge_audit.json`` in the dataset
staging area or a local runs tree), counts ``correct`` / ``incorrect`` /
``unknown`` per bundle from ``probes[].field_statuses``, and writes the
deterministic snapshot ``spaces/leaderboard/data/field-outcomes.json``
consumed by the Space. The leaderboard file used for the cross-check
(by default the Space copy) is only read, never modified by this tool;
the snapshot's correct means are cross-checked against its
``manual_fields_correct_mean`` values.

Usage::

    python3 tools/field_outcomes.py --source <dir>   # generate snapshot
    python3 tools/field_outcomes.py --check          # verify committed snapshot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEADERBOARD = ROOT / "spaces" / "leaderboard" / "data" / "leaderboard.json"
DEFAULT_OUTPUT = ROOT / "spaces" / "leaderboard" / "data" / "field-outcomes.json"

STATUSES = ("correct", "incorrect", "unknown")
FIELDS_TOTAL = 110
REPEATS_PER_ARM = 5
ARMS_TOTAL = 16
MEAN_TOLERANCE = 1e-6
SIDECAR_NAME = "manual_judge_audit.json"


def _status_values(field_statuses):
    """Yield status strings from a dict {field: status} or a plain list."""
    if isinstance(field_statuses, dict):
        return list(field_statuses.values())
    if isinstance(field_statuses, (list, tuple)):
        return list(field_statuses)
    raise ValueError("field_statuses must be a dict or a list")


def count_bundle(bundle):
    """Count the three outcomes in one sidecar bundle dict.

    Returns ``{"correct": int, "incorrect": int, "unknown": int}``.
    Raises ``ValueError`` on an unexpected status or when the counts do
    not sum to ``FIELDS_TOTAL``.
    """
    counts = {status: 0 for status in STATUSES}
    probes = bundle.get("probes") if isinstance(bundle, dict) else None
    if not isinstance(probes, list):
        raise ValueError("bundle has no 'probes' list")
    for probe in probes:
        if not isinstance(probe, dict) or "field_statuses" not in probe:
            raise ValueError("probe without 'field_statuses'")
        for status in _status_values(probe["field_statuses"]):
            if status not in counts:
                raise ValueError(f"unexpected field status: {status!r}")
            counts[status] += 1
    total = sum(counts.values())
    if total != FIELDS_TOTAL:
        raise ValueError(f"bundle counts sum to {total}, expected {FIELDS_TOTAL}")
    return counts


def load_leaderboard(path=None):
    path = Path(path) if path is not None else DEFAULT_LEADERBOARD
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def build_snapshot(source_dir, leaderboard=None):
    """Aggregate every sidecar under ``source_dir`` into a snapshot dict.

    ``leaderboard`` is the parsed ``leaderboard.json`` (loaded from the
    default Space copy when omitted): it fixes the arm order and the
    expected correct means.
    """
    if leaderboard is None:
        leaderboard = load_leaderboard()
    source = Path(source_dir)
    if not source.is_dir():
        raise ValueError(f"source directory does not exist: {source}")

    expected_arms = [a["arm"] for a in leaderboard.get("arms", [])]
    grouped = {arm: {} for arm in expected_arms}
    for path in sorted(source.rglob(SIDECAR_NAME)):
        with open(path, encoding="utf-8") as handle:
            bundle = json.load(handle)
        arm = bundle.get("arm")
        repeat = bundle.get("repeat")
        if arm not in grouped:
            raise ValueError(f"{path}: unexpected arm {arm!r}")
        if repeat in grouped[arm]:
            raise ValueError(f"{path}: duplicate bundle for {arm} repeat {repeat}")
        grouped[arm][repeat] = count_bundle(bundle)

    arms = []
    for entry in leaderboard.get("arms", []):
        arm = entry["arm"]
        repeats = grouped[arm]
        if sorted(repeats) != list(range(1, REPEATS_PER_ARM + 1)):
            raise ValueError(
                f"{arm}: expected repeats 1..{REPEATS_PER_ARM}, got {sorted(repeats)}"
            )
        per_repeat = {
            s: [repeats[r][s] for r in range(1, REPEATS_PER_ARM + 1)] for s in STATUSES
        }
        means = {s: sum(per_repeat[s]) / REPEATS_PER_ARM for s in STATUSES}
        expected_correct = entry.get("manual_fields_correct_mean")
        if (
            expected_correct is None
            or abs(means["correct"] - float(expected_correct)) > MEAN_TOLERANCE
        ):
            raise ValueError(
                f"{arm}: correct mean {means['correct']} does not match "
                f"leaderboard manual_fields_correct_mean {expected_correct}"
            )
        arms.append(
            {
                "arm": arm,
                "repeats": REPEATS_PER_ARM,
                "correct_mean": means["correct"],
                "incorrect_mean": means["incorrect"],
                "unknown_mean": means["unknown"],
                "correct_per_repeat": per_repeat["correct"],
                "incorrect_per_repeat": per_repeat["incorrect"],
                "unknown_per_repeat": per_repeat["unknown"],
            }
        )

    if len(arms) != ARMS_TOTAL:
        raise ValueError(f"expected {ARMS_TOTAL} arms, got {len(arms)}")
    return {
        "arms_total": ARMS_TOTAL,
        "repeats_per_arm": REPEATS_PER_ARM,
        "fields_total": FIELDS_TOTAL,
        "dataset": leaderboard.get("dataset", "memroi/memroi-benchmark"),
        "dataset_revision": leaderboard.get("dataset_revision", "v9-season1"),
        "derived_from": "published manual-review sidecars (dataset analysis/)",
        "arms": arms,
    }


def check_snapshot(snapshot, leaderboard=None):
    """Validate a snapshot dict against ``leaderboard.json`` data.

    Raises ``ValueError`` on any mismatch; returns ``None`` when valid.
    """
    if leaderboard is None:
        leaderboard = load_leaderboard()
    if snapshot.get("arms_total") != ARMS_TOTAL:
        raise ValueError("arms_total mismatch")
    if snapshot.get("repeats_per_arm") != REPEATS_PER_ARM:
        raise ValueError("repeats_per_arm mismatch")
    if snapshot.get("fields_total") != FIELDS_TOTAL:
        raise ValueError("fields_total mismatch")

    expected = {a["arm"]: a for a in leaderboard.get("arms", [])}
    arms = snapshot.get("arms")
    if not isinstance(arms, list) or len(arms) != ARMS_TOTAL:
        raise ValueError(f"expected {ARMS_TOTAL} arm entries")
    seen = set()
    for entry in arms:
        arm = entry.get("arm")
        if arm in seen or arm not in expected:
            raise ValueError(f"unexpected or duplicate arm: {arm!r}")
        seen.add(arm)
        per_repeat = {}
        for status in STATUSES:
            values = entry.get(f"{status}_per_repeat")
            if not isinstance(values, list) or len(values) != REPEATS_PER_ARM:
                raise ValueError(
                    f"{arm}: {status}_per_repeat must have {REPEATS_PER_ARM} entries"
                )
            per_repeat[status] = values
        for i in range(REPEATS_PER_ARM):
            total = sum(per_repeat[s][i] for s in STATUSES)
            if total != FIELDS_TOTAL:
                raise ValueError(f"{arm} repeat {i + 1}: counts sum to {total}")
        for status in STATUSES:
            mean = entry.get(f"{status}_mean")
            if (
                mean is None
                or abs(float(mean) - sum(per_repeat[status]) / REPEATS_PER_ARM)
                > MEAN_TOLERANCE
            ):
                raise ValueError(
                    f"{arm}: {status}_mean does not match per-repeat values"
                )
        expected_correct = expected[arm].get("manual_fields_correct_mean")
        if (
            expected_correct is None
            or abs(float(entry["correct_mean"]) - float(expected_correct))
            > MEAN_TOLERANCE
        ):
            raise ValueError(f"{arm}: correct_mean does not match leaderboard")
        mean_sum = (
            entry["correct_mean"] + entry["incorrect_mean"] + entry["unknown_mean"]
        )
        if abs(mean_sum - FIELDS_TOTAL) > MEAN_TOLERANCE:
            raise ValueError(f"{arm}: outcome means sum to {mean_sum}")
    if seen != set(expected):
        raise ValueError("arm set does not match leaderboard")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--source",
        type=Path,
        help="directory holding the manual-review sidecars (recursive)",
    )
    group.add_argument(
        "--check",
        action="store_true",
        help="verify the committed snapshot against leaderboard.json",
    )
    parser.add_argument(
        "--leaderboard",
        type=Path,
        default=None,
        help="leaderboard.json to cross-check (default: Space copy)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="snapshot output path (default: Space data copy)",
    )
    args = parser.parse_args(argv)

    leaderboard = load_leaderboard(args.leaderboard)
    if args.check:
        output = args.output or DEFAULT_OUTPUT
        try:
            with open(output, encoding="utf-8") as handle:
                snapshot = json.load(handle)
            check_snapshot(snapshot, leaderboard)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"FAIL {output}: {exc}", file=sys.stderr)
            return 1
        print(f"ok   {output}")
        return 0

    try:
        snapshot = build_snapshot(args.source, leaderboard)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"FAIL {args.source}: {exc}", file=sys.stderr)
        return 1
    output = args.output or DEFAULT_OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"wrote {output} ({len(snapshot['arms'])} arms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
