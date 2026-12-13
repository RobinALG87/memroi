#!/usr/bin/env python3
"""Replay the cache-cost simulation over recorded bundles, offline.

Usage::

    python tools/cache_cost_replay.py <bundle-or-run-dir> [...] [--output FILE]
    python tools/cache_cost_replay.py <bundle-or-run-dir> [...] --table

Each argument may be one bundle directory (``calls.jsonl`` +
``manifest.json``) or a run directory holding arm bundles anywhere
below it. Prints the per-arm rows as JSON (the fixture format of
``tests/fixtures/cache_sim_cycle1_expected.json``), or a compact table
with ``--table``. Nothing is read from the provider and no bodies are
stored: the simulation re-derives canonical text in memory only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.cache_cost_sim import simulate_agent_bundle  # noqa: E402


def find_bundles(path: Path) -> list[Path]:
    if (path / "calls.jsonl").is_file() and (path / "manifest.json").is_file():
        return [path]
    return sorted(
        parent
        for parent in (
            calls.parent
            for calls in path.rglob("calls.jsonl")
            if (calls.parent / "manifest.json").is_file()
        )
    )


def replay_bundle(bundle: Path) -> dict[str, Any]:
    result = simulate_agent_bundle(bundle)
    return {
        "arm": result["arm"],
        "bundle": str(bundle),
        "model": result.get("model"),
        "cost_model_version": result["cost_model_version"],
        "assumed_params": result["assumed_params"],
        "params_source": result["params_source"],
        "calls_scored": result["calls_scored"],
        "calls_skipped_no_usage": result["calls_skipped_no_usage"],
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
        "actual_cached_tokens": result["actual_cached_tokens"],
        "actual_cached_frac": result["actual_cached_frac"],
        "sim_matched_tokens": round(result["sim_matched_tokens"]),
        "sim_matched_frac": result["sim_matched_frac"],
        "simulated_usd": round(result["simulated_usd"], 6),
        "no_cache_usd": round(result["no_cache_usd"], 6),
        "actual_usd": round(result["actual_usd"], 6),
    }


def replay_paths(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        for bundle in find_bundles(path):
            rows.append(replay_bundle(bundle))
    return rows


def render_table(rows: list[dict[str, Any]]) -> str:
    header = (
        f"{'arm':<14}{'prompt':>10}{'cached%':>9}{'sim%':>8}"
        f"{'sim $':>11}{'no-cache $':>12}{'actual $':>11}"
    )
    lines = [header]
    for row in rows:
        lines.append(
            f"{row['arm']:<14}"
            f"{row['prompt_tokens']:>10,}"
            f"{row['actual_cached_frac']:>9.1%}"
            f"{row['sim_matched_frac']:>8.1%}"
            f"{row['simulated_usd']:>11.6f}"
            f"{row['no_cache_usd']:>12.6f}"
            f"{row['actual_usd']:>11.6f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, help="write JSON rows to this file")
    parser.add_argument(
        "--table", action="store_true", help="print a table instead of JSON"
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    rows = replay_paths(args.paths)
    elapsed = time.perf_counter() - started
    if args.output is not None:
        args.output.write_text(
            json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    if args.table:
        print(render_table(rows))
        print(f"# {len(rows)} arms in {elapsed:.1f}s", file=sys.stderr)
    else:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        print(f"# {len(rows)} arms in {elapsed:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
