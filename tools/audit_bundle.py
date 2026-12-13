#!/usr/bin/env python3
"""Check that a recorded bundle's score follows from its own evidence.

``harness.verify_action_bundle`` checks layout only. This tool replays
every probe's step decisions through the deterministic simulator,
re-scores them against the published rubric (re-applying stored judge
verdicts where present) and recomputes the score-bearing evaluations
and metrics (see ``harness/bundle_audit.py`` for exactly which keys are
re-derived; ``costs.cost_usd`` is not one of them). It exits 0 only when
the probe set, evaluations and re-derived metrics all match, and never
calls a provider. This is consistency with the bundle's own evidence, not
provenance: a bundle rewritten consistently in every file passes.
``--verify-digest`` adds the external anchor: each bundle's files are
compared with its published SHA-256 entry in the digest registry
(``docs/bundle-digests.json`` by default); a mismatch fails the bundle,
while a missing entry is only a ``warn:`` line (exit code unchanged),
so bundles from other hands neither fail silently nor pass silently.
A bundle
whose memory calls hit a warm provider cache,
whose probes a memory, provider or budget stop broke, or whose metrics are
legacy (no ``termination_reasons`` from protocol v4, or no ``fields_total``
while empty traces leave fields out) gets a ``warn:`` line under its result
(cost, comparability or legacy metrics, not score: exit code unchanged).

Usage::

    python tools/audit_bundle.py runs/<name>/<arm> [--data-dir data/memory-lifecycle-2026-11-22]

Several bundle directories may be given; a directory holding arm
subdirectories (each with a ``manifest.json``) is expanded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.bundle_audit import rescore_action_bundle  # noqa: E402
from harness.bundle_digest import load_registry, verify_bundle  # noqa: E402

DEFAULT_DATA_DIR = ROOT / "data" / "memory-lifecycle-2026-11-22"
DEFAULT_DIGEST_REGISTRY = ROOT / "docs" / "bundle-digests.json"


def _warnings(result: dict[str, Any]) -> list[str]:
    return [
        *(result.get("cost_warnings") or []),
        *(result.get("broken_probe_warnings") or []),
        *(result.get("legacy_warnings") or []),
        *(result.get("digest_warnings") or []),
    ]


def _digest_outcome(
    bundle: Path, registry: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """(errors, warnings) of the published-digest check for one bundle."""

    result = verify_bundle(bundle, registry)
    if result["status"] == "ok":
        return [], []
    if result["status"] == "no_entry":
        return [], [
            f"no digest entry for {bundle} in the digest registry (not verified)"
        ]
    if result["status"] == "mismatch":
        differing = ", ".join(result["differing_files"]) or "integral digest"
        return [
            f"digest mismatch for {bundle}: {differing} "
            "differ(s) from the published registry entry"
        ], []
    return [f"digest check failed for {bundle}: {result['error']}"], []


def _bundles(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        if (path / "manifest.json").is_file():
            found.append(path)
            continue
        children = sorted(p for p in path.iterdir() if (p / "manifest.json").is_file())
        if not children:
            raise SystemExit(f"{path}: no manifest.json here or in subdirectories")
        found.extend(children)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--sessions", type=Path)
    parser.add_argument("--rubric", type=Path)
    parser.add_argument("--json", action="store_true", help="print JSON results")
    parser.add_argument(
        "--verify-digest",
        action="store_true",
        help="also compare each bundle with its published registry digest: "
        "mismatch FAILs, a missing entry only warns",
    )
    parser.add_argument(
        "--digest-registry",
        type=Path,
        default=DEFAULT_DIGEST_REGISTRY,
        help=f"digest registry path (default {DEFAULT_DIGEST_REGISTRY})",
    )
    args = parser.parse_args(argv)
    corpus = args.corpus or args.data_dir / "corpus.json"
    sessions = args.sessions or args.data_dir / "sessions.json"
    rubric = args.rubric or args.data_dir / "rubric.json"
    digest_registry = None
    if args.verify_digest:
        try:
            digest_registry = load_registry(args.digest_registry)
        except ValueError as exc:
            print(f"FAIL digest registry: {exc}")
            return 1
    results = {}
    for bundle in _bundles(args.bundles):
        result = rescore_action_bundle(
            bundle, corpus=corpus, sessions=sessions, rubric=rubric
        )
        if digest_registry is not None:
            digest_errors, digest_warnings = _digest_outcome(bundle, digest_registry)
            result["errors"] = list(result.get("errors") or []) + digest_errors
            result["digest_warnings"] = digest_warnings
            if digest_errors:
                result["ok"] = False
        results[str(bundle)] = result
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for bundle, result in results.items():
            if result["ok"]:
                print(
                    f"ok   {bundle}: {result['probes_passed']}/{result['probes_total']}"
                    f" probes, {result['fields_correct']} fields correct"
                )
                for warning in _warnings(result):
                    print(f"     warn: {warning}")
            else:
                print(f"FAIL {bundle}")
                for error in result["errors"]:
                    print(f"     {error}")
                for warning in _warnings(result):
                    print(f"     warn: {warning}")
    return 0 if all(item["ok"] for item in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
