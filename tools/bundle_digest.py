#!/usr/bin/env python3
"""Publish and verify arm-bundle SHA-256 digests in the registry.

``publish`` records the per-file digests (and the integral digest) of
each bundle into ``docs/bundle-digests.json`` by default. The registry
is append-only: publishing a different digest for a bundle that
already has an entry is refused unless ``--replace`` is given.
``verify`` recomputes the digests of bundles on disk and compares them
with the registry: exit code 1 on any mismatch, missing bundle file,
or bundle with no entry (a standalone verify that cannot find its
entry has not verified anything). The bundle audit's
``--verify-digest`` flag is the gentler form: mismatch fails the
bundle, a missing entry is only a ``warn:`` line there.

A digest proves the files unchanged since publication, not since the
run; baseline entries computed post-hoc say so in the registry note.

Usage::

    python3 tools/bundle_digest.py publish runs/<name>/<arm> [...]
    python3 tools/bundle_digest.py verify runs/<name>/<arm> [...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.bundle_digest import (  # noqa: E402
    DigestConflictError,
    add_entries,
    bundle_entry,
    load_registry,
    save_registry,
    verify_bundle,
)

DEFAULT_REGISTRY = ROOT / "docs" / "bundle-digests.json"


def _publish(args: argparse.Namespace) -> int:
    registry_path = Path(args.registry)
    try:
        registry = load_registry(registry_path)
        entries = [
            bundle_entry(bundle, bundle_id=str(bundle)) for bundle in args.bundles
        ]
        add_entries(registry, entries, replace=args.replace)
    except (DigestConflictError, FileNotFoundError, ValueError) as exc:
        print(f"publish failed: {exc}", file=sys.stderr)
        return 1
    save_registry(registry_path, registry)
    for entry in entries:
        print(f"published {entry['bundle']} digest={entry['digest']}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    registry_path = Path(args.registry)
    try:
        registry = load_registry(registry_path)
    except ValueError as exc:
        print(f"verify failed: {exc}", file=sys.stderr)
        return 1
    ok = True
    for bundle in args.bundles:
        result = verify_bundle(bundle, registry)
        if result["status"] == "ok":
            print(f"ok       {bundle} digest={result['computed']['digest']}")
        elif result["status"] == "mismatch":
            ok = False
            differing = ", ".join(result["differing_files"]) or "integral digest"
            print(f"FAIL     {bundle}: digest mismatch ({differing})")
        elif result["status"] == "no_entry":
            ok = False
            print(f"NOENTRY  {bundle}: no digest entry in {registry_path}")
        else:
            ok = False
            print(f"FAIL     {bundle}: {result['error']}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("publish", "record bundle digests in the registry"),
        ("verify", "check bundles on disk against the registry"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("bundles", type=Path, nargs="+")
        command.add_argument(
            "--registry",
            type=Path,
            default=DEFAULT_REGISTRY,
            help=f"registry path (default {DEFAULT_REGISTRY})",
        )
    publish = sub.choices["publish"]
    publish.add_argument(
        "--replace",
        action="store_true",
        help="supersede an existing entry whose digest differs",
    )
    args = parser.parse_args(argv)
    if args.command == "publish":
        return _publish(args)
    return _verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
