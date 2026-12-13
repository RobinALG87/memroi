"""SHA-256 digests of recorded arm bundles, published in a registry.

The bundle audit checks that a bundle's score follows from its own
evidence; it cannot tell a bundle rewritten consistently in every file
from the original. This module is the external anchor for that gap: a
registry (``docs/bundle-digests.json``, committed to the repository)
records, per bundle, the SHA-256 of each of the four bundle files'
raw bytes plus one integral digest over them. A registry committed to
git cannot be rewritten quietly after the fact, so a quietly replaced
bundle no longer matches its published digest.

Honest frame: a digest proves the files are unchanged *since the
digest was published*, not since the run. The cycle1 baseline entries
were computed post-hoc from the on-disk bundles. Proxy ledgers are
outside v1 scope: they live outside the arm bundle (and the shared
``provider_proxy`` ledger is not attributable to one arm).

Canonical form: the four files of ``BUNDLE_FILES`` (``manifest.json``,
``metrics.json``, ``probes.jsonl``, ``calls.jsonl``), raw bytes as
written on disk - timestamps and absolute paths inside the manifest
are frozen evidence, so detect-change, not reproduce, is the point.
The integral digest is SHA-256 over the lines ``<file> <hex>`` sorted
by file name, each line newline-terminated (the ``sha256sum`` shape).
"""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from harness.session_action_baselines import BUNDLE_FILES, digest_file

REGISTRY_VERSION = 1


class DigestConflictError(ValueError):
    """A publish would overwrite an existing registry entry."""


def registry_note(today: datetime.date | None = None) -> str:
    day = (today or datetime.date.today()).isoformat()
    return (
        f"SHA-256 digests of arm bundles (raw bytes of manifest.json, "
        f"metrics.json, probes.jsonl, calls.jsonl, plus an integral digest "
        f"over the sorted '<file> <hex>' lines). Baseline entries computed "
        f"post-hoc {day} from the on-disk cycle1 bundles: a digest proves "
        f"the files unchanged since publication, not since the run. Proxy "
        f"ledgers are outside v1 scope. Verify with "
        f"'python3 tools/bundle_digest.py verify <bundle>' or "
        f"'python3 tools/audit_bundle.py --verify-digest <bundle>'."
    )


def empty_registry() -> dict[str, Any]:
    return {"version": REGISTRY_VERSION, "note": registry_note(), "bundles": []}


def bundle_digest(bundle_dir: str | Path) -> dict[str, Any]:
    """Per-file SHA-256 hex digests and the integral digest of a bundle.

    Raises ``FileNotFoundError`` listing the missing files: an
    incomplete bundle has no digest, never a partial one.
    """

    root = Path(bundle_dir)
    missing = [name for name in BUNDLE_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{root}: missing bundle file(s): {', '.join(missing)}")
    files = {name: digest_file(root / name) for name in BUNDLE_FILES}
    lines = "".join(f"{name} {files[name]}\n" for name in sorted(files))
    return {
        "files": files,
        "digest": hashlib.sha256(lines.encode("utf-8")).hexdigest(),
    }


def _json_field(path: Path, field: str) -> Any:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value.get(field) if isinstance(value, Mapping) else None


def bundle_entry(
    bundle_dir: str | Path, bundle_id: str | Path | None = None
) -> dict[str, Any]:
    """One registry entry: identity, arm, protocol and the digests."""

    root = Path(bundle_dir)
    computed = bundle_digest(root)
    arm = _json_field(root / "metrics.json", "arm") or root.name
    protocol = _json_field(root / "manifest.json", "protocol_version")
    return {
        "bundle": str(bundle_id if bundle_id is not None else bundle_dir),
        "arm": str(arm),
        "protocol_version": protocol
        if isinstance(protocol, int) and not isinstance(protocol, bool)
        else None,
        "files": computed["files"],
        "digest": computed["digest"],
    }


def load_registry(path: str | Path) -> dict[str, Any]:
    """Read a registry; a missing file reads as an empty registry."""

    target = Path(path)
    if not target.is_file():
        return empty_registry()
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("bundles"), list):
        raise ValueError(f"{target}: not a bundle-digest registry")
    data.setdefault("version", REGISTRY_VERSION)
    return data


def save_registry(path: str | Path, registry: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def add_entries(
    registry: dict[str, Any], entries: list[dict[str, Any]], *, replace: bool = False
) -> dict[str, Any]:
    """Append entries to a registry (in place), refusing quiet rewrites.

    Re-publishing an identical digest is a no-op. A different digest
    for an existing bundle id raises ``DigestConflictError`` unless
    ``replace`` is set: the registry is append-only by contract.
    """

    bundles: list[dict[str, Any]] = registry.setdefault("bundles", [])
    by_id = {str(entry.get("bundle")): entry for entry in bundles}
    for entry in entries:
        bundle_id = str(entry["bundle"])
        existing = by_id.get(bundle_id)
        if existing is None:
            bundles.append(entry)
            by_id[bundle_id] = entry
        elif existing.get("digest") == entry.get("digest") and existing.get(
            "files"
        ) == entry.get("files"):
            continue
        elif not replace:
            raise DigestConflictError(
                f"{bundle_id}: registry already holds digest "
                f"{existing.get('digest')}; refusing to overwrite "
                f"(publish with --replace to supersede it deliberately)"
            )
        else:
            existing.update(entry)
    return registry


def _parts(value: str | Path) -> tuple[str, ...]:
    parts = Path(value).parts
    return tuple(part for part in parts if part not in ("", ".", "/"))


def find_entry(
    registry: Mapping[str, Any], bundle_dir: str | Path
) -> dict[str, Any] | None:
    """The registry entry for a bundle path, or ``None``.

    Entry ids are relative identifiers (``<out>/<run>/<arm>``); a query
    path matches an entry when the entry's path parts are a suffix of
    the query's resolved (or as-given) parts. The longest (most
    specific) match wins, so the same bundle found through an absolute
    path, a relative path, or from inside the runs root all resolve to
    its entry.
    """

    candidates = [_parts(bundle_dir)]
    try:
        candidates.append(_parts(Path(bundle_dir).expanduser().resolve()))
    except OSError:
        pass
    matches: list[tuple[int, str, dict[str, Any]]] = []
    for entry in registry.get("bundles") or ():
        if not isinstance(entry, Mapping):
            continue
        entry_id = str(entry.get("bundle") or "")
        entry_parts = _parts(entry_id)
        if not entry_parts:
            continue
        for candidate in candidates:
            if len(entry_parts) <= len(candidate) and (
                candidate[-len(entry_parts) :] == entry_parts
            ):
                matches.append((len(entry_parts), entry_id, dict(entry)))
                break
    if not matches:
        return None
    matches.sort(key=lambda item: (-item[0], item[1]))
    return matches[0][2]


def verify_bundle(
    bundle_dir: str | Path, registry: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare a bundle on disk against its registry entry.

    ``status`` is ``ok`` (entry exists and matches), ``mismatch``
    (entry exists, files differ), ``no_entry`` (nothing published for
    this bundle) or ``error`` (the bundle itself is incomplete).
    """

    root = Path(bundle_dir)
    result: dict[str, Any] = {
        "bundle": str(bundle_dir),
        "status": "error",
        "error": None,
        "entry": None,
        "computed": None,
        "differing_files": [],
    }
    try:
        computed = bundle_digest(root)
    except FileNotFoundError as exc:
        result["error"] = str(exc)
        return result
    result["computed"] = computed
    entry = find_entry(registry, root)
    if entry is None:
        result["status"] = "no_entry"
        return result
    result["entry"] = entry
    entry_files = entry.get("files") if isinstance(entry.get("files"), Mapping) else {}
    differing = sorted(
        name
        for name in BUNDLE_FILES
        if entry_files.get(name) != computed["files"].get(name)
    )
    result["differing_files"] = differing
    if differing or entry.get("digest") != computed["digest"]:
        result["status"] = "mismatch"
    else:
        result["status"] = "ok"
    return result
