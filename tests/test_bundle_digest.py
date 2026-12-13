"""Bundle digests: determinism, publish/verify, and the audit flag.

The registry (``docs/bundle-digests.json``) is the external anchor the
consistency audit lacks: a bundle rewritten consistently in every file
passes rescoring, but its files no longer match the published SHA-256
entries. The audit's ``--verify-digest`` fails such a bundle, while a
bundle with no entry only warns.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.bundle_digest import (  # noqa: E402
    DigestConflictError,
    add_entries,
    bundle_digest,
    bundle_entry,
    find_entry,
    load_registry,
    save_registry,
    verify_bundle,
)
from tools import audit_bundle, bundle_digest as digest_cli  # noqa: E402


def _bundle(tmp_path: Path, stem: str = "bundle") -> Path:
    bundle = tmp_path / stem
    bundle.mkdir(parents=True)
    (bundle / "manifest.json").write_text(
        json.dumps({"protocol_version": 7, "arm": "ignored"}) + "\n",
        encoding="utf-8",
    )
    (bundle / "metrics.json").write_text(
        json.dumps({"arm": "some_arm"}) + "\n", encoding="utf-8"
    )
    (bundle / "probes.jsonl").write_text('{"probe_id": "P1"}\n', encoding="utf-8")
    (bundle / "calls.jsonl").write_text('{"task_id": "P1"}\n', encoding="utf-8")
    return bundle


def test_digest_is_stable_and_order_independent(tmp_path):
    bundle = _bundle(tmp_path)
    first = bundle_digest(bundle)
    assert bundle_digest(bundle) == first
    # Independent recomputation of the canonical integral form.
    lines = "".join(
        f"{name} {first['files'][name]}\n" for name in sorted(first["files"])
    )
    assert first["digest"] == hashlib.sha256(lines.encode("utf-8")).hexdigest()
    for name, hex_digest in first["files"].items():
        assert hex_digest == hashlib.sha256((bundle / name).read_bytes()).hexdigest()


def test_one_byte_change_changes_digest(tmp_path):
    bundle = _bundle(tmp_path)
    before = bundle_digest(bundle)
    with (bundle / "probes.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(" ")
    assert bundle_digest(bundle)["digest"] != before["digest"]


def test_missing_file_is_an_error_not_a_partial_digest(tmp_path):
    bundle = _bundle(tmp_path)
    (bundle / "calls.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="calls.jsonl"):
        bundle_digest(bundle)


def test_entry_carries_arm_and_protocol(tmp_path):
    entry = bundle_entry(_bundle(tmp_path), bundle_id="out/run/some_arm")
    assert entry["bundle"] == "out/run/some_arm"
    assert entry["arm"] == "some_arm"
    assert entry["protocol_version"] == 7
    assert set(entry["files"]) == {
        "manifest.json",
        "metrics.json",
        "probes.jsonl",
        "calls.jsonl",
    }


def test_find_entry_matches_relative_id_from_absolute_path(tmp_path):
    bundle = _bundle(tmp_path)
    relative_id = f"{bundle.parent.name}/{bundle.name}"
    registry = {
        "version": 1,
        "bundles": [bundle_entry(bundle, bundle_id=relative_id)],
    }
    assert find_entry(registry, bundle)["bundle"] == relative_id
    assert find_entry(registry, tmp_path / "elsewhere") is None


def test_publish_without_replace_refuses_changed_digest(tmp_path):
    bundle = _bundle(tmp_path)
    bundle_id = str(bundle)
    registry = load_registry(tmp_path / "registry.json")
    add_entries(registry, [bundle_entry(bundle, bundle_id=bundle_id)])
    # Identical re-publish is a no-op, not a conflict.
    add_entries(registry, [bundle_entry(bundle, bundle_id=bundle_id)])
    assert len(registry["bundles"]) == 1
    with (bundle / "metrics.json").open("a", encoding="utf-8") as handle:
        handle.write(" ")
    with pytest.raises(DigestConflictError):
        add_entries(registry, [bundle_entry(bundle, bundle_id=bundle_id)])
    add_entries(registry, [bundle_entry(bundle, bundle_id=bundle_id)], replace=True)
    assert verify_bundle(bundle, registry)["status"] == "ok"


def test_cli_publish_verify_roundtrip_and_tamper_detection(tmp_path, capsys):
    bundle = _bundle(tmp_path)
    registry = tmp_path / "digests.json"
    assert digest_cli.main(["publish", str(bundle), "--registry", str(registry)]) == 0
    assert digest_cli.main(["verify", str(bundle), "--registry", str(registry)]) == 0
    assert "ok" in capsys.readouterr().out

    with (bundle / "calls.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(" ")
    assert digest_cli.main(["verify", str(bundle), "--registry", str(registry)]) == 1
    out = capsys.readouterr().out
    assert "mismatch" in out and "calls.jsonl" in out
    # Re-publish of the changed bundle is refused without --replace.
    assert digest_cli.main(["publish", str(bundle), "--registry", str(registry)]) == 1
    assert "refusing to overwrite" in capsys.readouterr().err


def test_verify_without_entry_is_no_entry_not_ok(tmp_path):
    bundle = _bundle(tmp_path)
    result = verify_bundle(bundle, {"version": 1, "bundles": []})
    assert result["status"] == "no_entry"
    assert (
        digest_cli.main(
            ["verify", str(bundle), "--registry", str(tmp_path / "absent.json")]
        )
        == 1
    )


def _real_bundle(tmp_path: Path) -> Path:
    from tests.test_bundle_audit import _run

    return _run(tmp_path, ["no_memory"]) / "no_memory"


def _audit(bundle: Path, registry: Path, *extra: str) -> int:
    data = ROOT / "examples" / "mini-15-rounds"
    return audit_bundle.main(
        [
            str(bundle),
            "--data-dir",
            str(data),
            "--digest-registry",
            str(registry),
            *extra,
        ]
    )


def test_audit_verify_digest_ok_mismatch_and_no_entry(tmp_path, capsys):
    bundle = _real_bundle(tmp_path)
    registry = tmp_path / "digests.json"
    save_registry(registry, {"version": 1, "bundles": [bundle_entry(bundle)]})

    # Matching entry: audit passes as before.
    assert _audit(bundle, registry, "--verify-digest") == 0
    out = capsys.readouterr().out
    assert "no digest entry" not in out and "digest mismatch" not in out

    # One trailing byte in metrics.json: rescoring still passes (same
    # JSON), but the published digest no longer matches -> FAIL.
    with (bundle / "metrics.json").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert _audit(bundle, registry, "--verify-digest") == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "digest mismatch" in out

    # Without the flag the same bundle audits exactly as before.
    assert _audit(bundle, registry) == 0
    capsys.readouterr()

    # No entry: warn only, exit code untouched.
    empty = tmp_path / "empty.json"
    save_registry(empty, {"version": 1, "bundles": []})
    assert _audit(bundle, empty, "--verify-digest") == 0
    out = capsys.readouterr().out
    assert "warn:" in out and "no digest entry" in out


def test_audit_outcome_helper_distinguishes_cases(tmp_path):
    bundle = _bundle(tmp_path)
    registry = {"version": 1, "bundles": [bundle_entry(bundle)]}
    assert audit_bundle._digest_outcome(bundle, registry) == ([], [])
    errors, warnings = audit_bundle._digest_outcome(
        bundle, {"version": 1, "bundles": []}
    )
    assert errors == [] and "no digest entry" in warnings[0]
    with (bundle / "manifest.json").open("a", encoding="utf-8") as handle:
        handle.write(" ")
    errors, warnings = audit_bundle._digest_outcome(bundle, registry)
    assert warnings == [] and "mismatch" in errors[0]
