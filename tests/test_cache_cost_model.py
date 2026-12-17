"""cost_model_version snapshot in the bundle manifest (milestone 0)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import session_action_baselines as sab  # noqa: E402
from harness.cache_cost_sim import resolve_cache_params, resolve_rates  # noqa: E402


def _manifest(config):
    return sab.build_manifest(
        config=config,
        tasks={},
        rubrics={},
        prompts={},
        catalogs={},
        source_hashes={},
        derived=False,
    )


CONFIG = {
    "arms": ["no_memory"],
    "mode": "live",
    "model": "muse-ember-1.1",
    "base_url": "https://api.meta.ai/v1",
    "input_rate_usd_per_million": 0.07,
    "cached_input_rate_usd_per_million": 0.002,
    "output_rate_usd_per_million": 0.35,
    "prompt_cache": {
        "block_tokens": 64,
        "min_prefix_tokens": 64,
        "report_offset_tokens": 5,
    },
    "api_key": "sk-test-secret-value",
}


def test_manifest_snapshots_cache_params_and_rates():
    manifest = _manifest(CONFIG)
    block = manifest["cost_model_version"]
    assert block["version"] == "cache-sim-v1-b64-m64-o5-bench"
    assert block["prompt_cache"] == {
        "block_tokens": 64,
        "min_prefix_tokens": 64,
        "report_offset_tokens": 5,
    }
    assert block["rates_usd_per_million"] == {
        "input": 0.07,
        "cached_input": 0.002,
        "output": 0.35,
    }
    assert block["retention"] == "unbounded_within_scope"
    # Protocol is untouched: the snapshot is additive manifest data.
    assert manifest["protocol_version"] == 9
    assert sab.ACTION_PROTOCOL_VERSION == 9
    assert sab.AGENT_PROTOCOL_VERSION == 9
    # Rates also land in the resolved provider settings, secrets never do.
    settings = manifest["provider_settings"]
    assert settings["input_rate_usd_per_million"] == 0.07
    assert settings["cached_input_rate_usd_per_million"] == 0.002
    assert settings["output_rate_usd_per_million"] == 0.35
    assert "sk-test-secret-value" not in json.dumps(manifest)


def test_cost_model_version_is_deterministic():
    first = _manifest(CONFIG)["cost_model_version"]
    second = _manifest(CONFIG)["cost_model_version"]
    assert first == second


def test_bare_config_snapshots_fallback_flagged():
    manifest = _manifest({"arms": ["no_memory"], "mode": "offline"})
    block = manifest["cost_model_version"]
    assert block["params_source"] == "fallback"
    params = resolve_cache_params({}, {})
    assert params.source == "fallback" and params.assumed is True
    rates = resolve_rates({}, {})
    assert rates.assumed is True


def test_legacy_manifest_without_snapshot_resolves_from_config():
    legacy = {"provider_settings": {"model": "muse-ember-1.1"}}
    params = resolve_cache_params(legacy, CONFIG)
    assert params.source == "config" and params.assumed is True
    assert params.block_tokens == 64 and params.report_offset_tokens == 5
    rates = resolve_rates(legacy, CONFIG)
    assert rates.assumed is True
    assert rates.input_per_million == 0.07


def test_legacy_manifest_reads_repo_model_config():
    # The shipped configs/provider.json carries the measured cache values
    # (128-token blocks/minimum, 12-token reporting offset measured on
    # cycle1 via the Meta endpoint: every nonzero cached_tokens is
    # exactly 128*k - 12; the OpenRouter route pins that same endpoint).
    legacy = {"provider_settings": {"model": "muse-ember-1.1"}}
    params = resolve_cache_params(legacy)
    assert params.block_tokens == 128
    assert params.min_prefix_tokens == 128
    assert params.report_offset_tokens == 12
    assert params.assumed is True
    assert params.version_string() == "cache-sim-v1-b128-m128-o12-bench"


def test_snapshot_wins_over_config():
    manifest = _manifest(CONFIG)
    other = {
        "prompt_cache": {"block_tokens": 16, "min_prefix_tokens": 16},
        "input_rate_usd_per_million": 9.9,
    }
    params = resolve_cache_params(manifest, other)
    assert params.source == "bundle_snapshot" and params.assumed is False
    assert params.block_tokens == 64
    rates = resolve_rates(manifest, other)
    assert rates.source == "bundle_snapshot" and rates.assumed is False
    assert rates.input_per_million == 0.07


def test_fallback_snapshot_stays_assumed_when_reread():
    # A snapshot frozen from the fallback (bare config: no prompt_cache
    # section, no rates) must not launder into authoritative values
    # when a later reader resolves it against a real config.
    manifest = _manifest({"arms": ["no_memory"], "mode": "offline"})
    block = manifest["cost_model_version"]
    assert block["params_source"] == "fallback"
    assert block["rates_source"] == "fallback"
    params = resolve_cache_params(manifest, CONFIG)
    assert params.source == "bundle_snapshot"
    assert params.assumed is True
    # Offset is whatever the snapshot froze (0 for the fallback), never
    # silently re-derived from the reader's config.
    assert params.report_offset_tokens == block["prompt_cache"]["report_offset_tokens"]
    rates = resolve_rates(manifest, CONFIG)
    assert rates.assumed is True


def test_new_manifest_key_passes_bundle_verifier(tmp_path):
    manifest = _manifest(CONFIG)
    bundle = sab.write_bundle(
        tmp_path / "bundle",
        manifest=manifest,
        metrics={
            "probes_total": 0,
            "arm": "no_memory",
            "termination_reasons": [],
        },
        probes=[],
        calls=[{"task_id": "P1"}],
    )
    verification = sab.verify_action_bundle(bundle)
    assert verification["ok"], verification["errors"]
