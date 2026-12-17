"""Offline runner test for the honcho arm.

Drives the canonical runner on the mini config with the real
``HonchoBackend`` over a fake plugin hook runner and a fake server
(no Docker, no node, no network): the bundle must be written and
verify, the manifest must carry the honcho block with its pins and
deviations, and the memory cost must come from the metered route.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import honcho_backend as hb  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from tests.fake_honcho_api import ObservedFakeServer  # noqa: E402
from tests.honcho_fakes import FakePluginHooks, resolved_for_tests  # noqa: E402
from tests.test_cognee_runner import MINI_CONFIG, _trim_offline  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402


class FakeRunServer(ObservedFakeServer):
    def __init__(self, resolved, **kwargs) -> None:
        super().__init__()
        self.image_digest = resolved.image_digest
        self.kwargs = kwargs
        self.run_token = kwargs.get("run_token", "tok")
        self.started_families: list[str] = []
        self.closed = False

    def start(self) -> None:
        return None

    def start_family(self, scenario_id: str) -> str:
        self.started_families.append(str(scenario_id))
        return hb.honcho_workspace_name(self.run_token, str(scenario_id))

    @property
    def families(self) -> list[str]:
        return sorted(self.started_families)

    def health(self) -> bool:
        return True

    def close(self) -> None:
        self.closed = True


def _offline_honcho_config(tmp_path: Path, hooks: FakePluginHooks) -> dict:
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config.pop("_honcho_config", None)
    config["out_dir"] = str(tmp_path / "out")
    config["arms"] = ["honcho"]
    resolved = resolved_for_tests(tmp_path)
    config["_honcho_config"] = resolved
    config["_honcho_server_factory"] = lambda resolved, **kw: FakeRunServer(resolved, **kw)
    def backend_factory(resolved, **kw):
        backend = hb.HonchoBackend(
            resolved, hook_runner=hooks, sleep_fn=lambda _s: None, **kw
        )
        # The server stores what the plugin queued (one message per entry).
        kw["server"].messages_by_workspace[backend.workspace] = lambda: (
            backend._queue_lines(backend._seed_home, backend._seed_session_id())[0]
        )
        return backend

    config["_honcho_backend_factory"] = backend_factory
    config["honcho_file_sha256"] = "a" * 64
    config["honcho_config_digest"] = "sha256:" + "b" * 64
    config["honcho_plugin_sha256"] = "sha256:" + "c" * 64
    config["honcho_image_digest"] = resolved.image_digest
    shipped = runner.load_config(ROOT / "configs" / "scenarios" / "all-honcho.json")
    config["honcho"] = dict(shipped["honcho"])
    runner.validate_config(config)
    return config


def test_runner_offline_full_run_with_real_backend_and_fake_hooks(tmp_path):
    hooks = FakePluginHooks()
    config = _offline_honcho_config(tmp_path, hooks)

    families = runner._honcho_families(runner.build_jobs(config)[0])
    expected = runner._honcho_expected_captures(config, families)
    assert expected > 0

    runner.run(config)
    bundle_dir = tmp_path / "out" / config["name"] / "honcho"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["honcho_file_sha256"] == "a" * 64
    block = manifest["honcho"]
    assert block["render_deviation"] == hb.HONCHO_RENDER_DEVIATION
    assert block["probe_read_path"] == "plugin_hook_fork_recall_plus_honcho_tools"
    assert block["agent_tools"]["tools"] == [
        "honcho_search",
        "honcho_get_peer_context",
        "honcho_chat",
    ]
    assert (
        "mirroring the official Honcho MCP schemas contemporary with"
        in block["agent_tools"]["source"]
    )
    assert "codex-honcho@0.1.1" in block["agent_tools"]["source"]
    assert "local Honcho v3.8.0 API" in block["agent_tools"]["source"]
    for contract in manifest["output_contracts_by_probe"].values():
        names = [t["function"]["name"] for t in contract["tools"]]
        assert names[-1] == "finish"
        assert {"honcho_search", "honcho_get_peer_context", "honcho_chat"} <= set(names)
    assert block["continuous"]["expected_captures"] == expected
    assert block["continuous"]["scope"] == "honcho-workspace:{scenario_id}"
    assert block["metering"]["status"] == "metered_proxy"
    assert block["metering"]["memory_reasoning_effort"] == config.get(
        "memory_reasoning_effort"
    )
    assert block["plugin"]["version"] == "0.1.1"
    assert block["deviations"] == list(hb.HONCHO_DEVIATIONS)
    assert any("self-hosted" in item for item in block["deviations"])

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "metered_proxy"
    assert extraction["captures"] == expected
    assert extraction["metering_complete"] is True
    assert extraction["extraction_calls"] > 0
    assert extraction["mcp_tool_calls"] == 0
    assert extraction["llm_4xx"] == 0
    assert extraction["llm_4xx_silent"] == 0
    assert extraction["embedding_4xx"] == 0
    assert extraction["extraction_length_truncated"] == 0
    assert extraction["deriver_failed_items"] == 0
    assert extraction["explicit_conclusions"] > 0
    assert extraction["families_without_conclusions"] == 0
    assert extraction["conclusion_warning"] is None
    assert extraction["embedding_wait_timeouts"] == 0
    assert extraction["embedding_wait_read_errors"] == 0
    assert extraction["embedding_wait_s"] >= 0
    assert extraction["messages_expected"] > 0
    assert extraction["messages_on_server"] == extraction["messages_expected"]
    assert extraction["duplicate_messages"] == 0
    assert extraction["dream_requests"] >= 0
    assert extraction["dreams_confirmed"] == 0
    assert extraction["dreams_auto"] == 0
    assert extraction["dreams_failed"] == 0
    assert extraction["dreams_interrupted"] == 0
    assert extraction["dreams_unfinished"] == 0
    assert extraction["embedding_sync_failed"] == 0
    assert extraction["torn_queue_lines"] == 0
    assert extraction["db_read_retries"] == 0
    assert extraction["conclusion_read_errors"] == 0
    assert extraction["hooks_over_vendor_timeout"] == 0

    # Every probe read went through a recall-only fork home.
    fork_verbs = {
        c["verb"] for c in hooks.calls if "home_fork_" in c["env"]["HONCHO_CONFIG_DIR"]
    }
    assert fork_verbs == {"recall", "prompt"}


def test_runner_reports_provider_4xx_per_arm_and_fails_only_covering_families(tmp_path):
    hooks = FakePluginHooks()
    config = _offline_honcho_config(tmp_path, hooks)

    def server_factory(resolved, **kw):
        server = FakeRunServer(resolved, **kw)
        # Stamped before any family's window opened: counted for the arm,
        # attributed to no family, so the families still pass even though the
        # 400 is the silent kind.
        server.llm_rejections = [(1.0, 400, True)]
        server.embedding_rejections = 2
        return server

    config["_honcho_server_factory"] = server_factory
    runner.run(config)
    bundle_dir = tmp_path / "out" / config["name"] / "honcho"
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["llm_4xx"] == 1
    assert extraction["llm_4xx_silent"] == 1
    assert extraction["embedding_4xx"] == 2
    assert extraction["deriver_failed_items"] == 0


def test_make_honcho_server_forwards_workers_as_deriver_workers(tmp_path):
    hooks = FakePluginHooks()
    config = _offline_honcho_config(tmp_path, hooks)
    config.pop("_honcho_server_factory", None)
    config["workers"] = 12
    server = runner._make_honcho_server(config, run_token="tok12", workdir=tmp_path / "srv")
    assert server.deriver_workers == 12
