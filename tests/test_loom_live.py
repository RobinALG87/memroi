"""Env-gated live integration for the loom arm (plan phase A smoke).

Skipped unless ``MEMROI_LOOM_LIVE=1`` and the pinned docker images +
plugin checkout are present locally. Runs one real family against the
real pinned 1.4.2 stack through the direct backend (the runner's
>=1.5.0 live gate does not apply here by construction): two synthetic
rounds through the pinned plugin hooks -> extraction barrier ->
SessionStart primer surfaces the seeded marker -> readonly MCP lists
only readOnlyHint tools (no write tools) and searches the marker.
Never part of the default offline suite.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("MEMROI_LOOM_LIVE") != "1",
        reason="live loom integration requires MEMROI_LOOM_LIVE=1",
    ),
    pytest.mark.live_loom,
]


def _image_present(ref: str) -> bool:
    try:
        completed = subprocess.run(
            ["docker", "image", "inspect", ref],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def _container_left(run_token: str) -> bool:
    try:
        completed = subprocess.run(
            ["docker", "ps", "-a", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return any(run_token in line for line in completed.stdout.splitlines())


def test_live_loom_family_seed_barrier_primer_and_mcp(tmp_path: Path):
    from harness.config_env import expand_config_env
    from harness.loom_backend import validate_loom_config, verify_plugin_pins
    from harness.loom_server import LoomServer
    from harness.session_action_providers import BudgetGuard

    raw = json.loads((ROOT / "configs" / "loom.json").read_text(encoding="utf-8"))
    provider_raw = json.loads(
        (ROOT / "configs" / "provider.json").read_text(encoding="utf-8")
    )
    expanded = expand_config_env(provider_raw)
    if not os.environ.get("MODEL_API_KEY") and expanded.get("provider_token_file"):
        raw["llm"]["api_key_token_file"] = str(expanded["provider_token_file"])
    resolved = validate_loom_config(
        raw,
        run_base_url=str(expanded.get("base_url") or "") or None,
        run_model=str(expanded.get("model") or "") or None,
    )
    # Secrets must be resolvable before any container starts (skip, not fail).
    from harness.loom_backend import resolve_secret

    try:
        resolve_secret(resolved.llm_api_key_env, resolved.llm_api_key_token_file, "llm")
        resolve_secret(
            resolved.embedding_api_key_env,
            resolved.embedding_api_key_token_file,
            "embedding",
        )
    except Exception as exc:  # noqa: BLE001 - live prerequisites unavailable
        pytest.skip(f"loom live secrets unavailable: {exc}")
    for ref in (
        resolved.image_ref,
        resolved.extractor_image_ref,
        resolved.clickhouse_image_ref,
    ):
        if not _image_present(ref):
            pytest.skip(f"pinned loom image not present: {ref}")
    try:
        verify_plugin_pins(resolved)
    except Exception as exc:  # noqa: BLE001 - checkout not present locally
        pytest.skip(f"pinned loom plugin not present: {exc}")
    if not resolved.resolved_node_path().is_file():
        pytest.skip(f"pinned node not present: {resolved.node}")

    from harness.loom_backend import LoomBackend

    import uuid

    run_token = f"live{uuid.uuid4().hex[:6]}"
    # Mirror the runner wiring (_make_loom_server): the memory reasoning
    # effort from provider.json rides the metering route. Without it the
    # proxy forwards Loom's own reasoning_effort="none", which the
    # OpenRouter Meta endpoint rejects (400: reasoning is mandatory).
    server = LoomServer(
        resolved,
        workdir=tmp_path / "server",
        run_token=run_token,
        memory_reasoning_effort=str(expanded.get("memory_reasoning_effort") or "") or None,
    )
    backend = None
    try:
        server.start()
        server.start_family("E2")
        guard = BudgetGuard(max_calls=100, budget_cap_usd=3.0)
        backend = LoomBackend(
            resolved,
            scenario_id="E2",
            workdir=tmp_path / "work",
            budget_tokens=None,
            top_k=8,
            server=server,
            run_token=run_token,
            run_counter={"rounds": 0},
            run_lock=threading.Lock(),
            guard=guard,
        )
        backend.prepare()
        backend.ingest_rounds(
            [
                {
                    "round_id": "E2-r1",
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Important fact to remember for the Zorblax "
                                "project: the deployment codename is "
                                "Zorblax-42 and releases always ship on "
                                "Thursdays."
                            ),
                        },
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "shell",
                                        "arguments": '{"command": "echo Zorblax-42"}',
                                    },
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "c1", "content": "Zorblax-42"},
                        {
                            "role": "assistant",
                            "content": (
                                "Noted - the deployment codename is "
                                "Zorblax-42 and releases ship on Thursdays."
                            ),
                        },
                    ],
                },
                {
                    "round_id": "E2-r2",
                    "messages": [
                        {
                            "role": "user",
                            "content": "The backup rotation code is Blorple-7 and backups run nightly at 03:00.",
                        },
                        {
                            "role": "assistant",
                            "content": "Noted - backup rotation code is Blorple-7, nightly backups at 03:00.",
                        },
                    ],
                },
            ]
        )
        stats = backend.stats()
        # One stage (one ingest_rounds call) = one capture unit.
        assert stats["captures"] == 1
        assert stats["extraction_calls"] > 0
        assert stats["metering_complete"] is True

        memory = backend.recall("What is the deployment codename?", probe_id="E2-P1")
        assert "Zorblax-42" in memory.text

        tools = backend.probe_tools()
        assert tools.names, "readonly MCP must list tools"
        for definition in tools.definitions:
            assert "loom_memory_set" not in definition["function"]["name"]
            assert "conversation_append" not in definition["function"]["name"]
        text, is_error = tools.call(
            "loom_search", {"query": "Zorblax deployment codename"}
        )
        assert is_error is False
        assert "Zorblax" in text
    finally:
        if backend is not None:
            backend.close()
        server.close()
    assert not _container_left(run_token)
