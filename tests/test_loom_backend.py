"""Offline unit tests for the loom arm backend (plan phase A, §5).

Fakes everywhere (no docker, no node execution, no network): a
recording hook runner, a scripted observational server, a fake
metering snapshot and a fake MCP transport. The offline runner test
drives the canonical runner on the mini config with fake server /
backend seams.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from harness import loom_backend as lb  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.loom_backend import (  # noqa: E402
    LOOM_MIN_LIVE_VERSION,
    LoomBackend,
    LoomMcpHttpClient,
    LoomStatusError,
    plan_hook_events,
    validate_loom_config,
    verify_plugin_pins,
)
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_baselines import (  # noqa: E402
    CallableMemoryTools,
    MemoryContext,
    SessionActionError,
)
from harness.session_action_providers import BudgetGuard  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="loom backend tests need node on PATH"
)

EXECUTED_SCRIPTS = (
    "loom-session-start.mjs",
    "loom-run.mjs",
    "loom-capture.mjs",
    "loom-conversation.mjs",
    "loom-session-memory.mjs",
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_plugin(tmp_path: Path) -> Path:
    root = tmp_path / "loom-checkout" / "integrations" / "codex-plugin"
    (root / "hooks").mkdir(parents=True)
    for script in EXECUTED_SCRIPTS:
        (root / "hooks" / script).write_text(f"// fake {script}\n", encoding="utf-8")
    (root / "hooks" / "hooks.json").write_text('{"hooks": {}}\n', encoding="utf-8")
    return root


def _resolved(tmp_path: Path, **limit_overrides: Any):
    plugin_root = _make_plugin(tmp_path)
    raw = json.loads((ROOT / "configs" / "loom.json").read_text(encoding="utf-8"))
    raw["plugin"]["root"] = str(plugin_root)
    raw["plugin"]["hooks_json_sha256"] = _sha(
        (plugin_root / "hooks" / "hooks.json").read_text(encoding="utf-8")
    )
    raw["plugin"]["file_sha256"] = {
        f"hooks/{script}": _sha(
            (plugin_root / "hooks" / script).read_text(encoding="utf-8")
        )
        for script in EXECUTED_SCRIPTS
    }
    raw["runtime"]["node"] = shutil.which("node") or "node"
    resolved = validate_loom_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )
    if limit_overrides:
        resolved = dataclasses.replace(
            resolved, limits=dataclasses.replace(resolved.limits, **limit_overrides)
        )
    return resolved


def _shipped_resolved():
    raw = json.loads((ROOT / "configs" / "loom.json").read_text(encoding="utf-8"))
    return validate_loom_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += float(seconds)


class FakeMeter:
    def __init__(self) -> None:
        self.counters = {
            "llm_calls": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_cached_tokens": 0,
            "llm_cost_usd": 0.0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
        }

    def snapshot(self) -> dict[str, Any]:
        return dict(self.counters)

    def bump(self, llm_calls: int = 1, cost: float = 0.001) -> None:
        self.counters["llm_calls"] += llm_calls
        self.counters["llm_prompt_tokens"] += 100 * llm_calls
        self.counters["llm_completion_tokens"] += 50 * llm_calls
        self.counters["llm_cost_usd"] += cost * llm_calls
        self.counters["embedding_calls"] += llm_calls
        self.counters["embedding_tokens"] += 20 * llm_calls


HEALTHY_WORKERS = {
    "workers": {
        "extraction_queue": {"enabled": True, "effective": True, "interval_seconds": 15}
    },
    "store": {},
}


class FakeServer:
    def __init__(self, meter: FakeMeter) -> None:
        self.proxy = meter
        self.proxy_baseline0 = meter.snapshot()
        self.base_url = "http://127.0.0.1:7777"
        self.writer_token = "writer-token"
        self.status_script: list[Any] = []
        self.workers_body: Any = HEALTHY_WORKERS
        self.status_calls: list[dict[str, Any]] = []

    def namespace_for(self, scenario_id: str) -> str:
        return lb.loom_namespace("tok1", str(scenario_id))

    def extraction_status(self, scope: Mapping) -> dict[str, Any]:
        from collections.abc import Mapping as _Mapping  # noqa: F401

        self.status_calls.append(dict(scope))
        if self.status_script:
            item = self.status_script.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        return {
            "batches": [{"status": "done", "message_count": 2, "written": 2}],
            "pending": 0,
            "failed": 0,
        }

    def workers_status(self) -> dict[str, Any]:
        script = getattr(self, "workers_script", None)
        if script:
            item = script.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        if isinstance(self.workers_body, BaseException):
            raise self.workers_body
        return self.workers_body

    def family_viewer_token(self, scenario_id: str) -> str:
        return "viewer-token"

    def mcp_url(self) -> str:
        return "http://127.0.0.1:7777/mcp?toolset=readonly&mode=memory"


class RecordingHooks:
    def __init__(self, primer_text: str = "primer fact") -> None:
        self.calls: list[dict[str, Any]] = []
        self.primer_text = primer_text
        self.on_script: Any = None
        self.fail_scripts: set[str] = set()

    def __call__(self, argv, payload_text, *, timeout, cwd, env):
        payload = json.loads(payload_text)
        script = Path(argv[1]).name
        self.calls.append(
            {
                "argv": list(argv),
                "script": script,
                "payload": payload,
                "env": dict(env),
                "timeout": timeout,
            }
        )
        if self.on_script is not None:
            self.on_script(script)
        if script in self.fail_scripts:
            return 1, "", "boom"
        if script == "loom-session-start.mjs":
            return 0, self.primer_text, ""
        return 0, "", ""


class RecordingGuard:
    def __init__(self) -> None:
        self.reserved = 0
        self.costs: list[float] = []

    def reserve(self) -> None:
        self.reserved += 1

    def record_cost(self, cost: float) -> None:
        self.costs.append(cost)


def _backend(
    tmp_path, resolved, server, hooks, *, guard=None, run_counter=None, run_lock=None
):
    return LoomBackend(
        resolved,
        scenario_id="S1",
        workdir=tmp_path / "work",
        budget_tokens=None,
        top_k=8,
        server=server,
        hook_runner=hooks,
        guard=guard,
        run_counter=run_counter if run_counter is not None else {"rounds": 0},
        run_lock=run_lock if run_lock is not None else threading.Lock(),
        run_token="tok1",
    )


def _segment(
    round_id="S1-r1",
    user="fact text here please remember this",
    assistant="noted it",
    tool=False,
):
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": user},
    ]
    if tool:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "function": {
                            "name": "shell",
                            "arguments": '{"command": "echo hi"}',
                        },
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": "c1", "content": "hi"})
    messages.append({"role": "assistant", "content": assistant})
    return {"round_id": round_id, "messages": messages}


# ---------------------------------------------------------------------------
# config validation
# ---------------------------------------------------------------------------


def test_shipped_config_resolves_and_inherits_run_model() -> None:
    resolved = _shipped_resolved()
    assert resolved.llm_model == "muse-ember-1.1"
    assert resolved.llm_base_url == "https://api.meta.ai/v1"
    assert resolved.embedding_dimensions == 2048
    assert resolved.server_version_tuple == (1, 4, 2)
    assert resolved.server_version_tuple < LOOM_MIN_LIVE_VERSION
    assert resolved.max_calls_per_probe == 8
    assert len(resolved.file_sha256) >= 5


def test_redacted_dict_carries_no_secret_values(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "llm-secret-value")
    monkeypatch.setenv("LEDGERMIND_INFERENCE_TOKEN", "emb-secret-value")
    resolved = _shipped_resolved()
    blob = json.dumps(resolved.redacted_dict())
    assert "llm-secret-value" not in blob
    assert "emb-secret-value" not in blob
    assert "MODEL_API_KEY" in blob
    assert "inference.token" in blob


def test_config_rejects_unknown_key_placeholder_and_bad_digest() -> None:
    raw = json.loads((ROOT / "configs" / "loom.json").read_text(encoding="utf-8"))
    bad = copy.deepcopy(raw)
    bad["surprise"] = True
    with pytest.raises(SessionActionError, match="unknown"):
        validate_loom_config(bad, run_base_url="https://x/v1", run_model="m")

    bad = copy.deepcopy(raw)
    bad["server"]["image"]["digest"] = "sha256:<G1>"
    with pytest.raises(SessionActionError, match="digest|placeholder"):
        validate_loom_config(bad, run_base_url="https://x/v1", run_model="m")

    bad = copy.deepcopy(raw)
    bad["server"]["image"]["digest"] = "sha256:not-hex"
    with pytest.raises(SessionActionError, match="digest"):
        validate_loom_config(bad, run_base_url="https://x/v1", run_model="m")

    bad = copy.deepcopy(raw)
    bad["embedding"]["dimensions"] = 512
    with pytest.raises(SessionActionError, match="2048"):
        validate_loom_config(bad, run_base_url="https://x/v1", run_model="m")

    bad = copy.deepcopy(raw)
    bad["probe"]["mcp_toolset"] = "core"
    with pytest.raises(SessionActionError, match="readonly"):
        validate_loom_config(bad, run_base_url="https://x/v1", run_model="m")

    bad = copy.deepcopy(raw)
    bad["llm"]["max_output_tokens"] = 4096
    with pytest.raises(SessionActionError, match="max_output_tokens"):
        validate_loom_config(bad, run_base_url="https://x/v1", run_model="m")


def test_verify_plugin_pins_rejects_tampered_file(tmp_path) -> None:
    resolved = _resolved(tmp_path)
    verify_plugin_pins(resolved)  # baseline ok
    target = resolved.plugin_root_path / "hooks" / "loom-run.mjs"
    target.write_text("// tampered\n", encoding="utf-8")
    with pytest.raises(SessionActionError, match="does not match"):
        verify_plugin_pins(resolved)


# ---------------------------------------------------------------------------
# plan_hook_events
# ---------------------------------------------------------------------------


def test_plan_hook_events_order_and_pairing_across_segments() -> None:
    pending: dict[str, Any] = {}
    seg1 = [
        {"role": "user", "content": "do it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "shell", "arguments": "{}"}}
            ],
        },
    ]
    plan1 = plan_hook_events(seg1, pending)
    assert [e.event for e in plan1.events] == ["UserPromptSubmit"]
    assert list(pending) == ["c1"]

    seg2 = [
        {"role": "tool", "tool_call_id": "c1", "content": "done"},
        {"role": "assistant", "content": "all done"},
        {"role": "tool", "tool_call_id": "ghost", "content": "orphan"},
        {"role": "system", "content": "skip me"},
    ]
    plan2 = plan_hook_events(seg2, pending)
    assert [e.event for e in plan2.events] == ["PostToolUse", "Stop"]
    assert plan2.orphan_tool_results == 1
    assert plan2.skipped_messages == 1
    assert plan2.events[0].payload["tool_name"] == "shell"
    assert plan2.events[0].payload["tool_use_id"] == "c1"
    assert pending == {}


def test_plan_hook_events_failure_split_and_unanswered() -> None:
    pending: dict[str, Any] = {}
    messages = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "shell", "arguments": "{}"}},
                {"function": {"name": "shell", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "boom", "is_error": True},
    ]
    plan = plan_hook_events(messages, pending)
    assert [e.event for e in plan.events] == ["UserPromptSubmit", "PostToolUseFailure"]
    assert plan.unanswered_tool_calls == 1


# ---------------------------------------------------------------------------
# ingest + barrier
# ---------------------------------------------------------------------------


def test_ingest_hook_sequence_env_and_barrier(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "must-not-leak")
    resolved = _resolved(tmp_path, poll_interval_s=0.01, settle_polls=2)
    meter = FakeMeter()
    server = FakeServer(meter)
    server.status_script = [
        {"batches": [{"status": "pending"}], "pending": 1, "failed": 0},
        {"batches": [{"status": "done"}], "pending": 0, "failed": 0},
        {"batches": [{"status": "done"}], "pending": 0, "failed": 0},
    ]
    hooks = RecordingHooks()
    hooks.on_script = lambda script: (
        meter.bump() if script == "loom-session-memory.mjs" else None
    )
    guard = RecordingGuard()
    backend = _backend(tmp_path, resolved, server, hooks, guard=guard)
    result = backend.ingest_rounds([_segment(tool=True)])
    assert result["hook_events"] > 0

    sequence = [(c["script"], c["payload"].get("hook_event_name")) for c in hooks.calls]
    assert sequence == [
        ("loom-session-start.mjs", "SessionStart"),
        ("loom-run.mjs", "UserPromptSubmit"),
        ("loom-capture.mjs", "PostToolUse"),
        ("loom-capture.mjs", "Stop"),
        ("loom-conversation.mjs", "Stop"),
        ("loom-capture.mjs", "SessionEnd"),
        ("loom-run.mjs", "SessionEnd"),
        ("loom-session-memory.mjs", "SessionEnd"),
    ]
    first_env = hooks.calls[0]["env"]
    assert first_env["LOOM_MODE"] == "memory"
    assert first_env["LOOM_NAMESPACE"] == server.namespace_for("S1")
    assert "MODEL_API_KEY" not in first_env
    assert hooks.calls[0]["argv"][3] == "codex"
    assert hooks.calls[1]["payload"]["turn_id"] == "S1-r1"
    stats = backend.stats()
    assert stats["captures"] == 1
    assert stats["metering_complete"] is True
    assert stats["extraction_calls"] == 1
    assert guard.reserved == 1
    assert guard.costs and guard.costs[0] > 0
    assert server.status_calls[0]["session_id"].endswith("stage1")
    assert server.status_calls[0]["namespace"] == server.namespace_for("S1")


def test_barrier_failed_items_poison_family(tmp_path) -> None:
    resolved = _resolved(tmp_path, poll_interval_s=0.01)
    meter = FakeMeter()
    server = FakeServer(meter)
    server.status_script = [
        {"batches": [{"status": "failed"}], "pending": 0, "failed": 1}
    ]
    hooks = RecordingHooks()
    hooks.on_script = lambda script: (
        meter.bump() if script == "loom-session-memory.mjs" else None
    )
    backend = _backend(tmp_path, resolved, server, hooks)
    with pytest.raises(MemoryBackendError, match="extraction failed"):
        backend.ingest_rounds([_segment()])
    assert backend.stats()["extraction_failed_items"] == 1


def test_barrier_poll_transport_failure_recovers(tmp_path) -> None:
    resolved = _resolved(tmp_path, poll_interval_s=0.01, settle_polls=2)
    meter = FakeMeter()
    server = FakeServer(meter)
    server.status_script = [
        LoomStatusError("boom", status_code=503),
        {"batches": [{"status": "done"}], "pending": 0, "failed": 0},
        {"batches": [{"status": "done"}], "pending": 0, "failed": 0},
    ]
    hooks = RecordingHooks()
    hooks.on_script = lambda script: (
        meter.bump() if script == "loom-session-memory.mjs" else None
    )
    backend = _backend(tmp_path, resolved, server, hooks)
    backend.ingest_rounds([_segment()])
    assert backend.stats()["status_poll_failures"] == 1


def test_barrier_malformed_shape_fails_fast(tmp_path) -> None:
    resolved = _resolved(tmp_path, poll_interval_s=0.01)
    meter = FakeMeter()
    server = FakeServer(meter)
    server.status_script = [{"batches": [], "pending": "zero", "failed": 0}]
    hooks = RecordingHooks()
    hooks.on_script = lambda script: (
        meter.bump() if script == "loom-session-memory.mjs" else None
    )
    backend = _backend(tmp_path, resolved, server, hooks)
    with pytest.raises(MemoryBackendError, match="malformed"):
        backend.ingest_rounds([_segment()])


def test_barrier_timeout_and_unhealthy_worker(tmp_path) -> None:
    clock = FakeClock()
    resolved = _resolved(
        tmp_path, poll_interval_s=10.0, settle_polls=99, barrier_timeout_s=25.0
    )
    meter = FakeMeter()
    server = FakeServer(meter)
    server.status_script = [
        {"batches": [{"status": "running"}], "pending": 1, "failed": 0}
    ] * 50
    hooks = RecordingHooks()
    hooks.on_script = lambda script: (
        meter.bump() if script == "loom-session-memory.mjs" else None
    )
    backend = LoomBackend(
        resolved,
        scenario_id="S1",
        workdir=tmp_path / "work",
        budget_tokens=None,
        top_k=8,
        server=server,
        hook_runner=hooks,
        run_token="tok1",
        sleep_fn=clock.sleep,
        clock=clock,
    )
    with pytest.raises(MemoryBackendError, match="timed out"):
        backend.ingest_rounds([_segment()])

    # Unhealthy worker beyond its window also fails the stage.
    clock2 = FakeClock()
    resolved2 = _resolved(
        tmp_path / "w2",
        poll_interval_s=10.0,
        settle_polls=99,
        barrier_timeout_s=1000.0,
        worker_unhealthy_timeout_s=15.0,
    )
    meter2 = FakeMeter()
    server2 = FakeServer(meter2)
    server2.workers_body = {
        "workers": {"extraction_queue": {"enabled": True, "effective": False}}
    }
    server2.status_script = [
        {"batches": [{"status": "running"}], "pending": 1, "failed": 0}
    ] * 50
    hooks2 = RecordingHooks()
    backend2 = LoomBackend(
        resolved2,
        scenario_id="S1",
        workdir=tmp_path / "w2" / "work",
        budget_tokens=None,
        top_k=8,
        server=server2,
        hook_runner=hooks2,
        run_token="tok1",
        sleep_fn=clock2.sleep,
        clock=clock2,
    )
    with pytest.raises(MemoryBackendError, match="unhealthy"):
        backend2.ingest_rounds([_segment()])


def test_hook_failure_is_memory_backend_error(tmp_path) -> None:
    resolved = _resolved(tmp_path, poll_interval_s=0.01)
    server = FakeServer(FakeMeter())
    hooks = RecordingHooks()
    hooks.fail_scripts = {"loom-run.mjs"}
    backend = _backend(tmp_path, resolved, server, hooks)
    with pytest.raises(MemoryBackendError, match="exited"):
        backend.ingest_rounds([_segment()])


# ---------------------------------------------------------------------------
# settle
# ---------------------------------------------------------------------------


def test_telescoping_settle_partitions_two_families_once(tmp_path) -> None:
    resolved = _resolved(tmp_path, poll_interval_s=0.01, settle_polls=1)
    meter = FakeMeter()
    server = FakeServer(meter)
    run_counter: dict[str, Any] = {"rounds": 0}
    run_lock = threading.Lock()
    guard = RecordingGuard()
    hooks = RecordingHooks()
    hooks.on_script = lambda script: (
        meter.bump() if script == "loom-session-memory.mjs" else None
    )
    first = _backend(
        tmp_path / "a",
        resolved,
        server,
        hooks,
        guard=guard,
        run_counter=run_counter,
        run_lock=run_lock,
    )
    second = _backend(
        tmp_path / "b",
        resolved,
        server,
        hooks,
        guard=guard,
        run_counter=run_counter,
        run_lock=run_lock,
    )
    second.scenario_id = "S2"

    first.ingest_rounds([_segment()])
    second.ingest_rounds([_segment(round_id="S2-r1")])

    assert run_counter["loom_settled_llm_calls"] == 2
    assert first.stats()["extraction_calls"] == 1
    assert second.stats()["extraction_calls"] == 1
    assert abs(run_counter["loom_memory_settled_usd"] - 0.002) < 1e-12
    assert len(guard.costs) == 2


def test_metered_zero_fails_loud_when_captures_exist(tmp_path) -> None:
    resolved = _resolved(tmp_path, poll_interval_s=0.01, settle_polls=1)
    meter = FakeMeter()  # never bumped: extraction would be unmetered
    server = FakeServer(meter)
    hooks = RecordingHooks()
    backend = _backend(tmp_path, resolved, server, hooks)
    with pytest.raises(MemoryBackendError, match="metered zero"):
        backend.ingest_rounds([_segment()])


# ---------------------------------------------------------------------------
# recall (primer)
# ---------------------------------------------------------------------------


def test_recall_primer_fresh_session_and_only_primer_script(tmp_path) -> None:
    resolved = _resolved(tmp_path)
    server = FakeServer(FakeMeter())
    hooks = RecordingHooks(primer_text="# Loom memory primer\nfact Zorblax-42")
    backend = _backend(tmp_path, resolved, server, hooks)
    memory = backend.recall("anything", probe_id="P1")
    assert "Zorblax-42" in memory.text
    assert memory.diagnostics["probe_session"].endswith("probe-P1")
    assert [c["script"] for c in hooks.calls] == ["loom-session-start.mjs"]
    memory2 = backend.recall("again", probe_id="P2")
    assert memory2.diagnostics["probe_session"] != memory.diagnostics["probe_session"]


def test_recall_empty_primer_and_json_empty(tmp_path) -> None:
    resolved = _resolved(tmp_path)
    server = FakeServer(FakeMeter())
    hooks = RecordingHooks(primer_text="")
    backend = _backend(tmp_path, resolved, server, hooks)
    assert backend.recall("q").text == ""
    hooks.primer_text = "{}"
    assert backend.recall("q").text == ""


def test_recall_hook_failure_and_unhealthy_worker(tmp_path) -> None:
    resolved = _resolved(tmp_path)
    server = FakeServer(FakeMeter())
    hooks = RecordingHooks()
    hooks.fail_scripts = {"loom-session-start.mjs"}
    backend = _backend(tmp_path, resolved, server, hooks)
    with pytest.raises(MemoryBackendError):
        backend.recall("q")
    assert backend.stats()["primer_failures"] == 1

    server2 = FakeServer(FakeMeter())
    server2.workers_body = {
        "workers": {"extraction_queue": {"enabled": True, "effective": False}}
    }
    backend2 = _backend(tmp_path / "x", resolved, server2, RecordingHooks())
    with pytest.raises(MemoryBackendError, match="not healthy"):
        backend2.recall("q")


# ---------------------------------------------------------------------------
# MCP client + probe tools
# ---------------------------------------------------------------------------


class FakeMcpTransport:
    def __init__(
        self, tools: list[dict[str, Any]], *, call_error: bool = False
    ) -> None:
        self.tools = tools
        self.call_error = call_error
        self.requests: list[dict[str, Any]] = []

    def __call__(self, url, *, headers, body, timeout):
        payload = json.loads(body)
        self.requests.append({"url": url, "headers": dict(headers), "payload": payload})
        method = payload.get("method")
        if method == "initialize":
            return (
                200,
                {"Mcp-Session-Id": "sess-1"},
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": payload.get("id"),
                        "result": {"protocolVersion": "2025-03-26"},
                    }
                ).encode(),
            )
        if method == "notifications/initialized":
            return 202, {}, b""
        assert headers.get("Mcp-Session-Id") == "sess-1", "session id must propagate"
        assert headers.get("Authorization") == "Bearer viewer-token"
        if method == "tools/list":
            return (
                200,
                {},
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": payload.get("id"),
                        "result": {"tools": self.tools},
                    }
                ).encode(),
            )
        if method == "tools/call":
            return (
                200,
                {},
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": payload.get("id"),
                        "result": {
                            "content": [{"type": "text", "text": "hit text"}],
                            "isError": self.call_error,
                        },
                    }
                ).encode(),
            )
        return 404, {}, b"{}"


def _tool(name: str, *, readonly: bool = True) -> dict[str, Any]:
    return {
        "name": name,
        "description": f"{name} desc",
        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
        "annotations": {"readOnlyHint": readonly},
    }


def _mcp_backend(tmp_path, transport, mcp_factory=None):
    resolved = _resolved(tmp_path)
    server = FakeServer(FakeMeter())
    hooks = RecordingHooks()
    factory = mcp_factory or (
        lambda backend: LoomMcpHttpClient(
            "http://127.0.0.1:7777/mcp?toolset=readonly&mode=memory",
            token="viewer-token",
            transport=transport,
        )
    )
    return LoomBackend(
        resolved,
        scenario_id="S1",
        workdir=tmp_path / "work",
        budget_tokens=None,
        top_k=8,
        server=server,
        hook_runner=hooks,
        mcp_client_factory=factory,
        run_token="tok1",
    )


def test_mcp_probe_tools_sequence_and_call(tmp_path) -> None:
    transport = FakeMcpTransport([_tool("loom_search"), _tool("loom_context_pack")])
    backend = _mcp_backend(tmp_path, transport)
    tools = backend.probe_tools()
    assert tools.names == {"loom_search", "loom_context_pack"}
    assert tools.max_calls == 8
    text, is_error = tools.call("loom_search", {"query": "Zorblax"})
    assert (text, is_error) == ("hit text", False)
    methods = [r["payload"]["method"] for r in transport.requests]
    assert methods == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
    ]
    tools.note_limit_hit()
    assert backend.stats()["mcp_tool_limit_hits"] == 1
    backend.close()


def test_mcp_write_tool_fails_loud_and_error_counts(tmp_path) -> None:
    transport = FakeMcpTransport([_tool("loom_memory_set", readonly=False)])
    backend = _mcp_backend(tmp_path, transport)
    with pytest.raises(MemoryBackendError, match="read-only"):
        backend.probe_tools()

    transport2 = FakeMcpTransport([_tool("loom_search")], call_error=True)
    backend2 = _mcp_backend(tmp_path / "y", transport2)
    tools = backend2.probe_tools()
    _text, is_error = tools.call("loom_search", {"query": "x"})
    assert is_error is True
    assert backend2.stats()["mcp_tool_errors"] == 1


def test_mcp_transport_failure_is_backend_error(tmp_path) -> None:
    def boom(url, *, headers, body, timeout):
        raise OSError("conn refused")

    backend = _mcp_backend(
        tmp_path,
        transport=None,
        mcp_factory=lambda be: LoomMcpHttpClient(
            "http://127.0.0.1:9/mcp", token="t", transport=boom
        ),
    )
    with pytest.raises(MemoryBackendError, match="MCP"):
        backend.probe_tools()


# ---------------------------------------------------------------------------
# runner gates + offline full run
# ---------------------------------------------------------------------------


class FakeProxyStub:
    def snapshot(self) -> dict[str, Any]:
        return {
            "llm_calls": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_cached_tokens": 0,
            "llm_cost_usd": 0.0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "embedding_cost_usd": 0.0,
            "last_activity_ts": None,
        }


class FakeLoomServer:
    def __init__(self, resolved, **kwargs) -> None:
        self.image_digest = resolved.image_digest
        self.extractor_image_digest = resolved.extractor_image_digest
        self.clickhouse_image_digest = resolved.clickhouse_image_digest
        self.api_version = resolved.server_version
        self.container_starts_ms: list[float] = [12.5]
        self.base_url = "http://127.0.0.1:18888"
        self.proxy = FakeProxyStub()
        self.proxy_baseline0 = self.proxy.snapshot()
        self.started_families: list[str] = []
        self.closed = False

    def start(self) -> None:
        self.started = True

    def start_family(self, scenario_id: str) -> str:
        self.started_families.append(str(scenario_id))
        return lb.loom_namespace("fake-token", str(scenario_id))

    def close(self) -> None:
        self.closed = True


class FakeLoomBackend:
    name = "loom"

    def __init__(
        self,
        resolved,
        *,
        scenario_id,
        workdir,
        budget_tokens,
        top_k,
        server,
        run_token,
        run_counter,
        run_lock,
        guard,
        **_kw,
    ) -> None:
        self.scenario_id = scenario_id
        self.guard = guard
        self.behavior = _kw.get("behavior") or {}
        self._cumulative: dict[str, Any] = {
            "scenario_id": scenario_id,
            "rounds_claimed": 0,
            "captures": 0,
            "hook_calls": 0,
            "hook_failures": 0,
            "session_starts": 0,
            "user_prompts": 0,
            "tool_uses": 0,
            "stops": 0,
            "orphan_tool_results": 0,
            "unanswered_tool_calls": 0,
            "skipped_messages": 0,
            "primer_calls": 0,
            "primer_failures": 0,
            "probe_reads": 0,
            "barrier_polls": 0,
            "barrier_waits": 0,
            "barrier_wait_s_max": 0.0,
            "status_poll_failures": 0,
            "worker_unhealthy_polls": 0,
            "extraction_failed_items": 0,
            "mcp_tool_calls": 0,
            "mcp_tool_errors": 0,
            "mcp_tool_limit_hits": 0,
            "extraction_calls": 0,
            "extraction_prompt_tokens": 0,
            "extraction_completion_tokens": 0,
            "extraction_cached_tokens": 0,
            "extraction_cost_usd": 0.0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "embedding_cost_usd": 0.0,
            "metering_complete": True,
            "cap_exceeded": False,
            "error": None,
            "probe_errors": [],
        }

    def prepare(self) -> None:
        return None

    def ingest_rounds(self, segments) -> dict:
        if self.behavior.get("ingest_fail") or (
            self.behavior.get("fail_ingest_for") == self.scenario_id
        ):
            raise MemoryBackendError("fake ingest failure")
        pending: dict[str, Any] = {}
        users = stops = 0
        for record in segments:
            plan = plan_hook_events(record["messages"], pending)
            self._cumulative["rounds_claimed"] += 1
            self._cumulative["hook_calls"] += len(plan.events)
            users += plan.user_prompts
            stops += plan.stops
        # Stage-level capture unit (mirrors the real backend + runner).
        if users >= 1 and stops >= 1:
            self._cumulative["captures"] += 1
            self._cumulative["extraction_calls"] += 1
            self._cumulative["extraction_prompt_tokens"] += 100
            self._cumulative["extraction_completion_tokens"] += 50
            self._cumulative["embedding_calls"] += 1
            self._cumulative["embedding_tokens"] += 20
            self._cumulative["extraction_cost_usd"] += 0.001
            if self.guard is not None:
                self.guard.reserve()
                self.guard.record_cost(0.001)
        return self.stats()

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        if self.behavior.get("recall_fail_probe") == probe_id:
            raise MemoryBackendError("fake recall failure")
        self._cumulative["primer_calls"] += 1
        self._cumulative["probe_reads"] += 1
        return MemoryContext(
            text="canned loom fact",
            chunks=["canned loom fact"],
            tokens=3,
            item_count=1,
            omitted_count=0,
            diagnostics={"backend": "loom", "probe_id": probe_id},
        )

    def probe_tools(self):
        return CallableMemoryTools(
            [_tool("loom_search")],
            caller=lambda name, args: ("fake hit", False),
            max_calls=8,
        )

    def settle_after_probes(self) -> None:
        return None

    def stats(self) -> dict:
        return dict(self._cumulative)

    def stats_delta(self, before: dict) -> dict:
        after = self.stats()
        row: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key, value in after.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                row[key] = value - float(before.get(key) or 0)
                if isinstance(value, int):
                    row[key] = int(row[key])
        row["metering_complete"] = bool(after.get("metering_complete"))
        row["cap_exceeded"] = False
        row["error"] = after.get("error")
        row["probe_errors"] = []
        return row

    def close(self) -> None:
        return None


def _trim_offline(config: dict) -> dict:
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        workers=1,
        generation_concurrency=None,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    for prefix in ("mem0", "ledgermind", "reme"):
        config.pop(f"_{prefix}_config", None)
        config[f"{prefix}_file"] = None
        config[f"{prefix}_file_sha256"] = ""
        config[f"{prefix}_config_digest"] = ""
        config[prefix] = {}
    config["ledgermind_shards"] = None
    config["reme_shards"] = None
    return config


def _bumped_scenario(tmp_path: Path) -> dict:
    """Shipped all-loom scenario with a tmp 1.5.0 sidecar (loadable)."""

    raw = json.loads((ROOT / "configs" / "loom.json").read_text(encoding="utf-8"))
    raw["server"]["version"] = "1.5.0"
    for key in ("image", "extractor_image"):
        raw["server"][key]["tag"] = "1.5.0"
        raw["server"][key]["digest"] = "sha256:" + "d" * 64
    tmp_path.mkdir(parents=True, exist_ok=True)
    loom_path = tmp_path / "loom.json"
    loom_path.write_text(json.dumps(raw), encoding="utf-8")
    scenario = json.loads(
        (ROOT / "configs" / "scenarios" / "all-loom.json").read_text(encoding="utf-8")
    )
    scenario["provider_file"] = str(ROOT / "configs" / "provider.json")
    scenario["loom_file"] = str(loom_path)
    scenario["out_dir"] = str(tmp_path / "out")
    scenario["name"] = "all-live-loom-test"
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")
    return runner.load_config(path)


def _offline_loom_config(
    tmp_path: Path, behavior: dict[str, Any] | None = None
) -> dict:
    shipped = _bumped_scenario(tmp_path / "ship")
    config = _trim_offline(
        runner.load_config(ROOT / "configs" / "scenarios" / "mini.json")
    )
    config["out_dir"] = str(tmp_path / "out")
    config["arms"] = ["loom"]
    config["_loom_config"] = shipped["_loom_config"]
    behavior = behavior or {}
    config["_loom_server_factory"] = lambda resolved, **kw: FakeLoomServer(
        resolved, **kw
    )
    config["_loom_backend_factory"] = lambda resolved, **kw: FakeLoomBackend(
        resolved, behavior=behavior, **kw
    )
    config["loom_file_sha256"] = "a" * 64
    config["loom_config_digest"] = "sha256:" + "b" * 64
    config["loom_plugin_sha256"] = "sha256:" + "c" * 64
    config["loom_image_digest"] = "sha256:" + "d" * 64
    config["loom_extractor_image_digest"] = "sha256:" + "e" * 64
    config["loom_clickhouse_image_digest"] = "sha256:" + "f" * 64
    config["loom"] = dict(shipped["loom"])
    jobs, _hashes, _derived = runner.build_jobs(config)
    runner.validate_config(config)
    return config


def test_live_gate_rejects_shipped_pin_and_passes_bumped(tmp_path) -> None:
    config = _trim_offline(
        runner.load_config(ROOT / "configs" / "scenarios" / "mini.json")
    )
    config["arms"] = ["loom"]
    config["_loom_config"] = _shipped_resolved()
    config["mode"] = "live"
    config["allow_live"] = True
    with pytest.raises(SessionActionError, match="1\\.5\\.0"):
        runner.validate_config(config)

    bumped = _bumped_scenario(tmp_path / "bump")
    bumped["mode"] = "live"
    bumped["allow_live"] = True
    runner.validate_config(bumped)  # pin 1.5.0 passes the gate


def test_offline_without_seams_rejected(tmp_path) -> None:
    config = _offline_loom_config(tmp_path)
    config["_loom_server_factory"] = None
    config["_loom_backend_factory"] = None
    with pytest.raises(SessionActionError, match="seam"):
        runner.validate_config(config)


def test_runner_offline_full_run_with_fake_loom_server_and_backend(tmp_path) -> None:
    config = _offline_loom_config(tmp_path)
    families = runner._loom_families(runner.build_jobs(config)[0])
    expected = runner._loom_expected_captures(config, families)
    assert expected > 0
    assert runner._LOOM_PART2_FULL_ROUND is False

    runner.run(config)
    bundle_dir = Path(config["out_dir"]) / config["name"] / "loom"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["loom_file_sha256"] == "a" * 64
    assert manifest["loom_image_digest"].startswith("sha256:")
    block = manifest["loom"]
    assert block["render_deviation"] == lb.LOOM_RENDER_DEVIATION
    assert block["probe_read_path"] == "sessionstart_primer_plus_mcp_readonly_tools"
    assert block["continuous"]["expected_captures"] == expected
    assert block["continuous"]["scope"] == "loom-namespace:{scenario_id}"
    assert block["server"]["image_digest"].startswith("sha256:")
    assert block["server"]["api_version"] == "1.5.0"
    assert block["metering"]["route"] == "loom"
    assert block["metering"]["embedding_dimensions"] == 2048
    # Deviations completeness (docs/LOOM.md parity, review finding 4):
    # every factual deviation of the arm must be named in the manifest.
    deviations_blob = "\n".join(block["deviations"]).lower()
    for needle in (
        "per-stage seed",
        "sessionend hand-off",
        "26.9.18.11",
        "mint-token",
        "viewer token",
        "bearer",
        "loom_anthropic_base_url",
        "loom_openai_base_url",
        "telemetry off",
        "code_intel_enabled=false",
        "mode=memory",
        "mechanically gated",
        "0644",
        "reasoning_effort_original",
        "loom_conflict_resolver_model=",
    ):
        assert needle in deviations_blob, needle

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "metered_proxy"
    assert extraction["captures"] == expected
    assert extraction["metering_complete"] is True
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert all(row["status"] != "memory_error" for row in probes)


def test_runner_ingest_failure_marks_all_family_probes_memory_error(tmp_path) -> None:
    config = _offline_loom_config(tmp_path, behavior={"ingest_fail": True})
    runner.run(config)
    bundle_dir = Path(config["out_dir"]) / config["name"] / "loom"
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert probes and all(row["status"] == "memory_error" for row in probes)


def test_runner_recall_failure_marks_only_that_probe(tmp_path) -> None:
    config = _offline_loom_config(tmp_path)
    jobs, _h, _d = runner.build_jobs(config)
    # Fail recall for exactly the first probe id in job order.
    first_probe = str(jobs[0]["probe_id"])
    config2 = _offline_loom_config(
        tmp_path / "r2", behavior={"recall_fail_probe": first_probe}
    )
    runner.run(config2)
    bundle_dir = Path(config2["out_dir"]) / config2["name"] / "loom"
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by_id = {row["probe_id"]: row["status"] for row in probes}
    assert by_id[first_probe] == "memory_error"
    assert sum(1 for s in by_id.values() if s == "memory_error") == 1


# ---------------------------------------------------------------------------
# barrier worker-health on the closing poll (review finding 1)
# ---------------------------------------------------------------------------

UNHEALTHY_WORKERS = {
    "workers": {"extraction_queue": {"enabled": True, "effective": False}},
    "store": {},
}
DONE_BATCH = {"batches": [{"status": "done", "message_count": 2, "written": 1}], "pending": 0, "failed": 0}


def _clocked_backend(tmp_path, resolved, server, hooks, clock: FakeClock, meter: FakeMeter):
    hooks.on_script = lambda script: meter.bump() if script == "loom-session-memory.mjs" else None
    return LoomBackend(
        resolved,
        scenario_id="S1",
        workdir=tmp_path / "work",
        budget_tokens=None,
        top_k=8,
        server=server,
        hook_runner=hooks,
        run_token="tok1",
        sleep_fn=clock.sleep,
        clock=clock,
    )


def test_barrier_unhealthy_worker_fails_even_when_pending_zero(tmp_path) -> None:
    clock = FakeClock()
    resolved = _resolved(
        tmp_path,
        poll_interval_s=10.0,
        settle_polls=2,
        barrier_timeout_s=1000.0,
        worker_unhealthy_timeout_s=15.0,
    )
    meter = FakeMeter()
    server = FakeServer(meter)
    server.workers_body = UNHEALTHY_WORKERS
    backend = _clocked_backend(tmp_path, resolved, server, RecordingHooks(), clock, meter)
    with pytest.raises(MemoryBackendError, match="unhealthy"):
        backend.ingest_rounds([_segment()])
    assert backend.stats()["worker_unhealthy_polls"] >= 2


def test_barrier_unhealthy_on_final_poll_delays_close_until_healthy(tmp_path) -> None:
    clock = FakeClock()
    resolved = _resolved(
        tmp_path,
        poll_interval_s=10.0,
        settle_polls=2,
        barrier_timeout_s=1000.0,
        worker_unhealthy_timeout_s=1000.0,
    )
    meter = FakeMeter()
    server = FakeServer(meter)
    # Poll 1 healthy (streak 1), poll 2 unhealthy exactly on the closing
    # poll (streak would reach settle_polls) — must NOT close; poll 3
    # healthy closes it.
    server.workers_script = [HEALTHY_WORKERS, UNHEALTHY_WORKERS, HEALTHY_WORKERS, HEALTHY_WORKERS]
    backend = _clocked_backend(tmp_path, resolved, server, RecordingHooks(), clock, meter)
    backend.ingest_rounds([_segment()])
    stats = backend.stats()
    assert stats["barrier_polls"] == 3
    assert stats["worker_unhealthy_polls"] == 1


def test_barrier_waits_for_seen_batch_before_closing(tmp_path) -> None:
    # seen_any: an empty scope must not close the barrier before the
    # hand-off batch appears (false-zero guard), even at pending==0.
    resolved = _resolved(tmp_path, poll_interval_s=0.01, settle_polls=2)
    meter = FakeMeter()
    server = FakeServer(meter)
    server.status_script = [
        {"batches": [], "pending": 0, "failed": 0},
        {"batches": [], "pending": 0, "failed": 0},
        DONE_BATCH,
        DONE_BATCH,
    ]
    hooks = RecordingHooks()
    hooks.on_script = lambda script: meter.bump() if script == "loom-session-memory.mjs" else None
    backend = _backend(tmp_path, resolved, server, hooks)
    backend.ingest_rounds([_segment()])
    assert len(server.status_calls) == 4


def test_expect_batch_counts_utf8_bytes_not_characters(tmp_path) -> None:
    # 20 Cyrillic chars = 40 bytes in the user text + "ok" assistant:
    # 22 chars (< 40) but 42 bytes (>= 40) -> expect_batch must be True,
    # so the barrier waits for the batch to appear (4 polls, not 2).
    resolved = _resolved(tmp_path, poll_interval_s=0.01, settle_polls=2)
    meter = FakeMeter()
    server = FakeServer(meter)
    server.status_script = [
        {"batches": [], "pending": 0, "failed": 0},
        {"batches": [], "pending": 0, "failed": 0},
        DONE_BATCH,
        DONE_BATCH,
    ]
    hooks = RecordingHooks()
    hooks.on_script = lambda script: meter.bump() if script == "loom-session-memory.mjs" else None
    backend = _backend(tmp_path, resolved, server, hooks)
    backend.ingest_rounds(
        [
            _segment(
                user="я" * 20,
                assistant="ok",
            )
        ]
    )
    assert len(server.status_calls) == 4
    assert backend.stats()["captures"] == 1


def test_split_segments_still_capture_and_metered_zero_enforced(tmp_path) -> None:
    # User text in segment 1, assistant text in segment 2: jointly one
    # stage capture; with a never-bumping meter the stage settle must
    # fail loud (metered zero), where per-segment accounting missed it.
    resolved = _resolved(tmp_path, poll_interval_s=0.01, settle_polls=1)
    meter = FakeMeter()
    server = FakeServer(meter)
    hooks = RecordingHooks()
    backend = _backend(tmp_path, resolved, server, hooks)
    seg_user = {
        "round_id": "S1-r1",
        "messages": [{"role": "user", "content": "a long enough user prompt text here"}],
    }
    seg_stop = {
        "round_id": "S1-r1",
        "messages": [{"role": "assistant", "content": "a long enough assistant reply text"}],
    }
    with pytest.raises(MemoryBackendError, match="metered zero"):
        backend.ingest_rounds([seg_user, seg_stop])
    assert backend.stats()["captures"] == 1


def test_runner_ingest_failure_isolated_to_one_family(tmp_path) -> None:
    # Real corpus config (12 families): fail ingest for the first family
    # only; its probes are memory_error, every other family still runs.
    config = _trim_offline(_bumped_scenario(tmp_path / "iso"))
    config["out_dir"] = str(tmp_path / "iso-out")
    config["arms"] = ["loom"]
    jobs, _h, _d = runner.build_jobs(config)
    families = runner._loom_families(jobs)
    assert len(families) >= 2
    first_id = str(families[0]["scenario_id"])
    config["_loom_server_factory"] = lambda resolved, **kw: FakeLoomServer(resolved, **kw)
    config["_loom_backend_factory"] = lambda resolved, **kw: FakeLoomBackend(
        resolved, behavior={"fail_ingest_for": first_id}, **kw
    )
    config["loom_file_sha256"] = "a" * 64
    config["loom_config_digest"] = "sha256:" + "b" * 64
    config["loom_plugin_sha256"] = "sha256:" + "c" * 64
    config["loom_image_digest"] = "sha256:" + "d" * 64
    config["loom_extractor_image_digest"] = "sha256:" + "e" * 64
    config["loom_clickhouse_image_digest"] = "sha256:" + "f" * 64
    runner.validate_config(config)
    runner.run(config)
    bundle_dir = Path(config["out_dir"]) / config["name"] / "loom"
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    failed_ids = {str(e["job"]["probe_id"]) for e in families[0]["entries"]}
    by_id = {row["probe_id"]: row["status"] for row in probes}
    assert failed_ids <= set(by_id)
    assert all(by_id[pid] == "memory_error" for pid in failed_ids)
    others = [s for pid, s in by_id.items() if pid not in failed_ids]
    assert others and all(s != "memory_error" for s in others)


def test_aggregate_metrics_loom_memory_cost_split() -> None:
    # Regression (prelim E2 bundle): loom was missing from the
    # metered-memory arm tuple in aggregate_metrics, so its settled
    # extraction money fell into cost_agent_usd with status
    # unmetered_calls_capped despite metered_proxy metering.
    trace = {
        "probe_id": "P1",
        "evaluation": {
            "success": True,
            "correct_field_count": 1,
            "field_statuses": {"f": "correct"},
            "manual_review_fields": [],
            "incorrect_fields": [],
            "forbidden_current_fields": [],
            "judge": {"calls": 1, "fields": {}, "errors": {}, "cost_usd": 0.4},
        },
        "action_count": 1,
        "invalid_action_count": 0,
        "repeat_count": 0,
        "termination_reason": "model_finish",
        "steps": [{"payload_sha256": "x"}],
        "memory_injection_tokens": 0,
        "memory_injected_item_count": 0,
        "memory_injection_omitted_count": 0,
        "context_overflow_count": 0,
    }
    metered = sab.aggregate_metrics(
        arm="loom",
        traces=[trace],
        mode="live",
        calls=[],
        cost_usd=1.0,
        memory_stats={"extraction_cost_usd": 0.25},
    )
    costs = metered["costs"]
    assert costs["memory_cost_status"] == "metered_proxy"
    assert costs["memory_cost_usd"] == 0.25
    assert costs["agent_and_judge_cost_usd"] == 0.75
    assert costs["cost_scope"] == "agent_and_judge_and_metered_memory"
    assert (
        costs["cost_agent_usd"] + costs["cost_judge_usd"] + costs["memory_cost_usd"]
        == pytest.approx(costs["cost_usd"])
    )

    # Without memory stats the previous behaviour is unchanged.
    plain = sab.aggregate_metrics(
        arm="loom", traces=[trace], mode="live", calls=[], cost_usd=1.0
    )
    assert plain["costs"]["memory_cost_status"] == "not_applicable"
    assert "memory_cost_usd" not in plain["costs"]
