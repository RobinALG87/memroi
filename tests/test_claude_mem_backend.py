"""Offline tests for the claude-mem arm (no node, no worker, no network).

The claude-mem worker and its Codex hook commands are replaced by a
fake through the backend's ``hook_runner``/``status_fetcher``/
``worker_launcher`` seams; the metering proxy by a fake with
``snapshot()``. The runner test drives the canonical runner on the mini
config end to end with those seams.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from harness import claude_mem_backend as cm  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

CLAUDE_MEM_JSON = ROOT / "configs" / "claude_mem.json"
MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"
RUN_URL = "https://api.meta.ai/v1"
RUN_MODEL = "muse-ember-1.1"
COST_PER_OBSERVER_CALL = 0.001
TIMEOUTS = {
    "SessionStart": 20.0,
    "UserPromptSubmit": 20.0,
    "PostToolUse": 5.0,
    "Stop": 60.0,
}

# Shape of the shipped plugin/hooks/codex-hooks.json (commands shortened
# to their last line, which is what the parser reads).
REGISTRATION = {
    "hooks": {
        "SessionStart": [
            {
                "matcher": "startup|resume|clear|compact|fork",
                "hooks": [
                    {
                        "type": "command",
                        "command": '_P=x; node "$_P/scripts/bun-runner.js" '
                        '"$_P/scripts/worker-service.cjs" hook codex context',
                        "timeout": 20,
                    }
                ],
            }
        ],
        "UserPromptSubmit": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": "x hook codex session-init",
                        "timeout": 20,
                    }
                ]
            }
        ],
        "PreToolUse": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": "x hook codex file-context",
                        "timeout": 30,
                    }
                ]
            }
        ],
        "PostToolUse": [
            {
                "matcher": ".*",
                "hooks": [
                    {
                        "type": "command",
                        "command": "x hook codex observation",
                        "timeout": 5,
                    }
                ],
            }
        ],
        "Stop": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": "x hook codex summarize",
                        "timeout": 60,
                    }
                ]
            }
        ],
    }
}


def _raw() -> dict[str, Any]:
    return json.loads(CLAUDE_MEM_JSON.read_text(encoding="utf-8"))


def _resolved(**limits: Any) -> cm.ResolvedClaudeMemConfig:
    raw = _raw()
    raw["limits"].update(limits)
    resolved = cm.validate_claude_mem_config(
        raw, run_base_url=RUN_URL, run_model=RUN_MODEL, env={}
    )
    return dataclasses.replace(
        resolved,
        hook_timeouts_s=dict(TIMEOUTS),
        poll_interval_s=0.01,
        cache_dir=tempfile.mkdtemp(prefix="memroi-cm-cache-"),
    )


def _processing_status(**fields: Any) -> dict[str, Any]:
    """/api/processing-status in the shape claude-mem 17.3.5 returns it."""

    status: dict[str, Any] = {
        "isProcessing": False,
        "queueDepth": 0,
        "parkedSessions": 0,
        "discardedObserverInputs": 0,
        "expiredObserverInputs": 0,
        "evictedParkedObserverInputs": 0,
        "skippedFullBufferObserverInputs": 0,
        "abandonedStallSessions": [],
    }
    status.update(fields)
    return status


# The tables and columns the barrier and the Chroma lag read (the same
# shape as _chroma_db in test_claude_mem_chroma.py); the fake creates only these.
_EMPTY_FAMILY_DB = """
CREATE TABLE IF NOT EXISTS observations (id INTEGER PRIMARY KEY, project TEXT);
CREATE TABLE IF NOT EXISTS session_summaries (id INTEGER PRIMARY KEY, project TEXT);
CREATE TABLE IF NOT EXISTS pending_messages (id INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS sdk_sessions (id INTEGER PRIMARY KEY, project TEXT);
CREATE TABLE IF NOT EXISTS user_prompts (id INTEGER PRIMARY KEY, session_db_id INTEGER);
"""


class FakeMeter:
    def __init__(self) -> None:
        self.state = {
            "llm_calls": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_cached_tokens": 0,
            "llm_cost_usd": 0.0,
            "rejected_stream_calls": 0,
        }
        self.lock = threading.Lock()

    def observer_call(self) -> None:
        with self.lock:
            self.state["llm_calls"] += 1
            self.state["llm_prompt_tokens"] += 100
            self.state["llm_completion_tokens"] += 20
            self.state["llm_cost_usd"] += COST_PER_OBSERVER_CALL

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.state)


class FakeGuard:
    def __init__(self, *, reject: bool = False) -> None:
        self.reserved = 0
        self.cost = 0.0
        self.reject = reject

    def reserve(self) -> None:
        if self.reject:
            raise RuntimeError("budget exhausted")
        self.reserved += 1

    def check(self) -> None:
        return None

    def record_cost(self, cost: float) -> None:
        self.cost += cost


class FakeWorker:
    """Stands in for ``node bun-runner.js worker-service.cjs hook codex <cmd>``."""

    def __init__(self, meter: FakeMeter | None, *, busy_polls: int = 0) -> None:
        self.meter = meter
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.envs: list[dict[str, str]] = []
        self.observations: list[str] = []
        self.summaries: list[str] = []
        self.busy_polls = busy_polls
        self.fail_command: str | None = None
        self.context_header = "# [workspace] recent context"
        self.started = False
        self.stopped = False
        # Health control: a payload overriding /api/health, an unreachable
        # worker, and a worker that turns degraded once SessionStart ran.
        self.health: dict[str, Any] | None = None
        self.health_down = False
        self.degrade_after_context = False

    def run(self, argv, stdin_text, *, timeout, cwd, env):  # noqa: ANN001
        command = argv[-1]
        assert argv[-3:-1] == ["hook", "codex"]
        body = json.loads(stdin_text)
        self.calls.append((command, body))
        self.envs.append(dict(env))
        assert timeout == TIMEOUTS[body["hook_event_name"]]
        if command == self.fail_command:
            return 1, "", "boom"
        if command == "observation":
            if self.meter is not None:
                self.meter.observer_call()
            self.observations.append(
                f"{body['tool_name']}: {str(body['tool_response'])[:40]}"
            )
            self.busy_polls = max(self.busy_polls, 1)
            return 0, json.dumps({"continue": True, "suppressOutput": True}), ""
        if command == "summarize":
            if self.meter is not None:
                self.meter.observer_call()
            self.summaries.append(body["last_assistant_message"])
            return 0, json.dumps({"continue": True, "suppressOutput": True}), ""
        if command == "session-init":
            return 0, json.dumps({"continue": True, "suppressOutput": True}), ""
        if command == "context":
            if self.degrade_after_context:
                self.health = {"status": "degraded"}
            lines = [self.context_header, ""]
            lines += [f"#{i} {obs}" for i, obs in enumerate(self.observations, 1)]
            if self.summaries:
                lines += ["", "Last summary: " + self.summaries[-1]]
            return (
                0,
                json.dumps(
                    {
                        "hookSpecificOutput": {
                            "hookEventName": "SessionStart",
                            "additionalContext": "\n".join(lines),
                        }
                    }
                ),
                "",
            )
        raise AssertionError(command)

    def status(self, url: str, *, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/health"):
            if self.health_down:
                raise OSError("connection refused")
            if self.health is not None:
                return dict(self.health)
            return {"status": "ok", "version": cm.CLAUDE_MEM_VERSION}
        if self.busy_polls > 0:
            self.busy_polls -= 1
            return _processing_status(isProcessing=True, queueDepth=1)
        return _processing_status()

    def launch(self, backend: cm.ClaudeMemBackend) -> None:
        self.started = True
        # The worker creates the family database when it starts.
        conn = sqlite3.connect(backend.data_dir / "claude-mem.db")
        try:
            conn.executescript(_EMPTY_FAMILY_DB)
        finally:
            conn.close()

    def stop(self, backend: cm.ClaudeMemBackend) -> None:
        self.stopped = True


class NoDatabaseWorker(FakeWorker):
    """A worker whose start creates no family database (a broken start)."""

    def launch(self, backend: cm.ClaudeMemBackend) -> None:
        self.started = True


MCP_TOOLS = [
    {
        "name": "search",
        "description": "Smart search, step 1",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "number"}},
            "required": ["query"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "timeline",
        "description": "Step 2",
        "inputSchema": {
            "type": "object",
            "properties": {"anchor": {"type": "number"}, "query": {"type": "string"}},
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "get_observations",
        "description": "Step 3",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"ids": {"type": "array", "items": {"type": "number"}}},
            "required": ["ids"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "dumb_search",
        "description": "Dumb search",
        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "get_tool_uses",
        "description": "Raw tool I/O",
        "inputSchema": {"type": "object", "properties": {"ids": {"type": "array"}}},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "save_memory",
        "description": "Save a note",
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
    },
]


class FakeMcp:
    """Stands in for ``node scripts/mcp-server.cjs`` over stdio."""

    def __init__(self, tools: list[dict[str, Any]] | None = None) -> None:
        self.tools = json.loads(json.dumps(tools if tools is not None else MCP_TOOLS))
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail = False
        self.closed = False

    def list_tools(self) -> list[dict[str, Any]]:
        return self.tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError("MCP server exited")
        self.calls.append((name, dict(arguments)))
        if name == "get_observations" and not arguments.get("ids"):
            return {
                "content": [{"type": "text", "text": "ids required"}],
                "isError": True,
            }
        return {
            "content": [
                {"type": "text", "text": f"{name} result for {json.dumps(arguments)}"}
            ]
        }

    def close(self) -> None:
        self.closed = True


def _backend(
    tmp_path: Path,
    *,
    worker: FakeWorker | None = None,
    meter: FakeMeter | None = None,
    guard: Any | None = None,
    resolved: cm.ResolvedClaudeMemConfig | None = None,
    budget: int = 4096,
    effort: str | None = "minimal",
    run_counter: dict[str, int] | None = None,
    mcp: FakeMcp | None = None,
    start_worker: bool = False,
) -> tuple[cm.ClaudeMemBackend, FakeWorker]:
    meter = meter if meter is not None else FakeMeter()
    worker = worker or FakeWorker(meter)
    clock = _Clock()
    backend = cm.ClaudeMemBackend(
        resolved or _resolved(),
        scenario_id="S1",
        budget_tokens=budget,
        run_token="tok",
        work_root=tmp_path,
        llm_base_url="http://127.0.0.1:9/claude-mem-S1/v1",
        llm_api_key="route-client-key",
        memory_reasoning_effort=effort,
        guard=guard,
        meter=meter,
        hook_runner=worker.run,
        status_fetcher=worker.status,
        # start_worker exercises the real _start_worker health poll
        # (the version check lives there); default keeps the fake
        # launcher that replaces the whole start.
        worker_launcher=None if start_worker else worker.launch,
        worker_stopper=worker.stop,
        clock=clock,
        sleep=clock.sleep,
        port=39001,
        run_counter=run_counter,
        mcp_client_factory=(lambda _b: mcp) if mcp is not None else None,
    )
    return backend, worker


def _call(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": cid,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _round(round_id: str, *, n: int = 1) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": f"task {round_id}"}]
    for i in range(n):
        cid = f"{round_id}-c{i}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_call(cid, "terminal", {"command": f"ls {i}"})],
            }
        )
        messages.append(
            {"role": "tool", "tool_call_id": cid, "content": f"file{i}.txt"}
        )
    messages.append({"role": "assistant", "content": f"done {round_id}"})
    return {"round_id": round_id, "messages": messages, "part": 1}


# -- config -------------------------------------------------------------------


def test_shipped_config_resolves_run_model_and_pins() -> None:
    resolved = cm.validate_claude_mem_config(
        _raw(), run_base_url=RUN_URL, run_model=RUN_MODEL, env={}
    )
    assert resolved.version == cm.CLAUDE_MEM_VERSION == "17.3.5"
    assert resolved.observer_backlog_max == 4
    assert resolved.observer_backlog_timeout_s == 600.0
    assert resolved.llm_model == RUN_MODEL
    assert resolved.llm_base_url == RUN_URL
    assert resolved.llm_max_output_tokens == 16384
    assert resolved.llm_api_key_env == "MODEL_API_KEY"
    assert set(resolved.file_sha256) == {
        "scripts/worker-service.cjs",
        "scripts/bun-runner.js",
        "hooks/codex-hooks.json",
    }
    assert resolved.plugin_root.endswith("claude-mem-17.3.5/package/plugin")
    # Chroma on (the product default) and default read-only MCP search tools.
    assert resolved.settings == {}
    assert resolved.chroma_enabled is True
    assert resolved.mcp_tools == (
        "search",
        "timeline",
        "get_observations",
        "dumb_search",
        "get_tool_uses",
    )
    assert resolved.mcp_max_calls_per_probe == 8
    assert resolved.cache_dir.endswith("claude-mem-17.3.5/cache")


def test_plugin_root_comes_from_env() -> None:
    resolved = cm.validate_claude_mem_config(
        _raw(),
        run_base_url=RUN_URL,
        run_model=RUN_MODEL,
        env={"CLAUDE_MEM_PLUGIN_ROOT": "/opt/cm/plugin"},
    )
    assert resolved.plugin_root == "/opt/cm/plugin"


def test_redacted_dict_holds_references_never_secret_values(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "sk-very-secret")
    resolved = cm.validate_claude_mem_config(
        _raw(), run_base_url=RUN_URL, run_model=RUN_MODEL
    )
    text = json.dumps(resolved.redacted_dict())
    assert "sk-very-secret" not in text
    assert "MODEL_API_KEY" in text


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda raw: raw.update(extra=1), "unknown top-level"),
        (lambda raw: raw["package"].update(version="17.3.4"), "pinned"),
        (lambda raw: raw["package"].update(name="other"), "claude-mem"),
        (lambda raw: raw["package"].update(tarball_sha256="abc"), "tarball_sha256"),
        (
            lambda raw: raw["package"]["file_sha256"].pop("scripts/bun-runner.js"),
            "pin exactly",
        ),
        (lambda raw: raw["settings"].update(CLAUDE_MEM_MODEL="x"), "unknown settings"),
        (lambda raw: raw["limits"].update(settle_polls=0), "settle_polls"),
        (
            lambda raw: raw["limits"].update(observer_backlog_max=0),
            "observer_backlog_max",
        ),
        (
            lambda raw: raw["limits"].pop("observer_backlog_timeout_s"),
            "missing",
        ),
        (lambda raw: raw["limits"].pop("barrier_timeout_s"), "missing"),
        (lambda raw: raw["llm"].update(api_key_env=None), "api_key_env"),
        (
            lambda raw: raw["llm"].update(max_output_tokens=255),
            "max_output_tokens",
        ),
        (
            lambda raw: raw["llm"].update(max_output_tokens=1_000_001),
            "max_output_tokens",
        ),
        (lambda raw: raw["llm"].pop("max_output_tokens"), "max_output_tokens"),
        (lambda raw: raw.update(mcp={"tools": []}), "mcp.tools"),
        (lambda raw: raw.update(mcp={"tools": ["search", "search"]}), "mcp.tools"),
        (lambda raw: raw.update(mcp={"tools": ["finish"]}), "finish"),
        (lambda raw: raw.update(mcp={"max_calls_per_probe": 0}), "max_calls_per_probe"),
        (lambda raw: raw.update(mcp={"extra": 1}), "unknown mcp"),
        (
            lambda raw: raw["package"]["file_sha256"].update(
                {"scripts/mcp-server.cjs": "0" * 64}
            ),
            "pin exactly",
        ),
        (lambda raw: raw["runtime"].update(cache_dir=""), "runtime.cache_dir"),
    ],
)
def test_config_rejects_bad_values(mutate, message) -> None:
    raw = _raw()
    mutate(raw)
    with pytest.raises(SessionActionError, match=message):
        cm.validate_claude_mem_config(
            raw, run_base_url=RUN_URL, run_model=RUN_MODEL, env={}
        )


def test_config_requires_a_model_when_llm_model_is_null() -> None:
    with pytest.raises(SessionActionError, match="no model"):
        cm.validate_claude_mem_config(
            _raw(), run_base_url=RUN_URL, run_model=None, env={}
        )


# -- pinned plugin ------------------------------------------------------------


def test_hook_timeouts_come_from_the_codex_registration() -> None:
    assert cm.parse_hook_timeouts(REGISTRATION) == TIMEOUTS


def test_registration_without_a_needed_hook_is_refused() -> None:
    broken = json.loads(json.dumps(REGISTRATION))
    del broken["hooks"]["Stop"]
    with pytest.raises(SessionActionError, match="Stop"):
        cm.parse_hook_timeouts(broken)


def _fake_plugin(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "plugin"
    files = {
        "scripts/worker-service.cjs": b"worker",
        "scripts/bun-runner.js": b"runner",
        "hooks/codex-hooks.json": json.dumps(REGISTRATION).encode(),
    }
    pins = {}
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        pins[name] = hashlib.sha256(data).hexdigest()
    return root, pins


def test_verify_plugin_root_accepts_matching_files(tmp_path) -> None:
    root, pins = _fake_plugin(tmp_path)
    resolved = dataclasses.replace(_resolved(), plugin_root=str(root), file_sha256=pins)
    assert cm.verify_plugin_root(resolved) == TIMEOUTS


def test_tarball_path_follows_the_unpacked_layout(tmp_path) -> None:
    canonical = dataclasses.replace(
        _resolved(), plugin_root=str(tmp_path / "pkgdir" / "package" / "plugin")
    )
    assert cm.tarball_path_for(canonical) == (
        tmp_path / "pkgdir" / "claude-mem-17.3.5.tgz"
    )
    custom = dataclasses.replace(_resolved(), plugin_root=str(tmp_path / "plugin"))
    assert cm.tarball_path_for(custom) == tmp_path / "claude-mem-17.3.5.tgz"


def test_verify_plugin_root_rejects_a_wrong_tarball(tmp_path) -> None:
    root, pins = _fake_plugin(tmp_path)
    resolved = dataclasses.replace(_resolved(), plugin_root=str(root), file_sha256=pins)
    tarball = cm.tarball_path_for(resolved)
    tarball.write_bytes(b"not the pinned claude-mem tarball")
    with pytest.raises(SessionActionError, match="npm tarball"):
        cm.verify_plugin_root(resolved)


def test_verify_plugin_root_accepts_the_matching_tarball(tmp_path) -> None:
    root, pins = _fake_plugin(tmp_path)
    resolved = dataclasses.replace(_resolved(), plugin_root=str(root), file_sha256=pins)
    tarball_bytes = b"fake pinned tarball"
    (cm.tarball_path_for(resolved)).write_bytes(tarball_bytes)
    resolved = dataclasses.replace(
        resolved, tarball_sha256=hashlib.sha256(tarball_bytes).hexdigest()
    )
    assert cm.verify_plugin_root(resolved) == TIMEOUTS


def test_verify_plugin_root_rejects_changed_file_and_missing_root(tmp_path) -> None:
    root, pins = _fake_plugin(tmp_path)
    resolved = dataclasses.replace(_resolved(), plugin_root=str(root), file_sha256=pins)
    (root / "scripts/bun-runner.js").write_bytes(b"changed")
    with pytest.raises(SessionActionError, match="does not match the pin"):
        cm.verify_plugin_root(resolved)
    missing = dataclasses.replace(resolved, plugin_root=str(tmp_path / "nope"))
    with pytest.raises(SessionActionError, match="plugin root not found"):
        cm.verify_plugin_root(missing)


# -- replay plan --------------------------------------------------------------


def test_plan_maps_messages_to_codex_hooks_in_order() -> None:
    record = _round("r1", n=2)
    plan = cm.plan_hook_events(record["messages"], {})
    assert [e.event for e in plan.events] == [
        "UserPromptSubmit",
        "PostToolUse",
        "PostToolUse",
        "Stop",
    ]
    tool = plan.events[1].payload
    assert tool == {
        "tool_name": "terminal",
        "tool_input": {"command": "ls 0"},
        "tool_response": "file0.txt",
        "tool_use_id": "r1-c0",
    }
    assert plan.events[0].payload == {"prompt": "task r1"}
    assert plan.events[-1].payload == {"last_assistant_message": "done r1"}
    assert (plan.user_prompts, plan.tool_uses, plan.stops) == (1, 2, 1)


def test_plan_pairs_results_across_segments_and_counts_orphans() -> None:
    pending: dict[str, Any] = {}
    first = cm.plan_hook_events(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_call("c1", "read_file", {"path": "a"})],
            }
        ],
        pending,
    )
    assert first.events == [] and "c1" in pending
    second = cm.plan_hook_events(
        [
            {"role": "tool", "tool_call_id": "c1", "content": "A"},
            {"role": "tool", "tool_call_id": "zz", "content": "orphan"},
        ],
        pending,
    )
    assert [e.event for e in second.events] == ["PostToolUse"]
    assert second.orphan_tool_results == 1
    assert pending == {}


def test_assistant_text_alongside_tool_calls_is_not_a_turn_end() -> None:
    msg = {
        "role": "assistant",
        "content": "let me look",
        "tool_calls": [_call("c", "terminal", {})],
    }
    plan = cm.plan_hook_events(
        [msg, {"role": "tool", "tool_call_id": "c", "content": "x"}], {}
    )
    assert [e.event for e in plan.events] == ["PostToolUse"]


# -- backend ------------------------------------------------------------------


def test_ingest_replays_hooks_waits_for_worker_and_settles_cost(tmp_path) -> None:
    guard = FakeGuard()
    backend, worker = _backend(tmp_path, guard=guard)
    backend.ingest_rounds([_round("r1", n=2), _round("r2", n=1)])
    commands = [c for c, _ in worker.calls]
    assert commands == [
        "context",
        "session-init",
        "observation",
        "observation",
        "summarize",
        "session-init",
        "observation",
        "summarize",
    ]
    bodies = [b for _, b in worker.calls]
    assert {b["session_id"] for b in bodies} == {backend.session_id}
    assert all(b["cwd"] == str(backend.project_dir) for b in bodies)
    assert bodies[2]["turn_id"] == "r1" and bodies[-1]["turn_id"] == "r2"
    assert worker.busy_polls == 0  # barrier polled until idle
    stats = backend.stats()
    assert (stats["tool_uses"], stats["stops"], stats["user_prompts"]) == (3, 2, 2)
    assert stats["session_starts"] == 1
    assert stats["observer_calls"] == 5
    assert stats["observer_cost_usd"] == pytest.approx(5 * COST_PER_OBSERVER_CALL)
    assert guard.cost == pytest.approx(5 * COST_PER_OBSERVER_CALL)
    assert guard.reserved == 1
    # a second stage does not start the session again
    backend.ingest_rounds([_round("r3")])
    assert [c for c, _ in worker.calls].count("context") == 1
    assert guard.reserved == 2


def test_hook_env_points_at_route_and_never_carries_a_real_key(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "sk-upstream")
    backend, worker = _backend(tmp_path)
    backend.ingest_rounds([_round("r1")])
    env = worker.envs[0]
    assert env["CLAUDE_MEM_PROVIDER"] == "openai-compatible"
    assert (
        env["CLAUDE_MEM_OPENAI_COMPAT_BASE_URL"]
        == "http://127.0.0.1:9/claude-mem-S1/v1"
    )
    assert env["CLAUDE_MEM_OPENAI_COMPAT_MODEL"] == RUN_MODEL
    assert env["CLAUDE_MEM_OPENAI_COMPAT_API_KEY"] == "route-client-key"
    assert env["CLAUDE_MEM_DATA_DIR"] == str(backend.data_dir)
    assert env["HOME"] == str(backend.home)
    assert env["CLAUDE_MEM_WORKER_PORT"] == "39001"
    assert "CLAUDE_MEM_CHROMA_ENABLED" not in env  # product default: on
    cache = Path(backend.config.cache_dir)
    assert env["UV_CACHE_DIR"] == str(cache / "uv")
    assert env["UV_PYTHON_INSTALL_DIR"] == str(cache / "python")
    link = backend.home / ".cache" / "chroma"
    assert (
        link.is_symlink()
        and link.resolve() == (cache / "home" / ".cache" / "chroma").resolve()
    )
    assert env["DO_NOT_TRACK"] == "1" and env["CLAUDE_MEM_TELEMETRY"] == "0"
    assert env["CLAUDE_MEM_AUTO_UPDATE"] == "false"  # product default: "true"
    assert env["CLAUDE_MEM_OBSERVER_MAX_OUTPUT_TOKENS"] == "16384"  # product: 4096
    assert env["CLAUDE_MEM_CODEX_HOOK"] == "1"
    assert "sk-upstream" not in json.dumps(worker.envs)
    assert "MODEL_API_KEY" not in env


def test_reasoning_effort_uses_the_product_knobs(tmp_path) -> None:
    listed, _ = _backend(tmp_path / "a", effort="low")
    assert listed.reasoning_env() == {
        "CLAUDE_MEM_OPENAI_COMPAT_REASONING_EFFORT": "low"
    }
    unlisted, _ = _backend(tmp_path / "b", effort="minimal")
    env = unlisted.reasoning_env()
    assert env["CLAUDE_MEM_OPENAI_COMPAT_REASONING"] == "on"
    assert json.loads(env["CLAUDE_MEM_OPENAI_COMPAT_EXTRA_BODY"]) == {
        "reasoning_effort": "minimal"
    }
    none, _ = _backend(tmp_path / "c", effort=None)
    assert none.reasoning_env() == {}


def test_hook_failure_is_memory_backend_error(tmp_path) -> None:
    backend, worker = _backend(tmp_path)
    worker.fail_command = "observation"
    with pytest.raises(MemoryBackendError, match="PostToolUse hook exited 1"):
        backend.ingest_rounds([_round("r1")])
    assert backend.stats()["hook_failures"] == 1
    assert backend.stats()["error"]


def test_barrier_timeout_is_memory_backend_error(tmp_path) -> None:
    clock = {"t": 0.0}

    def tick() -> float:
        clock["t"] += 1.0
        return clock["t"]

    meter = FakeMeter()
    worker = FakeWorker(meter, busy_polls=10**6)
    backend = cm.ClaudeMemBackend(
        _resolved(barrier_timeout_s=5),
        scenario_id="S1",
        budget_tokens=4096,
        run_token="tok",
        work_root=tmp_path,
        llm_base_url="http://x/v1",
        llm_api_key="k",
        meter=meter,
        hook_runner=worker.run,
        status_fetcher=worker.status,
        worker_launcher=worker.launch,
        worker_stopper=worker.stop,
        clock=tick,
        sleep=lambda _s: None,
        port=1,
    )
    with pytest.raises(MemoryBackendError, match="still busy"):
        backend.ingest_rounds([_round("r1")])


class _LossWorker(FakeWorker):
    """Processing-status whose loss counters are scripted per call."""

    def __init__(self, meter, scripted):  # noqa: ANN001
        super().__init__(meter)
        self.scripted = list(scripted)
        self.polls = 0

    def status(self, url: str, *, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/processing-status"):
            index = min(self.polls, len(self.scripted) - 1)
            self.polls += 1
            return _processing_status(**self.scripted[index])
        return super().status(url, timeout=timeout)


def test_barrier_fails_when_observer_inputs_are_discarded(tmp_path) -> None:
    meter = FakeMeter()
    worker = _LossWorker(meter, [{}, {"discardedObserverInputs": 2}])
    backend, _ = _backend(tmp_path, worker=worker, meter=meter)
    with pytest.raises(MemoryBackendError, match="discardedObserverInputs \\+2"):
        backend.ingest_rounds([_round("r1")])
    assert backend.stats()["discarded_observer_inputs"] == 2


class _StallWorker(FakeWorker):
    """Vendor shape: queueDepth stays above zero while a stall session holds
    input. The session is listed once the hook named ``after`` has run, or
    from the start when ``after`` is None."""

    def __init__(self, meter, *, stalled, depth, after=None):  # noqa: ANN001
        super().__init__(meter)
        self.stalled = stalled
        self.depth = depth
        self.after = after

    def status(self, url: str, *, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/processing-status"):
            ran = [name for name, _ in self.calls]
            listed = self.after is None or self.after in ran
            return _processing_status(
                isProcessing=self.depth > 0,
                queueDepth=self.depth,
                abandonedStallSessions=self.stalled if listed else [],
            )
        return super().status(url, timeout=timeout)


def test_barrier_fails_at_once_on_an_abandoned_stall_session(tmp_path) -> None:
    meter = FakeMeter()
    stalled = [
        {"sessionDbId": 7, "pendingCount": 1},
        {"sessionDbId": 9, "pendingCount": 1},
    ]
    # Listed only after the last hook, so the barrier is the first check that
    # sees it (the pacing gate passes at depth 1).
    worker = _StallWorker(meter, stalled=stalled, depth=1, after="summarize")
    backend = _timed_backend(
        tmp_path, worker, resolved=_resolved(barrier_timeout_s=1.0), meter=meter
    )
    with pytest.raises(MemoryBackendError) as failure:
        backend.ingest_rounds([_round("r1", n=1)])
    message = str(failure.value)
    assert "abandoned stall sessions of S1 at the stage barrier" in message
    assert "sessionDbId 7 pendingCount 1" in message
    assert "sessionDbId 9 pendingCount 1" in message
    assert "still busy" not in message
    assert backend.stats()["abandoned_stall_sessions"] == 2


def test_pacing_gate_releases_its_wait_on_an_abandoned_stall_session(tmp_path) -> None:
    meter = FakeMeter()
    stalled = [{"sessionDbId": 7, "pendingCount": 1}]
    worker = _StallWorker(meter, stalled=stalled, depth=9)
    backend = _timed_backend(
        tmp_path,
        worker,
        resolved=_resolved(observer_backlog_timeout_s=1.0),
        meter=meter,
    )
    # Released at once: the clock does not move, so there is no drain wait.
    backend._await_observer_capacity()
    stats = backend.stats()
    assert stats["stall_releases"] == 1
    assert stats["abandoned_stall_sessions"] == 1
    assert stats["backpressure_wait_s"] == 0.0


def test_stalled_session_releases_the_gate_and_fails_the_barrier(tmp_path) -> None:
    meter = FakeMeter()
    stalled = [{"sessionDbId": 7, "pendingCount": 1}]
    worker = _StallWorker(meter, stalled=stalled, depth=9)
    backend = _timed_backend(
        tmp_path,
        worker,
        resolved=_resolved(observer_backlog_timeout_s=1.0),
        meter=meter,
    )
    with pytest.raises(MemoryBackendError) as failure:
        backend.ingest_rounds([_round("r1", n=1)])
    message = str(failure.value)
    assert "abandoned stall sessions of S1 at the stage barrier" in message
    assert "sessionDbId 7 pendingCount 1" in message
    assert "did not drain" not in message
    assert backend.stats()["stall_releases"] >= 1


def test_empty_stall_list_is_not_a_loss(tmp_path) -> None:
    meter = FakeMeter()
    worker = _LossWorker(meter, [{"abandonedStallSessions": []}])
    backend, _ = _backend(tmp_path, worker=worker, meter=meter)
    backend.ingest_rounds([_round("r1")])
    assert backend.stats()["abandoned_stall_sessions"] == 0


@pytest.mark.parametrize(
    "value",
    [
        3,
        None,
        {"sessionDbId": 7, "pendingCount": 2},
        ["7"],
        [{"sessionDbId": 7}],
    ],
)
def test_stall_list_in_another_shape_is_an_error(tmp_path, value) -> None:
    meter = FakeMeter()
    worker = _LossWorker(meter, [{"abandonedStallSessions": value}])
    backend, _ = _backend(tmp_path, worker=worker, meter=meter)
    with pytest.raises(MemoryBackendError, match="unexpected shape"):
        backend.ingest_rounds([_round("r1")])


def test_barrier_accepts_unchanged_loss_counters(tmp_path) -> None:
    meter = FakeMeter()
    worker = _LossWorker(meter, [{"expiredObserverInputs": 3}])
    backend, _ = _backend(tmp_path, worker=worker, meter=meter)
    backend.ingest_rounds([_round("r1")])
    stats = backend.stats()
    assert stats["discarded_observer_inputs"] == 0
    assert stats["expired_observer_inputs"] == 0


@pytest.mark.parametrize(
    "key, field",
    [
        ("discardedObserverInputs", "discarded_observer_inputs"),
        ("expiredObserverInputs", "expired_observer_inputs"),
        ("evictedParkedObserverInputs", "evicted_parked_observer_inputs"),
        ("skippedFullBufferObserverInputs", "skipped_full_buffer_observer_inputs"),
    ],
)
def test_barrier_fails_on_each_observer_loss_kind(tmp_path, key, field) -> None:
    meter = FakeMeter()
    worker = _LossWorker(meter, [{}, {key: 1}])
    backend, _ = _backend(tmp_path, worker=worker, meter=meter)
    with pytest.raises(MemoryBackendError, match=f"{key} \\+1"):
        backend.ingest_rounds([_round("r1")])
    assert backend.stats()[field] == 1


class _Clock:
    """Monotonic test clock; the injected sleep advances it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _QueueWorker(FakeWorker):
    """processing-status reports the scripted queueDepth, one value per poll."""

    def __init__(self, meter, depths):  # noqa: ANN001
        super().__init__(meter)
        self.depths = list(depths)
        self.polls = 0

    def status(self, url: str, *, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/processing-status"):
            index = min(self.polls, len(self.depths) - 1)
            self.polls += 1
            depth = self.depths[index]
            return _processing_status(isProcessing=depth > 0, queueDepth=depth)
        return super().status(url, timeout=timeout)


def _timed_backend(tmp_path, worker, *, resolved=None, meter=None):  # noqa: ANN001
    clock = _Clock()
    return cm.ClaudeMemBackend(
        resolved or _resolved(),
        scenario_id="S1",
        budget_tokens=4096,
        run_token="tok",
        work_root=tmp_path,
        llm_base_url="http://127.0.0.1:9/v1",
        llm_api_key="route-key",
        memory_reasoning_effort="minimal",
        meter=meter,
        hook_runner=worker.run,
        status_fetcher=worker.status,
        worker_launcher=worker.launch,
        worker_stopper=worker.stop,
        clock=clock,
        sleep=clock.sleep,
        port=39003,
    )


def test_replay_waits_for_the_observer_queue_to_drain(tmp_path) -> None:
    meter = FakeMeter()
    # processing-status polls in order: the loss snapshot before the stage
    # (9, not read by the pacing gate); the gate before the observation
    # (9 and 9 wait, 3 passes); the gate before the summary (3 passes);
    # the barrier (0: idle, three settle polls, loss snapshot).
    worker = _QueueWorker(meter, [9, 9, 9, 3, 3, 0])
    backend = _timed_backend(tmp_path, worker, meter=meter)
    backend.ingest_rounds([_round("r1", n=1)])
    assert [c for c, _ in worker.calls] == [
        "context",
        "session-init",
        "observation",
        "summarize",
    ]
    stats = backend.stats()
    assert stats["backlog_peak"] == 9
    assert stats["backpressure_wait_s"] == pytest.approx(2 * 0.01)


def test_replay_gives_up_when_the_observer_queue_never_drains(tmp_path) -> None:
    meter = FakeMeter()
    worker = _QueueWorker(meter, [9])
    resolved = _resolved(observer_backlog_timeout_s=0.05)
    backend = _timed_backend(tmp_path, worker, resolved=resolved, meter=meter)
    with pytest.raises(MemoryBackendError, match="did not drain"):
        backend.ingest_rounds([_round("r1", n=1)])
    assert [c for c, _ in worker.calls] == ["context", "session-init"]


def test_unreadable_processing_status_is_an_error_not_a_skipped_check(
    tmp_path,
) -> None:
    class _Unreadable(FakeWorker):
        def status(self, url: str, *, timeout: float) -> dict[str, Any]:
            if url.endswith("/api/processing-status"):
                raise OSError("connection refused")
            return super().status(url, timeout=timeout)

    backend, _ = _backend(tmp_path, worker=_Unreadable(FakeMeter()))
    with pytest.raises(MemoryBackendError, match="processing-status unreadable"):
        backend.ingest_rounds([_round("r1")])


def test_unreadable_family_database_is_an_error_not_zero(tmp_path) -> None:
    backend, _ = _backend(tmp_path)
    backend.data_dir.mkdir(parents=True, exist_ok=True)
    (backend.data_dir / "claude-mem.db").write_bytes(b"not a sqlite database" * 64)
    with pytest.raises(MemoryBackendError, match="cannot count observations"):
        backend._db_counts()


def test_missing_family_database_is_an_error_not_zero(tmp_path) -> None:
    backend, _ = _backend(tmp_path)
    with pytest.raises(MemoryBackendError, match="is missing"):
        backend._db_counts()


def test_barrier_fails_when_the_worker_never_creates_the_database(tmp_path) -> None:
    backend, _ = _backend(tmp_path, worker=NoDatabaseWorker(FakeMeter()))
    with pytest.raises(MemoryBackendError, match="is missing"):
        backend.ingest_rounds([_round("r1")])


def test_family_and_run_event_caps(tmp_path) -> None:
    backend, _ = _backend(
        tmp_path / "a", resolved=_resolved(max_hook_events_per_family=3)
    )
    with pytest.raises(MemoryBackendError, match="per family"):
        backend.ingest_rounds([_round("r1", n=3)])
    assert backend.stats()["cap_exceeded"] is True
    counter = {"events": 0}
    small = _resolved(max_hook_events_per_run=2)
    first, _ = _backend(tmp_path / "b", resolved=small, run_counter=counter)
    with pytest.raises(MemoryBackendError, match="per run"):
        first.ingest_rounds([_round("r1")])


def test_budget_guard_rejection_is_memory_backend_error(tmp_path) -> None:
    backend, worker = _backend(tmp_path, guard=FakeGuard(reject=True))
    with pytest.raises(MemoryBackendError, match="budget guard"):
        backend.ingest_rounds([_round("r1")])
    assert worker.calls == []


def test_unmetered_observer_is_refused(tmp_path) -> None:
    meter = FakeMeter()
    worker = FakeWorker(None)  # writes happen, meter sees nothing
    backend, _ = _backend(tmp_path, worker=worker, meter=meter)
    with pytest.raises(MemoryBackendError, match="unmetered"):
        backend.ingest_rounds([_round("r1")])


def test_recall_is_a_fresh_session_start_packed_into_budget(tmp_path) -> None:
    backend, worker = _backend(tmp_path)
    backend.ingest_rounds([_round("r1", n=3)])
    n_calls = len(worker.calls)
    memory = backend.recall("what did we do?")
    command, body = worker.calls[n_calls]
    assert command == "context" and body["source"] == "startup"
    assert body["session_id"] != backend.session_id
    assert len(worker.calls) == n_calls + 1  # no UserPromptSubmit for the probe
    assert memory.text.startswith("# [workspace] recent context")
    assert "#3 terminal: file2.txt" in memory.text
    assert "Last summary: done r1" in memory.text
    assert memory.diagnostics["backend"] == "claude_mem"
    assert memory.diagnostics["deviation"] == cm.CLAUDE_MEM_RENDER_DEVIATION
    assert memory.omitted_count == 0
    second = backend.recall("again")
    assert second.diagnostics["probe_session"] != memory.diagnostics["probe_session"]


def test_recall_keeps_whole_lines_within_budget(tmp_path) -> None:
    backend, worker = _backend(tmp_path, budget=40)
    backend.ingest_rounds([_round("r1", n=12)])
    memory = backend.recall("q")
    assert memory.tokens <= 40
    assert memory.omitted_count > 0
    assert memory.diagnostics["truncated"] is True
    lines = memory.text.splitlines()
    # claude-mem renders oldest first: the cut drops the oldest lines and
    # keeps the heading, the newest observation and the last summary.
    assert lines[0] == "# [workspace] recent context"
    assert lines[-1] == "Last summary: done r1"
    assert f"#12 {worker.observations[-1]}" in lines
    assert f"#1 {worker.observations[0]}" not in lines
    for line in lines:
        assert line in "\n".join(
            ["# [workspace] recent context"]
            + [f"#{i} {obs}" for i, obs in enumerate(worker.observations, 1)]
            + ["Last summary: done r1"]
        )


def test_recall_failure_is_memory_backend_error(tmp_path) -> None:
    backend, worker = _backend(tmp_path)
    worker.fail_command = "context"
    with pytest.raises(MemoryBackendError, match="SessionStart"):
        backend.recall("q")


def test_probe_checks_worker_health_before_and_after_the_hook(tmp_path) -> None:
    backend, worker = _backend(tmp_path)
    backend.ingest_rounds([_round("r1")])
    # A down worker's SessionStart answers with no context and exit 0:
    # the health checks are what keep that from reading as "no memory".
    worker.health = {"status": "degraded"}
    with pytest.raises(MemoryBackendError, match="not healthy before the probe"):
        backend.recall("q")
    worker.health = None
    worker.degrade_after_context = True
    with pytest.raises(MemoryBackendError, match="not healthy after the probe"):
        backend.recall("q")
    worker.degrade_after_context = False
    worker.health_down = True
    with pytest.raises(MemoryBackendError, match="unreachable before the probe"):
        backend.recall("q")


def _resolved_no_chroma() -> cm.ResolvedClaudeMemConfig:
    base = _resolved()
    return dataclasses.replace(
        base,
        settings={**dict(base.settings), "CLAUDE_MEM_CHROMA_ENABLED": "false"},
    )


class _HealthWorker(FakeWorker):
    """FakeWorker whose /api/health payload is scripted per test."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(None)
        self.payload = payload

    def status(self, url: str, *, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/health"):
            return self.payload
        return super().status(url, timeout=timeout)

    def run(self, argv, stdin_text, *, timeout, cwd, env):  # noqa: ANN001
        if argv[-1] == "start":
            self.started = True
            return 0, "", ""
        return super().run(argv, stdin_text, timeout=timeout, cwd=cwd, env=env)


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "ok", "version": cm.CLAUDE_MEM_VERSION},
        {"status": "ok", "worker": {"version": cm.CLAUDE_MEM_VERSION}},
        {"ok": True, "version": "0.0.0", "worker": {"version": cm.CLAUDE_MEM_VERSION}},
        {"ok": True, "version": cm.CLAUDE_MEM_VERSION, "worker": {"version": "0.0.0"}},
    ],
)
def test_worker_health_version_any_field_matching_the_pin_starts(
    tmp_path, payload
) -> None:
    backend, worker = _backend(
        tmp_path,
        worker=_HealthWorker(payload),
        resolved=_resolved_no_chroma(),
        start_worker=True,
    )
    backend.prepare()
    assert worker.started


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "ok"},
        {"status": "ok", "version": "17.3.4"},
        {"status": "ok", "worker": {"version": "17.3.4"}},
        {"status": "ok", "version": "17.3.4", "worker": {"version": "16.0.0"}},
        {"ok": True, "worker": {}},
    ],
)
def test_worker_health_without_the_pinned_version_fails_closed(
    tmp_path, payload
) -> None:
    backend, _worker = _backend(
        tmp_path,
        worker=_HealthWorker(payload),
        resolved=_resolved_no_chroma(),
        start_worker=True,
    )
    with pytest.raises(SessionActionError, match="pinned version"):
        backend.prepare()


def test_close_stops_the_worker_once(tmp_path) -> None:
    backend, worker = _backend(tmp_path)
    backend.prepare()
    assert worker.started
    backend.close()
    backend.close()
    assert worker.stopped


def test_stats_delta_is_additive(tmp_path) -> None:
    backend, _ = _backend(tmp_path)
    backend.ingest_rounds([_round("r1")])
    before = backend.stats()
    backend.ingest_rounds([_round("r2", n=2)])
    delta = backend.stats_delta(before)
    assert delta["tool_uses"] == 2
    assert delta["stops"] == 1
    assert delta["stages"] == 1
    assert delta["observer_calls"] == 3


def test_session_ids_are_uuid_shaped_and_stable() -> None:
    a = cm.session_id_for("t", "I1", "seed")
    assert a == cm.session_id_for("t", "I1", "seed")
    assert a != cm.session_id_for("t", "I1", "probe-1")
    assert len(a) == 36 and a.count("-") == 4


# -- runner -------------------------------------------------------------------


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
    for arm in ("mem0", "ledgermind", "reme", "hindsight", "cognee"):
        config.pop(f"_{arm}_config", None)
        config[f"{arm}_file"] = None
        config[f"{arm}_file_sha256"] = ""
        config[f"{arm}_config_digest"] = ""
        config[arm] = {}
    config["ledgermind_shards"] = None
    config["reme_shards"] = None
    return config


def _offline_claude_mem_config(tmp_path: Path, workers: dict[str, FakeWorker]) -> dict:
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["claude_mem"]
    shipped = runner.load_config(ROOT / "configs" / "scenarios" / "all-claude-mem.json")
    config["_claude_mem_config"] = dataclasses.replace(
        shipped["_claude_mem_config"],
        hook_timeouts_s=dict(TIMEOUTS),
        poll_interval_s=0.01,
        cache_dir=str(tmp_path / "cache"),
    )
    config["claude_mem"] = dict(shipped["claude_mem"])
    config["claude_mem_file_sha256"] = shipped["claude_mem_file_sha256"]
    config["claude_mem_config_digest"] = shipped["claude_mem_config_digest"]

    def factory(resolved, **common: Any) -> cm.ClaudeMemBackend:
        meter = FakeMeter()
        worker = FakeWorker(meter)
        worker.mcp = FakeMcp()
        workers[common["scenario_id"]] = worker
        clock = _Clock()
        return cm.ClaudeMemBackend(
            resolved,
            llm_base_url="http://127.0.0.1:9/v1",
            llm_api_key="route-key",
            meter=meter,
            hook_runner=worker.run,
            status_fetcher=worker.status,
            worker_launcher=worker.launch,
            worker_stopper=worker.stop,
            clock=clock,
            sleep=clock.sleep,
            port=39002,
            mcp_client_factory=lambda _b, mcp=worker.mcp: mcp,
            **common,
        )

    config["_claude_mem_backend_factory"] = factory
    runner.validate_config(config)
    return config


def _probes(bundle_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]


def test_shipped_scenario_config_loads() -> None:
    config = runner.load_config(ROOT / "configs" / "scenarios" / "all-claude-mem.json")
    assert config["arms"] == ["claude_mem"]
    assert config["memory_injection_budget_tokens"] == 4096
    block = config["claude_mem"]
    assert block["package"]["version"] == "17.3.5"
    assert block["probe_read_path"].startswith("SessionStart")
    assert block["metering"]["status"] == "metered_proxy"
    assert config["claude_mem_file_sha256"]
    assert config["_claude_mem_config"].llm_model == config["model"]


def test_runner_offline_full_run_with_fake_worker(tmp_path) -> None:
    workers: dict[str, FakeWorker] = {}
    config = _offline_claude_mem_config(tmp_path, workers)
    jobs = runner.build_jobs(config)[0]
    planned = runner._claude_mem_planned_stages(jobs)
    assert planned > 0

    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "claude_mem"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    block = manifest["claude_mem"]
    assert manifest["claude_mem_file_sha256"] == config["claude_mem_file_sha256"]
    assert block["render_deviation"] == cm.CLAUDE_MEM_RENDER_DEVIATION
    assert block["continuous"]["stages_planned"] == planned
    assert block["deviations"]
    assert block["pacing"]["observer_backlog_max"] == 4
    declared = " ".join(block["deviations"])
    for phrase in (
        "CLAUDE_MEM_AUTO_UPDATE=false",
        "reasoning_effort=None",
        "PostCompact",
        "/api/health",
        "barrier_timeout_s",
        "egress ledger",
        "CLAUDE_MEM_OBSERVER_MAX_OUTPUT_TOKENS=16384",
    ):
        assert phrase in declared
    # The manifest contract is the one the probe agent was offered:
    # claude-mem's own read-only MCP tools before finish, digest matching
    # the digest recorded on the provider calls of the run.
    call_rows = [
        json.loads(line)
        for line in (bundle_dir / "calls.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    recorded_digests = {
        row["output_contract_digest"]
        for row in call_rows
        if row.get("output_contract_digest")
    }
    mcp_names = set(config["_claude_mem_config"].mcp_tools)
    for contract in manifest["output_contracts_by_probe"].values():
        names = [t["function"]["name"] for t in contract["tools"]]
        assert names[-1] == "finish"
        assert mcp_names <= set(names)
        assert contract["schema_digest"] in recorded_digests
    assert block["agent_tools"]["tools"] == list(config["_claude_mem_config"].mcp_tools)

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "metered_proxy"
    assert extraction["metering_complete"] is True
    assert extraction["chroma_enabled"] is True
    assert extraction["backpressure_wait_s"] >= 0.0
    assert extraction["backlog_peak"] >= 0
    assert extraction["mcp_tools"] == list(config["_claude_mem_config"].mcp_tools)
    assert extraction["mcp_tool_calls"] == sum(
        len(w.mcp.calls) for w in workers.values()
    )
    assert all(w.mcp.closed for w in workers.values())
    observer_calls = sum(
        len(w.observations) + len(w.summaries) for w in workers.values()
    )
    assert extraction["extraction_calls"] == observer_calls > 0
    assert extraction["extraction_cost_usd"] == pytest.approx(
        observer_calls * COST_PER_OBSERVER_CALL
    )
    probes = _probes(bundle_dir)
    assert metrics["probes_total"] == len(probes) == 3
    assert all(row["status"] != "memory_error" for row in probes)
    assert all(w.stopped for w in workers.values())
    costs = metrics["costs"]
    assert costs["memory_cost_status"] == "metered_proxy"
    assert costs["memory_cost_usd"] == pytest.approx(extraction["extraction_cost_usd"])


def test_runner_ingest_failure_poisons_only_its_family(tmp_path) -> None:
    workers: dict[str, FakeWorker] = {}
    config = _offline_claude_mem_config(tmp_path, workers)
    inner = config["_claude_mem_backend_factory"]

    def failing(resolved, **common: Any) -> cm.ClaudeMemBackend:
        backend = inner(resolved, **common)
        workers[common["scenario_id"]].fail_command = "session-init"
        return backend

    config["_claude_mem_backend_factory"] = failing
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "claude_mem"
    probes = _probes(bundle_dir)
    assert probes and all(row["status"] == "memory_error" for row in probes)
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["memory_extraction"]["family_errors"]


def test_offline_claude_mem_without_seam_is_rejected(tmp_path) -> None:
    config = _offline_claude_mem_config(tmp_path, {})
    config.pop("_claude_mem_backend_factory")
    with pytest.raises(SessionActionError, match="claude_mem arm requires live mode"):
        runner.validate_config(config)


def test_claude_mem_route_forwards_reasoning_as_built(tmp_path) -> None:
    config = _offline_claude_mem_config(tmp_path, {})
    config["memory_reasoning_effort"] = "minimal"

    class _Gateway:
        def __init__(self) -> None:
            self.routes: dict[str, Any] = {}

        def register_route(self, name: str, proxy: Any) -> None:
            self.routes[name] = proxy

    gateway = _Gateway()
    runner._make_claude_mem_family_meter(
        config, "S1", llm_key="route-key", limiter=None, gateway=gateway
    )
    proxy = gateway.routes["claude-mem-S1"]
    # The run's effort reaches claude-mem through its own settings only; the
    # route must not rewrite the requests, or its disabled-reasoning retry
    # would come back as "minimal".
    assert proxy._reasoning_effort is None


def test_claude_mem_relative_work_root_resolves_to_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    backend = cm.ClaudeMemBackend(
        _resolved(),
        scenario_id="S1",
        budget_tokens=4096,
        run_token="tok",
        work_root=Path("rel-work"),
        llm_base_url="http://127.0.0.1:9/claude-mem-S1/v1",
        llm_api_key="route-client-key",
    )
    expected = (tmp_path / "rel-work" / "S1").resolve()
    assert backend.family_dir == expected
    assert backend.family_dir.is_absolute()
    assert backend.home.is_absolute()
    assert backend.data_dir.is_absolute()
    assert backend.project_dir.is_absolute()
