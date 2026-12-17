"""Offline tests for the honcho arm backend (no Docker, no node, no network)."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from harness import honcho_backend as hb
from harness.mem0_oss_backend import MemoryBackendError
from harness.session_action_baselines import SessionActionError
from tests.fake_honcho_api import ObservedFakeServer
from tests.honcho_fakes import (
    RUN_BASE_URL,
    RUN_MODEL,
    FakePluginHooks,
    FakeServer,
    load_raw,
    resolved_for_tests,
    resolved_shipped,
    segment,
)

BASE_TS = 1_765_400_000.0


def _queued(backend):
    """Stored-message count of the family's workspace: one per queued entry."""

    return lambda: backend._queue_lines(backend._seed_home, backend._seed_session_id())[0]


def _backend(tmp_path, hooks=None, server=None, **kwargs):
    resolved = kwargs.pop("resolved", None) or resolved_for_tests(tmp_path)
    server = server or ObservedFakeServer()
    backend = hb.HonchoBackend(
        resolved,
        scenario_id=kwargs.pop("scenario_id", "K1"),
        workdir=tmp_path / "work",
        budget_tokens=kwargs.pop("budget_tokens", 4096),
        top_k=kwargs.pop("top_k", 50),
        server=server,
        hook_runner=hooks or FakePluginHooks(),
        run_token="tok1",
        sleep_fn=lambda _s: None,
        **kwargs,
    )
    stored = getattr(server, "messages_by_workspace", None)
    if stored is not None:
        stored[backend.workspace] = _queued(backend)
    return backend


class _Ticker:
    """A clock that moves only when the backend sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _write_queue(backend, entries):
    queue = backend._seed_home / "codex" / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    key = re.sub(r"[^a-zA-Z0-9_-]", "_", backend._seed_session_id())
    (queue / f"{key}.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8"
    )


# -- config --------------------------------------------------------------------


def test_shipped_config_validates_and_is_local_only():
    resolved = resolved_shipped()
    assert resolved.server_version == "3.8.0"
    assert "@sha256:" in resolved.image_ref
    assert "@sha256:" in resolved.database_image_ref
    assert "@sha256:" in resolved.cache_image_ref
    assert resolved.embedding_dimensions <= 2000
    pins = resolved.plugin_pins()
    assert pins["package"] == "@honcho-ai/codex-honcho"
    assert pins["version"] == "0.1.1"
    redacted = json.dumps(resolved.redacted_dict())
    assert "honcho.dev" not in redacted
    # LLM inherits the run's model; no Honcho cloud key exists anywhere.
    assert "HONCHO_API_KEY" not in json.dumps(load_raw())
    assert resolved.llm_model == RUN_MODEL
    assert resolved.llm_api_key_env == "MODEL_API_KEY"
    # No token-file duplicate in the shipped template: the runner's
    # ensure_api_key puts the provider key into MODEL_API_KEY.
    assert resolved.llm_api_key_token_file is None


def test_config_rejects_unknown_key():
    raw = load_raw()
    raw["cloud"] = {"api_key_env": "HONCHO_API_KEY"}
    with pytest.raises(SessionActionError):
        hb.validate_honcho_config(raw, run_base_url=RUN_BASE_URL, run_model=RUN_MODEL)


def test_config_rejects_dimensions_over_pgvector_hnsw_cap():
    raw = load_raw()
    raw["embedding"]["dimensions"] = 2048
    with pytest.raises(SessionActionError, match="2000"):
        hb.validate_honcho_config(raw, run_base_url=RUN_BASE_URL, run_model=RUN_MODEL)


def test_config_rejects_unpinned_image():
    raw = load_raw()
    raw["image"]["tag"] = "latest"
    with pytest.raises(SessionActionError):
        hb.validate_honcho_config(raw, run_base_url=RUN_BASE_URL, run_model=RUN_MODEL)


def test_config_rejects_barrier_shorter_than_deriver_batching():
    raw = load_raw()
    raw["limits"]["barrier_timeout_s"] = 600
    with pytest.raises(SessionActionError, match="barrier"):
        hb.validate_honcho_config(raw, run_base_url=RUN_BASE_URL, run_model=RUN_MODEL)


def test_workspace_name_is_per_family():
    assert hb.honcho_workspace_name("tok1", "K1") != hb.honcho_workspace_name("tok1", "K2")
    assert hb.honcho_workspace_name("tok1", "K1").startswith("memroi-hon-")


# -- parsing helpers -------------------------------------------------------------


def test_recall_items_keep_memory_lines_only():
    text = "\n".join(
        [
            '<honcho-memory peer="user">',
            "- The user prefers pnpm",
            "- Deploys on Fridays",
            "Profile: Name: Stas",
            "</honcho-memory>",
            "Honcho memory tools are available via MCP.",
            "View this session in Honcho: https://app.honcho.dev/x",
        ]
    )
    items, open_tag, dropped = hb.honcho_recall_items(text)
    assert items == ["- The user prefers pnpm", "- Deploys on Fridays", "Profile: Name: Stas"]
    assert open_tag == '<honcho-memory peer="user">'
    assert dropped == 2
    assert all("honcho.dev" not in item for item in items)


def test_extract_tool_events_pairs_calls_with_results():
    events, orphans, without = hb.extract_tool_events(segment("r1", BASE_TS)["messages"])
    assert orphans == 0 and without == 0
    assert len(events) == 1
    assert events[0]["tool_name"] == "terminal"
    assert events[0]["tool_response"] == "README.md"
    assert events[0]["timestamp"] == BASE_TS + 2


# -- ingest / barrier ------------------------------------------------------------


def test_ingest_feeds_hooks_in_codex_order_and_settles(tmp_path):
    hooks = FakePluginHooks()
    server = ObservedFakeServer()
    backend = _backend(tmp_path, hooks=hooks, server=server)
    stats = backend.ingest_rounds([segment("r1", BASE_TS), segment("r2", BASE_TS + 100)])
    assert stats["captures"] == 2
    assert stats["tool_fed"] == 2 and stats["tool_queued"] == 2
    assert stats["hook_failures"] == 0
    assert stats["metering_complete"] is True
    assert stats["queue_drained_last"] is True
    assert stats["extraction_calls"] > 0
    assert hooks.verbs() == [
        "recall",
        "prompt",
        "observe",
        "writeback",
        "prompt",
        "observe",
        "writeback",
    ]
    observe = [c for c in hooks.calls if c["verb"] == "observe"]
    # Tool observations run on the recorded clock through the preload.
    assert observe[0]["env"]["MEMROI_HOOK_CLOCK_MS"] == str(int((BASE_TS + 2) * 1000))
    assert "--import" in observe[0]["argv"]
    others = [c for c in hooks.calls if c["verb"] != "observe"]
    assert all("MEMROI_HOOK_CLOCK_MS" not in c["env"] for c in others)
    # The plugin config points only at the local server.
    config = json.loads((backend._seed_home / "config.json").read_text())
    assert config["hosts"]["codex"]["endpoint"]["baseUrl"] == server.base_url
    assert config["hosts"]["codex"]["workspace"] == backend.workspace
    assert config["peerName"] == "user"


def test_hook_env_carries_no_host_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "secret-should-not-leak")
    monkeypatch.setenv("HONCHO_API_KEY", "cloud-should-not-leak")
    hooks = FakePluginHooks()
    backend = _backend(tmp_path, hooks=hooks)
    backend.ingest_rounds([segment("r1", BASE_TS)])
    for call in hooks.calls:
        assert "MODEL_API_KEY" not in call["env"]
        assert "HONCHO_API_KEY" not in call["env"]
        assert set(call["env"]) <= {
            "PATH",
            "HOME",
            "HONCHO_CONFIG_DIR",
            "TZ",
            "LANG",
            "MEMROI_HOOK_CLOCK_MS",
        }


def test_flush_retries_then_fails_when_queue_never_delivers(tmp_path):
    hooks = FakePluginHooks()
    hooks.deliver = False
    backend = _backend(tmp_path, hooks=hooks)
    with pytest.raises(MemoryBackendError, match="undelivered"):
        backend.ingest_rounds([segment("r1", BASE_TS)])
    assert hooks.verbs().count("flush") == hb._MAX_FLUSH_ATTEMPTS


def test_barrier_waits_for_deriver_then_times_out(tmp_path):
    server = ObservedFakeServer()
    server.statuses = [{"pending_work_units": 3, "in_progress_work_units": 1}] * 10_000
    ticks = iter(range(0, 10_000_000, 600))
    backend = _backend(tmp_path, server=server, clock=lambda: float(next(ticks)))
    with pytest.raises(MemoryBackendError, match="not drained"):
        backend.ingest_rounds([segment("r1", BASE_TS)])
    assert backend.stats()["queue_drained_last"] is False


def test_barrier_drains_after_busy_polls(tmp_path):
    server = ObservedFakeServer()
    server.statuses = [
        {"pending_work_units": 2, "in_progress_work_units": 0},
        {"pending_work_units": 0, "in_progress_work_units": 1},
    ]
    backend = _backend(tmp_path, server=server)
    stats = backend.ingest_rounds([segment("r1", BASE_TS)])
    assert stats["queue_drained_last"] is True
    assert server.status_calls >= 3


def test_metered_zero_fails_loudly(tmp_path):
    server = ObservedFakeServer()
    server.meter = False
    backend = _backend(tmp_path, server=server)
    with pytest.raises(MemoryBackendError, match="metered zero"):
        backend.ingest_rounds([segment("r1", BASE_TS)])


def test_no_capture_fails(tmp_path):
    class NoWriteback(FakePluginHooks):
        def __call__(self, argv, payload_text, **kw):
            if argv[-1] == "writeback":
                self.calls.append({"verb": "writeback", "env": {}, "argv": argv})
                return 1, "", "boom"
            return super().__call__(argv, payload_text, **kw)

    backend = _backend(tmp_path, hooks=NoWriteback())
    with pytest.raises(MemoryBackendError, match="no captures"):
        backend.ingest_rounds([segment("r1", BASE_TS, with_tool=False)])


def test_dream_gate_uses_developer_threshold_on_recorded_clock(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    threshold = backend.config.dream_document_threshold
    # Below threshold: no dream.
    server.conclusions = {"user": threshold - 1}
    backend.ingest_rounds([segment("r1", BASE_TS)])
    assert server.dreams == []
    # Threshold reached for the user peer: one dream, self-observation.
    server.conclusions = {"user": threshold + 5}
    backend.ingest_rounds([segment("r2", BASE_TS + 60)])
    assert server.dreams == [
        (backend.workspace, "user", "user", backend.session_name)
    ]
    # More documents but less than min hours later on the recorded clock: none.
    server.conclusions = {"user": 2 * threshold + 10}
    backend.ingest_rounds([segment("r3", BASE_TS + 120)])
    assert len(server.dreams) == 1
    # Past min hours on the recorded clock: the second dream fires.
    hours = backend.config.dream_min_hours_between_dreams
    server.conclusions = {"user": 3 * threshold + 20}
    backend.ingest_rounds([segment("r4", BASE_TS + hours * 3600 + 200)])
    assert len(server.dreams) == 2
    assert backend.stats()["dream_requests"] == 2


def test_barrier_fails_when_queue_status_unknown(tmp_path):
    # F2: queue status None (e.g. a 404 from the honcho server, which
    # HonchoServer now maps to None) is not "drained": the barrier
    # waits and then fails loudly at its deadline.
    server = ObservedFakeServer()
    server.queue_status = lambda _ws: None
    ticks = iter(range(0, 10_000_000, 600))
    backend = _backend(tmp_path, server=server, clock=lambda: float(next(ticks)))
    with pytest.raises(MemoryBackendError, match="not drained"):
        backend.ingest_rounds([segment("r1", BASE_TS)])
    assert backend.stats()["queue_drained_last"] is False


def test_dream_gate_fails_closed_when_count_unknown(tmp_path):
    # F3: an unreadable explicit-conclusion count must fail the stage,
    # not silently skip the dream.
    server = ObservedFakeServer()
    server.explicit_conclusion_count = lambda *_a: None
    backend = _backend(tmp_path, server=server)
    with pytest.raises(MemoryBackendError, match="count unknown"):
        backend.ingest_rounds([segment("r1", BASE_TS)])
    assert server.dreams == []


def test_dream_gate_fails_closed_without_recorded_clock(tmp_path):
    # F3: with no recorded source clock the min-hours threshold cannot
    # be evaluated, so the gate errors instead of scheduling (which
    # would bypass the 8h rule) or skipping silently.
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    threshold = backend.config.dream_document_threshold
    server.conclusions = {"user": threshold + 5, "assistant": threshold + 5}
    assert backend._history_floor is None
    with pytest.raises(MemoryBackendError, match="no recorded source clock"):
        backend._dream_gate(1e18)
    assert server.dreams == []


def test_dream_gate_uses_rendered_clock_when_messages_have_no_timestamps(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    threshold = backend.config.dream_document_threshold
    server.conclusions = {"user": threshold + 5, "assistant": 0}
    segments = [
        {
            "round_id": "r1",
            "messages": [
                {"role": "user", "content": "remember alpha"},
                {"role": "assistant", "content": "noted alpha"},
            ],
        }
    ]
    backend.ingest_rounds(segments)
    assert backend._history_floor is None
    assert backend._last_rendered_ts is not None
    assert server.dreams == [
        (backend.workspace, "user", "user", backend.session_name)
    ]


def test_dream_gate_fails_closed_without_schedule_endpoint(tmp_path):
    server = ObservedFakeServer()
    server.schedule_dream = None
    backend = _backend(tmp_path, server=server)
    backend._history_floor = BASE_TS
    with pytest.raises(MemoryBackendError, match="schedule_dream"):
        backend._dream_gate(1e18)


def test_round_cap_per_probe(tmp_path):
    resolved = resolved_for_tests(tmp_path, max_rounds_per_probe=1)
    backend = _backend(tmp_path, resolved=resolved)
    with pytest.raises(MemoryBackendError, match="round cap"):
        backend.ingest_rounds([segment("r1", BASE_TS), segment("r2", BASE_TS + 10)])
    assert backend.stats()["cap_exceeded"] is True


def test_pin_mismatch_is_config_error(tmp_path):
    resolved = resolved_for_tests(tmp_path)
    Path(resolved.plugin_root, "dist", "codex-honcho.mjs").write_text("// changed\n")
    backend = _backend(tmp_path, resolved=resolved)
    with pytest.raises(SessionActionError, match="sha256 mismatch"):
        backend.prepare()


# -- recall ----------------------------------------------------------------------


def test_recall_reads_through_fork_and_strips_non_memory(tmp_path):
    hooks = FakePluginHooks()
    backend = _backend(tmp_path, hooks=hooks)
    backend.ingest_rounds([segment("r1", BASE_TS)])
    seed_queue_before = backend._queue_lines(backend._seed_home, backend._seed_session_id())
    ctx = backend.recall("which package manager?", probe_id="K1-p1")
    assert ctx.text.startswith('<honcho-memory peer="user">')
    assert "- The user prefers pnpm" in ctx.text
    assert "Profile: Name: Stas" in ctx.text
    assert "Honcho memory tools are available via MCP" in ctx.text
    assert "honcho.dev" not in ctx.text
    assert ctx.item_count == 3
    assert ctx.diagnostics["non_memory_lines_dropped"] == 2
    assert ctx.diagnostics["probe_read_path"] == "plugin_hook_fork_recall_plus_honcho_tools"
    # The fork wrote nothing to the seed queue.
    assert (
        backend._queue_lines(backend._seed_home, backend._seed_session_id())
        == seed_queue_before
    )
    fork_calls = [c for c in hooks.calls if "home_fork_" in c["env"]["HONCHO_CONFIG_DIR"]]
    assert [c["verb"] for c in fork_calls] == ["recall", "prompt"]
    assert fork_calls[1]["payload"]["prompt"] == "which package manager?"


def test_recall_ignores_top_k_but_respects_budget(tmp_path):
    hooks = FakePluginHooks()
    hooks.representation_lines = [f"fact number {i} " + "x" * 40 for i in range(30)]
    # No harness item cap: top_k=10 cuts nothing, only an explicit
    # budget (FTS5-style) can.
    backend = _backend(tmp_path, hooks=hooks, top_k=10, budget_tokens=80)
    ctx = backend.recall("q", probe_id="p")
    assert ctx.tokens <= 80
    assert ctx.omitted_count == ctx.diagnostics["returned_count"] - ctx.item_count
    assert ctx.diagnostics["context_limit"] is None
    uncapped = _backend(tmp_path / "uncapped", hooks=hooks, top_k=10, budget_tokens=None)
    full = uncapped.recall("q", probe_id="p")
    assert full.item_count == full.diagnostics["returned_count"] > 10
    assert full.omitted_count == 0


def test_recall_retries_then_fails_without_context_cache(tmp_path):
    hooks = FakePluginHooks()
    hooks.recall_ok = False
    sleeps: list[float] = []
    backend = _backend(tmp_path, hooks=hooks)
    backend._sleep = sleeps.append
    with pytest.raises(MemoryBackendError, match="fork recall failed"):
        backend.recall("q", probe_id="p")
    assert sleeps == list(hb._RECALL_RETRY_BACKOFFS_S)
    assert backend.stats()["recall_retries"] == len(hb._RECALL_RETRY_BACKOFFS_S)


def test_stats_delta_counts_per_probe(tmp_path):
    backend = _backend(tmp_path)
    backend.ingest_rounds([segment("r1", BASE_TS)])
    before = backend.stats()
    backend.ingest_rounds([segment("r2", BASE_TS + 10)])
    delta = backend.stats_delta(before)
    assert delta["captures"] == 1
    assert delta["rounds_submitted"] == 1
    assert delta["mcp_tool_calls"] == 0


def test_probe_tools_call_honcho_endpoints_and_settle_proxy(tmp_path):
    hooks = FakePluginHooks()
    server = ObservedFakeServer()
    server.tool_calls = []
    backend = _backend(tmp_path, hooks=hooks, server=server)
    backend.ingest_rounds([segment("r1", BASE_TS)])
    before = backend.stats()
    tools = backend.probe_tools()
    assert [d["function"]["name"] for d in tools.definitions] == [
        "honcho_search",
        "honcho_get_peer_context",
        "honcho_chat",
    ]
    assert tools.max_calls == 8
    schemas = {
        d["function"]["name"]: d["function"]["parameters"] for d in tools.definitions
    }
    assert schemas["honcho_search"]["required"] == ["query"]
    assert schemas["honcho_get_peer_context"]["required"] == ["peer_id"]
    assert schemas["honcho_chat"]["required"] == ["peer_id", "query"]
    assert {"query", "peer_id", "session_id", "limit"} <= set(
        schemas["honcho_search"]["properties"]
    )
    assert {"peer_id", "target_peer_id", "search_query", "max_conclusions"} <= set(
        schemas["honcho_get_peer_context"]["properties"]
    )
    assert "search_top_k" not in schemas["honcho_get_peer_context"]["properties"]
    assert {
        "peer_id",
        "query",
        "target_peer_id",
        "session_id",
        "reasoning_level",
    } <= set(schemas["honcho_chat"]["properties"])
    for schema in schemas.values():
        assert schema["additionalProperties"] is False

    # No scope: the whole workspace (both peers) is searched.
    search_text, err = tools.call("honcho_search", {"query": "pnpm", "limit": "5"})
    assert err is False and "matched pnpm" in search_text
    assert "user: matched pnpm" in search_text
    assert "codex: matched pnpm" in search_text

    # peer_id scopes the search to that peer only.
    peer_text, err = tools.call("honcho_search", {"query": "pnpm", "peer_id": "codex"})
    assert err is False and "codex: matched pnpm" in peer_text
    assert "user: matched pnpm" not in peer_text

    # session_id scopes the search to that session.
    session_text, err = tools.call(
        "honcho_search", {"query": "pnpm", "session_id": "sess-1"}
    )
    assert err is False and "matched pnpm" in session_text

    # Both scopes given: session_id wins in the official MCP, so this
    # is a session search -- not a peer search and not an error.
    both_text, err = tools.call(
        "honcho_search",
        {"query": "pnpm", "peer_id": "user", "session_id": "sess-1"},
    )
    assert err is False and "matched pnpm" in both_text

    # Context without search_query: representation + peer card.
    ctx_text, err = tools.call("honcho_get_peer_context", {"peer_id": "codex"})
    assert err is False and "uses pnpm" in ctx_text
    assert "package manager: pnpm" in ctx_text
    assert "assistant codex" in ctx_text

    ctx2_text, err = tools.call(
        "honcho_get_peer_context",
        {
            "peer_id": "codex",
            "target_peer_id": "user",
            "search_query": "package manager",
            "max_conclusions": 5,
        },
    )
    assert err is False and "uses pnpm" in ctx2_text
    assert "package manager: pnpm" in ctx2_text

    chat_text, err = tools.call(
        "honcho_chat",
        {
            "peer_id": "codex",
            "query": "which package manager?",
            "reasoning_level": "medium",
            "target_peer_id": "user",
            "session_id": "sess-1",
        },
    )
    assert err is False and "Answer for which package manager?: pnpm" in chat_text

    ws = backend.workspace
    assert ("workspace_search", ws, "pnpm", 5) in server.tool_calls
    assert ("search", ws, "codex", "pnpm", 10) in server.tool_calls
    assert ("session_search", ws, "sess-1", "pnpm", 10) in server.tool_calls
    # The both-scopes call above is the second identical session search
    # and never a peer search for 'user'.
    assert server.tool_calls.count(("session_search", ws, "sess-1", "pnpm", 10)) == 2
    assert ("search", ws, "user", "pnpm", 10) not in server.tool_calls
    assert ("context", ws, "codex", None, None, None) in server.tool_calls
    assert (
        "context",
        ws,
        "codex",
        "user",
        "package manager",
        5,
    ) in server.tool_calls
    assert (
        "chat",
        ws,
        "codex",
        "which package manager?",
        "medium",
        "user",
        "sess-1",
    ) in server.tool_calls
    assert len(server.tool_calls) == 7

    # Validation: no server call is made for any of these.
    bad_text, err = tools.call("honcho_chat", {"query": "pnpm"})
    assert err is True and "peer_id" in bad_text

    bad_text, err = tools.call("honcho_get_peer_context", {"peer_id": "  "})
    assert err is True and "peer_id" in bad_text

    bad_text, err = tools.call("honcho_chat", {"peer_id": "codex", "query": "  "})
    assert err is True and "non-empty" in bad_text

    bad_text, err = tools.call("honcho_search", {"query": "pnpm", "limit": 0})
    assert err is True and "limit" in bad_text

    bad_text, err = tools.call(
        "honcho_get_peer_context", {"peer_id": "codex", "max_conclusions": 0}
    )
    assert err is True and "max_conclusions" in bad_text

    bad_text, err = tools.call(
        "honcho_chat",
        {"peer_id": "codex", "query": "pnpm", "reasoning_level": "extreme"},
    )
    assert err is True and "reasoning_level" in bad_text

    assert len(server.tool_calls) == 7

    delta = backend.stats_delta(before)
    assert delta["mcp_tool_calls"] == 13
    assert delta["mcp_tool_errors"] == 6
    # Embedding + LLM calls triggered inside probe_tools settled immediately.
    assert delta["embedding_calls"] >= 2
    assert delta["extraction_calls"] >= 1
    assert delta["extraction_cost_usd"] == pytest.approx(0.0025)

    server.fail_tool = True
    with pytest.raises(MemoryBackendError, match="honcho_chat failed"):
        tools.call("honcho_chat", {"peer_id": "codex", "query": "pnpm"})
    tools.note_limit_hit()
    assert backend.stats()["mcp_tool_limit_hits"] == 1


def test_probe_tools_caps_and_empty_results(tmp_path):
    hooks = FakePluginHooks()
    server = ObservedFakeServer()
    server.tool_calls = []
    backend = _backend(tmp_path, hooks=hooks, server=server)
    backend.ingest_rounds([segment("r1", BASE_TS)])
    tools = backend.probe_tools()
    ws = backend.workspace

    # Harness caps: an over-limit request still goes out capped at 50.
    text, err = tools.call("honcho_search", {"query": "pnpm", "limit": 999})
    assert err is False and "matched pnpm" in text
    assert ("workspace_search", ws, "pnpm", 50) in server.tool_calls

    text, err = tools.call(
        "honcho_get_peer_context", {"peer_id": "codex", "max_conclusions": 999}
    )
    assert err is False and "uses pnpm" in text
    assert ("context", ws, "codex", None, None, 50) in server.tool_calls

    # Empty workspace-search result: a clean message, no error.
    server.workspace_search = lambda workspace, query, *, limit=10: []
    text, err = tools.call("honcho_search", {"query": "nope"})
    assert err is False
    assert text == "No matching messages found in Honcho."

    # Null representation/peer_card from the server: a clean
    # placeholder text instead of a crash.
    server.peer_context = lambda workspace, peer_id, **_kw: {
        "peer_id": peer_id,
        "target_id": peer_id,
        "representation": None,
        "peer_card": None,
    }
    text, err = tools.call("honcho_get_peer_context", {"peer_id": "codex"})
    assert err is False
    assert text == "No peer context conclusions found."


# -- real plugin against the fake API ------------------------------------------------


def _real_plugin_root() -> Path | None:
    value = os.environ.get("HONCHO_PLUGIN_ROOT")
    if not value:
        return None
    root = Path(value).expanduser()
    return root if (root / "dist" / "codex-honcho.mjs").is_file() else None


@pytest.mark.skipif(
    _real_plugin_root() is None or shutil.which("node") is None,
    reason="needs HONCHO_PLUGIN_ROOT (tools/fetch_honcho_plugin.py) and node",
)
def test_real_plugin_against_fake_api(tmp_path):
    import dataclasses

    from tests.fake_honcho_api import FakeHonchoApi

    resolved = resolved_shipped()
    resolved = dataclasses.replace(
        resolved,
        plugin_root=str(_real_plugin_root()),
        runtime=shutil.which("node"),
        limits=dataclasses.replace(resolved.limits, settle_s=0.0, poll_interval_s=0.05),
    )
    api = FakeHonchoApi(representation="The user prefers pnpm", peer_card=["Name: Stas"])
    api.start()
    try:
        server = ObservedFakeServer()
        server.base_url = api.base_url
        backend = hb.HonchoBackend(
            resolved,
            scenario_id="K1",
            workdir=tmp_path / "work",
            budget_tokens=4096,
            top_k=50,
            server=server,
            run_token="tok1",
        )
        # The fake stores what the real plugin queued, one message per entry
        # here (the entries are short), as the server would.
        server.messages_by_workspace[backend.workspace] = _queued(backend)
        stats = backend.ingest_rounds([segment("r1", BASE_TS)])
        assert stats["captures"] == 1
        assert stats["hook_failures"] == 0
        assert stats["tool_fed"] == 1 and stats["tool_queued"] == 1
        contents = [
            m.get("content", "")
            for (workspace, _session), rows in api.messages.items()
            if workspace == backend.workspace
            for m in rows
        ]
        assert any(c.startswith("[tool]") for c in contents)
        ctx = backend.recall("q", probe_id="p1")
        assert "pnpm" in ctx.text
        assert "honcho.dev" not in ctx.text
    finally:
        api.stop()


def test_proxy_hop_timeout_is_the_run_provider_timeout():
    raw = load_raw()
    assert "request_timeout_s" not in raw["llm"]
    run = {"run_base_url": RUN_BASE_URL, "run_model": RUN_MODEL}
    resolved = hb.validate_honcho_config(raw, run_timeout_s=300, **run)
    assert resolved.llm_request_timeout_s == 300.0
    other = hb.validate_honcho_config(raw, run_timeout_s=180, **run)
    assert other.llm_request_timeout_s == 180.0
    # No run timeout gives no hop timeout; the server refuses to start then.
    assert hb.validate_honcho_config(raw, **run).llm_request_timeout_s is None
    with pytest.raises(SessionActionError, match="timeout_s must be > 0"):
        hb.validate_honcho_config(raw, run_timeout_s=0, **run)
    # The template has no timeout of its own any more.
    raw["llm"]["request_timeout_s"] = 300
    with pytest.raises(SessionActionError, match="request_timeout_s"):
        hb.validate_honcho_config(raw, run_timeout_s=300, **run)


def test_embedding_gate_passes_once_the_workspace_has_no_due_work(tmp_path):
    ticker = _Ticker()
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    backend._clock = ticker
    backend._sleep = ticker.sleep
    # Two live counts of the family's workspace: rows still due, then none.
    # Rows in sync backoff are not due, so they never appear in this count.
    server.embeddings_due_script = [2, 0]
    backend._wait_embeddings(deadline=3600.0)
    assert server.embeddings_due_script == []
    stats = backend.stats()
    assert stats["embedding_wait_timeouts"] == 0
    assert stats["embedding_wait_s"] == round(ticker.now, 3) > 0


def test_embedding_wait_past_the_deadline_is_counted_not_failed(tmp_path):
    ticker = _Ticker()
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    backend._clock = ticker
    backend._sleep = ticker.sleep
    server.embeddings_pending_due = 4
    backend._wait_embeddings(deadline=600.0)  # no MemoryBackendError
    stats = backend.stats()
    assert stats["embedding_wait_timeouts"] == 1
    assert stats["embedding_wait_s"] >= 600.0
    assert stats["error"] is None


def test_embedding_read_errors_are_polled_past_not_failed(tmp_path):
    ticker = _Ticker()
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    backend._clock = ticker
    backend._sleep = ticker.sleep
    server.count_read_failures = 2
    backend._wait_embeddings(deadline=3600.0)  # no MemoryBackendError
    assert server.count_read_failures == 0
    stats = backend.stats()
    assert stats["embedding_wait_read_errors"] == 2
    assert stats["embedding_wait_timeouts"] == 0
    assert stats["error"] is None


def test_embedding_reads_that_never_succeed_count_a_timeout_not_a_failure(tmp_path):
    ticker = _Ticker()
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    backend._clock = ticker
    backend._sleep = ticker.sleep
    server.count_read_failures = 10**6
    backend._wait_embeddings(deadline=600.0)  # no MemoryBackendError
    stats = backend.stats()
    assert stats["embedding_wait_timeouts"] == 1
    assert stats["embedding_wait_read_errors"] > 0
    assert stats["error"] is None


def test_settle_check_still_fails_closed_when_the_counts_cannot_be_read(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    server.count_read_failures = 3  # every attempt of the retried read fails
    with pytest.raises(MemoryBackendError, match="workspace_db_counts failed"):
        backend._check_family()


def test_silent_400_inside_the_family_window_fails_the_family(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server, wall_clock=lambda: 1200.0)
    backend._window_start_wall = 1000.0
    server.llm_rejections = [(900.0, 400, True), (1100.0, 400, True)]
    with pytest.raises(MemoryBackendError, match="HTTP 400") as raised:
        backend._check_family()
    assert "fails every family whose window covers it" in str(raised.value)
    stats = backend.stats()
    assert stats["llm_4xx"] == 1
    assert stats["llm_4xx_silent"] == 1


def test_non_silent_4xx_inside_the_window_is_counted_not_failed(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server, wall_clock=lambda: 1200.0)
    backend._window_start_wall = 1000.0
    # These raise inside the deriver; a family fails for them only through its
    # own queue item (test_failed_queue_items_fail_the_family).
    server.llm_rejections = [(1100.0, 429, True), (1150.0, 404, True)]
    backend._check_family()
    stats = backend.stats()
    assert stats["llm_4xx"] == 2
    assert stats["llm_4xx_silent"] == 0
    assert stats["error"] is None


def test_route_refusal_is_counted_but_not_silent(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server, wall_clock=lambda: 1200.0)
    backend._window_start_wall = 1000.0
    # A streamed body the route refused: a 400 that never reached the provider.
    server.llm_rejections = [(1100.0, 400, False)]
    backend._check_family()
    stats = backend.stats()
    assert stats["llm_4xx"] == 1
    assert stats["llm_4xx_silent"] == 0
    assert stats["error"] is None


def test_only_an_upstream_400_is_silent():
    assert hb.is_silent_llm_rejection(400, upstream=True)
    # A streamed body refused by the route is a 400 too, but Honcho's streaming
    # path propagates it (llm/backends/openai.py:338-390): it is not silent.
    assert not hb.is_silent_llm_rejection(400, upstream=False)
    # The other 4xx raise in Honcho, and the route's wrong-key 401 is not silent.
    for status in (401, 403, 404, 408, 409, 422, 425, 429):
        assert not hb.is_silent_llm_rejection(status, upstream=True)
    assert not hb.is_silent_llm_rejection(401, upstream=False)


def test_llm_4xx_outside_the_family_window_is_not_attributed(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server, wall_clock=lambda: 1200.0)
    backend._window_start_wall = 1000.0
    server.llm_rejections = [(900.0, 400, True), (1300.0, 400, True)]
    backend._check_family()
    assert backend.stats()["llm_4xx"] == 0
    assert backend.stats()["llm_4xx_silent"] == 0


def test_failed_queue_items_fail_the_family(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    server.failed_items = 2
    with pytest.raises(MemoryBackendError, match="ended in an error"):
        backend._check_family()
    assert backend.stats()["deriver_failed_items"] == 2


def test_an_errored_item_of_another_task_type_fails_the_family(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    # The count covers every task type: the server's queue subquery has no type
    # filter (test_workspace_counts_are_one_select_against_our_database). A scope
    # or reconciler item that ended with an error is as much a loss as a
    # representation, summary or dream one.
    server.failed_items = 1
    with pytest.raises(MemoryBackendError, match="ended in an error"):
        backend._check_family()
    assert backend.stats()["deriver_failed_items"] == 1


def test_family_without_explicit_conclusions_warns_and_is_not_failed(tmp_path, capsys):
    server = ObservedFakeServer()
    server.explicit_total = 0
    backend = _backend(tmp_path, server=server)
    backend._check_family()  # nothing captured, nothing to conclude
    assert backend.stats()["conclusion_warning"] is None
    backend._stats.captures = 3
    backend._check_family()  # zero conclusions after captures: a warning only
    stats = backend.stats()
    assert stats["families_without_conclusions"] == 1
    assert stats["explicit_conclusions"] == 0
    assert "no explicit conclusions" in stats["conclusion_warning"]
    assert stats["error"] is None
    assert "WARNING honcho: no explicit conclusions" in capsys.readouterr().err
    backend._check_family()  # the warning is printed once per family
    assert capsys.readouterr().err == ""


def test_unknown_conclusion_total_is_a_counted_warning(tmp_path, monkeypatch, capsys):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    monkeypatch.setattr(server, "explicit_conclusion_total", lambda workspace: None)
    backend._check_family()  # an unknown total is not zero: no failure
    stats = backend.stats()
    assert stats["conclusion_read_errors"] == 1
    assert stats["error"] is None
    assert "WARNING honcho: explicit conclusion total unreadable" in capsys.readouterr().err


def test_dream_requests_stay_apart_from_confirmed_and_auto_dreams(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    server.dreams_manual = 2
    server.dreams_auto = 3
    backend._check_family()
    stats = backend.stats()
    assert stats["dream_requests"] == 0
    assert stats["dreams_confirmed"] == 2
    assert stats["dreams_auto"] == 3
    assert stats["error"] is None


def test_failed_dream_run_fails_the_family(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    server.dreams_failed = 1
    reason = "dream run failed; the dreamer swallowed a specialist exception"
    with pytest.raises(MemoryBackendError, match=reason):
        backend._check_family()
    assert backend.stats()["dreams_failed"] == 1


def test_interrupted_dream_run_is_counted_and_does_not_fail_the_family(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    # Only the 24-hour sweep sets interrupted, and the queue re-runs the item as
    # a new run, so the row does not prove lost changes.
    server.dreams_interrupted = 1
    backend._check_family()
    stats = backend.stats()
    assert stats["dreams_interrupted"] == 1
    assert stats["error"] is None


def test_running_dream_run_is_counted_and_does_not_fail_the_family(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    # Still running at the check: it may finish, so it is counted only.
    server.dreams_unfinished = 1
    backend._check_family()
    stats = backend.stats()
    assert stats["dreams_unfinished"] == 1
    assert stats["error"] is None


def test_healthy_dream_runs_do_not_fail_the_family(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    server.dreams_manual = 1
    server.dreams_auto = 2
    backend._check_family()
    stats = backend.stats()
    assert stats["dreams_failed"] == 0
    assert stats["dreams_interrupted"] == 0
    assert stats["dreams_unfinished"] == 0
    assert stats["dreams_confirmed"] == 1
    assert stats["dreams_auto"] == 2
    assert stats["error"] is None


def test_messages_short_of_the_plugin_split_fail_and_extra_ones_are_counted(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    _write_queue(
        backend,
        [
            {"role": "user", "text": "hello"},
            {"role": "tool", "text": "used Read"},
            # The plugin sends a 30000-character entry as two parts.
            {"role": "user", "text": "x" * 30000},
        ],
    )
    server.messages_by_workspace[backend.workspace] = lambda: 3
    with pytest.raises(MemoryBackendError, match="never reached the server"):
        backend._check_family()
    stats = backend.stats()
    assert stats["messages_expected"] == 4
    assert stats["messages_on_server"] == 3
    server.messages_by_workspace[backend.workspace] = lambda: 6
    backend._check_family()
    assert backend.stats()["duplicate_messages"] == 2


def test_plugin_split_mirror_counts_parts_as_the_plugin_does():
    assert hb.plugin_message_parts("user", "hello") == 1
    assert hb.plugin_message_parts("user", "x" * 24000) == 1
    assert hb.plugin_message_parts("user", "x" * 24001) == 2
    # The plugin measures UTF-16 code units: an emoji is two of them.
    assert hb.plugin_message_parts("user", "\U0001F600" * 11999) == 1
    assert hb.plugin_message_parts("user", "\U0001F600" * 12001) == 2
    # A tool entry is sent with its "[tool] " prefix.
    assert hb.plugin_message_parts("tool", "x" * 23993) == 1
    assert hb.plugin_message_parts("tool", "x" * 23994) == 2
    # The batch limit caps the parts of one entry.
    assert hb.plugin_message_parts("user", "x" * 2_500_000) == 100


def test_hooks_over_the_vendor_timeout_are_counted_not_failed(tmp_path, monkeypatch):
    monkeypatch.setitem(hb._VENDOR_HOOK_TIMEOUT_S, "observe", -1.0)
    backend = _backend(tmp_path)
    backend._call_hook(
        "observe",
        {
            "session_id": backend._seed_session_id(),
            "cwd": str(tmp_path),
            "tool_name": "Read",
        },
        home=backend._seed_home,
    )
    assert backend.stats()["hooks_over_vendor_timeout"] == 1


def test_family_check_fails_closed_without_the_server_observations(tmp_path):
    backend = _backend(tmp_path, server=FakeServer())
    with pytest.raises(MemoryBackendError, match="exposes no llm_rejections_between"):
        backend._check_family()


def _queue_path(backend):
    key = re.sub(r"[^a-zA-Z0-9_-]", "_", backend._seed_session_id())
    return backend._seed_home / "codex" / "queue" / f"{key}.jsonl"


def test_a_failed_workspace_counts_read_is_retried_before_the_family_fails(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    server.count_read_failures = 1  # the first read fails, the retry succeeds
    backend._check_family()
    stats = backend.stats()
    assert stats["db_read_retries"] == 1
    assert stats["error"] is None


def test_three_failed_workspace_counts_reads_fail_the_family(tmp_path):
    ticker = _Ticker()
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    backend._clock = ticker
    backend._sleep = ticker.sleep
    server.count_read_failures = 3
    with pytest.raises(MemoryBackendError, match="workspace_db_counts failed"):
        backend._check_family()
    assert backend.stats()["db_read_retries"] == 2
    assert ticker.now == 2 * 2.0  # two pauses of WORKSPACE_COUNTS_PAUSE_S


def test_the_pre_dream_embedding_wait_runs_before_the_dream_request(tmp_path, monkeypatch):
    ticker = _Ticker()
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    backend._clock = ticker
    backend._sleep = ticker.sleep
    threshold = backend.config.dream_document_threshold
    server.conclusions = {"user": threshold + 5}
    # Two due counts: the pre-dream wait consumes both before the dream request.
    server.embeddings_due_script = [2, 0]
    script_at_request: list[list[int]] = []
    schedule = server.schedule_dream

    def recording_schedule(*args, **kwargs):
        script_at_request.append(list(server.embeddings_due_script))
        return schedule(*args, **kwargs)

    monkeypatch.setattr(server, "schedule_dream", recording_schedule)
    backend.ingest_rounds([segment("r1", BASE_TS)])
    assert script_at_request == [[]]
    assert backend.stats()["dream_requests"] == 1


def test_a_pre_dream_embedding_timeout_is_counted_and_the_dream_keeps_its_budget(
    tmp_path, monkeypatch
):
    import dataclasses

    ticker = _Ticker()
    server = ObservedFakeServer()
    resolved = resolved_for_tests(tmp_path)
    limits = dataclasses.replace(resolved.limits, barrier_timeout_s=600.0, poll_interval_s=10.0)
    resolved = dataclasses.replace(resolved, limits=limits)
    backend = _backend(tmp_path, server=server, resolved=resolved)
    backend._clock = ticker
    backend._sleep = ticker.sleep
    threshold = backend.config.dream_document_threshold
    server.conclusions = {"user": threshold + 5}
    # Rows stay due: the pre-dream wait runs to the barrier deadline and is counted.
    server.embeddings_pending_due = 4
    requested_at: list[float] = []
    schedule = server.schedule_dream

    def recording_schedule(*args, **kwargs):
        requested_at.append(ticker.now)
        return schedule(*args, **kwargs)

    base_status = server.queue_status

    def queue_status(workspace):
        # The dreamer's work keeps the queue busy for 60 s after the request. The
        # base fake still answers, so its side effects (the metering) stay as usual.
        status = dict(base_status(workspace) or {})
        if requested_at and requested_at[0] <= ticker.now < requested_at[0] + 60:
            status["pending_work_units"] = 1
        return status

    monkeypatch.setattr(server, "schedule_dream", recording_schedule)
    monkeypatch.setattr(server, "queue_status", queue_status)
    backend.ingest_rounds([segment("r1", BASE_TS)])  # no MemoryBackendError
    stats = backend.stats()
    assert stats["embedding_wait_timeouts"] >= 1
    assert stats["dream_requests"] == 1
    assert stats["queue_drained_last"] is True
    assert stats["error"] is None


def test_a_vector_the_vendor_gave_up_on_fails_the_family(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    server.embedding_sync_failed = 1
    with pytest.raises(MemoryBackendError, match="vector row"):
        backend._check_family()
    assert backend.stats()["embedding_sync_failed"] == 1


def test_a_torn_plugin_queue_line_fails_the_family(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    _write_queue(backend, [{"role": "user", "text": "kept"}])
    path = _queue_path(backend)
    # A write interrupted mid-append leaves a partial line; NaN does not parse
    # for the plugin's JSON.parse either.
    path.write_text(
        path.read_text(encoding="utf-8") + '{"role": "user", "te\nNaN\n',
        encoding="utf-8",
    )
    with pytest.raises(MemoryBackendError, match="torn line"):
        backend._check_family()
    assert backend.stats()["torn_queue_lines"] == 2


def test_valid_plugin_queue_lines_are_never_torn(tmp_path):
    server = ObservedFakeServer()
    backend = _backend(tmp_path, server=server)
    # JSON.stringify output is valid for the plugin: a raw U+2028 inside a string,
    # an escaped newline, a CRLF line end. A BOM-only line is blank to its trim().
    lines = [
        json.dumps({"role": "user", "text": "a\u2028b"}, ensure_ascii=False),
        json.dumps({"role": "tool", "text": "line\nbreak"}),
        json.dumps({"role": "assistant", "text": "x"}) + "\r",
        "\ufeff",
        "",
    ]
    path = _queue_path(backend)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    seed, session = backend._seed_home, backend._seed_session_id()
    assert backend._queue_torn_lines(seed, session) == 0
    assert backend._queue_lines(seed, session)[0] == 3
