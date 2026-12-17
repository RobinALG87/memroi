"""Offline tests for the local Honcho deployment (fake docker, fake API)."""

from __future__ import annotations

import dataclasses
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from harness import honcho_server as hs
from harness.session_action_baselines import SessionActionError
from tests.fake_honcho_api import FakeHonchoApi
from tests.honcho_fakes import resolved_shipped


class FakeDocker:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.fail_on: str | None = None

    def __call__(self, argv):
        self.calls.append(list(argv))
        if self.fail_on and self.fail_on in argv:
            return 1, "", "boom"
        return 0, "", ""

    def runs(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["docker", "run"]]


class FakeEmbeddings:
    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.bodies: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.bodies.append(body)
                raw = json.dumps(
                    {
                        "object": "list",
                        "model": body.get("model"),
                        "data": [
                            {"object": "embedding", "index": 0, "embedding": [0.1] * outer.dims}
                        ],
                        "usage": {"prompt_tokens": 3, "total_tokens": 3},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def secrets(monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "llm-test-key")
    monkeypatch.setenv("LEDGERMIND_INFERENCE_TOKEN", "emb-test-key")


def _server(
    tmp_path,
    *,
    docker=None,
    embed_url="http://127.0.0.1:9/v1",
    effort="minimal",
    timeout_s=300.0,
    deriver_workers=1,
):
    # timeout_s is the run provider's timeout_s (the proxy hop); resolved_shipped
    # has none of its own.
    resolved = dataclasses.replace(
        resolved_shipped(),
        embedding_upstream_base_url=embed_url,
        llm_request_timeout_s=timeout_s,
        limits=dataclasses.replace(resolved_shipped().limits, startup_timeout_s=5),
    )
    return hs.HonchoServer(
        resolved,
        workdir=tmp_path / "srv",
        run_token="tok1",
        docker_runner=docker or FakeDocker(),
        sleep_fn=lambda _s: None,
        http_timeout_s=5.0,
        memory_reasoning_effort=effort,
        deriver_workers=deriver_workers,
    )


def test_env_lines_are_local_and_set_effort_on_every_llm_module(tmp_path):
    server = _server(tmp_path)
    lines = server.server_env_lines(
        route_base="http://host.docker.internal:5555/v1", client_key="dummy"
    )
    env = dict(line.split("=", 1) for line in lines)
    assert env["AUTH_USE_AUTH"] == "false"
    assert env["LLM_OPENAI_BASE_URL"] == "http://host.docker.internal:5555/v1"
    assert env["EMBEDDING_VECTOR_DIMENSIONS"] == "1536"
    assert env["DREAM_ENABLED"] == "true"
    assert env["DERIVER_WORKERS"] == "1"
    assert env["DERIVER_REPRESENTATION_BATCH_MAX_AGE_SECONDS"] == "120"
    for prefix in hs._LLM_MODULE_PREFIXES:
        assert env[f"{prefix}__MODEL"] == "muse-ember-1.1"
        assert env[f"{prefix}__TRANSPORT"] == "openai"
        assert env[f"{prefix}__THINKING_EFFORT"] == "minimal"
    joined = "\n".join(lines)
    # No cloud Honcho, no real upstream key, no telemetry turned on.
    assert "honcho.dev" not in joined
    assert "llm-test-key" not in joined
    assert not any(key.startswith(("SENTRY", "TELEMETRY", "METRICS")) for key in env)


def test_deriver_workers_emitted_and_validated(tmp_path):
    server = _server(tmp_path, deriver_workers=12)
    env = dict(
        line.split("=", 1)
        for line in server.server_env_lines(
            route_base="http://host.docker.internal:5555/v1", client_key="dummy"
        )
    )
    assert env["DERIVER_WORKERS"] == "12"
    for bad in (0, -1, True, 513, "12"):
        with pytest.raises(SessionActionError, match="deriver_workers"):
            _server(tmp_path, deriver_workers=bad)


def test_rejects_unknown_reasoning_effort(tmp_path):
    with pytest.raises(SessionActionError, match="thinking_effort"):
        _server(tmp_path, effort="turbo")


def test_start_runs_pinned_containers_and_preflight(tmp_path, monkeypatch, secrets):
    api = FakeHonchoApi().start()
    embed = FakeEmbeddings(1536)
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    docker = FakeDocker()
    server = _server(tmp_path, docker=docker, embed_url=embed.base_url)
    try:
        server.start()
        assert server.api_version == "3.8.0"
        assert embed.bodies and embed.bodies[0]["dimensions"] == 1536
        images = [c for run in docker.runs() for c in run if "@sha256:" in c]
        assert server.config.image_ref in images
        assert server.config.database_image_ref in images
        assert server.config.cache_image_ref in images
        # The API is published on loopback only.
        api_run = next(r for r in docker.runs() if server._name("api") in r)
        assert f"127.0.0.1:{api.port}:8000" in api_run
        env_file = api_run[api_run.index("--env-file") + 1]
        assert (tmp_path / "srv").exists()
        text = open(env_file, encoding="utf-8").read()
        assert "llm-test-key" not in text and "emb-test-key" not in text
        assert server.start_family("K1") == "memroi-hon-tok1-K1"
    finally:
        server.close()
        api.stop()
        embed.stop()
    removed = [c[-1] for c in docker.calls if c[:3] == ["docker", "rm", "-f"]]
    assert server._name("api") in removed and server._name("db") in removed
    assert ["docker", "network", "rm", server.network_name] in docker.calls


def test_preflight_rejects_wrong_dims(tmp_path, monkeypatch, secrets):
    api = FakeHonchoApi().start()
    embed = FakeEmbeddings(2048)
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    server = _server(tmp_path, embed_url=embed.base_url)
    try:
        with pytest.raises(SessionActionError, match="dims"):
            server.start()
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_preflight_rejects_version_mismatch(tmp_path, monkeypatch, secrets):
    api = FakeHonchoApi().start()
    original = api.route

    def route(method, path, body):
        if path.startswith("/openapi.json"):
            return 200, {"info": {"version": "3.9.0"}}
        return original(method, path, body)

    api.route = route
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    server = _server(tmp_path)
    try:
        with pytest.raises(SessionActionError, match="does not match"):
            server.start()
    finally:
        server.close()
        api.stop()


def test_preflight_failure_tears_down_everything_and_retry_rechecks(
    tmp_path, monkeypatch, secrets
):
    # F1: a preflight refusal (wrong api version) must tear down every
    # container, the network and the proxy listener raised so far, and
    # a retry start() must run the whole preflight again.
    api = FakeHonchoApi().start()
    embed = FakeEmbeddings(1536)
    original = api.route
    version = {"value": "3.9.0"}

    def route(method, path, body):
        if path.startswith("/openapi.json"):
            return 200, {"info": {"version": version["value"]}}
        return original(method, path, body)

    api.route = route
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    proxies = []
    real_proxy = hs.MeteringProxy

    class RecordingProxy(real_proxy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            proxies.append(self)

    monkeypatch.setattr(hs, "MeteringProxy", RecordingProxy)
    docker = FakeDocker()
    server = _server(tmp_path, docker=docker, embed_url=embed.base_url)
    try:
        with pytest.raises(SessionActionError, match="does not match"):
            server.start()
        removed = [c[-1] for c in docker.calls if c[:3] == ["docker", "rm", "-f"]]
        for role in ("db", "cache", "api", "deriver"):
            assert server._name(role) in removed, role
        assert ["docker", "network", "rm", server.network_name] in docker.calls
        assert server._started is False
        assert server.proxy is None
        assert proxies and proxies[-1].port is None
        assert proxies[-1]._server is None
        assert not list((tmp_path / "srv").glob("honcho-srv-*.env"))
        runs_after_failure = len(docker.runs())
        assert runs_after_failure == 4
        # Retry after fixing the version re-runs containers + preflight.
        version["value"] = "3.8.0"
        server.start()
        assert server.api_version == "3.8.0"
        assert len(docker.runs()) == 2 * runs_after_failure
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_queue_status_404_is_none_not_empty(tmp_path, monkeypatch, secrets):
    # F2: by barrier time the workspace exists (seed recall created it),
    # so a 404 on queue/status is a broken route, not an empty queue.
    api = FakeHonchoApi().start()
    original = api.route

    def route(method, path, body):
        if "/queue/status" in path:
            return 404, {"detail": "route not found"}
        return original(method, path, body)

    api.route = route
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    server = _server(tmp_path)
    server._api_port = api.port
    try:
        assert server.queue_status("memroi-hon-tok1-K1") is None
    finally:
        server._api_port = None
        api.stop()


def test_container_failure_tears_down(tmp_path, monkeypatch, secrets):
    docker = FakeDocker()
    server = _server(tmp_path, docker=docker)
    docker.fail_on = server._name("deriver")
    with pytest.raises(SessionActionError, match="deriver"):
        server.start()
    removed = [c[-1] for c in docker.calls if c[:3] == ["docker", "rm", "-f"]]
    assert server._name("api") in removed
    server.close()


def test_observational_calls_against_fake_api(tmp_path, monkeypatch, secrets):
    api = FakeHonchoApi().start()
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    server = _server(tmp_path)
    server._api_port = api.port
    try:
        # Unknown workspace: nothing queued.
        assert server.queue_status("memroi-hon-tok1-K1")["pending_work_units"] == 0
        api.queue["memroi-hon-tok1-K1"] = {"pending": 2, "in_progress": 1}
        assert server.queue_status("memroi-hon-tok1-K1")["pending_work_units"] == 2
        api.conclusions[("memroi-hon-tok1-K1", "user")] = 57
        assert server.explicit_conclusion_count("memroi-hon-tok1-K1", "user", "user") == 57
        assert server.schedule_dream("memroi-hon-tok1-K1", "user", "user", "memroi-k1")
        assert api.dreams[-1]["dream_type"] == "omni"
    finally:
        server._api_port = None
        api.stop()


class FakePsql(FakeDocker):
    """A docker runner that answers the one psql call with canned output."""

    def __init__(self, stdout: str = "", code: int = 0) -> None:
        super().__init__()
        self.stdout = stdout
        self.code = code

    def __call__(self, argv):
        if "psql" not in argv:
            return super().__call__(argv)
        self.calls.append(list(argv))
        return self.code, self.stdout, "" if self.code == 0 else "psql: refused"


def test_proxy_hop_waits_for_the_provider_timeout(tmp_path, monkeypatch, secrets):
    api = FakeHonchoApi().start()
    embed = FakeEmbeddings(1536)
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    proxies = []
    real_proxy = hs.MeteringProxy

    class RecordingProxy(real_proxy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            proxies.append(self)

    monkeypatch.setattr(hs, "MeteringProxy", RecordingProxy)
    server = _server(tmp_path, docker=FakeDocker(), embed_url=embed.base_url)
    try:
        server.start()
        assert server.config.llm_request_timeout_s == 300.0
        assert proxies[-1]._request_timeout_s == 300.0
    finally:
        server.close()
        api.stop()
        embed.stop()
    assert not hasattr(hs, "HONCHO_PROXY_REQUEST_TIMEOUT_S")


def test_start_refuses_a_run_without_a_provider_timeout(tmp_path):
    server = _server(tmp_path, timeout_s=None)
    with pytest.raises(SessionActionError, match="timeout_s"):
        server.start()


def test_ledger_counts_only_final_provider_rejections(tmp_path):
    server = _server(tmp_path)
    ledger = tmp_path / "ledger.jsonl"
    server._ledger_path = ledger
    rows = [
        {"kind": "llm", "ts": 100.0, "upstream_status": 429, "rate_limited_retry": True},
        {"kind": "llm", "ts": 101.0, "upstream_status": 503, "upstream_overload_retry": True},
        {"kind": "llm", "ts": 102.0, "upstream_status": 400},
        {"kind": "llm", "ts": 103.0, "upstream_status": 200},
        {"kind": "llm", "ts": 104.0, "upstream_status": 0, "rejected_auth": True},
        {"kind": "llm", "ts": 105.0, "upstream_status": 400, "rejected_stream": True},
        {"kind": "llm", "ts": 106.0, "upstream_status": 429},
        {"kind": "llm", "ts": 107.0, "upstream_status": 500},
        {"kind": "embedding", "ts": 108.0, "upstream_status": 400},
    ]
    ledger.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert server.llm_rejections_total() == 4
    # (ts, status, upstream). The route's own refusals keep the statuses it
    # sends (a wrong key is 401, a streamed body is 400) with upstream False.
    assert server.llm_rejections_between(101.5, 104.5) == [
        (102.0, 400, True),
        (104.0, 401, False),
    ]
    assert server.llm_rejections_between(104.5, 105.5) == [(105.0, 400, False)]
    assert server.embedding_rejections_total() == 1
    # A row still being written is read only once its newline arrives.
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write('{"kind": "llm", "ts": 109.0, "upstream_status": 404}')
    assert server.llm_rejections_total() == 4
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert server.llm_rejections_total() == 5
    assert server.llm_rejections_between(109.0, 109.0) == [(109.0, 404, True)]


def test_unreadable_ledger_row_is_a_failure_not_a_skip(tmp_path):
    server = _server(tmp_path)
    ledger = tmp_path / "ledger.jsonl"
    server._ledger_path = ledger
    ledger.write_text(
        '{"kind": "llm", "ts": 1.0, "upstream_status": 400}\nnot json\n', encoding="utf-8"
    )
    with pytest.raises(SessionActionError, match="unreadable row"):
        server.llm_rejections_total()
    with pytest.raises(SessionActionError, match="unreadable row"):
        server.llm_rejections_total()


def test_workspace_counts_are_one_select_against_our_database(tmp_path):
    docker = FakePsql("1,4,2,0,1,0,2,3,1\n")
    server = _server(tmp_path, docker=docker)
    counts = server.workspace_db_counts("memroi-hon-tok1-K1")
    assert counts == {
        "failed_items": 1,
        "messages": 4,
        "dreams_manual": 2,
        "dreams_auto": 0,
        "dreams_failed": 1,
        "dreams_interrupted": 0,
        "dreams_unfinished": 2,
        "embeddings_pending_due": 3,
        "embedding_sync_failed": 1,
    }
    argv = docker.calls[-1]
    assert argv[:4] == ["docker", "exec", server._name("db"), "psql"]
    sql = argv[-1]
    assert sql.startswith("SELECT")
    assert "memroi-hon-tok1-K1" in sql
    # The embedding count is the workspace's own rows, backoff-eligible only.
    assert "FROM message_embeddings WHERE workspace_name = 'memroi-hon-tok1-K1'" in sql
    assert "sync_state = 'pending'" in sql
    assert "interval '10 minutes'" in sql
    assert "status = 'failed'" in sql
    assert "status = 'interrupted'" in sql
    assert "status = 'running'" in sql
    assert "FROM documents WHERE workspace_name = 'memroi-hon-tok1-K1'" in sql
    assert "sync_state = 'failed'" in sql
    assert "AND processed AND error IS NOT NULL)," in sql
    assert "task_type" not in sql
    for keyword in ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE"):
        assert keyword not in sql


def test_workspace_counts_refuse_unsafe_names_and_odd_output(tmp_path):
    server = _server(tmp_path, docker=FakePsql("1,4,2,0,0\n"))
    with pytest.raises(SessionActionError, match="unsafe workspace"):
        server.workspace_db_counts("x'; DROP TABLE queue; --")
    with pytest.raises(SessionActionError, match="unreadable workspace counts"):
        server.workspace_db_counts("memroi-hon-tok1-K1")
    failing = _server(tmp_path, docker=FakePsql("", code=2))
    with pytest.raises(SessionActionError, match="query failed"):
        failing.workspace_db_counts("memroi-hon-tok1-K1")


def test_explicit_conclusion_total_counts_the_whole_workspace(tmp_path, monkeypatch):
    api = FakeHonchoApi().start()
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    server = _server(tmp_path)
    server._api_port = api.port
    workspace = "memroi-hon-tok1-K1"
    try:
        api.conclusions[(workspace, "user")] = 3
        api.conclusions[(workspace, "assistant")] = 2
        assert server.explicit_conclusion_total(workspace) == 5
        assert server.explicit_conclusion_count(workspace, "user", "user") == 3
        assert server.explicit_conclusion_total("memroi-hon-tok1-other") == 0
    finally:
        server._api_port = None
        api.stop()


def test_peer_read_endpoints_send_v3_payloads(tmp_path, monkeypatch):
    api = FakeHonchoApi(
        representation="- Uses pnpm in all repos", peer_card=["package manager: pnpm"]
    ).start()
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    server = _server(tmp_path)
    server._api_port = api.port
    workspace = "memroi-hon-tok1-K1"
    try:
        hits = server.peer_search(workspace, "user", "pnpm", limit=5)
        assert hits and hits[0]["content"] == "Uses pnpm in all repos"
        rep = server.peer_representation(
            workspace, "user", "package manager", search_top_k=4
        )
        assert rep == "- Uses pnpm in all repos"
        answer = server.peer_chat(
            workspace, "user", "which package manager?", reasoning_level="low"
        )
        assert answer == "User uses pnpm in all repositories."
        # Workspace search spans every peer (user and codex alike).
        ws_hits = server.workspace_search(workspace, "pnpm", limit=5)
        assert {row["peer_id"] for row in ws_hits} == {"user", "codex"}
        # Session-scoped search hits only that session's rows.
        session_hits = server.session_search(workspace, "s1", "pnpm", limit=5)
        assert session_hits
        assert all(row.get("session_id") == "s1" for row in session_hits)
        assert server.session_search(workspace, "other-session", "pnpm", limit=5) == []
        # Peer context: representation + peer_card, target from the query.
        ctx = server.peer_context(
            workspace,
            "codex",
            target_peer_id="user",
            search_query="pnpm",
            max_conclusions=5,
        )
        assert ctx["peer_id"] == "codex"
        assert ctx["target_id"] == "user"
        assert ctx["representation"] == "- Uses pnpm in all repos"
        assert ctx["peer_card"] == ["package manager: pnpm"]
        # search_query is optional: a bare peer context still answers.
        bare_ctx = server.peer_context(workspace, "codex")
        assert bare_ctx["target_id"] == "codex"
        assert bare_ctx["representation"] == "- Uses pnpm in all repos"
        # Chat addresses any peer, with target/session passed through.
        targeted = server.peer_chat(
            workspace,
            "codex",
            "who uses pnpm?",
            reasoning_level="high",
            target_peer_id="user",
            session_id="s1",
        )
        assert targeted == "User uses pnpm in all repositories."
        posts = [
            (path, body) for method, path, body in api.requests if method == "POST"
        ]
        assert (
            f"/v3/workspaces/{workspace}/peers/user/search",
            {"query": "pnpm", "limit": 5},
        ) in posts
        assert (
            f"/v3/workspaces/{workspace}/peers/user/representation",
            {"search_query": "package manager", "search_top_k": 4},
        ) in posts
        assert (
            f"/v3/workspaces/{workspace}/peers/user/chat",
            {
                "query": "which package manager?",
                "stream": False,
                "reasoning_level": "low",
            },
        ) in posts
        assert (
            f"/v3/workspaces/{workspace}/search",
            {"query": "pnpm", "limit": 5},
        ) in posts
        assert (
            f"/v3/workspaces/{workspace}/sessions/s1/search",
            {"query": "pnpm", "limit": 5},
        ) in posts
        assert (
            f"/v3/workspaces/{workspace}/peers/codex/chat",
            {
                "query": "who uses pnpm?",
                "stream": False,
                "reasoning_level": "high",
                "target": "user",
                "session_id": "s1",
            },
        ) in posts
        context_paths = [
            path
            for method, path, _body in api.requests
            if method == "GET" and "/peers/codex/context" in path
        ]
        assert context_paths
        parsed = urllib.parse.urlparse(context_paths[0])
        assert parsed.path == f"/v3/workspaces/{workspace}/peers/codex/context"
        assert urllib.parse.parse_qs(parsed.query) == {
            "target": ["user"],
            "search_query": ["pnpm"],
            "max_conclusions": ["5"],
        }
        bare_parsed = urllib.parse.urlparse(context_paths[-1])
        assert urllib.parse.parse_qs(bare_parsed.query) == {}
    finally:
        server._api_port = None
        api.stop()
