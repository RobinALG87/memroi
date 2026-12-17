"""Offline tests for the Loom server lifecycle (fake docker, fake API).

The Docker runner is faked (argv recording; ``loom mint-token`` answers
a synthetic JWT), a loopback HTTP fake serves the observational
endpoints, and the embedding preflight runs against the real metering
proxy pointed at a fake embeddings upstream. No real containers.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import loom_server as ls  # noqa: E402
from harness.loom_backend import validate_loom_config  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402

FAKE_JWT = "aaa.bbb.ccc"


class FakeDocker:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.fail_contains: str | None = None

    def __call__(self, argv):
        argv = list(argv)
        self.calls.append(argv)
        if self.fail_contains and self.fail_contains in argv:
            return 1, "", "boom"
        if "exec" in argv and "mint-token" in argv:
            return 0, FAKE_JWT + "\n", ""
        return 0, "", ""

    def runs(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["docker", "run"]]

    def execs(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["docker", "exec"]]


class RaisingDocker(FakeDocker):
    """Raises on `docker rm` of the loom server container."""

    def __call__(self, argv):
        argv = list(argv)
        if argv[:2] == ["docker", "rm"] and any("srv" in a for a in argv):
            self.calls.append(argv)
            raise RuntimeError("rm boom")
        return super().__call__(argv)


class FakeLoomApi:
    """Loopback fake of health / workers.status / extraction_status."""

    def __init__(self, *, version="1.4.2", effective=True, status_body=None) -> None:
        self.version = version
        self.effective = effective
        self.status_body = status_body or {"batches": [], "pending": 0, "failed": 0}
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def _send(self, code, payload):
                raw = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                outer.requests.append(
                    {
                        "method": "GET",
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                    }
                )
                if self.path.startswith("/v1/health/ready"):
                    self._send(200, {"ready": True, "checks": {}})
                elif self.path.startswith("/v1/health"):
                    self._send(200, {"status": "ok", "version": outer.version})
                elif self.path.startswith("/v1/admin/workers.status"):
                    self._send(
                        200,
                        {
                            "workers": {
                                "extraction_queue": {
                                    "enabled": True,
                                    "effective": outer.effective,
                                    "interval_seconds": 15,
                                }
                            },
                            "store": {},
                        },
                    )
                else:
                    self._send(404, {})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                outer.requests.append(
                    {
                        "method": "POST",
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "body": body.decode("utf-8", "replace"),
                    }
                )
                if self.path.startswith("/v1/memory.extraction_status"):
                    self._send(200, outer.status_body)
                else:
                    self._send(404, {})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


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
                            {
                                "object": "embedding",
                                "index": 0,
                                "embedding": [0.1] * outer.dims,
                            }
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


def _resolved(tmp_path: Path, *, embed_url: str):
    """Shipped template resolved against a tmp plugin checkout skeleton."""

    repo = tmp_path / "loom-checkout"
    ch_cfg = repo / "deploy" / "clickhouse-config"
    ch_cfg.mkdir(parents=True)
    for name in (
        "lemmatizers.xml",
        "keeper.xml",
        "access_control.xml",
        "system_logs.xml",
        "nlp_user_settings.xml",
    ):
        (ch_cfg / name).write_text("<clickhouse/>\n", encoding="utf-8")
    (ch_cfg / "named_collections.xml.template").write_text(
        "<clickhouse/>\n", encoding="utf-8"
    )
    (repo / "deploy" / "lemmagen3").mkdir(parents=True)
    (repo / "deploy" / "lemmagen3" / "en.bin").write_bytes(b"x")
    plugin_root = repo / "integrations" / "codex-plugin"
    (plugin_root / "hooks").mkdir(parents=True)
    (plugin_root / "hooks" / "hooks.json").write_text("{}\n", encoding="utf-8")
    for script in (
        "loom-session-start.mjs",
        "loom-run.mjs",
        "loom-capture.mjs",
        "loom-conversation.mjs",
        "loom-session-memory.mjs",
    ):
        (plugin_root / "hooks" / script).write_text("// fake\n", encoding="utf-8")

    raw = json.loads((ROOT / "configs" / "loom.json").read_text(encoding="utf-8"))
    raw["plugin"]["root"] = str(plugin_root)
    raw["plugin"]["hooks_json_sha256"] = hashlib.sha256(
        (plugin_root / "hooks" / "hooks.json").read_bytes()
    ).hexdigest()
    raw["plugin"]["file_sha256"] = {
        f"hooks/{name}": hashlib.sha256(
            (plugin_root / "hooks" / name).read_bytes()
        ).hexdigest()
        for name in (
            "loom-session-start.mjs",
            "loom-run.mjs",
            "loom-capture.mjs",
            "loom-conversation.mjs",
            "loom-session-memory.mjs",
        )
    }
    raw["server"]["clickhouse_config"]["file_sha256"] = {
        rel: hashlib.sha256((repo / rel).read_bytes()).hexdigest()
        for rel in (
            "deploy/clickhouse-config/lemmatizers.xml",
            "deploy/clickhouse-config/keeper.xml",
            "deploy/clickhouse-config/access_control.xml",
            "deploy/clickhouse-config/system_logs.xml",
            "deploy/clickhouse-config/nlp_user_settings.xml",
            "deploy/clickhouse-config/named_collections.xml.template",
            "deploy/lemmagen3/en.bin",
        )
    }
    raw["embedding"]["upstream_base_url"] = embed_url
    resolved = validate_loom_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )
    return dataclasses.replace(
        resolved,
        limits=dataclasses.replace(resolved.limits, startup_timeout_s=5),
    )


@pytest.fixture
def secrets(monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "llm-test-key")
    monkeypatch.setenv("LEDGERMIND_INFERENCE_TOKEN", "emb-test-key")


def _server(tmp_path, resolved, docker, api: FakeLoomApi, monkeypatch):
    monkeypatch.setattr(ls, "_free_port", lambda: api.port)
    return ls.LoomServer(
        resolved,
        workdir=tmp_path / "srv",
        run_token="tok1",
        docker_runner=docker,
        sleep_fn=lambda _s: None,
        http_timeout_s=5.0,
    )


def test_start_order_env_files_and_preflight(tmp_path, monkeypatch, secrets) -> None:
    embed = FakeEmbeddings(2048)
    api = FakeLoomApi()
    docker = FakeDocker()
    server = _server(
        tmp_path,
        _resolved(tmp_path, embed_url=embed.base_url),
        docker,
        api,
        monkeypatch,
    )
    try:
        server.start()
        assert server.writer_token == FAKE_JWT
        assert server.admin_token == FAKE_JWT
        assert server.api_version == "1.4.2"

        kinds = []
        for call in docker.calls:
            if call[:3] == ["docker", "network", "create"]:
                kinds.append("network")
            elif call[:2] == ["docker", "run"]:
                image = call[-1]
                kinds.append(
                    "ch"
                    if "clickhouse-server" in image
                    else "extractor"
                    if "loom-extractor" in image
                    else "loom"
                )
            elif call[:2] == ["docker", "exec"] and "clickhouse-client" in call:
                kinds.append("ch-ready")
            elif "mint-token" in call:
                kinds.append("mint")
        assert kinds[:2] == ["network", "network"]
        assert kinds[2:] == ["ch", "ch-ready", "loom", "extractor", "mint", "mint"], (
            kinds
        )

        runs = docker.runs()
        srv_run = next(
            c
            for c in runs
            if "loom:1.4.2" in c[-1]
            or c[-1].endswith(
                "@sha256:4996cffae155d37d8b4bad7a156bf440b3b1fd6e2f455fb4ce241c9da9485d71"
            )
        )
        assert "-p" in srv_run
        port_arg = srv_run[srv_run.index("-p") + 1]
        assert port_arg.startswith(f"127.0.0.1:{api.port}:7777")
        ch_run = next(c for c in runs if "clickhouse-server" in c[-1])
        assert "-p" not in ch_run
        ext_run = next(c for c in runs if "loom-extractor" in c[-1])
        assert "-p" not in ext_run
        assert "--read-only" in ext_run and "ALL" in ext_run

        env_texts = [p.read_text(encoding="utf-8") for p in server._env_files]
        joined = "\n".join(env_texts)
        assert "LOOM_MODE=memory" not in joined  # plugin-side knob, not server env
        assert "LOOM_CODE_INTEL_ENABLED=false" in joined
        assert "LOOM_ADOPTION_TELEMETRY_ENABLED=false" in joined
        assert "LOOM_LLM_PROVIDER=local" in joined
        # Conflict resolver explicitly on the run model (never empty,
        # never disabled): the empty value sent model="" upstream.
        assert "LOOM_CONFLICT_RESOLVER_MODEL=muse-ember-1.1" in joined
        assert "LOOM_MEMORY_CONFLICT_RESOLVER_ENABLED" not in joined
        assert "LOOM_OPENAI_BASE_URL=http://host.docker.internal:" in joined
        assert "LOOM_ANTHROPIC_BASE_URL=http://host.docker.internal:" in joined
        assert "LOOM_EMBEDDING_PROVIDER=compatible" in joined
        assert "LOOM_EMBEDDING_DIM=2048" in joined
        assert "llm-test-key" not in joined
        assert "emb-test-key" not in joined
        assert server.proxy is not None
        # The dummy proxy key never lands in env files (token file only).
        assert server.proxy.client_api_key not in joined
        token_files = [
            p.read_text(encoding="utf-8").strip() for p in server._extra_files
        ]
        assert server.proxy.client_api_key in token_files
        for path in server._env_files:
            assert path.stat().st_mode & 0o777 == 0o600
        # Container-mounted files are readable by the container user
        # inside the 0700 workdir (phase-A smoke regression).
        for path in server._extra_files:
            assert path.stat().st_mode & 0o777 == 0o644

        # Observational calls carry the minted tokens, never the dummy key.
        workers_req = next(r for r in api.requests if "workers.status" in r["path"])
        assert workers_req["auth"] == f"Bearer {FAKE_JWT}"
        # Embedding preflight went through the proxy with float encoding.
        assert embed.bodies and embed.bodies[0]["encoding_format"] == "float"
    finally:
        server.close()
        api.stop()
        embed.stop()
    # close() removed containers/networks and every env/token file exactly once.
    rms = [c for c in docker.calls if c[:2] == ["docker", "rm"]]
    assert len(rms) == 3
    assert server._env_files == [] and server._extra_files == []
    calls_after = len(docker.calls)
    server.close()
    assert len(docker.calls) == calls_after


def test_start_family_namespace_and_viewer_token(
    tmp_path, monkeypatch, secrets
) -> None:
    embed = FakeEmbeddings(2048)
    api = FakeLoomApi()
    docker = FakeDocker()
    server = _server(
        tmp_path,
        _resolved(tmp_path, embed_url=embed.base_url),
        docker,
        api,
        monkeypatch,
    )
    try:
        server.start()
        ns = server.start_family("E2/foo bar")
        assert ns == "memroi-loom-tok1-E2_foo_bar"
        assert server.namespace_for("E2/foo bar") == ns
        token = server.family_viewer_token("E2/foo bar")
        assert token == FAKE_JWT
        mint_calls = [c for c in docker.execs() if "mint-token" in c]
        viewer_mint = mint_calls[-1]
        assert f"{ns}=viewer" in viewer_mint
        # Cached: a second lookup does not mint again.
        server.family_viewer_token("E2/foo bar")
        assert len([c for c in docker.execs() if "mint-token" in c]) == len(mint_calls)
        assert (
            server.mcp_url()
            == f"http://127.0.0.1:{api.port}/mcp?toolset=readonly&mode=memory"
        )
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_preflight_rejects_unhealthy_worker(tmp_path, monkeypatch, secrets) -> None:
    embed = FakeEmbeddings(2048)
    api = FakeLoomApi(effective=False)
    docker = FakeDocker()
    server = _server(
        tmp_path,
        _resolved(tmp_path, embed_url=embed.base_url),
        docker,
        api,
        monkeypatch,
    )
    try:
        with pytest.raises(SessionActionError, match="extraction_queue"):
            server.start()
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_preflight_rejects_wrong_embedding_dims(tmp_path, monkeypatch, secrets) -> None:
    embed = FakeEmbeddings(512)
    api = FakeLoomApi()
    docker = FakeDocker()
    server = _server(
        tmp_path,
        _resolved(tmp_path, embed_url=embed.base_url),
        docker,
        api,
        monkeypatch,
    )
    try:
        with pytest.raises(SessionActionError, match="dims"):
            server.start()
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_preflight_rejects_broken_extraction_status_shape(
    tmp_path, monkeypatch, secrets
) -> None:
    embed = FakeEmbeddings(2048)
    api = FakeLoomApi(status_body={"batches": "nope", "pending": 0, "failed": 0})
    docker = FakeDocker()
    server = _server(
        tmp_path,
        _resolved(tmp_path, embed_url=embed.base_url),
        docker,
        api,
        monkeypatch,
    )
    try:
        with pytest.raises(SessionActionError, match="extraction_status"):
            server.start()
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_preflight_rejects_version_mismatch(tmp_path, monkeypatch, secrets) -> None:
    embed = FakeEmbeddings(2048)
    api = FakeLoomApi(version="1.9.9")
    docker = FakeDocker()
    server = _server(
        tmp_path,
        _resolved(tmp_path, embed_url=embed.base_url),
        docker,
        api,
        monkeypatch,
    )
    try:
        with pytest.raises(SessionActionError, match="api version"):
            server.start()
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_observational_calls_against_fake_api(tmp_path, monkeypatch, secrets) -> None:
    embed = FakeEmbeddings(2048)
    api = FakeLoomApi(
        status_body={
            "batches": [{"queue_id": "q1", "status": "done"}],
            "pending": 0,
            "failed": 0,
        }
    )
    docker = FakeDocker()
    server = _server(
        tmp_path,
        _resolved(tmp_path, embed_url=embed.base_url),
        docker,
        api,
        monkeypatch,
    )
    try:
        server.start()
        body = server.extraction_status(
            {
                "org": "memroi",
                "namespace": "ns",
                "agent": "memroi-loom",
                "session_id": "s1",
                "bogus": "drop-me",
            }
        )
        assert body["pending"] == 0
        sent = json.loads(api.requests[-1]["body"])
        assert "bogus" not in sent
        assert sent["session_id"] == "s1"
        workers = server.workers_status()
        assert workers["workers"]["extraction_queue"]["effective"] is True
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_clickhouse_config_tamper_fails_start(tmp_path, monkeypatch, secrets) -> None:
    embed = FakeEmbeddings(2048)
    api = FakeLoomApi()
    docker = FakeDocker()
    resolved = _resolved(tmp_path, embed_url=embed.base_url)
    # Tamper with a pinned ClickHouse config after resolution.
    keeper = Path(resolved.plugin_repo_root) / "deploy" / "clickhouse-config" / "keeper.xml"
    keeper.write_text("<clickhouse><tampered/></clickhouse>\n", encoding="utf-8")
    server = _server(tmp_path, resolved, docker, api, monkeypatch)
    try:
        with pytest.raises(SessionActionError, match="does not match"):
            server.start()
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_close_survives_docker_rm_failure_and_still_cleans_up(
    tmp_path, monkeypatch, secrets
) -> None:
    embed = FakeEmbeddings(2048)
    api = FakeLoomApi()
    docker = RaisingDocker()
    server = _server(tmp_path, _resolved(tmp_path, embed_url=embed.base_url), docker, api, monkeypatch)
    try:
        server.start()
        env_files = list(server._env_files)
        extra_files = list(server._extra_files)
        assert env_files and extra_files
        server.close()  # must not raise despite the rm failure
        assert server.closed is True
        assert server.proxy is None
        for path in [*env_files, *extra_files]:
            assert not path.exists(), path
        rms = [c for c in docker.calls if c[:2] == ["docker", "rm"]]
        # Server rm raised, but extractor + clickhouse removals still ran.
        assert len(rms) == 3
        net_rms = [
            c for c in docker.calls if c[:3] == ["docker", "network", "rm"]
        ]
        assert len(net_rms) == 2
        calls_after = len(docker.calls)
        server.close()
        assert len(docker.calls) == calls_after
    finally:
        api.stop()
        embed.stop()
