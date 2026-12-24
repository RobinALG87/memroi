"""Provider egress routing wiring tests.

The benchmark is the network balancer for all provider traffic: in a
live run with provider_rpm/provider_tpm set, the runner client
(agent/judge), mem0 extraction and the LedgerMind core generation
client are pointed at local MeteringProxy instances that share ONE
run-wide token bucket, and their in-process client limiters are
disabled. These tests pin the wiring: resolved base_urls after
routing, upstream preservation inside the proxies, auth substitution,
and limiter identity at every consumer site.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import graphiti_backend as gb  # noqa: E402
from harness import langmem_backend as lgb  # noqa: E402
from harness import ledgermind_backend as lmb  # noqa: E402
from harness import mem0_oss_backend as mob  # noqa: E402
from harness import reme_backend as rb  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.metering_proxy import GatewayProxy  # noqa: E402
from harness.reme_server import REME_PROXY_REQUEST_TIMEOUT_S, RemeShardServer  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402
from harness.session_action_judge import make_live_semantic_judge  # noqa: E402
from harness.session_action_providers import (  # noqa: E402
    BudgetGuard,
    ProviderQuotaLimiter,
)
from tools import run_session_baselines as runner  # noqa: E402

ORIGINAL_UPSTREAM = "https://api.meta.ai/v1"
RUNNER_KEY = "runner-key-for-test-only"
MEM0_KEY = "mem0-key-for-test-only"
CORE_KEY = "core-key-for-test-only"


class FakeUpstream(BaseHTTPRequestHandler):
    seen_auth: list[str] = []
    seen_bodies: list[dict] = []

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        type(self).seen_auth.append(self.headers.get("Authorization") or "")
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            type(self).seen_bodies.append(json.loads(raw or b"{}"))
        except ValueError:
            type(self).seen_bodies.append({})
        payload = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def upstream():
    FakeUpstream.seen_auth = []
    FakeUpstream.seen_bodies = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _post_url(url: str, key: str):
    request = urllib.request.Request(
        url,
        data=json.dumps(
            {"model": "muse-ember-1.1", "messages": [{"role": "user", "content": "hi"}]}
        ).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def _mem0_raw() -> dict:
    return {
        "schema_version": 1,
        "llm": {
            "provider": "openai",
            "model": "muse-ember-1.1",
            "base_url": None,
            "temperature": 0.0,
            "api_key_env": "TEST_EGRESS_MEM0_KEY",
            "api_key_token_file": None,
        },
        "embedder": {
            "provider": "openai",
            "base_url": "http://127.0.0.1:8766/v1",
            "model": "test-embed",
            "dimensions": 4,
            "api_key_env": None,
            "api_key_token_file": None,
        },
        "reranker": {"mode": "off", "base_url": None, "model": None},
        "vector_store": {
            "provider": "qdrant",
            "collection_name": "memroi_test",
            "path": None,
        },
        "history_db_path": None,
        "ingest": {
            "rounds_per_add": 1,
            "max_messages_per_add": None,
            "max_rendered_benchmark_tokens_per_add": 3500,
        },
        "limits": {
            "max_add_calls_per_family": 240,
            "max_add_calls_per_run": 2000,
            "timeout_s": 300,
            "add_max_retries": 0,
            "search_max_retries": 2,
        },
    }


def _ledgermind_raw() -> dict:
    return {
        "schema_version": 1,
        "hook_binary": sys.executable,
        "local_python": sys.executable,
        "core_binary": None,
        "generation": {
            "profile": "memory_write_v5",
            "model": None,
            "base_url": None,
            "route": None,
            "reasoning_effort": "minimal",
            "max_output_tokens": 16384,
            "api_key_env": "TEST_EGRESS_CORE_KEY",
            "api_key_token_file": None,
        },
        "embedding": {
            "endpoint": "http://127.0.0.1:8766/v1",
            "model": "nemotron-3-embed-1b-bf16",
            "dimensions": 2048,
            "api_key_env": None,
            "api_key_token_file": None,
            "batch_size": 32,
            "max_concurrency": 16,
            "max_wait_seconds": 0.05,
            "timeout_seconds": 120,
            "max_retries": 0,
        },
        "reranker": {
            "endpoint": "http://127.0.0.1:8768/rerank",
            "model": "Qwen/Qwen3-Reranker-0.6B",
            "api_key_env": None,
            "api_key_token_file": None,
            "timeout_seconds": 30,
            "soft_budget": 4096,
            "selection_policy": "adaptive_k",
        },
        "resolution_decision": "decision",
        "resolution_decision_api_key_env": "TEST_EGRESS_RES_KEY",
        "resolution_decision_api_key_token_file": None,
        "generation_concurrency": 50,
        "semantic_language": "en",
        "limits": {
            "max_rounds_per_probe": 240,
            "max_rounds_per_run": 4000,
            "terminal_timeout_s": 5,
            "probe_deadline_s": 10,
            "poll_interval_s": 0.01,
            "hook_timeout_s": 5,
            "startup_timeout_s": 5,
            "drain_timeout_s": 5,
        },
    }


def _resolved_mem0():
    return mob.validate_mem0_config(_mem0_raw(), run_base_url=ORIGINAL_UPSTREAM)


def _resolved_ledgermind():
    return lmb.validate_ledgermind_config(
        _ledgermind_raw(),
        run_base_url=ORIGINAL_UPSTREAM,
        run_model="muse-ember-1.1",
        run_language="en",
    )


def _resolved_graphiti(llm_base_url: str):
    raw = json.loads((ROOT / "configs" / "graphiti.json").read_text(encoding="utf-8"))
    return gb.validate_graphiti_config(
        raw, run_base_url=llm_base_url, run_model="muse-ember-1.1"
    )


def test_apply_routing_points_clients_at_proxies_keeps_embeddings():
    mem0_cfg = _resolved_mem0()
    lm_cfg = _resolved_ledgermind()
    assert mem0_cfg.llm_base_url == ORIGINAL_UPSTREAM
    assert lm_cfg.generation_base_url == ORIGINAL_UPSTREAM
    config: dict = {
        "base_url": ORIGINAL_UPSTREAM,
        "_mem0_config": mem0_cfg,
        "_ledgermind_config": lm_cfg,
    }

    class _FakeGateway:
        @staticmethod
        def host_route_url(name: str) -> str:
            ports = {"runner": 41001, "ledgermind-core": 41001}
            return f"http://127.0.0.1:{ports[name]}/{name}/v1"

    runner._apply_provider_egress_routing(config, _FakeGateway(), True)  # type: ignore[arg-type]
    # Agent/judge client base_url -> gateway runner route (upstream
    # preserved inside the gateway route proxy).
    assert config["base_url"] == "http://127.0.0.1:41001/runner/v1"
    # mem0 LLM -> same runner route on the same single port; embedder untouched.
    assert config["_mem0_config"].llm_base_url == "http://127.0.0.1:41001/runner/v1"
    assert config["_mem0_config"].embedder_base_url == mem0_cfg.embedder_base_url
    # LedgerMind core generation -> gateway core route; embedding untouched.
    assert (
        config["_ledgermind_config"].generation_base_url
        == "http://127.0.0.1:41001/ledgermind-core/v1"
    )
    assert config["_ledgermind_config"].embedding_endpoint == lm_cfg.embedding_endpoint


def test_runner_route_proxy_forwards_via_gateway_and_accepts_mem0_key(
    tmp_path, upstream, monkeypatch
):
    monkeypatch.setenv("TEST_EGRESS_RUNNER_KEY", RUNNER_KEY)
    monkeypatch.setenv("TEST_EGRESS_MEM0_KEY", MEM0_KEY)
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    bucket = ProviderQuotaLimiter(rpm=150, tpm=3_000_000)
    config = {
        "base_url": base,
        "api_key_env": "TEST_EGRESS_RUNNER_KEY",
        "out_dir": str(tmp_path),
        "name": "egress-test",
        "input_rate_usd_per_million": 0.07,
        "cached_input_rate_usd_per_million": 0.002,
        "output_rate_usd_per_million": 0.35,
        "_mem0_config": _resolved_mem0(),
    }
    proxy = runner._make_runner_egress_route_proxy(config, bucket)
    gateway = GatewayProxy({"runner": proxy})
    gateway.start()
    try:
        assert proxy.limiter is bucket
        assert proxy.embedded is True and proxy.route_name == "runner"
        assert proxy.port == gateway.port
        assert proxy.host_base_url == gateway.host_route_url("runner")
        url = f"{gateway.host_route_url('runner')}/chat/completions"
        # Runner key and mem0 key both authenticate; upstream always
        # sees the runner proxy's substituted upstream key.
        for key in (RUNNER_KEY, MEM0_KEY):
            status, _body = _post_url(url, key)
            assert status == 200
        assert FakeUpstream.seen_auth == [f"Bearer {RUNNER_KEY}"] * 2
        assert proxy.snapshot()["llm_calls"] == 2
        assert (tmp_path / "egress-test" / "provider_proxy" / "ledger.jsonl").is_file()
    finally:
        gateway.stop()


def test_ledgermind_core_route_proxy_forwards_via_gateway(
    tmp_path, upstream, monkeypatch
):
    monkeypatch.setenv("TEST_EGRESS_CORE_KEY", CORE_KEY)
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    bucket = ProviderQuotaLimiter(rpm=150, tpm=3_000_000)
    lm_cfg = dataclasses.replace(_resolved_ledgermind(), generation_base_url=base)
    config = {
        "base_url": ORIGINAL_UPSTREAM,
        "out_dir": str(tmp_path),
        "name": "egress-test",
        "input_rate_usd_per_million": 0.07,
        "cached_input_rate_usd_per_million": 0.002,
        "output_rate_usd_per_million": 0.35,
        "_ledgermind_config": lm_cfg,
    }
    proxy = runner._make_ledgermind_core_route_proxy(config, bucket)
    gateway = GatewayProxy({"ledgermind-core": proxy})
    gateway.start()
    try:
        assert proxy.limiter is bucket
        assert proxy.route_name == "ledgermind-core"
        status, _body = _post_url(
            f"{gateway.host_route_url('ledgermind-core')}/chat/completions", CORE_KEY
        )
        assert status == 200
        assert FakeUpstream.seen_auth == [f"Bearer {CORE_KEY}"]
        assert (
            tmp_path / "egress-test" / "ledgermind_core_proxy" / "ledger.jsonl"
        ).is_file()
    finally:
        gateway.stop()


def test_resolve_run_limiter_precedence():
    bucket = ProviderQuotaLimiter(rpm=60)
    assert runner._resolve_run_limiter({}, None, bucket) is bucket
    fresh = runner._resolve_run_limiter({"provider_rpm": 60}, None, None)
    assert isinstance(fresh, ProviderQuotaLimiter)
    assert fresh is not bucket
    assert runner._resolve_run_limiter({}, None, None) is None
    disabled = ProviderQuotaLimiter()
    assert disabled.enabled is False


def test_judge_uses_passed_global_limiter(monkeypatch):
    monkeypatch.setenv("TEST_EGRESS_RUNNER_KEY", RUNNER_KEY)
    bucket = ProviderQuotaLimiter(rpm=60)
    config = {
        "model": "muse-ember-1.1",
        "base_url": ORIGINAL_UPSTREAM,
        "api_key_env": "TEST_EGRESS_RUNNER_KEY",
        "input_rate_usd_per_million": 0.07,
        "output_rate_usd_per_million": 0.35,
    }
    guard = BudgetGuard(max_calls=10, budget_cap_usd=3.0)
    judge = make_live_semantic_judge(config, guard, None, quota_limiter=bucket)
    assert judge.provider.quota_limiter is bucket
    disabled_judge = make_live_semantic_judge(
        config, guard, None, quota_limiter=ProviderQuotaLimiter()
    )
    assert disabled_judge.provider.quota_limiter.enabled is False


def test_make_reme_server_factory_receives_limiter(tmp_path):
    raw = json.loads((ROOT / "configs" / "reme.json").read_text(encoding="utf-8"))
    resolved = rb.validate_reme_config(
        raw, run_base_url=ORIGINAL_UPSTREAM, run_model="muse-ember-1.1"
    )
    captured: dict = {}

    def factory(resolved_config, **kwargs):
        captured["resolved"] = resolved_config
        captured.update(kwargs)
        return SimpleNamespace(proxy=None)

    bucket = ProviderQuotaLimiter(rpm=150)
    config = {"_reme_config": resolved, "_reme_server_factory": factory}
    runner._make_reme_server(
        config,
        run_token="egress-test",
        shard_index=3,
        workdir=tmp_path,
        limiter=bucket,
    )
    assert captured["limiter"] is bucket
    assert captured["shard_index"] == 3


def test_reme_shard_proxy_uses_finite_request_timeout(tmp_path, monkeypatch):
    # Per-shard ReMe proxies get a bounded timeout sized so a reply at
    # ReMe's shipped max_tokens=65536 (~520 s at the slowest observed
    # ~127 tok/s) is never cut by the harness; it equals the 900s
    # default the runner/core proxies keep.
    assert REME_PROXY_REQUEST_TIMEOUT_S == 900.0
    assert REME_PROXY_REQUEST_TIMEOUT_S >= rb.REME_FACTORY_MAX_TOKENS / 127.0
    monkeypatch.setenv("MODEL_API_KEY", RUNNER_KEY)
    token_file = tmp_path / "emb.token"
    token_file.write_text("emb-key-for-test\n", encoding="utf-8")
    raw = json.loads((ROOT / "configs" / "reme.json").read_text(encoding="utf-8"))
    resolved = rb.validate_reme_config(
        raw, run_base_url=ORIGINAL_UPSTREAM, run_model="muse-ember-1.1"
    )
    resolved = dataclasses.replace(
        resolved,
        llm_api_key_env="MODEL_API_KEY",
        llm_api_key_token_file=None,
        embedding_api_key_env=None,
        embedding_api_key_token_file=str(token_file),
    )
    server = RemeShardServer(
        resolved, shard_index=0, workdir=tmp_path / "shard-0", run_token="timeout-test"
    )
    try:
        server.start()
        assert server.proxy is not None
        assert server.proxy._request_timeout_s == REME_PROXY_REQUEST_TIMEOUT_S
    finally:
        server.close()


def test_reme_shard_registers_gateway_route(tmp_path, monkeypatch):
    # With a gateway, the shard proxy is embedded (no own listener),
    # registered as reme-s<i>, and its container base_url carries the
    # single gateway port + route prefix; timeout stays finite.
    monkeypatch.setenv("MODEL_API_KEY", RUNNER_KEY)
    token_file = tmp_path / "emb.token"
    token_file.write_text("emb-key-for-test\n", encoding="utf-8")
    raw = json.loads((ROOT / "configs" / "reme.json").read_text(encoding="utf-8"))
    resolved = rb.validate_reme_config(
        raw, run_base_url=ORIGINAL_UPSTREAM, run_model="muse-ember-1.1"
    )
    resolved = dataclasses.replace(
        resolved,
        llm_api_key_env="MODEL_API_KEY",
        llm_api_key_token_file=None,
        embedding_api_key_env=None,
        embedding_api_key_token_file=str(token_file),
    )
    bucket = ProviderQuotaLimiter(rpm=150)
    gateway = GatewayProxy()
    gateway.start()
    server = RemeShardServer(
        resolved,
        shard_index=2,
        workdir=tmp_path / "shard-2",
        run_token="gw-test",
        limiter=bucket,
        gateway=gateway,
    )
    try:
        server.start()
        assert server.proxy is not None
        assert server.proxy.embedded is True
        assert server.proxy.route_name == "reme-s2"
        assert server.proxy.limiter is bucket
        assert server.proxy._request_timeout_s == REME_PROXY_REQUEST_TIMEOUT_S
        assert server.proxy.port == gateway.port
        assert server.proxy.base_url == gateway.container_route_url("reme-s2")
        assert gateway.routes["reme-s2"] is server.proxy
    finally:
        server.close()
        gateway.stop()


def test_gateway_routes_share_one_port_identity(tmp_path, monkeypatch):
    # (d) one physical door: runner client, mem0 llm, ledgermind
    # generation and a ReMe shard route all carry the SAME port.
    import re as _re

    monkeypatch.setenv("TEST_EGRESS_RUNNER_KEY", RUNNER_KEY)
    monkeypatch.setenv("TEST_EGRESS_MEM0_KEY", MEM0_KEY)
    monkeypatch.setenv("TEST_EGRESS_CORE_KEY", CORE_KEY)
    bucket = ProviderQuotaLimiter(rpm=150, tpm=3_000_000)
    config: dict = {
        "base_url": ORIGINAL_UPSTREAM,
        "api_key_env": "TEST_EGRESS_RUNNER_KEY",
        "out_dir": str(tmp_path),
        "name": "egress-test",
        "input_rate_usd_per_million": 0.07,
        "cached_input_rate_usd_per_million": 0.002,
        "output_rate_usd_per_million": 0.35,
        "_mem0_config": _resolved_mem0(),
        "_ledgermind_config": _resolved_ledgermind(),
    }
    routes = {
        "runner": runner._make_runner_egress_route_proxy(config, bucket),
        "ledgermind-core": runner._make_ledgermind_core_route_proxy(config, bucket),
    }
    gateway = GatewayProxy(routes)
    gateway.start()
    try:
        runner._apply_provider_egress_routing(config, gateway, True)
        urls = [
            config["base_url"],
            config["_mem0_config"].llm_base_url,
            config["_ledgermind_config"].generation_base_url,
            gateway.container_route_url("runner"),
        ]
        ports = {_re.search(r":(\d+)/", u).group(1) for u in urls}  # type: ignore[union-attr]
        assert ports == {str(gateway.port)}
        assert all(p.limiter is bucket for p in routes.values())
    finally:
        gateway.stop()


def test_apply_routing_sends_mem0_to_its_own_route_when_registered():
    mem0_cfg = _resolved_mem0()
    config: dict = {"base_url": ORIGINAL_UPSTREAM, "_mem0_config": mem0_cfg}

    class _FakeGateway:
        routes = {"runner": object(), "mem0": object()}

        @staticmethod
        def host_route_url(name: str) -> str:
            return f"http://127.0.0.1:41001/{name}/v1"

    runner._apply_provider_egress_routing(config, _FakeGateway(), False)  # type: ignore[arg-type]
    assert config["base_url"] == "http://127.0.0.1:41001/runner/v1"
    assert config["_mem0_config"].llm_base_url == "http://127.0.0.1:41001/mem0/v1"


def test_mem0_route_proxy_applies_the_one_memory_reasoning_effort(
    tmp_path, upstream, monkeypatch
):
    monkeypatch.setenv("TEST_EGRESS_MEM0_KEY", MEM0_KEY)
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    bucket = ProviderQuotaLimiter(rpm=150, tpm=3_000_000)
    config = {
        "base_url": ORIGINAL_UPSTREAM,
        "out_dir": str(tmp_path),
        "name": "egress-test",
        "input_rate_usd_per_million": 0.07,
        "cached_input_rate_usd_per_million": 0.002,
        "output_rate_usd_per_million": 0.35,
        "memory_reasoning_effort": "minimal",
        "_mem0_config": dataclasses.replace(_resolved_mem0(), llm_base_url=base),
    }
    proxy = runner._make_mem0_route_proxy(config, bucket)
    gateway = GatewayProxy({"mem0": proxy})
    gateway.start()
    try:
        assert proxy.limiter is bucket and proxy.route_name == "mem0"
        status, _body = _post_url(
            f"{gateway.host_route_url('mem0')}/chat/completions", MEM0_KEY
        )
        assert status == 200
        assert FakeUpstream.seen_auth == [f"Bearer {MEM0_KEY}"]
        assert FakeUpstream.seen_bodies[-1]["reasoning_effort"] == "minimal"
    finally:
        gateway.stop()


def test_ledgermind_core_route_applies_the_one_memory_reasoning_effort(
    tmp_path, upstream, monkeypatch
):
    monkeypatch.setenv("TEST_EGRESS_CORE_KEY", CORE_KEY)
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    bucket = ProviderQuotaLimiter(rpm=150, tpm=3_000_000)
    lm_cfg = dataclasses.replace(_resolved_ledgermind(), generation_base_url=base)
    config = {
        "base_url": ORIGINAL_UPSTREAM,
        "out_dir": str(tmp_path),
        "name": "egress-test",
        "input_rate_usd_per_million": 0.07,
        "cached_input_rate_usd_per_million": 0.002,
        "output_rate_usd_per_million": 0.35,
        "memory_reasoning_effort": "minimal",
        "_ledgermind_config": lm_cfg,
    }
    proxy = runner._make_ledgermind_core_route_proxy(config, bucket)
    gateway = GatewayProxy({"ledgermind-core": proxy})
    gateway.start()
    try:
        status, _body = _post_url(
            f"{gateway.host_route_url('ledgermind-core')}/chat/completions", CORE_KEY
        )
        assert status == 200
        assert FakeUpstream.seen_bodies[-1]["reasoning_effort"] == "minimal"
    finally:
        gateway.stop()


def test_graphiti_family_meter_derives_reasoning_style_from_resolved_base_url(
    tmp_path, upstream
):
    # F1: the graphiti family meter passes the one memory reasoning
    # effort and reasoning_style(resolved.llm_base_url) to its
    # MeteringProxy, like the mem0/ledgermind-core routes above. The
    # openrouter case fixes the style at construction from the resolved
    # URL; the upstream pointer is then repointed at the local fake so
    # no real egress happens.
    local_base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    cases = [
        (local_base, "flat"),
        ("https://openrouter.ai/api/v1", "nested_openrouter"),
    ]
    for llm_base_url, expected_style in cases:
        registered: dict = {}

        class _FakeGateway:
            @staticmethod
            def register_route(name, proxy):
                registered[name] = proxy

        config = {
            "out_dir": str(tmp_path),
            "name": "egress-test",
            "memory_reasoning_effort": "minimal",
            "_graphiti_config": _resolved_graphiti(llm_base_url),
        }
        proxy = runner._make_graphiti_family_meter(
            config,
            "scenario-1",
            llm_key="llm-key-for-test-only",
            embedding_key="embedding-key-for-test-only",
            limiter=None,
            gateway=_FakeGateway(),
        )
        assert registered == {"graphiti-scenario-1": proxy}
        proxy._upstream_llm = local_base  # keep egress local (nested case)
        gateway = GatewayProxy({"graphiti-scenario-1": proxy})
        gateway.start()
        try:
            status, _body = _post_url(
                f"{gateway.host_route_url('graphiti-scenario-1')}/chat/completions",
                str(proxy.client_api_key),
            )
            assert status == 200
            seen = FakeUpstream.seen_bodies[-1]
            if expected_style == "nested_openrouter":
                assert seen["reasoning"] == {"effort": "minimal"}
                assert "reasoning_effort" not in seen
            else:
                assert seen["reasoning_effort"] == "minimal"
                assert "reasoning" not in seen
        finally:
            gateway.stop()


def test_ledgermind_generation_inherits_the_memory_reasoning_effort():
    raw = _ledgermind_raw()
    raw["generation"]["reasoning_effort"] = None
    cfg = lmb.validate_ledgermind_config(
        raw,
        run_base_url=ORIGINAL_UPSTREAM,
        run_model="muse-ember-1.1",
        run_reasoning_effort="minimal",
        run_language="en",
    )
    assert cfg.generation_reasoning_effort == "minimal"


def test_shipped_ledgermind_config_pins_release_5100():
    raw = json.loads((ROOT / "configs" / "ledgermind.json").read_text(encoding="utf-8"))
    assert raw["generation"]["reasoning_effort"] is None
    assert raw["release"]["version"] == "5.10.0"
    assert len(raw["release"]["bundle_sha256"]) == 64
    assert raw["core_binary"].endswith("/bundle/bin/ledgermind-core")
    assert raw["hook_binary"].endswith("/memroi-bin/ledgermind-integrations")
    assert "ledgermind-5.10.0" in raw["core_binary"]
    cfg = lmb.validate_ledgermind_config(
        raw,
        run_base_url=ORIGINAL_UPSTREAM,
        run_model="muse-ember-1.1",
        run_reasoning_effort="minimal",
        run_language="en",
    )
    assert cfg.redacted_dict()["release"]["version"] == "5.10.0"


def test_ledgermind_release_block_is_strict():
    raw = _ledgermind_raw()
    raw["release"] = {"version": "5.5.2", "bundle_sha256": "abc"}
    with pytest.raises(Exception):
        lmb.validate_ledgermind_config(
            raw, run_base_url=ORIGINAL_UPSTREAM, run_model="m", run_language="en"
        )
    raw["release"] = {"version": "5.5.2", "bundle_sha256": "a" * 64, "extra": 1}
    with pytest.raises(Exception):
        lmb.validate_ledgermind_config(
            raw, run_base_url=ORIGINAL_UPSTREAM, run_model="m", run_language="en"
        )


# ---------------------------------------------------------------------------
# LangMem route (/langmem/): both clients, normalization, shared-quota retries
# ---------------------------------------------------------------------------

LANGMEM_LLM_KEY = "langmem-llm-key-for-test-only"
LANGMEM_EMB_KEY = "langmem-embedding-key-for-test-only"
LANGMEM_LLM_ENV = "TEST_EGRESS_LANGMEM_LLM_KEY"
LANGMEM_EMB_ENV = "TEST_EGRESS_LANGMEM_EMB_KEY"


class ScriptedUpstream(BaseHTTPRequestHandler):
    """Chat upstream answering the scripted statuses, then 200 forever."""

    statuses: list[int] = []
    seen_auth: list[str] = []

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        type(self).seen_auth.append(self.headers.get("Authorization") or "")
        status = type(self).statuses.pop(0) if type(self).statuses else 200
        if status == 200:
            body = json.dumps(
                {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
            ).encode()
        else:
            body = b'{"error":{"message":"busy"}}'
        self.send_response(status)
        if status == 429:
            self.send_header("Retry-After", "0")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def scripted_upstream():
    ScriptedUpstream.statuses = []
    ScriptedUpstream.seen_auth = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), ScriptedUpstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _resolved_langmem(llm_base: str, embedder_base: str):
    return lgb.validate_langmem_config(
        {
            "schema_version": 1,
            "llm": {
                "model": "muse-ember-1.1",
                "base_url": None,
                "api_key_env": LANGMEM_LLM_ENV,
                "api_key_token_file": None,
            },
            "embedder": {
                "base_url": embedder_base,
                "model": "nemotron-3-embed-1b-bf16",
                "dimensions": 8,
                "api_key_env": LANGMEM_EMB_ENV,
                "api_key_token_file": None,
            },
            "limits": {
                "max_manager_calls_per_family": 240,
                "max_manager_calls_per_run": 2000,
                "timeout_s": 300,
                "manager_max_retries": 0,
                "search_max_retries": 2,
            },
        },
        run_base_url=llm_base,
    )


def _langmem_run_config(tmp_path, cfg) -> dict:
    return {
        "_langmem_config": cfg,
        "memory_reasoning_effort": "minimal",
        "out_dir": str(tmp_path),
        "name": "egress-test",
        "input_rate_usd_per_million": 0.07,
        "cached_input_rate_usd_per_million": 0.002,
        "output_rate_usd_per_million": 0.35,
    }


def _post_json(url: str, key: str, body: dict):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


_CHAT_BODY = {
    "model": "muse-ember-1.1",
    "messages": [{"role": "user", "content": "hi"}],
    "tools": [{"type": "function", "function": {"name": "Memory", "parameters": {}}}],
    "tool_choice": "required",
}
_EMBED_BODY = {
    "model": "nemotron-3-embed-1b-bf16",
    "input": ["port is 8080"],
    "encoding_format": "base64",
}


def test_apply_routing_points_both_langmem_clients_at_its_route():
    cfg = _resolved_langmem(ORIGINAL_UPSTREAM, "http://127.0.0.1:8766/v1")
    config: dict = {"base_url": ORIGINAL_UPSTREAM, "_langmem_config": cfg}

    class _FakeGateway:
        routes = {"runner": object(), "langmem": object()}

        @staticmethod
        def host_route_url(name: str) -> str:
            return f"http://127.0.0.1:41002/{name}/v1"

    runner._apply_provider_egress_routing(config, _FakeGateway(), False)  # type: ignore[arg-type]
    routed = config["_langmem_config"]
    assert routed.llm_base_url == "http://127.0.0.1:41002/langmem/v1"
    assert routed.embedder_base_url == "http://127.0.0.1:41002/langmem/v1"
    # Only the URLs moved: the model and the rest of the frozen config stay.
    assert routed.llm_model == cfg.llm_model
    assert routed.embedder_model == cfg.embedder_model
    assert config["base_url"] == "http://127.0.0.1:41002/runner/v1"


def test_apply_routing_langmem_falls_back_without_its_route():
    cfg = _resolved_langmem(ORIGINAL_UPSTREAM, "http://127.0.0.1:8766/v1")
    config: dict = {"base_url": ORIGINAL_UPSTREAM, "_langmem_config": cfg}

    class _FakeGateway:
        routes = {"runner": object()}

        @staticmethod
        def host_route_url(name: str) -> str:
            return f"http://127.0.0.1:41001/{name}/v1"

    runner._apply_provider_egress_routing(config, _FakeGateway(), False)  # type: ignore[arg-type]
    # Unregistered: the LLM falls back to /runner/ as before, and the
    # embedder stays on its own endpoint (the runner route has no embeddings).
    assert config["_langmem_config"].llm_base_url == "http://127.0.0.1:41001/runner/v1"
    assert config["_langmem_config"].embedder_base_url == "http://127.0.0.1:8766/v1"


def test_langmem_route_accepts_each_client_key_and_normalizes_upstream_bodies(
    tmp_path, upstream, monkeypatch
):
    monkeypatch.setenv(LANGMEM_LLM_ENV, LANGMEM_LLM_KEY)
    monkeypatch.setenv(LANGMEM_EMB_ENV, LANGMEM_EMB_KEY)
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    bucket = ProviderQuotaLimiter(rpm=150, tpm=3_000_000)
    # Both upstreams are the local fake: no test here may reach a provider.
    cfg = _resolved_langmem(base, base)
    config = _langmem_run_config(tmp_path, cfg)
    proxy = runner._make_langmem_route_proxy(config, bucket)
    gateway = GatewayProxy({"langmem": proxy})
    gateway.start()
    try:
        assert proxy.limiter is bucket and proxy.route_name == "langmem"
        chat = f"{gateway.host_route_url('langmem')}/chat/completions"
        embed = f"{gateway.host_route_url('langmem')}/embeddings"
        assert _post_json(chat, LANGMEM_LLM_KEY, _CHAT_BODY)[0] == 200
        assert _post_json(embed, LANGMEM_EMB_KEY, _EMBED_BODY)[0] == 200
        assert _post_json(embed, "stranger-key", _EMBED_BODY)[0] == 401
        # The upstream sees each leg's own key and the normalized bodies.
        assert FakeUpstream.seen_auth == [
            f"Bearer {LANGMEM_LLM_KEY}",
            f"Bearer {LANGMEM_EMB_KEY}",
        ]
        chat_seen, embed_seen = FakeUpstream.seen_bodies
        assert chat_seen["tool_choice"] == "auto"
        assert chat_seen["reasoning_effort"] == "minimal"
        assert embed_seen["encoding_format"] == "float"
        snap = proxy.snapshot()
        assert snap["llm_calls"] == 1 and snap["embedding_calls"] == 1
        ledger = [
            json.loads(line)
            for line in (tmp_path / "egress-test" / "langmem_proxy" / "ledger.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert any(
            row.get("tool_choice_rewritten")
            and row.get("tool_choice_original") == "required"
            for row in ledger
        )
        assert any(row.get("encoding_format_rewritten") for row in ledger)
    finally:
        gateway.stop()


def test_langmem_route_retries_shared_quota_answers_without_counting_them_as_failures(
    tmp_path, scripted_upstream, monkeypatch
):
    monkeypatch.setenv(LANGMEM_LLM_ENV, LANGMEM_LLM_KEY)
    monkeypatch.setenv(LANGMEM_EMB_ENV, LANGMEM_EMB_KEY)
    ScriptedUpstream.statuses = [429, 503]
    base = f"http://127.0.0.1:{scripted_upstream.server_address[1]}/v1"
    cfg = _resolved_langmem(base, "http://127.0.0.1:8766/v1")
    config = _langmem_run_config(tmp_path, cfg)
    proxy = runner._make_langmem_route_proxy(config, None)
    proxy._sleep = lambda _seconds: None  # the overload pause is not under test
    gateway = GatewayProxy({"langmem": proxy})
    gateway.start()
    try:
        url = f"{gateway.host_route_url('langmem')}/chat/completions"
        status, _body = _post_json(url, LANGMEM_LLM_KEY, _CHAT_BODY)
        assert status == 200
        assert len(ScriptedUpstream.seen_auth) == 3
        snap = proxy.snapshot()
        assert snap["llm_rate_limited_retries"] == 1
        assert snap["upstream_overload_retries"] == 1
        assert snap["llm_upstream_failures"] == 0
        assert snap["llm_calls"] == 1
    finally:
        gateway.stop()


def test_langmem_route_refuses_an_unresolvable_embedder_key(tmp_path, monkeypatch):
    monkeypatch.setenv(LANGMEM_LLM_ENV, LANGMEM_LLM_KEY)
    monkeypatch.delenv(LANGMEM_EMB_ENV, raising=False)
    cfg = _resolved_langmem("http://127.0.0.1:9/v1", "http://127.0.0.1:8766/v1")
    with pytest.raises(SessionActionError, match="langmem keys"):
        runner._make_langmem_route_proxy(_langmem_run_config(tmp_path, cfg), None)


# ---------------------------------------------------------------------------
# LangMem end to end through /langmem/: real manager and ChatOpenAI, local upstream
# ---------------------------------------------------------------------------


def _vector(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [byte / 255 for byte in digest[:8]]


def _memory_message(text, call_id):
    call = {
        "id": call_id,
        "type": "function",
        "function": {"name": "Memory", "arguments": json.dumps({"content": text})},
    }
    return {"role": "assistant", "content": None, "tool_calls": [call]}


class LangMemProvider(BaseHTTPRequestHandler):
    """Local OpenAI-compatible upstream behind the /langmem/ route.

    It mirrors the measured provider limits: chat accepts only tool_choice
    auto and embeddings accept only float. The first chat reply writes one
    memory through the Memory tool; later replies carry neither text nor a
    tool call. ``chat_statuses`` answers the next chat requests with those
    statuses instead (a non-200 answer carries no reply).
    """

    chat_bodies: list = []
    embed_bodies: list = []
    chat_statuses: list = []
    # When set, the next replies are these (message, finish_reason) pairs.
    chat_script: list = []
    chat_replies = 0

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.endswith("/chat/completions"):
            status, payload = type(self)._chat(body)
        elif self.path.endswith("/embeddings"):
            status, payload = type(self)._embed(body)
        else:
            status, payload = 404, {"error": {"message": "unknown path"}}
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    @classmethod
    def _chat(cls, body: dict) -> tuple[int, dict]:
        cls.chat_bodies.append(body)
        if body.get("tool_choice") not in (None, "auto"):
            return 400, {"error": {"message": "tool_choice: only auto is supported"}}
        if cls.chat_statuses:
            status = cls.chat_statuses.pop(0)
            if status != 200:
                return status, {"error": {"message": "scripted refusal"}}
        cls.chat_replies += 1
        if cls.chat_script:
            message, finish = cls.chat_script.pop(0)
        elif cls.chat_replies == 1:
            message, finish = _memory_message("port is 8080", "call_1"), "tool_calls"
        else:
            message, finish = {"role": "assistant", "content": ""}, "stop"
        return 200, {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model"),
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 12,
                "total_tokens": 132,
            },
        }

    @classmethod
    def _embed(cls, body: dict) -> tuple[int, dict]:
        cls.embed_bodies.append(body)
        if body.get("encoding_format") not in (None, "float"):
            return 400, {"error": {"message": "encoding_format: float only"}}
        texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
        data = [
            {"object": "embedding", "index": i, "embedding": _vector(str(text))}
            for i, text in enumerate(texts)
        ]
        return 200, {
            "object": "list",
            "data": data,
            "model": body.get("model"),
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }


@pytest.fixture()
def langmem_provider():
    LangMemProvider.chat_bodies = []
    LangMemProvider.embed_bodies = []
    LangMemProvider.chat_statuses = []
    LangMemProvider.chat_script = []
    LangMemProvider.chat_replies = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), LangMemProvider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


_E2E_ROUND_1 = [
    {"role": "user", "content": "set the port to 8080", "timestamp": 1_700_000_000},
    {"role": "assistant", "content": "Port set to 8080."},
]
_E2E_ROUND_2 = [
    {"role": "user", "content": "the database name is atlas"},
    {"role": "assistant", "content": "Noted: database atlas."},
]


def _routed_langmem(tmp_path, server, monkeypatch):
    """The arm as production wires it: the config routed by
    _apply_provider_egress_routing onto a live gateway, default engine."""

    monkeypatch.setenv(LANGMEM_LLM_ENV, LANGMEM_LLM_KEY)
    monkeypatch.setenv(LANGMEM_EMB_ENV, LANGMEM_EMB_KEY)
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    config = _langmem_run_config(tmp_path, _resolved_langmem(base, base))
    gateway = GatewayProxy({"langmem": runner._make_langmem_route_proxy(config, None)})
    gateway.start()
    runner._apply_provider_egress_routing(config, gateway, False)
    backend = lgb.LangMemBackend(
        config["_langmem_config"],
        scenario_id="S1",
        budget_tokens=4096,
        sleep=lambda _s: None,
    )
    return backend, gateway


def test_langmem_through_its_route_stores_reads_back_and_counts_the_silent_reply(
    tmp_path, langmem_provider, monkeypatch
):
    pytest.importorskip("langmem")
    # Reply 1 writes the port; reply 2 (the later turn's first answer) is
    # silent, and the re-ask of the same request answers with the call.
    LangMemProvider.chat_script = [
        (_memory_message("port is 8080", "call_1"), "tool_calls"),
        ({"role": "assistant", "content": ""}, "stop"),
        (_memory_message("database is atlas", "call_2"), "tool_calls"),
    ]
    backend, gateway = _routed_langmem(tmp_path, langmem_provider, monkeypatch)
    try:
        backend.ingest_rounds(
            [
                {"round_id": "r1", "messages": _E2E_ROUND_1},
                {"round_id": "r2", "messages": _E2E_ROUND_2},
            ]
        )
        stats = backend.stats()
        assert stats["error"] is None
        assert stats["failed_generations"] == 0
        assert stats["store_put_failures"] == 0
        assert stats["metering_complete"] is True
        # A forced tool call was bound on the later turns; the provider takes
        # only auto, so the route sent auto. The silent answer is counted and
        # re-asked, and the re-ask's call completes the forced call.
        sent = [body.get("tool_choice") for body in LangMemProvider.chat_bodies]
        assert "auto" in sent
        assert stats["empty_responses"] >= 1
        assert stats["required_tool_call_missing"] == 1
        assert stats["required_tool_call_reasked"] == 1
        assert stats["required_tool_call_unrecovered"] == 0
        assert LangMemProvider.embed_bodies
        assert all(
            body.get("encoding_format") == "float"
            for body in LangMemProvider.embed_bodies
        )
        recalled = backend.recall("which port and which database?").chunks
        assert "port is 8080" in recalled
        assert "database is atlas" in recalled
        ledger = [
            json.loads(line)
            for line in (tmp_path / "egress-test" / "langmem_proxy" / "ledger.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert any(row.get("tool_choice_rewritten") for row in ledger)
        assert any(row.get("encoding_format_rewritten") for row in ledger)
    finally:
        gateway.stop()


def test_silent_answers_to_a_forced_call_through_the_route_fail_the_round(
    tmp_path, langmem_provider, monkeypatch
):
    pytest.importorskip("langmem")
    # Reply 1 writes the port; every later reply is silent, so the forced call
    # of the later turn never comes, even after the re-asks.
    LangMemProvider.chat_script = [(_memory_message("port is 8080", "call_1"), "tool_calls")]
    backend, gateway = _routed_langmem(tmp_path, langmem_provider, monkeypatch)
    try:
        with pytest.raises(MemoryBackendError, match="still missing after 2 re-asks"):
            backend.ingest_rounds(
                [
                    {"round_id": "r1", "messages": _E2E_ROUND_1},
                    {"round_id": "r2", "messages": _E2E_ROUND_2},
                ]
            )
        stats = backend.stats()
        assert stats["required_tool_call_reasked"] >= 2
        assert stats["required_tool_call_unrecovered"] >= 1
        assert stats["error"].startswith("MemoryBackendError: langmem round failed")
    finally:
        gateway.stop()


def test_llm_refusal_through_the_route_fails_the_round(
    tmp_path, langmem_provider, monkeypatch
):
    pytest.importorskip("langmem")
    # The first chat request is answered; a later one is refused with 400,
    # which the route does not retry. The manager may absorb the refusal.
    LangMemProvider.chat_statuses = [200, 400]
    backend, gateway = _routed_langmem(tmp_path, langmem_provider, monkeypatch)
    try:
        with pytest.raises(MemoryBackendError):
            backend.ingest_rounds(
                [
                    {"round_id": "r1", "messages": _E2E_ROUND_1},
                    {"round_id": "r2", "messages": _E2E_ROUND_2},
                ]
            )
        stats = backend.stats()
        assert stats["failed_generations"] >= 1
        assert stats["error"] is not None
    finally:
        gateway.stop()


def test_langmem_route_gives_up_before_the_client_does(tmp_path, monkeypatch):
    monkeypatch.setenv(LANGMEM_LLM_ENV, LANGMEM_LLM_KEY)
    monkeypatch.setenv(LANGMEM_EMB_ENV, LANGMEM_EMB_KEY)
    base = "http://127.0.0.1:9/v1"
    config = _langmem_run_config(tmp_path, _resolved_langmem(base, base))
    client_timeout_s = float(config["_langmem_config"].timeout_s)
    route = runner._make_langmem_route_proxy(config, None)
    assert route._request_timeout_s == runner._langmem_route_timeout_s(client_timeout_s)
    assert 0 < route._request_timeout_s < client_timeout_s
    assert runner._langmem_route_timeout_s(300.0) == 270.0
    assert runner._langmem_route_timeout_s(30.0) == 22.5


def test_live_run_registers_the_langmem_route_and_points_both_clients_at_it(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MODEL_API_KEY", LANGMEM_LLM_KEY)
    monkeypatch.setenv("LEDGERMIND_INFERENCE_TOKEN", LANGMEM_EMB_KEY)
    config = runner.load_config(ROOT / "configs" / "scenarios" / "all-langmem.json")
    config["out_dir"] = str(tmp_path)
    shipped = config["_langmem_config"]
    seen: dict = {}

    def capture_arm(run_config, arm, *_args, gateway=None, **_kwargs):
        seen["routes"] = sorted(gateway.routes)
        seen["host"] = gateway.host_route_url("langmem")
        seen["langmem"] = run_config["_langmem_config"]
        return {"arm": arm, "status": "captured"}

    # No network: the keys are placeholders, the arm is captured, not run.
    monkeypatch.setattr(runner, "ensure_api_key", lambda _config: None)
    monkeypatch.setattr(runner, "run_arm", capture_arm)
    result = runner.run(config)
    assert result["mode"] == "live"
    assert seen["routes"] == ["langmem", "runner"]
    assert seen["langmem"].llm_base_url == seen["host"]
    assert seen["langmem"].embedder_base_url == seen["host"]
    assert shipped.llm_base_url != seen["host"]


def test_langmem_ledger_window_counts_unanswered_attempts_and_extra_attempts(tmp_path):
    # The arm's route facts come from its own ledger window. A row with
    # upstream_status 0 for a request sent upstream (the route's timeout or a
    # connection failure) is unanswered: its upstream cost is not recorded.
    # The aggregate's metering_complete is unaffected; completeness at the
    # summary level flips from the arm-level extraction_unanswered_calls
    # metric (forwarded terminal rows only). Rejected rows never
    # reached the upstream, and embedding rows are another leg.
    base = "http://127.0.0.1:1/v1"
    config = _langmem_run_config(tmp_path, _resolved_langmem(base, base))
    ledger = runner._egress_ledger_path(config, "langmem_proxy")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"kind": "llm", "upstream_status": 200}) + "\n")
    start = runner._langmem_route_ledger_offset(config)
    rows = [
        {"kind": "llm", "upstream_status": 502},
        {"kind": "llm", "upstream_status": 0},
        {"kind": "llm", "upstream_status": 0, "rejected_auth": True},
        {"kind": "embedding", "upstream_status": 0},
        {"kind": "llm", "upstream_status": 200},
    ]
    with ledger.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    window = runner._langmem_route_ledger_window(config, start)
    assert window == {"llm_rows": 4, "unanswered": 1}

    generations = [{"extraction_calls": 2, "metering_complete": True}]
    config["_langmem_route_ledger"] = window
    stats = runner._aggregate_langmem_stats(config, generations)
    assert stats["route_llm_rows"] == 4
    assert stats["llm_extra_attempts"] == 2
    assert stats["route_unanswered_calls"] == 1
    assert stats["metering_complete"] is True

    config["_langmem_route_ledger"] = {"llm_rows": 2, "unanswered": 0}
    assert runner._aggregate_langmem_stats(config, generations)["metering_complete"]
    del config["_langmem_route_ledger"]
    stats = runner._aggregate_langmem_stats(config, generations)
    assert stats["llm_extra_attempts"] is None


def test_langmem_route_failure_counts_reach_the_arm_metrics(tmp_path, monkeypatch):
    # The shared route mechanism: the route's counters at the arm's start
    # (baseline) and at its end (delta) are stamped on the arm's rows and read
    # by the aggregate, as the other single-proxy arms do. A row with
    # upstream_status 0 is a failed LLM call of the route: it reaches the arm's
    # metrics and leaves metering_complete alone.
    monkeypatch.setenv(LANGMEM_LLM_ENV, LANGMEM_LLM_KEY)
    monkeypatch.setenv(LANGMEM_EMB_ENV, LANGMEM_EMB_KEY)
    base = "http://127.0.0.1:1/v1"
    config = _langmem_run_config(tmp_path, _resolved_langmem(base, base))
    route = runner._make_langmem_route_proxy(config, None)
    baseline0 = runner._route_baseline(route)
    ledger = runner._egress_ledger_path(config, "langmem_proxy")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    route._record({"ts": 1.0, "kind": "llm", "upstream_status": 0})
    counts = runner._route_failure_counts(route, baseline0)
    assert counts["extraction_upstream_failures"] == 1
    assert counts["embedding_upstream_failures"] == 0

    row = {"scenario_id": "S1", "extraction_calls": 1, "metering_complete": True}
    runner._stamp_route_failure_counts({0: ({}, [], row)}, counts)
    config["_langmem_route_ledger"] = runner._langmem_route_ledger_window(config, 0)
    stats = runner._aggregate_langmem_stats(config, [row])
    assert stats["extraction_upstream_failures"] == 1
    assert stats["route_unanswered_calls"] == 1
    assert stats["metering_complete"] is True

    failed = dict(row, metering_complete=False)
    stats = runner._aggregate_langmem_stats(config, [failed])
    assert stats["metering_complete"] is False
