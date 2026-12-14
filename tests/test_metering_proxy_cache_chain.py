"""Hash-chain stamping in the metering proxy (branch b, milestone 2).

The chain is computed once per logical LLM request, after every
rewrite and the prompt_cache_key splice, and stamps the same seq and
chain on pending-retry, unanswered and final ledger rows. With the
flag off, ledger rows are byte-for-byte the pre-chain rows.
"""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.metering_proxy import GatewayProxy, MeteringProxy  # noqa: E402

REAL_KEY = "real-llm-key-for-test-only"
DUMMY_KEY = "dummy-client-key"
ROUTE = "mem0"
CHAIN_FIELDS = {
    "cache_chain_seq",
    "cache_chain",
    "cache_chain_bench_tokens",
    "cache_chain_block_tokens",
    "cache_chain_mode",
}
LEGACY_ROW_KEYS = {
    "ts",
    "kind",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "cost_usd",
    "upstream_status",
    "latency_ms",
    "tokens_source",
    "has_max_tokens",
    "stream",
    "tool_choice_rewritten",
    "tool_choice_original",
    "route",
    "finish_reason",
}


class RecordingUpstream(BaseHTTPRequestHandler):
    seen_raw: list[bytes] = []
    calls = 0
    limited_first = 0

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        type(self).seen_raw.append(self.rfile.read(length))
        type(self).calls += 1
        if type(self).calls <= type(self).limited_first:
            body = b'{"error":{"message":"rate limited"}}'
            self.send_response(429)
            self.send_header("Retry-After", "0")
        else:
            body = json.dumps(
                {
                    "choices": [
                        {"message": {"content": "ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            ).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def upstream():
    RecordingUpstream.seen_raw = []
    RecordingUpstream.calls = 0
    RecordingUpstream.limited_first = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), RecordingUpstream)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _proxy(tmp_path, upstream, stem="p", **kwargs):
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    kwargs.setdefault("cache_chain_block_tokens", 4)
    return MeteringProxy(
        upstream_llm_base_url=base,
        upstream_embedding_base_url=base,
        llm_api_key=REAL_KEY,
        embedding_api_key=REAL_KEY,
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / f"{stem}-ledger.jsonl",
        client_api_key=DUMMY_KEY,
        embedded=True,
        **kwargs,
    )


@contextlib.contextmanager
def _gateway(tmp_path, upstream, route=ROUTE, stem="gw", **kwargs):
    proxy = _proxy(tmp_path, upstream, stem, **kwargs)
    gateway = GatewayProxy({route: proxy})
    gateway.start()
    try:
        yield gateway, proxy
    finally:
        gateway.stop()


def _post(url, raw, key=DUMMY_KEY):
    request = urllib.request.Request(
        url,
        data=raw,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def _rows(proxy):
    text = Path(proxy.ledger_path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _payload(**extra):
    payload = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "extract this memory now"}],
    }
    payload.update(extra)
    return payload


def test_flag_off_rows_are_legacy_shaped(tmp_path, upstream):
    raw = json.dumps(_payload()).encode()
    with _gateway(tmp_path, upstream, cache_chain=False) as (gateway, proxy):
        assert _post(f"{gateway.host_route_url(ROUTE)}/chat/completions", raw) == 200
        rows = _rows(proxy)
        assert len(rows) == 1
        assert set(rows[0]) == LEGACY_ROW_KEYS | {"prompt_cache_key"}
        assert not (set(rows[0]) & CHAIN_FIELDS)


def test_flag_on_stamps_chain_and_monotonic_seq(tmp_path, upstream):
    raw = json.dumps(_payload()).encode()
    with _gateway(tmp_path, upstream, cache_chain=True) as (gateway, proxy):
        url = f"{gateway.host_route_url(ROUTE)}/chat/completions"
        assert _post(url, raw) == 200
        assert _post(url, raw) == 200
        first, second = _rows(proxy)
        assert first["cache_chain_seq"] == 1
        assert second["cache_chain_seq"] == 2
        assert first["cache_chain_mode"] == "canonical"
        assert first["cache_chain_block_tokens"] == 4
        assert first["cache_chain"] == second["cache_chain"]
        assert first["cache_chain_bench_tokens"] > 0
        assert all(len(h) == 64 for h in first["cache_chain"])
        blocks = -(-first["cache_chain_bench_tokens"] // 4)
        assert len(first["cache_chain"]) == blocks


def test_splice_and_sampling_fields_do_not_change_chain(tmp_path, upstream):
    plain = json.dumps(_payload()).encode()
    dressed = json.dumps(
        _payload(
            prompt_cache_key="agent-owned-key",
            temperature=0.9,
            max_tokens=33,
            stream=False,
            reasoning_effort="high",
        )
    ).encode()
    with _gateway(tmp_path, upstream, cache_chain=True) as (gateway, proxy):
        url = f"{gateway.host_route_url(ROUTE)}/chat/completions"
        assert _post(url, plain) == 200
        assert _post(url, dressed) == 200
        first, second = _rows(proxy)
        assert first["cache_chain"] == second["cache_chain"]
        assert first["cache_chain_bench_tokens"] == second["cache_chain_bench_tokens"]


def test_retries_share_one_seq_and_chain(tmp_path, upstream):
    RecordingUpstream.limited_first = 2
    raw = json.dumps(_payload()).encode()
    with _gateway(tmp_path, upstream, cache_chain=True, retry_rate_limited=True) as (
        gateway,
        proxy,
    ):
        url = f"{gateway.host_route_url(ROUTE)}/chat/completions"
        assert _post(url, raw) == 200
        rows = _rows(proxy)
        assert len(rows) == 3  # two pending retries + final
        assert {row["cache_chain_seq"] for row in rows} == {1}
        assert len({tuple(row["cache_chain"]) for row in rows}) == 1


def test_runner_route_without_flag_carries_no_chain(tmp_path, upstream):
    runner = _proxy(tmp_path, upstream, "runner", cache_chain=False)
    memory = _proxy(tmp_path, upstream, "memory", cache_chain=True)
    gateway = GatewayProxy({"runner": runner, "mem0": memory})
    gateway.start()
    try:
        raw = json.dumps(_payload()).encode()
        assert _post(f"{gateway.host_route_url('runner')}/chat/completions", raw) == 200
        assert _post(f"{gateway.host_route_url('mem0')}/chat/completions", raw) == 200
        assert not (set(_rows(runner)[-1]) & CHAIN_FIELDS)
        assert set(_rows(memory)[-1]) & CHAIN_FIELDS == CHAIN_FIELDS
    finally:
        gateway.stop()


def test_non_json_body_is_raw_passthrough(tmp_path, upstream):
    raw = b"this is not json"
    with _gateway(tmp_path, upstream, cache_chain=True) as (gateway, proxy):
        url = f"{gateway.host_route_url(ROUTE)}/chat/completions"
        assert _post(url, raw) == 200
        row = _rows(proxy)[-1]
        assert row["cache_chain_mode"] == "raw_passthrough"
        assert row["cache_chain_seq"] == 1
        assert row["cache_chain_bench_tokens"] == 4  # this/is/not/json


def test_embedding_leg_never_chained(tmp_path, upstream):
    raw = json.dumps({"model": "nomic", "input": ["x"]}).encode()
    with _gateway(tmp_path, upstream, cache_chain=True) as (gateway, proxy):
        url = f"{gateway.host_route_url(ROUTE)}/embeddings"
        assert _post(url, raw) == 200
        assert not (set(_rows(proxy)[-1]) & CHAIN_FIELDS)


def test_rejected_auth_gets_no_chain_and_consumes_no_seq(tmp_path, upstream):
    raw = json.dumps(_payload()).encode()
    with _gateway(tmp_path, upstream, cache_chain=True) as (gateway, proxy):
        url = f"{gateway.host_route_url(ROUTE)}/chat/completions"
        assert _post(url, raw, key="wrong") == 401
        assert _post(url, raw) == 200
        rejected, accepted = _rows(proxy)
        assert rejected["rejected_auth"] is True
        assert not (set(rejected) & CHAIN_FIELDS)
        assert accepted["cache_chain_seq"] == 1


def test_standalone_proxy_chain_without_gateway(tmp_path, upstream):
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    proxy = MeteringProxy(
        upstream_llm_base_url=base,
        upstream_embedding_base_url=base,
        llm_api_key=REAL_KEY,
        embedding_api_key=REAL_KEY,
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / "standalone-ledger.jsonl",
        client_api_key=DUMMY_KEY,
        cache_chain=True,
        cache_chain_block_tokens=4,
    )
    proxy.start()
    try:
        raw = json.dumps(_payload()).encode()
        assert _post(f"{proxy.host_base_url}/chat/completions", raw) == 200
        row = _rows(proxy)[-1]
        assert row["cache_chain_seq"] == 1
        assert row["cache_chain_mode"] == "canonical"
        assert "prompt_cache_key" not in row
    finally:
        proxy.stop()


def test_deadline_before_forward_consumes_no_seq_and_simulates_cleanly(tmp_path, upstream):
    from harness.cache_cost_sim import CacheParams, Rates, simulate_memory_chains

    class _SlowLimiter:
        def __init__(self, clock):
            self.clock = clock
            self.calls = 0

        def acquire(self, _tokens):
            self.calls += 1
            if self.calls == 1:
                self.clock[0] += 10.0  # push past request_timeout_s=5.0

    clock = [100.0]
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    proxy = MeteringProxy(
        upstream_llm_base_url=base,
        upstream_embedding_base_url=base,
        llm_api_key=REAL_KEY,
        embedding_api_key=REAL_KEY,
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / "limiter-ledger.jsonl",
        client_api_key=DUMMY_KEY,
        request_timeout_s=5.0,
        limiter=_SlowLimiter(clock),
        retry_rate_limited=True,
        monotonic_clock=lambda: clock[0],
        cache_chain=True,
        cache_chain_block_tokens=4,
    )
    proxy.start()
    try:
        raw = json.dumps(_payload()).encode()
        assert _post(f"{proxy.host_base_url}/chat/completions", raw) == 502
        assert _post(f"{proxy.host_base_url}/chat/completions", raw) == 200
        rows = _rows(proxy)
        expired, ok = rows
        assert expired["deadline_before_forward"] is True
        assert not (set(expired) & CHAIN_FIELDS)
        assert ok["cache_chain_seq"] == 1
        sim = simulate_memory_chains(
            rows,
            params=CacheParams(block_tokens=4, min_prefix_tokens=4, report_offset_tokens=0),
            rates=Rates(
                input_per_million=0.07,
                cached_input_per_million=0.002,
                output_per_million=0.35,
            ),
        )
        assert sim["complete"] is True, sim
    finally:
        proxy.stop()
