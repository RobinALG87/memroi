"""Offline tests for terminal unanswered LLM calls in the metering proxy.

A forwarded status-0 LLM row (the request was sent upstream and no
answer came back: connection failure or the proxy's own timeout) is
marked ``upstream_unanswered`` and counted in ``llm_unanswered_calls``,
because the provider may have charged for usage no ledger row records.
The runner turns the per-arm delta over memory routes (``/runner/``
excluded) into ``extraction_unanswered_calls``; the summary flips
``cost_complete`` on it (see tests/test_run_summary.py).

Never counted: route refusals (``rejected_auth`` / ``rejected_stream``,
returned before forwarding), absorbed 429/overload pending-retry rows
(never status 0), and a deadline that passes before the attempt is
sent (``forwarded`` False: nothing was sent, nothing could be charged).
"""

from __future__ import annotations

import contextlib
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.metering_proxy import GatewayProxy, MeteringProxy  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

REAL_KEY = "real-llm-key-for-test-only"
DUMMY_KEY = "dummy-client-key"


class RecordingUpstream(BaseHTTPRequestHandler):
    calls = 0
    limited_first = 0

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        if length > 0:
            self.rfile.read(length)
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
    RecordingUpstream.calls = 0
    RecordingUpstream.limited_first = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), RecordingUpstream)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _closed_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _payload(**extra) -> dict:
    payload = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "hi"}],
    }
    payload.update(extra)
    return payload


def _rows(proxy: MeteringProxy) -> list[dict]:
    text = Path(proxy.ledger_path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@contextlib.contextmanager
def _standalone(tmp_path: Path, upstream_base: str, stem="p", **kwargs):
    proxy = MeteringProxy(
        upstream_llm_base_url=upstream_base,
        upstream_embedding_base_url=upstream_base,
        llm_api_key=REAL_KEY,
        embedding_api_key=REAL_KEY,
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / f"{stem}-ledger.jsonl",
        client_api_key=DUMMY_KEY,
        **kwargs,
    )
    proxy.start()
    try:
        yield proxy
    finally:
        proxy.stop()


def _post(url: str, raw: bytes, key: str = DUMMY_KEY) -> int:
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


def test_forwarded_connection_failure_marks_and_counts(tmp_path):
    base = f"http://127.0.0.1:{_closed_port()}/v1"
    raw = json.dumps(_payload()).encode()
    with _standalone(tmp_path, base) as proxy:
        assert _post(f"http://127.0.0.1:{proxy.port}/v1/chat/completions", raw) == 502
        rows = _rows(proxy)
        assert len(rows) == 1
        assert rows[0]["upstream_status"] == 0
        assert rows[0]["upstream_unanswered"] is True
        snapshot = proxy.snapshot()
        assert snapshot["llm_unanswered_calls"] == 1
        assert snapshot["llm_upstream_failures"] == 1


def test_rejected_stream_never_counts(tmp_path, upstream):
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    raw = json.dumps(_payload(stream=True)).encode()
    with _standalone(tmp_path, base) as proxy:
        assert _post(f"http://127.0.0.1:{proxy.port}/v1/chat/completions", raw) == 400
        assert RecordingUpstream.calls == 0
        rows = _rows(proxy)
        assert rows[0]["rejected_stream"] is True
        assert "upstream_unanswered" not in rows[0]
        assert proxy.snapshot()["llm_unanswered_calls"] == 0


def test_rejected_auth_never_counts(tmp_path, upstream):
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    raw = json.dumps(_payload()).encode()
    with _standalone(tmp_path, base) as proxy:
        url = f"http://127.0.0.1:{proxy.port}/v1/chat/completions"
        assert _post(url, raw, key="wrong-key") == 401
        assert RecordingUpstream.calls == 0
        rows = _rows(proxy)
        assert rows[0]["rejected_auth"] is True
        assert "upstream_unanswered" not in rows[0]
        assert proxy.snapshot()["llm_unanswered_calls"] == 0


def test_absorbed_429_then_200_never_counts(tmp_path, upstream):
    RecordingUpstream.limited_first = 1
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    raw = json.dumps(_payload()).encode()
    with _standalone(tmp_path, base, retry_rate_limited=True) as proxy:
        assert _post(f"http://127.0.0.1:{proxy.port}/v1/chat/completions", raw) == 200
        rows = _rows(proxy)
        assert len(rows) == 2
        assert rows[0]["upstream_status"] == 429
        assert rows[0]["rate_limited_retry"] is True
        assert "upstream_unanswered" not in rows[0]
        assert rows[1]["upstream_status"] == 200
        assert "upstream_unanswered" not in rows[1]
        assert proxy.snapshot()["llm_unanswered_calls"] == 0


class _SlowSecondAcquire:
    """Limiter whose second acquire blocks past the retry deadline."""

    def __init__(self) -> None:
        self.calls = 0

    def acquire(self, tokens: int) -> None:
        self.calls += 1
        if self.calls >= 2:
            time.sleep(0.4)


def test_deadline_before_send_never_counts(tmp_path, upstream):
    RecordingUpstream.limited_first = 99
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    raw = json.dumps(_payload()).encode()
    with _standalone(
        tmp_path,
        base,
        retry_rate_limited=True,
        request_timeout_s=0.25,
        limiter=_SlowSecondAcquire(),
    ) as proxy:
        # First attempt 429s; the retry attempt never starts (deadline
        # passed in the limiter wait), so the 429 stands as the final
        # answer: one row, no pending-retry row, no unanswered marker.
        url = f"http://127.0.0.1:{proxy.port}/v1/chat/completions"
        assert _post(url, raw) == 429
        rows = _rows(proxy)
        assert len(rows) == 1
        assert rows[0]["upstream_status"] == 429
        assert "upstream_unanswered" not in rows[0]
        assert proxy.snapshot()["llm_unanswered_calls"] == 0


def test_gateway_delta_excludes_runner_route(tmp_path):
    base = f"http://127.0.0.1:{_closed_port()}/v1"

    def embedded(stem: str) -> MeteringProxy:
        return MeteringProxy(
            upstream_llm_base_url=base,
            upstream_embedding_base_url=base,
            llm_api_key=REAL_KEY,
            embedding_api_key="",
            rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
            ledger_path=tmp_path / f"{stem}-ledger.jsonl",
            client_api_key=DUMMY_KEY,
            embedded=True,
        )

    runner_proxy = embedded("runner")
    mem0_proxy = embedded("mem0")
    gateway = GatewayProxy({"runner": runner_proxy, "mem0": mem0_proxy})
    gateway.start()
    try:
        baseline = runner._gateway_unanswered_snapshot(gateway)
        assert baseline == {"mem0": 0}
        raw = json.dumps(_payload()).encode()
        assert _post(f"{gateway.host_route_url('runner')}/chat/completions", raw) == 502
        assert _post(f"{gateway.host_route_url('mem0')}/chat/completions", raw) == 502
        assert runner_proxy.snapshot()["llm_unanswered_calls"] == 1
        assert mem0_proxy.snapshot()["llm_unanswered_calls"] == 1
        # Only the memory route's delta counts.
        assert runner._gateway_unanswered_delta(gateway, baseline) == 1
    finally:
        gateway.stop()


class _FakeProxy:
    def __init__(self, unanswered: int) -> None:
        self._unanswered = unanswered

    def snapshot(self) -> dict:
        return {"llm_unanswered_calls": self._unanswered}


class _FakeGateway:
    def __init__(self, routes: dict) -> None:
        self._routes = routes

    @property
    def routes(self) -> dict:
        return dict(self._routes)


def test_runner_helpers_baseline_and_mid_arm_routes():
    gateway = _FakeGateway(
        {
            "runner": _FakeProxy(9),
            "mem0": _FakeProxy(3),
            "langmem": _FakeProxy(2),
        }
    )
    assert runner._gateway_unanswered_snapshot(gateway) == {"mem0": 3, "langmem": 2}
    # mem0 delta 3-1, langmem registered mid-arm (baseline 0), runner ignored.
    assert runner._gateway_unanswered_delta(gateway, {"mem0": 1}) == 4
    assert runner._gateway_unanswered_delta(None, {"mem0": 1}) == 0
    assert runner._gateway_unanswered_snapshot(None) == {}


def test_attach_extraction_unanswered_stamps_only_with_gateway():
    gateway = _FakeGateway({"mem0": _FakeProxy(2), "runner": _FakeProxy(5)})
    config: dict = {
        "_gateway_proxy": gateway,
        "_gateway_unanswered_baseline": {"mem0": 0},
    }
    stats = runner._attach_extraction_unanswered(config, {"status": "metered_proxy"})
    assert stats["extraction_unanswered_calls"] == 2
    # Offline (no gateway stashed): the key stays absent.
    plain = runner._attach_extraction_unanswered({}, {"status": "x"})
    assert "extraction_unanswered_calls" not in plain
    assert runner._attach_extraction_unanswered(config, None) is None
