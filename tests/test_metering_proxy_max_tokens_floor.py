"""Offline tests for the metering proxy's opt-in max_tokens floor.

The memobase route's vendor startup check asks a reasoning model for 16
tokens, and the model returns no text at that size. A proxy built with
``max_tokens_floor`` raises an explicit chat limit below the floor and
nothing else. These tests pin the raise and its ledger fields, the memory
limits that must pass unchanged, the byte-for-byte body of a route without
the floor, and the argument check.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from harness.metering_proxy import MeteringProxy

REAL_KEY = "real-llm-key-for-test-only"
DUMMY_KEY = "dummy-client-key"


class RecordingUpstream(BaseHTTPRequestHandler):
    """Keeps the raw body of every chat request and answers with ``answer_status``."""

    seen_raw: list[bytes] = []
    answer_status = 200

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        type(self).seen_raw.append(self.rfile.read(length))
        status = type(self).answer_status
        if status == 200:
            payload = {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }
        else:
            payload = {"error": {"message": "upstream refused"}}
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def upstream():
    RecordingUpstream.seen_raw = []
    RecordingUpstream.answer_status = 200
    server = ThreadingHTTPServer(("127.0.0.1", 0), RecordingUpstream)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _route(tmp_path: Path, upstream, name: str, **kwargs) -> MeteringProxy:
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    proxy = MeteringProxy(
        upstream_llm_base_url=base,
        upstream_embedding_base_url="",
        llm_api_key=REAL_KEY,
        embedding_api_key="",
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / f"{name}.jsonl",
        client_api_key=DUMMY_KEY,
        **kwargs,
    )
    proxy.start()
    return proxy


@pytest.fixture()
def floored(tmp_path: Path, upstream):
    proxy = _route(tmp_path, upstream, "floored", max_tokens_floor=256)
    yield proxy
    proxy.stop()


@pytest.fixture()
def plain(tmp_path: Path, upstream):
    proxy = _route(tmp_path, upstream, "plain")
    yield proxy
    proxy.stop()


def _body(**limits) -> bytes:
    payload = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "Test"}],
        **limits,
    }
    return json.dumps(payload).encode("utf-8")


def _post_chat(proxy: MeteringProxy, raw: bytes) -> int:
    request = urllib.request.Request(
        f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
        data=raw,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DUMMY_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def _rows(proxy: MeteringProxy) -> list[dict]:
    text = Path(proxy.ledger_path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_startup_check_limit_is_raised_to_the_floor(floored):
    assert _post_chat(floored, _body(max_tokens=16)) == 200
    assert json.loads(RecordingUpstream.seen_raw[-1])["max_tokens"] == 256
    row = _rows(floored)[-1]
    assert row["max_tokens_original"] == 16
    assert row["max_tokens_floor_applied"] is True
    assert row["finish_reason"] == "stop"
    assert floored.snapshot()["max_tokens_floor_applied"] == 1


@pytest.mark.parametrize("limit", [256, 1024])
def test_memory_limit_at_or_above_the_floor_is_untouched(floored, limit):
    raw = _body(max_tokens=limit)
    assert _post_chat(floored, raw) == 200
    assert RecordingUpstream.seen_raw[-1] == raw
    row = _rows(floored)[-1]
    assert row["max_tokens_original"] == limit
    assert row["max_tokens_floor_applied"] is False
    assert floored.snapshot()["max_tokens_floor_applied"] == 0


def test_max_completion_tokens_below_the_floor_is_raised(floored):
    assert _post_chat(floored, _body(max_completion_tokens=8)) == 200
    sent = json.loads(RecordingUpstream.seen_raw[-1])
    assert sent["max_completion_tokens"] == 256
    assert "max_tokens" not in sent
    row = _rows(floored)[-1]
    assert row["max_tokens_original"] == 8
    assert row["max_tokens_floor_applied"] is True


def test_absent_or_null_limit_is_left_to_the_upstream(floored):
    raw = _body()
    assert _post_chat(floored, raw) == 200
    assert RecordingUpstream.seen_raw[-1] == raw
    assert _post_chat(floored, _body(max_tokens=None)) == 200
    assert json.loads(RecordingUpstream.seen_raw[-1])["max_tokens"] is None
    for row in _rows(floored):
        assert row["max_tokens_original"] is None
        assert row["max_tokens_floor_applied"] is False
    assert floored.snapshot()["max_tokens_floor_applied"] == 0


def test_raised_request_counts_even_when_the_upstream_refuses(floored):
    RecordingUpstream.answer_status = 500
    assert _post_chat(floored, _body(max_tokens=16)) == 500
    assert _rows(floored)[-1]["max_tokens_floor_applied"] is True
    snapshot = floored.snapshot()
    assert snapshot["max_tokens_floor_applied"] == 1
    assert snapshot["llm_upstream_failures"] == 1


def test_route_without_the_floor_keeps_body_and_ledger(plain):
    raw = _body(max_tokens=16)
    assert _post_chat(plain, raw) == 200
    assert RecordingUpstream.seen_raw[-1] == raw
    row = _rows(plain)[-1]
    assert "max_tokens_original" not in row
    assert "max_tokens_floor_applied" not in row
    assert "max_tokens_floor_applied" not in plain.snapshot()


@pytest.mark.parametrize("bad", [0, -1, True, "256", 2.5])
def test_floor_must_be_a_positive_int(tmp_path: Path, upstream, bad):
    with pytest.raises(ValueError, match="max_tokens_floor must be a positive int"):
        _route(tmp_path, upstream, "bad", max_tokens_floor=bad)
