"""Offline tests for gateway prompt_cache_key injection.

Memory products (extraction/dream legs) send no ``prompt_cache_key``,
so the provider's content-addressed prefix cache hit their prompts
across runs (live-measured on mem0: a rerun's first extraction call
came back ~99% cached). ``GatewayProxy`` mints one cache-key base per
gateway instance (one per runner invocation) and route proxies behind
it stamp key-less LLM bodies with ``memroi-gw-<base>-<route>``.

Invariants pinned here (owner requirement: memory-product behavior
must not change beyond the added field):

- the forwarded body differs from the client's ONLY by the injected
  field -- every injection case is checked as deep equality after
  removing ``prompt_cache_key``, and formatting-sensitive payloads are
  checked byte-for-byte (splice insertion, no re-serialization);
- an existing string key (the agent leg's per-task key) is preserved
  byte-for-byte; non-JSON / non-object bodies forward unchanged;
- retries of one logical request (absorbed 429s on memory routes)
  reuse the same key, because injection happens once before the loop;
- the route-scoped patches (reasoning effort, tool_choice,
  max_tokens floor, embedding encoding_format) behave exactly as
  before, independently of the injection, and the embedding leg is
  never stamped.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from harness.metering_proxy import (
    GatewayProxy,
    MeteringProxy,
    _inject_prompt_cache_key,
)

REAL_KEY = "real-llm-key-for-test-only"
DUMMY_KEY = "dummy-client-key"
ROUTE = "mem0"
KEY_RE = re.compile(r"^memroi-gw-[0-9a-f]{12}-(?P<route>.+)$")


class RecordingUpstream(BaseHTTPRequestHandler):
    """Keeps the raw body of every request; optionally 429s first."""

    seen_raw: list[bytes] = []
    calls = 0
    limited_first = 0
    overload_first = 0
    overload_status = 500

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
        elif type(self).calls <= type(self).overload_first:
            body = b'{"error":{"message":"backend_unavailable"}}'
            self.send_response(int(type(self).overload_status))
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
    RecordingUpstream.overload_first = 0
    RecordingUpstream.overload_status = 500
    server = ThreadingHTTPServer(("127.0.0.1", 0), RecordingUpstream)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _embedded(tmp_path: Path, upstream, stem: str, **kwargs) -> MeteringProxy:
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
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
def _running_gateway(tmp_path, upstream, route=ROUTE, stem="gw", **kwargs):
    proxy = _embedded(tmp_path, upstream, stem, **kwargs)
    gateway = GatewayProxy({route: proxy})
    gateway.start()
    try:
        yield gateway, proxy
    finally:
        gateway.stop()


def _post_gateway(gateway, route, raw: bytes, path="/chat/completions") -> int:
    request = urllib.request.Request(
        f"{gateway.host_route_url(route)}{path}",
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


def _parsed(raw: bytes) -> dict:
    return json.loads(raw)


def _without_cache_key(raw: bytes) -> dict:
    """The forwarded body minus prompt_cache_key (deep-equality view)."""

    body = _parsed(raw)
    body.pop("prompt_cache_key", None)
    return body


def _assert_only_cache_key_added(original: bytes, captured: bytes) -> str:
    key = _parsed(captured)["prompt_cache_key"]
    assert _without_cache_key(captured) == _without_cache_key(original)
    return key


def test_absent_key_injected_with_gateway_prefix_route_suffix_and_ledger(
    tmp_path, upstream
):
    raw = json.dumps(_payload()).encode()
    with _running_gateway(tmp_path, upstream) as (gateway, proxy):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        key = _assert_only_cache_key_added(raw, RecordingUpstream.seen_raw[-1])
        match = KEY_RE.match(key)
        assert match is not None
        assert match.group("route") == ROUTE
        # The used key is evidence in the ledger row.
        assert _rows(proxy)[-1]["prompt_cache_key"] == key
        # Stable within the gateway instance on the next request too.
        assert _post_gateway(gateway, ROUTE, raw) == 200
        assert _parsed(RecordingUpstream.seen_raw[-1])["prompt_cache_key"] == key


def test_two_gateway_instances_mint_different_keys(tmp_path, upstream):
    raw = json.dumps(_payload()).encode()
    keys = []
    for stem in ("gw-a", "gw-b"):
        with _running_gateway(tmp_path, upstream, stem=stem) as (gateway, _proxy):
            assert _post_gateway(gateway, ROUTE, raw) == 200
            keys.append(_parsed(RecordingUpstream.seen_raw[-1])["prompt_cache_key"])
    assert keys[0] != keys[1]
    assert all(KEY_RE.match(key) for key in keys)


def test_routes_share_one_base_and_keep_existing_strings(tmp_path, upstream):
    # One gateway, two routes: same base, route suffix differs. The
    # runner route's existing string key (agent leg) passes untouched
    # while the memory route's absent key is stamped.
    runner = _embedded(tmp_path, upstream, "runner")
    mem0 = _embedded(tmp_path, upstream, "mem0")
    gateway = GatewayProxy({"runner": runner, "mem0": mem0})
    gateway.start()
    try:
        agent_raw = json.dumps(_payload(prompt_cache_key="memroi-run1-task1")).encode()
        assert _post_gateway(gateway, "runner", agent_raw) == 200
        assert RecordingUpstream.seen_raw[-1] == agent_raw

        memory_raw = json.dumps(_payload()).encode()
        assert _post_gateway(gateway, "mem0", memory_raw) == 200
        key = _assert_only_cache_key_added(memory_raw, RecordingUpstream.seen_raw[-1])
        assert key.endswith(f"-{ROUTE}")
        assert _rows(runner)[-1]["prompt_cache_key"] == "memroi-run1-task1"
    finally:
        gateway.stop()


def test_existing_string_key_preserved_byte_for_byte(tmp_path, upstream):
    raw = json.dumps(_payload(prompt_cache_key="memroi-abc123-task-9")).encode()
    with _running_gateway(tmp_path, upstream) as (gateway, proxy):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        assert RecordingUpstream.seen_raw[-1] == raw
        assert _rows(proxy)[-1]["prompt_cache_key"] == "memroi-abc123-task-9"


@pytest.mark.parametrize(
    ("value", "token"),
    [(False, b"false"), (None, b"null")],
)
def test_false_and_null_keys_replaced_in_place(tmp_path, upstream, value, token):
    raw = json.dumps(_payload(prompt_cache_key=value)).encode()
    assert raw.count(token) == 1
    with _running_gateway(tmp_path, upstream) as (gateway, proxy):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        captured = RecordingUpstream.seen_raw[-1]
        key = _assert_only_cache_key_added(raw, captured)
        assert KEY_RE.match(key)
        # Byte-preserving: the capture is the original with only the
        # false/null token swapped for the quoted key.
        assert captured == raw.replace(token, json.dumps(key).encode())
        assert _rows(proxy)[-1]["prompt_cache_key"] == key


def test_escaped_key_token_value_replaced(tmp_path, upstream):
    # The member name is spelled with a unicode escape; the scanner
    # compares keys decoded, so the null value is still replaced and
    # the original key token bytes survive.
    raw = b'{"model": "muse-ember-1.1", "prompt\\u005fcache_key": null}'
    with _running_gateway(tmp_path, upstream) as (gateway, _proxy):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        captured = RecordingUpstream.seen_raw[-1]
        key = _assert_only_cache_key_added(raw, captured)
        assert KEY_RE.match(key)
        assert captured == raw.replace(b"null", json.dumps(key).encode())


@pytest.mark.parametrize(
    "raw",
    [
        b"not json {prompt_cache_key",
        b"[1, 2, 3]",
        b'"just a string"',
        b'{"model": "muse-ember-1.1", "prompt_cache_key": false',
        b"",
    ],
)
def test_non_object_bodies_forwarded_byte_for_byte(tmp_path, upstream, raw):
    with _running_gateway(tmp_path, upstream) as (gateway, _proxy):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        assert RecordingUpstream.seen_raw[-1] == raw


def test_injection_preserves_original_bytes_and_values(tmp_path, upstream):
    # Whitespace, \u escapes, exponent/small/large number spellings and
    # a fake prompt_cache_key pattern inside a string value must all
    # survive: the capture is the original with the insertion spliced in.
    raw = (
        b'{  "model" : "muse-ember-1.1" ,\n'
        b' "messages" : [ {"role":"user","content":'
        b'"\\u043f\\u0440\\u0438\\u0432\\u0435\\u0442 '
        b'{\\"prompt_cache_key\\": false}"} ],'
        b' "temperature" : 1e2, "max_tokens" : 10000000000000000000 }'
    )
    with _running_gateway(tmp_path, upstream) as (gateway, _proxy):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        captured = RecordingUpstream.seen_raw[-1]
        key = _assert_only_cache_key_added(raw, captured)
        assert KEY_RE.match(key)
        inserted = b'"prompt_cache_key":' + json.dumps(key).encode() + b","
        assert captured.replace(inserted, b"", 1) == raw
        assert b"\\u043f\\u0440" in captured
        assert b"1e2" in captured
        assert b"10000000000000000000" in captured


def test_retry_attempts_of_one_request_share_the_key(tmp_path, upstream):
    RecordingUpstream.limited_first = 2
    raw = json.dumps(_payload()).encode()
    with _running_gateway(tmp_path, upstream, retry_rate_limited=True) as (
        gateway,
        proxy,
    ):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        assert RecordingUpstream.calls == 3
        keys = [
            _assert_only_cache_key_added(raw, seen)
            for seen in RecordingUpstream.seen_raw
        ]
        assert len(set(keys)) == 1
        assert [row["prompt_cache_key"] for row in _rows(proxy)] == [keys[0]] * 3


def test_stream_true_rejected_before_any_injection(tmp_path, upstream):
    raw = json.dumps(_payload(stream=True)).encode()
    with _running_gateway(tmp_path, upstream) as (gateway, proxy):
        assert _post_gateway(gateway, ROUTE, raw) == 400
        assert RecordingUpstream.seen_raw == []
        row = _rows(proxy)[-1]
        assert row["rejected_stream"] is True
        assert "prompt_cache_key" not in row


def test_reasoning_patch_and_injection_together(tmp_path, upstream):
    original = _payload(reasoning_effort="high")
    raw = json.dumps(original).encode()
    with _running_gateway(tmp_path, upstream, reasoning_effort="minimal") as (
        gateway,
        proxy,
    ):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        captured = RecordingUpstream.seen_raw[-1]
        key = _parsed(captured)["prompt_cache_key"]
        assert KEY_RE.match(key)
        assert _without_cache_key(captured) == {
            **original,
            "reasoning_effort": "minimal",
        }
        row = _rows(proxy)[-1]
        assert row["reasoning_effort_original"] == "high"
        assert row["prompt_cache_key"] == key


def test_tool_choice_patch_and_injection_together(tmp_path, upstream):
    tools = [{"type": "function", "function": {"name": "f"}}]
    original = _payload(tools=tools, tool_choice="required")
    raw = json.dumps(original).encode()
    with _running_gateway(tmp_path, upstream, normalize_tool_choice=True) as (
        gateway,
        proxy,
    ):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        captured = RecordingUpstream.seen_raw[-1]
        key = _parsed(captured)["prompt_cache_key"]
        assert KEY_RE.match(key)
        assert _without_cache_key(captured) == {**original, "tool_choice": "auto"}
        row = _rows(proxy)[-1]
        assert row["tool_choice_rewritten"] is True
        assert row["prompt_cache_key"] == key


def test_max_tokens_floor_and_injection_together(tmp_path, upstream):
    original = _payload(max_tokens=16)
    raw = json.dumps(original).encode()
    with _running_gateway(tmp_path, upstream, max_tokens_floor=256) as (gateway, proxy):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        captured = RecordingUpstream.seen_raw[-1]
        key = _parsed(captured)["prompt_cache_key"]
        assert KEY_RE.match(key)
        assert _without_cache_key(captured) == {**original, "max_tokens": 256}
        row = _rows(proxy)[-1]
        assert row["max_tokens_original"] == 16
        assert row["max_tokens_floor_applied"] is True
        assert row["prompt_cache_key"] == key


def test_embedding_leg_never_stamped_but_encoding_patch_works(tmp_path, upstream):
    payload = {"model": "nomic", "input": ["x"], "encoding_format": "base64"}
    raw = json.dumps(payload).encode()
    with _running_gateway(
        tmp_path, upstream, normalize_embedding_encoding_format=True
    ) as (gateway, proxy):
        assert _post_gateway(gateway, ROUTE, raw, path="/embeddings") == 200
        captured = _parsed(RecordingUpstream.seen_raw[-1])
        assert captured["encoding_format"] == "float"
        assert "prompt_cache_key" not in captured
        assert "prompt_cache_key" not in _rows(proxy)[-1]


def test_standalone_proxy_without_gateway_forwards_unchanged(tmp_path, upstream):
    # Injection is a gateway property (per-run base minted by
    # GatewayProxy); a standalone MeteringProxy keeps byte-for-byte
    # forwarding exactly as before.
    raw = json.dumps(_payload()).encode()
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    proxy = MeteringProxy(
        upstream_llm_base_url=base,
        upstream_embedding_base_url=base,
        llm_api_key=REAL_KEY,
        embedding_api_key=REAL_KEY,
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / "standalone-ledger.jsonl",
        client_api_key=DUMMY_KEY,
    )
    proxy.start()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
            data=raw,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {DUMMY_KEY}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            assert response.status == 200
        assert RecordingUpstream.seen_raw[-1] == raw
        assert "prompt_cache_key" not in _rows(proxy)[-1]
    finally:
        proxy.stop()


@pytest.mark.parametrize(
    "raw",
    [
        b'{"model":"m",',
        b"{",
        b'{"model":"m"',
        b'{"model":"m"} garbage',
        b"{} garbage",
        b'{"model":"m"},',
        b"",
    ],
)
def test_inject_helper_rejects_incomplete_or_dirty_objects(raw):
    # The _handle gate (request_body_is_json_object) keeps truncated
    # bodies off this path in production, but the helper itself must
    # never splice a field into unterminated or garbage-trailing text:
    # only a complete top-level object may be injected into.
    assert _inject_prompt_cache_key(raw, "memroi-gw-x-mem0") is None


@pytest.mark.parametrize(
    "raw",
    [
        b'{"model":"m"}',
        b'{"model":"m"}  \n\t ',
        b"{} \n",
        b'{"prompt_cache_key":false}  ',
    ],
)
def test_inject_helper_accepts_complete_objects_with_trailing_whitespace(raw):
    out = _inject_prompt_cache_key(raw, "memroi-gw-x-mem0")
    assert out is not None
    assert _without_cache_key(out) == _without_cache_key(raw)
    assert _parsed(out)["prompt_cache_key"] == "memroi-gw-x-mem0"


def test_surrogate_client_key_wire_unchanged_ledger_sanitized(tmp_path, upstream):
    # A client key with a lone surrogate ("bad\ud800key" in JSON text)
    # reaches the ledger writer, which dumps ensure_ascii=False into a
    # UTF-8 file: unsanitized, that raised UnicodeEncodeError after a
    # 200 upstream answer and the client saw a dropped connection.
    # The wire value must pass through untouched; only the ledger copy
    # is sanitized (backslash-replaced, truncated like tool_choice).
    raw = json.dumps(_payload(prompt_cache_key="bad\ud800key")).encode()
    with _running_gateway(tmp_path, upstream) as (gateway, proxy):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        captured = RecordingUpstream.seen_raw[-1]
        assert captured == raw
        assert _parsed(captured)["prompt_cache_key"] == "bad\ud800key"
        row = _rows(proxy)[-1]
        assert row["prompt_cache_key"] == "bad\\ud800key"

        long_raw = json.dumps(_payload(prompt_cache_key="k" * 600)).encode()
        assert _post_gateway(gateway, ROUTE, long_raw) == 200
        assert _parsed(RecordingUpstream.seen_raw[-1])["prompt_cache_key"] == (
            "k" * 600
        )
        assert _rows(proxy)[-1]["prompt_cache_key"] == "k" * 512


def test_cache_key_base_property_matches_stamped_keys(tmp_path, upstream):
    # The runner declares the gateway's actual base in the manifest
    # (run-level gateway_prompt_cache_key block); the property must be
    # that same base, read-only, minted once per instance.
    raw = json.dumps(_payload()).encode()
    with _running_gateway(tmp_path, upstream) as (gateway, _proxy):
        base = gateway.cache_key_base
        assert re.fullmatch(r"[0-9a-f]{12}", base)
        assert _post_gateway(gateway, ROUTE, raw) == 200
        key = _parsed(RecordingUpstream.seen_raw[-1])["prompt_cache_key"]
        assert key == f"memroi-gw-{base}-{ROUTE}"
        with pytest.raises(AttributeError):
            gateway.cache_key_base = "0" * 12  # type: ignore[misc]


def test_overload_5xx_rotates_gateway_cache_key_and_persists(tmp_path, upstream):
    RecordingUpstream.overload_first = 2
    RecordingUpstream.overload_status = 500
    raw = json.dumps(_payload()).encode()
    with _running_gateway(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        sleep=lambda _s: None,
    ) as (gateway, proxy):
        base = gateway.cache_key_base
        assert _post_gateway(gateway, ROUTE, raw) == 200
        assert _post_gateway(gateway, ROUTE, raw) == 200
        assert RecordingUpstream.calls == 4
        sent_keys = [
            _parsed(seen)["prompt_cache_key"] for seen in RecordingUpstream.seen_raw
        ]
        assert sent_keys == [
            f"memroi-gw-{base}-{ROUTE}",
            f"memroi-gw-{base}-{ROUTE}-f1",
            f"memroi-gw-{base}-{ROUTE}-f2",
            f"memroi-gw-{base}-{ROUTE}-f2",
        ]
        assert [row["prompt_cache_key"] for row in _rows(proxy)] == sent_keys


def test_overload_5xx_does_not_overwrite_client_cache_key(tmp_path, upstream):
    RecordingUpstream.overload_first = 1
    RecordingUpstream.overload_status = 503
    raw = json.dumps(_payload(prompt_cache_key="client-owned-key")).encode()
    with _running_gateway(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        sleep=lambda _s: None,
    ) as (gateway, proxy):
        assert _post_gateway(gateway, ROUTE, raw) == 200
        assert RecordingUpstream.calls == 2
        assert [
            _parsed(seen)["prompt_cache_key"] for seen in RecordingUpstream.seen_raw
        ] == ["client-owned-key", "client-owned-key"]
        assert [row["prompt_cache_key"] for row in _rows(proxy)] == [
            "client-owned-key",
            "client-owned-key",
        ]
