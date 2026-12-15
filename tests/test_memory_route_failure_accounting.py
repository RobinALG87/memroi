"""Memory-route 429 retry and arm-wide failure counters (v5 audit).

The v5 runs showed 17 failed ReMe extraction calls (429 from the one
provider quota every arm shares at once) and no way to see the same
failures, or memory replies cut at ``max_tokens``, on the Hindsight,
Cognee and LedgerMind arms. These tests pin both fixes:

- a memory route proxy (``retry_rate_limited=True``) waits and retries
  a 429 instead of handing it to the memory product, counts each
  absorbed 429 as ``llm_rate_limited_retries`` and only a call that
  still fails as ``llm_upstream_failures``; the runner route keeps the
  old pass-through behavior;
- the arm-end route deltas (length cuts, upstream failures, absorbed
  429s, embedding failures) reach the arm's ``memory_extraction``
  metrics on every memory arm with a route proxy; Graphiti and
  claude-mem own one proxy per family, and their counts are summed with
  each family counted once;
- every run's manifest records its ``launch`` block (argv, the
  ``--config`` overlay's absolute path and sha256, the interpreter).
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import platform
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import session_action_baselines as sab  # noqa: E402
from harness.metering_proxy import MeteringProxy, _retry_after_delay  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

LLM_KEY = "llm-key-for-test-only"
CLIENT_KEY = "client-key-for-test-only"
PAYLOAD = {"model": "muse-ember-1.1", "messages": [{"role": "user", "content": "hi"}]}


class RateLimitedUpstream(BaseHTTPRequestHandler):
    """Answers 429 for the first ``limited`` calls, then 200."""

    limited = 0
    limited_status = 429
    # Per-call answers (1-based call index); overrides limited/limited_status.
    statuses: list[int] | None = None
    retry_after: str | None = "3"
    calls = 0
    # Deadline-test hooks: advance a fake monotonic clock by this much
    # per call (simulated attempt duration), or really sleep this long
    # before answering 200.
    clock = None
    advance_per_call_s = 0.0
    delay_before_200_s = 0.0

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        cls = type(self)
        cls.calls += 1
        if cls.clock is not None and cls.advance_per_call_s:
            cls.clock.advance(cls.advance_per_call_s)
        if cls.statuses is not None:
            answer = cls.statuses[cls.calls - 1] if cls.calls <= len(cls.statuses) else 200
            failing, failing_status = answer != 200, answer
        else:
            failing, failing_status = cls.calls <= cls.limited, cls.limited_status
        if failing:
            body = b'{"error":{"message":"rate limited"}}'
            self.send_response(failing_status)
            if cls.retry_after is not None:
                self.send_header("Retry-After", cls.retry_after)
        else:
            if cls.delay_before_200_s:
                time.sleep(cls.delay_before_200_s)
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
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The proxy cut this attempt off at its deadline.
            pass


@pytest.fixture()
def upstream():
    RateLimitedUpstream.limited = 0
    RateLimitedUpstream.limited_status = 429
    RateLimitedUpstream.statuses = None
    RateLimitedUpstream.retry_after = "3"
    RateLimitedUpstream.calls = 0
    RateLimitedUpstream.clock = None
    RateLimitedUpstream.advance_per_call_s = 0.0
    RateLimitedUpstream.delay_before_200_s = 0.0
    server = ThreadingHTTPServer(("127.0.0.1", 0), RateLimitedUpstream)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


class CountingLimiter:
    def __init__(self) -> None:
        self.acquired = 0

    def acquire(self, estimated_tokens: int) -> None:
        self.acquired += 1


class FakeMonotonicClock:
    """Controllable monotonic time: only moves when a test advances it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class AdvancingLimiter:
    """Limiter whose acquire advances the fake clock, per call."""

    def __init__(self, clock: FakeMonotonicClock, advances: list[float]) -> None:
        self._clock = clock
        self._advances = list(advances)
        self.acquired = 0

    def acquire(self, estimated_tokens: int) -> None:
        self.acquired += 1
        idx = min(self.acquired - 1, len(self._advances) - 1)
        self._clock.advance(self._advances[idx])


def _fake_sleep(clock: FakeMonotonicClock, sleeps: list[float]):
    def _sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(seconds)

    return _sleep


def _make_proxy(tmp_path: Path, upstream, **kwargs) -> tuple[MeteringProxy, list]:
    sleeps: list[float] = []
    sleep_fn = kwargs.pop("sleep", sleeps.append)
    embedding_url = kwargs.pop("upstream_embedding_base_url", "")
    proxy = MeteringProxy(
        upstream_llm_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
        upstream_embedding_base_url=embedding_url,
        llm_api_key=LLM_KEY,
        embedding_api_key="",
        rates={"input": 0.0, "output": 0.0},
        ledger_path=tmp_path / "ledger.jsonl",
        client_api_key=CLIENT_KEY,
        sleep=sleep_fn,
        **kwargs,
    )
    proxy.start()
    return proxy, sleeps


def _post(proxy: MeteringProxy) -> int:
    request = urllib.request.Request(
        f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
        data=json.dumps(PAYLOAD).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {CLIENT_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def _post_embedding(proxy: MeteringProxy, key: str = CLIENT_KEY) -> int:
    request = urllib.request.Request(
        f"http://127.0.0.1:{proxy.port}/v1/embeddings",
        data=json.dumps({"model": "nomic", "input": "hi"}).encode(),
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


def _closed_port() -> int:
    """A loopback port with nothing listening, so connections are refused."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _rows(proxy: MeteringProxy) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(proxy.ledger_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_memory_route_retries_429_and_counts_it_apart(tmp_path, upstream):
    RateLimitedUpstream.limited = 2
    limiter = CountingLimiter()
    proxy, sleeps = _make_proxy(
        tmp_path, upstream, retry_rate_limited=True, limiter=limiter
    )
    try:
        assert _post(proxy) == 200
    finally:
        proxy.stop()
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 1
    assert snap["llm_rate_limited_retries"] == 2
    assert snap["llm_upstream_failures"] == 0
    # Retry-After honored; every attempt goes through the shared limiter.
    assert sleeps == [3.0, 3.0]
    assert limiter.acquired == 3
    rows = _rows(proxy)
    assert [row.get("rate_limited_retry", False) for row in rows] == [
        True,
        True,
        False,
    ]
    assert [row["upstream_status"] for row in rows] == [429, 429, 200]
    assert rows[-1]["rate_limited_retries"] == 2


def test_runner_route_keeps_passing_429_through(tmp_path, upstream):
    RateLimitedUpstream.limited = 1
    proxy, sleeps = _make_proxy(tmp_path, upstream)
    try:
        assert _post(proxy) == 429
    finally:
        proxy.stop()
    snap = proxy.snapshot()
    assert snap["llm_upstream_failures"] == 1
    assert snap["llm_rate_limited_retries"] == 0
    assert sleeps == []
    assert RateLimitedUpstream.calls == 1


def test_retries_stop_after_the_limit_and_count_one_failure(tmp_path, upstream):
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.retry_after = None
    proxy, sleeps = _make_proxy(tmp_path, upstream, retry_rate_limited=True)
    try:
        assert _post(proxy) == 429
    finally:
        proxy.stop()
    snap = proxy.snapshot()
    assert snap["llm_rate_limited_retries"] == 6
    assert snap["llm_upstream_failures"] == 1
    # Exponential backoff without Retry-After.
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    assert RateLimitedUpstream.calls == 7


def test_no_retry_past_the_proxy_request_timeout(tmp_path, upstream):
    RateLimitedUpstream.limited = 1
    RateLimitedUpstream.retry_after = "30"
    proxy, sleeps = _make_proxy(
        tmp_path, upstream, retry_rate_limited=True, request_timeout_s=5.0
    )
    try:
        assert _post(proxy) == 429
    finally:
        proxy.stop()
    assert sleeps == []
    assert proxy.snapshot()["llm_upstream_failures"] == 1


def test_deadline_passed_during_limiter_wait_forwards_no_attempt(tmp_path, upstream):
    # Retry-After (1 s) fits the 2 s deadline, but the second attempt's
    # limiter wait carries the clock past it: the attempt must not be
    # forwarded, the absorbed 429 must not count as a retry (no attempt
    # followed it), the last 429 stands, and the failure counts once.
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.retry_after = "1"
    clock = FakeMonotonicClock()
    sleeps: list[float] = []
    limiter = AdvancingLimiter(clock, [0.0, 1.5])
    proxy, _unused = _make_proxy(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        request_timeout_s=2.0,
        limiter=limiter,
        monotonic_clock=clock,
        sleep=_fake_sleep(clock, sleeps),
    )
    try:
        status = _post(proxy)
    finally:
        proxy.stop()
    assert status == 429
    assert RateLimitedUpstream.calls == 1
    assert limiter.acquired == 2
    assert sleeps == [1.0]
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 0
    assert snap["llm_rate_limited_retries"] == 0
    assert snap["llm_upstream_failures"] == 1
    rows = _rows(proxy)
    assert len(rows) == 1
    assert rows[0]["upstream_status"] == 429
    assert not rows[0].get("rate_limited_retry", False)
    assert rows[0].get("rate_limited_retries", 0) == 0


def test_deadline_counts_sleeps_and_attempt_durations(tmp_path, upstream):
    # Each attempt lasts 0.5 s on the fake clock and the sleep lasts
    # 1 s: after the second attempt the cumulative 2.0 s reaches the
    # 2 s route timeout exactly, so no third attempt is forwarded.
    clock = FakeMonotonicClock()
    sleeps: list[float] = []
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.retry_after = "1"
    RateLimitedUpstream.clock = clock
    RateLimitedUpstream.advance_per_call_s = 0.5
    proxy, _unused = _make_proxy(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        request_timeout_s=2.0,
        monotonic_clock=clock,
        sleep=_fake_sleep(clock, sleeps),
    )
    try:
        status = _post(proxy)
    finally:
        proxy.stop()
    assert status == 429
    assert RateLimitedUpstream.calls == 2
    assert sleeps == [1.0]
    assert clock.now == 2.0
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 0
    # Only the first 429 was followed by a real attempt.
    assert snap["llm_rate_limited_retries"] == 1
    assert snap["llm_upstream_failures"] == 1
    rows = _rows(proxy)
    assert [row["upstream_status"] for row in rows] == [429, 429]
    assert [bool(row.get("rate_limited_retry", False)) for row in rows] == [
        True,
        False,
    ]
    assert rows[-1]["rate_limited_retries"] == 1


def test_slow_retry_attempt_is_cut_off_at_the_route_deadline(tmp_path, upstream):
    # Real-clock version of the reviewer probe: the retry would answer
    # 0.9 s after starting its attempt, but only ~0.7 s of the 1 s route
    # timeout remains after the 0.3 s Retry-After wait, so the attempt
    # is cut off instead of being accepted past the deadline.
    RateLimitedUpstream.limited = 1
    RateLimitedUpstream.retry_after = "0.3"
    RateLimitedUpstream.delay_before_200_s = 0.9
    proxy, _unused = _make_proxy(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        request_timeout_s=1.0,
        sleep=time.sleep,
    )
    try:
        started_real = time.monotonic()
        status = _post(proxy)
        elapsed_s = time.monotonic() - started_real
    finally:
        proxy.stop()
    assert status == 502
    assert elapsed_s < 1.6
    assert RateLimitedUpstream.calls == 2
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 0
    assert snap["llm_rate_limited_retries"] == 1
    assert snap["llm_upstream_failures"] == 1


def test_embedding_429_is_never_retried(tmp_path, upstream):
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.retry_after = "1"
    proxy, sleeps = _make_proxy(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        upstream_embedding_base_url=(
            f"http://127.0.0.1:{upstream.server_address[1]}/v1"
        ),
    )
    try:
        assert _post_embedding(proxy) == 429
    finally:
        proxy.stop()
    assert RateLimitedUpstream.calls == 1
    assert sleeps == []
    snap = proxy.snapshot()
    assert snap["llm_rate_limited_retries"] == 0
    assert snap["llm_upstream_failures"] == 0
    assert snap["embedding_calls"] == 0


def test_llm_500_retries_on_memory_route_then_counts_once(tmp_path, upstream):
    # 500 rides the overload opt-in: five exponential retries from a 2 s
    # base (2, 4, 8, 16, 32 s), then the last 500 stands and counts once.
    # A terminal 500 is an answered status, never ``unanswered``.
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.limited_status = 500
    RateLimitedUpstream.retry_after = None
    proxy, sleeps = _make_proxy(tmp_path, upstream, retry_rate_limited=True)
    try:
        assert _post(proxy) == 500
    finally:
        proxy.stop()
    assert RateLimitedUpstream.calls == 6
    assert sleeps == [2.0, 4.0, 8.0, 16.0, 32.0]
    assert all(b > a for a, b in zip(sleeps, sleeps[1:]))
    snap = proxy.snapshot()
    assert snap["upstream_overload_retries"] == 5
    assert snap["llm_rate_limited_retries"] == 0
    assert snap["llm_upstream_failures"] == 1
    assert snap["llm_unanswered_calls"] == 0
    rows = _rows(proxy)
    assert [row["upstream_status"] for row in rows] == [500] * 6
    assert [bool(row.get("upstream_overload_retry", False)) for row in rows] == [
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    assert not any(row.get("rate_limited_retry", False) for row in rows)
    assert not any(row.get("upstream_unanswered", False) for row in rows)
    assert rows[-1]["upstream_overload_retries"] == 5


def test_overload_answers_retry_on_exponential_pauses_then_count_once(
    tmp_path, upstream
):
    # 500/502/503/504 ride the same opt-in as 429: five retries on
    # exponential pauses from a 2 s base (2, 4, 8, 16, 32 s; no
    # Retry-After sent here). The last answer then stands and counts
    # once as an upstream failure.
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.limited_status = 503
    RateLimitedUpstream.retry_after = None
    proxy, sleeps = _make_proxy(tmp_path, upstream, retry_rate_limited=True)
    try:
        assert _post(proxy) == 503
    finally:
        proxy.stop()
    assert RateLimitedUpstream.calls == 6
    assert sleeps == [2.0, 4.0, 8.0, 16.0, 32.0]
    assert all(b > a for a, b in zip(sleeps, sleeps[1:]))
    snap = proxy.snapshot()
    assert snap["upstream_overload_retries"] == 5
    assert snap["llm_rate_limited_retries"] == 0
    assert snap["llm_upstream_failures"] == 1
    rows = _rows(proxy)
    assert [row["upstream_status"] for row in rows] == [503] * 6
    assert [bool(row.get("upstream_overload_retry", False)) for row in rows] == [
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    assert not any(row.get("rate_limited_retry", False) for row in rows)
    assert rows[-1]["upstream_overload_retries"] == 5


@pytest.mark.parametrize(
    ("retry_after", "expected_sleeps"),
    [("3", [3.0] * 5), ("600", [60.0] * 5)],
)
def test_overload_honours_retry_after_with_cap(
    tmp_path, upstream, retry_after, expected_sleeps
):
    # A valid Retry-After on overload is honoured exactly (cap 60 s),
    # like the 429 branch; it no longer is ignored for overload.
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.limited_status = 503
    RateLimitedUpstream.retry_after = retry_after
    proxy, sleeps = _make_proxy(tmp_path, upstream, retry_rate_limited=True)
    try:
        assert _post(proxy) == 503
    finally:
        proxy.stop()
    assert RateLimitedUpstream.calls == 6
    assert sleeps == expected_sleeps
    snap = proxy.snapshot()
    assert snap["upstream_overload_retries"] == 5
    assert snap["llm_upstream_failures"] == 1


@pytest.mark.parametrize("retry_after", ["-3", "nan"])
def test_overload_invalid_retry_after_falls_back_to_exponent(
    tmp_path, upstream, retry_after
):
    # Negative/non-finite Retry-After is invalid, not immediate: the
    # 2 s-base exponential backoff applies.
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.limited_status = 503
    RateLimitedUpstream.retry_after = retry_after
    proxy, sleeps = _make_proxy(tmp_path, upstream, retry_rate_limited=True)
    try:
        assert _post(proxy) == 503
    finally:
        proxy.stop()
    assert RateLimitedUpstream.calls == 6
    assert sleeps == [2.0, 4.0, 8.0, 16.0, 32.0]
    assert proxy.snapshot()["upstream_overload_retries"] == 5


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_overload_then_success_is_absorbed_and_counted_apart(
    tmp_path, upstream, status
):
    RateLimitedUpstream.limited = 2
    RateLimitedUpstream.limited_status = status
    RateLimitedUpstream.retry_after = None
    proxy, sleeps = _make_proxy(tmp_path, upstream, retry_rate_limited=True)
    try:
        assert _post(proxy) == 200
    finally:
        proxy.stop()
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 1
    assert snap["upstream_overload_retries"] == 2
    assert snap["llm_rate_limited_retries"] == 0
    assert snap["llm_upstream_failures"] == 0
    assert sleeps == [2.0, 4.0]
    rows = _rows(proxy)
    assert [row["upstream_status"] for row in rows] == [status, status, 200]
    assert rows[-1]["upstream_overload_retries"] == 2


def test_overload_retry_must_start_inside_the_route_deadline(tmp_path, upstream):
    # Each attempt lasts 0.5 s on the fake clock. The pauses 2 s and 4 s
    # fit the 10 s route timeout; the third pause (8 s) would start at
    # 7.5 s elapsed and end past the deadline, so it is not taken and the
    # last 503 stands (its pending row is never ledgered).
    clock = FakeMonotonicClock()
    sleeps: list[float] = []
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.limited_status = 503
    RateLimitedUpstream.retry_after = None
    RateLimitedUpstream.clock = clock
    RateLimitedUpstream.advance_per_call_s = 0.5
    proxy, _unused = _make_proxy(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        request_timeout_s=10.0,
        monotonic_clock=clock,
        sleep=_fake_sleep(clock, sleeps),
    )
    try:
        assert _post(proxy) == 503
    finally:
        proxy.stop()
    assert RateLimitedUpstream.calls == 3
    assert sleeps == [2.0, 4.0]
    assert clock.now == 7.5
    snap = proxy.snapshot()
    assert snap["upstream_overload_retries"] == 2
    assert snap["llm_upstream_failures"] == 1


@pytest.mark.parametrize("status", [502, 500])
def test_runner_route_passes_overload_through(tmp_path, upstream, status):
    # Runner route (retry flag off): the gateway forwards 500/502 1:1;
    # only the agent/judge client retries them there.
    RateLimitedUpstream.limited = 1
    RateLimitedUpstream.limited_status = status
    proxy, sleeps = _make_proxy(tmp_path, upstream)
    try:
        assert _post(proxy) == status
    finally:
        proxy.stop()
    snap = proxy.snapshot()
    assert snap["upstream_overload_retries"] == 0
    assert snap["llm_upstream_failures"] == 1
    assert sleeps == []
    assert RateLimitedUpstream.calls == 1


def test_overload_and_429_keep_separate_budgets(tmp_path, upstream):
    # 429, 500, 429, then 200, without Retry-After. Each absorbed answer
    # lands in its own counter and its own exponent: the 429 pauses are
    # 1, 2 (base 1, attempts 0/1) and the overload pause in between is
    # the 2 s base (attempt 0) -- the overload retry does not shift the
    # 429 exponent. (With RA="3" sent on every failing answer, overload
    # honours it too and all three pauses would be 3.0.)
    RateLimitedUpstream.statuses = [429, 500, 429]
    RateLimitedUpstream.retry_after = None
    proxy, sleeps = _make_proxy(tmp_path, upstream, retry_rate_limited=True)
    try:
        assert _post(proxy) == 200
    finally:
        proxy.stop()
    assert sleeps == [1.0, 2.0, 2.0]
    snap = proxy.snapshot()
    assert snap["llm_rate_limited_retries"] == 2
    assert snap["upstream_overload_retries"] == 1
    assert snap["llm_upstream_failures"] == 0


def test_retry_after_delay_parsing():
    assert _retry_after_delay("2.5", 0) == 2.5
    assert _retry_after_delay("600", 0) == 60.0
    assert _retry_after_delay(None, 3) == 8.0
    assert _retry_after_delay("not a date", 1) == 2.0
    # Overload base 2.0: 2, 4, 8, 16, 32 s; valid RA capped at 60 s;
    # invalid RA falls back to the same base-2 exponent.
    assert _retry_after_delay(None, 0, base=2.0) == 2.0
    assert _retry_after_delay(None, 2, base=2.0) == 8.0
    assert _retry_after_delay(None, 4, base=2.0) == 32.0
    assert _retry_after_delay("3", 2, base=2.0) == 3.0
    assert _retry_after_delay("600", 0, base=2.0) == 60.0
    assert _retry_after_delay("-3", 1, base=2.0) == 4.0
    assert _retry_after_delay("nan", 0, base=2.0) == 2.0


def test_retry_after_delay_falls_back_for_negative_and_non_finite():
    # Negative/non-finite values are invalid headers, not an immediate
    # retry: exponential backoff 2**attempt, like a missing header.
    assert _retry_after_delay("-3", 0) == 1.0
    assert _retry_after_delay("-3", 2) == 4.0
    assert _retry_after_delay("nan", 1) == 2.0
    assert _retry_after_delay("NaN", 3) == 8.0
    assert _retry_after_delay("inf", 0) == 1.0
    assert _retry_after_delay("-inf", 2) == 4.0


def test_retry_after_delay_parses_http_date():
    future = email.utils.format_datetime(
        datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True
    )
    assert 20.0 < _retry_after_delay(future, 0) <= 30.0
    # A date in the past gives a negative delta: exponential fallback.
    past = email.utils.format_datetime(
        datetime.now(timezone.utc) - timedelta(seconds=30), usegmt=True
    )
    assert _retry_after_delay(past, 2) == 4.0


@pytest.mark.parametrize(
    "relative_path",
    [
        "harness/reme_server.py",
        "harness/hindsight_server.py",
        "harness/cognee_server.py",
        "harness/letta_server.py",
        "harness/honcho_server.py",
        "harness/supermemory_server.py",
    ],
)
def test_every_memory_server_route_opts_into_429_retry(relative_path):
    source = (ROOT / relative_path).read_text(encoding="utf-8")
    assert "self.proxy = MeteringProxy(" in source
    assert "retry_rate_limited=True" in source


def test_memobase_and_runner_built_memory_routes_opt_in():
    memobase = (ROOT / "harness/memobase_server.py").read_text(encoding="utf-8")
    assert '"retry_rate_limited": True' in memobase
    tools = (ROOT / "tools/run_session_baselines.py").read_text(encoding="utf-8")
    # ledgermind-core, mem0, claude-mem, langmem routes + the graphiti kwargs dict.
    assert tools.count("retry_rate_limited=True") == 4
    assert tools.count('"retry_rate_limited": True') == 1


class FakeSnapshotProxy:
    def __init__(self, snapshot: dict) -> None:
        self._snapshot = snapshot

    def snapshot(self) -> dict:
        return dict(self._snapshot)


def test_route_failure_counts_reach_rows_and_metrics():
    baseline0 = {
        "llm_length_truncated": 1,
        "llm_upstream_failures": 2,
        "llm_rate_limited_retries": 0,
        "upstream_overload_retries": 1,
        "embedding_upstream_failures": 1,
    }
    proxy = FakeSnapshotProxy(
        {
            "llm_length_truncated": 4,
            "llm_upstream_failures": 2,
            "llm_rate_limited_retries": 9,
            "upstream_overload_retries": 4,
            "embedding_upstream_failures": 3,
        }
    )
    counts = runner._route_failure_counts(proxy, baseline0)
    assert counts == {
        "extraction_length_truncated": 3,
        "extraction_upstream_failures": 0,
        "extraction_rate_limited_retries": 9,
        "extraction_upstream_overload_retries": 3,
        "embedding_upstream_failures": 2,
    }
    results = {
        "a": ({}, [], {"scenario_id": "I1"}),
        "b": ({}, [], {"scenario_id": "I2"}),
    }
    runner._stamp_route_failure_counts(results, counts)
    rows = [row for _t, _c, row in results.values()]
    # Arm-wide values: every row carries them, the aggregate reads them once.
    assert runner._route_failure_metrics(rows) == counts


def test_route_failure_counts_need_a_proxy_and_baseline():
    assert runner._route_failure_counts(None, {"llm_calls": 1}) is None
    assert runner._route_failure_counts(FakeSnapshotProxy({"x": 1}), None) is None
    results = {"a": ({}, [], {})}
    runner._stamp_route_failure_counts(results, None)
    assert results["a"][2] == {}


def _resolved() -> SimpleNamespace:
    """Stub of a resolved arm config with every attribute an aggregator reads."""

    return SimpleNamespace(
        limits=SimpleNamespace(
            max_rounds_per_probe=1, max_rounds_per_run=1, calls_per_dream_reserve=1
        ),
        cognify_mode="default",
        max_episodes_per_family=1,
        max_episodes_per_run=1,
        chroma_enabled=False,
        mcp_tools=(),
        mcp_max_calls_per_probe=0,
        max_hook_events_per_family=1,
        max_hook_events_per_run=1,
        max_rounds_per_family=1,
        max_rounds_per_run=1,
    )


MEMORY_ARMS = [
    (runner._aggregate_hindsight_stats, "_hindsight_config"),
    (runner._aggregate_cognee_stats, "_cognee_config"),
    (runner._aggregate_ledgermind_stats, "_ledgermind_config"),
    (runner._aggregate_honcho_stats, "_honcho_config"),
    (runner._aggregate_supermemory_stats, "_supermemory_config"),
    (runner._aggregate_graphiti_stats, "_graphiti_config"),
    (runner._aggregate_claude_mem_stats, "_claude_mem_config"),
    (runner._aggregate_memobase_stats, "_memobase_config"),
    (runner._aggregate_letta_stats, "_letta_config"),
]
# One proxy per family: each family's count is stamped on its own rows.
PER_FAMILY_ARMS = [
    (runner._aggregate_graphiti_stats, "_graphiti_config"),
    (runner._aggregate_claude_mem_stats, "_claude_mem_config"),
]
# One proxy per arm: every row carries the same arm-wide count.
ARM_WIDE_ARMS = [arm for arm in MEMORY_ARMS if arm not in PER_FAMILY_ARMS]


@pytest.mark.parametrize(
    ("aggregate", "config_key"), MEMORY_ARMS, ids=[key for _f, key in MEMORY_ARMS]
)
def test_aggregates_report_route_failure_counts(aggregate, config_key):
    row = {
        "scenario_id": "I1",
        "probe_id": "I1-P1",
        "metering_complete": True,
        "route_extraction_length_truncated": 2,
        "route_extraction_upstream_failures": 5,
        "route_extraction_rate_limited_retries": 7,
        "route_extraction_upstream_overload_retries": 2,
        "route_embedding_upstream_failures": 3,
    }
    # Two rows of one family: its count is booked once, not per row.
    metrics = aggregate({config_key: _resolved()}, [row, dict(row)])
    assert metrics["extraction_length_truncated"] == 2
    assert metrics["extraction_upstream_failures"] == 5
    assert metrics["extraction_rate_limited_retries"] == 7
    assert metrics["extraction_upstream_overload_retries"] == 2
    assert metrics["embedding_upstream_failures"] == 3


def _family_row(scenario_id: str, probe_id: str, upstream_failures: int) -> dict:
    return {
        "scenario_id": scenario_id,
        "probe_id": probe_id,
        "metering_complete": True,
        "route_extraction_upstream_failures": upstream_failures,
    }


@pytest.mark.parametrize(
    ("aggregate", "config_key"),
    PER_FAMILY_ARMS,
    ids=[key for _f, key in PER_FAMILY_ARMS],
)
def test_per_family_route_counts_sum_over_families(aggregate, config_key):
    rows = [
        _family_row("I1", "I1-P1", 2),
        _family_row("I1", "I1-P2", 2),
        _family_row("I2", "I2-P1", 3),
    ]
    metrics = aggregate({config_key: _resolved()}, rows)
    # I1 gives two rows and is counted once at 2; I2 adds its own 3.
    assert metrics["extraction_upstream_failures"] == 5


@pytest.mark.parametrize(
    ("aggregate", "config_key"),
    ARM_WIDE_ARMS,
    ids=[key for _f, key in ARM_WIDE_ARMS],
)
def test_arm_wide_route_counts_are_read_once_not_summed(aggregate, config_key):
    rows = [_family_row("I1", "I1-P1", 4), _family_row("I2", "I2-P1", 4)]
    metrics = aggregate({config_key: _resolved()}, rows)
    assert metrics["extraction_upstream_failures"] == 4


def test_route_metrics_stay_absent_without_stamps():
    assert runner._route_failure_metrics([{"scenario_id": "I1"}]) == {}
    assert runner._route_failure_metrics([{"scenario_id": "I1"}], per_family=True) == {}


@pytest.mark.parametrize("upstream_status", [429, 500])
def test_embedding_non_2xx_counts_as_failure_not_call(
    tmp_path, upstream, upstream_status
):
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.limited_status = upstream_status
    RateLimitedUpstream.retry_after = None
    proxy, sleeps = _make_proxy(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        upstream_embedding_base_url=(
            f"http://127.0.0.1:{upstream.server_address[1]}/v1"
        ),
    )
    try:
        assert _post_embedding(proxy) == upstream_status
    finally:
        proxy.stop()
    # Embeddings are never retried, and a failed embedding is no call.
    assert sleeps == []
    snap = proxy.snapshot()
    assert snap["embedding_upstream_failures"] == 1
    assert snap["embedding_calls"] == 0
    assert snap["llm_upstream_failures"] == 0


def test_embedding_200_is_a_call_not_a_failure(tmp_path, upstream):
    proxy, _unused = _make_proxy(
        tmp_path,
        upstream,
        upstream_embedding_base_url=(
            f"http://127.0.0.1:{upstream.server_address[1]}/v1"
        ),
    )
    try:
        assert _post_embedding(proxy) == 200
    finally:
        proxy.stop()
    snap = proxy.snapshot()
    assert snap["embedding_calls"] == 1
    assert snap["embedding_upstream_failures"] == 0


def test_embedding_transport_error_counts_as_failure(tmp_path, upstream):
    proxy, _unused = _make_proxy(
        tmp_path,
        upstream,
        upstream_embedding_base_url=f"http://127.0.0.1:{_closed_port()}/v1",
    )
    try:
        assert _post_embedding(proxy) == 502
    finally:
        proxy.stop()
    snap = proxy.snapshot()
    assert snap["embedding_upstream_failures"] == 1
    assert snap["embedding_calls"] == 0


def test_embedding_auth_rejection_is_not_an_upstream_failure(tmp_path, upstream):
    proxy, _unused = _make_proxy(
        tmp_path,
        upstream,
        upstream_embedding_base_url=(
            f"http://127.0.0.1:{upstream.server_address[1]}/v1"
        ),
    )
    try:
        assert _post_embedding(proxy, key="wrong-key") == 401
    finally:
        proxy.stop()
    # The proxy answered the client itself; upstream was never asked.
    assert RateLimitedUpstream.calls == 0
    assert proxy.snapshot()["embedding_upstream_failures"] == 0


def test_launch_provenance_pins_the_overlay_and_interpreter(tmp_path, monkeypatch):
    overlay = tmp_path / "scenario.json"
    overlay.write_text('{"name": "demo"}\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    launch = runner.launch_provenance(["--config", "scenario.json"], "scenario.json")
    assert launch == {
        "argv": ["--config", "scenario.json"],
        "config_path": str(overlay.resolve()),
        "config_sha256": hashlib.sha256(overlay.read_bytes()).hexdigest(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
    }
    # A process started without the config file has no overlay to pin.
    bare = runner.launch_provenance([], None)
    assert "config_path" not in bare
    assert "config_sha256" not in bare


def test_manifest_carries_the_launch_block_only_when_given():
    launch = {
        "argv": ["--config", "scenario.json"],
        "config_path": "/abs/scenario.json",
        "config_sha256": "0" * 64,
        "python_executable": "/usr/bin/python3",
        "python_version": "3.12.0",
    }
    base = {"arms": ["no_memory"], "mode": "offline", "language": "en"}
    common = {
        "tasks": {},
        "rubrics": {},
        "prompts": {},
        "catalogs": {},
        "source_hashes": {},
        "derived": False,
    }
    manifest = sab.build_manifest(config={**base, "launch": launch}, **common)
    assert manifest["launch"] == launch
    # A bundle recorded before the block existed has no such key.
    assert "launch" not in sab.build_manifest(config=base, **common)
