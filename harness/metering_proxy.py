"""Local metering proxy in front of the ReMe service's LLM/embedding calls.

Phase-0 gate G1/G2 facts this module is built on:

- the ReMe service accepts a proxy ``base_url`` for both its OpenAI LLM
  component and its OpenAI embedding component (``app_config`` shows the
  effective endpoints), so all extraction traffic can be funnelled
  through one local hop;
- the service is configured ``stream: false`` and sends non-streaming
  requests (usage present in the JSON reply), so ``stream: true`` is
  rejected with 400 instead of silently becoming unmetered;
- the local Nemotron embedding upstream returns **no** ``usage`` object,
  so embedding tokens fall back to the repo's deterministic text-token
  estimate (``estimate_prompt_tokens`` pattern) and are labelled as
  estimated in the ledger (``tokens_source``);
- a proxy bound to loopback only is unreachable from the service
  container via ``host.docker.internal`` (G2 failure), so the proxy
  binds all interfaces but requires a per-start random dummy bearer
  key: the service credential is that dummy, the real upstream keys
  never leave this process, and a wrong/missing dummy gets a 401
  without touching upstream.

Request/response bodies and keys are never written to the ledger;
only counters, token counts, cost, status and latency are recorded.
USD for LLM calls uses the provider rate table (same formula as
``harness/session_action_providers.py``); embedding USD is always 0.

The same hop also serves as the benchmark's network egress balancer:
when a shared ``limiter`` (one run-wide RPM/TPM token bucket) is
passed, every LLM attempt through ANY proxy instance of the run —
ReMe shard proxies, the runner-client proxy (agent/judge/mem0), the
LedgerMind core proxy — acquires from that one bucket before
forwarding, retries included (each retry is a new HTTP request).
Host-process clients use :attr:`MeteringProxy.host_base_url`
(127.0.0.1); container clients use :attr:`MeteringProxy.base_url`
(host.docker.internal). The embedding leg is optional: with no
embedding upstream configured the proxy answers 404 there (local
embedding endpoints are never routed through the provider proxy).

``GatewayProxy`` is the single physical door: ONE listener for the
whole run dispatching by path prefix (``/reme-s<i>/``, ``/runner/``,
``/ledgermind-core/``) to embedded per-route ``MeteringProxy``
instances with the prefix stripped. Per-route proxies keep their own
ledger files, counters and ``snapshot()`` semantics (ReMe backend
settle reads per-shard snapshots exactly as before); ledger rows
gain a ``route`` tag. Unknown prefixes get 404, never a blind
forward. A proxy in embedded mode never binds its own listener.
"""

from __future__ import annotations

import email.utils
import json
import math
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    from harness.cache_cost_sim import compute_wire_chain, resolve_cache_params
except ImportError:  # pragma: no cover - loaded with harness/ on sys.path
    from cache_cost_sim import compute_wire_chain, resolve_cache_params  # type: ignore[no-redef]

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _estimate_tokens(text: str) -> int:
    """Deterministic text-token estimate (repo quota pattern)."""

    return len(_TOKEN_RE.findall(text))


def _estimate_request_tokens(request_body: Mapping[str, Any]) -> int:
    """Prompt-token estimate for one LLM request body (quota cost).

    Same cheap regex estimator as
    ``harness.session_action_providers.estimate_prompt_tokens`` (kept
    local so this import-light module does not pull the provider stack
    into every shard proxy): serialize the whole request body (messages,
    tools, parameters) and count word/punctuation tokens.
    """

    text = json.dumps(request_body, ensure_ascii=False, separators=(",", ":"))
    return _estimate_tokens(text)


def _usage_int(usage: Mapping[str, Any], *names: str) -> int:
    for name in names:
        value = usage.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return int(value)
    return 0


# -- Byte-preserving prompt_cache_key insertion -----------------------------
# The gateway cache-key injection must change the forwarded body ONLY by
# the added/replaced ``prompt_cache_key`` field: re-serializing the parsed
# body would rewrite number formatting, unicode escapes and whitespace of
# every other field the memory product sent. These helpers scan the raw
# JSON text instead (on bytes, so UTF-8 content passes through untouched)
# and splice the new field into the top-level object in place, leaving
# every other byte exactly as sent. Anything the scanner cannot prove is
# a plain top-level object yields ``None`` and the body is forwarded
# unchanged -- safety over coverage.
_JSON_WS_BYTES = (0x20, 0x09, 0x0A, 0x0D)  # space, tab, LF, CR


def _skip_json_ws(raw: bytes, pos: int) -> int:
    while pos < len(raw) and raw[pos] in _JSON_WS_BYTES:
        pos += 1
    return pos


def _scan_json_string_end(raw: bytes, pos: int) -> int | None:
    """Index just past the closing quote of the string at ``pos``."""

    i = pos + 1
    while i < len(raw):
        byte = raw[i]
        if byte == 0x5C:  # backslash escape: skip the escaped byte too
            i += 2
            continue
        if byte == 0x22:  # "
            return i + 1
        i += 1
    return None


def _scan_json_value_end(raw: bytes, pos: int) -> int | None:
    """Exclusive end index of the JSON value starting at ``pos``."""

    if pos >= len(raw):
        return None
    byte = raw[pos]
    if byte == 0x22:
        return _scan_json_string_end(raw, pos)
    if byte in (0x7B, 0x5B):  # { or [
        depth = 0
        i = pos
        while i < len(raw):
            current = raw[i]
            if current == 0x22:
                end = _scan_json_string_end(raw, i)
                if end is None:
                    return None
                i = end
                continue
            if current in (0x7B, 0x5B):
                depth += 1
            elif current in (0x7D, 0x5D):
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        return None
    # Number / true / false / null: runs to the next structural delimiter.
    i = pos
    while i < len(raw) and raw[i] not in (0x2C, 0x7D, *_JSON_WS_BYTES):
        i += 1
    return i if i > pos else None


def _top_level_object_scan(
    raw: bytes,
) -> tuple[int, bool, tuple[int, int] | None] | None:
    """Scan a top-level JSON object in ``raw``.

    Returns ``(insert_pos, is_empty, key_value_span)``: ``insert_pos`` is
    the index just after the opening brace, ``is_empty`` whether the
    object has no members, and ``key_value_span`` the ``(start, end)``
    byte span of the LAST top-level ``prompt_cache_key`` value (keys are
    compared decoded, so an escaped ``"prompt\\u005fcache_key"`` token
    still matches; the span is ``None`` when the key is absent). The
    object must be COMPLETE: a closing ``}`` at top level, after which
    only trailing whitespace may follow to EOF. Returns ``None`` when
    ``raw`` is not a scannable complete top-level object (truncated
    text, trailing garbage, ...).
    """

    pos = _skip_json_ws(raw, 0)
    if pos >= len(raw) or raw[pos] != 0x7B:  # {
        return None
    brace_pos = pos
    pos = _skip_json_ws(raw, pos + 1)
    if pos < len(raw) and raw[pos] == 0x7D:  # }
        if _skip_json_ws(raw, pos + 1) != len(raw):
            return None
        return (brace_pos + 1, True, None)
    span: tuple[int, int] | None = None
    while pos < len(raw):
        if raw[pos] != 0x22:
            return None
        key_end = _scan_json_string_end(raw, pos)
        if key_end is None:
            return None
        try:
            decoded_key = json.loads(raw[pos:key_end])
        except ValueError:
            return None
        pos = _skip_json_ws(raw, key_end)
        if pos >= len(raw) or raw[pos] != 0x3A:  # :
            return None
        pos = _skip_json_ws(raw, pos + 1)
        value_end = _scan_json_value_end(raw, pos)
        if value_end is None:
            return None
        if decoded_key == "prompt_cache_key":
            span = (pos, value_end)
        pos = _skip_json_ws(raw, value_end)
        if pos < len(raw) and raw[pos] == 0x2C:  # ,
            pos = _skip_json_ws(raw, pos + 1)
            continue
        if pos < len(raw) and raw[pos] == 0x7D:  # }
            if _skip_json_ws(raw, pos + 1) != len(raw):
                return None
            break
        return None
    else:
        # The loop ended by running out of text (truncated body: ``{``
        # alone, or a trailing comma with no closing brace), never by
        # the closing-brace break above.
        return None
    return (brace_pos + 1, False, span)


def _inject_prompt_cache_key(raw: bytes, cache_key: str) -> bytes | None:
    """Splice ``cache_key`` into the top-level object in ``raw`` in place.

    When a top-level ``prompt_cache_key`` member exists only its value
    span is replaced; otherwise the field is inserted right after the
    opening brace. Every other byte of ``raw`` is preserved verbatim.
    Returns ``None`` (forward unchanged) when the text is not a
    scannable complete top-level object.
    """

    scanned = _top_level_object_scan(raw)
    if scanned is None:
        return None
    insert_pos, is_empty, span = scanned
    encoded_key = json.dumps(cache_key).encode("utf-8")
    if span is not None:
        start, end = span
        return raw[:start] + encoded_key + raw[end:]
    field = b'"prompt_cache_key":' + encoded_key
    if is_empty:
        return raw[:insert_pos] + field + raw[insert_pos:]
    return raw[:insert_pos] + field + b"," + raw[insert_pos:]


def _ledger_safe_cache_key(value: str) -> str:
    """Ledger-only copy of a prompt cache key: UTF-8-safe, truncated.

    A client-supplied key can carry lone surrogates (``"bad\\ud800key"``
    in JSON text parses to a str Python cannot encode as UTF-8); the
    ledger writer dumps with ``ensure_ascii=False`` into a UTF-8 file
    and would raise ``UnicodeEncodeError`` AFTER a 200 upstream answer,
    killing the client response. Backslash-replacing unencodable code
    points keeps the value auditable and the write infallible. The
    wire value is never touched -- this sanitizes only the copy that
    lands in ledger rows, truncated like ``tool_choice_original``.
    """

    safe = value.encode("utf-8", "backslashreplace").decode("utf-8")
    return safe[:512]


# Chat request keys that cap the reply length (``max_tokens`` first).
_TOKEN_LIMIT_KEYS = ("max_tokens", "max_completion_tokens")


def _numeric_limit(value: Any) -> int | float | None:
    """A JSON number as a token limit; ``None`` for null, text or a bool."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _embedding_input_texts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, Mapping):
                for key in ("text", "content"):
                    inner = item.get(key)
                    if isinstance(inner, str):
                        out.append(inner)
                        break
        return out
    return []


_RATE_LIMIT_MAX_RETRIES = 6
_RATE_LIMIT_MAX_DELAY_S = 60.0
# Upstream overload (500/502/503/504 from the provider or its gateway) rides
# on the same ``retry_rate_limited`` opt-in: five retries on exponential
# pauses (base 2 s: 2, 4, 8, 16, 32 s; a valid Retry-After is honoured
# exactly, capped at 60 s), each inside the route's request timeout.
# Overload is the benchmark's shared-upstream problem, not the product's
# (same reasoning as the 429 quota).
_OVERLOAD_STATUSES = frozenset({500, 502, 503, 504})
_OVERLOAD_BASE_DELAY_S = 2.0
_OVERLOAD_MAX_RETRIES = 5


def _retry_after_delay(raw: str | None, attempt: int, base: float = 1.0) -> float:
    """Retry-After (seconds or HTTP date), else ``base`` doubling, capped."""

    default_delay = min(_RATE_LIMIT_MAX_DELAY_S, float(base * (2**attempt)))
    if not raw:
        return default_delay
    text = str(raw).strip()
    try:
        value = float(text)
    except ValueError:
        value = None
    if value is not None:
        # A negative or non-finite header is invalid, not an immediate
        # retry: fall back to the same exponential backoff as a missing
        # or unparseable header.
        if not math.isfinite(value) or value < 0:
            return default_delay
        return min(_RATE_LIMIT_MAX_DELAY_S, value)
    try:
        target = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return default_delay
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    delta = (target - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(delta) or delta < 0:
        return default_delay
    return min(_RATE_LIMIT_MAX_DELAY_S, delta)


class MeteringProxy:
    """One metering hop per ReMe shard server."""

    def __init__(
        self,
        *,
        upstream_llm_base_url: str,
        upstream_embedding_base_url: str,
        llm_api_key: str,
        embedding_api_key: str,
        rates: Mapping[str, float],
        ledger_path: str | Path,
        client_api_key: str | None = None,
        request_timeout_s: float = 900.0,
        clock: Callable[[], float] = time.time,
        limiter: Any | None = None,
        accept_upstream_key_as_client: bool = False,
        additional_client_api_keys: Iterable[str] | None = None,
        embedded: bool = False,
        normalize_embedding_encoding_format: bool = False,
        embedding_dimensions: int | None = None,
        normalize_tool_choice: bool = False,
        max_tokens_floor: int | None = None,
        reasoning_effort: str | None = None,
        reasoning_style: str = "flat",
        upstream_rerank_url: str | None = None,
        retry_rate_limited: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        monotonic_clock: Callable[[], float] = time.monotonic,
        cache_chain: bool = False,
        cache_chain_block_tokens: int | None = None,
    ) -> None:
        if not upstream_llm_base_url.strip():
            raise ValueError("metering proxy: upstream LLM base_url is required")
        if not llm_api_key:
            raise ValueError("metering proxy: LLM api key is required")
        # The embedding leg is optional: host-side egress proxies for
        # LLM-only clients (runner agent/judge/mem0, LedgerMind core
        # generation) pass an empty embedding upstream and the proxy
        # answers 404 on /embeddings instead of forwarding. ReMe shard
        # proxies always pass a real local embedding upstream.
        self._upstream_llm = upstream_llm_base_url.rstrip("/")
        self._upstream_embedding = (
            upstream_embedding_base_url.rstrip("/")
            if upstream_embedding_base_url
            else None
        )
        self._llm_api_key = llm_api_key
        self._embedding_api_key = embedding_api_key or ""
        self._rates = {
            "input": float(rates.get("input", 0.0)),
            "cached_input": float(rates.get("cached_input", rates.get("input", 0.0))),
            "output": float(rates.get("output", 0.0)),
        }
        self.ledger_path = Path(ledger_path)
        self._client_api_key = client_api_key or secrets.token_urlsafe(32)
        self._request_timeout_s = float(request_timeout_s)
        self._clock = clock
        # Monotonic seam for the retry deadline/elapsed latency only;
        # ``clock`` above stays the wall clock stamped into ledger rows
        # (``last_activity_ts`` is compared against ``time.time()``).
        self._monotonic_clock = monotonic_clock
        # Optional shared provider quota limiter (one token bucket per
        # run, shared by every shard proxy in this process; see
        # ``harness.session_action_providers.ProviderQuotaLimiter``).
        # ``None`` keeps the pre-limiter behavior (smoke/tests). Duck-
        # typed on ``acquire(estimated_tokens)`` to stay import-light.
        self._limiter = limiter
        # Accepted client credentials. Default: the per-start dummy
        # only. Host-side egress proxies (runner/core clients send
        # their real provider key, resolved by their own secret
        # machinery) additionally accept the upstream key itself
        # and/or caller-supplied extra keys (e.g. the mem0 LLM key
        # when it differs from the runner key). Forwarding always
        # stamps the upstream key; keys are never ledgered.
        client_keys = {self._client_api_key}
        if accept_upstream_key_as_client:
            client_keys.add(llm_api_key)
        for extra in additional_client_api_keys or ():
            if extra:
                client_keys.add(str(extra))
        self._client_keys = frozenset(client_keys)
        # Embedded mode (behind GatewayProxy): this instance owns no
        # listener; the gateway sets _route_name/_gateway_*_base_url
        # and this proxy's port at registration. start() refuses.
        self._embedded = bool(embedded)
        # Opt-in encoding_format normalization (base64 -> float) on the
        # embedding leg only. Enabled by the hindsight route (its server's
        # OpenAI embeddings client sends the SDK-default "base64" that the
        # local Nemotron upstream rejects) and the langmem route (same
        # upstream); the other routes do not rewrite these fields.
        self._normalize_embedding_encoding_format = bool(
            normalize_embedding_encoding_format
        )
        if embedding_dimensions is not None and (
            isinstance(embedding_dimensions, bool)
            or not isinstance(embedding_dimensions, int)
            or embedding_dimensions < 1
        ):
            raise ValueError(
                "metering proxy: embedding_dimensions must be a positive int, "
                f"got {embedding_dimensions!r}"
            )
        self._embedding_dimensions = (
            None if embedding_dimensions is None else int(embedding_dimensions)
        )
        # Opt-in tool_choice normalization ("required"/"none"/named
        # dict -> "auto") on the LLM leg only. Enabled by the hindsight
        # route (its server's reflect agent sends tool_choice="required"
        # with tools, which the Meta upstream rejects: only "auto" is
        # supported for tool_choice), the supermemory route and the
        # langmem route; the other routes do not rewrite these fields.
        self._normalize_tool_choice = bool(normalize_tool_choice)
        # Opt-in max_tokens floor on the LLM leg (memobase route only). A
        # chat request whose explicit max_tokens or max_completion_tokens is
        # below the floor is raised to it; every other body is forwarded as
        # sent. Each such request is ledgered (max_tokens_original and
        # max_tokens_floor_applied) and counted in the snapshot.
        if max_tokens_floor is not None and (
            isinstance(max_tokens_floor, bool)
            or not isinstance(max_tokens_floor, int)
            or max_tokens_floor < 1
        ):
            raise ValueError(
                "metering proxy: max_tokens_floor must be a positive int, "
                f"got {max_tokens_floor!r}"
            )
        self._max_tokens_floor = (
            None if max_tokens_floor is None else int(max_tokens_floor)
        )
        # One memory reasoning effort for every arm (provider.json
        # ``memory_reasoning_effort``). When set, every LLM request on
        # this route carries exactly that effort in the provider's own
        # style (flat ``reasoning_effort`` or OpenRouter's nested
        # ``reasoning.effort``); any effort the memory product sent on
        # its own is replaced, and the ledger row records both.
        if reasoning_style not in {"flat", "nested_openrouter"}:
            raise ValueError(
                f"metering proxy: unknown reasoning_style {reasoning_style!r}"
            )
        self._reasoning_effort = (
            str(reasoning_effort).strip() if reasoning_effort else None
        ) or None
        self._reasoning_style = reasoning_style
        # Optional rerank leg: a Cohere-compatible ``/rerank`` endpoint
        # on the host (the reranker service the operator runs). Only
        # routes whose product ships a reranker opt in; containers
        # cannot reach host loopback directly, so the call goes through
        # this hop. No tokens or cost are metered for it.
        self._upstream_rerank = (
            upstream_rerank_url.rstrip("/") if upstream_rerank_url else None
        )
        # Opt-in 429 retry on the LLM leg (memory routes only). The
        # 429s a memory product sees here come from the benchmark
        # itself: every arm, shard and the agent share one provider
        # quota at once, which a real user running one memory with
        # their own key never hits. A failed extraction call would
        # silently cost that product memory (v5: ReMe lost 17 calls
        # this way), so the hop waits (Retry-After, else exponential
        # backoff) and tries again, re-acquiring the shared limiter
        # each time, within this proxy's request timeout. The runner
        # route keeps it off: the agent and judge clients count and
        # retry their own 429s. The same opt-in absorbs 500/502/503/504 from
        # the upstream (overload of the shared upstream, the benchmark's
        # problem too): five retries on exponential pauses from a 2 s base
        # (2, 4, 8, 16, 32 s), honouring a valid Retry-After (cap 60 s).
        self._retry_rate_limited = bool(retry_rate_limited)
        self._sleep = sleep
        # Opt-in prompt-cache hash chain (memory routes only, branch
        # "b" of the cache-costing plan): one chained-SHA256 chain over
        # the final wire body's benchmark-token blocks, stamped with a
        # monotonic per-instance seq, so the offline simulator can
        # price memory legs from ledger rows alone. Bodies are hashed
        # in memory and never written; only digests land in the ledger.
        # Off by default: ledger rows stay byte-for-byte as before. The
        # block size resolves from the model config (an explicit value
        # wins; the runner passes its run config's) so the chain and
        # the simulator's snapshot can never drift apart silently.
        self._cache_chain = bool(cache_chain)
        if cache_chain_block_tokens is not None and (
            isinstance(cache_chain_block_tokens, bool)
            or not isinstance(cache_chain_block_tokens, int)
            or cache_chain_block_tokens < 1
        ):
            raise ValueError(
                "metering proxy: cache_chain_block_tokens must be a "
                f"positive int, got {cache_chain_block_tokens!r}"
            )
        if cache_chain_block_tokens is not None:
            self._cache_chain_block_tokens = int(cache_chain_block_tokens)
        elif self._cache_chain:
            self._cache_chain_block_tokens = resolve_cache_params().block_tokens
        else:
            self._cache_chain_block_tokens = 0
        self._cache_chain_seq = 0
        self._route_name: str | None = None
        # Base of this run's gateway prompt-cache keys, pushed in by
        # GatewayProxy.register_route (None for a standalone proxy with
        # its own listener: no gateway, no cache-key injection).
        self._gateway_cache_key_base: str | None = None
        self._gateway_cache_key_gen = 0
        self._gateway_container_base_url: str | None = None
        self._gateway_host_base_url: str | None = None
        self._lock = threading.Lock()
        self._counters: dict[str, Any] = {
            "llm_calls": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_cached_tokens": 0,
            "llm_cost_usd": 0.0,
            # finish_reason == "length": the reply was cut at the
            # request's max_tokens (the memory got a truncated answer).
            "llm_length_truncated": 0,
            # LLM calls that reached no 200 answer: upstream error,
            # connection failure or this proxy's own request timeout
            # (auth/stream rejections are counted separately below).
            "llm_upstream_failures": 0,
            # Terminal forwarded status-0 LLM calls: the request was
            # sent upstream and no answer came back (connection failure
            # or this proxy's timeout), so the provider may have charged
            # for work whose usage is never ledgered. Marked per row as
            # ``upstream_unanswered``; route refusals (rejected_auth /
            # rejected_stream), absorbed retries and deadline-before-send
            # attempts never count here. The runner turns the per-arm
            # delta of this counter (memory routes only) into the
            # extraction_unanswered_calls metric that makes the arm's
            # cost incomplete in the summary.
            "llm_unanswered_calls": 0,
            # 429 answers this proxy absorbed by waiting and retrying
            # (``retry_rate_limited`` routes only). A call that still
            # fails after the last retry counts in llm_upstream_failures.
            "llm_rate_limited_retries": 0,
            # 500/502/503/504 answers absorbed the same way (five retries
            # on exponential pauses, ``retry_rate_limited`` routes only).
            "upstream_overload_retries": 0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "embedding_cost_usd": 0.0,
            "embedding_estimated_token_calls": 0,
            # Embedding answers that are not 2xx, and transport failures
            # (status 0), on the embedding leg. Local auth rejections are
            # the proxy's own answer, so they are not counted here.
            "embedding_upstream_failures": 0,
            "rerank_calls": 0,
            "rejected_stream_calls": 0,
            "rejected_auth_calls": 0,
            "last_activity_ts": None,
        }
        if self._max_tokens_floor is not None:
            # Chat requests this route raised to the floor (floor routes only).
            self._counters["max_tokens_floor_applied"] = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None

    @property
    def client_api_key(self) -> str:
        return self._client_api_key

    @property
    def limiter(self) -> Any | None:
        return self._limiter

    @property
    def embedded(self) -> bool:
        return self._embedded

    @property
    def route_name(self) -> str | None:
        return self._route_name

    @property
    def base_url(self) -> str:
        if self._gateway_container_base_url is not None:
            return self._gateway_container_base_url
        if self.port is None:
            raise RuntimeError("metering proxy is not started")
        return f"http://host.docker.internal:{self.port}/v1"

    @property
    def host_base_url(self) -> str:
        """Loopback URL for host-process clients (runner/mem0/core)."""

        if self._gateway_host_base_url is not None:
            return self._gateway_host_base_url
        if self.port is None:
            raise RuntimeError("metering proxy is not started")
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> None:
        if self._embedded:
            raise RuntimeError(
                "embedded metering proxy has no own listener; "
                "register it with GatewayProxy"
            )
        if self._server is not None:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                proxy._handle(self)

            def do_GET(self) -> None:  # noqa: N802
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        # 0.0.0.0 is load-bearing: the service container reaches this
        # proxy via host.docker.internal (the host gateway address),
        # which a loopback-only bind does not serve (phase-0 G2).
        self._server = ThreadingHTTPServer(("0.0.0.0", 0), _Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="reme-metering-proxy",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server is None:
            return
        server, self._server = self._server, None
        self.port = None
        server.shutdown()
        server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._counters)

    # -- internals ---------------------------------------------------------

    def _gateway_cache_key_locked(self) -> str:
        route_label = self._route_name or "route"
        base = f"memroi-gw-{self._gateway_cache_key_base}-{route_label}"
        if self._gateway_cache_key_gen > 0:
            return f"{base}-f{self._gateway_cache_key_gen}"
        return base

    def _record(self, row: dict[str, Any]) -> None:
        with self._lock:
            if row.get("kind") == "llm" and row.get("upstream_status") == 200:
                self._counters["llm_calls"] += 1
                self._counters["llm_prompt_tokens"] += int(
                    row.get("prompt_tokens") or 0
                )
                self._counters["llm_completion_tokens"] += int(
                    row.get("completion_tokens") or 0
                )
                self._counters["llm_cached_tokens"] += int(
                    row.get("cached_tokens") or 0
                )
                self._counters["llm_cost_usd"] += float(row.get("cost_usd") or 0.0)
                if row.get("finish_reason") == "length":
                    self._counters["llm_length_truncated"] += 1
            elif row.get("kind") == "llm" and row.get("rate_limited_retry"):
                self._counters["llm_rate_limited_retries"] += 1
            elif row.get("kind") == "llm" and row.get("upstream_overload_retry"):
                self._counters["upstream_overload_retries"] += 1
            elif (
                row.get("kind") == "llm"
                and not row.get("rejected_auth")
                and not row.get("rejected_stream")
            ):
                self._counters["llm_upstream_failures"] += 1
            elif row.get("kind") == "rerank" and row.get("upstream_status") == 200:
                self._counters["rerank_calls"] += 1
            elif row.get("kind") == "embedding" and row.get("upstream_status") == 200:
                self._counters["embedding_calls"] += 1
                self._counters["embedding_tokens"] += int(row.get("prompt_tokens") or 0)
                if row.get("tokens_source") == "estimated":
                    self._counters["embedding_estimated_token_calls"] += 1
            elif (
                row.get("kind") == "embedding"
                and not row.get("rejected_auth")
                and not (200 <= int(row.get("upstream_status") or 0) < 300)
            ):
                self._counters["embedding_upstream_failures"] += 1
            if (
                row.get("kind") == "llm"
                and row.get("upstream_status") == 0
                and row.get("upstream_unanswered")
            ):
                self._counters["llm_unanswered_calls"] += 1
            if row.get("max_tokens_floor_applied"):
                self._counters["max_tokens_floor_applied"] += 1
            if row.get("rejected_stream"):
                self._counters["rejected_stream_calls"] += 1
            if row.get("rejected_auth"):
                self._counters["rejected_auth_calls"] += 1
            self._counters["last_activity_ts"] = float(row.get("ts") or self._clock())
        if self._route_name is not None:
            row.setdefault("route", self._route_name)
        try:
            with self.ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _forward(
        self,
        kind: str,
        raw: bytes,
        request_body: Mapping[str, Any],
        deadline: float | None = None,
    ) -> tuple[int, str, bytes, str | None, bool]:
        """One upstream attempt.

        Returns (status, content type, body, Retry-After, forwarded).
        ``forwarded`` is False only when a ``deadline`` was given and
        had already passed after the limiter wait: no attempt was made
        and status 0 (the usual connection-failure answer) is returned
        for the caller to replace with the last upstream answer.
        Without a deadline the attempt always gets the full request
        timeout, exactly as before.
        """

        if kind == "llm" and self._limiter is not None:
            # Shared provider quota gate: every LLM HTTP attempt —
            # including service-side retries, which arrive as new
            # requests — acquires from the one run-wide token bucket
            # before forwarding. Embedding traffic (local Nemotron) is
            # deliberately not limited. Blocks (sleeping outside the
            # bucket lock) until RPM/TPM tokens are available.
            self._limiter.acquire(_estimate_request_tokens(request_body))

        attempt_timeout_s = self._request_timeout_s
        if deadline is not None:
            # Recompute after the (possibly long) limiter wait: an
            # attempt never starts past the deadline, and never gets
            # more than the time remaining up to it.
            remaining_s = deadline - self._monotonic_clock()
            if remaining_s <= 0:
                return (
                    0,
                    "application/json",
                    b'{"error":{"message":"upstream connection failed"}}',
                    None,
                    False,
                )
            attempt_timeout_s = min(attempt_timeout_s, remaining_s)

        upstream_headers = {"Content-Type": "application/json"}
        if kind == "llm":
            upstream_url = f"{self._upstream_llm}/chat/completions"
            upstream_headers["Authorization"] = f"Bearer {self._llm_api_key}"
        elif kind == "rerank":
            assert self._upstream_rerank is not None
            upstream_url = self._upstream_rerank
        else:
            upstream_url = f"{self._upstream_embedding}/embeddings"
            upstream_headers["Authorization"] = f"Bearer {self._embedding_api_key}"
        upstream_request = urllib.request.Request(
            upstream_url,
            data=raw,
            headers=upstream_headers,
            method="POST",
        )
        status = 0
        retry_after: str | None = None
        response_body = b""
        content_type = "application/json"
        try:
            with urllib.request.urlopen(
                upstream_request, timeout=attempt_timeout_s
            ) as response:
                status = int(response.status)
                content_type = response.headers.get("Content-Type") or content_type
                response_body = response.read()
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            if exc.headers is not None:
                content_type = exc.headers.get("Content-Type") or content_type
                retry_after = exc.headers.get("Retry-After")
            try:
                response_body = exc.read()
            except OSError:
                response_body = b""
        except (urllib.error.URLError, OSError, TimeoutError):
            status = 0
            response_body = b'{"error":{"message":"upstream connection failed"}}'
        return status, content_type, response_body, retry_after, True

    def _retry_delay(
        self,
        kind: str,
        status: int,
        retry_after: str | None,
        rate_retries: int,
        overload_retries: int,
        started: float,
    ) -> float | None:
        """Seconds to wait before retrying a 429 or an overload answer, or ``None``.

        Only LLM calls on ``retry_rate_limited`` routes retry. A 429 is
        retried at most ``_RATE_LIMIT_MAX_RETRIES`` times (Retry-After,
        else exponential backoff from a 1 s base). A 500/502/503/504 is
        retried at most ``_OVERLOAD_MAX_RETRIES`` times (Retry-After
        honoured exactly, else exponential backoff from a 2 s base:
        2, 4, 8, 16, 32 s; both capped at 60 s). Either retry must start
        within this proxy's own request timeout, counted from the first
        attempt.
        """

        if kind != "llm" or not self._retry_rate_limited:
            return None
        if status in _OVERLOAD_STATUSES:
            if overload_retries >= _OVERLOAD_MAX_RETRIES:
                return None
            delay = _retry_after_delay(
                retry_after, overload_retries, base=_OVERLOAD_BASE_DELAY_S
            )
        elif status == 429:
            if rate_retries >= _RATE_LIMIT_MAX_RETRIES:
                return None
            delay = _retry_after_delay(retry_after, rate_retries)
        else:
            return None
        remaining = self._request_timeout_s - (self._monotonic_clock() - started)
        if delay >= remaining:
            return None
        return delay

    def _send_json(
        self, handler: BaseHTTPRequestHandler, status: int, body: bytes
    ) -> None:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        # Monotonic start: the retry deadline and latencies are elapsed
        # spans; ledger ``ts`` stamps below keep using the wall clock.
        started = self._monotonic_clock()
        path = (handler.path or "").split("?", 1)[0].rstrip("/")
        if path.endswith("/chat/completions"):
            kind = "llm"
        elif path.endswith("/embeddings"):
            kind = "embedding"
        elif path.endswith("/rerank") and self._upstream_rerank is not None:
            kind = "rerank"
        else:
            self._send_json(handler, 404, b'{"error":{"message":"not found"}}')
            return
        length = int(handler.headers.get("Content-Length") or 0)
        raw = handler.rfile.read(length) if length > 0 else b""
        # Whether the raw body really parsed as a JSON object. Scoped
        # patches below may re-serialize it, but the cache-key injection
        # (and only it) is gated on this: a non-JSON, non-object or empty
        # body is forwarded byte-for-byte, never "repaired" into one.
        request_body_is_json_object = False
        request_body: dict[str, Any] = {}
        if raw:
            try:
                parsed_body = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                parsed_body = None
            if isinstance(parsed_body, dict):
                request_body = parsed_body
                request_body_is_json_object = True

        auth = handler.headers.get("Authorization") or ""
        presented_key = auth[len("Bearer ") :] if auth.startswith("Bearer ") else ""
        if presented_key not in self._client_keys:
            row = {
                "ts": self._clock(),
                "kind": kind,
                "model": request_body.get("model"),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "cost_usd": 0.0,
                "upstream_status": 0,
                "latency_ms": 0,
                "rejected_auth": True,
                "tokens_source": "none",
            }
            self._record(row)
            self._send_json(handler, 401, b'{"error":{"message":"unauthorized"}}')
            return

        if kind == "llm" and request_body.get("stream") is True:
            row = {
                "ts": self._clock(),
                "kind": kind,
                "model": request_body.get("model"),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "cost_usd": 0.0,
                "upstream_status": 0,
                "latency_ms": round((self._monotonic_clock() - started) * 1000),
                "rejected_stream": True,
                "tokens_source": "none",
            }
            self._record(row)
            self._send_json(
                handler,
                400,
                b'{"error":{"message":"streaming requests are not metered; '
                b'use stream=false"}}',
            )
            return

        if kind == "embedding" and self._upstream_embedding is None:
            # LLM-only egress proxy: local embedding endpoints are
            # never routed through the provider proxy.
            self._send_json(handler, 404, b'{"error":{"message":"not found"}}')
            return

        # Measured compatibility gap (hindsight phase-0 G4, 2026-12-10):
        # the Hindsight server's OpenAI embeddings client sends
        # ``encoding_format="base64"`` (openai SDK default), but the local
        # Nemotron embedding upstream validates ``encoding_format`` as the
        # literal ``"float"`` and answers 422 — every retain/recall then
        # fails server-side after retries. Normalize base64 -> float on
        # the embedding leg only (LLM bodies stay byte-for-byte), and flag
        # the rewrite in the ledger row so the deviation is auditable.
        # Scoped by ``normalize_embedding_encoding_format``: only the
        # hindsight and langmem routes opt in; every other route leaves
        # these fields unchanged.
        encoding_format_rewritten = False
        if (
            self._normalize_embedding_encoding_format
            and kind == "embedding"
            and request_body.get("encoding_format") == "base64"
        ):
            request_body = {**request_body, "encoding_format": "float"}
            raw = json.dumps(
                request_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            encoding_format_rewritten = True

        if (
            self._embedding_dimensions is not None
            and kind == "embedding"
            and request_body.get("dimensions") is None
        ):
            request_body = {**request_body, "dimensions": self._embedding_dimensions}
            raw = json.dumps(
                request_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")

        # Measured compatibility gap (hindsight reflect smoke,
        # 2026-12-11): the Hindsight server's reflect agent sends its
        # first LLM call with tools and ``tool_choice="required"``,
        # but the Meta upstream (api.meta.ai/v1, muse-ember-1.1)
        # answers 400: only ``"auto"`` is supported for ``tool_choice``
        # (``"none"``, ``"required"`` and named function choices are
        # not). The server retries, the plugin's 15s reflect timeout
        # expires, and the probe silently degrades to the recall
        # fallback. Normalize any non-"auto" choice -> "auto" on the
        # LLM leg only (extension of the scoped encoding_format
        # normalization above), flagging the rewrite in the ledger row
        # (``tool_choice_rewritten`` / ``tool_choice_original``) so the
        # deviation stays auditable. Scoped by
        # ``normalize_tool_choice``: only the hindsight, supermemory and
        # langmem routes opt in; every other route leaves these
        # fields unchanged.
        tool_choice_rewritten = False
        tool_choice_original: str | None = None
        if (
            self._normalize_tool_choice
            and kind == "llm"
            and "tool_choice" in request_body
            and request_body.get("tool_choice") != "auto"
        ):
            original_tool_choice = request_body.get("tool_choice")
            if isinstance(original_tool_choice, str):
                tool_choice_original = original_tool_choice[:512]
            else:
                tool_choice_original = json.dumps(
                    original_tool_choice, ensure_ascii=False, separators=(",", ":")
                )[:512]
            request_body = {**request_body, "tool_choice": "auto"}
            raw = json.dumps(
                request_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            tool_choice_rewritten = True

        reasoning_effort_original: str | None = None
        if kind == "llm" and self._reasoning_effort is not None:
            previous = request_body.get("reasoning_effort")
            if previous is None and isinstance(request_body.get("reasoning"), Mapping):
                previous = request_body["reasoning"].get("effort")
            if previous is not None:
                reasoning_effort_original = str(previous)[:64]
            request_body = {
                key: value
                for key, value in request_body.items()
                if key not in {"reasoning_effort", "reasoning"}
            }
            if self._reasoning_style == "nested_openrouter":
                request_body["reasoning"] = {"effort": self._reasoning_effort}
            else:
                request_body["reasoning_effort"] = self._reasoning_effort
            raw = json.dumps(
                request_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")

        # Opt-in max_tokens floor (memobase route only, see __init__). An
        # explicit numeric limit below the floor is raised to it; an absent
        # or null limit is left to the upstream. max_tokens is read first,
        # so it is the value ledgered as max_tokens_original.
        max_tokens_original: int | float | None = None
        max_tokens_floor_applied = False
        floor = self._max_tokens_floor
        if kind == "llm" and floor is not None:
            limit_keys = [key for key in _TOKEN_LIMIT_KEYS if key in request_body]
            if limit_keys:
                max_tokens_original = _numeric_limit(request_body[limit_keys[0]])
            raised: dict[str, int] = {}
            for key in limit_keys:
                limit = _numeric_limit(request_body[key])
                if limit is not None and limit < floor:
                    raised[key] = floor
            if raised:
                request_body = {**request_body, **raised}
                raw = json.dumps(
                    request_body, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
                max_tokens_floor_applied = True

        # Gateway prompt-cache key (LLM leg, gateway-registered routes
        # only): memory products send no prompt_cache_key, so the
        # provider's content-addressed prefix cache hits their
        # extraction/dream prompts across runs (measured live: a fresh
        # mem0 run's first extraction call came back ~99% cached). A
        # route behind GatewayProxy carries that gateway instance's
        # per-run base (minted in GatewayProxy.__init__, one instance per
        # runner invocation), so every call of this run shares one
        # per-run unique key per route. Whether a fresh key actually
        # isolates runs on this provider is NOT guaranteed here (repo
        # history: a fresh v5 mem0 run key still drew 2420/2431 cached
        # tokens): provider prefix-cache behaviour is measured live
        # separately — see run_summary warm detection. An existing
        # STRING key (the agent leg's per-task key)
        # is never overwritten; only an absent / null / false value is
        # replaced. The splice is byte-preserving (see
        # _inject_prompt_cache_key): the forwarded body differs from
        # the client's by this field alone, whatever the scoped patches
        # above already did to it. Applied once, here, before the retry
        # loop: ``raw`` is reused by every attempt, so absorbed-429 /
        # overload retries of one logical request carry the same key.
        # Non-JSON bodies and standalone (non-gateway) proxies are
        # forwarded exactly as sent.
        prompt_cache_key_used: str | None = None
        gateway_owned_cache_key = False
        if kind == "llm" and request_body_is_json_object:
            existing_cache_key = request_body.get("prompt_cache_key")
            if isinstance(existing_cache_key, str):
                prompt_cache_key_used = _ledger_safe_cache_key(existing_cache_key)
            elif self._gateway_cache_key_base is not None and (
                "prompt_cache_key" not in request_body
                or existing_cache_key is None
                or existing_cache_key is False
            ):
                with self._lock:
                    candidate = self._gateway_cache_key_locked()
                injected_raw = _inject_prompt_cache_key(raw, candidate)
                if injected_raw is not None:
                    raw = injected_raw
                    request_body = {
                        **request_body,
                        "prompt_cache_key": candidate,
                    }
                    prompt_cache_key_used = _ledger_safe_cache_key(candidate)
                    gateway_owned_cache_key = True

        # Cache-cost hash chain (opt-in, LLM leg only): compute the chain
        # hashes ONCE here, on the final body after every rewrite and the
        # prompt_cache_key splice above, before the retry loop. The seq is
        # allocated only once an attempt is actually forwarded upstream, so
        # requests refused earlier (auth/stream) or expiring in the limiter
        # before any forward (deadline_before_forward) consume no seq and
        # cannot leave gaps or zero-prompt chained rows. A chain failure
        # must never break the proxied call: the request then simply carries
        # no chain fields and the offline simulator marks that row
        # incomplete.
        computed_chain: dict[str, Any] | None = None
        cache_chain_fields: dict[str, Any] = {}
        if self._cache_chain and kind == "llm":
            try:
                computed_chain = compute_wire_chain(
                    raw=raw,
                    request_body=request_body if request_body_is_json_object else None,
                    is_json_object=request_body_is_json_object,
                    block_tokens=self._cache_chain_block_tokens,
                )
            except Exception:
                computed_chain = None

        # Real deadline for retrying routes: every attempt — the first
        # included — must finish within this route's own request
        # timeout counted from the first attempt. Non-retry routes and
        # non-LLM legs keep the pre-deadline behavior (full timeout per
        # attempt, no post-limiter check).
        deadline = (
            started + self._request_timeout_s
            if kind == "llm" and self._retry_rate_limited
            else None
        )
        rate_retries = 0  # 429 retries so far (also the Retry-After backoff step)
        overload_retries = 0  # 500/502/503/504 retries so far
        retries_forwarded = 0
        overload_forwarded = 0
        pending_retry_row: dict[str, Any] | None = None
        pending_is_overload = False
        last_status = 0
        last_content_type = "application/json"
        last_response_body = b'{"error":{"message":"upstream connection failed"}}'
        # Whether the attempt that produced the final status was really
        # sent upstream. A deadline that passes during the limiter wait
        # (``forwarded`` False) replaces the status with the previous
        # attempt's answer and must never mark the final row unanswered:
        # nothing was sent, nothing could have been charged.
        final_attempt_forwarded = False
        any_forwarded = False
        while True:
            status, content_type, response_body, retry_after, forwarded = self._forward(
                kind, raw, request_body, deadline=deadline
            )
            final_attempt_forwarded = forwarded
            if not forwarded:
                # The deadline passed during the sleep/limiter wait, so
                # no attempt followed the pending 429: it is not counted
                # as a retry, and the last upstream answer stands as the
                # final failure (counted exactly once below).
                status, content_type, response_body = (
                    last_status,
                    last_content_type,
                    last_response_body,
                )
                break
            any_forwarded = True
            if computed_chain is not None and not cache_chain_fields:
                with self._lock:
                    self._cache_chain_seq += 1
                    chain_seq = self._cache_chain_seq
                cache_chain_fields = {"cache_chain_seq": chain_seq, **computed_chain}
            if pending_retry_row is not None:
                # Only now is it certain another attempt really followed
                # the absorbed answer, so only now is it ledgered/counted.
                self._record(pending_retry_row)
                if pending_is_overload:
                    overload_forwarded += 1
                else:
                    retries_forwarded += 1
                pending_retry_row = None
            delay = self._retry_delay(
                kind, status, retry_after, rate_retries, overload_retries, started
            )
            if delay is None:
                if status in _OVERLOAD_STATUSES and gateway_owned_cache_key:
                    with self._lock:
                        self._gateway_cache_key_gen += 1
                break
            pending_is_overload = status in _OVERLOAD_STATUSES
            pending_retry_row = {
                "ts": self._clock(),
                "kind": kind,
                "model": request_body.get("model"),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "cost_usd": 0.0,
                "upstream_status": status,
                "latency_ms": round((self._monotonic_clock() - started) * 1000),
                "tokens_source": "none",
                "retry_attempt": rate_retries + overload_retries + 1,
                "retry_delay_s": round(delay, 3),
            }
            pending_retry_row[
                "upstream_overload_retry"
                if pending_is_overload
                else "rate_limited_retry"
            ] = True
            if prompt_cache_key_used is not None:
                pending_retry_row["prompt_cache_key"] = prompt_cache_key_used
            if cache_chain_fields:
                pending_retry_row.update(cache_chain_fields)
            if pending_is_overload and gateway_owned_cache_key:
                with self._lock:
                    self._gateway_cache_key_gen += 1
                    new_candidate = self._gateway_cache_key_locked()
                injected_retry = _inject_prompt_cache_key(raw, new_candidate)
                if injected_retry is not None:
                    raw = injected_retry
                    request_body = {
                        **request_body,
                        "prompt_cache_key": new_candidate,
                    }
                    prompt_cache_key_used = _ledger_safe_cache_key(new_candidate)
            last_status, last_content_type, last_response_body = (
                status,
                content_type,
                response_body,
            )
            self._sleep(delay)
            if pending_is_overload:
                overload_retries += 1
            else:
                rate_retries += 1

        latency_ms = round((self._monotonic_clock() - started) * 1000)
        row: dict[str, Any] = {
            "ts": self._clock(),
            "kind": kind,
            "model": request_body.get("model"),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "cost_usd": 0.0,
            "upstream_status": status,
            "latency_ms": latency_ms,
            "tokens_source": "none",
            "has_max_tokens": (
                "max_tokens" in request_body or "max_completion_tokens" in request_body
            ),
            "stream": request_body.get("stream"),
            "tool_choice_rewritten": tool_choice_rewritten,
            "tool_choice_original": tool_choice_original,
        }
        if retries_forwarded:
            row["rate_limited_retries"] = retries_forwarded
        if overload_forwarded:
            row["upstream_overload_retries"] = overload_forwarded
        if encoding_format_rewritten:
            row["encoding_format_rewritten"] = True
        if prompt_cache_key_used is not None:
            row["prompt_cache_key"] = prompt_cache_key_used
        if cache_chain_fields:
            row.update(cache_chain_fields)
        if kind == "llm" and not any_forwarded:
            row["deadline_before_forward"] = True
        if kind == "llm" and status == 0 and final_attempt_forwarded:
            # Sent upstream, no answer: the provider may have charged
            # for this call while its usage is unrecorded. Only the
            # final row is marked (pending-retry rows carry their
            # absorbed 429/overload status, never 0); route refusals
            # return earlier and never reach here.
            row["upstream_unanswered"] = True
        if kind == "llm" and self._reasoning_effort is not None:
            row["reasoning_effort"] = self._reasoning_effort
            row["reasoning_effort_original"] = reasoning_effort_original
        if kind == "llm" and floor is not None:
            row["max_tokens_original"] = max_tokens_original
            row["max_tokens_floor_applied"] = max_tokens_floor_applied
        try:
            parsed = json.loads(response_body) if response_body else {}
        except (ValueError, UnicodeDecodeError):
            parsed = {}
        if kind == "rerank":
            if status == 200 and isinstance(parsed, dict):
                results = parsed.get("results")
                if isinstance(results, list):
                    row["rerank_results"] = len(results)
            documents = request_body.get("documents")
            if isinstance(documents, list):
                row["rerank_documents"] = len(documents)
        elif status == 200 and isinstance(parsed, dict):
            usage = parsed.get("usage")
            if isinstance(usage, Mapping):
                details = usage.get("prompt_tokens_details")
                cached = 0
                if isinstance(details, Mapping):
                    cached = _usage_int(details, "cached_tokens")
                if not cached:
                    cached = _usage_int(usage, "cached_tokens")
                row["prompt_tokens"] = _usage_int(
                    usage, "prompt_tokens", "input_tokens"
                )
                row["completion_tokens"] = _usage_int(
                    usage, "completion_tokens", "output_tokens"
                )
                row["cached_tokens"] = cached
                if row["prompt_tokens"] or row["completion_tokens"]:
                    row["tokens_source"] = "usage"
            if kind == "llm":
                prompt = int(row["prompt_tokens"])
                cached_tokens = min(int(row["cached_tokens"]), prompt)
                completion = int(row["completion_tokens"])
                row["cost_usd"] = (
                    (prompt - cached_tokens) * self._rates["input"]
                    + cached_tokens * self._rates["cached_input"]
                    + completion * self._rates["output"]
                ) / 1_000_000
                choices = parsed.get("choices")
                if (
                    isinstance(choices, list)
                    and choices
                    and isinstance(choices[0], Mapping)
                ):
                    row["finish_reason"] = choices[0].get("finish_reason")
            else:
                row["cost_usd"] = 0.0
                if row.get("tokens_source") != "usage":
                    estimated = sum(
                        _estimate_tokens(text)
                        for text in _embedding_input_texts(request_body.get("input"))
                    )
                    row["prompt_tokens"] = estimated
                    row["tokens_source"] = "estimated" if estimated else "none"
                data = parsed.get("data")
                if isinstance(data, list):
                    row["embedding_count"] = len(data)
                    first = data[0] if data else None
                    if isinstance(first, Mapping) and isinstance(
                        first.get("embedding"), list
                    ):
                        row["embedding_dims"] = len(first["embedding"])
        self._record(row)

        handler.send_response(status if status else 502)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(response_body)))
        handler.end_headers()
        if response_body:
            handler.wfile.write(response_body)


class GatewayProxy:
    """One physical listener fronting every provider-egress route.

    Routes are path prefixes (``/reme-s<i>/``, ``/runner/``,
    ``/ledgermind-core/``) mapped to embedded ``MeteringProxy``
    instances. The prefix is stripped before the route proxy handles
    the request, so each route's upstream sees the clean provider
    path (``/v1/chat/completions``). Unknown prefixes get a 404 and
    are never forwarded. All routes share the one run-wide token
    bucket object they were constructed with; per-route ledgers and
    snapshots stay separate (route-tagged rows).

    The gateway also owns the run's prompt-cache-key base: routes
    registered here stamp key-less LLM bodies with
    ``memroi-gw-<base>-<route>`` (see ``MeteringProxy._handle``).
    """

    def __init__(self, routes: Mapping[str, MeteringProxy] | None = None) -> None:
        self._routes: dict[str, MeteringProxy] = {}
        # One cache-key base per gateway instance (= one runner
        # invocation: run() builds a fresh GatewayProxy per run). Every
        # route proxy registered here receives it and stamps LLM bodies
        # that carry no string prompt_cache_key of their own with
        # ``memroi-gw-<base>-<route>`` -- stable within the run, unique
        # across runs (provider cache isolation is not guaranteed;
        # see MeteringProxy._handle).
        self._cache_key_base = uuid.uuid4().hex[:12]
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None
        for name, proxy in dict(routes or {}).items():
            self.register_route(name, proxy)

    @property
    def routes(self) -> dict[str, MeteringProxy]:
        with self._lock:
            return dict(self._routes)

    @property
    def cache_key_base(self) -> str:
        """This gateway instance's prompt-cache-key base (12 hex chars).

        Read-only: the base is minted once in ``__init__`` and pushed to
        every registered route; the runner reads it to declare the
        actual base in the run manifest (``gateway_prompt_cache_key``
        block). It is NOT the agent/judge leg's ``prompt_cache_run_id``:
        that namespace belongs to the provider clients, this one to the
        gateway's per-route stamps.
        """

        return self._cache_key_base

    def _attach(self, name: str, proxy: MeteringProxy) -> None:
        assert self.port is not None
        proxy.port = self.port
        proxy._gateway_container_base_url = (
            f"http://host.docker.internal:{self.port}/{name}/v1"
        )
        proxy._gateway_host_base_url = f"http://127.0.0.1:{self.port}/{name}/v1"

    def register_route(self, name: str, proxy: MeteringProxy) -> None:
        if not name or "/" in name:
            raise ValueError(f"gateway route name must be one path segment: {name!r}")
        if proxy._server is not None:
            raise ValueError(
                "gateway route proxy already owns a listener; "
                "construct it embedded=True instead"
            )
        proxy._embedded = True
        proxy._route_name = name
        proxy._gateway_cache_key_base = self._cache_key_base
        proxy.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._routes[name] = proxy
        if self.port is not None:
            self._attach(name, proxy)

    def container_route_url(self, name: str) -> str:
        if self.port is None:
            raise RuntimeError("gateway proxy is not started")
        return f"http://host.docker.internal:{self.port}/{name}/v1"

    def host_route_url(self, name: str) -> str:
        if self.port is None:
            raise RuntimeError("gateway proxy is not started")
        return f"http://127.0.0.1:{self.port}/{name}/v1"

    def _dispatch(self, handler: BaseHTTPRequestHandler) -> None:
        raw = handler.path or ""
        path_part, sep, query = raw.partition("?")
        parts = path_part.strip("/").split("/", 1)
        route: MeteringProxy | None = None
        rest = ""
        if len(parts) == 2:
            with self._lock:
                route = self._routes.get(parts[0])
            rest = parts[1]
        if route is None:
            body = b'{"error":{"message":"not found"}}'
            handler.send_response(404)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            return
        handler.path = "/" + rest + (sep + query if sep else "")
        route._handle(handler)

    def start(self) -> None:
        if self._server is not None:
            return
        gateway = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                gateway._dispatch(self)

            def do_GET(self) -> None:  # noqa: N802
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        # 0.0.0.0: containers reach the gateway via host.docker.internal.
        self._server = ThreadingHTTPServer(("0.0.0.0", 0), _Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        with self._lock:
            routes = dict(self._routes)
        for name, proxy in routes.items():
            self._attach(name, proxy)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="provider-egress-gateway",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server is None:
            return
        server, self._server = self._server, None
        self.port = None
        server.shutdown()
        server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None
