"""Cache-independent comparative costing by prefix-cache simulation.

The provider's prompt cache makes the recorded agent/memory cost of a
run depend on cache state left behind by earlier runs (warm cache,
arm order, number of cycles). This module prices a leg as if the cache
started empty for every ``run x arm x leg x model`` scope: requests are
scored in order against the prefixes seen so far in the same scope,
then inserted. The result is a declared simulation convention (see the
``cost_model_version`` snapshot written into every new bundle
manifest), not a claim about the provider's internals; the factual
provider figures are always reported next to it for reference.

Model (amendment 2026-12-13, token blocks):

- canonical text is tokenized with the repo's provider-independent
  ``benchmark_tokens`` regex ``\\w+|[^\\w\\s]`` (kept local here so this
  stdlib-only module never imports the provider stack);
- blocks are ``prompt_cache.block_tokens`` benchmark tokens each, the
  chain is ``h_i = SHA256(h_{i-1} || block_i)`` over the joined token
  text of the block, and a block only matches at the same position;
- a match counts from ``prompt_cache.min_prefix_tokens`` matched
  benchmark tokens; matched benchmark tokens are converted to provider
  tokens proportionally per request
  (``matched_bench * prompt_tokens / total_bench_tokens``) and the
  provider's reporting offset (``prompt_cache.report_offset_tokens``,
  Direct Meta reports a hit as ``128*k - 12``) is subtracted with a
  floor of 0 when the match is nonzero;
- retention inside a scope is ``unbounded_within_scope`` -- a
  simulation convention, not a provider promise.

Parameters and rates are never hard-coded into the simulation: they
resolve from the bundle manifest snapshot (new bundles) -> the model
config (``configs/provider.json`` ``prompt_cache`` / rate keys, legacy
bundles) -> an explicit last-resort fallback that is always flagged
``assumed``. Each provider carries its own values in its own config.

No request/response bodies are stored anywhere by this module: the
agent leg re-derives canonical text from the already-recorded
``calls.jsonl`` in memory, and the memory leg consumes only the hash
chains the metering proxy recorded in the route ledgers.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
RETENTION = "unbounded_within_scope"
SCOPE = "run\u00d7arm\u00d7leg\u00d7model"
TOKENIZER = "benchmark_tokens"

_DEFAULT_PROVIDER_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "provider.json"
)
# Last-resort values, used only when neither a bundle snapshot nor the
# model config carries the parameters; every use is flagged ``assumed``
# so a result built on them can never pass as measured.
_FALLBACK_BLOCK_TOKENS = 128
_FALLBACK_MIN_PREFIX_TOKENS = 128
_FALLBACK_REPORT_OFFSET_TOKENS = 0
_FALLBACK_RATES = {"input": 0.07, "cached_input": 0.002, "output": 0.35}

# Top-level wire fields that never enter a memory-leg canonical body:
# sampling/output-shaping fields and the gateway's own cache stamp.
WIRE_EXCLUDED_FIELDS = frozenset(
    {
        "prompt_cache_key",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stream",
        "reasoning",
        "reasoning_effort",
    }
)


# -- parameter / rate resolution -------------------------------------------


@dataclass(frozen=True)
class CacheParams:
    """Resolved prompt-cache simulation parameters for one model."""

    block_tokens: int
    min_prefix_tokens: int
    report_offset_tokens: int = 0
    source: str = "fallback"  # bundle_snapshot | config | fallback
    assumed: bool = True

    def version_string(self) -> str:
        text = f"cache-sim-v1-b{self.block_tokens}-m{self.min_prefix_tokens}"
        if self.report_offset_tokens:
            text += f"-o{self.report_offset_tokens}"
        return text + "-bench"

    def snapshot(self) -> dict[str, Any]:
        return {
            "block_tokens": self.block_tokens,
            "min_prefix_tokens": self.min_prefix_tokens,
            "report_offset_tokens": self.report_offset_tokens,
        }


@dataclass(frozen=True)
class Rates:
    """USD per 1M tokens: uncached input / cached input / output."""

    input_per_million: float
    cached_input_per_million: float
    output_per_million: float
    source: str = "fallback"  # bundle_snapshot | config | fallback
    assumed: bool = True

    def snapshot(self) -> dict[str, float]:
        return {
            "input": self.input_per_million,
            "cached_input": self.cached_input_per_million,
            "output": self.output_per_million,
        }


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _rate_value(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value >= 0 else None


def load_provider_config(
    provider_config: Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any] | None:
    """The model config mapping: explicit mapping/path, else the repo's
    ``configs/provider.json``; ``None`` when nothing readable exists."""
    if isinstance(provider_config, Mapping):
        return dict(provider_config)
    if provider_config is None:
        path: str | Path | None = _DEFAULT_PROVIDER_CONFIG
    else:
        path = provider_config
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _params_from_section(section: Any) -> CacheParams | None:
    if not isinstance(section, Mapping):
        return None
    block = _positive_int(section.get("block_tokens"))
    minimum = _positive_int(section.get("min_prefix_tokens"))
    if block is None or minimum is None:
        return None
    offset = _nonnegative_int(section.get("report_offset_tokens"))
    return CacheParams(
        block_tokens=block,
        min_prefix_tokens=minimum,
        report_offset_tokens=offset if offset is not None else 0,
    )


def _manifest_cost_model(manifest: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if isinstance(manifest, Mapping):
        block = manifest.get("cost_model_version")
        if isinstance(block, Mapping):
            return block
    return {}


def resolve_cache_params(
    manifest: Mapping[str, Any] | None = None,
    provider_config: Mapping[str, Any] | str | Path | None = None,
) -> CacheParams:
    """Bundle snapshot -> model config ``prompt_cache`` -> fallback.

    A snapshot hit is the bundle's own declared model (``assumed`` is
    False). Config-sourced values (legacy bundles without a snapshot)
    and the last-resort fallback are both flagged ``assumed``.
    """
    snapshot = _manifest_cost_model(manifest)
    from_snapshot = _params_from_section(snapshot.get("prompt_cache"))
    if from_snapshot is not None:
        # A snapshot frozen from the run's own provider config
        # (``params_source`` "config"/"bundle_snapshot") is this
        # bundle's authoritative model; one frozen from the fallback
        # (or with no recorded source) stays flagged assumed forever,
        # so a fallback guess can never launder into measured truth.
        snap_source = snapshot.get("params_source")
        return CacheParams(
            block_tokens=from_snapshot.block_tokens,
            min_prefix_tokens=from_snapshot.min_prefix_tokens,
            report_offset_tokens=from_snapshot.report_offset_tokens,
            source="bundle_snapshot",
            assumed=snap_source not in ("config", "bundle_snapshot"),
        )
    config = load_provider_config(provider_config)
    if config is not None:
        from_config = _params_from_section(config.get("prompt_cache"))
        if from_config is not None:
            return CacheParams(
                block_tokens=from_config.block_tokens,
                min_prefix_tokens=from_config.min_prefix_tokens,
                report_offset_tokens=from_config.report_offset_tokens,
                source="config",
                assumed=True,
            )
    return CacheParams(
        block_tokens=_FALLBACK_BLOCK_TOKENS,
        min_prefix_tokens=_FALLBACK_MIN_PREFIX_TOKENS,
        report_offset_tokens=_FALLBACK_REPORT_OFFSET_TOKENS,
        source="fallback",
        assumed=True,
    )


def resolve_rates(
    manifest: Mapping[str, Any] | None = None,
    provider_config: Mapping[str, Any] | str | Path | None = None,
) -> Rates:
    """Bundle snapshot -> bundle provider settings -> model config ->
    fallback, per rate key. ``assumed`` when any value came from the
    live config (legacy bundle) or the fallback."""
    snapshot = _manifest_cost_model(manifest)
    snap_rates = snapshot.get("rates_usd_per_million")
    snap_rates = snap_rates if isinstance(snap_rates, Mapping) else {}
    settings = {}
    if isinstance(manifest, Mapping):
        raw_settings = manifest.get("provider_settings")
        if isinstance(raw_settings, Mapping):
            settings = raw_settings
    config = load_provider_config(provider_config) or {}
    keys = (
        ("input", "input_rate_usd_per_million"),
        ("cached_input", "cached_input_rate_usd_per_million"),
        ("output", "output_rate_usd_per_million"),
    )
    # Same laundering guard as the cache params: a rates snapshot
    # frozen from the fallback (or with no recorded source) keeps its
    # assumed flag instead of reading as authoritative.
    snap_assumed = snapshot.get("rates_source") not in ("config", "bundle_snapshot")
    values: dict[str, float] = {}
    sources: list[str] = []
    assumed_keys: list[bool] = []
    for name, config_key in keys:
        value = _rate_value(snap_rates.get(name))
        source = "bundle_snapshot"
        key_assumed = snap_assumed
        if value is None:
            value = _rate_value(settings.get(config_key))
            source = "bundle_snapshot"
            key_assumed = False
        if value is None:
            value = _rate_value(config.get(config_key))
            source = "config"
            key_assumed = True
        if value is None:
            value = _FALLBACK_RATES[name]
            source = "fallback"
            key_assumed = True
        values[name] = value
        sources.append(source)
        assumed_keys.append(key_assumed)
    assumed = any(assumed_keys)
    source_label = (
        "bundle_snapshot"
        if all(s == "bundle_snapshot" for s in sources)
        else "config"
        if all(s != "fallback" for s in sources)
        else "fallback"
    )
    return Rates(
        input_per_million=values["input"],
        cached_input_per_million=values["cached_input"],
        output_per_million=values["output"],
        source=source_label,
        assumed=assumed,
    )


def cost_model_snapshot(params: CacheParams, rates: Rates) -> dict[str, Any]:
    """The ``cost_model_version`` block written into a new manifest."""
    return {
        "version": params.version_string(),
        "prompt_cache": params.snapshot(),
        "rates_usd_per_million": rates.snapshot(),
        "retention": RETENTION,
        "scope": SCOPE,
        "tokenizer": TOKENIZER,
        "tokenizer_pattern": TOKEN_RE.pattern,
        "hash": "sha256_chain",
        "params_source": params.source,
        "rates_source": rates.source,
    }


# -- canonicalization: agent leg -------------------------------------------


def _canon(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def norm_msg(message: Any) -> dict[str, Any]:
    """One message without tool-call ids (never rendered to the model)."""
    if not isinstance(message, Mapping):
        return {"role": None, "content": None}
    out: dict[str, Any] = {
        "role": message.get("role"),
        "content": message.get("content"),
    }
    tool_calls = message.get("tool_calls")
    if tool_calls:
        normalized = []
        for call in tool_calls:
            function = {}
            if isinstance(call, Mapping):
                raw_function = call.get("function")
                if isinstance(raw_function, Mapping):
                    function = raw_function
            normalized.append(
                {"name": function.get("name"), "arguments": function.get("arguments")}
            )
        out["tool_calls"] = normalized
    return out


def canonical_parts_agent(
    record: Mapping[str, Any], tools_by_probe: Mapping[str, Any] | None
) -> list[str]:
    """Canonical parts of one agent call: normalized messages with the
    probe's tool definitions inserted after the first system message
    (at the head when there is no system message)."""
    parts: list[str] = []
    messages = [norm_msg(item) for item in (record.get("messages") or [])]
    tools = None
    if tools_by_probe is not None:
        tools = tools_by_probe.get(record.get("task_id"))
    inserted = False
    for message in messages:
        parts.append(_canon(message))
        if tools and not inserted and message.get("role") == "system":
            parts.append(_canon({"tools": tools}))
            inserted = True
    if tools and not inserted:
        parts.insert(0, _canon({"tools": tools}))
    return parts


def canonical_text_agent(
    record: Mapping[str, Any], tools_by_probe: Mapping[str, Any] | None = None
) -> str:
    return "\n".join(canonical_parts_agent(record, tools_by_probe))


def canonical_bytes_agent(
    record: Mapping[str, Any], tools_by_probe: Mapping[str, Any] | None = None
) -> bytes:
    return canonical_text_agent(record, tools_by_probe).encode("utf-8")


def tools_by_probe_from_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    contracts = manifest.get("output_contracts_by_probe") or {}
    if not isinstance(contracts, Mapping):
        return {}
    return {
        key: (value or {}).get("tools") if isinstance(value, Mapping) else None
        for key, value in contracts.items()
    }


def _agent_tokens(
    record: Mapping[str, Any], tools_by_probe: Mapping[str, Any] | None
) -> Iterator[str]:
    # Parts are joined by "\n" (whitespace), which no benchmark token
    # contains, so tokenizing part by part equals tokenizing the join
    # while never materializing the whole canonical text.
    for part in canonical_parts_agent(record, tools_by_probe):
        yield from TOKEN_RE.findall(part)


# -- canonicalization: wire bodies (memory leg / proxy) --------------------


def _strip_tool_call(call: Any) -> Any:
    """One wire tool call reduced to its rendered core (name/arguments),
    mirroring the agent leg's ``norm_msg``: ids and types never reach
    the model, so they must not cut the simulated prefix either."""
    if not isinstance(call, Mapping):
        return _strip_wire(call)
    function = call.get("function")
    if isinstance(function, Mapping):
        return {
            "function": {
                "name": function.get("name"),
                "arguments": _strip_wire(function.get("arguments")),
            }
        }
    return {
        key: _strip_wire(value)
        for key, value in call.items()
        if key not in ("id", "type", "tool_call_id")
    }


def _strip_wire(value: Any) -> Any:
    """Recursively drop ``tool_call_id`` everywhere and reduce every
    ``tool_calls`` element to its rendered core."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "tool_call_id":
                continue
            if key == "tool_calls" and isinstance(item, list):
                out[key] = [_strip_tool_call(entry) for entry in item]
            else:
                out[key] = _strip_wire(item)
        return out
    if isinstance(value, list):
        return [_strip_wire(item) for item in value]
    return value


def canonical_wire_bytes(body: Mapping[str, Any]) -> bytes:
    """Canonical JSON of a wire body minus cache/sampling fields
    (top-level) and tool-call ids (recursively)."""
    filtered = {k: v for k, v in body.items() if k not in WIRE_EXCLUDED_FIELDS}
    return json.dumps(
        _strip_wire(filtered), ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def canonical_wire_for_raw(raw: bytes) -> tuple[bytes, str]:
    """(canonical bytes, mode) for a raw wire body: a JSON object is
    canonicalized; anything else passes through byte-for-byte."""
    try:
        parsed = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return raw, "raw_passthrough"
    if isinstance(parsed, dict):
        return canonical_wire_bytes(parsed), "canonical"
    return raw, "raw_passthrough"


# -- token-block hash chains ------------------------------------------------


def _block_bytes(tokens: list[str]) -> bytes:
    # Benchmark tokens never contain whitespace, so the space join is an
    # unambiguous encoding of the token sequence of the block.
    return " ".join(tokens).encode("utf-8")


def chain_hashes_from_tokens(
    tokens: Iterable[str], block_tokens: int
) -> tuple[list[bytes], int]:
    """Chained SHA-256 over successive token blocks; returns the chain
    digests and the total benchmark-token count."""
    chain: list[bytes] = []
    prev = b""
    block: list[str] = []
    total = 0
    for token in tokens:
        block.append(token)
        total += 1
        if len(block) >= block_tokens:
            prev = hashlib.sha256(prev + _block_bytes(block)).digest()
            chain.append(prev)
            block = []
    if block:
        prev = hashlib.sha256(prev + _block_bytes(block)).digest()
        chain.append(prev)
    return chain, total


def _token_stream(text: str) -> Iterator[str]:
    # finditer, not findall: a 20 MB body must not materialize a
    # multi-million-entry token list on the proxy's request path.
    for match in TOKEN_RE.finditer(text):
        yield match.group()


def chain_hashes(data: str | bytes, block_tokens: int) -> list[bytes]:
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    chain, _ = chain_hashes_from_tokens(_token_stream(text), block_tokens)
    return chain


def chain_hex_for_text(text: str | bytes, block_tokens: int) -> tuple[list[str], int]:
    raw = text.decode("utf-8", errors="replace") if isinstance(text, bytes) else text
    chain, total = chain_hashes_from_tokens(_token_stream(raw), block_tokens)
    return [digest.hex() for digest in chain], total


def compute_wire_chain(
    *,
    raw: bytes,
    request_body: Mapping[str, Any] | None,
    is_json_object: bool,
    block_tokens: int,
) -> dict[str, Any]:
    """Hash chain for one final wire body (proxy side).

    ``request_body``/``is_json_object`` describe the body after every
    proxy rewrite and the cache-key splice; the canonical form strips
    the stamp and sampling fields, so the chain is invariant to them.
    Non-JSON bodies hash their raw bytes (``raw_passthrough``).
    """
    if is_json_object and isinstance(request_body, Mapping):
        canonical = canonical_wire_bytes(request_body)
        mode = "canonical"
    else:
        canonical, mode = raw, "raw_passthrough"
    hex_chain, total = chain_hex_for_text(canonical, block_tokens)
    return {
        "cache_chain": hex_chain,
        "cache_chain_bench_tokens": total,
        "cache_chain_block_tokens": block_tokens,
        "cache_chain_mode": mode,
    }


def _parse_chain(value: Any) -> list[bytes] | None:
    if not isinstance(value, list) or not value:
        return None
    chain: list[bytes] = []
    for item in value:
        if not isinstance(item, str) or len(item) != 64:
            return None
        try:
            chain.append(bytes.fromhex(item))
        except ValueError:
            return None
    return chain


# -- pricing -----------------------------------------------------------------


def _cost_usd(prompt: int, matched: float, completion: int, rates: Rates) -> float:
    return (
        (prompt - matched) * rates.input_per_million
        + matched * rates.cached_input_per_million
        + completion * rates.output_per_million
    ) / 1_000_000


def _provider_matched(
    matched_bench: int, total_bench: int, prompt_tokens: int, params: CacheParams
) -> float:
    """Benchmark-token match -> provider tokens for one request,
    including the provider reporting offset (floor 0)."""
    if matched_bench <= 0 or total_bench <= 0 or prompt_tokens <= 0:
        return 0.0
    matched = matched_bench * prompt_tokens / total_bench
    if params.report_offset_tokens:
        matched = max(0.0, matched - params.report_offset_tokens)
    return matched


def _longest_match(
    chain: list[bytes],
    seen: set[tuple[int, bytes]],
    params: CacheParams,
    total_bench: int,
) -> int:
    """Matched benchmark tokens: whole blocks only, from the minimum."""
    for k in range(len(chain), 0, -1):
        if (k, chain[k - 1]) in seen:
            matched_bench = min(k * params.block_tokens, total_bench)
            return matched_bench if matched_bench >= params.min_prefix_tokens else 0
    return 0


def _int_field(row: Mapping[str, Any], *names: str) -> int:
    for name in names:
        value = row.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
    return 0


def _float_field(row: Mapping[str, Any], name: str) -> float:
    value = row.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


# -- agent leg ---------------------------------------------------------------


def simulate_agent_leg(
    records: Iterable[Mapping[str, Any]] | str | Path,
    tools_by_probe: Mapping[str, Any] | None = None,
    *,
    params: CacheParams,
    rates: Rates,
    default_model: str | None = None,
) -> dict[str, Any]:
    """Price one arm's agent leg from its ``calls`` records (or a
    ``calls.jsonl`` path, streamed line by line) with an empty cache
    per model scope. Calls without ``usage.prompt_tokens`` are skipped
    from scoring and from insertion, with their own counter."""
    close_after = False
    if isinstance(records, (str, Path)):
        handle = Path(records).open(encoding="utf-8")
        close_after = True

        def _lines() -> Iterator[dict[str, Any]]:
            for line in handle:
                if line.strip():
                    try:
                        value = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(value, dict):
                        yield value

        record_iter: Iterator[Mapping[str, Any]] = _lines()
    else:
        record_iter = iter(records)

    seen_by_model: dict[str, set[tuple[int, bytes]]] = {}
    prompt_total = completion_total = actual_cached_total = 0
    actual_usd = 0.0
    matched_total = 0.0
    scored = skipped = 0
    try:
        for record in record_iter:
            if not isinstance(record, Mapping):
                continue
            usage = record.get("usage")
            usage = usage if isinstance(usage, Mapping) else {}
            prompt_tokens = _int_field(usage, "prompt_tokens")
            if prompt_tokens <= 0:
                skipped += 1
                continue
            model = str(record.get("model") or default_model or "")
            chain, total_bench = chain_hashes_from_tokens(
                _agent_tokens(record, tools_by_probe), params.block_tokens
            )
            seen = seen_by_model.setdefault(model, set())
            matched_bench = _longest_match(chain, seen, params, total_bench)
            matched_total += _provider_matched(
                matched_bench, total_bench, prompt_tokens, params
            )
            for position, digest in enumerate(chain, start=1):
                seen.add((position, digest))
            completion = _int_field(usage, "completion_tokens")
            prompt_total += prompt_tokens
            completion_total += completion
            actual_cached_total += _int_field(usage, "cached_tokens")
            actual_usd += _float_field(record, "cost_usd")
            scored += 1
    finally:
        if close_after:
            handle.close()
    return {
        "calls_scored": scored,
        "calls_skipped_no_usage": skipped,
        "prompt_tokens": prompt_total,
        "completion_tokens": completion_total,
        "actual_cached_tokens": actual_cached_total,
        "actual_cached_frac": round(actual_cached_total / prompt_total, 4)
        if prompt_total
        else 0,
        "sim_matched_tokens": matched_total,
        "sim_matched_frac": round(matched_total / prompt_total, 4)
        if prompt_total
        else 0,
        "simulated_usd": _cost_usd(
            prompt_total, matched_total, completion_total, rates
        ),
        "no_cache_usd": _cost_usd(prompt_total, 0.0, completion_total, rates),
        "actual_usd": actual_usd,
    }


def simulate_agent_bundle(
    bundle_dir: str | Path,
    provider_config: Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Replay one bundle dir (``calls.jsonl`` + ``manifest.json``)."""
    bundle = Path(bundle_dir)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    params = resolve_cache_params(manifest, provider_config)
    rates = resolve_rates(manifest, provider_config)
    settings = manifest.get("provider_settings")
    model = None
    if isinstance(settings, Mapping):
        model = settings.get("model")
    result = simulate_agent_leg(
        bundle / "calls.jsonl",
        tools_by_probe_from_manifest(manifest),
        params=params,
        rates=rates,
        default_model=str(model) if model else None,
    )
    result.update(
        {
            "arm": bundle.name,
            "model": model,
            "cost_model_version": params.version_string(),
            "assumed_params": params.assumed or rates.assumed,
            "params_source": params.source,
            "rates_source": rates.source,
            "prompt_cache": params.snapshot(),
            "rates_usd_per_million": rates.snapshot(),
        }
    )
    return result


# -- memory leg (ledger hash chains) ----------------------------------------


def _is_retry_pending(row: Mapping[str, Any]) -> bool:
    return bool(row.get("rate_limited_retry") or row.get("upstream_overload_retry"))


def simulate_memory_chains(
    rows: Iterable[Mapping[str, Any]],
    *,
    params: CacheParams,
    rates: Rates,
) -> dict[str, Any]:
    """Price memory-leg ledger rows from their recorded hash chains.

    Scope is arm x leg x model within one call: all ledger files of
    one arm (e.g. ReMe shards) share one simulated cache, replayed in
    ``ts`` order with ``cache_chain_seq`` as tie-break within a file.
    Rows are deduplicated per (route, model, seq) so pending-retry
    rows fold into their final row; embeddings/rerank rows are out of
    scope. Any LLM row without a usable chain, a block size that does
    not match the resolved params (``block_mismatch``), a final chained
    row with ``prompt_tokens=0`` (``zero_prompt_chained_row``), a seq
    gap, or an unanswered call makes the result ``complete`` False and
    the simulated price ``None`` where it cannot be trusted.
    """
    groups: dict[tuple[str, str], dict[int, Mapping[str, Any]]] = {}
    unsequenced: list[tuple[str, str, int, Mapping[str, Any]]] = []
    reasons: list[str] = []
    llm_rows = 0
    encounter = 0

    def _scope(row: Mapping[str, Any]) -> tuple[str, str]:
        return (str(row.get("route") or ""), str(row.get("model") or ""))

    def _rank(item: Mapping[str, Any]) -> tuple[int, int]:
        return (
            0 if _is_retry_pending(item) else 1,
            1 if _int_field(item, "prompt_tokens") > 0 else 0,
        )

    for row in rows:
        encounter += 1
        if not isinstance(row, Mapping) or row.get("kind") != "llm":
            continue
        if (
            row.get("rejected_auth")
            or row.get("rejected_stream")
            or row.get("deadline_before_forward")
        ):
            continue
        llm_rows += 1
        route, model = _scope(row)
        seq = row.get("cache_chain_seq")
        if isinstance(seq, bool) or not isinstance(seq, int):
            unsequenced.append((route, model, encounter, row))
            continue
        bucket = groups.setdefault((route, model), {})
        current = bucket.get(seq)
        if current is None or _rank(row) > _rank(current):
            bucket[seq] = row

    logical: list[tuple[str, str, int | None, int, Mapping[str, Any]]] = []
    for (route, model), bucket in groups.items():
        seqs = sorted(bucket)
        if seqs != list(range(seqs[0], seqs[-1] + 1)):
            reasons.append(f"seq gaps in scope {route or '?'}x{model or '?'}")
        # Encounter order within a group is unrecoverable after dedupe;
        # ts/seq ordering below is authoritative, encounter only breaks
        # remaining ties in file order.
        for seq in seqs:
            logical.append((route, model, seq, seq, bucket[seq]))
    for route, model, order, row in unsequenced:
        logical.append((route, model, None, order, row))

    def _order_key(item: tuple[str, str, int | None, int, Mapping[str, Any]]):
        route, _model, seq, tie, row = item
        ts = row.get("ts")
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            return (1, 0.0, seq if seq is not None else 1 << 62, route, tie)
        return (0, float(ts), seq if seq is not None else 1 << 62, route, tie)

    logical.sort(key=_order_key)

    seen_by_model: dict[str, set[tuple[int, bytes]]] = {}
    prompt_total = completion_total = actual_cached_total = 0
    actual_usd = 0.0
    sim_prompt = sim_completion = 0
    matched_total = 0.0
    scored = skipped_no_usage = missing_chain = 0
    block_mismatch = zero_prompt = unanswered = 0
    chained_scored_any = False

    for _route, model, _seq, _tie, row in logical:
        prompt_tokens = _int_field(row, "prompt_tokens")
        completion = _int_field(row, "completion_tokens")
        prompt_total += prompt_tokens
        completion_total += completion
        actual_cached_total += _int_field(row, "cached_tokens")
        actual_usd += _float_field(row, "cost_usd")
        if row.get("upstream_unanswered"):
            unanswered += 1
        row_block = _nonnegative_int(row.get("cache_chain_block_tokens"))
        if row_block is not None and row_block != params.block_tokens:
            block_mismatch += 1
            continue
        chain = _parse_chain(row.get("cache_chain"))
        total_bench = _nonnegative_int(row.get("cache_chain_bench_tokens"))
        if chain is None or not total_bench:
            missing_chain += 1
            continue
        if prompt_tokens <= 0:
            if _is_retry_pending(row):
                skipped_no_usage += 1
            else:
                zero_prompt += 1
            continue
        chained_scored_any = True
        seen = seen_by_model.setdefault(model, set())
        matched_bench = _longest_match(chain, seen, params, total_bench)
        matched_total += _provider_matched(
            matched_bench, total_bench, prompt_tokens, params
        )
        for position, digest in enumerate(chain, start=1):
            seen.add((position, digest))
        sim_prompt += prompt_tokens
        sim_completion += completion
        scored += 1

    if unsequenced:
        reasons.append("rows without cache_chain_seq")
    if missing_chain:
        reasons.append(f"{missing_chain} llm rows without a usable cache chain")
    if block_mismatch:
        reasons.append(
            f"block_mismatch: {block_mismatch} chained rows cut with "
            f"block_tokens != {params.block_tokens} (resolved snapshot)"
        )
    if zero_prompt:
        reasons.append(
            f"zero_prompt_chained_row: {zero_prompt} final chained rows "
            "with prompt_tokens=0"
        )
    if unanswered:
        reasons.append(f"{unanswered} unanswered llm calls (sent, no usage)")
    if llm_rows == 0:
        reasons.append("no llm rows")
    complete = not reasons
    simulated = None
    if (
        chained_scored_any
        and not missing_chain
        and not block_mismatch
        and not zero_prompt
        and not unsequenced
    ):
        simulated = _cost_usd(sim_prompt, matched_total, sim_completion, rates)
    return {
        "complete": complete,
        "reason": "; ".join(reasons) if reasons else None,
        "simulated_usd": simulated,
        "no_cache_usd": _cost_usd(prompt_total, 0.0, completion_total, rates)
        if logical
        else None,
        "actual_usd": actual_usd if logical else None,
        "prompt_tokens": prompt_total,
        "completion_tokens": completion_total,
        "actual_cached_tokens": actual_cached_total,
        "sim_matched_tokens": matched_total,
        "calls_logical": len(logical),
        "calls_scored": scored,
        "calls_skipped_no_usage": skipped_no_usage,
        "calls_missing_chain": missing_chain,
        "calls_block_mismatch": block_mismatch,
        "calls_zero_prompt_chained": zero_prompt,
        "calls_unanswered": unanswered,
    }
