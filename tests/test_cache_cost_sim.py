"""Prefix-cache simulation: token-block chains, empty-cache scope, offset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.cache_cost_sim import (  # noqa: E402
    TOKEN_RE,
    CacheParams,
    Rates,
    canonical_text_agent,
    canonical_wire_bytes,
    canonical_wire_for_raw,
    chain_hashes_from_tokens,
    compute_wire_chain,
    resolve_cache_params,
    simulate_agent_leg,
    simulate_memory_chains,
)

RATES = Rates(
    input_per_million=100.0,
    cached_input_per_million=10.0,
    output_per_million=1000.0,
    source="config",
    assumed=True,
)


def _params(**kw):
    base = {"block_tokens": 8, "min_prefix_tokens": 8, "report_offset_tokens": 0}
    base.update(kw)
    return CacheParams(source="config", assumed=True, **base)


def _rec(content, prompt_tokens, *, task="P1", system="sys", **extra):
    record = {
        "task_id": task,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 10,
            "cached_tokens": 0,
        },
        "cost_usd": 0.0,
    }
    record.update(extra)
    return record


def _bench_total(record, tools=None):
    return len(TOKEN_RE.findall(canonical_text_agent(record, tools)))


def _common_prefix_tokens(a, b):
    ta = TOKEN_RE.findall(canonical_text_agent(a))
    tb = TOKEN_RE.findall(canonical_text_agent(b))
    n = 0
    for x, y in zip(ta, tb):
        if x != y:
            break
        n += 1
    return n


def test_empty_cache_first_call_matches_nothing():
    record = _rec("alpha beta gamma delta epsilon zeta", 100)
    result = simulate_agent_leg([record], params=_params(), rates=RATES)
    assert result["sim_matched_tokens"] == 0
    assert result["simulated_usd"] == pytest.approx(result["no_cache_usd"])


def test_identical_second_call_matches_in_full_blocks():
    first = _rec("alpha beta gamma delta epsilon zeta eta theta", 0)
    total = _bench_total(first)
    first["usage"]["prompt_tokens"] = total
    second = _rec("alpha beta gamma delta epsilon zeta eta theta", total)
    result = simulate_agent_leg([first, second], params=_params(), rates=RATES)
    # Whole chain matches; bench->provider is 1:1 here, capped at total.
    assert result["sim_matched_tokens"] == pytest.approx(total)
    expected = total * 100.0 / 1e6 + total * 10.0 / 1e6 + 20 * 1000.0 / 1e6
    assert result["simulated_usd"] == pytest.approx(expected)


def test_report_offset_subtracted_from_provider_match():
    params = _params(report_offset_tokens=12)
    first = _rec("one two three four five six seven eight nine ten", 0)
    total = _bench_total(first)
    first["usage"]["prompt_tokens"] = total
    second = _rec("one two three four five six seven eight nine ten", total)
    result = simulate_agent_leg([first, second], params=params, rates=RATES)
    assert result["sim_matched_tokens"] == pytest.approx(total - 12)


def test_match_smaller_than_offset_floors_to_zero():
    params = _params(report_offset_tokens=10**9)
    first = _rec("alpha beta gamma delta epsilon zeta", 50)
    second = _rec("alpha beta gamma delta epsilon zeta", 50)
    result = simulate_agent_leg([first, second], params=params, rates=RATES)
    assert result["sim_matched_tokens"] == 0


def test_divergence_counts_only_whole_blocks_before_it():
    params = _params(block_tokens=4, min_prefix_tokens=4)
    first = _rec("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10", 0)
    total = _bench_total(first)
    first["usage"]["prompt_tokens"] = total
    second = _rec("w1 w2 w3 w4 w5 w6 w7 w8 CHANGED w10", total)
    common = _common_prefix_tokens(first, second)
    expected_bench = (common // 4) * 4
    assert 0 < expected_bench < total
    result = simulate_agent_leg([first, second], params=params, rates=RATES)
    assert result["sim_matched_tokens"] == pytest.approx(expected_bench)


def test_prefix_below_minimum_counts_zero():
    params = _params(block_tokens=8, min_prefix_tokens=24)
    first = _rec("completely different words here now", 0)
    total = _bench_total(first)
    first["usage"]["prompt_tokens"] = total
    second = _rec("unrelated content entirely else", total)
    common = _common_prefix_tokens(first, second)  # only the system part
    # Two whole shared blocks (16 tokens) but below the 24 minimum.
    assert (common // 8) * 8 == 16
    result = simulate_agent_leg([first, second], params=params, rates=RATES)
    assert result["sim_matched_tokens"] == 0


def test_tool_call_ids_and_cache_key_do_not_change_canonical_form():
    base_messages = [
        {"role": "system", "content": "sys"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call-1", "function": {"name": "f", "arguments": "{}"}}
            ],
        },
        {"role": "user", "content": "next please"},
    ]
    first = {
        "task_id": "P1",
        "messages": base_messages,
        "prompt_cache_key": "key-a",
        "usage": {"prompt_tokens": 100, "completion_tokens": 1, "cached_tokens": 0},
        "cost_usd": 0.0,
    }
    import copy

    second = copy.deepcopy(first)
    second["messages"][1]["tool_calls"][0]["id"] = "call-99"
    second["messages"][2]["tool_call_id"] = "call-99"
    second["prompt_cache_key"] = "key-b"
    assert canonical_text_agent(first) == canonical_text_agent(second)
    # Tools are inserted after the first system message, not at the head
    # when a system message exists.
    tools = [{"type": "function", "function": {"name": "f"}}]
    with_tools = canonical_text_agent(first, {"P1": tools})
    plain = canonical_text_agent(first, {})
    assert with_tools.index('"tools"') > with_tools.index('"system"')
    assert len(with_tools) > len(plain)
    result = simulate_agent_leg([first, second], params=_params(), rates=RATES)
    assert result["sim_matched_tokens"] > 0


def test_call_without_usage_neither_scores_nor_inserts():
    # Strict form: A (usage) plants prefix P; B (no usage) carries
    # P + a unique suffix but must NOT insert it; C (usage) repeats
    # B exactly and may match only the part A planted (P), whole
    # blocks only -- never B's suffix.
    params = _params(block_tokens=4, min_prefix_tokens=4)
    prefix = "alpha beta gamma delta epsilon zeta"
    suffix = "omega unique suffix tokens here extra"
    a = _rec(prefix, 0)
    a["usage"]["prompt_tokens"] = _bench_total(a)
    b = _rec(f"{prefix} {suffix}", 0)
    b["usage"] = {}
    c = _rec(f"{prefix} {suffix}", 0)
    c["usage"]["prompt_tokens"] = _bench_total(c)
    common = _common_prefix_tokens(a, c)
    expected_bench = (common // 4) * 4
    assert 0 < expected_bench < _bench_total(c)
    result = simulate_agent_leg([a, b, c], params=params, rates=RATES)
    assert result["calls_skipped_no_usage"] == 1
    assert result["calls_scored"] == 2
    # Provider tokens are 1:1 with bench tokens here (prompt = bench).
    assert result["sim_matched_tokens"] == pytest.approx(expected_bench)


def test_model_change_resets_scope():
    content = "alpha beta gamma delta epsilon zeta eta theta"
    a1 = _rec(content, 100, model="model-a")
    b1 = _rec(content, 100, model="model-b")
    a2 = _rec(content, 100, model="model-a")
    result = simulate_agent_leg([a1, b1, a2], params=_params(), rates=RATES)
    # b1 matched nothing (fresh scope); a2 matched a1 fully.
    total = _bench_total(a1)
    assert result["sim_matched_tokens"] == pytest.approx(total * 100 / total)


def test_foreign_prefix_warmup_does_not_match_chained_blocks():
    # Same tail tokens at the same block positions, but a different
    # first block: the chained digests differ everywhere downstream,
    # so nothing of the foreign warmup is credited.
    params = _params(block_tokens=4, min_prefix_tokens=4)
    warm = _rec("aa bb cc dd ee ff gg hh ii jj kk ll mm nn oo pp", 0, system="warm")
    total = _bench_total(warm)
    warm["usage"]["prompt_tokens"] = total
    other = _rec(
        "aa bb cc dd ee ff gg hh ii jj kk ll mm nn oo pp", total, system="cold"
    )
    result = simulate_agent_leg([warm, other], params=params, rates=RATES)
    # Only the first (structural, pre-divergence) block is credited;
    # the identical tail earns nothing downstream of the divergence.
    assert result["sim_matched_tokens"] == pytest.approx(4)
    assert result["sim_matched_tokens"] < total // 2


def test_params_resolve_from_config_not_hardcode():
    manifest = {"provider_settings": {"model": "muse-ember-1.1"}}
    config = {
        "prompt_cache": {
            "block_tokens": 64,
            "min_prefix_tokens": 192,
            "report_offset_tokens": 7,
        }
    }
    resolved = resolve_cache_params(manifest, config)
    assert (resolved.block_tokens, resolved.min_prefix_tokens) == (64, 192)
    assert resolved.report_offset_tokens == 7
    assert resolved.assumed is True
    assert resolved.version_string() == "cache-sim-v1-b64-m192-o7-bench"
    # A different provider config yields different parameters.
    other = resolve_cache_params(
        manifest,
        {"prompt_cache": {"block_tokens": 16, "min_prefix_tokens": 16}},
    )
    assert other.block_tokens == 16


def test_chain_hashes_are_position_sensitive():
    tokens_a = TOKEN_RE.findall("alpha beta gamma delta")
    tokens_b = TOKEN_RE.findall("omega beta gamma delta")
    chain_a, total_a = chain_hashes_from_tokens(tokens_a, 2)
    chain_b, _ = chain_hashes_from_tokens(tokens_b, 2)
    assert total_a == 4 and len(chain_a) == 2
    assert chain_a[0] != chain_b[0]
    # Identical second block tokens still hash differently downstream
    # of a different prefix (chaining).
    assert chain_a[1] != chain_b[1]


def test_wire_canonicalization_ignores_sampling_and_cache_key():
    base = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "hello there friend"}],
    }
    dressed = {
        **base,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 50,
        "max_completion_tokens": 60,
        "stream": False,
        "reasoning_effort": "high",
        "reasoning": {"effort": "high"},
        "prompt_cache_key": "memroi-gw-x-mem0",
    }
    assert canonical_wire_bytes(base) == canonical_wire_bytes(dressed)
    raw, mode = canonical_wire_for_raw(b"not json at all")
    assert (raw, mode) == (b"not json at all", "raw_passthrough")


def _ledger_row(seq, body, prompt_tokens, completion=5, **extra):
    computed = compute_wire_chain(
        raw=json.dumps(body).encode(),
        request_body=body,
        is_json_object=True,
        block_tokens=8,
    )
    row = {
        "kind": "llm",
        "route": "mem0",
        "model": "muse-ember-1.1",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion,
        "cached_tokens": 0,
        "cost_usd": 0.0,
        "upstream_status": 200,
        "cache_chain_seq": seq,
        **computed,
    }
    row.update(extra)
    return row


def test_memory_simulation_matches_second_identical_chain():
    body = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "extract this memory please"}],
    }
    probe = compute_wire_chain(
        raw=b"", request_body=body, is_json_object=True, block_tokens=8
    )
    total = probe["cache_chain_bench_tokens"]
    rows = [_ledger_row(1, body, total), _ledger_row(2, body, total)]
    result = simulate_memory_chains(rows, params=_params(), rates=RATES)
    assert result["complete"] is True
    assert result["sim_matched_tokens"] == pytest.approx(total)
    assert result["calls_logical"] == 2


def test_memory_simulation_applies_offset():
    body = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "extract this memory please"}],
    }
    total = compute_wire_chain(
        raw=b"", request_body=body, is_json_object=True, block_tokens=8
    )["cache_chain_bench_tokens"]
    rows = [_ledger_row(1, body, total), _ledger_row(2, body, total)]
    result = simulate_memory_chains(
        rows, params=_params(report_offset_tokens=12), rates=RATES
    )
    assert result["sim_matched_tokens"] == pytest.approx(max(0.0, total - 12))


def test_memory_rows_without_chains_are_incomplete():
    rows = [
        {
            "kind": "llm",
            "route": "mem0",
            "model": "muse-ember-1.1",
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "cached_tokens": 0,
            "cost_usd": 0.001,
            "upstream_status": 200,
        },
        {"kind": "embedding", "prompt_tokens": 50, "cost_usd": 0.0},
    ]
    result = simulate_memory_chains(rows, params=_params(), rates=RATES)
    assert result["complete"] is False
    assert result["simulated_usd"] is None
    assert result["calls_missing_chain"] == 1
    assert result["actual_usd"] == pytest.approx(0.001)
    assert result["no_cache_usd"] > 0


def test_memory_pending_retry_rows_fold_into_one_logical_call():
    body = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "extract this memory please"}],
    }
    total = compute_wire_chain(
        raw=b"", request_body=body, is_json_object=True, block_tokens=8
    )["cache_chain_bench_tokens"]
    pending = _ledger_row(1, body, 0)
    pending.update(
        {"upstream_status": 429, "rate_limited_retry": True, "prompt_tokens": 0}
    )
    final = _ledger_row(1, body, total)
    result = simulate_memory_chains([pending, final], params=_params(), rates=RATES)
    assert result["calls_logical"] == 1
    assert result["calls_scored"] == 1


def test_wire_tool_call_ids_do_not_cut_chain():
    def body(call_id, tc_id):
        return {
            "model": "muse-ember-1.1",
            "messages": [
                {"role": "system", "content": "sys"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": tc_id, "content": "result"},
                {"role": "user", "content": "continue please now"},
            ],
        }

    first = compute_wire_chain(
        raw=b"",
        request_body=body("call-1", "call-1"),
        is_json_object=True,
        block_tokens=8,
    )
    second = compute_wire_chain(
        raw=b"",
        request_body=body("call-99", "call-99"),
        is_json_object=True,
        block_tokens=8,
    )
    assert first["cache_chain"] == second["cache_chain"]
    assert first["cache_chain_bench_tokens"] == second["cache_chain_bench_tokens"]


def test_memory_block_mismatch_is_incomplete_not_silent():
    body = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "extract this memory please"}],
    }
    total = compute_wire_chain(
        raw=b"", request_body=body, is_json_object=True, block_tokens=8
    )["cache_chain_bench_tokens"]
    # Server-style proxy cut the chain at 128 while the bundle
    # snapshot (params here) declares 8: detected, never mispriced.
    rows = [
        _ledger_row(1, body, total, cache_chain_block_tokens=128),
        _ledger_row(2, body, total, cache_chain_block_tokens=128),
    ]
    result = simulate_memory_chains(rows, params=_params(), rates=RATES)
    assert result["complete"] is False
    assert "block_mismatch" in result["reason"]
    assert result["calls_block_mismatch"] == 2
    assert result["simulated_usd"] is None


def test_memory_zero_prompt_chained_final_row_is_incomplete():
    body = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "extract this memory please"}],
    }
    rows = [_ledger_row(1, body, 0)]
    result = simulate_memory_chains(rows, params=_params(), rates=RATES)
    assert result["complete"] is False
    assert "zero_prompt_chained_row" in result["reason"]
    assert result["calls_zero_prompt_chained"] == 1
    assert result["simulated_usd"] is None


def test_memory_offset_floor_below_offset_matches_zero():
    body = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "extract this memory please"}],
    }
    # Provider prompt (10) is far below the bench total, so the
    # proportional match (~10) is under the 12-token reporting offset
    # and floors to zero -- on the memory leg too.
    rows = [_ledger_row(1, body, 10), _ledger_row(2, body, 10)]
    result = simulate_memory_chains(
        rows, params=_params(report_offset_tokens=12), rates=RATES
    )
    assert result["complete"] is True
    assert result["sim_matched_tokens"] == 0


def test_memory_multi_file_arm_scope_orders_by_ts():
    body = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "extract this memory please"}],
    }
    bench = compute_wire_chain(
        raw=b"", request_body=body, is_json_object=True, block_tokens=8
    )["cache_chain_bench_tokens"]

    # Two shard files (own seq counters starting at 1), interleaved
    # by ts, identical bodies: one arm-level cache, so rows 2..4 all
    # match in full -- per-file scopes would credit only two rows.
    def shard_row(route, seq, ts):
        row = _ledger_row(seq, body, bench, route=route)
        row["ts"] = ts
        return row

    rows = [
        shard_row("reme-s0", 1, 1.0),
        shard_row("reme-s1", 1, 2.0),
        shard_row("reme-s0", 2, 3.0),
        shard_row("reme-s1", 2, 4.0),
    ]
    result = simulate_memory_chains(rows, params=_params(), rates=RATES)
    assert result["complete"] is True
    assert result["calls_logical"] == 4
    assert result["sim_matched_tokens"] == pytest.approx(3 * bench)


CYCLE1_ROOTS = [
    Path("/home/stanislav/Проекты/memroi-runs") / f"session-actions-all-{name}-cycle1"
    for name in (
        "baselines",
        "ledgermind",
        "mem0",
        "reme",
        "hindsight",
        "cognee",
        "memobase",
        "letta",
        "claude-mem",
    )
]


@pytest.mark.skipif(
    not all((root / "x").parent.is_dir() for root in CYCLE1_ROOTS),
    reason="cycle1 bundles not present on this machine",
)
def test_cycle1_replay_matches_fixture():
    from tools.cache_cost_replay import replay_paths

    fixture = json.loads(
        (ROOT / "tests" / "fixtures" / "cache_sim_cycle1_expected.json").read_text(
            encoding="utf-8"
        )
    )
    expected = {row["arm"]: row for row in fixture}
    rows = {row["arm"]: row for row in replay_paths(CYCLE1_ROOTS)}
    assert (
        set(rows)
        == set(expected)
        == {
            "no_memory",
            "raw_history",
            "sqlite_fts5",
            "ledgermind",
            "mem0_oss",
            "reme",
            "hindsight",
            "cognee",
            "memobase",
            "letta",
            "claude_mem",
        }
    )
    for arm, row in rows.items():
        want = expected[arm]
        assert row["calls_scored"] == want["calls_scored"], arm
        assert row["calls_skipped_no_usage"] == want["calls_skipped_no_usage"], arm
        assert row["prompt_tokens"] == want["prompt_tokens"], arm
        assert row["completion_tokens"] == want["completion_tokens"], arm
        assert row["actual_cached_tokens"] == want["actual_cached_tokens"], arm
        assert abs(row["no_cache_usd"] - want["no_cache_usd"]) <= 1e-6, arm
        assert abs(row["actual_usd"] - want["actual_usd"]) <= 1e-6, arm
        assert abs(row["simulated_usd"] - want["simulated_usd"]) <= 1e-6, arm
        assert abs(row["sim_matched_tokens"] - want["sim_matched_tokens"]) <= 1, arm
