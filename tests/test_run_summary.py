"""Cross-arm run summary: accuracy, cost, cost per correct answer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.run_summary import render_table, summarize_run  # noqa: E402
from tools import summarize_run as cli  # noqa: E402


def _metrics(arm, passed, correct, cost, status="not_applicable", **extra):
    statuses = {
        f"P{i}": {"a": "correct" if i < correct else "incorrect", "b": "incorrect"}
        for i in range(4)
    }
    payload = {
        "arm": arm,
        "probes_total": 4,
        "probes_passed": passed,
        "fields_correct": correct,
        "field_statuses": statuses,
        "costs": {"cost_usd": cost, "memory_cost_status": status},
        "tokens": {"agent": 1000},
        "memory_injection_tokens": 50,
        "provider_calls": 10,
    }
    payload.update(extra)
    return payload


def _write(run_dir: Path, *rows) -> Path:
    for row in rows:
        target = run_dir / row["arm"]
        target.mkdir(parents=True)
        (target / "metrics.json").write_text(json.dumps(row), encoding="utf-8")
    return run_dir


def test_summary_compares_cost_and_accuracy_with_raw_history(tmp_path):
    run_dir = _write(
        tmp_path / "run",
        _metrics("raw_history", 2, 3, 2.0),
        _metrics("sqlite_fts5", 1, 2, 0.5),
        _metrics("mem0_oss", 2, 3, 0.4, status="unmetered_calls_capped"),
    )
    summary = summarize_run(run_dir)
    rows = {row["arm"]: row for row in summary["arms"]}
    raw, fts, mem0 = rows["raw_history"], rows["sqlite_fts5"], rows["mem0_oss"]
    assert raw["fields_total"] == 8 and raw["field_accuracy"] == 0.375
    assert raw["cost_per_passed_probe_usd"] == 1.0
    assert fts["vs_raw_history"] == {
        "field_accuracy_delta": -0.125,
        "probes_passed_delta": -1,
        "cost_ratio": 0.25,
        # No calls.jsonl in these synthetic bundles: no simulated total.
        "simulated_cost_ratio": None,
        "comparable": True,
    }
    # mem0's extraction calls are not priced: cheaper-looking, not comparable.
    assert mem0["cost_complete"] is False
    assert mem0["vs_raw_history"]["comparable"] is False
    table = render_table(summary)
    assert "0.20*" in table and "lower bound" in table


def test_roi_counts_agent_cost_only(tmp_path):
    judged = _metrics("raw_history", 2, 4, 2.0)
    judged["costs"] = {
        "cost_usd": 2.0,
        "cost_agent_usd": 1.0,
        "cost_judge_usd": 1.0,
        "memory_cost_status": "not_applicable",
    }
    arm = _metrics("sqlite_fts5", 1, 2, 0.9)
    arm["costs"] = {
        "cost_usd": 0.9,
        "cost_agent_usd": 0.3,
        "cost_judge_usd": 0.6,
        "memory_cost_status": "not_applicable",
    }
    summary = summarize_run(_write(tmp_path / "run", judged, arm))
    rows = {row["arm"]: row for row in summary["arms"]}
    # $/probe and $/field use the agent share only (1.0 / 0.3), never
    # the guard total that also settles the judge.
    assert rows["raw_history"]["cost_per_passed_probe_usd"] == 0.5
    assert rows["raw_history"]["cost_per_correct_field_usd"] == 0.25
    assert rows["sqlite_fts5"]["cost_per_passed_probe_usd"] == 0.3
    assert rows["sqlite_fts5"]["cost_per_correct_field_usd"] == 0.15
    assert rows["sqlite_fts5"]["cost_agent_usd"] == 0.3
    assert rows["sqlite_fts5"]["cost_judge_usd"] == 0.6
    assert rows["sqlite_fts5"]["vs_raw_history"]["cost_ratio"] == 0.3


def test_roi_legacy_metrics_without_agent_split(tmp_path):
    # Pre-split bundles: agent share falls back to total minus judge.
    legacy = _metrics("no_memory", 1, 2, 1.0, judge={"cost_usd": 0.25})
    row = summarize_run(_write(tmp_path / "run", legacy))["arms"][0]
    assert row["cost_agent_usd"] == 0.75
    assert row["cost_judge_usd"] == 0.25
    assert row["cost_per_passed_probe_usd"] == 0.75
    assert row["cost_per_correct_field_usd"] == 0.375


def test_zero_passes_has_no_cost_per_answer(tmp_path):
    run_dir = _write(tmp_path / "run", _metrics("no_memory", 0, 0, 1.0))
    row = summarize_run(run_dir)["arms"][0]
    assert row["cost_per_passed_probe_usd"] is None
    assert row["cost_per_correct_field_usd"] is None
    assert "vs_raw_history" not in row


def test_incomplete_ledgermind_metering_is_flagged(tmp_path):
    run_dir = _write(
        tmp_path / "run",
        _metrics(
            "ledgermind",
            1,
            1,
            1.0,
            status="metered_gateway_jev_telemetry",
            memory_extraction={"metering_complete": False},
        ),
    )
    assert summarize_run(run_dir)["arms"][0]["cost_complete"] is False


def test_incomplete_metered_proxy_metering_is_flagged(tmp_path):
    run_dir = _write(
        tmp_path / "run",
        _metrics("raw_history", 2, 3, 2.0),
        _metrics(
            "reme",
            1,
            1,
            1.0,
            status="metered_proxy",
            memory_extraction={"metering_complete": False},
        ),
    )
    summary = summarize_run(run_dir)
    rows = {row["arm"]: row for row in summary["arms"]}
    reme = rows["reme"]
    assert reme["memory_cost_status"] == "metered_proxy_incomplete"
    assert reme["cost_complete"] is False
    assert reme["vs_raw_history"]["comparable"] is False
    table = render_table(summary)
    assert "0.50*" in table and "lower bound" in table


def test_complete_langmem_metering_is_comparable(tmp_path):
    run_dir = _write(
        tmp_path / "run",
        _metrics("raw_history", 2, 3, 2.0),
        _metrics(
            "langmem",
            1,
            2,
            0.4,
            status="metered_generation_gate",
            memory_extraction={"metering_complete": True},
        ),
    )
    summary = summarize_run(run_dir)
    rows = {row["arm"]: row for row in summary["arms"]}
    langmem = rows["langmem"]
    assert langmem["memory_cost_status"] == "metered_generation_gate"
    assert langmem["cost_complete"] is True
    assert langmem["vs_raw_history"]["comparable"] is True
    assert langmem["vs_raw_history"]["cost_ratio"] == 0.2


def test_incomplete_langmem_metering_is_a_lower_bound(tmp_path):
    run_dir = _write(
        tmp_path / "run",
        _metrics("raw_history", 2, 3, 2.0),
        _metrics(
            "langmem",
            1,
            2,
            0.4,
            status="metered_generation_gate",
            memory_extraction={"metering_complete": False},
        ),
    )
    summary = summarize_run(run_dir)
    rows = {row["arm"]: row for row in summary["arms"]}
    langmem = rows["langmem"]
    assert langmem["memory_cost_status"] == "metered_generation_gate_incomplete"
    assert langmem["cost_complete"] is False
    assert langmem["vs_raw_history"]["comparable"] is False
    table = render_table(summary)
    assert "0.20*" in table and "lower bound" in table


def test_missing_metering_complete_is_flagged_fail_closed(tmp_path):
    for index, status in enumerate(
        ("metered_proxy", "metered_gateway_jev_telemetry", "metered_generation_gate")
    ):
        run_dir = _write(
            tmp_path / f"run{index}",
            _metrics("ledgermind", 1, 1, 1.0, status=status),
        )
        row = summarize_run(run_dir)["arms"][0]
        assert row["memory_cost_status"] == f"{status}_incomplete"
        assert row["cost_complete"] is False


def test_cli_writes_summary_json(tmp_path, capsys):
    run_dir = _write(tmp_path / "run", _metrics("raw_history", 1, 1, 1.0))
    assert cli.main([str(run_dir)]) == 0
    written = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert written["reference_arm"] == "raw_history"
    assert "raw_history" in capsys.readouterr().out


def _memory_stats(calls, prompt, cached, *, prefix="extraction"):
    return {
        f"{prefix}_calls": calls,
        f"{prefix}_prompt_tokens": prompt,
        f"{prefix}_cached_tokens": cached,
        "metering_complete": True,
    }


def test_warm_provider_cache_on_memory_calls_is_marked(tmp_path):
    # v5 mem0 rerun: 77 calls, 794435 prompt tokens, 776164 cached.
    warm = _metrics(
        "mem0_oss",
        2,
        3,
        0.4,
        status="metered_generation_gate",
        memory_extraction=_memory_stats(77, 794435, 776164),
    )
    # v5 ReMe: 974 calls, ~1500 uncached tokens per call.
    cold = _metrics(
        "reme",
        2,
        3,
        0.5,
        status="metered_proxy",
        memory_extraction=_memory_stats(974, 3963702, 2491952),
    )
    run_dir = _write(tmp_path / "run", _metrics("raw_history", 2, 3, 2.0), warm, cold)
    summary = summarize_run(run_dir)
    rows = {row["arm"]: row for row in summary["arms"]}
    assert rows["mem0_oss"]["memory_cache_warm"] is True
    assert rows["mem0_oss"]["memory_cache"]["uncached_tokens_per_call"] == 237.3
    assert rows["mem0_oss"]["cost_complete"] is True
    assert rows["mem0_oss"]["vs_raw_history"]["comparable"] is False
    assert rows["reme"]["memory_cache_warm"] is False
    assert rows["reme"]["vs_raw_history"]["comparable"] is True
    assert rows["raw_history"]["memory_cache"] is None
    table = render_table(summary)
    assert "0.4000w" in table and "warm provider cache" in table


def test_ledgermind_cache_check_reads_core_gateway_money_calls():
    from harness.run_summary import memory_cache_check, memory_cache_warning

    stats = _memory_stats(5934, 4032323, 0)
    stats.update(_memory_stats(879, 2860975, 2023324, prefix="core_gateway"))
    metrics = _metrics("ledgermind", 1, 1, 1.0, memory_extraction=stats)
    check = memory_cache_check(metrics)
    assert check["source"] == "ledgermind core gateway"
    assert check["calls"] == 879 and check["warm"] is False
    assert memory_cache_warning(metrics) is None


def test_cache_check_claims_nothing_without_cached_counts():
    from harness.run_summary import memory_cache_check

    no_cached = {"extraction_calls": 10, "extraction_prompt_tokens": 1000}
    assert memory_cache_check(_metrics("claude_mem", 1, 1, 1.0)) is None
    assert (
        memory_cache_check(
            _metrics("claude_mem", 1, 1, 1.0, memory_extraction=no_cached)
        )
        is None
    )


def test_cache_check_rejects_invalid_counters_without_raising(tmp_path):
    from harness.run_summary import memory_cache_check

    base = _memory_stats(77, 794435, 776164)
    bad_variants = [
        {**base, "extraction_cached_tokens": "776164"},
        {**base, "extraction_calls": "77"},
        {**base, "extraction_prompt_tokens": 794435.0},
        {**base, "extraction_cached_tokens": True},
        {**base, "extraction_calls": False},
        {**base, "extraction_cached_tokens": -1},
        {**base, "extraction_prompt_tokens": -5},
        {**base, "extraction_cached_tokens": None},
    ]
    for stats in bad_variants:
        metrics = _metrics("mem0_oss", 1, 1, 1.0, memory_extraction=stats)
        assert memory_cache_check(metrics) is None, stats
    # A hand-edited bundle with a string counter must not crash the summary.
    run_dir = _write(
        tmp_path / "run",
        _metrics("raw_history", 1, 1, 2.0),
        _metrics("mem0_oss", 1, 1, 1.0, memory_extraction=bad_variants[0]),
    )
    rows = {row["arm"]: row for row in summarize_run(run_dir)["arms"]}
    assert rows["mem0_oss"]["memory_cache"] is None
    assert rows["mem0_oss"]["memory_cache_warm"] is False


def test_cache_check_clamps_cached_above_prompt():
    from harness.run_summary import memory_cache_check

    metrics = _metrics(
        "mem0_oss", 1, 1, 1.0, memory_extraction=_memory_stats(10, 1000, 1500)
    )
    check = memory_cache_check(metrics)
    assert check["cached_tokens"] == 1000
    assert check["cached_share"] == 1.0
    assert check["warm"] is True


def test_non_ledgermind_arm_ignores_core_gateway_counters():
    from harness.run_summary import memory_cache_check

    # Warm-looking core_gateway counters alone claim nothing for other arms.
    only_core = _memory_stats(77, 794435, 776164, prefix="core_gateway")
    metrics = _metrics("reme", 1, 1, 1.0, memory_extraction=only_core)
    assert memory_cache_check(metrics) is None
    # With both, the extraction counters (cold ReMe v5) are the ones read.
    both = _memory_stats(974, 3963702, 2491952)
    both.update(only_core)
    check = memory_cache_check(_metrics("reme", 1, 1, 1.0, memory_extraction=both))
    assert check["source"] == "memory extraction"
    assert check["calls"] == 974 and check["warm"] is False


def test_warm_requires_at_least_half_cached():
    from harness.run_summary import memory_cache_check

    def check(calls, prompt, cached):
        return memory_cache_check(
            _metrics(
                "mem0_oss",
                1,
                1,
                1.0,
                memory_extraction=_memory_stats(calls, prompt, cached),
            )
        )

    # Small prompts, nothing cached: <512/call alone is not warm.
    small = check(10, 1000, 0)
    assert small["uncached_tokens_per_call"] == 100.0
    assert small["warm"] is False
    # Just under half cached is not warm even below the token floor.
    assert check(10, 10000, 4999)["warm"] is False
    # Exactly half cached and below the floor is warm.
    assert check(10, 10000, 5000)["warm"] is True
    # The v5 mem0 case (97.7% cached, 237/call) stays warm.
    assert check(77, 794435, 776164)["warm"] is True


def test_broken_probes_are_counted_apart_and_make_the_arm_incomparable(tmp_path):
    from harness.run_summary import broken_probes_warning

    reasons = ["model_finish", "memory_error", "provider_error", "context_overflow"]
    mem0 = _metrics("mem0_oss", 1, 2, 0.4, termination_reasons=reasons)
    raw = _metrics("raw_history", 2, 3, 2.0, termination_reasons=["model_finish"] * 4)
    summary = summarize_run(_write(tmp_path / "run", raw, mem0))
    assert summary["summary_version"] == 4
    rows = {row["arm"]: row for row in summary["arms"]}
    row = rows["mem0_oss"]
    assert row["probes_broken"] == 2
    assert row["probes_broken_by_reason"] == {
        "memory_error": 1,
        "provider_error": 1,
        "budget_exceeded": 0,
    }
    assert row["probes_broken_ids"] == ["P1", "P2"]
    # Broken fails stay in the denominators: 1 of 4 passed, not 1 of 2.
    assert row["probes_total"] == 4 and row["probe_accuracy"] == 0.25
    assert row["comparable"] is False
    assert row["vs_raw_history"]["comparable"] is False
    assert row["vs_raw_history"]["probes_passed_delta"] == -1
    assert rows["raw_history"]["probes_broken"] == 0
    assert rows["raw_history"]["comparable"] is True
    assert rows["raw_history"]["vs_raw_history"]["comparable"] is True
    assert broken_probes_warning(mem0) == (
        "2 probes broken (memory_error: 1, provider_error: 1, budget_exceeded: 0): "
        "the arm is not comparable; rerun the broken families"
    )
    table = render_table(summary)
    assert "1/4b" in table
    assert (
        "b mem0_oss: 2 probes broken (memory_error: 1, provider_error: 1, "
        "budget_exceeded: 0): the arm is not comparable; rerun the broken families"
    ) in table
    assert (
        "* not comparable with raw_history, because of: a broken arm or reference "
        "(broken probes)"
    ) in table


def test_context_overflow_is_a_memory_failure_not_a_broken_probe(tmp_path):
    from harness.run_summary import broken_probes_warning

    overflowed = _metrics(
        "raw_history",
        2,
        3,
        2.0,
        termination_reasons=[
            "context_overflow",
            "context_overflow",
            "model_finish",
            "action_limit",
        ],
    )
    row = summarize_run(_write(tmp_path / "run", overflowed))["arms"][0]
    assert row["probes_broken"] == 0
    assert row["probes_broken_ids"] == []
    assert row["comparable"] is True
    assert broken_probes_warning(overflowed) is None


def test_legacy_metrics_without_termination_reasons_are_unknown_not_broken(tmp_path):
    from harness.run_summary import broken_probes_warning

    legacy = _metrics("sqlite_fts5", 1, 2, 0.5)
    raw = _metrics("raw_history", 2, 3, 2.0)
    summary = summarize_run(_write(tmp_path / "run", raw, legacy))
    rows = {row["arm"]: row for row in summary["arms"]}
    row = rows["sqlite_fts5"]
    assert row["probes_broken"] is None
    assert row["probes_broken_by_reason"] is None
    assert row["probes_broken_ids"] is None
    assert row["comparable"] is True
    assert row["vs_raw_history"]["comparable"] is True
    assert broken_probes_warning(legacy) is None
    # Unknown is marked, so silence never reads as "0 broken".
    table = render_table(summary)
    assert "b sqlite_fts5" not in table
    assert "1/4?" in table
    assert "? broken probes unknown" in table


def test_broken_reference_makes_every_comparison_incomparable(tmp_path):
    raw = _metrics(
        "raw_history",
        2,
        3,
        2.0,
        termination_reasons=[
            "provider_error",
            "model_finish",
            "model_finish",
            "model_finish",
        ],
    )
    fts = _metrics("sqlite_fts5", 1, 2, 0.5, termination_reasons=["model_finish"] * 4)
    summary = summarize_run(_write(tmp_path / "run", raw, fts))
    rows = {row["arm"]: row for row in summary["arms"]}
    # The clean arm is comparable on its own row, not against a broken reference.
    assert rows["sqlite_fts5"]["comparable"] is True
    assert rows["sqlite_fts5"]["vs_raw_history"]["comparable"] is False
    assert rows["sqlite_fts5"]["vs_raw_history"]["cost_ratio"] == 0.25
    # The broken reference is not comparable with itself either.
    assert rows["raw_history"]["comparable"] is False
    assert rows["raw_history"]["vs_raw_history"]["comparable"] is False
    assert "*" in render_table(summary)


def test_broken_ids_pair_with_reasons_in_the_metrics_builder_order(tmp_path):
    from harness import session_action_baselines as sab
    from harness.run_summary import broken_probe_check

    def trace(probe_id, reason):
        return {
            "probe_id": probe_id,
            "termination_reason": reason,
            "action_count": 0,
            "invalid_action_count": 0,
            "repeat_count": 0,
            "steps": [],
            "memory_injection_tokens": 0,
            "memory_injected_item_count": 0,
            "memory_injection_omitted_count": 0,
            "context_overflow_count": 0,
            "evaluation": {
                "success": False,
                "correct_field_count": 0,
                "field_statuses": {},
                "manual_review_fields": [],
                "incorrect_fields": [],
                "forbidden_current_fields": [],
            },
        }

    # Not sorted by id: the ids must follow the trace order the builder used.
    traces = [
        trace("P9", "model_finish"),
        trace("P1", "memory_error"),
        trace("P7", "provider_error"),
        trace("P3", "context_overflow"),
    ]
    metrics = sab.aggregate_metrics(arm="mem0_oss", traces=traces, mode="offline")
    assert broken_probe_check(metrics)["ids"] == ["P1", "P7"]
    row = summarize_run(_write(tmp_path / "run", metrics))["arms"][0]
    assert row["probes_broken"] == 2
    assert row["probes_broken_ids"] == ["P1", "P7"]
    assert row["probes_broken_by_reason"] == {
        "memory_error": 1,
        "provider_error": 1,
        "budget_exceeded": 0,
    }


def test_ids_stay_unknown_when_field_statuses_do_not_pair_with_the_reasons():
    from harness.run_summary import broken_probe_check

    metrics = _metrics(
        "langmem",
        1,
        1,
        1.0,
        termination_reasons=[
            "memory_error",
            "model_finish",
            "model_finish",
            "model_finish",
        ],
        field_statuses={"P1": {}, "P2": {}},
    )
    check = broken_probe_check(metrics)
    assert check["probes_broken"] == 1
    assert check["ids"] is None


def _empty_probe_job(probe_id: str) -> dict:
    return {
        "probe_id": probe_id,
        "task": {"id": probe_id},
        "rubric": {"version": 3, "fields": {"a": {}, "b": {}, "c": {}}},
    }


def _done_trace(template: dict, probe_id: str) -> dict:
    """A finished probe: the empty-trace shape with its fields scored."""

    return {
        **template,
        "probe_id": probe_id,
        "task_id": probe_id,
        "status": "model_finish",
        "termination_reason": "model_finish",
        "execution_status": "model_finish",
        "context_overflow_count": 0,
        "evaluation": {
            **template["evaluation"],
            "success": False,
            "completed": True,
            "field_statuses": {"a": "correct", "b": "correct", "c": "incorrect"},
            "correct_field_count": 2,
        },
    }


def test_empty_traces_keep_their_rubric_fields_in_the_denominator(tmp_path):
    from harness import session_action_baselines as sab
    from harness.mem0_oss_backend import MemoryBackendError
    from harness.session_action_providers import ProviderError
    from tools import run_session_baselines as runner

    # The runner's own empty-trace helpers: field_statuses is {}, while
    # field_count still counts the rubric's three fields.
    memory = runner._memory_error_trace(
        _empty_probe_job("P1"), "mem0_oss", MemoryBackendError("ingest failed")
    )
    provider = runner._provider_error_trace(
        _empty_probe_job("P2"), "mem0_oss", ProviderError("HTTP 500")
    )
    overflow = runner._empty_overflow_trace(
        _empty_probe_job("P3"), "mem0_oss", sab.ContextOverflow("context length")
    )
    empty = (memory, provider, overflow)
    assert [t["evaluation"]["field_statuses"] for t in empty] == [{}, {}, {}]
    assert [t["evaluation"]["field_count"] for t in empty] == [3, 3, 3]
    traces = [*empty, _done_trace(overflow, "P4")]
    metrics = sab.aggregate_metrics(arm="mem0_oss", traces=traces, mode="offline")
    assert metrics["fields_total"] == 12
    assert metrics["fields_correct"] == 2
    built = summarize_run(_write(tmp_path / "built", metrics))
    row = built["arms"][0]
    assert row["fields_total"] == 12
    assert row["fields_total_source"] == "metrics"
    assert row["field_accuracy"] == round(2 / 12, 4)
    assert "l fields counted" not in render_table(built)
    # Metrics without fields_total: the count comes from field_statuses, which
    # drops the nine fields of the empty traces. The table says so.
    legacy = {key: value for key, value in metrics.items() if key != "fields_total"}
    legacy_summary = summarize_run(_write(tmp_path / "legacy", legacy))
    legacy_row = legacy_summary["arms"][0]
    assert legacy_row["fields_total"] == 3
    assert legacy_row["fields_total_source"] == "legacy_field_statuses"
    assert legacy_row["field_accuracy"] == round(2 / 3, 4)
    table = render_table(legacy_summary)
    assert "2/3l" in table
    assert "l fields counted from field_statuses" in table


def test_budget_stop_is_a_broken_probe_not_a_memory_failure(tmp_path):
    from harness import session_action_baselines as sab
    from harness.run_summary import broken_probes_warning
    from tools import run_session_baselines as runner

    # The benchmark's own budget guard ends a probe with budget_exceeded.
    stopped = {
        **runner._empty_overflow_trace(
            _empty_probe_job("P1"), "mem0_oss", sab.ContextOverflow("budget")
        ),
        "status": "budget_exceeded",
        "termination_reason": "budget_exceeded",
        "execution_status": "budget_exceeded",
        "context_overflow_count": 0,
    }
    traces = [_done_trace(stopped, "P2"), stopped]
    metrics = sab.aggregate_metrics(arm="mem0_oss", traces=traces, mode="offline")
    summary = summarize_run(_write(tmp_path / "run", metrics))
    row = summary["arms"][0]
    assert row["probes_broken"] == 1
    assert row["probes_broken_by_reason"] == {
        "memory_error": 0,
        "provider_error": 0,
        "budget_exceeded": 1,
    }
    assert row["comparable"] is False
    # The stopped probe keeps its rubric fields in the denominator.
    assert row["fields_total"] == 6
    assert broken_probes_warning(metrics) == (
        "1 probe broken (memory_error: 0, provider_error: 0, budget_exceeded: 1): "
        "the arm is not comparable; rerun the broken families"
    )
    assert (
        "b mem0_oss: 1 probe broken (memory_error: 0, provider_error: 0, "
        "budget_exceeded: 1)"
    ) in render_table(summary)


def _write_ledger(run_dir: Path, rel: str, rows: list[dict]) -> None:
    path = run_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_unanswered_metric_flips_cost_complete(tmp_path):
    # A terminal forwarded status-0 memory-proxy call may have been
    # charged upstream with no usage ledgered: the metric key alone
    # flips the arm to incomplete, whatever metering_complete says.
    mem0 = _metrics(
        "mem0_oss",
        1,
        2,
        0.4,
        status="metered_generation_gate",
        memory_extraction={
            "metering_complete": True,
            "extraction_unanswered_calls": 2,
        },
    )
    raw = _metrics("raw_history", 2, 3, 2.0)
    summary = summarize_run(_write(tmp_path / "run", raw, mem0))
    rows = {row["arm"]: row for row in summary["arms"]}
    row = rows["mem0_oss"]
    assert row["unanswered_proxy_calls"] == 2
    assert row["memory_cost_status"] == "metered_generation_gate_incomplete"
    assert row["cost_complete"] is False
    assert row["comparable"] is False
    assert row["vs_raw_history"]["comparable"] is False
    table = render_table(summary)
    assert "unanswered memory-proxy calls" in table


def test_unanswered_metric_zero_leaves_row_untouched(tmp_path):
    mem0 = _metrics(
        "mem0_oss",
        1,
        2,
        0.4,
        status="metered_generation_gate",
        memory_extraction={
            "metering_complete": True,
            "extraction_unanswered_calls": 0,
        },
    )
    row = summarize_run(_write(tmp_path / "run", mem0))["arms"][0]
    assert row["unanswered_proxy_calls"] == 0
    assert row["memory_cost_status"] == "metered_generation_gate"
    assert row["cost_complete"] is True


def test_unanswered_metric_bad_type_is_ignored(tmp_path):
    # A hand-edited or buggy bundle (string / bool count) claims
    # nothing either way instead of raising or flipping the flag.
    for bad in ("2", True, -1, 1.5):
        mem0 = _metrics(
            "mem0_oss",
            1,
            2,
            0.4,
            status="metered_generation_gate",
            memory_extraction={
                "metering_complete": True,
                "extraction_unanswered_calls": bad,
            },
        )
        row = summarize_run(_write(tmp_path / f"run-{type(bad).__name__}-{bad}", mem0))[
            "arms"
        ][0]
        assert row["unanswered_proxy_calls"] is None
        assert row["cost_complete"] is True


def test_legacy_ledger_scan_flips_cost_complete(tmp_path):
    # Pre-metric bundles: the arm's own proxy ledger is scanned. Only
    # terminal forwarded status-0 rows count - not route refusals, not
    # absorbed pending retries (never status 0), not the shared agent
    # ledger.
    mem0 = _metrics(
        "mem0_oss",
        1,
        2,
        0.4,
        status="metered_generation_gate",
        memory_extraction={"metering_complete": True},
    )
    run_dir = _write(tmp_path / "run", mem0)
    _write_ledger(
        run_dir,
        "mem0_proxy/ledger.jsonl",
        [
            {"kind": "llm", "upstream_status": 200},
            {"kind": "llm", "upstream_status": 0},
            {"kind": "llm", "upstream_status": 0, "upstream_unanswered": True},
            {"kind": "llm", "upstream_status": 0, "rejected_stream": True},
            {"kind": "llm", "upstream_status": 0, "rejected_auth": True},
            {"kind": "llm", "upstream_status": 429, "rate_limited_retry": True},
            {"kind": "embedding", "upstream_status": 0},
        ],
    )
    _write_ledger(
        run_dir,
        "provider_proxy/ledger.jsonl",
        [{"kind": "llm", "upstream_status": 0, "route": "runner"}],
    )
    row = summarize_run(run_dir)["arms"][0]
    assert row["unanswered_proxy_calls"] == 2
    assert row["memory_cost_status"] == "metered_generation_gate_incomplete"
    assert row["cost_complete"] is False


def test_legacy_ledger_with_only_refusals_stays_complete(tmp_path):
    mem0 = _metrics(
        "mem0_oss",
        1,
        2,
        0.4,
        status="metered_generation_gate",
        memory_extraction={"metering_complete": True},
    )
    run_dir = _write(tmp_path / "run", mem0)
    _write_ledger(
        run_dir,
        "mem0_proxy/ledger.jsonl",
        [
            {"kind": "llm", "upstream_status": 0, "rejected_stream": True},
            {"kind": "llm", "upstream_status": 200},
        ],
    )
    row = summarize_run(run_dir)["arms"][0]
    # The ledger exists and was scanned: known-clean (0), flag untouched.
    assert row["unanswered_proxy_calls"] == 0
    assert row["cost_complete"] is True


def test_legacy_without_attributable_ledger_is_unknown(tmp_path):
    # No arm ledger next to the bundles: unknown (None), never clean,
    # and the flag behaves exactly as before.
    mem0 = _metrics(
        "mem0_oss",
        1,
        2,
        0.4,
        status="metered_generation_gate",
        memory_extraction={"metering_complete": True},
    )
    row = summarize_run(_write(tmp_path / "run", mem0))["arms"][0]
    assert row["unanswered_proxy_calls"] is None
    assert row["cost_complete"] is True


# -- summary v4: cache-independent simulated prices -------------------------


def _sim_manifest(arm="mem0_oss", *, snapshot=True):
    from harness.cache_cost_sim import CacheParams, Rates, cost_model_snapshot

    manifest = {
        "provider_settings": {"model": "muse-ember-1.1"},
        "output_contracts_by_probe": {},
    }
    if snapshot:
        manifest["cost_model_version"] = cost_model_snapshot(
            CacheParams(
                block_tokens=8,
                min_prefix_tokens=8,
                report_offset_tokens=0,
                source="bundle_snapshot",
                assumed=False,
            ),
            Rates(
                input_per_million=100.0,
                cached_input_per_million=10.0,
                output_per_million=1000.0,
                source="bundle_snapshot",
                assumed=False,
            ),
        )
    return manifest


def _sim_calls(prompt=1000, cost_usd=0.001):
    def record():
        return {
            "task_id": "P1",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello cache world this is a test"},
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": 10,
                "cached_tokens": 500,
            },
            "cost_usd": cost_usd,
        }

    return [record(), record()]


def _write_bundle(run_dir: Path, metrics, manifest, calls) -> Path:
    target = run_dir / metrics["arm"]
    target.mkdir(parents=True, exist_ok=True)
    (target / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    if manifest is not None:
        (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if calls is not None:
        (target / "calls.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in calls), encoding="utf-8"
        )
    return target


def test_simulated_agent_price_three_figures(tmp_path):
    mem0 = _metrics(
        "mem0_oss",
        2,
        3,
        0.4,
        status="metered_generation_gate",
        memory_extraction={"metering_complete": True},
    )
    mem0["costs"] = {
        "cost_usd": 99.0,
        "cost_agent_usd": 0.002,
        "cost_judge_usd": 9.9,
        "memory_cost_usd": 0.3,
        "memory_cost_status": "metered_generation_gate",
    }
    run_dir = tmp_path / "run"
    _write_bundle(run_dir, mem0, _sim_manifest(), _sim_calls())
    row = summarize_run(run_dir)["arms"][0]
    block = row["agent_cache_cost"]
    assert block is not None
    assert block["cost_model_version"] == "cache-sim-v1-b8-m8-bench"
    assert block["assumed_params"] is False
    assert block["calls_scored"] == 2
    assert block["prompt_tokens"] == 2000
    assert block["actual_cached_tokens"] == 1000
    assert block["actual_usd"] == 0.002
    assert 0 < block["simulated_usd"] < block["no_cache_usd"]
    # The judge's $9.9 enters no simulated sum: old keys keep their
    # factual semantics untouched.
    assert row["cost_judge_usd"] == 9.9
    assert row["cost_agent_usd"] == 0.002
    assert "sim $" in render_table(summarize_run(run_dir))


def test_legacy_bundle_without_calls_has_null_simulation(tmp_path):
    # Metrics-only bundles (the historical _write fixtures): the agent
    # simulation is null with a reason, the rest of the row is intact.
    run_dir = _write(tmp_path / "run", _metrics("no_memory", 1, 1, 1.0))
    summary = summarize_run(run_dir)
    row = summary["arms"][0]
    assert summary["summary_version"] == 4
    assert row["agent_cache_cost"] is None
    assert "calls.jsonl" in row["agent_cache_cost_reason"]
    assert row["total_simulated_usd"] is None
    assert "sim $" in render_table(summary)
    assert "sim $ unavailable" in render_table(summary)


def test_legacy_manifest_flags_assumed_params(tmp_path):
    mem0 = _metrics(
        "mem0_oss",
        1,
        1,
        0.4,
        status="metered_generation_gate",
        memory_extraction={"metering_complete": True},
    )
    run_dir = tmp_path / "run"
    _write_bundle(run_dir, mem0, _sim_manifest(snapshot=False), _sim_calls())
    row = summarize_run(run_dir)["arms"][0]
    block = row["agent_cache_cost"]
    # No snapshot in the manifest: parameters and rates come from the
    # current model config and are flagged assumed.
    assert block["assumed_params"] is True
    assert block["cost_model_version"] == "cache-sim-v1-b128-m128-o12-bench"


def test_memory_without_chains_is_incomplete_and_blocks_total(tmp_path):
    mem0 = _metrics(
        "mem0_oss",
        1,
        2,
        0.4,
        status="metered_generation_gate",
        memory_extraction={"metering_complete": True},
    )
    mem0["costs"] = {
        "cost_usd": 0.4,
        "cost_agent_usd": 0.1,
        "cost_judge_usd": 0.0,
        "memory_cost_usd": 0.3,
        "memory_cost_status": "metered_generation_gate",
    }
    run_dir = tmp_path / "run"
    _write_bundle(run_dir, mem0, _sim_manifest(), _sim_calls())
    # Cycle1-style ledger: counters only, no hash chains.
    _write_ledger(
        run_dir,
        "mem0_proxy/ledger.jsonl",
        [
            {
                "kind": "llm",
                "model": "muse-ember-1.1",
                "route": "mem0",
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "cached_tokens": 0,
                "cost_usd": 0.001,
                "upstream_status": 200,
            }
        ],
    )
    row = summarize_run(run_dir)["arms"][0]
    memory = row["memory_cache_cost"]
    assert memory["complete"] is False
    assert memory["simulated_usd"] is None
    assert memory["actual_usd"] == 0.001
    assert row["total_simulated_usd"] is None
    assert "memory" in row["total_simulated_reason"]


def test_jev_reported_separately_and_judge_excluded_from_total(tmp_path):
    from harness.cache_cost_sim import compute_wire_chain

    led = _metrics(
        "ledgermind",
        1,
        1,
        1.0,
        status="metered_gateway_jev_telemetry",
        memory_extraction={
            "metering_complete": True,
            "jev_cost_usd": 0.25,
            "core_gateway_calls": 2,
        },
    )
    led["costs"] = {
        "cost_usd": 50.0,
        "cost_agent_usd": 0.002,
        "cost_judge_usd": 9.9,
        "memory_cost_usd": 0.3,
        "memory_cost_status": "metered_gateway_jev_telemetry",
    }
    run_dir = tmp_path / "run"
    _write_bundle(run_dir, led, _sim_manifest("ledgermind"), _sim_calls())
    body = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "core generation prompt here"}],
    }
    computed = compute_wire_chain(
        raw=b"", request_body=body, is_json_object=True, block_tokens=8
    )
    bench = computed["cache_chain_bench_tokens"]
    ledger_rows = []
    for seq in (1, 2):
        ledger_rows.append(
            {
                "kind": "llm",
                "route": "ledgermind-core",
                "model": "muse-ember-1.1",
                "prompt_tokens": bench,
                "completion_tokens": 10,
                "cached_tokens": 0,
                "cost_usd": 0.0,
                "upstream_status": 200,
                "cache_chain_seq": seq,
                **computed,
            }
        )
    _write_ledger(run_dir, "ledgermind_core_proxy/ledger.jsonl", ledger_rows)
    row = summarize_run(run_dir)["arms"][0]
    assert row["jev_reported_usd"] == 0.25
    assert row["memory_cache_cost"]["complete"] is True
    expected_total = (
        row["agent_cache_cost"]["simulated_usd"]
        + row["memory_cache_cost"]["simulated_usd"]
        + 0.25
    )
    assert row["total_simulated_usd"] == pytest.approx(expected_total)
    # Judge $9.9 excluded: the total is far below the factual guard bill.
    assert row["total_simulated_usd"] < 1.0


def test_no_memory_arm_total_is_agent_simulation(tmp_path):
    raw = _metrics("raw_history", 2, 3, 2.0)
    run_dir = tmp_path / "run"
    _write_bundle(run_dir, raw, _sim_manifest("raw_history"), _sim_calls())
    row = summarize_run(run_dir)["arms"][0]
    assert row["memory_cache_cost"]["complete"] is True
    assert row["memory_cache_cost"]["reason"] == "no metered memory leg"
    assert row["total_simulated_usd"] == row["agent_cache_cost"]["simulated_usd"]
    assert row["jev_reported_usd"] is None


def _chained_rows(body, specs, route):
    from harness.cache_cost_sim import compute_wire_chain

    computed = compute_wire_chain(
        raw=b"", request_body=body, is_json_object=True, block_tokens=8
    )
    bench = computed["cache_chain_bench_tokens"]
    rows = []
    for seq, ts in specs:
        rows.append(
            {
                "kind": "llm",
                "route": route,
                "model": "muse-ember-1.1",
                "ts": float(ts),
                "prompt_tokens": bench,
                "completion_tokens": 5,
                "cached_tokens": 0,
                "cost_usd": 0.0,
                "upstream_status": 200,
                "cache_chain_seq": seq,
                **computed,
            }
        )
    return rows


def test_server_workdir_ledger_found_and_total_computed(tmp_path):
    # B1: the hindsight server ledgers under hindsight_work/, not next
    # to the bundle -- the summary must find the chained rows there.
    from harness.cache_cost_sim import (
        resolve_cache_params,
        resolve_rates,
        simulate_memory_chains,
    )

    hs = _metrics(
        "hindsight",
        1,
        1,
        1.0,
        status="metered_proxy",
        memory_extraction={"metering_complete": True},
    )
    hs["costs"] = {
        "cost_usd": 1.0,
        "cost_agent_usd": 0.002,
        "cost_judge_usd": 0.0,
        "memory_cost_usd": 0.008,
        "memory_cost_status": "metered_proxy",
    }
    run_dir = tmp_path / "run"
    manifest = _sim_manifest("hindsight")
    _write_bundle(run_dir, hs, manifest, _sim_calls())
    body = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "extract this memory please now"}],
    }
    rows = _chained_rows(body, [(1, 1), (2, 2)], route="hindsight")
    _write_ledger(run_dir, "hindsight_work/hindsight-proxy-ledger-deadbeef.jsonl", rows)
    row = summarize_run(run_dir)["arms"][0]
    assert row["memory_cache_cost"]["complete"] is True
    manual = simulate_memory_chains(
        rows,
        params=resolve_cache_params(manifest),
        rates=resolve_rates(manifest),
    )
    assert row["memory_cache_cost"]["simulated_usd"] == pytest.approx(
        manual["simulated_usd"]
    )
    assert row["total_simulated_usd"] == pytest.approx(
        row["agent_cache_cost"]["simulated_usd"]
        + row["memory_cache_cost"]["simulated_usd"]
    )


def test_reme_shard_ledgers_aggregate_one_arm_scope(tmp_path):
    # B1: several shard files, interleaved ts, one arm-level cache.
    reme = _metrics(
        "reme",
        1,
        1,
        1.0,
        status="metered_proxy",
        memory_extraction={"metering_complete": True},
    )
    reme["costs"] = {
        "cost_usd": 1.0,
        "cost_agent_usd": 0.002,
        "cost_judge_usd": 0.0,
        "memory_cost_usd": 0.008,
        "memory_cost_status": "metered_proxy",
    }
    run_dir = tmp_path / "run"
    _write_bundle(run_dir, reme, _sim_manifest("reme"), _sim_calls())
    body = {
        "model": "muse-ember-1.1",
        "messages": [{"role": "user", "content": "extract this memory please"}],
    }
    shard0 = _chained_rows(body, [(1, 1), (2, 3)], route="reme-s0")
    shard1 = _chained_rows(body, [(1, 2), (2, 4)], route="reme-s1")
    _write_ledger(run_dir, "reme_work/shard-0/proxy-ledger-tok-s0.jsonl", shard0)
    _write_ledger(run_dir, "reme_work/shard-1/proxy-ledger-tok-s1.jsonl", shard1)
    row = summarize_run(run_dir)["arms"][0]
    assert row["memory_cache_cost"]["complete"] is True
    # Arm-level scope ordered by ts: rows 2..4 match the first body in
    # full (prompt = bench tokens, offset 0 in this snapshot).
    bench = shard0[0]["cache_chain_bench_tokens"]
    rates = _sim_manifest("reme")["cost_model_version"]["rates_usd_per_million"]
    expected = (
        (4 * bench - 3 * bench) * rates["input"]
        + 3 * bench * rates["cached_input"]
        + 20 * rates["output"]
    ) / 1e6
    assert row["memory_cache_cost"]["simulated_usd"] == pytest.approx(expected)
    assert row["total_simulated_usd"] is not None


def test_agent_coverage_warning_over_five_percent(tmp_path):
    def calls_with_skips(scored, skipped):
        rows = []
        for _ in range(scored):
            rows.append(_sim_calls()[0])
        for _ in range(skipped):
            row = _sim_calls()[0]
            row["usage"] = {}
            rows.append(row)
        return rows

    # Exactly 5% skipped (1/20) is not over the threshold.
    mem0 = _metrics(
        "mem0_oss",
        1,
        1,
        0.4,
        status="metered_generation_gate",
        memory_extraction={"metering_complete": True},
    )
    run_dir = tmp_path / "run"
    _write_bundle(run_dir, mem0, _sim_manifest(), calls_with_skips(19, 1))
    block = summarize_run(run_dir)["arms"][0]["agent_cache_cost"]
    assert block["coverage_warning"] is False
    assert block["coverage_reason"] is None

    # 10% skipped (2/20) crosses it.
    run_dir2 = tmp_path / "run2"
    _write_bundle(run_dir2, mem0, _sim_manifest(), calls_with_skips(18, 2))
    block2 = summarize_run(run_dir2)["arms"][0]["agent_cache_cost"]
    assert block2["coverage_warning"] is True
    assert "2/20" in block2["coverage_reason"]
