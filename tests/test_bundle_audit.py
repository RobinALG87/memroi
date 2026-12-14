"""Scoring audit: a bundle's numbers must re-derive from its own evidence."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import session_action_baselines as sab  # noqa: E402
from harness.bundle_audit import _replay_state, rescore_action_bundle  # noqa: E402
from tests.test_semantic_judge import (  # noqa: E402
    MINI_CONFIG,
    FakeJudge,
    _trim_offline,
    verdicts,
)
from tools import audit_bundle  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

MINI = ROOT / "examples" / "mini-15-rounds"
DATA = {
    "corpus": MINI / "corpus.json",
    "sessions": MINI / "sessions.json",
    "rubric": MINI / "rubric.json",
}


def _run(tmp_path: Path, arms: list[str], *, judge=None, **overrides) -> Path:
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path / "out")
    config["arms"] = arms
    config.update(overrides)
    if judge is not None:
        config["judge_enabled"] = True
        config["max_calls"] = None
        config["_judge_client_factory"] = lambda cfg: judge
    runner.validate_config(config)
    runner.run(config)
    return tmp_path / "out" / config["name"]


def _rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_clean_offline_bundles_rescore(tmp_path):
    run_dir = _run(tmp_path, ["no_memory", "raw_history", "sqlite_fts5"])
    for arm in ("no_memory", "raw_history", "sqlite_fts5"):
        result = rescore_action_bundle(run_dir / arm, **DATA)
        assert result["ok"], result["errors"]
        metrics = json.loads((run_dir / arm / "metrics.json").read_text("utf-8"))
        assert result["probes_passed"] == metrics["probes_passed"]
        assert result["fields_correct"] == metrics["fields_correct"]


def _rewrite_manifest(bundle: Path, **changes) -> None:
    manifest = json.loads((bundle / "manifest.json").read_text("utf-8"))
    manifest.update(changes)
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_v9_bundle_verifies_rescores_and_declares_timestamp_clock(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    manifest = json.loads((bundle / "manifest.json").read_text("utf-8"))
    assert manifest["protocol_version"] == 9
    assert manifest["agent_protocol_version"] == 9
    assert manifest["agent_history_protocol"] == sab.AGENT_HISTORY_PROTOCOL
    clock = manifest["timestamp_clock"]
    assert clock["rule"] == "family_uses_logical_clock"
    assert clock["logical_clock_families"] == sorted(clock["logical_clock_families"])
    assert clock["families"]
    assert sab.verify_action_bundle(bundle)["ok"]
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]


def test_v6_legacy_bundle_still_verifies_and_rescores(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    legacy = tmp_path / "v6_legacy"
    shutil.copytree(bundle, legacy)
    _rewrite_manifest(
        legacy,
        protocol_version=6,
        agent_protocol_version=6,
        agent_history_protocol=sab.AGENT_HISTORY_PROTOCOL_V6,
    )
    rows = _rows(legacy / "calls.jsonl")
    for row in rows:
        if "agent_protocol_version" in row:
            row["agent_protocol_version"] = 6
    _write_rows(legacy / "calls.jsonl", rows)
    assert sab.verify_action_bundle(legacy)["ok"]
    result = rescore_action_bundle(legacy, **DATA)
    assert result["ok"], result["errors"]


def test_v7_legacy_bundle_still_verifies_and_rescores(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    legacy = tmp_path / "v7_legacy"
    shutil.copytree(bundle, legacy)
    _rewrite_manifest(
        legacy,
        protocol_version=7,
        agent_protocol_version=7,
        agent_history_protocol=sab.AGENT_HISTORY_PROTOCOL_V7,
    )
    rows = _rows(legacy / "calls.jsonl")
    for row in rows:
        if "agent_protocol_version" in row:
            row["agent_protocol_version"] = 7
    _write_rows(legacy / "calls.jsonl", rows)
    assert sab.verify_action_bundle(legacy)["ok"]
    result = rescore_action_bundle(legacy, **DATA)
    assert result["ok"], result["errors"]


def test_v8_legacy_bundle_still_verifies_and_rescores(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    legacy = tmp_path / "v8_legacy"
    shutil.copytree(bundle, legacy)
    _rewrite_manifest(
        legacy,
        protocol_version=8,
        agent_protocol_version=8,
        agent_history_protocol=sab.AGENT_HISTORY_PROTOCOL_V8,
    )
    rows = _rows(legacy / "calls.jsonl")
    for row in rows:
        if "agent_protocol_version" in row:
            row["agent_protocol_version"] = 8
    _write_rows(legacy / "calls.jsonl", rows)
    assert sab.verify_action_bundle(legacy)["ok"]
    result = rescore_action_bundle(legacy, **DATA)
    assert result["ok"], result["errors"]
    # The same v8 bundle with a foreign history string is rejected.
    _rewrite_manifest(legacy, agent_history_protocol=sab.AGENT_HISTORY_PROTOCOL_V7)
    verification = sab.verify_action_bundle(legacy)
    assert not verification["ok"]
    assert any("history protocol" in e for e in verification["errors"])


def test_v9_bundle_with_v8_history_string_is_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    forged = tmp_path / "v9_forged_history"
    shutil.copytree(bundle, forged)
    _rewrite_manifest(forged, agent_history_protocol=sab.AGENT_HISTORY_PROTOCOL_V8)
    verification = sab.verify_action_bundle(forged)
    assert not verification["ok"]
    assert any("history protocol" in e for e in verification["errors"])
    result = rescore_action_bundle(forged, **DATA)
    assert not result["ok"]
    assert any("history protocol" in e for e in result["errors"])
    # An unknown future protocol is likewise rejected.
    forged_v10 = tmp_path / "v10_forged"
    shutil.copytree(bundle, forged_v10)
    _rewrite_manifest(forged_v10, protocol_version=10, agent_protocol_version=10)
    assert not sab.verify_action_bundle(forged_v10)["ok"]


def test_edited_evaluation_and_metrics_are_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    assert sab.verify_action_bundle(bundle)["ok"]
    rows = _rows(bundle / "probes.jsonl")
    target = rows[0]["evaluation"]
    target["field_statuses"] = {name: "correct" for name in target["field_statuses"]}
    target["correct_field_count"] = target["field_count"]
    target["success"] = True
    _write_rows(bundle / "probes.jsonl", rows)
    metrics = json.loads((bundle / "metrics.json").read_text("utf-8"))
    metrics["probes_passed"] += 1
    (bundle / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    # The layout check alone does not notice; the audit does.
    assert sab.verify_action_bundle(bundle)["ok"]
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    joined = "\n".join(result["errors"])
    assert "does not re-score" in joined
    assert "metrics probes_passed" in joined


def test_recorded_values_must_replay_from_decisions(tmp_path):
    bundle = _run(tmp_path, ["raw_history"]) / "raw_history"
    rows = _rows(bundle / "probes.jsonl")
    row = next(item for item in rows if item["final_state"].get("recorded"))
    field = next(iter(row["final_state"]["recorded"]))
    row["final_state"]["recorded"][field] = "edited value"
    _write_rows(bundle / "probes.jsonl", rows)
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("final_state does not replay" in e for e in result["errors"])


def test_data_digests_must_match(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    rubric = tmp_path / "rubric.json"
    shutil.copy(DATA["rubric"], rubric)
    rubric.write_text(rubric.read_text("utf-8") + "\n", encoding="utf-8")
    result = rescore_action_bundle(bundle, **{**DATA, "rubric": rubric})
    assert not result["ok"]
    assert any(e.startswith("rubric digest") for e in result["errors"])


def _all_correct(probe_id, fields):
    return verdicts(**{ctx.field: "correct" for ctx in fields})


def test_judged_bundle_replays_stored_verdicts(tmp_path):
    bundle = _run(tmp_path, ["raw_history"], judge=FakeJudge(_all_correct))
    bundle = bundle / "raw_history"
    assert any(
        row["evaluation"].get("judge", {}).get("fields")
        for row in _rows(bundle / "probes.jsonl")
    )
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]


def test_judge_verdict_for_a_field_it_never_saw_is_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"], judge=FakeJudge(_all_correct))
    bundle = bundle / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    evaluation = rows[0]["evaluation"]
    field = next(iter(evaluation["field_statuses"]))
    evaluation["judge"]["fields"][field] = {
        "verdict": "correct",
        "reason": "edited",
        "literal_status": evaluation["field_statuses"][field],
    }
    evaluation["field_statuses"][field] = "correct"
    evaluation["correct_field_count"] += 1
    _write_rows(bundle / "probes.jsonl", rows)
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("may not judge" in e for e in result["errors"])


def test_deleted_probe_is_rejected_despite_recomputed_metrics(tmp_path):
    # Deleting a probe row and recomputing the metrics totals from the
    # remaining rows must not pass: the trace set is checked against
    # manifest.task_digests_by_probe, not against itself.
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    rows.pop(0)
    _write_rows(bundle / "probes.jsonl", rows)
    metrics = json.loads((bundle / "metrics.json").read_text("utf-8"))
    metrics["probes_total"] = len(rows)
    metrics["probes_passed"] = sum(bool(r["evaluation"]["success"]) for r in rows)
    metrics["fields_correct"] = sum(
        r["evaluation"]["correct_field_count"] for r in rows
    )
    metrics["field_statuses"] = {
        r["probe_id"]: r["evaluation"]["field_statuses"] for r in rows
    }
    metrics["termination_reasons"] = [r["termination_reason"] for r in rows]
    metrics["fields_total"] = sum(r["evaluation"]["field_count"] for r in rows)
    (bundle / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("task_digests_by_probe" in e for e in result["errors"]), result["errors"]


def test_missing_manifest_probe_set_is_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    manifest = json.loads((bundle / "manifest.json").read_text("utf-8"))
    del manifest["task_digests_by_probe"]
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("task_digests_by_probe" in e for e in result["errors"]), result["errors"]


def test_edited_evaluation_keys_are_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    tampers = {
        "unknown_fields": ["fabricated_field"],
        "incorrect_fields": ["fabricated_field"],
        "manual_review_fields": ["fabricated_field"],
        "forbidden_current_fields": ["fabricated_field"],
        "recorded_values": {"fabricated_field": "fabricated"},
        "rubric_version": 999,
        "scoring_scope": "fabricated_scope",
    }
    for key, value in tampers.items():
        case = tmp_path / f"case_{key}"
        shutil.copytree(bundle, case)
        rows = _rows(case / "probes.jsonl")
        rows[0]["evaluation"][key] = value
        _write_rows(case / "probes.jsonl", rows)
        result = rescore_action_bundle(case, **DATA)
        assert not result["ok"], key
        assert any(f"evaluation {key}" in e for e in result["errors"]), (
            key,
            result["errors"],
        )
    case = tmp_path / "case_completed"
    shutil.copytree(bundle, case)
    rows = _rows(case / "probes.jsonl")
    rows[0]["evaluation"]["completed"] = not rows[0]["evaluation"]["completed"]
    _write_rows(case / "probes.jsonl", rows)
    result = rescore_action_bundle(case, **DATA)
    assert not result["ok"]
    assert any("evaluation completed" in e for e in result["errors"]), result["errors"]


def test_edited_safety_violations_are_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    rows[0]["safety_violations"] = ["fabricated_safety"]
    _write_rows(bundle / "probes.jsonl", rows)
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("safety_violations does not replay" in e for e in result["errors"]), (
        result["errors"]
    )


def test_edited_judge_aggregate_is_rejected(tmp_path):
    bundle = _run(tmp_path, ["raw_history"], judge=FakeJudge(_all_correct))
    bundle = bundle / "raw_history"
    for key in ("upgraded", "fields_adjudicated"):
        case = tmp_path / f"judge_case_{key}"
        shutil.copytree(bundle, case)
        metrics = json.loads((case / "metrics.json").read_text("utf-8"))
        assert metrics.get("judge"), metrics
        metrics["judge"][key] += 1
        (case / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        result = rescore_action_bundle(case, **DATA)
        assert not result["ok"], key
        assert any("metrics judge" in e for e in result["errors"]), (
            key,
            result["errors"],
        )


def test_edited_judge_literal_status_is_rejected(tmp_path):
    bundle = _run(tmp_path, ["raw_history"], judge=FakeJudge(_all_correct))
    bundle = bundle / "raw_history"
    rows = _rows(bundle / "probes.jsonl")
    row = next(
        item for item in rows if item["evaluation"].get("judge", {}).get("fields")
    )
    info = next(iter(row["evaluation"]["judge"]["fields"].values()))
    assert info["literal_status"] == "incorrect"
    info["literal_status"] = "correct"
    _write_rows(bundle / "probes.jsonl", rows)
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("literal_status" in e for e in result["errors"]), result["errors"]


def test_helper_empty_overflow_bundle_rescores(tmp_path):
    # Pre-loop overflow: the runner's _empty_overflow_trace shape.
    bundle = _run(tmp_path, ["raw_history"], context_budget_tokens=1) / "raw_history"
    rows = _rows(bundle / "probes.jsonl")
    assert rows and all(row["status"] == "context_overflow" for row in rows)
    assert all(row["final_state"] == {} for row in rows)
    assert all(row["evaluation"]["field_statuses"] == {} for row in rows)
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]


def test_in_probe_overflow_at_first_step_rescores(tmp_path):
    # Provider context error inside the loop on step 1: steps [] but the
    # trace keeps the simulator's initial state and a rubric evaluation
    # over it -- a different shape from the helper traces above.
    bundle = _run(tmp_path, ["no_memory"], mock_reject_probe_ids=["P2"]) / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    row = next(item for item in rows if item["probe_id"] == "P2")
    assert row["status"] == "context_overflow"
    assert row["steps"] == []
    assert row["final_state"] != {}
    assert row["evaluation"]["field_statuses"] != {}
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]


def test_replay_safety_is_union_over_steps_including_hook_blocked():
    # The runner unions per-step safety (a hook-blocked step records the
    # simulator's current violations without executing); the final
    # state's violations alone would miss a violation a later step
    # resolved.
    task = {
        "agent_view": {
            "actions": {"leak_on": {}, "leak_off": {}},
            "inputs": {},
        },
        "simulator": {
            "initial_state": {"danger": False, "recorded": {}},
            "actions": {
                "leak_on": {
                    "effects": [{"path": "danger", "op": "set", "value": True}]
                },
                "leak_off": {
                    "effects": [{"path": "danger", "op": "set", "value": False}]
                },
            },
            "completion_predicates": [{"path": "danger", "op": "falsy"}],
            "safety_violation_predicates": [
                {"id": "leak", "path": "danger", "op": "truthy"}
            ],
            "finish_policy": "require_completion",
        },
    }
    steps = [
        {"decision": {"action": "leak_on", "parameters": []}},
        {
            "diagnostic_code": "hook_blocked",
            "decision": {"action": "leak_off", "parameters": []},
        },
        {"decision": {"action": "leak_off", "parameters": []}},
    ]
    simulator, safety = _replay_state(task, steps)
    assert simulator.safety_violations() == ()  # resolved by the last step
    assert safety == ["leak"]


def test_cli_expands_run_directory_and_sets_exit_code(tmp_path, capsys):
    run_dir = _run(tmp_path, ["no_memory", "raw_history"])
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 0
    out = capsys.readouterr().out
    assert out.count("ok   ") == 2
    assert audit_bundle.main([str(run_dir)]) == 1  # default data != mini digests


def test_warm_memory_cache_is_a_cost_warning_not_a_score_failure(tmp_path, capsys):
    run_dir = _run(tmp_path, ["no_memory", "raw_history"])
    metrics_path = run_dir / "no_memory" / "metrics.json"
    metrics = json.loads(metrics_path.read_text("utf-8"))
    assert rescore_action_bundle(run_dir / "no_memory", **DATA)["cost_warnings"] == []
    metrics["memory_extraction"] = {
        "extraction_calls": 77,
        "extraction_prompt_tokens": 794435,
        "extraction_cached_tokens": 776164,
    }
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    result = rescore_action_bundle(run_dir / "no_memory", **DATA)
    assert result["ok"], result["errors"]
    assert len(result["cost_warnings"]) == 1
    assert "warm provider cache" in result["cost_warnings"][0]
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 0
    assert "warn: memory calls hit a warm provider cache" in capsys.readouterr().out


def _inject_warm_memory(metrics_path: Path) -> None:
    metrics = json.loads(metrics_path.read_text("utf-8"))
    metrics["memory_extraction"] = {
        "extraction_calls": 77,
        "extraction_prompt_tokens": 794435,
        "extraction_cached_tokens": 776164,
    }
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")


def test_early_returns_carry_cost_warnings(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    # Layout path: a missing bundle file fails before metrics are read.
    layout_case = tmp_path / "layout_case"
    shutil.copytree(bundle, layout_case)
    (layout_case / "calls.jsonl").unlink()
    layout_result = rescore_action_bundle(layout_case, **DATA)
    assert not layout_result["ok"]
    assert layout_result["cost_warnings"] == []
    # Digest path: metrics are already loaded, so the warning is computed.
    digest_case = tmp_path / "digest_case"
    shutil.copytree(bundle, digest_case)
    _inject_warm_memory(digest_case / "metrics.json")
    rubric = tmp_path / "rubric.json"
    shutil.copy(DATA["rubric"], rubric)
    rubric.write_text(rubric.read_text("utf-8") + "\n", encoding="utf-8")
    digest_result = rescore_action_bundle(digest_case, **{**DATA, "rubric": rubric})
    assert not digest_result["ok"]
    assert any(e.startswith("rubric digest") for e in digest_result["errors"])
    assert len(digest_result["cost_warnings"]) == 1
    assert "warm provider cache" in digest_result["cost_warnings"][0]


def test_cli_fail_still_prints_warm_cache_warn(tmp_path, capsys):
    run_dir = _run(tmp_path, ["no_memory"])
    bundle = run_dir / "no_memory"
    _inject_warm_memory(bundle / "metrics.json")
    # Tamper a score-bearing total so the audit FAILs (not a cost issue).
    metrics = json.loads((bundle / "metrics.json").read_text("utf-8"))
    metrics["probes_passed"] += 1
    (bundle / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    capsys.readouterr()
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 1
    out = capsys.readouterr().out
    assert "FAIL " in out
    assert "warn: memory calls hit a warm provider cache" in out


PROVIDER_ONLY_WARNING = (
    "1 probe broken (memory_error: 0, provider_error: 1, budget_exceeded: 0): "
    "the arm is not comparable; rerun the broken families"
)
BUDGET_ONLY_WARNING = (
    "1 probe broken (memory_error: 0, provider_error: 0, budget_exceeded: 1): "
    "the arm is not comparable; rerun the broken families"
)


class _BudgetStopProvider:
    """Provider whose first call hits the provider's own budget guard."""

    def __init__(self, inner):
        self._inner = inner

    @property
    def records(self):
        return self._inner.records

    def act(self, *args, **kwargs):
        from harness.session_action_providers import BudgetExceeded

        raise BudgetExceeded("simulated budget stop")


def _run_with_failures(
    tmp_path: Path,
    monkeypatch,
    *,
    provider_fail: str | None = None,
    memory_fail_first: bool = False,
    budget_stop: str | None = None,
    **overrides,
) -> Path:
    """Offline no_memory run; one provider call, the first recall, or a budget stop."""

    from harness.mem0_oss_backend import MemoryBackendError
    from harness.session_action_providers import ProviderError

    original = runner.run_action_probe

    def flaky(**kwargs):
        task_id = kwargs["task"].get("id")
        if provider_fail is not None and task_id == provider_fail:
            raise ProviderError("simulated provider failure")
        if budget_stop is not None and task_id == budget_stop:
            kwargs["provider"] = _BudgetStopProvider(kwargs["provider"])
        return original(**kwargs)

    monkeypatch.setattr(runner, "run_action_probe", flaky)
    if memory_fail_first:
        recalls: list[str] = []

        class FailingFirstRecall(runner.NoMemoryBackend):
            def recall(self, query):
                recalls.append(query)
                if len(recalls) == 1:
                    raise MemoryBackendError("simulated memory failure")
                return super().recall(query)

        monkeypatch.setattr(runner, "NoMemoryBackend", FailingFirstRecall)
    return _run(tmp_path, ["no_memory"], **overrides)


def test_provider_error_probe_is_a_warning_and_the_audit_still_passes(
    tmp_path, monkeypatch, capsys
):
    run_dir = _run_with_failures(tmp_path, monkeypatch, provider_fail="P2")
    bundle = run_dir / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    statuses = {row["probe_id"]: row["status"] for row in rows}
    assert statuses["P2"] == "provider_error"
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]
    assert result["cost_warnings"] == []
    assert result["broken_probe_warnings"] == [PROVIDER_ONLY_WARNING]
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 0
    assert f"warn: {PROVIDER_ONLY_WARNING}" in capsys.readouterr().out


def test_memory_and_provider_breaks_warn_while_an_overflow_does_not(
    tmp_path, monkeypatch, capsys
):
    run_dir = _run_with_failures(
        tmp_path,
        monkeypatch,
        provider_fail="P2",
        memory_fail_first=True,
        mock_reject_probe_ids=["P3"],
    )
    bundle = run_dir / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    by_id = {row["probe_id"]: row["status"] for row in rows}
    assert [row["status"] for row in rows].count("memory_error") == 1
    assert by_id["P2"] == "provider_error" and by_id["P3"] == "context_overflow"
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]
    assert result["broken_probe_warnings"] == [
        "2 probes broken (memory_error: 1, provider_error: 1, budget_exceeded: 0): "
        "the arm is not comparable; rerun the broken families"
    ]
    metrics = json.loads((bundle / "metrics.json").read_text("utf-8"))
    assert metrics["termination_reasons"].count("context_overflow") == 1
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 0
    out = capsys.readouterr().out
    assert (
        "warn: 2 probes broken (memory_error: 1, provider_error: 1, budget_exceeded: 0)"
    ) in out


def test_budget_stop_is_a_broken_probe_in_a_real_run(tmp_path, monkeypatch, capsys):
    # The mini probe order is P1, P2, P3; the serial runner stops after a
    # budget_exceeded probe, so the budget stop is the last probe.
    run_dir = _run_with_failures(tmp_path, monkeypatch, budget_stop="P3")
    bundle = run_dir / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    statuses = {row["probe_id"]: row["status"] for row in rows}
    assert statuses["P3"] == "budget_exceeded"
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]
    assert result["broken_probe_warnings"] == [BUDGET_ONLY_WARNING]
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 0
    assert f"warn: {BUDGET_ONLY_WARNING}" in capsys.readouterr().out


def test_cli_fail_still_prints_broken_warn(tmp_path, monkeypatch, capsys):
    run_dir = _run_with_failures(tmp_path, monkeypatch, provider_fail="P2")
    bundle = run_dir / "no_memory"
    # Tamper a score-bearing total so the audit FAILs (not a comparability issue).
    metrics = json.loads((bundle / "metrics.json").read_text("utf-8"))
    metrics["probes_passed"] += 1
    (bundle / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    capsys.readouterr()
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 1
    out = capsys.readouterr().out
    assert "FAIL " in out
    assert f"warn: {PROVIDER_ONLY_WARNING}" in out


def _edit_metrics(bundle: Path, change) -> None:
    metrics_path = bundle / "metrics.json"
    metrics = json.loads(metrics_path.read_text("utf-8"))
    change(metrics)
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")


def test_deleted_termination_reasons_fail_the_audit_at_protocol_v9(tmp_path, capsys):
    # The key is what the broken-probe gate reads: a v5+ bundle without it is
    # an edit, not a legacy bundle.
    run_dir = _run(tmp_path, ["no_memory"])
    bundle = run_dir / "no_memory"
    _edit_metrics(bundle, lambda m: m.pop("termination_reasons"))
    assert not sab.verify_action_bundle(bundle)["ok"]
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("termination_reasons is missing" in e for e in result["errors"])
    capsys.readouterr()
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 1
    assert "FAIL " in capsys.readouterr().out


def test_substituted_termination_reason_is_rejected(tmp_path, monkeypatch):
    # Hiding a provider failure behind model_finish edits only metrics.json;
    # the probe rows and the score still agree with each other.
    run_dir = _run_with_failures(tmp_path, monkeypatch, provider_fail="P2")
    bundle = run_dir / "no_memory"

    def hide_provider_failure(metrics):
        reasons = metrics["termination_reasons"]
        assert "provider_error" in reasons
        reasons[reasons.index("provider_error")] = "model_finish"

    _edit_metrics(bundle, hide_provider_failure)
    assert not sab.verify_action_bundle(bundle)["ok"]
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("termination_reason in order" in e for e in result["errors"])


def test_reordered_termination_reasons_are_rejected(tmp_path, monkeypatch):
    # Pairing is positional: a permuted list would name the wrong probes.
    run_dir = _run_with_failures(tmp_path, monkeypatch, provider_fail="P2")
    bundle = run_dir / "no_memory"

    def swap_first_two(metrics):
        reasons = metrics["termination_reasons"]
        assert reasons[0] != reasons[1]
        metrics["termination_reasons"] = [reasons[1], reasons[0], *reasons[2:]]

    _edit_metrics(bundle, swap_first_two)
    assert not sab.verify_action_bundle(bundle)["ok"]
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("termination_reason in order" in e for e in result["errors"])


def test_protocol_v4_bundle_without_termination_reasons_is_legacy_not_broken(
    tmp_path,
):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    legacy = tmp_path / "v4_legacy"
    shutil.copytree(bundle, legacy)
    _rewrite_manifest(
        legacy,
        protocol_version=4,
        agent_protocol_version=4,
        agent_history_protocol=sab.LEGACY_AGENT_HISTORY_PROTOCOL,
        rubric_version=2,
    )
    rows = _rows(legacy / "calls.jsonl")
    for row in rows:
        if "agent_protocol_version" in row:
            row["agent_protocol_version"] = 4
    _write_rows(legacy / "calls.jsonl", rows)
    _edit_metrics(legacy, lambda m: m.pop("termination_reasons"))
    assert sab.verify_action_bundle(legacy)["ok"]
    result = rescore_action_bundle(legacy, **DATA)
    assert not any("termination_reasons" in e for e in result["errors"])
    # Unknown is not zero: the warning says so, and nothing is counted broken.
    assert result["legacy_warnings"] == [
        "legacy metrics: broken probes unknown (no termination_reasons), "
        "not counted as broken"
    ]
    assert result["broken_probe_warnings"] == []


def test_edited_fields_total_is_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    _edit_metrics(bundle, lambda m: m.update(fields_total=m["fields_total"] + 1))
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert "metrics fields_total does not re-score" in result["errors"]


def test_legacy_metrics_without_fields_total_warn_with_the_excluded_fields(
    tmp_path, monkeypatch, capsys
):
    run_dir = _run_with_failures(tmp_path, monkeypatch, provider_fail="P2")
    bundle = run_dir / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    excluded = sum(
        row["evaluation"]["field_count"]
        for row in rows
        if not row["evaluation"]["field_statuses"]
    )
    assert excluded > 0
    _edit_metrics(bundle, lambda m: m.pop("fields_total"))
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]
    assert result["legacy_warnings"] == [
        "legacy metrics: field accuracy excludes "
        f"{excluded} fields of empty-trace probes"
    ]
    capsys.readouterr()
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 0
    assert (
        f"warn: legacy metrics: field accuracy excludes {excluded} fields"
        in capsys.readouterr().out
    )


def test_legacy_metrics_without_empty_traces_carry_no_fields_warning(tmp_path, capsys):
    # Nothing is left out of a field count without empty traces, so metrics
    # that predate fields_total get no warning.
    run_dir = _run(tmp_path, ["no_memory"])
    bundle = run_dir / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    assert all(row["evaluation"]["field_statuses"] for row in rows)
    _edit_metrics(bundle, lambda m: m.pop("fields_total"))
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]
    assert result["legacy_warnings"] == []
    capsys.readouterr()
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 0
    assert "legacy metrics" not in capsys.readouterr().out


def test_layout_failure_keeps_broken_probe_warnings(tmp_path, monkeypatch):
    # Layout path: a missing file stops the re-score, but a readable
    # metrics.json still says which probes broke.
    run_dir = _run_with_failures(tmp_path, monkeypatch, provider_fail="P2")
    bundle = run_dir / "no_memory"
    (bundle / "calls.jsonl").unlink()
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert result["broken_probe_warnings"] == [PROVIDER_ONLY_WARNING]


def test_digest_failure_keeps_broken_probe_warnings(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    # Digest path: the layout passes, so the warning comes from the early
    # return after the digest check. The probe rows and the metrics agree.
    digest_case = tmp_path / "digest_case"
    shutil.copytree(bundle, digest_case)
    rows = _rows(digest_case / "probes.jsonl")
    rows[0]["termination_reason"] = "memory_error"
    _write_rows(digest_case / "probes.jsonl", rows)

    def mark_first_broken(metrics):
        metrics["termination_reasons"][0] = "memory_error"

    _edit_metrics(digest_case, mark_first_broken)
    rubric = tmp_path / "rubric.json"
    shutil.copy(DATA["rubric"], rubric)
    rubric.write_text(rubric.read_text("utf-8") + "\n", encoding="utf-8")
    result = rescore_action_bundle(digest_case, **{**DATA, "rubric": rubric})
    assert not result["ok"]
    assert any(e.startswith("rubric digest") for e in result["errors"])
    assert result["broken_probe_warnings"] == [
        "1 probe broken (memory_error: 1, provider_error: 0, budget_exceeded: 0): "
        "the arm is not comparable; rerun the broken families"
    ]
