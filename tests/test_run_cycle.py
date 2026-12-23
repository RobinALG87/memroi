"""Offline tests for tools/run_cycle.py (the production cycle driver).

No live run, provider call or real subprocess of the runner happens here:
``run_process`` is replaced by a fake that records argv/cwd and, for
runner invocations, writes synthetic bundles under the out_dir named by
the effective config.  TCP/disk/cache preflight probes are patched to
constants so the tests never depend on ambient local services.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_action_baselines import ACTION_PROTOCOL_VERSION  # noqa: E402
from tools import run_cycle as cycle  # noqa: E402
from tools.run_session_baselines import VALID_ARMS  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def env_root(tmp_path) -> Path:
    """A dummy memroi-env tree: env.sh + the three dedicated venv pythons."""

    root = tmp_path / "memroi-env"
    root.mkdir(parents=True)
    (root / "env.sh").write_text("# dummy env.sh (tests only)\n", encoding="utf-8")
    for name in ("memobase", "graphiti", "langmem", "mnemocore"):
        python = root / "venvs" / name / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("#!/bin/sh\n", encoding="utf-8")
        python.chmod(0o755)
    return root


def _metrics(
    arm: str,
    *,
    broken: int = 0,
    probes_total: int = 24,
    fields_total: int = 110,
    cost_status: str = "not_applicable",
) -> dict:
    reasons = ["model_finish"] * probes_total
    for index in range(min(broken, probes_total)):
        reasons[index] = "memory_error"
    return {
        "arm": arm,
        "probes_total": probes_total,
        "probes_passed": probes_total,
        "fields_correct": fields_total,
        "fields_total": fields_total,
        "field_statuses": {f"P{i}": {} for i in range(probes_total)},
        "termination_reasons": reasons,
        "costs": {"cost_usd": 0.01, "memory_cost_status": cost_status},
    }


def make_bundle(
    bundle: Path,
    arm: str,
    *,
    protocol: int = ACTION_PROTOCOL_VERSION,
    broken: int = 0,
    probes_total: int = 24,
    fields_total: int = 110,
    cost_status: str = "not_applicable",
) -> Path:
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "manifest.json").write_text(
        json.dumps({"protocol_version": protocol, "arm": arm}) + "\n",
        encoding="utf-8",
    )
    (bundle / "metrics.json").write_text(
        json.dumps(
            _metrics(
                arm,
                broken=broken,
                probes_total=probes_total,
                fields_total=fields_total,
                cost_status=cost_status,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    (bundle / "probes.jsonl").write_text("{}\n" * probes_total, encoding="utf-8")
    (bundle / "calls.jsonl").write_text("{}\n", encoding="utf-8")
    return bundle


class FakeProcess:
    """Replacement for cycle.run_process; records every invocation."""

    def __init__(self, *, interrupt_runner: bool = False):
        self.calls: list[dict] = []
        self.interrupt_runner = interrupt_runner

    def __call__(self, argv, *, cwd=cycle.ROOT, log_path=None):
        self.calls.append({"argv": list(argv), "cwd": Path(cwd), "log_path": log_path})
        if cycle.VALIDATE_CODE in argv:
            return 0, ""
        if str(cycle.RUNNER) in argv:
            if self.interrupt_runner:
                raise KeyboardInterrupt
            config_path = Path(argv[argv.index("--config") + 1])
            config = json.loads(config_path.read_text(encoding="utf-8"))
            out_dir = Path(config["out_dir"])
            for arm in config["arms"]:
                make_bundle(out_dir / config["name"] / arm, arm)
            return 0, ""
        if str(cycle.AUDIT_TOOL) in argv or str(cycle.DIGEST_TOOL) in argv:
            return 0, "ok"
        raise AssertionError(f"unexpected argv: {argv}")

    def runner_calls(self) -> list[dict]:
        return [c for c in self.calls if str(cycle.RUNNER) in c["argv"]]

    def digest_calls(self, action: str) -> list[dict]:
        return [
            c
            for c in self.calls
            if str(cycle.DIGEST_TOOL) in c["argv"] and action in c["argv"]
        ]


@pytest.fixture
def fake_process(monkeypatch, tmp_path):
    fake = FakeProcess()
    monkeypatch.setattr(cycle, "run_process", fake)
    monkeypatch.setattr(cycle, "tcp_connectable", lambda *a, **k: True)
    monkeypatch.setattr(cycle, "MIN_FREE_BYTES", 0)
    cache_file = tmp_path / "ledgermind-hook"
    cache_file.write_text("dummy\n", encoding="utf-8")
    monkeypatch.setattr(
        cycle, "ledgermind_cache_paths", lambda: [("hook_binary", cache_file)]
    )
    return fake


def _plans(tmp_path, env_root, label="test-cycle"):
    return cycle.build_plans(label, tmp_path / "runs", env_root)


def _argv_main(tmp_path, env_root, *extra):
    return [
        "--runs-root",
        str(tmp_path / "runs"),
        "--env-root",
        str(env_root),
        "--cycle-label",
        "test-cycle",
        *extra,
    ]


# ---------------------------------------------------------------------------
# Step table + effective-config generation
# ---------------------------------------------------------------------------


def test_step_table_matches_valid_arms_and_precedent_pythons(tmp_path, env_root):
    plans = _plans(tmp_path, env_root)
    assert len(plans) == 16
    assert sum(p.expected_bundles for p in plans) == 18
    flat_arms: list[str] = []
    for plan in plans:
        scenario = json.loads(plan.scenario_path.read_text(encoding="utf-8"))
        flat_arms.extend(scenario["arms"])
    assert flat_arms == list(VALID_ARMS)

    by_id = {p.step_id: p for p in plans}
    # mem0: the repo .venv; baselines & friends: system python3 (absolute).
    assert by_id["mem0"].python_path == str(ROOT / ".venv" / "bin" / "python")
    assert Path(by_id["baselines"].python_path).is_absolute()
    # Dedicated venvs under the env root.
    assert by_id["memobase"].python_path.endswith("venvs/memobase/bin/python")
    assert by_id["graphiti"].python_path.endswith("venvs/graphiti/bin/python")
    assert by_id["langmem"].python_path.endswith("venvs/langmem/bin/python")
    assert by_id["mnemocore"].python_path.endswith("venvs/mnemocore/bin/python")
    # env.sh wrappers exactly where the recorded cycle2-v8 commands used them.
    for step_id in (
        "claude_mem",
        "honcho",
        "letta",
        "supermemory",
        "graphiti",
        "loom",
        "kyb_journal",
    ):
        assert by_id[step_id].needs_env, step_id
        assert by_id[step_id].env_sh == env_root.resolve() / "env.sh"
    for step_id in (
        "baselines",
        "mem0",
        "ledgermind",
        "reme",
        "hindsight",
        "cognee",
        "memobase",
        "langmem",
        "mnemocore",
    ):
        assert not by_id[step_id].needs_env, step_id
    # Claude Mem's out token is hyphenated, as in the recorded dirs.
    assert by_id["claude_mem"].out_dir.name == (
        "session-actions-all-claude-mem-test-cycle"
    )
    assert by_id["baselines"].expected_bundles == 3


def test_effective_config_cap_out_dir_and_shipped_file_untouched(tmp_path, env_root):
    shipped = ROOT / "configs" / "scenarios" / "all-cognee.json"
    before = shipped.read_bytes()
    scenario = json.loads(before)
    assert scenario["budget_cap_usd"] == 10.0  # shipped cap differs

    effective = cycle.build_effective_config(
        scenario, tmp_path / "runs" / "session-actions-all-cognee-test-cycle"
    )
    assert effective["budget_cap_usd"] == 3.0
    out = Path(effective["out_dir"])
    assert out.is_absolute()
    assert out == (tmp_path / "runs" / "session-actions-all-cognee-test-cycle")
    assert effective["out_dir"] != scenario["out_dir"]
    assert effective["cognee_file"] == str(ROOT / "configs" / "cognee.json")
    assert effective["provider_file"] == str(ROOT / "configs" / "provider.json")
    # The shipped dict and file are untouched by the pure transform.
    assert scenario["budget_cap_usd"] == 10.0
    assert shipped.read_bytes() == before

    # The on-disk generation (cognee + supermemory clone) leaves shipped
    # files byte-identical too.
    supermemory_before = (ROOT / "configs" / "supermemory.json").read_bytes()
    plans = {p.step_id: p for p in _plans(tmp_path, env_root)}
    cognee_path = cycle.generate_step_config(plans["cognee"], tmp_path / "cfgs")
    on_disk = json.loads(cognee_path.read_text(encoding="utf-8"))
    assert on_disk["budget_cap_usd"] == 3.0
    assert Path(on_disk["out_dir"]).is_absolute()
    sm_path = cycle.generate_step_config(plans["supermemory"], tmp_path / "cfgs")
    sm_config = json.loads(sm_path.read_text(encoding="utf-8"))
    sidecar = Path(sm_config["supermemory_file"])
    assert sidecar.is_absolute() and sidecar.is_file()
    clone = json.loads(sidecar.read_text(encoding="utf-8"))
    assert clone["llm"]["api_key_token_file"] == cycle.SUPERMEMORY_TOKEN_FILE_REF
    assert shipped.read_bytes() == before
    assert (ROOT / "configs" / "supermemory.json").read_bytes() == supermemory_before


def test_supermemory_loopback_assert(monkeypatch):
    shipped = json.loads(cycle.SUPERMEMORY_SHIPPED.read_text(encoding="utf-8"))
    clone = cycle.build_supermemory_sidecar(shipped)
    cycle.assert_supermemory_loopback(clone)  # shipped clone -> passes
    cycle.assert_supermemory_loopback({"u": "http://127.0.0.1:9999/v1"})
    cycle.assert_supermemory_loopback({"llm": {"base_url": "http://localhost:4319/v1"}})

    def with_base_url(value):
        bad = copy.deepcopy(clone)
        bad["llm"]["base_url"] = value
        return bad

    # Ordinary hosted URL, upper-case scheme, and schemeless hosted
    # endpoint must all fail (the three documented bypasses).
    for value in (
        "https://example.com/v1",
        "HTTPS://api.supermemory.ai/v1",
        "api.supermemory.ai/v1",
        "supermemory.ai",
    ):
        with pytest.raises(ValueError, match="loopback"):
            cycle.assert_supermemory_loopback(with_base_url(value))

    # A bare placeholder hides the host until expansion: with the env
    # var pointing at a hosted endpoint it fails after expansion, and
    # unset it fails closed (loopback cannot be verified).
    monkeypatch.setenv("MEMROI_TEST_SUPERMEMORY_URL", "https://api.supermemory.ai/v1")
    with pytest.raises(ValueError, match="loopback"):
        cycle.assert_supermemory_loopback(
            with_base_url("${MEMROI_TEST_SUPERMEMORY_URL}")
        )
    monkeypatch.delenv("MEMROI_TEST_SUPERMEMORY_URL")
    with pytest.raises(ValueError, match="unresolved"):
        cycle.assert_supermemory_loopback(
            with_base_url("${MEMROI_TEST_SUPERMEMORY_URL}")
        )
    # The same placeholder expanded to loopback passes.
    monkeypatch.setenv("MEMROI_TEST_SUPERMEMORY_URL", "http://127.0.0.1:4319/v1")
    cycle.assert_supermemory_loopback(with_base_url("${MEMROI_TEST_SUPERMEMORY_URL}"))


# ---------------------------------------------------------------------------
# argv construction (regression: absolute paths, cwd=ROOT, from any cwd)
# ---------------------------------------------------------------------------


def test_argv_absolute_and_cwd_independent(
    tmp_path, env_root, monkeypatch, fake_process
):
    plans = {p.step_id: p for p in _plans(tmp_path, env_root)}
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    config_abs = tmp_path / "cfgs" / "letta.json"
    # env.sh step: bash wrapper with paths only, never a shell string
    # carrying values.
    letta_argv = cycle.runner_argv(plans["letta"], config_abs)
    assert letta_argv[0] == "/bin/bash"
    assert letta_argv[1] == "-c"
    assert letta_argv[2] == 'source "$0"; exec "$@"'
    assert letta_argv[3] == str(env_root.resolve() / "env.sh")
    assert letta_argv[4] == plans["letta"].python_path
    assert letta_argv[5] == "-u"
    assert letta_argv[6] == str(cycle.RUNNER)
    assert Path(letta_argv[6]).is_absolute()
    assert letta_argv[8] == str(config_abs)
    # plain step: direct argv, runner path absolute.
    base_argv = cycle.runner_argv(plans["baselines"], config_abs)
    assert base_argv[2] == str(cycle.RUNNER)
    assert all(
        Path(p).is_absolute() for p in (base_argv[0], base_argv[2], base_argv[4])
    )

    # Audit/digest stages on a fixture bundle, invoked from a foreign cwd:
    # tools are still found (absolute).  Publish is the one exception to
    # cwd=ROOT: it runs with cwd=runs_root and a *relative* bundle
    # argument so the registry id stays runs-root-relative; verify runs
    # with cwd=ROOT and the absolute bundle path.  Regression coverage
    # for both the cycle2-v8 relative-tool bug and the absolute-id bug.
    runs_root = tmp_path / "runs"
    bundle = make_bundle(runs_root / "out" / "run" / "no_memory", "no_memory")
    step = {"bundles": [cycle._new_bundle_entry(bundle)]}
    assert cycle.run_digest_stage(step, runs_root=runs_root) is None
    assert step["bundles"][0]["digest_ok"] is True
    assert len(fake_process.calls) == 2
    publish_call, verify_call = fake_process.calls
    assert publish_call["cwd"] == runs_root.resolve()
    assert publish_call["argv"][2] == "publish"
    assert "--replace" not in publish_call["argv"]
    assert publish_call["argv"][-1] == "out/run/no_memory"
    assert not Path(publish_call["argv"][-1]).is_absolute()
    assert verify_call["cwd"] == ROOT
    assert verify_call["argv"][-1] == str(bundle.resolve())
    for call in fake_process.calls:
        tool_argv = call["argv"]
        assert Path(tool_argv[1]).is_absolute()
        assert Path(tool_argv[1]).parent == ROOT / "tools"
    audit = cycle.audit_argv(bundle)
    assert audit[1] == str(cycle.AUDIT_TOOL)
    assert audit[3] == "--data-dir" and audit[4] == str(cycle.DATA_DIR)
    publish = cycle.digest_publish_argv(bundle, runs_root)
    assert publish[2] == "publish" and "--replace" not in publish
    assert publish[-1] == "out/run/no_memory"
    verify = cycle.digest_verify_argv(bundle)
    assert verify[2] == "verify" and verify[-1] == str(bundle.resolve())


# ---------------------------------------------------------------------------
# Bundle discovery + gates G4/G5/G6 on synthetic bundles
# ---------------------------------------------------------------------------


def test_discover_bundles_counts(tmp_path, env_root, fake_process):
    plans = {p.step_id: p for p in _plans(tmp_path, env_root)}
    base_plan = plans["baselines"]
    run_dir = base_plan.out_dir / "all-live-baselines"
    arms = ["no_memory", "raw_history", "sqlite_fts5"]
    for arm in arms:
        make_bundle(run_dir / arm, arm)
    found = cycle.discover_bundles(base_plan.out_dir)
    assert [p.name for p in found] == arms
    step = {"bundles": []}
    assert cycle.evaluate_existing_bundles(base_plan, step) is None
    assert [e["audit_ok"] for e in step["bundles"]] == [True, True, True]

    # One extra bundle -> G2 failure; one missing -> G2 failure.
    make_bundle(run_dir / "extra_arm", "extra_arm")
    failure = cycle.evaluate_existing_bundles(base_plan, {"bundles": []})
    assert failure is not None and failure[0] == "G2"
    (run_dir / "extra_arm" / "manifest.json").unlink()
    (run_dir / "raw_history" / "manifest.json").unlink()
    failure = cycle.evaluate_existing_bundles(base_plan, {"bundles": []})
    assert failure is not None and failure[0] == "G2"

    # A single-arm invocation discovers exactly 1.
    mem0_plan = plans["mem0"]
    make_bundle(mem0_plan.out_dir / "all-live-mem0" / "mem0_oss", "mem0_oss")
    assert len(cycle.discover_bundles(mem0_plan.out_dir)) == 1
    assert cycle.evaluate_existing_bundles(mem0_plan, {"bundles": []}) is None

    # Arm-internal manifests deeper than <out>/<run>/<arm>/ are not
    # bundles (Letta stores per-conversation manifests under
    # letta_work/families/…/conversations/; a recursive search would
    # count them and fail G2 on a healthy letta run).
    letta_plan = plans["letta"]
    make_bundle(letta_plan.out_dir / "all-live-letta" / "letta", "letta")
    internal = (
        letta_plan.out_dir
        / "all-live-letta"
        / "letta_work"
        / "families"
        / "memroi-lt-x-E1"
        / "letta-home"
        / "lc-local-backend"
        / "conversations"
        / "conv-1"
    )
    internal.mkdir(parents=True)
    (internal / "manifest.json").write_text('{"internal": true}\n', encoding="utf-8")
    assert cycle.discover_bundles(letta_plan.out_dir) == [
        letta_plan.out_dir / "all-live-letta" / "letta"
    ]
    assert cycle.evaluate_existing_bundles(letta_plan, {"bundles": []}) is None


def test_gates_g4_g5_g6_each_fail_independently(tmp_path):
    valid = _metrics("mem0_oss")
    bundle = make_bundle(tmp_path / "run" / "mem0_oss", "mem0_oss")
    assert cycle.check_protocol({"protocol_version": ACTION_PROTOCOL_VERSION}) is None
    error = cycle.check_protocol({"protocol_version": ACTION_PROTOCOL_VERSION + 1})
    assert error is not None and "protocol_version" in error
    assert cycle.check_metrics(valid) == (0, None)
    complete, booked, error, info = cycle.check_cost(bundle, valid)
    assert (complete, booked, error) == (True, 0.01, None)
    assert info["cost_complete"] is True
    assert info["cost_gate_via"] == "cost_complete"

    broken = _metrics("mem0_oss", broken=2)
    broken_count, error = cycle.check_metrics(broken)
    assert broken_count == 2 and error is not None and "broken" in error

    short_probes = _metrics("mem0_oss", probes_total=23)
    _count, error = cycle.check_metrics(short_probes)
    assert error is not None and "probes_total" in error

    short_fields = _metrics("mem0_oss", fields_total=109)
    _count, error = cycle.check_metrics(short_fields)
    assert error is not None and "fields_total" in error

    # Metered but metering incomplete, with no memory ledger to
    # simulate: cost_complete is false *and* total_simulated_usd is
    # None (memory simulation incomplete), so the simulated G6 path
    # must not rescue it. (An ``unmetered_extraction`` status has no
    # metered leg, hence a trivially complete memory block and a
    # present total -- it would now pass via simulation by design.)
    unmetered = _metrics("mem0_oss", cost_status="metered_proxy")
    bad_bundle = make_bundle(
        tmp_path / "run2" / "mem0_oss", "mem0_oss", cost_status="metered_proxy"
    )
    complete, _booked, error, info = cycle.check_cost(bad_bundle, unmetered)
    assert complete is False and error is not None and "cost_complete" in error
    assert info["cost_complete"] is False
    assert info["cost_gate_via"] is None
    assert info["total_simulated_usd"] is None
    assert info["memory_cache_cost_complete"] is False


def test_check_cost_summarize_exception_is_clean_g6_failure(
    tmp_path, env_root, monkeypatch, fake_process
):
    # A summarize_run failure on a broken/foreign bundle must surface as
    # a G6 gate failure, not propagate as a traceback (which stranded
    # the step in state=running).
    bundle = make_bundle(tmp_path / "run" / "mem0_oss", "mem0_oss")
    metrics = _metrics("mem0_oss")

    def boom(_run_dir):
        raise RuntimeError("synthetic summarize boom")

    monkeypatch.setattr(cycle, "summarize_run", boom)
    complete, booked, error, info = cycle.check_cost(bundle, metrics)
    assert complete is False
    assert booked == 0.01  # metrics costs.cost_usd, still recorded
    assert error is not None and "cost evaluation failed" in error
    assert "RuntimeError" in error
    assert info["cost_complete"] is False
    assert info["cost_gate_via"] is None

    # At the gate-evaluation level the same failure is stage G6.
    plans = {p.step_id: p for p in _plans(tmp_path, env_root)}
    mem0_plan = plans["mem0"]
    moved = make_bundle(mem0_plan.out_dir / "all-live-mem0" / "mem0_oss", "mem0_oss")
    assert moved.is_dir()
    failure = cycle.evaluate_existing_bundles(mem0_plan, {"bundles": []})
    assert (
        failure is not None and failure[0] == "G6" and "cost evaluation" in failure[1]
    )


def _simulated_row(**overrides):
    row = {
        "arm": "mem0_oss",
        "cost_complete": False,
        "cost_usd": 0.01,
        "memory_cost_status": "metered_incomplete",
        "total_simulated_usd": 0.02,
        "memory_cache_cost": {
            "complete": True,
            "simulated_usd": 0.005,
            "no_cache_usd": 0.007,
            "actual_usd": 0.01,
        },
        "memory_cache": {"cached_share": 0.42},
    }
    row.update(overrides)
    return row


def test_check_cost_passes_on_complete_simulation_with_disclosure(
    tmp_path, monkeypatch
):
    bundle = make_bundle(tmp_path / "run" / "mem0_oss", "mem0_oss")
    metrics = _metrics("mem0_oss")
    monkeypatch.setattr(
        cycle, "summarize_run", lambda _run_dir: {"arms": [_simulated_row()]}
    )
    passed, booked, error, info = cycle.check_cost(bundle, metrics)
    assert passed is True
    assert error is None
    assert booked == 0.01
    # Factual disclosure is preserved next to the simulated pass.
    assert info["cost_complete"] is False
    assert info["cost_gate_via"] == "simulated"
    assert info["total_simulated_usd"] == 0.02
    assert info["memory_cache_cost_complete"] is True
    assert info["memory_simulated_usd"] == 0.005
    assert info["memory_no_cache_usd"] == 0.007
    assert info["memory_actual_usd"] == 0.01
    assert info["memory_cached_share"] == 0.42


def test_check_cost_fails_when_simulation_incomplete(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path / "run" / "mem0_oss", "mem0_oss")
    metrics = _metrics("mem0_oss")
    row = _simulated_row(
        total_simulated_usd=None,
        memory_cache_cost={
            "complete": False,
            "simulated_usd": None,
            "no_cache_usd": None,
            "actual_usd": 0.01,
        },
    )
    monkeypatch.setattr(cycle, "summarize_run", lambda _run_dir: {"arms": [row]})
    passed, _booked, error, info = cycle.check_cost(bundle, metrics)
    assert passed is False
    assert info["cost_gate_via"] is None
    assert info["cost_complete"] is False
    assert info["memory_cache_cost_complete"] is False
    assert info["total_simulated_usd"] is None
    assert error is not None
    assert "cost_complete" in error
    assert "memory_cache_cost.complete" in error
    assert "total_simulated_usd" in error


def test_check_cost_fails_when_memory_complete_but_total_missing(tmp_path, monkeypatch):
    # Conjunction: a complete memory simulation alone is not enough
    # without the agent leg's total.
    bundle = make_bundle(tmp_path / "run" / "mem0_oss", "mem0_oss")
    metrics = _metrics("mem0_oss")
    monkeypatch.setattr(
        cycle,
        "summarize_run",
        lambda _run_dir: {"arms": [_simulated_row(total_simulated_usd=None)]},
    )
    passed, _booked, error, info = cycle.check_cost(bundle, metrics)
    assert passed is False
    assert info["cost_gate_via"] is None
    assert info["memory_cache_cost_complete"] is True
    assert info["total_simulated_usd"] is None
    assert error is not None and "total_simulated_usd" in error


def test_evaluate_g6_simulated_pass_discloses_factual_cost_complete(
    tmp_path, env_root, monkeypatch, fake_process
):
    plans = {p.step_id: p for p in _plans(tmp_path, env_root)}
    mem0_plan = plans["mem0"]
    make_bundle(mem0_plan.out_dir / "all-live-mem0" / "mem0_oss", "mem0_oss")
    monkeypatch.setattr(
        cycle, "summarize_run", lambda _run_dir: {"arms": [_simulated_row()]}
    )
    step: dict = {"bundles": []}
    assert cycle.evaluate_existing_bundles(mem0_plan, step) is None
    (entry,) = step["bundles"]
    assert entry["cost_complete"] is False
    assert entry["cost_gate_via"] == "simulated"
    assert entry["cost_booked"] == 0.01
    assert entry["total_simulated_usd"] == 0.02
    assert entry["memory_cache_cost_complete"] is True
    assert entry["memory_simulated_usd"] == 0.005
    assert entry["memory_no_cache_usd"] == 0.007
    assert entry["memory_actual_usd"] == 0.01
    assert entry["memory_cached_share"] == 0.42


def test_default_label_is_cycle3_v9(tmp_path, env_root, capsys):
    assert cycle.DEFAULT_LABEL == "cycle3-v9"
    plans = _plans(tmp_path, env_root, label=cycle.DEFAULT_LABEL)
    assert plans and all("cycle3-v9" in p.out_dir.name for p in plans)
    # The CLI default (no --cycle-label) plans the same label and the
    # derived state dir name carries it too.
    rc = cycle.main(
        [
            "--runs-root",
            str(tmp_path / "runs"),
            "--env-root",
            str(env_root),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "cycle3-v9" in out
    assert f"_cycle-{cycle.DEFAULT_LABEL}-state" == "_cycle-cycle3-v9-state"


def test_digest_publish_relative_id_real_subprocess(tmp_path):
    # B1 integration proof with REAL subprocesses against a tmp registry
    # (the committed registry is never touched): publish writes the
    # canonical runs-root-relative id, verify by absolute path passes,
    # re-publish is a no-op (no duplicate/conflict), and a corrupted
    # relocated copy fails verification.
    import shutil

    runs_root = tmp_path / "runs"
    bundle = make_bundle(
        runs_root / "session-actions-all-mem0-cycle3-v9" / "all-live-mem0" / "mem0_oss",
        "mem0_oss",
    )
    registry = tmp_path / "registry.json"
    step = {"bundles": [cycle._new_bundle_entry(bundle)]}

    assert cycle.run_digest_stage(step, runs_root=runs_root, registry=registry) is None
    assert step["bundles"][0]["digest_ok"] is True
    data = json.loads(registry.read_text(encoding="utf-8"))
    assert [e["bundle"] for e in data["bundles"]] == [
        "session-actions-all-mem0-cycle3-v9/all-live-mem0/mem0_oss"
    ]

    # Verify by absolute path from the repo root (real subprocess).
    rc, _out = cycle.run_process(
        cycle.digest_verify_argv(bundle, registry=registry), cwd=cycle.ROOT
    )
    assert rc == 0

    # Re-publish of the identical bundle: no duplicate, no conflict.
    assert cycle.run_digest_stage(step, runs_root=runs_root, registry=registry) is None
    data = json.loads(registry.read_text(encoding="utf-8"))
    assert len(data["bundles"]) == 1

    # Relocating the bundle under a different root still verifies by
    # absolute path (relative id suffix-matches); corrupting a file in
    # the relocated copy then fails verification.
    relocated = (
        tmp_path
        / "elsewhere"
        / "session-actions-all-mem0-cycle3-v9"
        / "all-live-mem0"
        / "mem0_oss"
    )
    shutil.copytree(bundle, relocated)
    rc, _out = cycle.run_process(
        cycle.digest_verify_argv(relocated, registry=registry), cwd=cycle.ROOT
    )
    assert rc == 0
    calls = relocated / "calls.jsonl"
    calls.write_bytes(calls.read_bytes() + b"x")
    rc, _out = cycle.run_process(
        cycle.digest_verify_argv(relocated, registry=registry), cwd=cycle.ROOT
    )
    assert rc != 0


# ---------------------------------------------------------------------------
# State roundtrip, dry-run, preflight refusal, fresh/resume behaviour
# ---------------------------------------------------------------------------


def test_state_roundtrip(tmp_path, env_root):
    plans = _plans(tmp_path, env_root)
    state = cycle.new_state("test-cycle", plans)
    state["steps"][0]["bundles"] = [cycle._new_bundle_entry(tmp_path / "b")]
    path = tmp_path / "_cycle-test-cycle-state" / "state.json"
    cycle.save_state(path, state)
    assert cycle.load_state(path) == state
    assert not (path.with_name("state.json.tmp")).exists()
    step_keys = {
        "id",
        "out_dir",
        "status",
        "stage_failed",
        "rc",
        "bundles",
        "started_at",
        "finished_at",
        "error",
    }
    assert set(state["steps"][0]) == step_keys
    bundle_keys = {
        "path",
        "protocol_version",
        "broken_probes",
        "probes_total",
        "fields_correct",
        "fields_total",
        "cost_booked",
        "cost_complete",
        "cost_gate_via",
        "total_simulated_usd",
        "memory_cache_cost_complete",
        "memory_simulated_usd",
        "memory_no_cache_usd",
        "memory_actual_usd",
        "memory_cached_share",
        "audit_ok",
        "digest_ok",
    }
    assert set(state["steps"][0]["bundles"][0]) == bundle_keys


def test_dry_run_creates_nothing(tmp_path, env_root, monkeypatch, capsys):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    runs = tmp_path / "runs"
    rc = cycle.main(_argv_main(tmp_path, env_root, "--dry-run"))
    assert rc == 0
    out = capsys.readouterr().out
    assert "16 invocations / 18 arms" in out
    assert str(ROOT / "configs" / "scenarios" / "all-baselines.json") in out
    assert not runs.exists()


def test_preflight_refuses_existing_out_dir_without_state(tmp_path, env_root):
    plans = _plans(tmp_path, env_root)
    plans[0].out_dir.mkdir(parents=True)
    failures, _lines = cycle.run_preflight(
        plans,
        tmp_path / "cfgs",
        check_services=False,
        validate_configs=False,
        check_disk=False,
    )
    assert any("baselines" in f and "out_dir already exists" in f for f in failures)
    # Covered by a complete state record -> that failure disappears.
    covered = {"baselines": {"status": "complete", "stage_failed": None}}
    failures, _lines = cycle.run_preflight(
        plans,
        tmp_path / "cfgs",
        state_by_id=covered,
        check_services=False,
        validate_configs=False,
        check_disk=False,
    )
    assert not any("out_dir already exists" in f for f in failures)


def test_preflight_only_cli_writes_no_state(tmp_path, env_root, fake_process):
    rc = cycle.main(_argv_main(tmp_path, env_root, "--preflight-only"))
    assert rc == 0
    assert not (tmp_path / "runs").exists()
    # Validation ran through the fake (per-step python), nothing launched.
    assert fake_process.runner_calls() == []


def test_fresh_chain_completes_and_publishes(tmp_path, env_root, fake_process, capsys):
    rc = cycle.main(_argv_main(tmp_path, env_root))
    assert rc == 0
    state_path = tmp_path / "runs" / "_cycle-test-cycle-state" / "state.json"
    state = cycle.load_state(state_path)
    assert {s["status"] for s in state["steps"]} == {"complete"}
    assert len(fake_process.runner_calls()) == 16
    # 18 bundles published + verified exactly once each.
    assert len(fake_process.digest_calls("publish")) == 18
    assert len(fake_process.digest_calls("verify")) == 18
    for step in state["steps"]:
        assert step["rc"] == 0 and step["stage_failed"] is None
        for entry in step["bundles"]:
            assert entry["audit_ok"] and entry["digest_ok"]
            assert entry["cost_complete"] is True
            assert entry["cost_gate_via"] == "cost_complete"


def test_fresh_refuses_existing_state_without_resume(tmp_path, env_root, fake_process):
    work_dir = tmp_path / "runs" / "_cycle-test-cycle-state"
    cycle.save_state(
        work_dir / "state.json",
        cycle.new_state("test-cycle", _plans(tmp_path, env_root)),
    )
    rc = cycle.main(_argv_main(tmp_path, env_root))
    assert rc == 1
    assert fake_process.runner_calls() == []


def test_resume_skips_complete_and_retries_only_digest_of_g7(
    tmp_path, env_root, fake_process
):
    plans = _plans(tmp_path, env_root)
    by_id = {p.step_id: p for p in plans}
    state = cycle.new_state("test-cycle", plans)
    steps = {s["id"]: s for s in state["steps"]}
    # baselines: complete on disk (3 bundles), digest already published.
    for arm in ("no_memory", "raw_history", "sqlite_fts5"):
        bundle = make_bundle(
            by_id["baselines"].out_dir / "all-live-baselines" / arm, arm
        )
        steps["baselines"]["bundles"].append(cycle._new_bundle_entry(bundle))
    steps["baselines"]["status"] = "complete"
    steps["baselines"]["rc"] = 0
    # mem0: G1-G6 passed earlier, failed only at G7.
    mem0_bundle = make_bundle(
        by_id["mem0"].out_dir / "all-live-mem0" / "mem0_oss", "mem0_oss"
    )
    steps["mem0"]["bundles"] = [cycle._new_bundle_entry(mem0_bundle)]
    steps["mem0"]["status"] = "failed"
    steps["mem0"]["stage_failed"] = "G7"
    steps["mem0"]["rc"] = 0
    work_dir = tmp_path / "runs" / "_cycle-test-cycle-state"
    cycle.save_state(work_dir / "state.json", state)

    rc = cycle.main(_argv_main(tmp_path, env_root, "--resume"))
    assert rc == 0
    runner_configs = [
        Path(c["argv"][c["argv"].index("--config") + 1]).name
        for c in fake_process.runner_calls()
    ]
    # Baselines and mem0 runners were NOT rerun; the other 14 steps ran.
    assert "baselines.json" not in runner_configs
    assert "mem0.json" not in runner_configs
    assert len(runner_configs) == 14
    publish_bundles = [c["argv"][-1] for c in fake_process.digest_calls("publish")]
    # Publish ids are runs-root-relative, never absolute.
    assert (
        "session-actions-all-mem0-test-cycle/all-live-mem0/mem0_oss" in publish_bundles
    )
    assert not any(Path(b).is_absolute() for b in publish_bundles)
    assert not any("all-live-baselines" in b for b in publish_bundles)
    final = cycle.load_state(work_dir / "state.json")
    assert {s["status"] for s in final["steps"]} == {"complete"}


def test_resume_skips_owner_skipped_step_without_launching(
    tmp_path, env_root, fake_process, capsys
):
    # A step recorded status="skipped" (skipped-by-owner) is never
    # launched on resume, is not a failure, and stays "skipped" (not
    # complete) in the final state/report.
    assert cycle._out_dir_covered({"status": "skipped"}) is True
    plans = _plans(tmp_path, env_root)
    state = cycle.new_state("test-cycle", plans)
    steps = {s["id"]: s for s in state["steps"]}
    steps["honcho"]["status"] = "skipped"
    steps["honcho"]["skip_reason"] = "owner decision: structural test"
    steps["honcho"]["attempts"] = 4
    work_dir = tmp_path / "runs" / "_cycle-test-cycle-state"
    cycle.save_state(work_dir / "state.json", state)

    rc = cycle.main(_argv_main(tmp_path, env_root, "--resume"))
    assert rc == 0
    runner_configs = [
        Path(c["argv"][c["argv"].index("--config") + 1]).name
        for c in fake_process.runner_calls()
    ]
    assert "honcho.json" not in runner_configs
    assert len(runner_configs) == 15
    out = capsys.readouterr().out
    assert "STEP honcho SKIP (skipped-by-owner" in out
    assert "1 skipped-by-owner" in out
    final = cycle.load_state(work_dir / "state.json")
    honcho = next(s for s in final["steps"] if s["id"] == "honcho")
    assert honcho["status"] == "skipped"
    assert honcho["skip_reason"] == "owner decision: structural test"
    others = [s for s in final["steps"] if s["id"] != "honcho"]
    assert {s["status"] for s in others} == {"complete"}


def test_resume_follows_state_step_order(tmp_path, env_root, fake_process):
    # On --resume the order recorded in state.json governs: a step
    # moved last by the operator (deferred to the end of the queue)
    # runs last, not in built-in plan position.
    plans = _plans(tmp_path, env_root)
    state = cycle.new_state("test-cycle", plans)
    honcho = next(s for s in state["steps"] if s["id"] == "honcho")
    state["steps"].remove(honcho)
    state["steps"].append(honcho)
    work_dir = tmp_path / "runs" / "_cycle-test-cycle-state"
    cycle.save_state(work_dir / "state.json", state)

    rc = cycle.main(_argv_main(tmp_path, env_root, "--resume"))
    assert rc == 0
    runner_configs = [
        Path(c["argv"][c["argv"].index("--config") + 1]).name
        for c in fake_process.runner_calls()
    ]
    assert runner_configs[-1] == "honcho.json"
    assert runner_configs[-2] == "kyb_journal.json"
    assert len(runner_configs) == 16


@pytest.mark.parametrize(
    "status,stage", [("failed", "G1"), ("failed", "G5"), ("interrupted", None)]
)
def test_resume_stops_on_non_g7_failure(
    tmp_path, env_root, fake_process, status, stage
):
    plans = _plans(tmp_path, env_root)
    state = cycle.new_state("test-cycle", plans)
    first = state["steps"][0]
    first["status"] = status
    first["stage_failed"] = stage
    first["rc"] = 1 if stage else None
    work_dir = tmp_path / "runs" / "_cycle-test-cycle-state"
    cycle.save_state(work_dir / "state.json", state)
    rc = cycle.main(_argv_main(tmp_path, env_root, "--resume"))
    assert rc == 1
    assert fake_process.runner_calls() == []


def test_keyboard_interrupt_marks_step_and_exits_130(tmp_path, env_root, monkeypatch):
    fake = FakeProcess(interrupt_runner=True)
    monkeypatch.setattr(cycle, "run_process", fake)
    monkeypatch.setattr(cycle, "tcp_connectable", lambda *a, **k: True)
    monkeypatch.setattr(cycle, "MIN_FREE_BYTES", 0)
    cache_file = tmp_path / "cache"
    cache_file.write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(
        cycle, "ledgermind_cache_paths", lambda: [("hook_binary", cache_file)]
    )
    rc = cycle.main(_argv_main(tmp_path, env_root))
    assert rc == 130
    state = cycle.load_state(
        tmp_path / "runs" / "_cycle-test-cycle-state" / "state.json"
    )
    assert state["steps"][0]["status"] == "interrupted"
    assert state["steps"][1]["status"] == "pending"


def test_out_dir_appearing_after_preflight_stops_before_runner(
    tmp_path, env_root, monkeypatch
):
    # N4: an out_dir created between preflight and the step's launch
    # (the runner would otherwise mkdir exist_ok into it) stops the
    # chain before that step's runner starts; nothing is written there.
    fake = FakeProcess()
    plans = {
        p.step_id: p
        for p in cycle.build_plans("test-cycle", tmp_path / "runs", env_root)
    }

    def run(argv, *, cwd=cycle.ROOT, log_path=None):
        result = fake(argv, cwd=cwd, log_path=log_path)
        if str(cycle.RUNNER) in argv:
            config = Path(argv[argv.index("--config") + 1])
            if config.name == "baselines.json":
                # External actor creates the next step's out_dir after
                # its preflight already passed.
                plans["mem0"].out_dir.mkdir(parents=True, exist_ok=True)
        return result

    monkeypatch.setattr(cycle, "run_process", run)
    monkeypatch.setattr(cycle, "tcp_connectable", lambda *a, **k: True)
    monkeypatch.setattr(cycle, "MIN_FREE_BYTES", 0)
    cache_file = tmp_path / "cache"
    cache_file.write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(
        cycle, "ledgermind_cache_paths", lambda: [("hook_binary", cache_file)]
    )
    rc = cycle.main(_argv_main(tmp_path, env_root))
    assert rc == 1
    runner_configs = [
        Path(c["argv"][c["argv"].index("--config") + 1]).name
        for c in fake.runner_calls()
    ]
    assert runner_configs == ["baselines.json"]  # mem0 runner never started
    state = cycle.load_state(
        tmp_path / "runs" / "_cycle-test-cycle-state" / "state.json"
    )
    assert state["steps"][0]["status"] == "complete"
    mem0_state = state["steps"][1]
    assert mem0_state["status"] == "failed"
    assert mem0_state["stage_failed"] == "preflight"
    assert "out_dir appeared" in mem0_state["error"]
    assert list(plans["mem0"].out_dir.iterdir()) == []  # untouched
