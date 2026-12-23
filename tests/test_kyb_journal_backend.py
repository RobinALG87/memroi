"""Deterministic offline tests for the ``kyb_journal`` memory arm.

The backend always talks to a separate process, so the tests replace only the
binary (``fake_kyb_server.py``) and run the real command lines, payloads and
MCP client. The last test uses the pinned binary when it is installed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from harness import kyb_journal_backend
from harness.claude_mem_backend import plan_hook_events
from harness.kyb_journal_backend import (
    KYB_COMMIT,
    KYB_JOURNAL_TOOLS,
    KYB_VERSION,
    KybInstall,
    KybJournalBackend,
    validate_kyb_journal_config,
    verify_install,
)
from harness.mem0_oss_backend import MemoryBackendError
from harness.run_summary import arm_row
from harness.session_action_baselines import SessionActionError, verify_action_bundle
from tools import run_session_baselines as runner

pytestmark = pytest.mark.skipif(os.name == "nt", reason="KYB's journal needs Unix")

ROOT = Path(__file__).resolve().parents[1]
MINI = ROOT / "examples" / "mini-15-rounds"
FAKE = Path(__file__).with_name("fake_kyb_server.py")
SHIPPED = json.loads((ROOT / "configs" / "kyb_journal.json").read_text("utf-8"))


def _raw(tmp_path: Path, **limits: int) -> dict[str, Any]:
    raw = json.loads(json.dumps(SHIPPED))
    raw["source"]["root"] = str(tmp_path / "source")
    raw["model"]["root"] = str(tmp_path / "granite")
    raw["work_dir"] = str(tmp_path / "stores")
    raw["limits"].update(limits)
    return raw


def _install(tmp_path: Path, **behaviour: Any) -> KybInstall:
    settings = tmp_path / "behaviour.json"
    settings.write_text(json.dumps(behaviour), encoding="utf-8")
    binary = tmp_path / "kyb-server"
    binary.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "{settings}" "$@"\n',
        encoding="utf-8",
    )
    binary.chmod(0o755)
    return KybInstall(binary, tmp_path / "granite", binary_sha256="ab" * 32)


@pytest.fixture
def open_backend(tmp_path: Path) -> Any:
    """Open prepared backends on the fake binary and close them afterwards."""

    opened: list[KybJournalBackend] = []

    def _open(
        scenario_id: str = "K1",
        limits: dict[str, int] | None = None,
        shared: dict[str, Any] | None = None,
        **behaviour: Any,
    ) -> KybJournalBackend:
        backend = KybJournalBackend(
            validate_kyb_journal_config(_raw(tmp_path, **(limits or {}))),
            _install(tmp_path, **behaviour),
            scenario_id=scenario_id,
            run_token="run1",
            **(shared or {}),
        )
        backend.prepare()
        opened.append(backend)
        return backend

    yield _open
    for backend in opened:
        backend.close()


def _user(text: str, at: float | None = None) -> dict[str, Any]:
    return {
        "role": "user",
        "content": text,
        **({} if at is None else {"timestamp": at}),
    }


def _call(call_id: str, at: float | None = None) -> dict[str, Any]:
    function = {"name": "exec_command", "arguments": '{"cmd": "cat deploy.toml"}'}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": function}],
        **({} if at is None else {"timestamp": at}),
    }


def _result(call_id: str, text: str, at: float | None = None) -> dict[str, Any]:
    row = {"role": "tool", "tool_call_id": call_id, "content": text}
    return row if at is None else {**row, "timestamp": at}


def _reply(text: str, at: float | None = None) -> dict[str, Any]:
    return {**_user(text, at), "role": "assistant"}


def _segment(*messages: dict[str, Any], round_id: str = "K1-r1") -> dict[str, Any]:
    return {"round_id": round_id, "part": "full", "messages": list(messages)}


ROUND = _segment(
    _user("Which port does staging use?", 1764583200.9),
    _call("c1", 1764583201.0),
    _result("c1", "port = 8443", 1764583202.5),
    _reply("Staging listens on 8443.", 1764583203.0),
)


def _stored(backend: KybJournalBackend, name: str = "journal") -> list[dict[str, Any]]:
    text = (backend.repo_dir / ".git" / f"fake-{name}.jsonl").read_text("utf-8")
    return [json.loads(line) for line in text.splitlines()]


# -- configuration and install ----------------------------------------------


def test_shipped_config_pins_the_release_and_hides_host_paths(tmp_path: Path) -> None:
    here = validate_kyb_journal_config(_raw(tmp_path))
    there = validate_kyb_journal_config(_raw(tmp_path / "elsewhere"))
    assert here.source_dir != there.source_dir
    assert here.redacted_dict() == there.redacted_dict()
    view = here.redacted_dict()
    assert view["source"]["commit"] == KYB_COMMIT
    assert view["hook_events"] == ["UserPromptSubmit", "PostToolUse", "Stop"]
    assert (view["hook_timeout_s"], view["wait_timeout_s"]) == (10, 60)
    assert view["max_calls_per_probe"] == 8
    assert str(tmp_path) not in json.dumps(view)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(schema_version=True), "schema_version"),
        (lambda c: c.update(search_chars=1), "unknown keys: search_chars"),
        (lambda c: c.pop("source"), "source must be"),
        (lambda c: c["source"].update(commit="f" * 40), "source.commit"),
        (lambda c: c["source"].update(tag="v0.10.10"), "source.tag"),
        (lambda c: c["source"].update(root=" "), "source.root"),
        (lambda c: c["model"].update(name="other"), "model.name"),
        (
            lambda c: c["model"]["file_sha256"].update({"model.onnx": "0" * 64}),
            "model.file_sha256",
        ),
        (lambda c: c.update(work_dir=None), "work_dir"),
        (lambda c: c["limits"].update(max_hook_events_per_run=0), "positive integer"),
        (lambda c: c["limits"].update(tool_chars=1), "unknown keys: tool_chars"),
    ],
)
def test_config_is_strict(
    tmp_path: Path, change: Callable[[dict[str, Any]], Any], message: str
) -> None:
    raw = _raw(tmp_path)
    change(raw)
    with pytest.raises(SessionActionError, match=message):
        validate_kyb_journal_config(raw)


def _git(directory: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@localhost")
    done = subprocess.run(
        ["git", *identity, "-C", str(directory), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def test_verify_install_checks_commit_tree_binary_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = validate_kyb_journal_config(_raw(tmp_path))
    source, model = config.source_dir, config.model_dir
    source.mkdir()
    with pytest.raises(SessionActionError, match="no usable KYB checkout"):
        verify_install(config)

    _git(source, "init", "-q")
    (source / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
    _git(source, "add", "Cargo.toml")
    _git(source, "commit", "-q", "-m", "release")
    with pytest.raises(SessionActionError, match=f"expected {KYB_COMMIT}"):
        verify_install(config)
    head = _git(source, "rev-parse", "HEAD")
    monkeypatch.setattr(kyb_journal_backend, "KYB_COMMIT", head)

    with pytest.raises(SessionActionError, match="cargo build --release --locked"):
        verify_install(config)
    binary = source / "target" / "release" / "kyb-server"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"\x7fELF")
    binary.chmod(0o755)

    with pytest.raises(SessionActionError, match="model.onnx is missing"):
        verify_install(config)
    model.mkdir()
    for name in ("model.onnx", "tokenizer.json"):
        (model / name).write_bytes(b"weights")
    with pytest.raises(SessionActionError, match="does not match the pin"):
        verify_install(config)
    weights = kyb_journal_backend._sha256_file(model / "model.onnx")
    monkeypatch.setattr(
        kyb_journal_backend,
        "KYB_MODEL_SHA256",
        {"model.onnx": weights, "tokenizer.json": weights},
    )

    install = verify_install(config)
    assert install.binary == binary
    assert install.binary_sha256 == kyb_journal_backend._sha256_file(binary)

    (source / "Cargo.toml").write_text("[package]\nname = 'x'\n", encoding="utf-8")
    with pytest.raises(SessionActionError, match="local changes"):
        verify_install(config)


# -- replay and barrier -------------------------------------------------------


def test_replay_uses_the_shipped_hooks_with_recorded_times(
    open_backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Settings of the caller must not reach the pinned product.
    monkeypatch.setenv("KYB_JOURNAL_SEARCH_CHARS", "1")
    monkeypatch.setenv("KYB_JOURNAL_MODEL", "/elsewhere")
    monkeypatch.setenv("GIT_DIR", "/elsewhere")
    backend = open_backend()
    delta = backend.ingest_rounds([ROUND])
    rows = _stored(backend)
    assert [(r["agent"], r["event"], r["options"]) for r in rows] == [
        ("codex", "UserPromptSubmit", ["--at", "1764583200"]),
        ("codex", "PostToolUse", ["--at", "1764583202"]),
        ("codex", "Stop", ["--at", "1764583203"]),
    ]
    prompt, tool, stop = (r["payload"] for r in rows)
    assert prompt["prompt"] == "Which port does staging use?"
    assert tool["tool_name"] == "exec_command"
    assert "deploy.toml" in json.dumps(tool["tool_input"])
    assert tool["tool_response"] == "port = 8443"
    assert stop["last_assistant_message"] == "Staging listens on 8443."
    assert {r["payload"]["hook_event_name"] for r in rows} == {r["event"] for r in rows}
    assert {r["payload"]["cwd"] for r in rows} == {str(backend.repo_dir)}
    assert len({r["payload"]["session_id"] for r in rows}) == 1

    env = rows[0]["env"]
    kyb = {key for key in env if key.startswith(("KYB_", "GIT_"))}
    assert kyb == {"KYB_JOURNAL_MODEL", "GIT_CONFIG_NOSYSTEM"}
    assert env["KYB_JOURNAL_MODEL"] != "/elsewhere"
    assert env["HOME"] != os.environ.get("HOME") and env["TZ"] == "UTC"

    assert _stored(backend, "waits") == [{"options": ["--timeout", "60"], "events": 3}]
    assert (delta["user_prompts"], delta["tool_uses"], delta["stops"]) == (1, 1, 1)
    assert (delta["events"], delta["recorded_times"]) == (3, 3)
    assert delta["error"] is None


def test_logical_clock_events_carry_no_invented_time(open_backend: Any) -> None:
    backend = open_backend()
    delta = backend.ingest_rounds([_segment(_user("hello"), _reply("hi"))])
    assert [row["options"] for row in _stored(backend)] == [[], []]
    assert (delta["recorded_times"], delta["run_clock_times"]) == (0, 2)


def test_a_call_cut_by_a_checkpoint_is_stored_with_its_result(
    open_backend: Any,
) -> None:
    backend = open_backend()
    first = backend.ingest_rounds([_segment(_user("check the port"), _call("c9"))])
    assert first["events"] == 1
    second = backend.ingest_rounds([_segment(_result("c9", "port = 9443"))])
    assert (second["events"], second["tool_uses"]) == (1, 1)
    assert _stored(backend)[1]["payload"]["tool_response"] == "port = 9443"
    # A probe without new history still waits for the journal again.
    third = backend.ingest_rounds([])
    assert (third["events"], third["waits"]) == (0, 1)
    assert [row["events"] for row in _stored(backend, "waits")] == [1, 2, 2]


def test_every_run_uses_the_same_session_id_and_a_fresh_repository(
    tmp_path: Path,
) -> None:
    config = validate_kyb_journal_config(_raw(tmp_path))
    sessions, repos = set(), set()
    for token in ("run1", "run2"):
        backend = KybJournalBackend(
            config, _install(tmp_path), scenario_id="K1", run_token=token
        )
        backend.prepare()
        backend.ingest_rounds([ROUND])
        assert len(_stored(backend)) == 3
        sessions.add(_stored(backend)[0]["payload"]["session_id"])
        repos.add(backend.repo_dir)
        assert _git(backend.repo_dir, "rev-list", "--count", "HEAD") == "1"
        backend.close()
    assert (len(sessions), len(repos)) == (1, 2)


@pytest.mark.parametrize(
    ("behaviour", "message"),
    [
        ({"wait_report": {"ready": False}}, "ready=False"),
        ({"wait_report": {"ready": 1}}, "ready=1"),
        ({"wait_report": {"pending": 2}}, r"pending=2 \(expected 0\)"),
        ({"wait_report": {"skipped": 1}}, r"skipped=1 \(expected 0\)"),
        ({"wait_report": {"skipped": None}}, "skipped=None"),
        ({"hook_loses": "PostToolUse"}, r"events=2 \(expected 3\)"),
        ({"wait_report": {"events": 4}}, r"events=4 \(expected 3\)"),
        ({"wait_fails": True}, "exited 2: kyb journal: journal wait timed out"),
        ({"wait_prints": "ready"}, "no JSON"),
        ({"wait_prints": "[]"}, "no JSON object"),
        ({"hook_fails": "Stop"}, "Stop hook exited 1: cannot write <run_dir>"),
    ],
)
def test_an_incomplete_journal_fails_the_stage(
    open_backend: Any, behaviour: dict[str, Any], message: str
) -> None:
    backend = open_backend(**behaviour)
    with pytest.raises(MemoryBackendError, match=message) as caught:
        backend.ingest_rounds([ROUND])
    assert str(backend.repo_dir) not in str(caught.value)
    assert backend.stats()["error"] == str(caught.value)
    for probe in (lambda: backend.recall("port"), backend.probe_tools):
        with pytest.raises(MemoryBackendError, match="before journal wait passed"):
            probe()


def test_a_hook_over_the_shipped_timeout_fails_the_stage(
    open_backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kyb_journal_backend, "HOOK_TIMEOUT_S", 1)
    backend = open_backend(hook_hangs="UserPromptSubmit")
    with pytest.raises(MemoryBackendError, match="hook timed out after 1 s"):
        backend.ingest_rounds([ROUND])
    assert backend.stats()["hook_failures"] == 1


def test_event_caps_stop_a_family_and_a_run(open_backend: Any) -> None:
    family = open_backend("K1", limits={"max_hook_events_per_family": 2})
    with pytest.raises(MemoryBackendError, match="per_family limit"):
        family.ingest_rounds([ROUND])
    assert len(_stored(family)) == 2

    shared = {"run_counter": {"events": 0}}
    limits = {"max_hook_events_per_run": 4}
    open_backend("K2", limits, shared).ingest_rounds([ROUND])
    with pytest.raises(MemoryBackendError, match="per_run limit"):
        open_backend("K3", limits, shared).ingest_rounds([ROUND])
    assert shared["run_counter"] == {"events": 4}


def test_families_replay_one_stage_at_a_time(open_backend: Any) -> None:
    shared = {"ingest_lock": threading.Lock()}
    backends = [
        open_backend(name, shared=shared, one_at_a_time=True) for name in ("K1", "K2")
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        # The fake hook fails when another family's hook is still running.
        deltas = list(pool.map(lambda b: b.ingest_rounds([ROUND]), backends))
    assert [delta["events"] for delta in deltas] == [3, 3]


# -- probe tools --------------------------------------------------------------


def test_probe_reads_with_the_five_shipped_tools(open_backend: Any) -> None:
    backend = open_backend()
    backend.ingest_rounds([ROUND])
    memory = backend.recall("Which port?")
    assert (memory.text, memory.tokens) == ("", 0)
    assert memory.diagnostics["injected"] is False

    tools = backend.probe_tools()
    assert tools.names == frozenset(KYB_JOURNAL_TOOLS)
    assert tools.max_calls == 8
    descriptions = {d["function"]["name"]: d["function"] for d in tools.definitions}
    assert descriptions["journal_search"]["description"] == "Fake journal_search."
    assert descriptions["journal_search"]["parameters"]["required"] == ["q"]

    # The probe protocol sends strings; the shipped schema types them.
    text, failed = tools.call("journal_search", {"q": "8443", "limit": "1"})
    assert failed is False
    assert [row["event"] for row in json.loads(text)] == ["PostToolUse"]
    text, failed = tools.call("journal_why", {"path": "a.py", "line": "3"})
    assert failed is True and text.startswith("error: ")
    tools.note_limit_hit()
    stats = backend.stats()
    assert (stats["tool_calls"], stats["tool_errors"]) == (2, 1)
    assert stats["tool_limit_hits"] == 1 and stats["tool_result_tokens"] > 0
    # Reading adds nothing to the journal.
    assert backend.ingest_rounds([])["events"] == 0


@pytest.mark.parametrize(
    ("behaviour", "message"),
    [
        ({"version": "0.10.11"}, "expected .*0.10.9"),
        ({"tool_missing": "journal_digest"}, "unexpected tools"),
        ({"writes": "journal_show"}, "journal_show is not marked read-only"),
    ],
)
def test_another_server_is_refused(
    open_backend: Any, behaviour: dict[str, Any], message: str
) -> None:
    backend = open_backend(**behaviour)
    backend.ingest_rounds([ROUND])
    with pytest.raises(MemoryBackendError, match=message):
        backend.probe_tools()


def test_a_crashed_server_fails_one_probe_only(open_backend: Any) -> None:
    backend = open_backend(tool_crashes="journal_search")
    backend.ingest_rounds([ROUND])
    tools = backend.probe_tools()
    with pytest.raises(MemoryBackendError, match="journal_search failed"):
        tools.call("journal_search", {"q": "8443"})
    backend.ingest_rounds([])
    text, failed = backend.probe_tools().call("journal_search", {"q": "8443"})
    assert failed is False and "8443" in text


def test_close_keeps_the_journal_as_evidence(
    open_backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = open_backend("K1")
    kept.ingest_rounds([ROUND])
    kept.probe_tools()
    kept.close()
    kept.close()
    assert len(_stored(kept)) == 3
    with pytest.raises(MemoryBackendError, match="not open"):
        kept.ingest_rounds([ROUND])
    with pytest.raises(MemoryBackendError):
        kept.probe_tools()

    monkeypatch.setattr(kyb_journal_backend, "KEEP_STORE_DEFAULT", "never")
    dropped = open_backend("K2")
    dropped.close()
    assert not dropped.repo_dir.exists()


# -- corpus and runner ----------------------------------------------------------


def test_the_corpus_fits_the_caps_and_loses_no_event(tmp_path: Path) -> None:
    config = runner.load_config(ROOT / "configs/scenarios/all-kyb-journal.json")
    config["out_dir"] = str(tmp_path)
    jobs, _, _ = runner.build_jobs(config)
    total: Counter[str] = Counter()
    for family in runner._scenario_families(jobs, part2_full_round=False):
        pending: dict[str, Any] = {}
        events: Counter[str] = Counter()
        for entry in family["entries"]:
            for segment in entry["segments"]:
                for message in segment["messages"]:
                    plan = plan_hook_events([message], pending)
                    assert len(plan.events) <= 1
                    assert plan.orphan_tool_results + plan.unanswered_tool_calls == 0
                    events.update(event.event for event in plan.events)
                    if plan.events and "timestamp" in message:
                        total["recorded"] += 1
        assert not pending
        assert (
            sum(events.values())
            <= config["_kyb_journal_config"].max_hook_events_per_family
        )
        total.update(events)
    recorded = total.pop("recorded")
    assert total == {"UserPromptSubmit": 322, "PostToolUse": 1431, "Stop": 314}
    assert (recorded, total.total() - recorded) == (1650, 417)
    assert total.total() <= config["_kyb_journal_config"].max_hook_events_per_run


def _run_mini(tmp_path: Path, **behaviour: Any) -> tuple[Path, dict[str, Any]]:
    sidecar = tmp_path / "kyb_journal.json"
    sidecar.write_text(json.dumps(_raw(tmp_path)), encoding="utf-8")
    scenario = tmp_path / "scenario.json"
    raw = {
        "schema_version": 1,
        "name": "mini-kyb-journal-offline",
        "out_dir": str(tmp_path / "out"),
        "corpus": str(MINI / "corpus.json"),
        "sessions": str(MINI / "sessions.json"),
        "rubric": str(MINI / "rubric.json"),
        "mode": "offline",
        "provider": "recording_mock",
        "arms": ["no_memory"],
        "language": "en",
        "max_actions": 4,
        "context_budget_tokens": 100000,
        "memory_injection_budget_tokens": 4096,
        "top_k": 8,
        "budget_cap_usd": 1.0,
        "workers": 2,
        "kyb_journal_file": str(sidecar),
    }
    scenario.write_text(json.dumps(raw), encoding="utf-8")
    config = runner.load_config(scenario)
    config["arms"] = ["kyb_journal"]
    with pytest.raises(SessionActionError, match="_kyb_journal_install seam"):
        runner.validate_config(dict(config, max_calls=1))
    config["_kyb_journal_install"] = _install(tmp_path, **behaviour)
    (entry,) = runner.run(config)["arms"]
    assert entry["verification"]["ok"] is True, entry["verification"]
    bundle = Path(entry["bundle"])
    return bundle, json.loads((bundle / "metrics.json").read_text("utf-8"))


def test_runner_end_to_end_offline_on_mini(tmp_path: Path) -> None:
    bundle, metrics = _run_mini(tmp_path)
    memory = metrics["memory_extraction"]
    # 23 messages: 6 prompts, 5 answered tool calls and 7 replies.
    assert (memory["user_prompts"], memory["tool_uses"], memory["stops"]) == (6, 5, 7)
    assert memory["events"] == memory["hook_calls"] == memory["recorded_times"] == 18
    assert (memory["stages"], memory["waits"], memory["family_errors"]) == (3, 3, [])
    assert metrics["costs"]["memory_cost_status"] == "not_applicable"
    assert "memory_cost_usd" not in metrics["costs"]
    row = arm_row(metrics, bundle_dir=bundle)
    assert row["cost_complete"] is True, row

    text = (bundle / "manifest.json").read_text("utf-8")
    assert str(tmp_path / "stores") not in text
    manifest = json.loads(text)
    assert manifest["kyb_journal_version"] == KYB_VERSION
    assert manifest["kyb_journal"]["source"]["commit"] == KYB_COMMIT
    assert manifest["kyb_journal"]["binary_sha256"] == "ab" * 32
    assert manifest["kyb_journal"]["deviations"]

    for label, change in (
        ("kyb_journal_file_sha256", "not-hex"),
        ("kyb_journal_config_digest", "sha256:not-hex"),
        ("kyb_journal_version", 123),
        ("kyb_journal", []),
    ):
        tampered = dict(manifest, **{label: change})
        (bundle / "manifest.json").write_text(json.dumps(tampered), encoding="utf-8")
        check = verify_action_bundle(bundle)
        assert check["ok"] is False, label
        assert any(f"manifest {label} is not" in e for e in check["errors"]), label


def test_runner_never_probes_an_incomplete_journal(tmp_path: Path) -> None:
    _, metrics = _run_mini(tmp_path, wait_report={"pending": 1})
    # The first stage fails, the other probes of the family inherit the error,
    # and no provider call is made on a partial journal.
    memory = metrics["memory_extraction"]
    assert (memory["waits"], memory["stages"], memory["tool_calls"]) == (1, 0, 0)
    assert "pending=1" in memory["family_errors"][0]["error"]
    assert metrics["fields_correct"] == 0
    assert metrics["provider_calls"] == 0


def test_overlay_resets_stale_state() -> None:
    stale: dict[str, Any] = {
        "kyb_journal_file": "stale.json",
        "kyb_journal_file_sha256": "a" * 64,
        "kyb_journal_version": KYB_VERSION,
        "kyb_journal": {"tag": "stale"},
        "_kyb_journal_config": object(),
    }
    runner._load_kyb_journal_overlay(stale, {}, Path("scenario.json"))
    assert stale == {
        "kyb_journal_file": None,
        "kyb_journal_file_sha256": "",
        "kyb_journal_config_digest": "",
        "kyb_journal_version": "",
        "kyb_journal": {},
    }


# -- the pinned binary ------------------------------------------------------------


def test_real_kyb_0109_replays_and_answers(tmp_path: Path) -> None:
    """Runs on the pinned source install (docs/KYB_JOURNAL.md); no network."""

    raw = json.loads(json.dumps(SHIPPED))
    raw["work_dir"] = str(tmp_path / "stores")
    config = validate_kyb_journal_config(raw)
    try:
        install = verify_install(config)
    except SessionActionError as exc:
        pytest.skip(f"pinned KYB install not found: {exc}")

    ingest_lock = threading.Lock()

    def replay(name: str, port: int) -> str:
        first = _segment(
            _user(f"Move {name} staging to a free port.", 1764583200.0),
            _call("c1", 1764583201.0),
            _result("c1", f"{name} staging port = 8443", 1764583202.0),
            _reply(f"{name} staging listened on 8443.", 1764583203.0),
        )
        second = _segment(
            _user("Did the move work?", 1764586800.0),
            _reply(f"Yes, {name} staging now answers on {port}.", 1764586801.0),
        )
        backend = KybJournalBackend(
            config, install, scenario_id=name, run_token="t", ingest_lock=ingest_lock
        )
        backend.prepare()
        try:
            assert backend.ingest_rounds([first])["events"] == 3
            assert backend.ingest_rounds([second])["events"] == 2
            stats = backend.stats()
            assert stats["recorded_times"] == 5
            assert stats["vectors"] == stats["eligible_chunks"] > 0
            tools = backend.probe_tools()
            answers = []
            for tool, arguments in (
                ("journal_search", {"q": f"{name} staging port"}),
                ("journal_recent", {"limit": "3"}),
                ("journal_show", {"session": backend._session_id}),
                ("journal_digest", {"session": backend._session_id}),
            ):
                text, failed = tools.call(tool, arguments)
                assert failed is False, (tool, text)
                assert name in text, tool
                answers.append(text)
            answers.append(tools.call("journal_why", {"path": "a.py", "line": "1"})[0])
            # Reading adds nothing to the journal.
            assert backend.ingest_rounds([])["events"] == 0
            return "\n".join(answers)
        finally:
            backend.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        atlas, borealis = pool.map(replay, ("atlas", "borealis"), (9443, 7001))
    assert "9443" in atlas and "borealis" not in atlas
    assert "7001" in borealis and "atlas" not in borealis
    assert "2025-12-01" in atlas
    # Tool results are published in traces: no path of this machine in them.
    assert str(tmp_path) not in atlas + borealis
