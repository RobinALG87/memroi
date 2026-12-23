"""KYB Session Journal memory arm (``kyb_journal``).

KYB (``alex09x/kyb``, MIT, Rust) ships a local Session Journal for coding
agents. Codex hooks append every prompt, tool call, edit and reply to a
private Git store inside the project; a SQLite index (full text plus local
IBM Granite embeddings) is searched through a read-only stdio MCP server.
This arm replays the recorded session through the shipped Codex hook command
and gives the probe agent the five shipped journal tools. The shared KYB
server and KYB's agent skill are not part of the arm.

What is the developer's, at tag ``v0.10.9`` (commit
``1d9f0f5a1e30553a9f10663d722dd47b3899c739``), and used as shipped:

* **Codex hooks.** ``src/journal/agent_hooks.rs:17,216-246`` registers
  ``UserPromptSubmit``, ``PostToolUse`` (matcher ``.*``) and ``Stop``, each as
  ``kyb-server journal hook codex <Event>`` with a 10 second timeout. The
  arm runs the same command with the Codex payload on stdin.
* **Replay clock.** ``--at UNIX_SECONDS`` (``src/journal/mod.rs:126-141``,
  documented in ``README.md:231-238``) records the original event time. With
  ``--at`` a failed hook exits non-zero; without it a hook always exits 0, so
  the event count is checked before every probe.
* **Barrier.** ``journal wait --timeout 60`` (``src/journal/wait.rs:89-180``,
  ``README.md:240-253``) catches up with Git, embeds what a hook ran out of
  time for and prints the counts this arm checks.
* **Tools.** ``journal mcp`` (``src/journal/mcp.rs:60-111``) serves
  ``journal_search``, ``journal_recent``, ``journal_show``, ``journal_why`` and
  ``journal_digest``, all with ``readOnlyHint: true``.
* **Model.** ``scripts/journal-model.sh:12-18`` pins the Granite weights and
  tokenizer by SHA-256; ``KYB_JOURNAL_MODEL`` is the documented way to point a
  source install at them (``README.md:270-280``).

No ``KYB_JOURNAL_*`` tuning variable is set and none is inherited from the
caller. Several shipped defaults were chosen by measurements on this corpus;
``docs/KYB_JOURNAL.md`` lists each one with its value and the measurement.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.claude_mem_backend import (
    HookEvent,
    McpStdioClient,
    plan_hook_events,
    session_id_for,
)
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError
from harness.run_retention import KEEP_STORE_DEFAULT
from harness.session_action_baselines import (
    CallableMemoryTools,
    DEFAULT_MEMORY_TOOL_MAX_CALLS,
    MemoryContext,
    SessionActionError,
    token_count,
)

KYB_REPOSITORY = "https://github.com/alex09x/kyb"
KYB_VERSION = "0.10.9"
KYB_TAG = "v0.10.9"
KYB_COMMIT = "1d9f0f5a1e30553a9f10663d722dd47b3899c739"
KYB_LICENSE = "MIT"
# Where ``cargo build --release`` leaves the binary in the source checkout.
KYB_BINARY = Path("target/release/kyb-server")

KYB_MODEL_NAME = "onnx-community/granite-embedding-97m-multilingual-r2-ONNX"
# scripts/journal-model.sh:15-16 at the tag.
KYB_MODEL_SHA256 = {
    "model.onnx": "704c1ebca5fbb7cd83ced41827658ac4c9990c64f7f2874d22b78044e5022e22",
    "tokenizer.json": "8708349ea328efc08c7e69e646115ea5f3e2e04bbd45441d2a3649bb894d39f8",
}

KYB_HOOK_EVENTS = ("UserPromptSubmit", "PostToolUse", "Stop")
KYB_JOURNAL_TOOLS = (
    "journal_search",
    "journal_recent",
    "journal_show",
    "journal_why",
    "journal_digest",
)
KYB_SERVER_NAME = "kyb-journal"

# The timeout KYB writes into the Codex hook registration
# (src/journal/agent_hooks.rs:237).
HOOK_TIMEOUT_S = 10
WAIT_TIMEOUT_S = 60
# ``journal wait`` stops itself; the margin only covers process start and exit.
WAIT_EXIT_MARGIN_S = 15
MCP_START_TIMEOUT_S = 30.0
MCP_CALL_TIMEOUT_S = 60.0
# ``--at`` accepts 0..=253402300799 (src/journal/mod.rs:135).
_MAX_AT = 253_402_300_799

KYB_JOURNAL_DEVIATIONS = (
    "tool-backed arm: KYB's Codex integration injects nothing into a prompt, so "
    "recall() returns an empty MemoryContext and the probe agent gets the five "
    "read-only tools of `journal mcp` with their own names, descriptions and "
    "schemas (CallableMemoryTools, max_calls=8); the server's `instructions` "
    "text and KYB's agent skill are not added to the prompt",
    "probe turns are not recorded: no hook fires while a probe runs, so probes "
    "stay read-only and cannot see each other",
    "each scenario family is one Codex session in its own fresh Git repository "
    "with one empty commit; recorded shell commands and edits are stored as "
    "events, not executed",
    "`journal install` is not run: the arm calls the hook command that it would "
    "register, and does not install Git hooks or import history, so "
    "journal_why has no committed line to trace",
    "recorded message times are passed with --at, cut to whole seconds; "
    "logical-clock families have none, so their events carry the run's clock",
    "search weighs age against the run's clock (src/journal/search.rs:32-33), so "
    "the run date can change the order of closely ranked turns",
    "embeddings come from the Granite model inside KYB's own local process, not "
    "from the benchmark's shared embedding service; no LLM is called while "
    "building memory (memory_cost_status='not_applicable')",
    "KYB runs with a private HOME for the whole run and TZ=UTC; all families "
    "share its one embedding process, so their stages are replayed one at a "
    "time, as for one developer; probes still run in parallel",
)

_TOP_KEYS = frozenset({"schema_version", "source", "model", "work_dir", "limits"})
_SOURCE_PINS = {
    "repository": KYB_REPOSITORY,
    "tag": KYB_TAG,
    "commit": KYB_COMMIT,
    "version": KYB_VERSION,
    "license": KYB_LICENSE,
}
_LIMIT_KEYS = frozenset({"max_hook_events_per_family", "max_hook_events_per_run"})
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _fail(message: str) -> SessionActionError:
    return SessionActionError(f"kyb_journal config: {message}")


def _object(raw: Any, label: str, allowed: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise _fail(f"{label} must be a JSON object")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise _fail(f"{label} contains unknown keys: {', '.join(unknown)}")
    return raw


def _path(raw: Any, label: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise _fail(f"{label} must be a non-empty string")
    candidate = Path(raw.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = _REPO_ROOT / candidate
    return candidate.resolve()


def _positive_int(raw: Any, label: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise _fail(f"{label} must be a positive integer")
    return raw


@dataclass(frozen=True)
class ResolvedKybJournalConfig:
    """Validated ``configs/kyb_journal.json``."""

    source_dir: Path
    model_dir: Path
    work_dir: Path
    max_hook_events_per_family: int
    max_hook_events_per_run: int

    def redacted_dict(self) -> dict[str, Any]:
        """Digest-safe view of the configuration, without host paths."""

        return {
            "schema_version": 1,
            "source": dict(_SOURCE_PINS),
            "model": {"name": KYB_MODEL_NAME, "file_sha256": dict(KYB_MODEL_SHA256)},
            "hook_events": list(KYB_HOOK_EVENTS),
            "tools": list(KYB_JOURNAL_TOOLS),
            "max_calls_per_probe": DEFAULT_MEMORY_TOOL_MAX_CALLS,
            "hook_timeout_s": HOOK_TIMEOUT_S,
            "wait_timeout_s": WAIT_TIMEOUT_S,
            "limits": {
                "max_hook_events_per_family": self.max_hook_events_per_family,
                "max_hook_events_per_run": self.max_hook_events_per_run,
            },
        }


def validate_kyb_journal_config(raw: Mapping[str, Any]) -> ResolvedKybJournalConfig:
    """Validate a ``configs/kyb_journal.json`` mapping; pins must match the module."""

    try:
        expanded = expand_config_env(dict(_object(raw, "config", _TOP_KEYS)))
    except ConfigEnvError as exc:
        raise _fail(str(exc)) from exc
    if (
        type(expanded.get("schema_version")) is not int
        or expanded["schema_version"] != 1
    ):
        raise _fail("schema_version must be 1")

    source = _object(
        expanded.get("source"), "source", frozenset(_SOURCE_PINS) | {"root"}
    )
    for key, pinned in _SOURCE_PINS.items():
        if source.get(key) != pinned:
            raise _fail(f"source.{key} must be {pinned!r}")
    model = _object(
        expanded.get("model"), "model", frozenset({"name", "file_sha256", "root"})
    )
    if model.get("name") != KYB_MODEL_NAME:
        raise _fail(f"model.name must be {KYB_MODEL_NAME!r}")
    if model.get("file_sha256") != KYB_MODEL_SHA256:
        raise _fail("model.file_sha256 does not match scripts/journal-model.sh")
    limits = _object(expanded.get("limits"), "limits", _LIMIT_KEYS)

    return ResolvedKybJournalConfig(
        source_dir=_path(source.get("root"), "source.root"),
        model_dir=_path(model.get("root"), "model.root"),
        work_dir=_path(expanded.get("work_dir"), "work_dir"),
        max_hook_events_per_family=_positive_int(
            limits.get("max_hook_events_per_family"),
            "limits.max_hook_events_per_family",
        ),
        max_hook_events_per_run=_positive_int(
            limits.get("max_hook_events_per_run"), "limits.max_hook_events_per_run"
        ),
    )


# ---------------------------------------------------------------------------
# The pinned source install
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KybInstall:
    """A checked binary and model directory."""

    binary: Path
    model_dir: Path
    binary_sha256: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_git(source_dir: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        done = subprocess.run(
            ["git", "-C", str(source_dir), *args],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SessionActionError(
            f"kyb_journal: cannot run git in the KYB checkout: {exc}"
        ) from exc
    if done.returncode != 0:
        raise SessionActionError(
            f"kyb_journal: no usable KYB checkout at {source_dir}: "
            f"{done.stderr.strip()} (see docs/KYB_JOURNAL.md)"
        )
    return done.stdout.strip()


def verify_install(resolved: ResolvedKybJournalConfig) -> KybInstall:
    """Check the source checkout, its release binary and the Granite files.

    The binary is built on the machine that runs the benchmark, so it has no
    digest to pin: the checkout must be the pinned commit without local
    changes, the binary's SHA-256 goes into the manifest, and the MCP server
    must report the pinned version before a probe can use it.
    """

    source = resolved.source_dir
    head = _source_git(source, "rev-parse", "HEAD")
    if head != KYB_COMMIT:
        raise SessionActionError(
            f"kyb_journal: the KYB checkout is at {head}, expected {KYB_COMMIT} ({KYB_TAG})"
        )
    if _source_git(source, "status", "--porcelain", "--untracked-files=no"):
        raise SessionActionError("kyb_journal: the KYB checkout has local changes")
    binary = source / KYB_BINARY
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise SessionActionError(
            f"kyb_journal: {KYB_BINARY} is missing in the KYB checkout; build it with "
            "`cargo build --release --locked --bin kyb-server`"
        )
    for name, expected in KYB_MODEL_SHA256.items():
        path = resolved.model_dir / name
        if not path.is_file():
            raise SessionActionError(
                f"kyb_journal: {name} is missing in the model directory; run "
                "scripts/journal-model.sh DIR --fetch in the KYB checkout"
            )
        actual = _sha256_file(path)
        if actual != expected:
            raise SessionActionError(
                f"kyb_journal: {name} sha256 {actual} does not match the pin {expected}"
            )
    return KybInstall(
        binary=binary, model_dir=resolved.model_dir, binary_sha256=_sha256_file(binary)
    )


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

_COUNTERS = (
    "stages",
    "rounds",
    "messages",
    "user_prompts",
    "tool_uses",
    "stops",
    "orphan_tool_results",
    "unanswered_tool_calls",
    "skipped_messages",
    "hook_calls",
    "hook_failures",
    "recorded_times",
    "run_clock_times",
    "waits",
    "events",
    "eligible_chunks",
    "vectors",
    "tool_calls",
    "tool_errors",
    "tool_limit_hits",
    "tool_result_tokens",
)
_DURATIONS = ("hook_duration_ms", "wait_duration_ms")
_EVENT_COUNTERS = {
    "UserPromptSubmit": "user_prompts",
    "PostToolUse": "tool_uses",
    "Stop": "stops",
}


def _recorded_second(message: Mapping[str, Any]) -> int | None:
    """The message's recorded time for ``--at``, or ``None`` on a logical clock."""

    value = message.get("timestamp")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or not 0 <= value <= _MAX_AT:
        return None
    return int(value)


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


class KybJournalBackend:
    """One scenario family: one Codex session in one fresh Git repository.

    A backend belongs to the single worker thread that runs its family. All
    families of a run share ``ingest_lock``, so one stage is replayed at a
    time: KYB runs one embedding process per user and gives a hook three
    seconds, and parallel replays would only wait for each other there. The
    lock also guards ``run_counter``.
    """

    name = "kyb_journal"

    def __init__(
        self,
        config: ResolvedKybJournalConfig,
        install: KybInstall,
        *,
        scenario_id: str,
        run_token: str,
        run_counter: dict[str, int] | None = None,
        ingest_lock: threading.Lock | None = None,
    ) -> None:
        self._config = config
        self._install = install
        self._scenario_id = str(scenario_id)
        self._run_counter = run_counter if run_counter is not None else {}
        self._ingest_lock = ingest_lock if ingest_lock is not None else threading.Lock()
        slug = re.sub(r"[^A-Za-z0-9._-]", "_", self._scenario_id)
        self._run_dir = config.work_dir / re.sub(r"[^A-Za-z0-9._-]", "_", run_token)
        self._home = self._run_dir / "home"
        self._repo = self._run_dir / "repos" / slug
        self._mcp_log = self._run_dir / "logs" / f"{slug}.mcp-stderr.log"
        # The same in every run, so that repeats read identical tool results.
        self._session_id = session_id_for(self.name, self._scenario_id, "family")
        self._pending_calls: dict[str, tuple[str, Any]] = {}
        self._mcp: McpStdioClient | None = None
        self._prepared = False
        self._closed = False
        self._ready = False
        self._error: str | None = None
        self._stats: dict[str, Any] = {
            **{key: 0 for key in _COUNTERS},
            **{key: 0.0 for key in _DURATIONS},
            "wait_duration_ms_max": 0.0,
        }

    @property
    def repo_dir(self) -> Path:
        return self._repo

    # -- processes ----------------------------------------------------------

    def _env(self) -> dict[str, str]:
        """A private environment: nothing of the caller's KYB or Git settings."""

        return {
            "HOME": str(self._home),
            "PATH": os.environ.get("PATH", os.defpath),
            "TZ": "UTC",
            "GIT_CONFIG_NOSYSTEM": "1",
            "KYB_JOURNAL_MODEL": str(self._install.model_dir),
        }

    def _failure(self, message: str) -> MemoryBackendError:
        """Remember and return an error; host paths stay out of published traces."""

        for path, label in (
            (self._run_dir, "<run_dir>"),
            (self._install.binary, "kyb-server"),
            (self._install.model_dir, "<model_dir>"),
        ):
            message = message.replace(str(path), label)
        self._error = f"kyb_journal {self._scenario_id}: {message}"
        return MemoryBackendError(self._error)

    def _run(
        self, label: str, argv: Sequence[str], stdin_text: str = "", *, timeout: float
    ) -> str:
        try:
            done = subprocess.run(
                list(argv),
                input=stdin_text,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=str(self._repo),
                env=self._env(),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise self._failure(f"{label} timed out after {timeout:g} s") from exc
        except OSError as exc:
            raise self._failure(f"{label} did not start: {exc}") from exc
        if done.returncode != 0:
            lines = done.stderr.strip().splitlines()
            reason = f": {lines[-1]}" if lines else ""
            raise self._failure(f"{label} exited {done.returncode}{reason}")
        return done.stdout

    def _journal(self, *args: str) -> list[str]:
        return [str(self._install.binary), "journal", *args]

    # -- ingest -------------------------------------------------------------

    def prepare(self) -> None:
        """Create the family's empty Git repository (no journal is imported)."""

        if self._prepared:
            return
        self._home.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._mcp_log.parent.mkdir(parents=True, exist_ok=True)
        self._repo.mkdir(parents=True)
        identity = ("-c", "user.name=memroi", "-c", "user.email=memroi@localhost")
        self._run("git init", ["git", "init", "-q", "-b", "main"], timeout=60)
        self._run(
            "git commit",
            ["git", *identity, "commit", "-q", "--allow-empty", "-m", "Start"],
            timeout=60,
        )
        self._prepared = True

    def _claim_event(self) -> None:
        if self._stats["hook_calls"] >= self._config.max_hook_events_per_family:
            raise self._failure("max_hook_events_per_family limit reached")
        used = int(self._run_counter.get("events") or 0)
        if used >= self._config.max_hook_events_per_run:
            raise self._failure("max_hook_events_per_run limit reached")
        self._run_counter["events"] = used + 1

    def _fire(self, event: HookEvent, at: int | None) -> None:
        """Run one shipped Codex hook command with the payload Codex would send."""

        self._claim_event()
        payload = {
            "session_id": self._session_id,
            "hook_event_name": event.event,
            "cwd": str(self._repo),
            **event.payload,
        }
        argv = self._journal("hook", "codex", event.event)
        if at is not None:
            argv += ["--at", str(at)]
        self._stats["hook_calls"] += 1
        self._stats["run_clock_times" if at is None else "recorded_times"] += 1
        started = time.perf_counter()
        try:
            self._run(
                f"{event.event} hook", argv, json.dumps(payload), timeout=HOOK_TIMEOUT_S
            )
        except MemoryBackendError:
            self._stats["hook_failures"] += 1
            raise
        finally:
            self._stats["hook_duration_ms"] += _elapsed_ms(started)
        self._stats[_EVENT_COUNTERS[event.event]] += 1

    def _wait(self) -> None:
        """Stage barrier: every fired event is stored, indexed and embedded."""

        started = time.perf_counter()
        try:
            out = self._run(
                "journal wait",
                self._journal("wait", "--timeout", str(WAIT_TIMEOUT_S)),
                timeout=WAIT_TIMEOUT_S + WAIT_EXIT_MARGIN_S,
            )
        finally:
            elapsed = _elapsed_ms(started)
            self._stats["waits"] += 1
            self._stats["wait_duration_ms"] += elapsed
            self._stats["wait_duration_ms_max"] = max(
                self._stats["wait_duration_ms_max"], elapsed
            )
        try:
            state = json.loads(out)
        except json.JSONDecodeError as exc:
            raise self._failure("journal wait printed no JSON") from exc
        if not isinstance(state, Mapping):
            raise self._failure("journal wait printed no JSON object")
        expected = {
            "ready": True,
            "pending": 0,
            "skipped": 0,
            "events": self._stats["hook_calls"],
        }
        wrong = [
            f"{key}={state.get(key)!r} (expected {want!r})"
            for key, want in expected.items()
            if type(state.get(key)) is not type(want) or state[key] != want
        ]
        if wrong:
            raise self._failure(f"journal wait reports {', '.join(wrong)}")
        for key in ("events", "eligible_chunks", "vectors"):
            self._stats[key] = int(state.get(key) or 0)

    def ingest_rounds(self, segments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Replay one stage through the hooks in order, then wait for the journal."""

        if self._closed or not self._prepared:
            raise MemoryBackendError("kyb_journal backend is not open")
        self._ready = False
        before = self.stats()
        with self._ingest_lock:
            for segment in segments:
                self._replay(list(segment.get("messages") or ()))
            self._wait()
        self._stats["stages"] += 1
        self._ready = True
        return self.stats_delta(before)

    def _replay(self, messages: Sequence[Mapping[str, Any]]) -> None:
        self._stats["rounds"] += 1
        self._stats["messages"] += len(messages)
        for message in messages:
            # One message at a time: each yields at most one event, which then
            # carries that message's own recorded time.
            plan = plan_hook_events([message], self._pending_calls)
            self._stats["orphan_tool_results"] += plan.orphan_tool_results
            self._stats["unanswered_tool_calls"] += plan.unanswered_tool_calls
            self._stats["skipped_messages"] += plan.skipped_messages
            for event in plan.events:
                self._fire(event, _recorded_second(message))

    # -- probe --------------------------------------------------------------

    def recall(self, query: str) -> MemoryContext:
        """KYB's Codex integration injects nothing: memory is read with the tools."""

        del query
        if not self._ready:
            raise self._failure("probe started before journal wait passed")
        return MemoryContext(
            diagnostics={
                "backend": self.name,
                "mode": "read_only_mcp_tools",
                "injected": False,
                "journal_events": self._stats["events"],
            }
        )

    def _start_mcp(self) -> McpStdioClient:
        client = McpStdioClient(
            self._journal("mcp"),
            env=self._env(),
            cwd=self._repo,
            stderr_path=self._mcp_log,
            start_timeout_s=MCP_START_TIMEOUT_S,
            call_timeout_s=MCP_CALL_TIMEOUT_S,
        )
        served = (client.server_info.get("name"), client.server_info.get("version"))
        if served != (KYB_SERVER_NAME, KYB_VERSION):
            client.close()
            raise self._failure(
                f"MCP server is {served}, expected {(KYB_SERVER_NAME, KYB_VERSION)}"
            )
        return client

    def _stop_mcp(self) -> None:
        client, self._mcp = self._mcp, None
        if client is not None:
            client.close()

    def probe_tools(self) -> CallableMemoryTools:
        """The five journal tools exactly as ``journal mcp`` lists them."""

        if self._closed or not self._ready:
            raise self._failure("probe started before journal wait passed")
        try:
            if self._mcp is None:
                self._mcp = self._start_mcp()
            tools = self._mcp.list_tools()
        except MemoryBackendError:
            raise
        except Exception as exc:
            self._stop_mcp()
            raise self._failure(
                f"MCP server failed: {type(exc).__name__}: {exc}"
            ) from exc
        names = sorted(str(tool.get("name")) for tool in tools)
        if names != sorted(KYB_JOURNAL_TOOLS):
            raise self._failure(f"MCP server offers unexpected tools: {names}")
        for tool in tools:
            annotations = tool.get("annotations")
            if (
                not isinstance(annotations, Mapping)
                or annotations.get("readOnlyHint") is not True
            ):
                raise self._failure(f"MCP tool {tool['name']} is not marked read-only")
        return CallableMemoryTools(
            tools,
            caller=self._call_tool,
            max_calls=DEFAULT_MEMORY_TOOL_MAX_CALLS,
            on_limit_hit=self._note_limit_hit,
        )

    def _call_tool(self, name: str, arguments: Mapping[str, Any]) -> tuple[str, bool]:
        if self._mcp is None:
            raise self._failure("MCP server is not running")
        self._stats["tool_calls"] += 1
        try:
            result = self._mcp.call_tool(name, arguments)
        except Exception as exc:
            # A dead or stuck server fails this probe; the next one starts anew.
            self._stats["tool_errors"] += 1
            self._stop_mcp()
            raise self._failure(
                f"MCP {name} failed: {type(exc).__name__}: {exc}"
            ) from exc
        text = "\n".join(
            str(item.get("text") or "")
            for item in result.get("content") or ()
            if isinstance(item, Mapping) and item.get("type") == "text"
        )
        failed = result.get("isError") is True
        self._stats["tool_errors"] += int(failed)
        self._stats["tool_result_tokens"] += token_count(text)
        return text, failed

    def _note_limit_hit(self) -> None:
        self._stats["tool_limit_hits"] += 1

    # -- stats and lifecycle --------------------------------------------------

    def stats(self) -> dict[str, Any]:
        return {**self._stats, "error": self._error}

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        now = self.stats()
        delta: dict[str, Any] = {
            key: int(now[key]) - int(before.get(key) or 0) for key in _COUNTERS
        }
        for key in _DURATIONS:
            delta[key] = round(now[key] - float(before.get(key) or 0.0), 3)
        delta["wait_duration_ms_max"] = round(now["wait_duration_ms_max"], 3)
        delta["error"] = now["error"] if now["error"] != before.get("error") else None
        return delta

    def close(self) -> None:
        """Stop the MCP server; the journal itself is kept as run evidence.

        KYB's embedding process has no stop command: it exits by itself after
        300 idle seconds (src/journal/mod.rs:106-107).
        """

        if self._closed:
            return
        self._closed = True
        self._ready = False
        self._stop_mcp()
        keep = KEEP_STORE_DEFAULT == "always" or (
            KEEP_STORE_DEFAULT == "on_error" and self._error is not None
        )
        if not keep:
            shutil.rmtree(self._repo, ignore_errors=True)


__all__ = [
    "KYB_COMMIT",
    "KYB_JOURNAL_DEVIATIONS",
    "KYB_JOURNAL_TOOLS",
    "KYB_MODEL_SHA256",
    "KYB_TAG",
    "KYB_VERSION",
    "KybInstall",
    "KybJournalBackend",
    "ResolvedKybJournalConfig",
    "validate_kyb_journal_config",
    "verify_install",
]
