"""Loom memory arm (``loom``) via its native Codex hooks + readonly MCP.

The adapter emulates a Codex CLI host for the pinned ClickHouse Loom
Codex plugin (``integrations/codex-plugin``, plugin version 1.2.158;
server pin 1.4.2 in ``configs/loom.json``): it spawns the plugin's real
hook scripts as subprocesses with Codex-shaped JSON on stdin
(``node <script> <Event> codex``), and reads memory back through one
SessionStart primer (``loom-session-start.mjs``, plain-text stdout)
plus read-only MCP tools over Streamable HTTP
(``POST /mcp?toolset=readonly&mode=memory``). No direct memory
write/read API calls are made from this module: the sibling server
module (``harness/loom_server.py``) owns the Docker stack and only
makes observational calls (extraction status, workers status).

Phase-0 facts frozen here (``.opencode/plans/loom-arm.md`` gates G0-G6,
report ``.opencode/analysis/loom-phase0-verification-2026-12-17.md``):

- Codex wiring is one script per event only for SessionStart; the
  memory-plane replay fires ``loom-run`` (UserPromptSubmit journal),
  ``loom-capture`` (PostToolUse/PostToolUseFailure observations and
  Stop crystallize), ``loom-conversation`` (Stop turns from the
  journal) and, per stage, the SessionEnd subset capture + run +
  ``loom-session-memory`` (the deferred ``memory.set_from_messages``
  hand-off). Code-plane hook scripts never fire (``LOOM_MODE=memory``).
- The seed session is per-stage and hands off at every stage end:
  live Codex hands off once at SessionEnd, but memroi stages must be
  probeable mid-family, and phase 0 measured that the primer cannot
  see earlier stages' facts before the hand-off extraction ran.
  Each stage's turns are extracted exactly once (its own session
  journal), in the family's shared namespace.
- The stage barrier is the vendor-confirmed pair:
  ``POST /v1/memory.extraction_status`` in the stage seed session
  scope (``pending == 0 and failed == 0``, steady for
  ``settle_polls`` polls, with at least one batch seen when the stage
  produced extractable turns) plus ``extraction_queue`` effective in
  ``GET /v1/admin/workers.status``. No global-quiet condition: other
  families legitimately load the shared queue.
- Primer stdout is plain text (``renderPrimer``), not
  ``hookSpecificOutput.additionalContext``; empty stdout is an empty
  memory. The primer writes no capture (phase-0 G3: probe scope stays
  batch-free). Probe = primer only; capture/write hooks never fire.
- Probe MCP tools come from the live ``tools/list`` under the readonly
  toolset on a per-family viewer-token connection (the server defaults
  the namespace from the token and refuses foreign namespaces); every
  listed tool must carry ``readOnlyHint: true`` or the probe fails loud.

Accounting mirrors the hindsight arm's telescoping settle over the one
run-wide ``loom`` metering route: baseline0 is pinned before the
containers start (the server's own embedding preflight probe lands
inside the settled total), each family settle advances the shared
baseline under the run lock so overlapping windows partition the route
ledger exactly once, and metered-zero is judged run-wide. A second
settle runs after probes (primer/MCP searches embed server-side).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from harness.codex_transcript import as_text, tool_call_parts, tool_result_id
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError, split_rounds
from harness.session_action_baselines import (
    CallableMemoryTools,
    MemoryContext,
    SessionActionError,
    token_count,
)
from harness.session_action_providers import BudgetGuard

LOOM_VERSION = "1.4.2"
LOOM_MIN_LIVE_VERSION = (1, 5, 0)
LOOM_ORG = "memroi"
LOOM_AGENT = "memroi-loom"

LOOM_RENDER_DEVIATION = (
    "native Codex hook replay of the pinned plugin (bare `node <script> "
    "<Event> codex`, evaluation order = live Codex order for the fired "
    "scripts): SessionStart(startup) once per stage seed session (its "
    "primer output discarded — no live agent reads it while seeding), "
    "UserPromptSubmit via loom-run.mjs (journals the prompt; loom's "
    "prompt-recall/prompt-pack reporters do not fire while seeding "
    "because no live agent prompt exists to inject into), PostToolUse / "
    "PostToolUseFailure via loom-capture.mjs per paired tool call/result "
    "(failure split by the capture script's own isErrorEvent rule: the "
    "failure event, or a tool_response object carrying is_error/isError/"
    "error), Stop via loom-capture.mjs (crystallize) then "
    "loom-conversation.mjs (journaled user+assistant turns as "
    "conversation.append, event-fed path with transcript_path null); "
    "PreCompact is not fired; code-plane hooks (code-shunt, "
    "file-context, blast-radius, test-gate, mentor-hint, prompt-pack) "
    "never fire (LOOM_MODE=memory on the hook env, "
    "LOOM_CODE_INTEL_ENABLED=false on the server); seed session is "
    "per-stage (one session per planner stage) and each stage ends with "
    "the SessionEnd subset loom-capture.mjs + loom-run.mjs + "
    "loom-session-memory.mjs (its deferred memory.set_from_messages "
    "hand-off of that stage's journaled turns), because live Codex "
    "hands off only at the real SessionEnd while memroi stages are "
    "probeable mid-family — phase 0 measured the SessionStart primer "
    "cannot see a stage's facts before that hand-off's extraction ran; "
    "loom-session-brief.mjs is not fired at stage end either (its brief "
    "artifact is not probe input); turn_id (planner round_id) is added "
    "to hook payloads but the pinned scripts ignore it; no timestamps "
    "are sent (the plugin journals and the server stamps with their own "
    "clocks); extraction runs inside the Loom server beyond memroi "
    "GenerationGate (extraction_queue worker), counted via the /loom/ "
    "metering route (BudgetGuard.reserve per segment + record_cost "
    "telescoping settle; baseline0 predates the containers, so the "
    "server embedding preflight is inside the settled total; "
    "metered-zero is judged on the run-wide settled LLM total); stage "
    "barrier = POST /v1/memory.extraction_status pending==0 and "
    "failed==0 steady for settle_polls polls in the stage seed session "
    "scope (seen_any required when the stage produced extractable "
    "turns, so an empty scope before enqueue cannot pass) plus "
    "extraction_queue effective via GET /v1/admin/workers.status — no "
    "global proxy-quiet condition (other families load the shared queue "
    "legitimately); transport failures of status polls are counted, "
    "401/403 and malformed status shapes fail fast (the shapes are the "
    "product contract); probe = one SessionStart primer of the pinned "
    "loom-session-start.mjs in a fresh probe session (plain-text stdout "
    "injected whole as MemoryContext with no benchmark injection cap; "
    "the query argument is unused because SessionStart has no prompt "
    "field — query search is the MCP tools' job) plus the server's own "
    "readonly MCP tools over Streamable HTTP ?toolset=readonly&mode=memory "
    "on a per-family viewer-token connection (the server defaults the "
    "namespace from the token), every listed tool required to carry "
    "readOnlyHint=true or the probe fails loud, capped at "
    "max_calls_per_probe calls; capture/write hooks never fire for a "
    "probe (phase 0 verified the primer queues no extraction in its "
    "probe scope); the gateway route /loom/ needs no normalization "
    "(the compatible embedding client sends encoding_format=float and "
    "the local LLM client never streams — phase-0 G2); one server per "
    "run with one namespace per family "
    "(memroi-loom-{run_token}-{scenario_id})"
)

LOOM_INGEST_FORMAT = (
    "plugin-hook: per-stage SessionStart(startup) + UserPromptSubmit"
    "(loom-run) + PostToolUse/PostToolUseFailure(loom-capture) + "
    "Stop(loom-capture crystallize + loom-conversation turns) + "
    "SessionEnd subset (capture + run + session-memory deferred "
    "hand-off, server-side extraction via extraction_queue); "
    "probe = SessionStart primer (loom-session-start, plain text) + "
    "readonly MCP tools (?toolset=readonly&mode=memory, per-family "
    "viewer token, readOnlyHint enforced)"
)

_TELESCOPE_SETTLED_KEYS: dict[str, str] = {
    "llm_calls": "loom_settled_llm_calls",
    "llm_prompt_tokens": "loom_settled_llm_prompt_tokens",
    "llm_completion_tokens": "loom_settled_llm_completion_tokens",
    "llm_cached_tokens": "loom_settled_llm_cached_tokens",
    "llm_cost_usd": "loom_settled_llm_cost_usd",
    "embedding_calls": "loom_settled_embedding_calls",
    "embedding_tokens": "loom_settled_embedding_tokens",
}

_PLACEHOLDER_RE = re.compile(r"<[^>]+>")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

_TOP_KEYS = frozenset(
    {
        "schema_version",
        "server",
        "plugin",
        "runtime",
        "llm",
        "embedding",
        "probe",
        "limits",
    }
)
_SERVER_KEYS = frozenset(
    {
        "image",
        "extractor_image",
        "clickhouse_image",
        "clickhouse_config",
        "version",
        "port",
        "timezone",
    }
)
_CH_CONFIG_KEYS = frozenset({"file_sha256"})
_IMAGE_KEYS = frozenset({"name", "tag", "digest"})
_PLUGIN_KEYS = frozenset({"root", "version", "hooks_json_sha256", "file_sha256"})
_RUNTIME_KEYS = frozenset({"node"})
_LLM_KEYS = frozenset(
    {"model", "base_url", "max_output_tokens", "api_key_env", "api_key_token_file"}
)
_EMBEDDING_KEYS = frozenset(
    {"upstream_base_url", "model", "dimensions", "api_key_env", "api_key_token_file"}
)
_PROBE_KEYS = frozenset(
    {"mcp_toolset", "mcp_mode", "mcp_schema_profile", "max_calls_per_probe"}
)
_LIMITS_KEYS = frozenset(
    {
        "max_rounds_per_family",
        "max_rounds_per_run",
        "hook_timeout_s",
        "barrier_timeout_s",
        "poll_interval_s",
        "settle_polls",
        "startup_timeout_s",
        "status_timeout_s",
        "worker_unhealthy_timeout_s",
    }
)

_EVENT_SCRIPTS: dict[str, tuple[str, ...]] = {
    "SessionStart": ("loom-session-start.mjs",),
    "UserPromptSubmit": ("loom-run.mjs",),
    "PostToolUse": ("loom-capture.mjs",),
    "PostToolUseFailure": ("loom-capture.mjs",),
    "Stop": ("loom-capture.mjs", "loom-conversation.mjs"),
    "SessionEnd": (
        "loom-capture.mjs",
        "loom-run.mjs",
        "loom-session-memory.mjs",
    ),
}
_PRIMER_SCRIPT = "loom-session-start.mjs"


class LoomStatusError(Exception):
    """Observational status call failure (loom_server raises, backend judges).

    ``status_code`` is the HTTP status when the server answered, else None
    (transport failure). 401/403 are contract/auth failures (fail-fast in
    the barrier); anything else is a countable poll failure.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _McpTransportError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Config validation / resolution
# ---------------------------------------------------------------------------


def _fail(message: str) -> SessionActionError:
    return SessionActionError(f"loom config: {message}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise _fail(f"{key} must be an object")
    return value


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    extra = sorted(set(obj) - allowed)
    if extra:
        raise _fail(f"unknown {label} keys: {extra}")


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{label} must be a non-empty string")
    if _PLACEHOLDER_RE.search(value):
        raise _fail(f"{label} still holds a placeholder: {value!r}")
    return value


def _optional_name(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _required_string(value, label)


def _token_file_ref(value: Any, label: str) -> str | None:
    resolved = _optional_name(value, label)
    if resolved is None:
        return None
    if not Path(resolved).expanduser().is_absolute():
        raise _fail(f"{label} must be an absolute path, got {resolved!r}")
    return resolved


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _fail(f"{label} must be a positive integer")
    return int(value)


def _positive_float(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or float(value) <= 0
    ):
        raise _fail(f"{label} must be > 0")
    return float(value)


def _sha256_value(value: Any, label: str) -> str:
    text = _required_string(value, label)
    if not _SHA256_RE.fullmatch(text):
        raise _fail(f"{label} must be a 64-hex sha256")
    return text


def _digest_ref(value: Any, label: str) -> str:
    text = _required_string(value, label)
    if not _DIGEST_RE.fullmatch(text):
        raise _fail(f"{label} must be sha256:<64 hex>, got {text!r}")
    return text


def resolve_secret(env_name: str | None, token_file: str | None, label: str) -> str:
    """Resolve a credential by reference (env wins, else token file).

    Values stay in memory only; callers must never log or persist them.
    """

    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    if token_file:
        path = Path(token_file).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise _fail(f"{label} token file is not readable: {path}") from exc
        if value:
            return value
        raise _fail(f"{label} token file is empty: {path}")
    expected = env_name or token_file or "<unset>"
    raise _fail(f"{label} credential is not available (expected env {expected})")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_segment(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(value))


def loom_namespace(run_token: str, scenario_id: str) -> str:
    """Deterministic per-family namespace (server + backend agree)."""

    return f"memroi-loom-{run_token}-{_safe_segment(scenario_id)}"


def parse_loom_version(text: Any) -> tuple[int, int, int] | None:
    if not isinstance(text, str):
        return None
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", text.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


@dataclass(frozen=True)
class LoomLimits:
    max_rounds_per_family: int
    max_rounds_per_run: int
    hook_timeout_s: float
    barrier_timeout_s: float
    poll_interval_s: float
    settle_polls: int
    startup_timeout_s: float
    status_timeout_s: float
    worker_unhealthy_timeout_s: float


@dataclass(frozen=True)
class ResolvedLoomConfig:
    image_name: str
    image_tag: str
    image_digest: str
    extractor_image_name: str
    extractor_image_tag: str
    extractor_image_digest: str
    clickhouse_image_name: str
    clickhouse_image_tag: str
    clickhouse_image_digest: str
    clickhouse_config_sha256: dict[str, str]
    server_version: str
    service_port: int
    timezone: str
    plugin_root: str
    plugin_version: str
    hooks_json_sha256: str
    file_sha256: dict[str, str]
    node: str
    llm_model: str
    llm_base_url: str
    llm_max_output_tokens: int | None
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    embedding_upstream_base_url: str
    embedding_model: str
    embedding_dimensions: int
    embedding_api_key_env: str | None
    embedding_api_key_token_file: str | None
    mcp_toolset: str
    mcp_mode: str
    mcp_schema_profile: str | None
    max_calls_per_probe: int
    limits: LoomLimits

    @property
    def server_version_tuple(self) -> tuple[int, int, int] | None:
        return parse_loom_version(self.server_version)

    @property
    def image_ref(self) -> str:
        return f"{self.image_name}:{self.image_tag}@{self.image_digest}"

    @property
    def extractor_image_ref(self) -> str:
        return f"{self.extractor_image_name}:{self.extractor_image_tag}@{self.extractor_image_digest}"

    @property
    def clickhouse_image_ref(self) -> str:
        return f"{self.clickhouse_image_name}:{self.clickhouse_image_tag}@{self.clickhouse_image_digest}"

    @property
    def plugin_root_path(self) -> Path:
        return Path(self.plugin_root).expanduser()

    @property
    def plugin_repo_root(self) -> Path:
        """Repository root of the plugin checkout (for ClickHouse configs)."""

        root = self.plugin_root_path
        if root.name == "codex-plugin" and root.parent.name == "integrations":
            return root.parent.parent
        return root.parent

    def resolved_node_path(self) -> Path:
        candidate = Path(self.node).expanduser()
        if candidate.is_absolute():
            return candidate
        found = shutil.which(str(candidate))
        if found is None:
            raise SessionActionError(
                f"loom config: node runtime {self.node!r} not found on PATH; "
                "set MEMROI_NODE to a Node >= 18 executable"
            )
        return Path(found)

    def hook_script_path(self, script: str) -> Path:
        return self.plugin_root_path / "hooks" / script

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        return {
            "server": {
                "image": {
                    "name": self.image_name,
                    "tag": self.image_tag,
                    "digest": self.image_digest,
                },
                "extractor_image": {
                    "name": self.extractor_image_name,
                    "tag": self.extractor_image_tag,
                    "digest": self.extractor_image_digest,
                },
                "clickhouse_image": {
                    "name": self.clickhouse_image_name,
                    "tag": self.clickhouse_image_tag,
                    "digest": self.clickhouse_image_digest,
                },
                "clickhouse_config": {
                    "file_sha256": dict(sorted(self.clickhouse_config_sha256.items()))
                },
                "version": self.server_version,
                "port": self.service_port,
                "timezone": self.timezone,
            },
            "plugin": {
                "root": self.plugin_root,
                "version": self.plugin_version,
                "hooks_json_sha256": self.hooks_json_sha256,
                "file_sha256": dict(sorted(self.file_sha256.items())),
            },
            "runtime": {"node": self.node},
            "llm": {
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "max_output_tokens": self.llm_max_output_tokens,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
            },
            "embedding": {
                "upstream_base_url": self.embedding_upstream_base_url,
                "model": self.embedding_model,
                "dimensions": self.embedding_dimensions,
                "api_key_env": self.embedding_api_key_env,
                "api_key_token_file": self.embedding_api_key_token_file,
            },
            "probe": {
                "mcp_toolset": self.mcp_toolset,
                "mcp_mode": self.mcp_mode,
                "mcp_schema_profile": self.mcp_schema_profile,
                "max_calls_per_probe": self.max_calls_per_probe,
            },
            "limits": {
                "max_rounds_per_family": self.limits.max_rounds_per_family,
                "max_rounds_per_run": self.limits.max_rounds_per_run,
                "hook_timeout_s": self.limits.hook_timeout_s,
                "barrier_timeout_s": self.limits.barrier_timeout_s,
                "poll_interval_s": self.limits.poll_interval_s,
                "settle_polls": self.limits.settle_polls,
                "startup_timeout_s": self.limits.startup_timeout_s,
                "status_timeout_s": self.limits.status_timeout_s,
                "worker_unhealthy_timeout_s": self.limits.worker_unhealthy_timeout_s,
            },
        }


def _image_section(server: Mapping[str, Any], key: str) -> tuple[str, str, str]:
    image = _section(server, key)
    _check_keys(image, _IMAGE_KEYS, f"server.{key}")
    return (
        _required_string(image.get("name"), f"server.{key}.name"),
        _required_string(image.get("tag"), f"server.{key}.tag"),
        _digest_ref(image.get("digest"), f"server.{key}.digest"),
    )


def validate_loom_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None = None,
    run_model: str | None = None,
) -> ResolvedLoomConfig:
    """Validate the loom template strictly; inherit run model/url."""

    if not isinstance(raw, Mapping):
        raise _fail("expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise _fail(str(exc)) from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise _fail("schema_version must be 1")

    server = _section(raw, "server")
    _check_keys(server, _SERVER_KEYS, "server")
    image = _image_section(server, "image")
    extractor_image = _image_section(server, "extractor_image")
    clickhouse_image = _image_section(server, "clickhouse_image")
    ch_config = _section(server, "clickhouse_config")
    _check_keys(ch_config, _CH_CONFIG_KEYS, "server.clickhouse_config")
    ch_pins_raw = _section(ch_config, "file_sha256")
    if not ch_pins_raw:
        raise _fail("server.clickhouse_config.file_sha256 must pin at least one file")
    clickhouse_config_sha256: dict[str, str] = {}
    for rel, expected in sorted(ch_pins_raw.items()):
        if (
            not isinstance(rel, str)
            or not rel.startswith("deploy/")
            or ".." in PurePosixPath(rel).parts
        ):
            raise _fail(
                f"server.clickhouse_config.file_sha256 entry {rel!r} must be a "
                "deploy/... path inside the plugin checkout"
            )
        clickhouse_config_sha256[rel] = _sha256_value(
            expected, f"server.clickhouse_config.file_sha256.{rel}"
        )
    for required_rel in (
        "deploy/clickhouse-config/lemmatizers.xml",
        "deploy/clickhouse-config/keeper.xml",
        "deploy/clickhouse-config/access_control.xml",
        "deploy/clickhouse-config/system_logs.xml",
        "deploy/clickhouse-config/nlp_user_settings.xml",
        "deploy/clickhouse-config/named_collections.xml.template",
        "deploy/lemmagen3/en.bin",
    ):
        if required_rel not in clickhouse_config_sha256:
            raise _fail(f"server.clickhouse_config.file_sha256 must pin {required_rel}")
    server_version = _required_string(server.get("version"), "server.version")
    if parse_loom_version(server_version) is None:
        raise _fail(f"server.version must be a semver 'X.Y.Z', got {server_version!r}")
    service_port = _positive_int(server.get("port"), "server.port")
    timezone_name = _required_string(server.get("timezone"), "server.timezone")

    plugin = _section(raw, "plugin")
    _check_keys(plugin, _PLUGIN_KEYS, "plugin")
    plugin_root = _required_string(plugin.get("root"), "plugin.root")
    if not Path(plugin_root).expanduser().is_absolute():
        raise _fail(f"plugin.root must be an absolute path, got {plugin_root!r}")
    plugin_version = _required_string(plugin.get("version"), "plugin.version")
    hooks_sha = _sha256_value(
        plugin.get("hooks_json_sha256"), "plugin.hooks_json_sha256"
    )
    pins_raw = _section(plugin, "file_sha256")
    if not pins_raw:
        raise _fail("plugin.file_sha256 must pin at least one file")
    root_path = Path(plugin_root).expanduser()
    file_sha256: dict[str, str] = {}
    for rel, expected in sorted(pins_raw.items()):
        if not isinstance(rel, str) or not rel.strip():
            raise _fail("plugin.file_sha256 keys must be non-empty strings")
        resolved = (root_path / rel).resolve()
        if not resolved.is_relative_to(root_path.resolve()):
            raise _fail(f"plugin.file_sha256 entry {rel!r} escapes plugin.root")
        if resolved.suffix not in (".mjs", ".json"):
            raise _fail(f"plugin.file_sha256 entry {rel!r} is not a .mjs/.json file")
        file_sha256[rel] = _sha256_value(expected, f"plugin.file_sha256.{rel}")
    for script in sorted({s for scripts in _EVENT_SCRIPTS.values() for s in scripts}):
        rel = f"hooks/{script}"
        if rel not in file_sha256:
            raise _fail(f"plugin.file_sha256 must pin the executed script {rel}")

    runtime = _section(raw, "runtime")
    _check_keys(runtime, _RUNTIME_KEYS, "runtime")
    node = _required_string(runtime.get("node"), "runtime.node")

    llm = _section(raw, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    llm_model = llm.get("model")
    if llm_model is None:
        if not run_model:
            raise _fail("llm.model is null and no run model to inherit")
        llm_model = run_model
    llm_model = _required_string(llm_model, "llm.model")
    llm_base_url = llm.get("base_url")
    if llm_base_url is None:
        if not run_base_url:
            raise _fail("llm.base_url is null and no run base_url to inherit")
        llm_base_url = run_base_url
    llm_base_url = _required_string(llm_base_url, "llm.base_url")
    llm_max_output = llm.get("max_output_tokens")
    if llm_max_output is not None:
        # Phase-0 G2: loom 1.4.2 has no server env knob for an output cap
        # (extraction caps are per-request), so a non-null value would be
        # a silent no-op. Refuse it instead of recording a fiction.
        raise _fail(
            "llm.max_output_tokens must be null (loom 1.4.2 exposes no such "
            "knob; extraction caps are per-request server-side)"
        )
    llm_key_env = _optional_name(llm.get("api_key_env"), "llm.api_key_env")
    llm_key_file = _token_file_ref(
        llm.get("api_key_token_file"), "llm.api_key_token_file"
    )
    if not llm_key_env and not llm_key_file:
        raise _fail(
            "llm credential reference is required (api_key_env or api_key_token_file)"
        )

    embedding = _section(raw, "embedding")
    _check_keys(embedding, _EMBEDDING_KEYS, "embedding")
    emb_base = _required_string(
        embedding.get("upstream_base_url"), "embedding.upstream_base_url"
    )
    emb_model = _required_string(embedding.get("model"), "embedding.model")
    emb_dims = _positive_int(embedding.get("dimensions"), "embedding.dimensions")
    if emb_dims != 2048:
        raise _fail(
            "embedding.dimensions must be 2048 (pinned Nemotron model parity "
            "with the other arms)"
        )
    emb_key_env = _optional_name(embedding.get("api_key_env"), "embedding.api_key_env")
    emb_key_file = _token_file_ref(
        embedding.get("api_key_token_file"), "embedding.api_key_token_file"
    )
    if not emb_key_env and not emb_key_file:
        raise _fail(
            "embedding credential reference is required (api_key_env or api_key_token_file)"
        )

    probe = _section(raw, "probe")
    _check_keys(probe, _PROBE_KEYS, "probe")
    mcp_toolset = _required_string(probe.get("mcp_toolset"), "probe.mcp_toolset")
    if mcp_toolset != "readonly":
        raise _fail(f"probe.mcp_toolset must be 'readonly', got {mcp_toolset!r}")
    mcp_mode = _required_string(probe.get("mcp_mode"), "probe.mcp_mode")
    if mcp_mode != "memory":
        raise _fail(f"probe.mcp_mode must be 'memory', got {mcp_mode!r}")
    mcp_schema_profile = _optional_name(
        probe.get("mcp_schema_profile"), "probe.mcp_schema_profile"
    )
    if mcp_schema_profile not in (None, "plugin"):
        raise _fail(
            f"probe.mcp_schema_profile must be null or 'plugin', got {mcp_schema_profile!r}"
        )
    max_calls = _positive_int(
        probe.get("max_calls_per_probe"), "probe.max_calls_per_probe"
    )

    limits_raw = _section(raw, "limits")
    _check_keys(limits_raw, _LIMITS_KEYS, "limits")
    limits = LoomLimits(
        max_rounds_per_family=_positive_int(
            limits_raw.get("max_rounds_per_family"), "limits.max_rounds_per_family"
        ),
        max_rounds_per_run=_positive_int(
            limits_raw.get("max_rounds_per_run"), "limits.max_rounds_per_run"
        ),
        hook_timeout_s=_positive_float(
            limits_raw.get("hook_timeout_s"), "limits.hook_timeout_s"
        ),
        barrier_timeout_s=_positive_float(
            limits_raw.get("barrier_timeout_s"), "limits.barrier_timeout_s"
        ),
        poll_interval_s=_positive_float(
            limits_raw.get("poll_interval_s"), "limits.poll_interval_s"
        ),
        settle_polls=_positive_int(
            limits_raw.get("settle_polls"), "limits.settle_polls"
        ),
        startup_timeout_s=_positive_float(
            limits_raw.get("startup_timeout_s"), "limits.startup_timeout_s"
        ),
        status_timeout_s=_positive_float(
            limits_raw.get("status_timeout_s"), "limits.status_timeout_s"
        ),
        worker_unhealthy_timeout_s=_positive_float(
            limits_raw.get("worker_unhealthy_timeout_s"),
            "limits.worker_unhealthy_timeout_s",
        ),
    )

    return ResolvedLoomConfig(
        image_name=image[0],
        image_tag=image[1],
        image_digest=image[2],
        extractor_image_name=extractor_image[0],
        extractor_image_tag=extractor_image[1],
        extractor_image_digest=extractor_image[2],
        clickhouse_image_name=clickhouse_image[0],
        clickhouse_image_tag=clickhouse_image[1],
        clickhouse_image_digest=clickhouse_image[2],
        clickhouse_config_sha256=clickhouse_config_sha256,
        server_version=server_version,
        service_port=service_port,
        timezone=timezone_name,
        plugin_root=plugin_root,
        plugin_version=plugin_version,
        hooks_json_sha256=hooks_sha,
        file_sha256=file_sha256,
        node=node,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_max_output_tokens=None,
        llm_api_key_env=llm_key_env,
        llm_api_key_token_file=llm_key_file,
        embedding_upstream_base_url=emb_base,
        embedding_model=emb_model,
        embedding_dimensions=emb_dims,
        embedding_api_key_env=emb_key_env,
        embedding_api_key_token_file=emb_key_file,
        mcp_toolset=mcp_toolset,
        mcp_mode=mcp_mode,
        mcp_schema_profile=mcp_schema_profile,
        max_calls_per_probe=max_calls,
        limits=limits,
    )


def verify_plugin_pins(resolved: ResolvedLoomConfig) -> None:
    """Check every pinned plugin file + node before any spend."""

    root = resolved.plugin_root_path
    if not root.is_dir():
        raise SessionActionError(
            f"loom: plugin root not found: {root} (check out ClickHouse/loom "
            f"at the pinned revision and point LOOM_PLUGIN_ROOT at its "
            f"integrations/codex-plugin directory)"
        )
    for rel, expected in sorted(resolved.file_sha256.items()):
        path = root / rel
        if not path.is_file():
            raise SessionActionError(f"loom: pinned plugin file missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise SessionActionError(
                f"loom: {rel} sha256 {actual} does not match the pin {expected}"
            )
    hooks_path = root / "hooks" / "hooks.json"
    if not hooks_path.is_file():
        raise SessionActionError(f"loom: pinned plugin file missing: {hooks_path}")
    actual_hooks = sha256_file(hooks_path)
    if actual_hooks != resolved.hooks_json_sha256:
        raise SessionActionError(
            f"loom: hooks/hooks.json sha256 {actual_hooks} does not match "
            f"the pin {resolved.hooks_json_sha256}"
        )
    node = resolved.resolved_node_path()
    if not node.is_file() or not os.access(node, os.X_OK):
        raise SessionActionError(f"loom: node runtime is not executable: {node}")


# ---------------------------------------------------------------------------
# Replay plan: recorded messages -> Codex hook events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HookEvent:
    event: str  # "UserPromptSubmit" | "PostToolUse" | "PostToolUseFailure" | "Stop"
    payload: dict[str, Any]


@dataclass
class ReplayPlan:
    events: list[HookEvent]
    user_prompts: int = 0
    tool_uses: int = 0
    stops: int = 0
    orphan_tool_results: int = 0
    unanswered_tool_calls: int = 0
    skipped_messages: int = 0


def _is_failure_result(message: Mapping[str, Any]) -> bool:
    if message.get("is_error") or message.get("isError") or message.get("error"):
        return True
    return False


def plan_hook_events(
    messages: Sequence[Mapping[str, Any]],
    pending_calls: dict[str, tuple[str, Any]],
) -> ReplayPlan:
    """Map one segment's recorded messages to the hooks Codex would fire.

    ``pending_calls`` carries tool calls whose results have not been
    seen yet across segment boundaries; it is updated in place.
    """

    plan = ReplayPlan(events=[])
    for message in messages:
        if not isinstance(message, Mapping):
            plan.skipped_messages += 1
            continue
        role = str(message.get("role") or "")
        if role == "user":
            text = as_text(message.get("content")).strip()
            if not text:
                plan.skipped_messages += 1
                continue
            plan.events.append(HookEvent("UserPromptSubmit", {"prompt": text}))
            plan.user_prompts += 1
        elif role == "assistant":
            calls = tool_call_parts(message)
            for call_id, name, arguments in calls:
                if call_id:
                    pending_calls[call_id] = (name, arguments)
                else:
                    plan.unanswered_tool_calls += 1
            text = as_text(message.get("content")).strip()
            if not calls and text:
                plan.events.append(HookEvent("Stop", {"last_assistant_message": text}))
                plan.stops += 1
            elif not calls:
                plan.skipped_messages += 1
        elif role == "tool":
            call_id = tool_result_id(message)
            pending = pending_calls.pop(call_id, None) if call_id else None
            if pending is None:
                plan.orphan_tool_results += 1
                continue
            name, arguments = pending
            event = (
                "PostToolUseFailure" if _is_failure_result(message) else "PostToolUse"
            )
            plan.events.append(
                HookEvent(
                    event,
                    {
                        "tool_name": name,
                        "tool_input": arguments,
                        "tool_response": as_text(message.get("content")),
                        "tool_use_id": call_id,
                    },
                )
            )
            plan.tool_uses += 1
        else:
            plan.skipped_messages += 1
    return plan


# ---------------------------------------------------------------------------
# Hook runner + MCP HTTP client (live) and their test seams
# ---------------------------------------------------------------------------

HookRunner = Callable[..., tuple[int, str, str]]
# Transport seam for the MCP client: (url, headers, body_bytes, timeout)
# -> (http_status, response_headers, body_bytes).
McpTransport = Callable[..., tuple[int, Mapping[str, str], bytes]]


def _subprocess_hook_runner(
    argv: Sequence[str],
    payload_text: str,
    *,
    timeout: float,
    cwd: Path,
    env: Mapping[str, str],
) -> tuple[int, str, str]:
    completed = subprocess.run(
        [str(item) for item in argv],
        input=payload_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(cwd),
        env=dict(env),
        shell=False,
        check=False,
    )
    return completed.returncode, completed.stdout or "", completed.stderr or ""


def _urllib_mcp_transport(
    url: str,
    *,
    headers: Mapping[str, str],
    body: bytes,
    timeout: float,
) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(
        url, data=body, headers=dict(headers), method="POST"
    )
    # The server is on loopback: never route it through an env proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return int(response.status), dict(response.headers.items()), response.read()
    except urllib.error.HTTPError as exc:
        raw = exc.read() if exc.fp else b""
        return int(exc.code), dict(exc.headers.items()) if exc.headers else {}, raw


def _header(headers: Mapping[str, str], name: str) -> str:
    for key, value in headers.items():
        if key.lower() == name.lower():
            return str(value)
    return ""


def _mcp_result_text(result: Mapping[str, Any]) -> str:
    content = result.get("content")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        if parts:
            return "\n".join(parts)
    structured = result.get("structuredContent")
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    return ""


class LoomMcpHttpClient:
    """Minimal Streamable-HTTP MCP client (initialize -> list/call).

    Phase-0 G4: the server answers JSON (we never ask for SSE), returns
    ``Mcp-Session-Id`` on initialize, and expects
    ``notifications/initialized`` before other methods.
    """

    def __init__(
        self,
        url: str,
        *,
        token: str,
        transport: McpTransport | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self._url = url
        self._token = token
        self._transport = transport or _urllib_mcp_transport
        self._timeout_s = float(timeout_s)
        self._session_id: str | None = None
        self._tools: list[dict[str, Any]] | None = None
        self._next_id = 0
        self._closed = False

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _rpc(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        notify: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notify:
            self._next_id += 1
            body["id"] = self._next_id
        if params is not None:
            body["params"] = dict(params)
        try:
            status, headers, raw = self._transport(
                self._url,
                headers=self._headers(),
                body=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                timeout=self._timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 - wrapped for the backend
            raise _McpTransportError(
                f"loom MCP transport failed: {type(exc).__name__}: {exc}"
            ) from exc
        session_id = _header(headers, "Mcp-Session-Id")
        if session_id:
            self._session_id = session_id
        if notify:
            if status not in (200, 202):
                raise _McpTransportError(f"loom MCP {method} answered HTTP {status}")
            return {}
        if status != 200:
            raise _McpTransportError(f"loom MCP {method} answered HTTP {status}")
        text = (
            raw.decode("utf-8", errors="replace")
            if isinstance(raw, (bytes, bytearray))
            else str(raw)
        )
        parsed: Any = None
        stripped = text.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
        if parsed is None:
            # SSE fallback: last data: line carrying a JSON object.
            for line in reversed(stripped.splitlines()):
                if line.startswith("data:"):
                    try:
                        parsed = json.loads(line[len("data:") :].strip())
                        break
                    except ValueError:
                        continue
        if not isinstance(parsed, Mapping):
            raise _McpTransportError(f"loom MCP {method} answered an unreadable body")
        if "error" in parsed:
            raise _McpTransportError(
                f"loom MCP {method} answered an error: {str(parsed.get('error'))[:200]}"
            )
        result = parsed.get("result")
        return dict(result) if isinstance(result, Mapping) else {}

    def _ensure_initialized(self) -> None:
        if self._session_id is not None:
            return
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "memroi-loom-arm", "version": "1"},
            },
        )
        if not self._session_id:
            raise _McpTransportError("loom MCP initialize returned no Mcp-Session-Id")
        self._rpc("notifications/initialized", notify=True)

    def list_tools(self) -> list[dict[str, Any]]:
        if self._tools is not None:
            return list(self._tools)
        self._ensure_initialized()
        result = self._rpc("tools/list")
        tools = result.get("tools")
        if not isinstance(tools, list):
            raise _McpTransportError("loom MCP tools/list answered no tools array")
        self._tools = [dict(tool) for tool in tools if isinstance(tool, Mapping)]
        return list(self._tools)

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> tuple[str, bool]:
        if self._closed:
            raise _McpTransportError("loom MCP client is closed")
        self._ensure_initialized()
        result = self._rpc("tools/call", {"name": name, "arguments": dict(arguments)})
        return _mcp_result_text(result), bool(result.get("isError"))

    def close(self) -> None:
        self._closed = True
        self._tools = None


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


@dataclass
class _Counters:
    rounds_claimed: int = 0
    captures: int = 0
    hook_calls: int = 0
    hook_failures: int = 0
    session_starts: int = 0
    user_prompts: int = 0
    tool_uses: int = 0
    stops: int = 0
    orphan_tool_results: int = 0
    unanswered_tool_calls: int = 0
    skipped_messages: int = 0
    primer_calls: int = 0
    primer_failures: int = 0
    probe_reads: int = 0
    barrier_polls: int = 0
    barrier_waits: int = 0
    barrier_wait_s_max: float = 0.0
    status_poll_failures: int = 0
    worker_unhealthy_polls: int = 0
    extraction_failed_items: int = 0
    mcp_tool_calls: int = 0
    mcp_tool_errors: int = 0
    mcp_tool_limit_hits: int = 0
    extraction_calls: int = 0
    extraction_prompt_tokens: int = 0
    extraction_completion_tokens: int = 0
    extraction_cached_tokens: int = 0
    extraction_cost_usd: float = 0.0
    embedding_calls: int = 0
    embedding_tokens: int = 0
    metering_complete: bool = False
    cap_exceeded: bool = False


_STATS_INT_KEYS = (
    "rounds_claimed",
    "captures",
    "hook_calls",
    "hook_failures",
    "session_starts",
    "user_prompts",
    "tool_uses",
    "stops",
    "orphan_tool_results",
    "unanswered_tool_calls",
    "skipped_messages",
    "primer_calls",
    "primer_failures",
    "probe_reads",
    "barrier_polls",
    "barrier_waits",
    "status_poll_failures",
    "worker_unhealthy_polls",
    "extraction_failed_items",
    "mcp_tool_calls",
    "mcp_tool_errors",
    "mcp_tool_limit_hits",
    "extraction_calls",
    "extraction_prompt_tokens",
    "extraction_completion_tokens",
    "extraction_cached_tokens",
    "embedding_calls",
    "embedding_tokens",
)


def _mcp_url_for(base_url: str, resolved: ResolvedLoomConfig) -> str:
    params = [f"toolset={resolved.mcp_toolset}", f"mode={resolved.mcp_mode}"]
    if resolved.mcp_schema_profile:
        params.append(f"schema_profile={resolved.mcp_schema_profile}")
    return f"{base_url.rstrip('/')}/mcp?" + "&".join(params)


class LoomBackend:
    """Per-family Loom backend over the plugin hook subprocesses + MCP."""

    name = "loom"

    def __init__(
        self,
        resolved_config: ResolvedLoomConfig,
        *,
        scenario_id: str,
        workdir: str | Path,
        budget_tokens: int | None,
        top_k: int,
        server: Any,
        hook_runner: HookRunner | None = None,
        mcp_client_factory: Callable[[Any], Any] | None = None,
        guard: BudgetGuard | None = None,
        run_counter: dict[str, Any] | None = None,
        run_lock: threading.Lock | None = None,
        run_token: str | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if (budget_tokens is not None and budget_tokens <= 0) or top_k <= 0:
            raise SessionActionError("loom backend budgets must be positive")
        if not str(scenario_id).strip():
            raise SessionActionError("loom backend requires a scenario_id")
        self.config = resolved_config
        self.scenario_id = str(scenario_id)
        self.workdir = Path(workdir).expanduser().resolve()
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        self.top_k = int(top_k)
        self.server = server
        self._hook_runner = hook_runner or _subprocess_hook_runner
        self._mcp_client_factory = mcp_client_factory
        self.guard = guard
        self.run_token = run_token or uuid.uuid4().hex[:8]
        self._run_counter: dict[str, Any] = (
            run_counter if run_counter is not None else {"rounds": 0}
        )
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
        with self._run_lock:
            self._ensure_telescope_baseline_locked()
        self._sleep = sleep_fn or time.sleep
        self._clock = clock or time.monotonic
        self._stats = _Counters()
        self._error: BaseException | None = None
        self._prepared = False
        self._closed = False
        self._lock = threading.Lock()
        self._pending_calls: dict[str, tuple[str, Any]] = {}
        self._stage_index = 0
        self._probe_index = 0
        self._mcp: Any = None
        self._probe_tools: CallableMemoryTools | None = None
        self._probe_errors: list[str] = []

    # -- paths / ids ---------------------------------------------------------

    @property
    def family_dir(self) -> Path:
        return self.workdir / f"{_safe_segment(self.scenario_id)}-{self.run_token}"

    @property
    def _home(self) -> Path:
        return self.family_dir / "home"

    @property
    def _tmp(self) -> Path:
        return self.family_dir / "tmp"

    @property
    def _cwd(self) -> Path:
        return self.family_dir / "cwd"

    @property
    def namespace(self) -> str:
        namespace_for = getattr(self.server, "namespace_for", None)
        if callable(namespace_for):
            return str(namespace_for(self.scenario_id))
        return loom_namespace(self.run_token, self.scenario_id)

    def _stage_session_id(self, index: int) -> str:
        return f"memroi-loom-{_safe_segment(self.scenario_id)}-{self.run_token}-stage{index}"

    def _base_url(self) -> str:
        base = getattr(self.server, "base_url", None)
        if callable(base):
            base = base()
        if not base:
            raise SessionActionError("loom backend: server exposes no base_url")
        return str(base).rstrip("/")

    def _writer_token(self) -> str:
        token = getattr(self.server, "writer_token", None)
        if callable(token):
            token = token()
        if token is None:
            # Fake servers in tests may omit the attribute; the synthesized
            # per-family config then carries no token (hooks no-op). The
            # real server always mints one at start.
            return ""
        return str(token)

    # -- prepare ---------------------------------------------------------------

    def prepare(self) -> None:
        if self._closed:
            raise SessionActionError("loom backend is closed")
        verify_plugin_pins(self.config)
        self._home.mkdir(mode=0o700, parents=True, exist_ok=True)
        loom_dir = self._home / ".loom"
        loom_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
        config_path = loom_dir / "config.json"
        payload = {
            "url": self._base_url(),
            "token": self._writer_token(),
            "org": LOOM_ORG,
            "namespace": self.namespace,
        }
        config_path.write_text(json.dumps(payload), encoding="utf-8")
        try:
            os.chmod(config_path, 0o600)
        except OSError:
            pass
        self._prepared = True

    def _hook_env(self) -> dict[str, str]:
        # Allowlist only: hooks need the local stack URL, the synthesized
        # per-family config (HOME) and mode knobs — never host credentials.
        return {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(self._home),
            "TMPDIR": str(self._tmp),
            "LOOM_BASE_URL": self._base_url(),
            "LOOM_MODE": "memory",
            "LOOM_NAMESPACE": self.namespace,
            "LOOM_ORG": LOOM_ORG,
            "LOOM_AGENT": LOOM_AGENT,
            "LOOM_PROJECT_NAME": _safe_segment(self.scenario_id)[:48],
            "LOOM_AUTO_SIGNUP": "off",
            "TZ": self.config.timezone,
        }

    # -- failures / caps ---------------------------------------------------------

    def _fail(self, message: str, exc: BaseException | None = None) -> Any:
        error = MemoryBackendError(message)
        with self._lock:
            self._error = error
            self._stats.metering_complete = False
        raise error from exc

    def _record_probe_error(self, text: str) -> None:
        with self._lock:
            self._probe_errors.append(str(text))

    def _claim_round_slot(self) -> None:
        limits = self.config.limits
        with self._lock:
            claimed = self._stats.rounds_claimed
        if claimed >= limits.max_rounds_per_family:
            with self._lock:
                self._stats.cap_exceeded = True
            self._fail(
                f"loom: round cap per family reached ({limits.max_rounds_per_family}) "
                f"for scenario {self.scenario_id}"
            )
        with self._run_lock:
            if (
                int(self._run_counter.get("rounds", 0) or 0)
                >= limits.max_rounds_per_run
            ):
                with self._lock:
                    self._stats.cap_exceeded = True
                self._fail(
                    f"loom: round cap per run reached ({limits.max_rounds_per_run}) "
                    f"at scenario {self.scenario_id}"
                )
            self._run_counter["rounds"] = (
                int(self._run_counter.get("rounds", 0) or 0) + 1
            )
        with self._lock:
            self._stats.rounds_claimed += 1
        if self.guard is not None:
            try:
                self.guard.reserve()
            except Exception as exc:
                self._fail(
                    f"loom: budget guard rejected round for scenario "
                    f"{self.scenario_id}: {type(exc).__name__}: {exc}",
                    exc,
                )

    # -- hook subprocess -----------------------------------------------------------

    def _call_hook(
        self,
        event: str,
        script: str,
        payload: Mapping[str, Any],
        *,
        session_id: str,
        timeout_s: float | None = None,
    ) -> str:
        argv = [
            str(self.config.resolved_node_path()),
            str(self.config.hook_script_path(script)),
            event,
            "codex",
        ]
        full_payload: dict[str, Any] = {
            "hook_event_name": event,
            "session_id": session_id,
            "cwd": str(self._cwd),
            "transcript_path": None,
        }
        full_payload.update(payload)
        timeout = (
            float(timeout_s)
            if timeout_s is not None
            else float(self.config.limits.hook_timeout_s)
        )
        try:
            exit_code, stdout, stderr = self._hook_runner(
                argv,
                json.dumps(full_payload, ensure_ascii=False),
                timeout=timeout,
                cwd=self._cwd,
                env=self._hook_env(),
            )
        except subprocess.TimeoutExpired:
            with self._lock:
                self._stats.hook_calls += 1
                self._stats.hook_failures += 1
            self._fail(
                f"loom: hook {event} ({script}) timed out after {timeout}s "
                f"for scenario {self.scenario_id}"
            )
        except Exception as exc:  # noqa: BLE001 - runner seam failures are backend errors
            with self._lock:
                self._stats.hook_calls += 1
                self._stats.hook_failures += 1
            self._fail(
                f"loom: hook {event} ({script}) failed for scenario "
                f"{self.scenario_id}: {type(exc).__name__}: {exc}",
                exc,
            )
        with self._lock:
            self._stats.hook_calls += 1
            if exit_code != 0:
                self._stats.hook_failures += 1
        if exit_code != 0:
            self._fail(
                f"loom: hook {event} ({script}) exited {exit_code} for scenario "
                f"{self.scenario_id}: {str(stderr or '')[:300]}"
            )
        return stdout or ""

    def _fire_event(
        self, event: str, payload: Mapping[str, Any], *, session_id: str
    ) -> int:
        fired = 0
        for script in _EVENT_SCRIPTS[event]:
            self._call_hook(event, script, payload, session_id=session_id)
            fired += 1
        return fired

    # -- telescoping settle ------------------------------------------------------------

    def _ensure_telescope_baseline_locked(self) -> dict[str, Any]:
        """Pin the run-wide settle baseline (caller holds the run lock)."""

        baseline = self._run_counter.get("loom_proxy_baseline")
        if isinstance(baseline, Mapping) and baseline:
            return dict(baseline)
        baseline0 = self._run_counter.get("loom_proxy_baseline0")
        if not (isinstance(baseline0, Mapping) and baseline0):
            server_baseline0 = getattr(self.server, "proxy_baseline0", None)
            if isinstance(server_baseline0, Mapping) and server_baseline0:
                baseline0 = dict(server_baseline0)
                self._run_counter["loom_proxy_baseline0"] = dict(baseline0)
        if isinstance(baseline0, Mapping) and baseline0:
            self._run_counter["loom_proxy_baseline"] = dict(baseline0)
            return dict(baseline0)
        snapshot = self._proxy_snapshot()
        if snapshot:
            self._run_counter["loom_proxy_baseline0"] = dict(snapshot)
            self._run_counter["loom_proxy_baseline"] = dict(snapshot)
            return dict(snapshot)
        return {}

    def _proxy_snapshot(self) -> dict[str, Any]:
        proxy = getattr(self.server, "proxy", None)
        snapshot = getattr(proxy, "snapshot", None)
        if not callable(snapshot):
            return {}
        try:
            result = snapshot()
        except Exception:  # noqa: BLE001 - judged at settle time
            return {}
        return dict(result) if isinstance(result, Mapping) else {}

    def _settle_proxy(self, *, stage_captures: int) -> None:
        with self._run_lock:
            baseline = self._ensure_telescope_baseline_locked()
            now = self._proxy_snapshot()
            if not baseline or not now:
                self._fail(
                    f"loom: proxy snapshot unavailable at settle for "
                    f"scenario {self.scenario_id} (baseline={'set' if baseline else 'empty'}, "
                    f"now={'set' if now else 'empty'}); refusing delta from zero"
                )
            missing_keys = [
                key
                for key in _TELESCOPE_SETTLED_KEYS
                if key not in now or key not in baseline
            ]
            if missing_keys:
                self._fail(
                    f"loom: proxy snapshot missing counters {missing_keys} at settle "
                    f"for scenario {self.scenario_id}; refusing partial delta"
                )

            def _delta(key: str) -> float:
                try:
                    return float(now.get(key) or 0.0) - float(baseline.get(key) or 0.0)
                except (TypeError, ValueError):
                    self._fail(
                        f"loom: non-numeric proxy counter {key!r} at settle "
                        f"for scenario {self.scenario_id}"
                    )
                    return 0.0  # unreachable; _fail raises

            negative = [key for key in _TELESCOPE_SETTLED_KEYS if _delta(key) < 0]
            if negative:
                self._fail(
                    f"loom: proxy counters moved backwards {negative} at settle "
                    f"for scenario {self.scenario_id} (counter reset breaks the "
                    f"telescoping baseline); refusing settle"
                )
            deltas: dict[str, float] = {
                key: _delta(key) for key in _TELESCOPE_SETTLED_KEYS
            }
            self._run_counter["loom_proxy_baseline"] = dict(now)
            for key, settled_key in _TELESCOPE_SETTLED_KEYS.items():
                if key == "llm_cost_usd":
                    total = float(self._run_counter.get(settled_key, 0.0) or 0.0)
                    self._run_counter[settled_key] = total + deltas[key]
                else:
                    total_int = int(self._run_counter.get(settled_key, 0) or 0)
                    self._run_counter[settled_key] = total_int + int(deltas[key])
            settled_usd = float(
                self._run_counter.get("loom_memory_settled_usd", 0.0) or 0.0
            )
            self._run_counter["loom_memory_settled_usd"] = (
                settled_usd + deltas["llm_cost_usd"]
            )
            global_llm_calls = int(
                self._run_counter.get("loom_settled_llm_calls", 0) or 0
            )
            baseline0 = self._run_counter.get("loom_proxy_baseline0")
            reconciles = isinstance(baseline0, Mapping) and bool(baseline0)
            if reconciles:
                for key, settled_key in _TELESCOPE_SETTLED_KEYS.items():
                    try:
                        expected = float(now.get(key) or 0.0) - float(
                            baseline0.get(key) or 0.0
                        )
                        settled_total = float(
                            self._run_counter.get(settled_key, 0) or 0
                        )
                    except (TypeError, ValueError):
                        reconciles = False
                        break
                    if key == "llm_cost_usd":
                        if abs(settled_total - expected) > 1e-9:
                            reconciles = False
                            break
                    elif int(settled_total) != int(expected):
                        reconciles = False
                        break
        llm_calls = int(deltas["llm_calls"])
        llm_cost = float(deltas["llm_cost_usd"])
        with self._lock:
            self._stats.extraction_calls += llm_calls
            self._stats.extraction_prompt_tokens += int(deltas["llm_prompt_tokens"])
            self._stats.extraction_completion_tokens += int(
                deltas["llm_completion_tokens"]
            )
            self._stats.extraction_cached_tokens += int(deltas["llm_cached_tokens"])
            self._stats.extraction_cost_usd += llm_cost
            self._stats.embedding_calls += int(deltas["embedding_calls"])
            self._stats.embedding_tokens += int(deltas["embedding_tokens"])
        if llm_cost > 0 and self.guard is not None:
            self.guard.record_cost(llm_cost)
        if stage_captures > 0 and global_llm_calls == 0:
            self._fail(
                f"loom: metered zero for scenario {self.scenario_id} "
                f"(stage_captures={stage_captures}, "
                f"settled_llm_calls_run_wide=0); refusing silent unmetered memory"
            )
        with self._lock:
            self._stats.metering_complete = bool(reconciles) and (
                stage_captures == 0 or global_llm_calls > 0
            )

    def settle_after_probes(self) -> None:
        """Final telescoping settle (probe-window LLM/embedding calls)."""

        self._settle_proxy(stage_captures=0)

    def _settle_quiet(self, context: str) -> None:
        try:
            self._settle_proxy(stage_captures=0)
        except Exception as exc:  # noqa: BLE001 - recorded, not masking
            self._record_probe_error(
                f"{context}: settle failed: {type(exc).__name__}: {exc}"
            )

    # -- barrier ---------------------------------------------------------------------

    def _extraction_scope(self, session_id: str) -> dict[str, Any]:
        return {
            "org": LOOM_ORG,
            "namespace": self.namespace,
            "agent": LOOM_AGENT,
            "session_id": session_id,
        }

    def _worker_healthy(self, body: Any) -> bool:
        if not isinstance(body, Mapping):
            self._fail("loom: workers.status answered a non-object body")
        workers = body.get("workers")
        if not isinstance(workers, Mapping) or "extraction_queue" not in workers:
            self._fail("loom: workers.status carries no extraction_queue entry")
        entry = workers.get("extraction_queue")
        if not isinstance(entry, Mapping):
            self._fail("loom: workers.status extraction_queue entry is malformed")
        return entry.get("effective") is True and entry.get("enabled") is True

    def _require_worker_healthy(self, when: str) -> None:
        fetch = getattr(self.server, "workers_status", None)
        if not callable(fetch):
            self._fail(f"loom: server exposes no workers_status ({when})")
        try:
            body = fetch()
        except LoomStatusError as exc:
            self._fail(
                f"loom: workers.status failed {when} for scenario "
                f"{self.scenario_id}: {exc}",
                exc,
            )
        if not self._worker_healthy(body):
            self._fail(
                f"loom: extraction_queue worker is not healthy {when} "
                f"for scenario {self.scenario_id}"
            )

    def _wait_barrier(self, session_id: str, *, expect_batch: bool) -> None:
        limits = self.config.limits
        fetch_status = getattr(self.server, "extraction_status", None)
        fetch_workers = getattr(self.server, "workers_status", None)
        if not callable(fetch_status) or not callable(fetch_workers):
            self._fail("loom: server exposes no observational status calls")
        scope = self._extraction_scope(session_id)
        started = self._clock()
        deadline = started + float(limits.barrier_timeout_s)
        settle_streak = 0
        seen_any = False
        unhealthy_since: float | None = None
        polls = 0
        try:
            while True:
                polls += 1
                with self._lock:
                    self._stats.barrier_polls += 1
                body: Any = None
                try:
                    body = fetch_status(scope)
                except LoomStatusError as exc:
                    if exc.status_code in (401, 403):
                        self._fail(
                            f"loom: extraction_status refused (HTTP {exc.status_code}) "
                            f"for scenario {self.scenario_id}: {exc}",
                            exc,
                        )
                    with self._lock:
                        self._stats.status_poll_failures += 1
                if body is not None:
                    if not isinstance(body, Mapping):
                        self._fail("loom: extraction_status answered a non-object body")
                    pending = body.get("pending")
                    failed = body.get("failed")
                    batches = body.get("batches")
                    if (
                        isinstance(pending, bool)
                        or not isinstance(pending, int)
                        or isinstance(failed, bool)
                        or not isinstance(failed, int)
                        or not isinstance(batches, list)
                    ):
                        self._fail(
                            "loom: extraction_status answered a malformed shape "
                            f"(pending={pending!r}, failed={failed!r}, "
                            f"batches={'list' if isinstance(batches, list) else type(batches).__name__})"
                        )
                    if batches:
                        seen_any = True
                    if failed > 0:
                        with self._lock:
                            self._stats.extraction_failed_items += failed
                        self._fail(
                            f"loom: extraction failed items in stage scope for "
                            f"scenario {self.scenario_id} (failed={failed}, "
                            f"pending={pending}, seen_any={seen_any})"
                        )
                    ready = (
                        pending == 0 and failed == 0 and (seen_any or not expect_batch)
                    )
                    settle_streak = settle_streak + 1 if ready else 0
                # Worker health is checked on EVERY poll, including the
                # poll that would close the barrier: extraction reaching
                # pending==0 while the queue worker is down proves
                # nothing about the next stage (review finding, phase A).
                # The barrier only closes on a poll whose own worker
                # check answered healthy.
                worker_healthy_this_poll = False
                try:
                    workers_body = fetch_workers()
                except LoomStatusError as exc:
                    if exc.status_code in (401, 403):
                        self._fail(
                            f"loom: workers.status refused (HTTP {exc.status_code}) "
                            f"for scenario {self.scenario_id}: {exc}",
                            exc,
                        )
                    with self._lock:
                        self._stats.status_poll_failures += 1
                    workers_body = None
                if workers_body is not None:
                    if self._worker_healthy(workers_body):
                        worker_healthy_this_poll = True
                        unhealthy_since = None
                    else:
                        with self._lock:
                            self._stats.worker_unhealthy_polls += 1
                        now = self._clock()
                        if unhealthy_since is None:
                            unhealthy_since = now
                        elif now - unhealthy_since > float(
                            limits.worker_unhealthy_timeout_s
                        ):
                            self._fail(
                                f"loom: extraction_queue worker unhealthy for "
                                f"> {limits.worker_unhealthy_timeout_s}s at the stage "
                                f"barrier for scenario {self.scenario_id}"
                            )
                if (
                    settle_streak >= int(limits.settle_polls)
                    and worker_healthy_this_poll
                ):
                    break
                if self._clock() >= deadline:
                    self._fail(
                        f"loom: stage barrier timed out after "
                        f"{limits.barrier_timeout_s}s for scenario "
                        f"{self.scenario_id} (polls={polls}, seen_any={seen_any}, "
                        f"expect_batch={expect_batch})"
                    )
                self._sleep(float(limits.poll_interval_s))
        finally:
            waited = self._clock() - started
            with self._lock:
                self._stats.barrier_waits += 1
                if waited > self._stats.barrier_wait_s_max:
                    self._stats.barrier_wait_s_max = float(waited)

    # -- ingest --------------------------------------------------------------------------

    def ingest(self, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return self.ingest_rounds(split_rounds(messages))

    def _normalize_records(self, items: Sequence[Any]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for index, item in enumerate(items):
            if isinstance(item, Mapping):
                records.append(
                    {
                        "round_id": str(
                            item.get("round_id") or f"{self.scenario_id}-r{index + 1}"
                        ),
                        "messages": list(item.get("messages") or []),
                    }
                )
            else:
                records.append(
                    {
                        "round_id": f"{self.scenario_id}-r{index + 1}",
                        "messages": list(item),
                    }
                )
        return records

    def ingest_rounds(self, segments: Sequence[Any]) -> dict[str, Any]:
        """Replay one stage through the hooks, hand off, then barrier + settle."""

        self.prepare()
        records = self._normalize_records(list(segments))
        self._stage_index += 1
        seed_session = self._stage_session_id(self._stage_index)
        fired = 0
        stage_user_prompts = 0
        stage_stops = 0
        # Phase-0 hand-off threshold is 40 BYTES of journaled user+assistant
        # text (loom-session-memory MIN_TEXT_BYTES), not characters.
        stage_turn_bytes = 0
        try:
            self._call_hook(
                "SessionStart",
                _PRIMER_SCRIPT,
                {"source": "startup"},
                session_id=seed_session,
            )
            with self._lock:
                self._stats.session_starts += 1
            for record in records:
                self._claim_round_slot()
                turn_id = str(record["round_id"])
                plan = plan_hook_events(record["messages"], self._pending_calls)
                with self._lock:
                    s = self._stats
                    s.orphan_tool_results += plan.orphan_tool_results
                    s.unanswered_tool_calls += plan.unanswered_tool_calls
                    s.skipped_messages += plan.skipped_messages
                stage_user_prompts += plan.user_prompts
                stage_stops += plan.stops
                for item in plan.events:
                    payload = dict(item.payload)
                    payload["turn_id"] = turn_id
                    if item.event == "UserPromptSubmit":
                        stage_turn_bytes += len(
                            str(payload.get("prompt") or "").encode("utf-8")
                        )
                    elif item.event == "Stop":
                        stage_turn_bytes += len(
                            str(payload.get("last_assistant_message") or "").encode(
                                "utf-8"
                            )
                        )
                    fired += self._fire_event(
                        item.event, payload, session_id=seed_session
                    )
                    with self._lock:
                        s = self._stats
                        if item.event == "UserPromptSubmit":
                            s.user_prompts += 1
                        elif item.event in ("PostToolUse", "PostToolUseFailure"):
                            s.tool_uses += 1
                        elif item.event == "Stop":
                            s.stops += 1
            # One accounting unit per stage (review finding, phase A): a
            # stage captures iff its journaled turns jointly satisfy the
            # hand-off predicate — user and assistant texts may be split
            # across segments (part2 clean split), so per-segment pairing
            # would both miss captures and skip the metered-zero check.
            expect_batch = (
                stage_user_prompts >= 1 and stage_stops >= 1 and stage_turn_bytes >= 40
            )
            stage_captures = 1 if expect_batch else 0
            if stage_captures:
                with self._lock:
                    self._stats.captures += 1
            if stage_user_prompts >= 1 and stage_stops >= 1:
                # Stage hand-off: the pinned SessionEnd subset queues this
                # stage's deferred extraction (loom-session-memory).
                fired += self._fire_event("SessionEnd", {}, session_id=seed_session)
                self._wait_barrier(seed_session, expect_batch=expect_batch)
            elif fired:
                self._wait_barrier(seed_session, expect_batch=False)
        except MemoryBackendError:
            self._settle_quiet("ingest failure")
            raise
        self._settle_proxy(stage_captures=stage_captures)
        return {"hook_events": fired}

    # -- recall (primer) -------------------------------------------------------------------

    def _primer_text(self, stdout: str) -> str:
        text = stdout or ""
        stripped = text.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if isinstance(parsed, Mapping):
                output = parsed.get("hookSpecificOutput")
                if isinstance(output, Mapping):
                    return str(output.get("additionalContext") or "")
                if not parsed:
                    return ""
        return text

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        """Probe read: one SessionStart primer in a fresh probe session.

        ``query`` is unused on purpose: SessionStart has no prompt field
        (phase-0 G3/G4); searching by query is the MCP tools' job.
        """

        del query
        self.prepare()
        with self._lock:
            self._probe_index += 1
            index = self._probe_index
            self._stats.primer_calls += 1
        if probe_id:
            probe_session = (
                f"memroi-loom-{_safe_segment(self.scenario_id)}-"
                f"{self.run_token}-probe-{_safe_segment(str(probe_id))}"
            )
        else:
            probe_session = (
                f"memroi-loom-{_safe_segment(self.scenario_id)}-"
                f"{self.run_token}-probe-{index}"
            )
        self._require_worker_healthy("before the probe")
        started = time.perf_counter()
        try:
            try:
                stdout = self._call_hook(
                    "SessionStart",
                    _PRIMER_SCRIPT,
                    {"source": "startup"},
                    session_id=probe_session,
                )
            except MemoryBackendError:
                with self._lock:
                    self._stats.primer_failures += 1
                raise
            context = self._primer_text(stdout)
            self._require_worker_healthy("after the probe")
        finally:
            self._settle_quiet("after the probe primer")
        duration = (time.perf_counter() - started) * 1000.0
        with self._lock:
            self._stats.probe_reads += 1
        lines = [line for line in context.splitlines() if line.strip()]
        tokens = token_count(context) if context.strip() else 0
        return MemoryContext(
            text=context,
            chunks=lines,
            tokens=tokens,
            item_count=len(lines),
            omitted_count=0,
            diagnostics={
                "backend": self.name,
                "scenario_id": self.scenario_id,
                "namespace": self.namespace,
                "probe_session": probe_session,
                "deviation": LOOM_RENDER_DEVIATION,
                "context_tokens_raw": token_count(context) if context else 0,
                "primer_failure": False,
                "duration_ms": round(duration, 3),
            },
        )

    # -- MCP probe tools ---------------------------------------------------------------------

    def _viewer_token(self) -> str:
        fetch = getattr(self.server, "family_viewer_token", None)
        if callable(fetch):
            return str(fetch(self.scenario_id) or "")
        token = getattr(self.server, "viewer_token", None)
        if callable(token):
            token = token(self.scenario_id)
        return str(token or "")

    def _default_mcp_client(self) -> LoomMcpHttpClient:
        mcp_url = getattr(self.server, "mcp_url", None)
        url = mcp_url() if callable(mcp_url) else None
        if not url:
            url = _mcp_url_for(self._base_url(), self.config)
        return LoomMcpHttpClient(url, token=self._viewer_token())

    def probe_tools(self) -> CallableMemoryTools:
        """The server's readonly MCP tools on a per-family viewer connection."""

        self.prepare()
        with self._lock:
            if self._probe_tools is not None:
                return self._probe_tools
        try:
            client = self._mcp
            if client is None:
                client = (
                    self._mcp_client_factory(self)
                    if self._mcp_client_factory is not None
                    else self._default_mcp_client()
                )
                self._mcp = client
            listed = client.list_tools()
        except MemoryBackendError:
            raise
        except Exception as exc:  # noqa: BLE001 - probe preparation failure
            self._fail(
                f"loom: MCP tools/list failed for {self.scenario_id}: "
                f"{type(exc).__name__}: {exc}",
                exc,
            )
        tools: list[Mapping[str, Any]] = []
        for tool in listed or []:
            if not isinstance(tool, Mapping):
                continue
            annotations = tool.get("annotations")
            if not (
                isinstance(annotations, Mapping)
                and annotations.get("readOnlyHint") is True
            ):
                self._fail(
                    f"loom: MCP tool {tool.get('name')!r} is not marked "
                    f"read-only (readOnlyHint); refusing probe tools for "
                    f"{self.scenario_id}"
                )
            tools.append(tool)
        if not tools:
            self._fail(f"loom: MCP tools/list returned no tools for {self.scenario_id}")
        with self._lock:
            self._probe_tools = CallableMemoryTools(
                tools,
                caller=self.call_mcp_tool,
                max_calls=self.config.max_calls_per_probe,
                on_limit_hit=self.note_mcp_limit_hit,
            )
            return self._probe_tools

    def call_mcp_tool(
        self, name: str, arguments: Mapping[str, Any]
    ) -> tuple[str, bool]:
        client = self._mcp
        if client is None:
            self._fail(f"loom: MCP client for {self.scenario_id} is not running")
        try:
            text, is_error = client.call_tool(name, arguments)
        except Exception as exc:  # noqa: BLE001 - transport fails the probe
            self._fail(
                f"loom: MCP {name} failed for {self.scenario_id}: "
                f"{type(exc).__name__}: {exc}",
                exc,
            )
        with self._lock:
            self._stats.mcp_tool_calls += 1
            if is_error:
                self._stats.mcp_tool_errors += 1
        return str(text), bool(is_error)

    def note_mcp_limit_hit(self) -> None:
        with self._lock:
            self._stats.mcp_tool_limit_hits += 1

    # -- stats / close ---------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        with self._lock:
            s = self._stats
            row = {key: getattr(s, key) for key in _STATS_INT_KEYS}
            row["extraction_cost_usd"] = float(s.extraction_cost_usd)
            row["embedding_cost_usd"] = 0.0
            row["barrier_wait_s_max"] = float(s.barrier_wait_s_max)
            row["metering_complete"] = bool(s.metering_complete)
            row["cap_exceeded"] = bool(s.cap_exceeded)
            row["error"] = (
                f"{type(self._error).__name__}: {self._error}"
                if self._error is not None
                else None
            )
            row["probe_errors"] = list(self._probe_errors)
        row["scenario_id"] = self.scenario_id
        row["namespace"] = self.namespace
        return row

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        row: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key in _STATS_INT_KEYS:
            row[key] = int(after.get(key) or 0) - int(before.get(key) or 0)
        row["extraction_cost_usd"] = float(
            after.get("extraction_cost_usd") or 0.0
        ) - float(before.get("extraction_cost_usd") or 0.0)
        row["embedding_cost_usd"] = 0.0
        row["barrier_wait_s_max"] = after.get("barrier_wait_s_max", 0.0)
        row["metering_complete"] = bool(after.get("metering_complete"))
        row["cap_exceeded"] = bool(after.get("cap_exceeded"))
        row["error"] = after.get("error")
        before_errors = before.get("probe_errors") or []
        after_errors = after.get("probe_errors") or []
        if isinstance(before_errors, list) and isinstance(after_errors, list):
            row["probe_errors"] = list(after_errors[len(before_errors) :])
        else:
            row["probe_errors"] = list(after_errors)  # type: ignore[arg-type]
        return row

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        client = self._mcp
        self._mcp = None
        if client is not None:
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 - best-effort teardown
                    pass


__all__ = [
    "LOOM_AGENT",
    "LOOM_INGEST_FORMAT",
    "LOOM_MIN_LIVE_VERSION",
    "LOOM_ORG",
    "LOOM_RENDER_DEVIATION",
    "LOOM_VERSION",
    "HookEvent",
    "LoomBackend",
    "LoomLimits",
    "LoomMcpHttpClient",
    "LoomStatusError",
    "ReplayPlan",
    "ResolvedLoomConfig",
    "HookRunner",
    "McpTransport",
    "loom_namespace",
    "parse_loom_version",
    "plan_hook_events",
    "resolve_secret",
    "sha256_file",
    "validate_loom_config",
    "verify_plugin_pins",
]
