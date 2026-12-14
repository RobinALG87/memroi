"""Supermemory memory arm (``supermemory``): Supermemory Local + its Codex plugin.

Everything runs on the operator's machine. One pinned Supermemory Local
server (``supermemory-server`` 0.0.9, the developer's self-hosted
binary; started by ``harness/supermemory_server.py``) serves the whole
run, and the adapter emulates a Codex CLI host for the pinned official
Supermemory Codex plugin (npm ``codex-supermemory`` 1.2.1, published
by Supermemory, MIT; pins in ``configs/supermemory.json``): it spawns
the plugin's real hook entrypoints (``dist/hooks/session-start.js`` /
``dist/hooks/recall.js`` / ``dist/hooks/flush.js``) as subprocesses
with Codex-shaped JSON on stdin and parses
``hookSpecificOutput.additionalContext`` back into the benchmark's
``MemoryContext`` slot. Memory is written only by the plugin's Stop
hook (``flush.js``); per-probe auto-injection runs the plugin's
SessionStart (profile) and UserPromptSubmit (``recall.js``) hooks, while
deeper probe-time retrieval is exposed via the agent-callable read-only
``search_memory`` tool (``POST /ns/{containerTag}/search``). The stage
barrier also uses the read-only document status lookup
(``GET /v3/documents/{id}?namespace={containerTag}``).

How the developer ships it (read from the plugin README "Configure
local REST", the Supermemory Local docs and the 0.0.9 release,
2026-12-11) and what the harness keeps:

- the plugin points at the local server with ``baseUrl`` (here the
  run's ``http://127.0.0.1:<port>``), ``apiVersion: "v5"`` (required
  for server 0.0.9+) and the key the local server prints on first boot
  (passed as ``SUPERMEMORY_CODEX_API_KEY``, the plugin's own env
  override). The hosted MCP transport is never started (all-local
  setup; the plugin README's "REST-hooks-only memory").
- installer defaults in ``~/.codex/supermemory.json``:
  ``recallMode="direct"`` and ``captureEveryNTurns=0`` (capture at
  session end / Stop), plus one ``projectContainerTag`` per family
  (the plugin's documented override), so each scenario family is its
  own memory space on the shared server.
- write path: every Codex Stop fires ``flush.js`` once. The plugin reads
  the delta since its own cursor from ``transcript_path``, drops
  ``<private>`` content and re-serializes the records (so it is not the
  raw rollout) and POSTs the result to ``/ns/{containerTag}/document``
  with ``id`` = the Codex session id. The Stop POST carries ``content``,
  ``id``, ``metadata`` and ``supportingContext`` (the plugin's fixed
  user-entity context: flush.js:8002, body built at 6921), and no
  ``dreaming`` field. The POST has a
  25 s timeout and no retry; the plugin's cursor moves only when the
  server accepts it, so the next Stop resends what was not accepted. The
  rollout rows carry the corpus' real recorded times; the plugin's own
  ``metadata.timestamp`` is its wall clock (product behaviour, kept).
- consolidation: Supermemory 0.0.9 exposes ``dreamingStatus`` on its
  v3 document GET (``GET /v3/documents/{id}?namespace={containerTag}``),
  where ``status=done`` is set after text extraction/indexing and
  ``dreamingStatus`` transitions from ``dreaming`` to ``done`` once the
  deferred memory agent finishes. The barrier polls that endpoint up to
  ``stage_deadline_s`` (1800 s) after the stage's last Stop or
  ``barrier_timeout_s`` after the barrier starts, whichever comes first,
  and exits early once ``status == "done"`` and ``dreamingStatus == "done"``
  remain steady across ``max(settle_s, poll_interval_s)`` (or immediately on
  ``status == "failed"``). When ``dreamingStatus`` is absent (legacy v5
  shape), the full window is held. Every poll (``poll_interval_s``) first
  checks that the server process is alive: a dead process fails the family
  at once. A read that fails with the process alive (timeout, connection
  error, 5xx, unreadable body or no ``status``) is counted in
  ``status_poll_failures`` and the next poll reads again; inside the window
  such failures never fail the family. A 404 after a saved Stop, a refused
  key (401/403) and any other answer outside 2xx and 5xx (a 4xx, or a
  redirect the client did not follow) fail it at once. The end-of-window
  read must answer: it is retried every poll for at most 120 s
  (``FINAL_READ_GRACE_S``) after the window's end, and if no read answers
  within that time with the process alive, the family fails. The last
  attempt may wait one ``status_timeout_s`` (30 s by default) for its answer,
  so the barrier ends at the latest at the window's end + 120 s + one read
  timeout. The first answered read at completion or window's end is the
  stage's product result: ``done`` (``documents_done``), ``failed``
  (``documents_failed``), or any other status (``documents_unfinished``). The
  probe reads whatever memory exists.
- memory model & embeddings: the server's own OpenAI-compatible LLM slot
  (``OPENAI_BASE_URL``/``OPENAI_MODEL``) points at the run's metering
  proxy, which forwards to the run's provider model and sets the run's
  single ``memory_reasoning_effort``; every memory LLM call is metered
  and charged to the budget. When ``embedding`` is configured (as in the
  shipped template), embeddings route through the same metering proxy to
  the local GPU ``nemotron-3-embed-1b-bf16`` (1536 dims, matching
  pgvector's 2000-dim HNSW cap) via
  ``SUPERMEMORY_EMBEDDING_PROVIDER=openai-compatible`` instead of CPU
  ``Xenova/bge-base-en-v1.5``.
- server knobs: ``SUPERMEMORY_INGEST_CONCURRENCY`` (vendor default 2;
  here ``server.ingest_concurrency`` = 12) and ``SUPERMEMORY_EMBEDDING_RAM_LIMIT``
  (vendor default 1gb; here ``server.embedding_ram_limit`` = "2gb") are
  set from the template. Every family of the arm shares this one server
  (families run in parallel) and the vendor defaults are sized for one
  user; a server per family does not fit the machine's RAM. An absent key
  leaves the vendor default. The server's startup log names
  ``SUPERMEMORY_EMBEDDING_RAM_LIMIT`` as the setting to change. The slot
  timeout (``SUPERMEMORY_INGEST_SLOT_TIMEOUT_MS``, 45 min), the local
  embedding pool and the embedding model stay at their vendor defaults.
- read path: SessionStart injects the profile and UserPromptSubmit
  injects up to 5 fresh search results (``maxMemories``), each cut to
  300 characters by the plugin; both blocks reach the agent verbatim.
  The recall block ends with an instruction naming the plugin's
  ``search_memory`` tool (``formatRecall``, lines 5400-5412), which the
  harness fulfills via ``SupermemoryBackend.probe_tools()`` over
  ``POST /ns/{containerTag}/search`` (unclipped hybrid results).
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
import urllib.parse
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from harness.codex_transcript import (
    REAL_TIME_STEP,
    first_segment_timestamp,
    render_codex_rollout,
    session_meta_record,
)
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError, split_rounds
from harness.run_retention import KEEP_STORE_DEFAULT
from harness.session_action_providers import BudgetGuard
from harness.session_action_baselines import (
    CallableMemoryTools,
    DEFAULT_MEMORY_TOOL_MAX_CALLS,
    MemoryContext,
    SessionActionError,
    pack_complete_context,
    token_count,
)

SUPERMEMORY_RENDER_DEVIATION = (
    "codex-hook ingest: the shared renderer's Codex rollout rows (session_meta "
    "once per family transcript, then event_msg/response_item twins for user "
    "texts, intermediate assistant texts, tool calls, tool results and the "
    "final assistant text, with the corpus' real recorded times) are appended "
    "verbatim to one transcript per family; the pinned plugin's Stop hook "
    "(flush.js) reads the delta since its own cursor, drops <private> content "
    "and re-serializes the records (it is not the raw delta) before it uploads "
    "the result as the session document, so what Supermemory keeps is decided "
    "by the plugin and the local server. part2 of a mid-round checkpoint is the "
    "clean continuation (no row is written twice)"
)

SUPERMEMORY_INGEST_FORMAT = (
    "Codex rollout delta per Stop, <private> stripped and re-serialized by the "
    "official plugin (POST /ns/{projectContainerTag}/document, id = Codex session id)"
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PLACEHOLDER_RE = re.compile(r"<[^>]+>")
_SAVED_MARKER = "saved this turn"
_DONE = "done"
_FAILED = "failed"
# The end-of-window status read is retried every poll for at most this many
# seconds after the window's end; earlier failed reads are only counted.
FINAL_READ_GRACE_S = 120
_TOP_KEYS = frozenset(
    {
        "schema_version",
        "plugin",
        "server",
        "llm",
        "embedding",
        "plugin_config",
        "limits",
    }
)
_PLUGIN_KEYS = frozenset(
    {
        "root",
        "package",
        "version",
        "tarball_sha256",
        "package_json_sha256",
        "entrypoints",
        "entrypoint_sha256",
        "node",
    }
)
_ENTRYPOINT_KEYS = frozenset({"session_start", "user_prompt_submit", "stop"})
_SERVER_KEYS = frozenset(
    {
        "binary",
        "version",
        "binary_sha256",
        "model_cache_dir",
        "ingest_concurrency",
        "embedding_ram_limit",
    }
)
_SERVER_PLATFORMS = frozenset(
    {"linux-x64", "linux-arm64", "darwin-x64", "darwin-arm64"}
)
_LLM_KEYS = frozenset({"model", "base_url", "api_key_env", "api_key_token_file"})
_EMBEDDING_KEYS = frozenset(
    {"upstream_base_url", "model", "dimensions", "api_key_env", "api_key_token_file"}
)
_MAX_PGVECTOR_HNSW_DIMS = 2000
SUPERMEMORY_API_VERSION = "v5"
_PLUGIN_CONFIG_KEYS = frozenset({"recallMode", "captureEveryNTurns"})
_LIMITS_KEYS = frozenset(
    {
        "max_rounds_per_probe",
        "max_rounds_per_run",
        "hook_timeout_s",
        "user_prompt_hook_timeout_s",
        "stop_timeout_s",
        "barrier_timeout_s",
        "stage_deadline_s",
        "poll_interval_s",
        "settle_s",
        "status_timeout_s",
        "startup_timeout_s",
    }
)
_ENTRYPOINT_FOR_EVENT = {
    "SessionStart": "session_start",
    "UserPromptSubmit": "user_prompt_submit",
    "Stop": "stop",
}
# Installer registration (codex-supermemory 1.2.1 cli.js): hook
# timeouts in seconds; Stop is registered async (background) there.
_INSTALLER_TIMEOUTS = {"SessionStart": 30, "UserPromptSubmit": 60, "Stop": 30}

_TOOL_FED_PAYLOAD_TYPES = frozenset(
    {"function_call", "function_call_output", "FunctionCall", "FunctionCallOutput"}
)

_TELEMETRY_ENV_PREFIXES = ("FAKE_SUPERMEMORY_",)


def _err(message: str) -> SessionActionError:
    return SessionActionError(f"supermemory config: {message}")


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise _err(f"unknown keys in {label}: {unknown}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise _err(f"'{key}' must be an object")
    return value


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _err(f"{label} must be a non-empty string")
    if _PLACEHOLDER_RE.search(value):
        raise _err(f"{label} still holds a placeholder: {value!r}")
    return value


def _optional_string(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _required_string(value, label)


def _absolute_path(value: str, label: str) -> str:
    if not Path(value).expanduser().is_absolute():
        raise _err(f"{label} must be an absolute path, got {value!r}")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _err(f"{label} must be a positive integer")
    return value


def _positive_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _err(f"{label} must be > 0")
    return float(value)


def _non_negative_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise _err(f"{label} must be a number >= 0")
    return float(value)


def _sha256_value(value: Any, label: str) -> str:
    text = _required_string(value, label)
    if not _SHA256_RE.fullmatch(text):
        raise _err(f"{label} must be a 64-hex sha256")
    return text


def resolve_secret(env_name: str | None, token_file: str | None, label: str) -> str:
    """Resolve a credential by reference (env wins, else token file).

    The value stays in memory only; callers never log or persist it.
    """

    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    if token_file:
        path = Path(token_file).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise SessionActionError(
                f"supermemory: {label} token file is not readable: {path} "
                f"(set {env_name or 'the env variable'} or create the file)"
            ) from exc
        if value:
            return value
        raise SessionActionError(f"supermemory: {label} token file is empty: {path}")
    raise SessionActionError(
        f"supermemory: {label} is not available (expected env {env_name or '<unset>'})"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def supermemory_container_tag(run_token: str, scenario_id: str) -> str:
    """Deterministic per-family container tag (the plugin's projectContainerTag)."""

    safe = re.sub(r"[^A-Za-z0-9_]", "_", str(scenario_id))
    return f"memroi_sm_{run_token}_{safe}"


@dataclass(frozen=True)
class SupermemoryLimits:
    max_rounds_per_probe: int
    max_rounds_per_run: int
    hook_timeout_s: float
    user_prompt_hook_timeout_s: float
    stop_timeout_s: float
    barrier_timeout_s: float
    stage_deadline_s: float
    poll_interval_s: float
    settle_s: float
    status_timeout_s: float
    startup_timeout_s: float


@dataclass(frozen=True)
class ResolvedSupermemoryConfig:
    plugin_root: str
    plugin_package: str
    plugin_version: str
    tarball_sha256: str
    package_json_sha256: str
    entrypoints: dict[str, str]
    entrypoint_sha256: dict[str, str]
    node: str
    server_binary: str
    server_version: str
    server_binary_sha256: dict[str, str]
    server_model_cache_dir: str
    server_ingest_concurrency: int | None
    server_embedding_ram_limit: str | None
    llm_model: str
    llm_base_url: str
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    plugin_config: dict[str, Any]
    limits: SupermemoryLimits
    embedding_upstream_base_url: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    embedding_api_key_env: str | None = None
    embedding_api_key_token_file: str | None = None

    def resolved_entrypoint_path(self, key: str) -> Path:
        return Path(self.plugin_root).expanduser() / self.entrypoints[key]

    def resolved_tarball_path(self) -> Path:
        pkg = self.plugin_package.lstrip("@").replace("/", "-")
        return Path(self.plugin_root).expanduser() / f"{pkg}-{self.plugin_version}.tgz"

    def resolved_node_path(self) -> Path:
        return Path(self.node).expanduser()

    def resolved_server_binary(self) -> Path:
        return Path(self.server_binary).expanduser()

    @property
    def api_version(self) -> str:
        return SUPERMEMORY_API_VERSION

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        data: dict[str, Any] = {
            "plugin": {
                "root": self.plugin_root,
                "package": self.plugin_package,
                "version": self.plugin_version,
                "tarball_sha256": self.tarball_sha256,
                "package_json_sha256": self.package_json_sha256,
                "entrypoints": dict(self.entrypoints),
                "entrypoint_sha256": dict(self.entrypoint_sha256),
                "node": self.node,
            },
            "server": {
                "binary": self.server_binary,
                "version": self.server_version,
                "binary_sha256": dict(self.server_binary_sha256),
                "model_cache_dir": self.server_model_cache_dir,
                "ingest_concurrency": self.server_ingest_concurrency,
                "embedding_ram_limit": self.server_embedding_ram_limit,
            },
            "llm": {
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
            },
            "plugin_config": dict(self.plugin_config),
            "limits": {
                "max_rounds_per_probe": self.limits.max_rounds_per_probe,
                "max_rounds_per_run": self.limits.max_rounds_per_run,
                "hook_timeout_s": self.limits.hook_timeout_s,
                "user_prompt_hook_timeout_s": self.limits.user_prompt_hook_timeout_s,
                "stop_timeout_s": self.limits.stop_timeout_s,
                "barrier_timeout_s": self.limits.barrier_timeout_s,
                "stage_deadline_s": self.limits.stage_deadline_s,
                "poll_interval_s": self.limits.poll_interval_s,
                "settle_s": self.limits.settle_s,
                "status_timeout_s": self.limits.status_timeout_s,
                "startup_timeout_s": self.limits.startup_timeout_s,
            },
        }
        if self.embedding_upstream_base_url is not None:
            data["embedding"] = {
                "upstream_base_url": self.embedding_upstream_base_url,
                "model": self.embedding_model,
                "dimensions": self.embedding_dimensions,
                "api_key_env": self.embedding_api_key_env,
                "api_key_token_file": self.embedding_api_key_token_file,
            }
        return data


def validate_supermemory_config(
    raw: Mapping[str, Any],
    *,
    run_model: str | None = None,
    run_base_url: str | None = None,
) -> ResolvedSupermemoryConfig:
    """Validate the supermemory template strictly (env refs expanded).

    ``llm.model``/``llm.base_url`` set to null inherit the run's
    provider model and endpoint (configs/provider.json), as the other
    self-hosted arms do.
    """

    if not isinstance(raw, Mapping):
        raise _err("expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise _err(str(exc)) from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise _err("schema_version must be 1")

    plugin = _section(raw, "plugin")
    _check_keys(plugin, _PLUGIN_KEYS, "plugin")
    plugin_root = _absolute_path(
        _required_string(plugin.get("root"), "plugin.root"), "plugin.root"
    )
    plugin_package = _required_string(plugin.get("package"), "plugin.package")
    plugin_version = _required_string(plugin.get("version"), "plugin.version")
    tarball_sha = _sha256_value(plugin.get("tarball_sha256"), "plugin.tarball_sha256")
    package_json_sha = _sha256_value(
        plugin.get("package_json_sha256"), "plugin.package_json_sha256"
    )
    entrypoints_raw = _section(plugin, "entrypoints")
    _check_keys(entrypoints_raw, _ENTRYPOINT_KEYS, "plugin.entrypoints")
    entrypoint_sha_raw = _section(plugin, "entrypoint_sha256")
    _check_keys(entrypoint_sha_raw, _ENTRYPOINT_KEYS, "plugin.entrypoint_sha256")
    root_path = Path(plugin_root).expanduser()
    entrypoints: dict[str, str] = {}
    entrypoint_sha256: dict[str, str] = {}
    for key in sorted(_ENTRYPOINT_KEYS):
        rel = _required_string(entrypoints_raw.get(key), f"plugin.entrypoints.{key}")
        resolved = (root_path / rel).resolve()
        if not resolved.is_relative_to(root_path.resolve()):
            raise _err(f"plugin.entrypoints.{key} escapes plugin.root")
        entrypoints[key] = rel
        entrypoint_sha256[key] = _sha256_value(
            entrypoint_sha_raw.get(key), f"plugin.entrypoint_sha256.{key}"
        )
    node = _absolute_path(
        _required_string(plugin.get("node"), "plugin.node"), "plugin.node"
    )

    server = _section(raw, "server")
    _check_keys(server, _SERVER_KEYS, "server")
    server_binary = _absolute_path(
        _required_string(server.get("binary"), "server.binary"), "server.binary"
    )
    server_version = _required_string(server.get("version"), "server.version")
    if not re.fullmatch(r"\d+\.\d+\.\d+", server_version):
        raise _err("server.version must be a release version like 0.0.9")
    if tuple(int(part) for part in server_version.split(".")) < (0, 0, 9):
        raise _err(
            "server.version must be 0.0.9 or newer (API v5, which the plugin's "
            "whole-session capture and the status barrier use, starts there)"
        )
    sha_raw = _section(server, "binary_sha256")
    _check_keys(sha_raw, _SERVER_PLATFORMS, "server.binary_sha256")
    if not sha_raw:
        raise _err("server.binary_sha256 must pin at least one platform")
    server_binary_sha256 = {
        key: _sha256_value(value, f"server.binary_sha256.{key}")
        for key, value in sorted(sha_raw.items())
    }
    server_model_cache_dir = _absolute_path(
        _required_string(server.get("model_cache_dir"), "server.model_cache_dir"),
        "server.model_cache_dir",
    )
    # Optional vendor knobs: an absent (or null) key leaves the vendor default.
    server_ingest_concurrency = (
        None
        if server.get("ingest_concurrency") is None
        else _positive_int(server.get("ingest_concurrency"), "server.ingest_concurrency")
    )
    server_embedding_ram_limit = _optional_string(
        server.get("embedding_ram_limit"), "server.embedding_ram_limit"
    )

    llm = _section(raw, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    llm_model = llm.get("model")
    if llm_model is None:
        if not run_model:
            raise _err("llm.model is null and there is no run model to inherit")
        llm_model = run_model
    llm_model = _required_string(llm_model, "llm.model")
    llm_base_url = llm.get("base_url")
    if llm_base_url is None:
        if not run_base_url:
            raise _err("llm.base_url is null and there is no run base_url to inherit")
        llm_base_url = run_base_url
    llm_base_url = _required_string(llm_base_url, "llm.base_url").rstrip("/")
    llm_key_env = _optional_string(llm.get("api_key_env"), "llm.api_key_env")
    llm_key_file = _optional_string(
        llm.get("api_key_token_file"), "llm.api_key_token_file"
    )
    if llm_key_file is not None:
        _absolute_path(llm_key_file, "llm.api_key_token_file")
    if llm_key_env is None and llm_key_file is None:
        raise _err("llm needs api_key_env or api_key_token_file")

    emb_url: str | None = None
    emb_model: str | None = None
    emb_dims: int | None = None
    emb_key_env: str | None = None
    emb_key_file: str | None = None
    if raw.get("embedding") is not None:
        emb = _section(raw, "embedding")
        _check_keys(emb, _EMBEDDING_KEYS, "embedding")
        emb_url = _required_string(
            emb.get("upstream_base_url"), "embedding.upstream_base_url"
        ).rstrip("/")
        emb_model = _required_string(emb.get("model"), "embedding.model")
        emb_dims = _positive_int(emb.get("dimensions"), "embedding.dimensions")
        if emb_dims > _MAX_PGVECTOR_HNSW_DIMS:
            raise _err(
                f"embedding.dimensions ({emb_dims}) exceeds pgvector HNSW cap "
                f"{_MAX_PGVECTOR_HNSW_DIMS}"
            )
        emb_key_env = _optional_string(emb.get("api_key_env"), "embedding.api_key_env")
        emb_key_file = _optional_string(
            emb.get("api_key_token_file"), "embedding.api_key_token_file"
        )
        if emb_key_file is not None:
            _absolute_path(emb_key_file, "embedding.api_key_token_file")
        if emb_key_env is None and emb_key_file is None:
            raise _err("embedding needs api_key_env or api_key_token_file")

    plugin_config_raw = _section(raw, "plugin_config")
    _check_keys(plugin_config_raw, _PLUGIN_CONFIG_KEYS, "plugin_config")
    recall_mode = _required_string(
        plugin_config_raw.get("recallMode"), "plugin_config.recallMode"
    )
    if recall_mode != "direct":
        raise _err(
            "plugin_config.recallMode must be 'direct' (the installer default; "
            "'advisory'/'off' inject no recalled memory)"
        )
    capture_every = plugin_config_raw.get("captureEveryNTurns")
    if capture_every != 0:
        raise _err(
            "plugin_config.captureEveryNTurns must be 0 (the installer default: "
            "capture on Stop)"
        )
    plugin_config = {"recallMode": recall_mode, "captureEveryNTurns": 0}

    limits_raw = _section(raw, "limits")
    _check_keys(limits_raw, _LIMITS_KEYS, "limits")
    limits = SupermemoryLimits(
        max_rounds_per_probe=_positive_int(
            limits_raw.get("max_rounds_per_probe"), "limits.max_rounds_per_probe"
        ),
        max_rounds_per_run=_positive_int(
            limits_raw.get("max_rounds_per_run"), "limits.max_rounds_per_run"
        ),
        hook_timeout_s=_positive_float(
            limits_raw.get("hook_timeout_s"), "limits.hook_timeout_s"
        ),
        user_prompt_hook_timeout_s=_positive_float(
            limits_raw.get("user_prompt_hook_timeout_s"),
            "limits.user_prompt_hook_timeout_s",
        ),
        stop_timeout_s=_positive_float(
            limits_raw.get("stop_timeout_s"), "limits.stop_timeout_s"
        ),
        barrier_timeout_s=_positive_float(
            limits_raw.get("barrier_timeout_s"), "limits.barrier_timeout_s"
        ),
        stage_deadline_s=_positive_float(
            limits_raw.get("stage_deadline_s"), "limits.stage_deadline_s"
        ),
        poll_interval_s=_positive_float(
            limits_raw.get("poll_interval_s"), "limits.poll_interval_s"
        ),
        settle_s=_non_negative_float(limits_raw.get("settle_s"), "limits.settle_s"),
        status_timeout_s=_positive_float(
            limits_raw.get("status_timeout_s"), "limits.status_timeout_s"
        ),
        startup_timeout_s=_positive_float(
            limits_raw.get("startup_timeout_s"), "limits.startup_timeout_s"
        ),
    )
    return ResolvedSupermemoryConfig(
        plugin_root=plugin_root,
        plugin_package=plugin_package,
        plugin_version=plugin_version,
        tarball_sha256=tarball_sha,
        package_json_sha256=package_json_sha,
        entrypoints=entrypoints,
        entrypoint_sha256=entrypoint_sha256,
        node=node,
        server_binary=server_binary,
        server_version=server_version,
        server_binary_sha256=server_binary_sha256,
        server_model_cache_dir=server_model_cache_dir,
        server_ingest_concurrency=server_ingest_concurrency,
        server_embedding_ram_limit=server_embedding_ram_limit,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_api_key_env=llm_key_env,
        llm_api_key_token_file=llm_key_file,
        plugin_config=plugin_config,
        limits=limits,
        embedding_upstream_base_url=emb_url,
        embedding_model=emb_model,
        embedding_dimensions=emb_dims,
        embedding_api_key_env=emb_key_env,
        embedding_api_key_token_file=emb_key_file,
    )


# ---------------------------------------------------------------------------
# Hook output parsing
# ---------------------------------------------------------------------------


def _extract_additional_context(result: Mapping[str, Any]) -> str:
    hook_output = result.get("hookSpecificOutput")
    if isinstance(hook_output, Mapping):
        value = hook_output.get("additionalContext")
        if isinstance(value, str):
            return value
    return ""


def _system_message(result: Mapping[str, Any]) -> str:
    value = result.get("systemMessage")
    return value if isinstance(value, str) else ""


_ITEM_LINE_RE = re.compile(r"^\s*(?:\d+\.|-)\s*◪")


def count_memory_items(block: str) -> int:
    """Count the ◪-marked memory lines the plugin emitted in one block."""

    return sum(1 for line in (block or "").splitlines() if _ITEM_LINE_RE.match(line))



def fit_blocks_by_item(
    blocks: Sequence[str], budget: int | None
) -> tuple[list[str], int]:
    """Fit the plugin's blocks into a budget one memory item at a time.

    ``budget=None`` (the canonical run: no benchmark injection cap)
    returns the blocks unchanged.

    When the blocks fit whole they are returned unchanged. Otherwise the
    lowest-ranked ◪ items are dropped (last item of the last block
    first) while every block keeps its own wrapper and instruction
    lines, so an over-budget block loses single items instead of
    disappearing whole. Returns ``(blocks, dropped_items)``.
    """

    blocks = [block for block in blocks if block]
    if not blocks or budget is None or token_count("\n\n".join(blocks)) <= budget:
        return list(blocks), 0
    lines = [block.splitlines() for block in blocks]
    items = [
        (b, i)
        for b, block_lines in enumerate(lines)
        for i, line in enumerate(block_lines)
        if _ITEM_LINE_RE.match(line)
    ]
    dropped: set[tuple[int, int]] = set()

    def render() -> list[str]:
        out = []
        for b, block_lines in enumerate(lines):
            kept = [line for i, line in enumerate(block_lines) if (b, i) not in dropped]
            if any(_ITEM_LINE_RE.match(line) for line in kept):
                out.append("\n".join(kept))
        return out

    current = render()
    for key in reversed(items):
        if token_count("\n\n".join(current)) <= budget:
            break
        dropped.add(key)
        current = render()
    return current, len(dropped)

def count_tool_fed(records: Sequence[Mapping[str, Any]]) -> int:
    count = 0
    for record in records:
        payload = record.get("payload") if isinstance(record, Mapping) else None
        if isinstance(payload, Mapping) and (
            str(payload.get("type") or "") in _TOOL_FED_PAYLOAD_TYPES
        ):
            count += 1
    return count


def _document_readiness(payload: Mapping[str, Any]) -> tuple[str, str | None, int]:
    """``(status, dreaming_status, linked memory count)`` from a document GET body.

    Accepts both ``GET /v3/documents/{id}?namespace=...`` (top-level
    ``status`` and optional ``dreamingStatus``) and legacy v5
    ``/ns/{tag}/document/{id}`` (``system.status``).
    """

    system = payload.get("system")
    raw = (
        system.get("status")
        if isinstance(system, Mapping) and "status" in system
        else payload.get("status")
    )
    if not isinstance(raw, str) or not raw.strip():
        raise _StatusPollError("no status in the document body")
    status = raw.strip().lower()
    raw_dream = payload.get("dreamingStatus")
    dreaming_status = (
        raw_dream.strip().lower()
        if isinstance(raw_dream, str) and raw_dream.strip()
        else None
    )
    memories = payload.get("memories")
    return status, dreaming_status, len(memories) if isinstance(memories, list) else 0


def _document_state(payload: Mapping[str, Any]) -> tuple[str, int]:
    """``(status, linked memory count)`` from a document GET body."""

    status, _dreaming, count = _document_readiness(payload)
    return status, count


class _StatusPollError(Exception):
    """A status read failed with the server process alive: counted, not fatal."""


# ---------------------------------------------------------------------------
# Subprocess / HTTP seams
# ---------------------------------------------------------------------------

HookRunner = Callable[..., Any]
StatusFetcher = Callable[..., Any]
SearchFetcher = Callable[..., Any]


def _subprocess_hook_runner(
    argv: Sequence[str],
    payload_text: str,
    *,
    timeout: float,
    cwd: Path | None,
    env: Mapping[str, str],
) -> tuple[int, str, str]:
    completed = subprocess.run(
        [str(item) for item in argv],
        input=payload_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env),
        shell=False,
        check=False,
    )
    return completed.returncode, completed.stdout or "", completed.stderr or ""


def _urllib_status_fetcher(
    url: str, *, headers: Mapping[str, str], timeout: float
) -> tuple[int, dict[str, Any] | None]:
    """GET ``url``; ``(http_status, json_body)``.

    An HTTP error answer is ``(code, {})``; a 2xx body that is not a JSON
    object is ``(code, None)``, which the barrier treats as unreadable.
    """

    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    # The server is on loopback: never route it through an env proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code), {}
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return status, None
    return status, parsed if isinstance(parsed, dict) else None


def _urllib_search_fetcher(
    url: str,
    *,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout: float,
) -> tuple[int, dict[str, Any] | None]:
    """POST ``payload`` as JSON to ``url``; ``(http_status, json_body)``."""

    body_bytes = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=body_bytes, headers=dict(headers), method="POST"
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            parsed_err = json.loads(raw_err) if raw_err else {}
        except json.JSONDecodeError:
            parsed_err = {}
        return int(exc.code), parsed_err if isinstance(parsed_err, dict) else {}
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return status, None
    return status, parsed if isinstance(parsed, dict) else None


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


@dataclass
class _Counters:
    rounds_claimed: int = 0
    captures: int = 0
    capture_missing: int = 0
    stop_retries: int = 0
    segments_incomplete: int = 0
    dropped_tool_messages: int = 0
    dropped_system_messages: int = 0
    tool_fed: int = 0
    rows_written: int = 0
    hook_calls: int = 0
    hook_failures: int = 0
    recall_calls: int = 0
    recall_unavailable: int = 0
    mcp_tool_calls: int = 0
    mcp_tool_errors: int = 0
    mcp_tool_limit_hits: int = 0
    barrier_polls: int = 0
    barrier_waits: int = 0
    barrier_wait_s: float = 0.0
    documents_done: int = 0
    documents_failed: int = 0
    documents_unfinished: int = 0
    status_poll_failures: int = 0
    cap_exceeded: bool = False
    extraction_calls: int = 0
    extraction_prompt_tokens: int = 0
    extraction_completion_tokens: int = 0
    extraction_cached_tokens: int = 0
    extraction_cost_usd: float = 0.0
    embedding_calls: int = 0
    embedding_tokens: int = 0
    metering_complete: bool = False


_STATS_INT_KEYS = (
    "captures",
    "capture_missing",
    "stop_retries",
    "segments_incomplete",
    "dropped_tool_messages",
    "dropped_system_messages",
    "tool_fed",
    "rows_written",
    "hook_calls",
    "hook_failures",
    "recall_calls",
    "search_calls",
    "recall_unavailable",
    "mcp_tool_calls",
    "mcp_tool_errors",
    "mcp_tool_limit_hits",
    "barrier_polls",
    "barrier_waits",
    "documents_done",
    "documents_failed",
    "documents_unfinished",
    "status_poll_failures",
    "extraction_calls",
    "extraction_prompt_tokens",
    "extraction_completion_tokens",
    "extraction_cached_tokens",
    "embedding_calls",
    "embedding_tokens",
)

# Telescoping settle over the shared metering-proxy route counters
# (same scheme as harness/hindsight_backend.py): each settle books
# ``now - baseline`` under the run lock and advances the baseline, so
# parallel families partition the route ledger exactly once.
_TELESCOPE_SETTLED_KEYS: dict[str, str] = {
    "llm_calls": "supermemory_settled_llm_calls",
    "llm_prompt_tokens": "supermemory_settled_llm_prompt_tokens",
    "llm_completion_tokens": "supermemory_settled_llm_completion_tokens",
    "llm_cached_tokens": "supermemory_settled_llm_cached_tokens",
    "llm_cost_usd": "supermemory_settled_llm_cost_usd",
    "embedding_calls": "supermemory_settled_embedding_calls",
    "embedding_tokens": "supermemory_settled_embedding_tokens",
}


class SupermemoryBackend:
    """Per-family Supermemory backend over the official plugin hooks.

    Retention follows ``KEEP_STORE_DEFAULT`` (``harness/run_retention.py``)
    for the local family directory (transcript, seed/fork homes). The
    memories live in the run's Supermemory Local data directory (owned
    by ``SupermemoryLocalServer``), one container per family.

    ``server`` is the run's started ``SupermemoryLocalServer`` (or a
    test double): ``base_url``, ``api_key`` (the key the local server
    printed), ``proxy`` (the metering proxy with ``snapshot()``) and
    optionally ``proxy_baseline0``.
    """

    name = "supermemory"

    def __init__(
        self,
        resolved_config: ResolvedSupermemoryConfig,
        *,
        scenario_id: str,
        workdir: str | Path,
        budget_tokens: int | None,
        top_k: int,
        hook_runner: HookRunner | None = None,
        status_fetcher: StatusFetcher | None = None,
        search_fetcher: SearchFetcher | None = None,
        run_token: str | None = None,
        run_counter: dict[str, Any] | None = None,
        run_lock: threading.Lock | None = None,
        server: Any = None,
        guard: BudgetGuard | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if (budget_tokens is not None and budget_tokens <= 0) or top_k <= 0:
            raise SessionActionError("supermemory backend budgets must be positive")
        if not str(scenario_id).strip():
            raise SessionActionError("supermemory backend requires a scenario_id")
        self.config = resolved_config
        self.scenario_id = str(scenario_id)
        self.workdir = Path(workdir).expanduser().resolve()
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        # top_k is accepted for the shared backend signature but never
        # applied: the plugin caps itself (profile lists plus 5 recall
        # results; up to 15 items can be delivered at the canonical
        # top_k=8) and the token budget packs whole blocks. Stated in
        # the manifest deviations.
        self.top_k = int(top_k)
        self._hook_runner = hook_runner
        self._status_fetcher = status_fetcher or _urllib_status_fetcher
        self._search_fetcher = search_fetcher or _urllib_search_fetcher
        self.run_token = run_token or uuid.uuid4().hex[:8]
        self._run_counter: dict[str, Any] = (
            run_counter if run_counter is not None else {"rounds": 0}
        )
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
        self._tool_lock = threading.Lock()
        if server is None:
            raise SessionActionError(
                "supermemory backend requires the run's Supermemory Local server"
            )
        self.server = server
        self.guard = guard
        self._api_key: str | None = None
        self._sleep = sleep_fn or time.sleep
        self._clock = clock or time.monotonic
        self._stats = _Counters()
        self._error: BaseException | None = None
        self._prepared = False
        self._closed = False
        self.hook_records: list[dict[str, Any]] = []
        self._fork_seq = 0
        self._ts_base: float | None = None
        self._ts_tick = 0.0
        self._history_start: float | None = None
        self._history_floor: float | None = None
        self._fork_errors: list[str] = []
        self._last_flush_at: float | None = None
        self._unflushed_rows = 0
        self._document_state: tuple[str, int] = ("", 0)
        self._last_stop_at: float | None = None
        self._barrier_outcome = ""

    # -- paths / ids --------------------------------------------------------

    @property
    def family_dir(self) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.scenario_id)
        return self.workdir / f"{safe}-{self.run_token}"

    @property
    def _seed_home(self) -> Path:
        return self.family_dir / "home_seed"

    @property
    def _fork_home(self) -> Path:
        return self.family_dir / "home_fork"

    @property
    def _tmp(self) -> Path:
        return self.family_dir / "tmp"

    @property
    def _cwd(self) -> Path:
        return self.family_dir / "cwd"

    @property
    def _transcript_path(self) -> Path:
        return self.family_dir / "transcript.jsonl"

    @property
    def container_tag(self) -> str:
        return supermemory_container_tag(self.run_token, self.scenario_id)

    def _seed_session_id(self) -> str:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", self.scenario_id)
        return f"memroi-sm-{safe}-{self.run_token}-seed"

    def _next_ts(self) -> float:
        if self._ts_base is None:
            self._ts_base = (
                self._history_start if self._history_start is not None else time.time()
            )
        value = self._ts_base + self._ts_tick
        self._ts_tick += 1.0
        if self._history_floor is not None and value <= self._history_floor:
            value = self._history_floor + REAL_TIME_STEP
            self._history_floor = value
        return value

    # -- home --------------------------------------------------------------

    def _plugin_config(self) -> dict[str, Any]:
        config: dict[str, Any] = dict(self.config.plugin_config)
        config["projectContainerTag"] = self.container_tag
        # Plugin README "Configure local REST": baseUrl + apiVersion v5
        # for server 0.0.9+; the key goes in SUPERMEMORY_CODEX_API_KEY.
        config["baseUrl"] = self.base_url
        config["apiVersion"] = self.config.api_version
        return config

    @property
    def base_url(self) -> str:
        return str(getattr(self.server, "base_url", "") or "").rstrip("/")

    def _hooks_registration(self) -> dict[str, Any]:
        def entry(event: str, key: str) -> list[dict[str, Any]]:
            hook: dict[str, Any] = {
                "type": "command",
                "command": f'node "{self.config.resolved_entrypoint_path(key)}"',
                "timeout": _INSTALLER_TIMEOUTS[event],
            }
            if event == "Stop":
                hook["async"] = True
            return [{"hooks": [hook]}]

        return {
            "hooks": {
                event: entry(event, key) for event, key in _ENTRYPOINT_FOR_EVENT.items()
            }
        }

    def _write_home(self, home: Path) -> None:
        for path, payload in (
            (home / ".codex" / "supermemory.json", self._plugin_config()),
            (home / ".codex" / "hooks.json", self._hooks_registration()),
        ):
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass

    # -- prepare -------------------------------------------------------------

    def _check_pin(self, path: Path, expected: str, label: str) -> None:
        if not path.is_file():
            raise SessionActionError(f"supermemory: {label} is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise SessionActionError(
                f"supermemory: {label} sha256 mismatch "
                f"(template {expected}, actual {actual}): {path}"
            )

    def prepare(self) -> None:
        """Verify pins + credential, write the seed home, SessionStart once.

        Pin, interpreter and credential problems are configuration errors
        (``SessionActionError``) so the runner aborts before any probe.
        """

        if self._prepared:
            return
        for key in sorted(_ENTRYPOINT_KEYS):
            self._check_pin(
                self.config.resolved_entrypoint_path(key),
                self.config.entrypoint_sha256[key],
                f"plugin entrypoint {key}",
            )
        root = Path(self.config.plugin_root).expanduser()
        self._check_pin(
            root / "package.json", self.config.package_json_sha256, "package.json"
        )
        self._check_pin(
            self.config.resolved_tarball_path(),
            self.config.tarball_sha256,
            "plugin tarball",
        )
        if not self.config.resolved_node_path().is_file():
            raise SessionActionError(
                f"supermemory: node interpreter is missing: {self.config.node}"
            )
        if not self.base_url:
            raise SessionActionError(
                "supermemory: the Supermemory Local server is not started"
            )
        if self._api_key is None:
            key = str(getattr(self.server, "api_key", "") or "")
            if not key:
                raise SessionActionError(
                    "supermemory: the Supermemory Local server gave no API key"
                )
            self._api_key = key
        for path in (self.family_dir, self._cwd, self._tmp):
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._write_home(self._seed_home)
        if not self._transcript_path.exists():
            meta = session_meta_record(
                self._seed_session_id(), timestamp=self._next_ts(), cwd=str(self._cwd)
            )
            self._transcript_path.write_text(
                json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            try:
                os.chmod(self._transcript_path, 0o600)
            except OSError:
                pass
        _result, ok = self._call_hook(
            "SessionStart",
            {
                "hook_event_name": "SessionStart",
                "session_id": self._seed_session_id(),
                "source": "startup",
                "transcript_path": str(self._transcript_path),
                "cwd": str(self._cwd),
            },
            home=self._seed_home,
            timeout=self.config.limits.hook_timeout_s,
        )
        if not ok:
            raise SessionActionError(
                "supermemory: seed SessionStart hook failed "
                f"(hook_failures={self._stats.hook_failures})"
            )
        self._prepared = True

    # -- hook subprocess -----------------------------------------------------

    def _hook_env(self, home: Path) -> dict[str, str]:
        # Identity isolation, stated honestly: writes go only to the
        # canonical family container (``projectContainerTag``), but the
        # plugin's reads also consult legacy user/project tags derived
        # from the git-root cwd path (``getAllReadTags()`` in plugin
        # 1.2.1: ``user_project_<sha256(basePath)>``,
        # ``repo_<name>__<sha256(remote|path)>``, ``codex_project_...``).
        # A per-family identity (USER / SUPERMEMORY_USER_TAG) empties the
        # user-derived tags, and the hooks run with a unique per-family
        # cwd under the run workdir while GIT_CEILING_DIRECTORIES is
        # ceiled at that workdir, so git discovery from the hook cwd
        # finds no repository at or above the run output tree and the
        # path-derived legacy tags resolve to this family's unique cwd
        # path — empty containers. A dedicated Supermemory account/key
        # is still recommended whenever the plugin is pointed at any
        # non-local or shared server.
        identity = f"memroi-{self.run_token}-{self.container_tag}"
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(home),
            "TMPDIR": str(self._tmp),
            "TZ": "UTC",
            "USER": identity,
            "USERNAME": identity,
            "SUPERMEMORY_USER_TAG": identity,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CEILING_DIRECTORIES": str(self.workdir),
            "SUPERMEMORY_CODEX_API_KEY": str(self._api_key or ""),
        }
        env["SUPERMEMORY_API_URL"] = self.base_url
        env["SUPERMEMORY_API_VERSION"] = self.config.api_version
        for key in ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "NODE_EXTRA_CA_CERTS"):
            if os.environ.get(key):
                env[key] = os.environ[key]
        # The memory server is on loopback; keep any env proxy off it.
        no_proxy = [p for p in env.get("NO_PROXY", "").split(",") if p.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in no_proxy:
                no_proxy.append(host)
        env["NO_PROXY"] = ",".join(no_proxy)
        for key, value in os.environ.items():
            if key.startswith(_TELEMETRY_ENV_PREFIXES):
                env[key] = value
        return env

    def _argv_for(self, event: str) -> list[str]:
        key = _ENTRYPOINT_FOR_EVENT[event]
        return [
            str(self.config.resolved_node_path()),
            str(self.config.resolved_entrypoint_path(key)),
        ]

    def _call_hook(
        self,
        event: str,
        payload: Mapping[str, Any],
        *,
        home: Path,
        timeout: float,
    ) -> tuple[dict[str, Any], bool]:
        """Run one hook entrypoint; fail-open ``({}, False)`` on any failure."""

        argv = self._argv_for(event)
        payload_text = json.dumps(payload, ensure_ascii=False)
        runner = self._hook_runner or _subprocess_hook_runner
        self._stats.hook_calls += 1
        started = time.perf_counter()
        record: dict[str, Any] = {
            "event": event,
            "payload_digest": hashlib.sha256(payload_text.encode("utf-8")).hexdigest(),
        }
        try:
            exit_code, stdout_text, _stderr = runner(
                argv,
                payload_text,
                timeout=float(timeout),
                cwd=self._cwd,
                env=self._hook_env(home),
            )
        except Exception:
            self._stats.hook_failures += 1
            record.update(
                stdout_digest=hashlib.sha256(b"").hexdigest(),
                exit_code=None,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
            self.hook_records.append(record)
            return {}, False
        record.update(
            stdout_digest=hashlib.sha256(
                (stdout_text or "").encode("utf-8")
            ).hexdigest(),
            exit_code=exit_code,
            duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )
        self.hook_records.append(record)
        if exit_code != 0:
            self._stats.hook_failures += 1
            return {}, False
        text = (stdout_text or "").strip()
        if not text:
            return {}, True
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            self._stats.hook_failures += 1
            return {}, False
        if not isinstance(parsed, Mapping):
            self._stats.hook_failures += 1
            return {}, False
        return dict(parsed), True

    # -- failure helpers ----------------------------------------------------------

    def _fail(self, message: str, exc: BaseException | None = None) -> Any:
        error = MemoryBackendError(message)
        self._error = error
        self._stats.metering_complete = False
        raise error from exc

    def _record_fork_error(self, text: str) -> None:
        self._fork_errors.append(str(text))

    def _claim_round_slot(self) -> None:
        limits = self.config.limits
        if self._stats.rounds_claimed >= limits.max_rounds_per_probe:
            self._stats.cap_exceeded = True
            self._fail(
                f"supermemory: round cap per probe reached "
                f"({limits.max_rounds_per_probe}) for scenario {self.scenario_id}"
            )
        with self._run_lock:
            used = int(self._run_counter.get("rounds", 0) or 0)
            if used >= limits.max_rounds_per_run:
                self._stats.cap_exceeded = True
                self._fail(
                    f"supermemory: round cap per run reached "
                    f"({limits.max_rounds_per_run}) at scenario {self.scenario_id}"
                )
            self._run_counter["rounds"] = used + 1
        self._stats.rounds_claimed += 1
        if self.guard is not None:
            try:
                self.guard.reserve()
            except Exception as exc:
                self._fail(
                    f"supermemory: budget guard rejected round for scenario "
                    f"{self.scenario_id}: {type(exc).__name__}: {exc}",
                    exc,
                )

    # -- ingest ----------------------------------------------------------------------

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

    def _cursor_state(self) -> dict[str, int]:
        """Byte offsets of this family's Stop cursors (read-only).

        flush.js keeps one cursor per destination under
        ``$HOME/.codex-supermemory/session/<sessionId>.<key>.json`` (the seed
        home here) and moves it only when it commits a delta: an accepted POST,
        or an empty delta after the plugin's ``<private>`` filter.
        """

        state: dict[str, int] = {}
        directory = self._seed_home / ".codex-supermemory" / "session"
        if not directory.is_dir():
            return state
        prefix = f"{self._seed_session_id()}."
        for path in sorted(directory.iterdir()):
            if not (path.name.startswith(prefix) and path.name.endswith(".json")):
                continue
            try:
                cursor = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            offset = cursor.get("offset") if isinstance(cursor, Mapping) else None
            if isinstance(offset, int) and not isinstance(offset, bool):
                state[path.name] = offset
        return state

    def _stop(self, turn_id: str, final_text: str) -> str:
        """Fire the plugin Stop (flush.js) once for one Codex Stop event.

        The plugin makes one POST for the event (25 s, no retry inside the
        plugin) and moves its cursor only when the server accepts it. Returns
        ``"saved"`` when a cursor moved and the plugin reported the save;
        ``"empty"`` when a cursor moved without the marker (the delta had
        nothing left after the ``<private>`` filter: normal); ``"missed"``
        when no cursor moved: the POST did not go through, and the next Stop
        resends the same rows. The plugin's flush.js always exits 0 and
        swallows its own exceptions, so a plugin failure appears as
        ``"missed"``; the family fails only if the rows stay unsaved after the
        extra Stop. The harness keeps a safety net of its own: a hook process
        that exits non-zero, times out or prints output that is not a JSON
        object fails the family at once, whatever the cursor did.
        """

        before = self._cursor_state()
        result, ok = self._call_hook(
            "Stop",
            {
                "hook_event_name": "Stop",
                "session_id": self._seed_session_id(),
                "turn_id": turn_id,
                "transcript_path": str(self._transcript_path),
                "last_assistant_message": final_text,
                "cwd": str(self._cwd),
            },
            home=self._seed_home,
            timeout=self.config.limits.stop_timeout_s,
        )
        self._last_stop_at = self._clock()
        if not ok:
            self._fail(
                f"supermemory: the Stop hook failed for scenario {self.scenario_id} "
                f"(turn {turn_id}): the hook process did not finish cleanly"
            )
        if self._cursor_state() == before:
            return "missed"
        self._unflushed_rows = 0
        if ok and _SAVED_MARKER in _system_message(result):
            self._last_flush_at = self._last_stop_at
            return "saved"
        return "empty"

    def ingest_rounds(self, segments: Sequence[Any]) -> dict[str, Any]:
        """Seed planner segments through the plugin Stop hook + barrier."""

        segments = list(segments)
        if self._history_start is None and self._ts_base is None:
            self._history_start = first_segment_timestamp(segments)
        self.prepare()
        records = self._normalize_records(segments)
        captures_before = self._stats.captures
        attempted = 0
        delivered = 0
        last_turn: tuple[str, str] | None = None
        last_outcome = ""

        def count(outcome: str) -> None:
            nonlocal delivered
            if outcome == "missed":
                self._stats.capture_missing += 1
                return
            delivered += 1
            if outcome == "saved":
                self._stats.captures += 1

        for record in records:
            turn_id = str(record["round_id"])
            rendered = render_codex_rollout(
                record["messages"],
                turn_id=turn_id,
                session_id=self._seed_session_id(),
                base_ts=self._next_ts(),
                floor_ts=self._history_floor,
            )
            if rendered.real_time:
                self._history_floor = rendered.last_ts
            if len(rendered.records) > 1:
                self._ts_tick += float(len(rendered.records) - 1)
            self._stats.dropped_tool_messages += int(rendered.orphan_tool_results)
            self._stats.dropped_system_messages += int(rendered.dropped_system_messages)
            rows = [
                row for row in rendered.records if row.get("type") != "session_meta"
            ]
            if not rows:
                self._stats.segments_incomplete += 1
                continue
            self._claim_round_slot()
            with self._transcript_path.open("a", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._stats.rows_written += len(rows)
            self._stats.tool_fed += count_tool_fed(rows)
            self._unflushed_rows += len(rows)
            if not rendered.final_text:
                # No assistant answer closes this segment: Codex fires no
                # Stop, and the rows ride on the next Stop's delta.
                self._stats.segments_incomplete += 1
                continue
            attempted += 1
            last_turn = (turn_id, rendered.final_text)
            last_outcome = self._stop(turn_id, rendered.final_text)
            count(last_outcome)
        if last_turn is not None and last_outcome == "missed":
            # The last delta did not reach the server. One more Stop of the
            # same turn stands in for the user's next Stop: the plugin still
            # holds the unsent rows (its cursor did not move) and resends them.
            self._stats.stop_retries += 1
            last_outcome = self._stop(*last_turn)
            count(last_outcome)
        stage_captures = self._stats.captures - captures_before
        if attempted > 0 and delivered == 0:
            self._fail(
                f"supermemory: no capture saved for scenario {self.scenario_id} "
                f"(attempted={attempted}, hook_failures={self._stats.hook_failures})"
            )
        if last_outcome == "missed":
            self._fail(
                f"supermemory: partial capture for scenario {self.scenario_id} "
                f"(captures={stage_captures}, capture_missing={self._stats.capture_missing}, "
                f"attempted={attempted}, hook_failures={self._stats.hook_failures}); "
                "the last delta is still unsaved after the extra Stop, refusing to "
                "continue on a truncated memory"
            )
        if stage_captures > 0:
            self._wait_barrier()
        self._settle_proxy(stage_captures=stage_captures)
        return self.stats()


    # -- barrier ---------------------------------------------------------------------

    def _document_url(self) -> str:
        namespace = urllib.parse.quote(self.container_tag, safe="")
        doc_id = urllib.parse.quote(self._seed_session_id(), safe="")
        return f"{self.base_url}/v3/documents/{doc_id}?namespace={namespace}"

    def _poll_document(self) -> tuple[str, str | None, int]:
        """Check the server process, then read the document once.

        A dead process fails the family at once. A read that fails with the
        process alive raises ``_StatusPollError``, and the barrier counts it.
        """

        if self.server is None or not self.server.alive():
            self._fail(
                f"supermemory: the local server process is not running for scenario "
                f"{self.scenario_id} (it exited, or was never started)"
            )
        return self._fetch_readiness()

    def _fetch_state(self) -> tuple[str, int]:
        status, _dreaming, count = self._fetch_readiness()
        return status, count

    def _fetch_readiness(self) -> tuple[str, str | None, int]:
        """``(status, dreaming_status, linked memory count)`` of the document.

        The barrier runs only after a saved Stop of its stage, so the document
        exists. A read that fails with the server process alive (a timeout or
        connection error, a 5xx answer, an unreadable body or one with no
        status) raises ``_StatusPollError``, and the barrier counts
        it and polls again. A 404 (the document is gone after a saved Stop), a
        refused key (401/403) and any other answer outside 2xx and 5xx (a 4xx,
        or a redirect the client did not follow) are harness errors at once.
        """

        try:
            http_status, body = self._status_fetcher(
                self._document_url(),
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Accept": "application/json",
                    "x-sm-source": "codex",
                },
                timeout=self.config.limits.status_timeout_s,
            )
        except Exception as exc:
            raise _StatusPollError(
                f"request failed ({type(exc).__name__}: {exc})"
            ) from exc
        code = int(http_status)
        if code in (401, 403):
            self._fail(
                f"supermemory: document status refused ({code}) for scenario "
                f"{self.scenario_id}; the local server refused its own key"
            )
        if code == 404:
            self._fail(
                f"supermemory: session document missing for scenario "
                f"{self.scenario_id} although a Stop of it was saved (HTTP 404)"
            )
        if 500 <= code <= 599:
            raise _StatusPollError(f"HTTP {code}")
        if not 200 <= code < 300:
            self._fail(
                f"supermemory: document status answered HTTP {code} for scenario "
                f"{self.scenario_id}"
            )
        if not isinstance(body, Mapping):
            raise _StatusPollError("unreadable body")
        return _document_readiness(body)

    def _wait_barrier(self) -> str:
        """Wait for memory processing completion or the stage window deadline.

        Reads ``GET /v3/documents/{id}?namespace={containerTag}``: when
        ``dreamingStatus`` is reported, the barrier exits early once
        ``status == "done"`` and ``dreamingStatus == "done"`` hold steady for
        ``max(settle_s, poll_interval_s)``, or immediately on ``status == "failed"``.
        When ``dreamingStatus`` is absent (legacy v5 mock shape), the window is
        held until ``window_end = min(last_stop + stage_deadline_s,
        started + barrier_timeout_s)``.
        """

        limits = self.config.limits
        started = self._clock()
        last_stop = self._last_stop_at if self._last_stop_at is not None else started
        window_end = min(
            last_stop + limits.stage_deadline_s, started + limits.barrier_timeout_s
        )
        self._stats.barrier_waits += 1
        if self._last_flush_at is not None and limits.settle_s > 0:
            remaining = self._last_flush_at + limits.settle_s - self._clock()
            if remaining > 0:
                self._sleep(remaining)
        state: tuple[str, int] = ("", 0)
        last_error = ""
        ready_since: float | None = None
        ready_settle = max(limits.settle_s, limits.poll_interval_s)
        try:
            while True:
                self._stats.barrier_polls += 1
                dreaming_status: str | None = None
                try:
                    status_val, dreaming_status, mem_count = self._poll_document()
                except _StatusPollError as exc:
                    self._stats.status_poll_failures += 1
                    last_error = str(exc)
                    answered = False
                    ready_since = None
                else:
                    state = (status_val, mem_count)
                    self._document_state = state
                    answered = True
                now = self._clock()
                if answered and dreaming_status is not None:
                    if state[0] == _FAILED:
                        break
                    if state[0] == _DONE and dreaming_status == _DONE:
                        if ready_since is None:
                            ready_since = now
                        if now - ready_since >= ready_settle:
                            break
                    else:
                        ready_since = None
                if now < window_end:
                    self._sleep(min(limits.poll_interval_s, window_end - now))
                    continue
                if answered:
                    break
                # The read at the window's end, or one of its retries, failed.
                grace_end = window_end + FINAL_READ_GRACE_S
                if now >= grace_end:
                    self._fail(
                        f"supermemory: server alive but not answering status reads "
                        f"for {FINAL_READ_GRACE_S:g} s for scenario "
                        f"{self.scenario_id} (last: {last_error})"
                    )
                self._sleep(min(limits.poll_interval_s, grace_end - now))
        finally:
            self._stats.barrier_wait_s += self._clock() - started
        status = state[0]
        if status == _DONE:
            outcome = "done"
            self._stats.documents_done += 1
        elif status == _FAILED:
            outcome = "failed"
            self._stats.documents_failed += 1
        else:
            outcome = "unfinished"
            self._stats.documents_unfinished += 1
        self._barrier_outcome = outcome
        return outcome


    # -- metering settle -------------------------------------------------------------

    def _proxy_snapshot(self) -> dict[str, Any]:
        proxy = getattr(self.server, "proxy", None)
        snapshot = getattr(proxy, "snapshot", None)
        if not callable(snapshot):
            return {}
        try:
            result = snapshot()
        except Exception:
            return {}
        return dict(result) if isinstance(result, Mapping) else {}

    def _ensure_telescope_baseline_locked(self) -> dict[str, Any]:
        existing = self._run_counter.get("supermemory_proxy_baseline")
        if isinstance(existing, Mapping) and existing:
            return dict(existing)
        baseline0 = getattr(self.server, "proxy_baseline0", None)
        if callable(baseline0):
            baseline0 = baseline0()
        if not (isinstance(baseline0, Mapping) and baseline0):
            baseline0 = self._proxy_snapshot()
        if not (isinstance(baseline0, Mapping) and baseline0):
            return {}
        stored = dict(baseline0)
        self._run_counter["supermemory_proxy_baseline0"] = dict(stored)
        self._run_counter["supermemory_proxy_baseline"] = stored
        return stored

    def _settle_proxy(self, *, stage_captures: int) -> None:
        """Book the memory LLM calls since the last settle (telescoping).

        Under the run lock: ``now - baseline`` goes to this family and
        the run-wide totals, then ``baseline = now``. A missing or
        backwards snapshot is a loud failure, never a delta from zero.
        Metered zero is judged run-wide: captures were saved but the
        run's settled LLM calls are still zero.
        """

        with self._run_lock:
            baseline = self._ensure_telescope_baseline_locked()
            now = self._proxy_snapshot()
            if not baseline or not now:
                self._fail(
                    f"supermemory: proxy snapshot unavailable at settle for "
                    f"scenario {self.scenario_id}; refusing delta from zero"
                )
            missing = [
                key
                for key in _TELESCOPE_SETTLED_KEYS
                if key not in now or key not in baseline
            ]
            if missing:
                self._fail(
                    f"supermemory: proxy snapshot missing counters {missing} "
                    f"at settle for scenario {self.scenario_id}"
                )
            deltas = {
                key: float(now.get(key) or 0.0) - float(baseline.get(key) or 0.0)
                for key in _TELESCOPE_SETTLED_KEYS
            }
            negative = [key for key, value in deltas.items() if value < 0]
            if negative:
                self._fail(
                    f"supermemory: proxy counters moved backwards {negative} at "
                    f"settle for scenario {self.scenario_id}"
                )
            self._run_counter["supermemory_proxy_baseline"] = dict(now)
            for key, settled_key in _TELESCOPE_SETTLED_KEYS.items():
                if key == "llm_cost_usd":
                    total = float(self._run_counter.get(settled_key, 0.0) or 0.0)
                    self._run_counter[settled_key] = total + deltas[key]
                else:
                    total_int = int(self._run_counter.get(settled_key, 0) or 0)
                    self._run_counter[settled_key] = total_int + int(deltas[key])
            global_llm_calls = int(
                self._run_counter.get("supermemory_settled_llm_calls", 0) or 0
            )
            baseline0 = self._run_counter.get("supermemory_proxy_baseline0")
            reconciles = isinstance(baseline0, Mapping) and bool(baseline0)
            if reconciles:
                for key, settled_key in _TELESCOPE_SETTLED_KEYS.items():
                    expected = float(now.get(key) or 0.0) - float(
                        baseline0.get(key) or 0.0
                    )
                    settled_total = float(self._run_counter.get(settled_key, 0) or 0)
                    if key == "llm_cost_usd":
                        if abs(settled_total - expected) > 1e-9:
                            reconciles = False
                            break
                    elif int(settled_total) != int(expected):
                        reconciles = False
                        break
        llm_cost = float(deltas["llm_cost_usd"])
        self._stats.extraction_calls += int(deltas["llm_calls"])
        self._stats.extraction_prompt_tokens += int(deltas["llm_prompt_tokens"])
        self._stats.extraction_completion_tokens += int(deltas["llm_completion_tokens"])
        self._stats.extraction_cached_tokens += int(deltas["llm_cached_tokens"])
        self._stats.extraction_cost_usd += llm_cost
        self._stats.embedding_calls += int(deltas["embedding_calls"])
        self._stats.embedding_tokens += int(deltas["embedding_tokens"])
        if llm_cost > 0 and self.guard is not None:
            self.guard.record_cost(llm_cost)
        if stage_captures > 0 and global_llm_calls == 0:
            self._fail(
                f"supermemory: metered zero for scenario {self.scenario_id} "
                f"(stage_captures={stage_captures}, settled_llm_calls_run_wide=0); "
                "the server's memory model never went through the metering proxy"
            )
        self._stats.metering_complete = bool(reconciles) and (
            stage_captures == 0 or global_llm_calls > 0
        )

    def settle_after_probes(self) -> None:
        """Final settle after probe reads (search-time LLM calls, late memory work)."""

        self._settle_proxy(stage_captures=0)

    def _settle_after_probes_quiet(self, context: str) -> None:
        try:
            self._settle_proxy(stage_captures=0)
        except Exception as exc:  # noqa: BLE001 - recorded, not masking
            self._record_fork_error(
                f"{context}: post-probe settle failed: {type(exc).__name__}: {exc}"
            )

    # -- recall ------------------------------------------------------------------

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        """Probe read through a fresh Codex session (no Stop ever)."""

        self.prepare()
        self._stats.recall_calls += 1
        if probe_id:
            fork_session = f"{probe_id}-{self.run_token}-fork"
            fork_turn = f"{probe_id}-fork"
        else:
            self._fork_seq += 1
            fork_session = f"fork-{self.run_token}-{self._fork_seq}"
            fork_turn = f"fork-{self._fork_seq}"
        label = str(probe_id or fork_session)
        try:
            self._write_home(self._fork_home)
        except Exception as exc:
            text = (
                f"supermemory: fork home creation failed for probe {label}: "
                f"{type(exc).__name__}: {exc}"
            )
            self._record_fork_error(text)
            raise MemoryBackendError(text) from exc
        start_result, start_ok = self._call_hook(
            "SessionStart",
            {
                "hook_event_name": "SessionStart",
                "session_id": fork_session,
                "source": "startup",
                "cwd": str(self._cwd),
            },
            home=self._fork_home,
            timeout=self.config.limits.hook_timeout_s,
        )
        if not start_ok:
            text = f"supermemory: fork SessionStart failed for probe {label}"
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        prompt_result, prompt_ok = self._call_hook(
            "UserPromptSubmit",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": fork_session,
                "turn_id": fork_turn,
                "prompt": query,
                "cwd": str(self._cwd),
            },
            home=self._fork_home,
            # Above the plugin's own 60 s recall timeout: the plugin's
            # "recall unavailable" exit (its graceful path) then arrives
            # instead of the harness killing the hook first.
            timeout=self.config.limits.user_prompt_hook_timeout_s,
        )
        if not prompt_ok:
            self._settle_after_probes_quiet(
                f"fork UserPromptSubmit failed for probe {label}"
            )
            text = f"supermemory: fork UserPromptSubmit failed for probe {label}"
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        profile_block = _extract_additional_context(start_result).strip()
        recall_block = _extract_additional_context(prompt_result).strip()
        start_message = _system_message(start_result)
        recall_message = _system_message(prompt_result)
        unavailable = [
            message
            for message in (start_message, recall_message)
            if "unavailable" in message or "NOT active" in message
        ]
        if "NOT active" in profile_block or "NOT active" in recall_block:
            text = (
                f"supermemory: plugin reports memory not active for probe {label} "
                "(authentication)"
            )
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        try:
            self.settle_after_probes()
        except MemoryBackendError as exc:
            self._record_fork_error(
                f"supermemory: post-probe settle failed for probe {label}: {exc}"
            )
            raise
        if unavailable:
            self._stats.recall_unavailable += 1
        if unavailable and not profile_block and not recall_block:
            text = (
                f"supermemory: profile and recall unavailable for probe {label}: "
                f"{unavailable}"
            )
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        blocks = [block for block in (profile_block, recall_block) if block]
        chunks, omitted = fit_blocks_by_item(blocks, self.budget_tokens)
        packed_text, tokens, _truncated, extra, selected = pack_complete_context(
            chunks, self.budget_tokens
        )
        omitted += int(extra)
        item_counts = [count_memory_items(block) for block in chunks]
        # returned_count counts items actually delivered after packing,
        # not everything the plugin emitted before the budget cut.
        delivered_count = sum(item_counts[index] for index in selected)
        diagnostics: dict[str, Any] = {
            "backend": self.name,
            "deviation": SUPERMEMORY_RENDER_DEVIATION,
            "probe_read_path": "plugin_hook_fork_recall_plus_supermemory_tools",
            "context_limit": "plugin: maxProfileItems per profile list + 5 recall results",
            "returned_count": delivered_count,
            "profile_items": count_memory_items(profile_block),
            "recall_items": count_memory_items(recall_block),
            "selected_indices": selected,
            "omitted_count": int(omitted),
            "hook_failures": self._stats.hook_failures,
            "container_tag": self.container_tag,
            "document_status": self._document_state[0],
            "document_memories": self._document_state[1],
            "barrier_outcome": self._barrier_outcome,
            "unflushed_rows": int(self._unflushed_rows),
            "plugin_messages": [m for m in (start_message, recall_message) if m],
            "fork_errors": list(self._fork_errors),
        }
        return MemoryContext(
            text=packed_text,
            chunks=[chunks[index] for index in selected],
            tokens=tokens,
            item_count=delivered_count,
            omitted_count=int(omitted),
            diagnostics=diagnostics,
        )

    # -- read-only probe tools ---------------------------------------------------

    def _search_url(self) -> str:
        namespace = urllib.parse.quote(self.container_tag, safe="")
        return f"{self.base_url}/ns/{namespace}/search"

    @staticmethod
    def _format_search_results(
        container_tag: str, body: Mapping[str, Any]
    ) -> str:
        raw_results = body.get("results")
        items = raw_results if isinstance(raw_results, list) else []
        formatted: list[dict[str, Any]] = []
        for entry in items:
            if not isinstance(entry, Mapping):
                continue
            text = ""
            for key in ("memory", "chunk", "content", "text", "context"):
                candidate = entry.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    text = candidate.strip()
                    break
            if not text:
                continue
            meta = entry.get("metadata")
            meta_dict = meta if isinstance(meta, Mapping) else {}
            system = entry.get("system")
            system_dict = system if isinstance(system, Mapping) else {}
            item_out: dict[str, Any] = {
                "id": entry.get("id"),
                "text": text,
            }
            title = entry.get("title") or meta_dict.get("title")
            if isinstance(title, str) and title.strip():
                item_out["title"] = title.strip()
            filepath = next(
                (
                    str(cand).strip()
                    for cand in (
                        entry.get("filepath"),
                        entry.get("filePath"),
                        entry.get("path"),
                        system_dict.get("filepath"),
                        system_dict.get("filePath"),
                        system_dict.get("path"),
                        meta_dict.get("filepath"),
                        meta_dict.get("filePath"),
                        meta_dict.get("path"),
                    )
                    if isinstance(cand, str) and cand.strip()
                ),
                None,
            )
            if filepath:
                item_out["filepath"] = filepath
            score = (
                entry.get("score")
                if entry.get("score") is not None
                else entry.get("similarity")
            )
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                item_out["score"] = round(float(score), 4)
            updated_at = entry.get("updatedAt") or system_dict.get("updatedAt")
            if isinstance(updated_at, str) and updated_at.strip():
                item_out["updated_at"] = updated_at.strip()
            result_type = entry.get("resultType")
            if isinstance(result_type, str) and result_type.strip():
                item_out["result_type"] = result_type.strip()
            formatted.append(item_out)
        if not formatted:
            return "No matching memories found in Supermemory."
        return json.dumps(
            {
                "container_tag": container_tag,
                "count": len(formatted),
                "results": formatted,
            },
            ensure_ascii=False,
        )

    def _tool_search_memory(
        self, arguments: Mapping[str, Any]
    ) -> tuple[str, bool]:
        raw_query = arguments.get("query")
        query = raw_query.strip() if isinstance(raw_query, str) else ""
        if not query:
            with self._tool_lock:
                self._stats.mcp_tool_calls += 1
                self._stats.mcp_tool_errors += 1
            return "query must be a non-empty string", True
        raw_limit = arguments.get("limit", 10)
        if (
            isinstance(raw_limit, bool)
            or not isinstance(raw_limit, (int, float))
            or int(raw_limit) <= 0
        ):
            with self._tool_lock:
                self._stats.mcp_tool_calls += 1
                self._stats.mcp_tool_errors += 1
            return "limit must be a positive integer", True
        limit = min(int(raw_limit), 25)
        raw_tag = arguments.get("containerTag")
        if raw_tag is not None:
            if not isinstance(raw_tag, str) or (
                raw_tag.strip() and raw_tag.strip() != self.container_tag
            ):
                with self._tool_lock:
                    self._stats.mcp_tool_calls += 1
                    self._stats.mcp_tool_errors += 1
                return (
                    f"containerTag must match this scenario container ({self.container_tag})",
                    True,
                )

        self.prepare()
        if self.server is None or not self.server.alive():
            with self._tool_lock:
                self._stats.mcp_tool_calls += 1
                self._stats.mcp_tool_errors += 1
            raise MemoryBackendError(
                f"supermemory: search_memory server is not running for scenario {self.scenario_id}"
            )
        failed = False
        try:
            http_status, body = self._search_fetcher(
                self._search_url(),
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "x-sm-source": "codex",
                },
                payload={
                    "query": query,
                    "limit": limit,
                    "searchMode": "hybrid",
                },
                timeout=self.config.limits.user_prompt_hook_timeout_s,
            )
            code = int(http_status)
            if not (200 <= code < 300) or not isinstance(body, Mapping):
                raise MemoryBackendError(
                    f"supermemory: search_memory returned HTTP {code} for scenario {self.scenario_id}"
                )
            text = self._format_search_results(self.container_tag, body)
        except Exception as exc:
            failed = True
            with self._tool_lock:
                self._stats.mcp_tool_calls += 1
                self._stats.mcp_tool_errors += 1
            message = (
                str(exc)
                if isinstance(exc, MemoryBackendError)
                else f"supermemory: search_memory failed for scenario {self.scenario_id}: {type(exc).__name__}: {exc}"
            )
            self._record_fork_error(message)
            self._settle_after_probes_quiet("search_memory")
            if isinstance(exc, MemoryBackendError):
                raise
            raise MemoryBackendError(message) from exc
        finally:
            if not failed and self._proxy_snapshot():
                self._settle_proxy(stage_captures=0)
        with self._tool_lock:
            self._stats.mcp_tool_calls += 1
        return text, False

    def _note_tool_limit_hit(self) -> None:
        with self._tool_lock:
            self._stats.mcp_tool_limit_hits += 1

    def probe_tools(self) -> CallableMemoryTools:
        """Read-only Supermemory search tool matching the plugin's search_memory hint."""

        self.prepare()
        tools = [
            {
                "name": "search_memory",
                "description": (
                    "Search Supermemory (learned memories and unclipped source "
                    "chunks) for deeper history in this workspace container."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural-language search query.",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of results to return (1-25, default 10).",
                        },
                        "containerTag": {
                            "type": "string",
                            "description": f"Optional containerTag (must match {self.container_tag}).",
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            }
        ]
        return CallableMemoryTools(
            tools,
            handlers={"search_memory": self._tool_search_memory},
            max_calls=DEFAULT_MEMORY_TOOL_MAX_CALLS,
            on_limit_hit=self._note_tool_limit_hit,
        )

    # -- stats / close -------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        s = self._stats
        return {
            "scenario_id": self.scenario_id,
            "captures": s.captures,
            "rounds_submitted": s.captures,
            "capture_missing": s.capture_missing,
            "stop_retries": s.stop_retries,
            "segments_incomplete": s.segments_incomplete,
            "dropped_tool_messages": s.dropped_tool_messages,
            "dropped_system_messages": s.dropped_system_messages,
            "tool_fed": s.tool_fed,
            "rows_written": s.rows_written,
            "hook_calls": s.hook_calls,
            "hook_failures": s.hook_failures,
            "recall_calls": s.recall_calls,
            "search_calls": s.recall_calls,
            "recall_unavailable": s.recall_unavailable,
            "barrier_polls": s.barrier_polls,
            "barrier_waits": s.barrier_waits,
            "barrier_wait_s": round(s.barrier_wait_s, 3),
            "documents_done": s.documents_done,
            "documents_failed": s.documents_failed,
            "documents_unfinished": s.documents_unfinished,
            "status_poll_failures": s.status_poll_failures,
            # The local server's memory model goes through the run's
            # metering proxy; settled per family by the telescope.
            "extraction_calls": s.extraction_calls,
            "extraction_prompt_tokens": s.extraction_prompt_tokens,
            "extraction_completion_tokens": s.extraction_completion_tokens,
            "extraction_cached_tokens": s.extraction_cached_tokens,
            "extraction_cost_usd": s.extraction_cost_usd,
            "embedding_calls": s.embedding_calls,
            "embedding_tokens": s.embedding_tokens,
            "embedding_cost_usd": 0.0,
            "metering_complete": bool(s.metering_complete),
            "cap_exceeded": bool(s.cap_exceeded),
            "mcp_tool_calls": s.mcp_tool_calls,
            "mcp_tool_errors": s.mcp_tool_errors,
            "mcp_tool_limit_hits": s.mcp_tool_limit_hits,
            "error": (
                f"{type(self._error).__name__}: {self._error}"
                if self._error is not None
                else None
            ),
            "fork_errors": list(self._fork_errors),
            "diagnostics": {
                "fork_errors": list(self._fork_errors),
                "container_tag": self.container_tag,
            },
        }

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        row: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key in _STATS_INT_KEYS:
            row[key] = int(after.get(key) or 0) - int(before.get(key) or 0)
        row["barrier_wait_s"] = round(
            float(after.get("barrier_wait_s") or 0.0)
            - float(before.get("barrier_wait_s") or 0.0),
            3,
        )
        row["rounds_submitted"] = row["captures"]
        row["extraction_cost_usd"] = float(
            after.get("extraction_cost_usd") or 0.0
        ) - float(before.get("extraction_cost_usd") or 0.0)
        row["embedding_cost_usd"] = 0.0
        row["metering_complete"] = bool(after.get("metering_complete"))
        row["cap_exceeded"] = bool(after.get("cap_exceeded"))
        row["error"] = after.get("error")
        before_errors = before.get("fork_errors") or []
        after_errors = after.get("fork_errors") or []
        row["fork_errors"] = list(after_errors[len(before_errors) :])
        return row

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._api_key = None
        keep = KEEP_STORE_DEFAULT == "always" or (
            KEEP_STORE_DEFAULT == "on_error" and self._error is not None
        )
        if not keep and self.family_dir.exists():
            try:
                resolved = self.family_dir.resolve()
                root = self.workdir.resolve()
                if resolved.is_relative_to(root) and resolved != root:
                    shutil.rmtree(resolved)
            except OSError:
                pass
