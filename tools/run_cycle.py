#!/usr/bin/env python3
"""Production driver for one full live benchmark cycle (16 invocations / 18 arms).

This replaces the throwaway ``/tmp`` drivers used for earlier cycles.  It
runs the shipped scenario configs, in ``VALID_ARMS`` order, strictly
sequentially, applying a $3.0 per-invocation budget cap, and stops the
whole chain at the first failed gate.  No arm is ever retried or skipped
automatically, and an existing ``out_dir`` is never overwritten.

Usage (from anywhere; tool paths are absolute and subprocesses run with
``cwd=ROOT`` — except digest *publish*, which runs with
``cwd=<runs-root>`` and a bundle argument relative to it so the digest
registry keeps its canonical relative bundle ids)::

    python3 tools/run_cycle.py --dry-run
    python3 tools/run_cycle.py --preflight-only
    python3 tools/run_cycle.py                         # fresh full cycle
    python3 tools/run_cycle.py --resume                # continue from state
    python3 tools/run_cycle.py --cycle-label cycle3-v9

The FalkorDB container required by the ``graphiti`` arm is *not* started
by this script; preflight checks ``127.0.0.1:6379`` and prints the exact
``docker run`` command from ``docs/GRAPHITI.md`` when it is not reachable.
Likewise the local reranker/embedding services are only TCP-probed
(connect, no payload, never restarted).

State lives under ``<runs-root>/_cycle-<label>-state/`` (``state.json``
written atomically after every transition, per-step ``logs/<id>.log`` and
the generated effective configs under ``configs/``).  Shipped files under
``configs/`` are read but never modified.

Gates, evaluated in order after every invocation (a failure stops the
chain; stage names are recorded in the state):

* ``G1`` runner exit code is 0;
* ``G2`` exactly the expected number of bundles was produced
  (``manifest.json`` discovery under ``out_dir``; the baselines suite
  produces 3, every other invocation 1);
* ``G3`` ``tools/audit_bundle.py`` passes for every bundle;
* ``G4`` ``manifest.protocol_version`` equals the current
  ``ACTION_PROTOCOL_VERSION`` imported from the harness;
* ``G5`` metrics are complete: ``broken_probes == 0``,
  ``probes_total == 24`` and ``fields_total == 110`` (the corpus
  ``data/memory-lifecycle-2026-11-22`` has 12 scenarios x 2 probes and
  110 rubric fields);
* ``G6`` cost accounting is complete under the same logic as
  ``tools/summarize_run.py`` (``harness.run_summary``): either factual
  ``cost_complete`` holds, or the cache-independent comparative price
  is complete (``memory_cache_cost.complete`` with a
  ``total_simulated_usd`` present), with factual ``cost_complete``
  disclosed as-is in state when the simulated path passes;
* ``G7`` ``tools/bundle_digest.py publish`` (without ``--replace``;
  bundle id relative to the runs root, as the registry contract
  requires) and ``verify`` (by absolute path) pass for every bundle.

Score (``fields_correct``) is intentionally not a gate.
"""

from __future__ import annotations

import argparse
import copy
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.config_env import ConfigEnvError, expand_config_env  # noqa: E402
from harness.run_summary import arm_row, broken_probe_check, summarize_run  # noqa: E402
from harness.session_action_baselines import ACTION_PROTOCOL_VERSION  # noqa: E402

RUNNER = ROOT / "tools" / "run_session_baselines.py"
AUDIT_TOOL = ROOT / "tools" / "audit_bundle.py"
DIGEST_TOOL = ROOT / "tools" / "bundle_digest.py"
DATA_DIR = ROOT / "data" / "memory-lifecycle-2026-11-22"
SCENARIOS_DIR = ROOT / "configs" / "scenarios"

DEFAULT_LABEL = "cycle3-v9"
BUDGET_CAP_USD = 3.0

# Corpus constants (data/memory-lifecycle-2026-11-22): 12 scenarios with
# 2 probes each = 24 probes; the rubric declares 110 checked fields.
EXPECTED_PROBES = 24
EXPECTED_FIELDS = 110

# Preflight refuses to start a full cycle with less than this much free
# space in the runs root (bundles, ledgers and per-arm work directories
# accumulate under out_dir; filling the disk mid-chain would leave a
# half-written invocation that cannot be resumed into the same out_dir).
MIN_FREE_BYTES = 5 * 1024 * 1024 * 1024

FALKORDB_HOST = "127.0.0.1"
FALKORDB_PORT = 6379
# Exact command from docs/GRAPHITI.md ("2. FalkorDB"), one line.
FALKORDB_DOCKER_CMD = (
    "docker run -d --name memroi-falkordb -p 6379:6379 "
    "falkordb/falkordb:v4.24.0@sha256:"
    "d5352cbd4059f7fe38cf04c431f5507510e22f4bde8057675ede323c6a96d7ec"
)

BASH = "/bin/bash"
# Wrapper for invocations that must source env.sh first.  The env file is
# passed as $0 and the real command as "$@", so no shell string ever
# carries a secret value and env values are never logged.
ENV_WRAPPER = 'source "$0"; exec "$@"'

# Supermemory sidecar precedent (shipped llm.api_key_token_file is null and
# MODEL_API_KEY is absent in the launcher env): the effective sidecar is a
# clone in the work dir with only this one field pointed at the provider
# token file.  Ported verbatim from the cycle2-v8 /tmp config generator.
SUPERMEMORY_TOKEN_FILE_REF = (
    "${MEMROI_SECRETS_DIR:-~/Проекты/ledgermind/"
    "ledgermind-platform/deploy/secrets}/openrouter.token"
)
SUPERMEMORY_SHIPPED = ROOT / "configs" / "supermemory.json"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
# Case-insensitive: an upper-case scheme (HTTPS://…) must not slip past.
_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
# Schemeless hosted endpoints (``api.supermemory.ai/v1`` without a scheme)
# are caught on URL-ish keys, and known hosted suffixes anywhere.
_KNOWN_HOSTED_SUFFIXES = ("supermemory.ai",)
_KNOWN_HOSTED_RE = re.compile(
    r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:"
    + "|".join(re.escape(s) for s in _KNOWN_HOSTED_SUFFIXES)
    + r")\b",
    re.IGNORECASE,
)
_URL_KEY_HINTS = ("url", "endpoint", "host", "base")

# load_config / validate_config signatures (tools/run_session_baselines.py):
#   load_config(path) -> dict
#   validate_config(config) -> None   (raises SessionActionError)
VALIDATE_CODE = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from tools.run_session_baselines import load_config, validate_config; "
    "validate_config(load_config(sys.argv[2]))"
)


@dataclass(frozen=True)
class StepSpec:
    """One invocation of the cycle, in VALID_ARMS order.

    ``python_kind`` records the precedent that chose the interpreter:
    ``system`` (python3 from PATH, resolved to an absolute path),
    ``root-venv`` (the repo ``.venv``, used by mem0), or ``env-venv``
    (a dedicated venv under the sibling memroi-env tree, used by
    memobase / graphiti / langmem).  ``needs_env`` marks invocations
    launched through the env.sh bash wrapper (claude_mem, honcho,
    letta, supermemory, graphiti, loom — as recorded for cycle2-v8).
    """

    step_id: str
    scenario: str
    out_token: str
    python_kind: str
    venv_name: str | None
    needs_env: bool
    expected_bundles: int


# 16 invocations / 18 arms, flattened in VALID_ARMS order:
# no_memory, raw_history, sqlite_fts5, mem0_oss, ledgermind, reme,
# hindsight, cognee, claude_mem, memobase, honcho, letta, supermemory,
# graphiti, langmem, loom, mnemocore, kyb_journal.  The baselines suite is one
# invocation with 3 arms.
STEP_SPECS: tuple[StepSpec, ...] = (
    StepSpec("baselines", "all-baselines", "baselines", "system", None, False, 3),
    StepSpec("mem0", "all-mem0", "mem0", "root-venv", None, False, 1),
    StepSpec("ledgermind", "all-ledgermind", "ledgermind", "system", None, False, 1),
    StepSpec("reme", "all-reme", "reme", "system", None, False, 1),
    StepSpec("hindsight", "all-hindsight", "hindsight", "system", None, False, 1),
    StepSpec("cognee", "all-cognee", "cognee", "system", None, False, 1),
    StepSpec("claude_mem", "all-claude-mem", "claude-mem", "system", None, True, 1),
    StepSpec("memobase", "all-memobase", "memobase", "env-venv", "memobase", False, 1),
    StepSpec("honcho", "all-honcho", "honcho", "system", None, True, 1),
    StepSpec("letta", "all-letta", "letta", "system", None, True, 1),
    StepSpec("supermemory", "all-supermemory", "supermemory", "system", None, True, 1),
    StepSpec("graphiti", "all-graphiti", "graphiti", "env-venv", "graphiti", True, 1),
    StepSpec("langmem", "all-langmem", "langmem", "env-venv", "langmem", False, 1),
    StepSpec("loom", "all-loom", "loom", "system", None, True, 1),
    StepSpec("mnemocore", "all-mnemocore", "mnemocore", "env-venv", "mnemocore", False, 1),
    StepSpec("kyb_journal", "all-kyb-journal", "kyb-journal", "system", None, True, 1),
)


@dataclass(frozen=True)
class StepPlan:
    """A StepSpec with every path resolved absolute (cwd-independent)."""

    step_id: str
    scenario: str
    python_path: str
    needs_env: bool
    env_sh: Path | None
    scenario_path: Path
    out_dir: Path
    expected_bundles: int

    def config_path(self, configs_dir: Path) -> Path:
        return configs_dir / f"{self.step_id}.json"


def resolve_system_python() -> str:
    """Absolute path of ``python3`` from PATH (never a bare name)."""

    found = shutil.which("python3")
    if found is None:
        return "python3"
    path = Path(found)
    return str(path if path.is_absolute() else path.resolve())


def driver_python() -> str:
    """Interpreter for the audit/digest gate tools.

    Those tools are pure harness/stdlib code driven from the repo root;
    when the project venv exists it is the canonical interpreter (same
    one the mem0 arm runs under), otherwise fall back to the interpreter
    running this driver.
    """

    venv = ROOT / ".venv" / "bin" / "python"
    return str(venv) if venv.is_file() else sys.executable


def build_plans(label: str, runs_root: Path, env_root: Path) -> list[StepPlan]:
    """Resolve all 16 plans.  Pure: touches no files."""

    runs_root = Path(runs_root).resolve()
    env_root = Path(env_root).resolve()
    plans: list[StepPlan] = []
    for spec in STEP_SPECS:
        if spec.python_kind == "system":
            python_path = resolve_system_python()
        elif spec.python_kind == "root-venv":
            python_path = str(ROOT / ".venv" / "bin" / "python")
        elif spec.python_kind == "env-venv":
            assert spec.venv_name is not None
            python_path = str(env_root / "venvs" / spec.venv_name / "bin" / "python")
        else:  # pragma: no cover - table is closed
            raise ValueError(f"unknown python_kind {spec.python_kind!r}")
        plans.append(
            StepPlan(
                step_id=spec.step_id,
                scenario=spec.scenario,
                python_path=python_path,
                needs_env=spec.needs_env,
                env_sh=(env_root / "env.sh") if spec.needs_env else None,
                scenario_path=SCENARIOS_DIR / f"{spec.scenario}.json",
                out_dir=runs_root / f"session-actions-all-{spec.out_token}-{label}",
                expected_bundles=spec.expected_bundles,
            )
        )
    return plans


# ---------------------------------------------------------------------------
# Effective-config generation (ported from the cycle2-v8 /tmp generator).
# Shipped files are loaded read-only; overrides land in copies.
# ---------------------------------------------------------------------------


def build_effective_config(
    scenario: dict[str, Any],
    out_dir: Path,
    supermemory_sidecar: Path | None = None,
) -> dict[str, Any]:
    """Overlay the shipped scenario dict: absolute out_dir, $3 cap,
    absolute sidecar/provider paths.  The input dict is not mutated."""

    config = copy.deepcopy(scenario)
    config["out_dir"] = str(Path(out_dir).resolve())
    config["budget_cap_usd"] = BUDGET_CAP_USD
    for key, value in list(config.items()):
        if key.endswith("_file") and isinstance(value, str):
            config[key] = str(ROOT / "configs" / Path(value).name)
    config["provider_file"] = str(ROOT / "configs" / "provider.json")
    if supermemory_sidecar is not None:
        config["supermemory_file"] = str(Path(supermemory_sidecar).resolve())
    return config


def build_supermemory_sidecar(shipped: dict[str, Any]) -> dict[str, Any]:
    """Clone the shipped supermemory sidecar with the token-file ref set."""

    sidecar = copy.deepcopy(shipped)
    llm = sidecar.get("llm")
    if not isinstance(llm, dict):
        raise ValueError("supermemory config: 'llm' must be an object")
    llm["api_key_token_file"] = SUPERMEMORY_TOKEN_FILE_REF
    return sidecar


def _is_loopback_host(host: str) -> bool:
    host = host.strip().lower()
    if host in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _schemeless_host(value: str) -> str | None:
    """Host of a schemeless endpoint string (``api.example.com/v1``).

    Only consulted for URL-ish config values, so a plain dotted value
    there is an endpoint, not a filename.  Placeholders are left to the
    expansion pass in ``assert_supermemory_loopback``.
    """

    text = value.strip()
    if not text or "${" in text or text.startswith(("/", ".", "~")):
        return None
    authority = re.split(r"[/?#\s]", text, maxsplit=1)[0]
    authority = authority.rsplit("@", 1)[-1]  # drop any userinfo
    host = authority.split(":", 1)[0].strip("[]")
    if not host or _is_loopback_host(host):
        return None
    lowered = host.lower()
    dotted = "." in host
    known = any(
        lowered == suffix or lowered.endswith(f".{suffix}")
        for suffix in _KNOWN_HOSTED_SUFFIXES
    )
    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = False
    return host if (dotted or known or is_ip) else None


def non_loopback_url_hosts(value: Any, *, _url_key: bool = False) -> set[str]:
    """Non-loopback hosts referenced anywhere in *value*.

    Detects, beyond literal http(s) URLs (scheme matched
    case-insensitively): schemeless host[:port][/…] endpoints under
    URL-ish keys (``base_url``, ``endpoint``, ``host``, …) and known
    hosted suffixes (e.g. ``*.supermemory.ai``) in any string.  Only
    host names are returned — never surrounding values.
    """

    hosts: set[str] = set()
    if isinstance(value, str):
        for url in _URL_RE.findall(value):
            host = urllib.parse.urlparse(url).hostname or ""
            if host and not _is_loopback_host(host):
                hosts.add(host.lower())
        for host in _KNOWN_HOSTED_RE.finditer(value):
            candidate = host.group(0)
            if not _is_loopback_host(candidate):
                hosts.add(candidate.lower())
        if _url_key:
            schemeless = _schemeless_host(value)
            if schemeless is not None:
                hosts.add(schemeless.lower())
    elif isinstance(value, dict):
        for key, item in value.items():
            hint = _url_key or (
                isinstance(key, str)
                and any(hint in key.lower() for hint in _URL_KEY_HINTS)
            )
            hosts |= non_loopback_url_hosts(item, _url_key=hint)
    elif isinstance(value, (list, tuple)):
        for item in value:
            hosts |= non_loopback_url_hosts(item, _url_key=_url_key)
    return hosts


def assert_supermemory_loopback(value: Any) -> None:
    """Raise if any URL host in the supermemory config is non-loopback.

    The value is checked as written *and* after ``expand_config_env``,
    so a ``${VAR}`` placeholder that hides a hosted endpoint is caught
    once expanded.  An unresolved placeholder anywhere fails closed:
    loopback cannot be verified for a value that is not fully expanded
    (only the placeholder *name* is reported, never an env value).
    """

    try:
        expanded = expand_config_env(value)
    except ConfigEnvError as exc:
        raise ValueError(
            "supermemory config contains an unresolved placeholder "
            f"({exc}); loopback cannot be verified"
        ) from exc
    bad = non_loopback_url_hosts(value) | non_loopback_url_hosts(expanded)
    if bad:
        raise ValueError(
            "supermemory config must be loopback-only, non-loopback "
            f"URL host(s): {', '.join(sorted(bad))}"
        )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def generate_step_config(plan: StepPlan, configs_dir: Path) -> Path:
    """Write the effective config for one plan into ``configs_dir``."""

    configs_dir = Path(configs_dir)
    scenario = json.loads(plan.scenario_path.read_text(encoding="utf-8"))
    sidecar_path: Path | None = None
    if plan.step_id == "supermemory":
        shipped = json.loads(SUPERMEMORY_SHIPPED.read_text(encoding="utf-8"))
        clone = build_supermemory_sidecar(shipped)
        assert_supermemory_loopback(clone)
        sidecar_path = configs_dir / "supermemory-sidecar.json"
        _write_json(sidecar_path, clone)
    effective = build_effective_config(scenario, plan.out_dir, sidecar_path)
    path = plan.config_path(configs_dir)
    _write_json(path, effective)
    return path


# ---------------------------------------------------------------------------
# Subprocess plumbing.  Calls run with cwd=ROOT and absolute tool paths;
# the sole exception is digest publish (cwd=runs_root, relative bundle
# id — see digest_publish_argv).  Env values are never logged (argv
# carries paths only).
# ---------------------------------------------------------------------------


def run_process(
    argv: list[str], *, cwd: Path = ROOT, log_path: Path | None = None
) -> tuple[int, str]:
    """Run *argv* in the foreground.  With ``log_path`` the child's
    stdout+stderr go to that file; otherwise output is captured."""

    if log_path is not None:
        with open(log_path, "wb") as handle:
            proc = subprocess.run(
                argv, cwd=str(cwd), stdout=handle, stderr=subprocess.STDOUT
            )
        return proc.returncode, ""
    proc = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _wrap_env(plan: StepPlan, inner: list[str]) -> list[str]:
    if plan.needs_env:
        assert plan.env_sh is not None
        return [BASH, "-c", ENV_WRAPPER, str(plan.env_sh), *inner]
    return inner


def runner_argv(plan: StepPlan, config_path: Path) -> list[str]:
    inner = [plan.python_path, "-u", str(RUNNER), "--config", str(config_path)]
    return _wrap_env(plan, inner)


def validate_argv(plan: StepPlan, config_path: Path) -> list[str]:
    inner = [plan.python_path, "-c", VALIDATE_CODE, str(ROOT), str(config_path)]
    return _wrap_env(plan, inner)


def audit_argv(bundle: Path) -> list[str]:
    return [
        driver_python(),
        str(AUDIT_TOOL),
        str(bundle),
        "--data-dir",
        str(DATA_DIR),
    ]


def _registry_args(registry: Path | None) -> list[str]:
    return ["--registry", str(registry)] if registry is not None else []


def digest_publish_argv(
    bundle: Path, runs_root: Path, registry: Path | None = None
) -> list[str]:
    """Publish argv carrying the runs-root-relative bundle id.

    The digest registry is a committed append-only file whose entry ids
    are relative identifiers (``<out>/<run>/<arm>``); publishing with an
    absolute bundle path would write a machine-specific absolute id
    that breaks suffix lookup after the bundles move and bypasses the
    append-only conflict check (same bundle, different id string).
    So publish runs with ``cwd=runs_root`` (see ``run_digest_stage``)
    and a relative bundle argument; the *tool* path stays absolute.
    """

    relative = Path(bundle).resolve().relative_to(Path(runs_root).resolve())
    return [
        driver_python(),
        str(DIGEST_TOOL),
        "publish",
        *_registry_args(registry),
        relative.as_posix(),
    ]


def digest_verify_argv(bundle: Path, registry: Path | None = None) -> list[str]:
    """Verify argv with the absolute bundle path.

    ``harness.bundle_digest.find_entry`` matches a relative registry
    id as a suffix of the queried path, so verifying by absolute path
    (from ``cwd=ROOT``) finds the relative entry — including after the
    runs root is moved.
    """

    return [
        driver_python(),
        str(DIGEST_TOOL),
        "verify",
        *_registry_args(registry),
        str(Path(bundle).resolve()),
    ]


def _tail(text: str, limit: int = 1500) -> str:
    text = (text or "").strip()
    return text[-limit:] if len(text) > limit else text


# ---------------------------------------------------------------------------
# State (atomic tmp+replace after every transition).
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _new_step_state(plan: StepPlan) -> dict[str, Any]:
    return {
        "id": plan.step_id,
        "out_dir": str(plan.out_dir),
        "status": "pending",
        "stage_failed": None,
        "rc": None,
        "bundles": [],
        "started_at": None,
        "finished_at": None,
        "error": None,
    }


def new_state(label: str, plans: list[StepPlan]) -> dict[str, Any]:
    return {"label": label, "steps": [_new_step_state(p) for p in plans]}


def load_state(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        raise ValueError(f"{path}: not a cycle state file")
    return data


def save_state(path: Path, state: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)


def _steps_by_id(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for step in state.get("steps") or []:
        if isinstance(step, dict) and isinstance(step.get("id"), str):
            out[step["id"]] = step
    return out


# ---------------------------------------------------------------------------
# Bundle discovery and gates G2-G6 (pure checks, exercised by the tests).
# ---------------------------------------------------------------------------


def discover_bundles(out_dir: Path) -> list[Path]:
    """Bundle dirs under out_dir, sorted.

    The runner always writes bundles at exactly
    ``<out_dir>/<run>/<arm>/manifest.json``, so discovery is scoped to
    that depth.  A recursive search would also match arm-internal
    manifests (e.g. Letta's per-conversation manifests under
    ``letta_work/families/…/conversations/``), which are not bundles.
    """

    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        return []
    found = {path.parent for path in out_dir.glob("*/*/manifest.json")}
    return sorted(found, key=lambda p: str(p))


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _new_bundle_entry(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "protocol_version": None,
        "broken_probes": None,
        "probes_total": None,
        "fields_correct": None,
        "fields_total": None,
        "cost_booked": None,
        "cost_complete": None,
        "cost_gate_via": None,
        "total_simulated_usd": None,
        "memory_cache_cost_complete": None,
        "memory_simulated_usd": None,
        "memory_no_cache_usd": None,
        "memory_actual_usd": None,
        "memory_cached_share": None,
        "audit_ok": False,
        "digest_ok": False,
    }


def check_protocol(manifest: Any) -> str | None:
    """G4: manifest protocol_version is the current harness constant."""

    if not isinstance(manifest, dict):
        return "manifest.json is not a JSON object"
    version = manifest.get("protocol_version")
    if version != ACTION_PROTOCOL_VERSION:
        return (
            f"manifest.protocol_version={version!r} != "
            f"ACTION_PROTOCOL_VERSION={ACTION_PROTOCOL_VERSION}"
        )
    return None


def _broken_count(metrics: dict[str, Any]) -> int | None:
    """Broken probes per harness/run_summary, or a direct metrics key.

    ``broken_probe_check`` counts memory_error / provider_error /
    budget_exceeded terminations in ``termination_reasons`` and is the
    same logic ``tools/summarize_run.py`` reports as ``probes_broken``;
    a direct ``broken_probes``/``probes_broken`` int key, when present,
    is honoured as well.  ``None`` means unknown (legacy metrics).
    """

    candidates: list[int] = []
    for key in ("broken_probes", "probes_broken"):
        if _is_count(metrics.get(key)):
            candidates.append(int(metrics[key]))
    check = broken_probe_check(metrics)
    if check is not None:
        candidates.append(int(check["probes_broken"]))
    if not candidates:
        return None
    nonzero = next((c for c in candidates if c != 0), None)
    return nonzero if nonzero is not None else 0


def check_metrics(metrics: Any) -> tuple[int | None, str | None]:
    """G5: broken == 0, probes_total == 24, fields_total == 110.

    Returns (broken_count, error).  24/110 are the corpus dimensions
    (12 scenarios x 2 probes; 110 rubric fields — see module constants).
    """

    if not isinstance(metrics, dict):
        return None, "metrics.json is not a JSON object"
    broken = _broken_count(metrics)
    if broken is None:
        return None, "broken probe count unknown (no termination_reasons)"
    if broken != 0:
        return broken, f"broken_probes={broken} != 0"
    probes_total = metrics.get("probes_total")
    if probes_total != EXPECTED_PROBES:
        return broken, f"probes_total={probes_total!r} != {EXPECTED_PROBES}"
    fields_total = metrics.get("fields_total")
    if fields_total != EXPECTED_FIELDS:
        return broken, f"fields_total={fields_total!r} != {EXPECTED_FIELDS}"
    return broken, None


def _cost_info(row: Any, gate_via: str | None) -> dict[str, Any]:
    """Factual G6 disclosure extracted from one ``arm_row``.

    Missing or mistyped blocks yield ``None`` values, never an
    exception: the gate verdict is computed from these same keys.
    """

    row_dict = row if isinstance(row, dict) else {}
    memory_block = row_dict.get("memory_cache_cost")
    if not isinstance(memory_block, dict):
        memory_block = {}
    cache = row_dict.get("memory_cache")
    if not isinstance(cache, dict):
        cache = {}
    return {
        "cost_complete": row_dict.get("cost_complete"),
        "cost_gate_via": gate_via,
        "total_simulated_usd": row_dict.get("total_simulated_usd"),
        "memory_cache_cost_complete": memory_block.get("complete"),
        "memory_simulated_usd": memory_block.get("simulated_usd"),
        "memory_no_cache_usd": memory_block.get("no_cache_usd"),
        "memory_actual_usd": memory_block.get("actual_usd"),
        "memory_cached_share": cache.get("cached_share"),
    }


def check_cost(
    bundle_dir: Path, metrics: dict[str, Any]
) -> tuple[bool, float | None, str | None, dict[str, Any]]:
    """G6: complete cost accounting under harness.run_summary's logic
    (as used by tools/summarize_run.py).

    Returns (passed, cost_booked, error, info).  The gate passes when
    factual ``cost_complete`` holds, or when the cache-independent
    comparative price is complete: ``memory_cache_cost.complete`` is
    True *and* ``total_simulated_usd`` is present (the automatic
    pricing policy in ``docs/EVALUATION_INTEGRITY.md``; no waiver).
    ``info`` always carries the factual row values for state
    disclosure — a simulated pass keeps ``cost_complete`` as-is
    (typically ``false``) alongside the simulated sums.

    Any exception from the summary evaluation — ``summarize_run``
    itself, or the ``arm_row`` fallback used when the arm row is absent
    from the summary — is a clean gate failure, never a traceback: the
    caller records it as stage G6 and stops the chain (a broken bundle
    must not strand the step in ``running``).
    """

    booked_fallback: float | None = None
    costs = metrics.get("costs") if isinstance(metrics, dict) else None
    if isinstance(costs, dict) and isinstance(costs.get("cost_usd"), (int, float)):
        booked_fallback = float(costs["cost_usd"])
    row: dict[str, Any] | None = None
    try:
        summary = summarize_run(Path(bundle_dir).parent)
        arm = str(metrics.get("arm") or Path(bundle_dir).name)
        row = next((r for r in summary.get("arms") or [] if r.get("arm") == arm), None)
        if row is None:
            row = arm_row(metrics, bundle_dir=Path(bundle_dir))
    except Exception as exc:
        return (
            False,
            booked_fallback,
            f"cost evaluation failed: {type(exc).__name__}: {exc}",
            _cost_info(None, None) | {"cost_complete": False},
        )
    row_dict = row if isinstance(row, dict) else {}
    memory_block = row_dict.get("memory_cache_cost")
    memory_complete = (
        memory_block.get("complete") is True
        if isinstance(memory_block, dict)
        else False
    )
    simulated_complete = memory_complete and (
        row_dict.get("total_simulated_usd") is not None
    )
    factual_complete = row_dict.get("cost_complete") is True
    if factual_complete:
        gate_via: str | None = "cost_complete"
    elif simulated_complete:
        gate_via = "simulated"
    else:
        gate_via = None
    info = _cost_info(row_dict, gate_via)
    booked_raw = row_dict.get("cost_usd")
    booked = float(booked_raw) if isinstance(booked_raw, (int, float)) else None
    if gate_via is None:
        return (
            False,
            booked,
            f"cost_complete={row_dict.get('cost_complete')!r} "
            f"memory_cache_cost.complete={memory_block.get('complete') if isinstance(memory_block, dict) else None!r} "
            f"total_simulated_usd={row_dict.get('total_simulated_usd')!r} "
            f"(memory_cost_status={row_dict.get('memory_cost_status')!r})",
            info,
        )
    return True, booked, None, info


def _populate_entry(entry: dict[str, Any], manifest: Any, metrics: Any) -> None:
    if isinstance(manifest, dict) and _is_count(manifest.get("protocol_version")):
        entry["protocol_version"] = int(manifest["protocol_version"])
    elif isinstance(manifest, dict) and manifest.get("protocol_version") is not None:
        entry["protocol_version"] = manifest.get("protocol_version")
    if isinstance(metrics, dict):
        entry["broken_probes"] = _broken_count(metrics)
        for key in ("probes_total", "fields_correct", "fields_total"):
            if _is_count(metrics.get(key)):
                entry[key] = int(metrics[key])
        costs = metrics.get("costs")
        if isinstance(costs, dict) and isinstance(costs.get("cost_usd"), (int, float)):
            entry["cost_booked"] = float(costs["cost_usd"])


def evaluate_existing_bundles(
    plan: StepPlan, step: dict[str, Any]
) -> tuple[str, str] | None:
    """Gates G2-G6 against the bundles already on disk under out_dir.

    Updates ``step["bundles"]`` entries along the way.  Returns
    (stage, reason) on the first failure, else None.
    """

    bundles = discover_bundles(plan.out_dir)
    if len(bundles) != plan.expected_bundles:
        step["bundles"] = []
        return (
            "G2",
            f"expected {plan.expected_bundles} bundle(s) under "
            f"{plan.out_dir}, found {len(bundles)}: "
            f"{[str(b) for b in bundles]}",
        )
    entries: list[dict[str, Any]] = []
    loaded: list[tuple[Path, Any, Any]] = []
    for bundle in bundles:
        entry = _new_bundle_entry(bundle)
        entries.append(entry)
        try:
            manifest = json.loads((bundle / "manifest.json").read_text("utf-8"))
            metrics = json.loads((bundle / "metrics.json").read_text("utf-8"))
        except (OSError, ValueError) as exc:
            _populate_entry(entry, None, None)
            step["bundles"] = entries
            return ("G2", f"bundle {bundle}: unreadable manifest/metrics: {exc}")
        _populate_entry(entry, manifest, metrics)
        loaded.append((bundle, manifest, metrics))
    step["bundles"] = entries
    # G3: scoring audit per bundle.
    for (bundle, _manifest, _metrics), entry in zip(loaded, entries):
        rc, output = run_process(audit_argv(bundle), cwd=ROOT)
        entry["audit_ok"] = rc == 0
        if rc != 0:
            return ("G3", f"audit_bundle rc={rc} for {bundle}: {_tail(output)}")
    # G4: protocol version.
    for (bundle, manifest, _metrics), _entry in zip(loaded, entries):
        error = check_protocol(manifest)
        if error is not None:
            return ("G4", f"bundle {bundle}: {error}")
    # G5: metrics completeness.
    for (bundle, _manifest, metrics), entry in zip(loaded, entries):
        broken, error = check_metrics(metrics)
        entry["broken_probes"] = broken
        if error is not None:
            return ("G5", f"bundle {bundle}: {error}")
    # G6: complete cost accounting (factual or complete simulated price).
    for (bundle, _manifest, metrics), entry in zip(loaded, entries):
        _passed, booked, error, info = check_cost(bundle, metrics)
        entry["cost_complete"] = info.get("cost_complete")
        entry["cost_gate_via"] = info.get("cost_gate_via")
        entry["total_simulated_usd"] = info.get("total_simulated_usd")
        entry["memory_cache_cost_complete"] = info.get("memory_cache_cost_complete")
        entry["memory_simulated_usd"] = info.get("memory_simulated_usd")
        entry["memory_no_cache_usd"] = info.get("memory_no_cache_usd")
        entry["memory_actual_usd"] = info.get("memory_actual_usd")
        entry["memory_cached_share"] = info.get("memory_cached_share")
        if booked is not None:
            entry["cost_booked"] = booked
        if error is not None:
            return ("G6", f"bundle {bundle}: {error}")
    return None


def run_digest_stage(
    step: dict[str, Any],
    *,
    runs_root: Path,
    registry: Path | None = None,
) -> tuple[str, str] | None:
    """G7: publish (no --replace) then verify, per bundle.

    Publish runs with ``cwd=runs_root`` and a relative bundle argument
    so the registry entry id is the canonical relative
    ``<out>/<run>/<arm>``; verify uses the absolute bundle path from
    ``cwd=ROOT`` and finds that entry by suffix matching.
    """

    for entry in step.get("bundles") or []:
        bundle = Path(entry["path"])
        try:
            publish_argv = digest_publish_argv(bundle, runs_root, registry)
        except ValueError as exc:
            return ("G7", f"bundle {bundle}: not under runs root {runs_root}: {exc}")
        rc, output = run_process(publish_argv, cwd=Path(runs_root).resolve())
        if rc != 0:
            return (
                "G7",
                f"bundle_digest publish rc={rc} for {bundle}: {_tail(output)}",
            )
        rc, output = run_process(digest_verify_argv(bundle, registry), cwd=ROOT)
        entry["digest_ok"] = rc == 0
        if rc != 0:
            return ("G7", f"bundle_digest verify rc={rc} for {bundle}: {_tail(output)}")
    return None


def verify_completed_step(plan: StepPlan, step: dict[str, Any]) -> str | None:
    """Resume re-check for a complete step: bundles exist, digest verifies."""

    entries = step.get("bundles") or []
    if len(entries) != plan.expected_bundles:
        return (
            f"state records {len(entries)} bundle(s), expected {plan.expected_bundles}"
        )
    for entry in entries:
        bundle = Path(entry.get("path") or "")
        if (
            not (bundle / "manifest.json").is_file()
            or not (bundle / "metrics.json").is_file()
        ):
            return f"recorded bundle missing on disk: {bundle}"
        rc, output = run_process(digest_verify_argv(bundle), cwd=ROOT)
        if rc != 0:
            return f"digest verify rc={rc} for {bundle}: {_tail(output)}"
    return None


# ---------------------------------------------------------------------------
# Preflight (no paid calls, no arm launches; TCP connect only).
# ---------------------------------------------------------------------------


def tcp_connectable(host: str, port: int, timeout: float = 2.0) -> bool:
    """Connect-only TCP probe: sends nothing, restarts nothing."""

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _ledgermind_config() -> dict[str, Any]:
    return json.loads((ROOT / "configs" / "ledgermind.json").read_text("utf-8"))


def ledgermind_cache_paths() -> list[tuple[str, Path]]:
    """(config key, expanded path) of the LedgerMind release binaries."""

    config = _ledgermind_config()
    out: list[tuple[str, Path]] = []
    for key in ("hook_binary", "core_binary", "local_python"):
        raw = config.get(key)
        if isinstance(raw, str) and raw.strip():
            out.append((key, Path(expand_config_env(raw))))
    return out


def ledgermind_service_endpoints() -> list[tuple[str, str, int]]:
    """(label, host, port) of the reranker and embedding endpoints
    written in configs/ledgermind.json (placeholders expanded)."""

    config = _ledgermind_config()
    out: list[tuple[str, str, int]] = []
    for label in ("reranker", "embedding"):
        section = config.get(label)
        raw = section.get("endpoint") if isinstance(section, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            continue
        parsed = urllib.parse.urlparse(expand_config_env(raw))
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        out.append((label, host, port))
    return out


def _out_dir_covered(step: dict[str, Any] | None) -> bool:
    """An existing out_dir is covered by a complete state record, by a
    skipped-by-owner record (status ``skipped`` never launches the
    runner), or by a G7-only failure (whose bundles G1-G6 already
    passed and which --resume may retry at the digest stage only)."""

    if not step:
        return False
    if step.get("status") in ("complete", "skipped"):
        return True
    return step.get("status") == "failed" and step.get("stage_failed") == "G7"


def run_preflight(
    plans: list[StepPlan],
    configs_dir: Path,
    *,
    state_by_id: dict[str, dict[str, Any]] | None = None,
    check_services: bool = True,
    validate_configs: bool = True,
    check_disk: bool = True,
) -> tuple[list[str], list[str]]:
    """Generate effective configs into *configs_dir* and check everything
    a launch needs.  Returns (failures, report_lines); launches nothing."""

    failures: list[str] = []
    lines: list[str] = []
    state_by_id = state_by_id or {}

    def fail(message: str) -> None:
        failures.append(message)
        lines.append(f"FAIL {message}")

    generated: dict[str, Path] = {}
    for plan in plans:
        step_id = plan.step_id
        config_path = plan.config_path(Path(configs_dir))
        try:
            generated[step_id] = generate_step_config(plan, Path(configs_dir))
            lines.append(f"ok   step {step_id}: effective config {config_path}")
            if step_id == "supermemory":
                lines.append(
                    "ok   step supermemory: loopback assert "
                    "(all URL hosts in the sidecar clone are loopback)"
                )
        except Exception as exc:  # generation errors are preflight failures
            fail(f"step {step_id}: effective config generation failed: {exc}")

        python_path = Path(plan.python_path)
        python_ok = (
            python_path.is_absolute()
            and python_path.is_file()
            and os.access(python_path, os.X_OK)
        )
        if python_ok:
            lines.append(f"ok   step {step_id}: python {plan.python_path}")
        else:
            fail(f"step {step_id}: python missing/not executable: {plan.python_path}")

        if plan.scenario_path.is_file():
            lines.append(f"ok   step {step_id}: scenario {plan.scenario_path}")
        else:
            fail(f"step {step_id}: scenario missing: {plan.scenario_path}")

        if plan.needs_env:
            env_sh = plan.env_sh
            if env_sh is not None and env_sh.is_file():
                lines.append(f"ok   step {step_id}: env.sh {env_sh}")
            else:
                fail(f"step {step_id}: env.sh missing: {env_sh}")

        step_state = state_by_id.get(step_id)
        if plan.out_dir.exists():
            if _out_dir_covered(step_state):
                lines.append(
                    f"ok   step {step_id}: out_dir exists but is covered "
                    f"by state ({step_state['status']}"
                    f"{'/' + str(step_state.get('stage_failed')) if step_state.get('stage_failed') else ''}): "
                    f"{plan.out_dir}"
                )
            else:
                fail(
                    f"step {step_id}: out_dir already exists and is not "
                    f"covered by a complete state record (overwrite is "
                    f"forbidden): {plan.out_dir}; use a new --cycle-label, "
                    f"or --resume if a state file covers it"
                )
        else:
            lines.append(f"ok   step {step_id}: out_dir absent {plan.out_dir}")

        if validate_configs and step_id in generated and python_ok:
            rc, output = run_process(validate_argv(plan, generated[step_id]), cwd=ROOT)
            if rc == 0:
                lines.append(f"ok   step {step_id}: load_config+validate_config pass")
            else:
                fail(
                    f"step {step_id}: load_config+validate_config failed "
                    f"rc={rc}: {_tail(output)}"
                )
        elif validate_configs:
            lines.append(
                f"skip step {step_id}: config validation (python or config unavailable)"
            )

    if check_services:
        for label, host, port in ledgermind_service_endpoints():
            if tcp_connectable(host, port):
                lines.append(f"ok   ledgermind {label} endpoint {host}:{port} open")
            else:
                fail(
                    f"ledgermind {label} endpoint {host}:{port} not "
                    f"reachable (TCP connect only; nothing was restarted)"
                )
        if tcp_connectable(FALKORDB_HOST, FALKORDB_PORT):
            lines.append(
                f"ok   falkordb {FALKORDB_HOST}:{FALKORDB_PORT} open (graphiti)"
            )
        else:
            fail(
                f"falkordb {FALKORDB_HOST}:{FALKORDB_PORT} not reachable "
                f"(graphiti arm needs it; the runner does not start it). "
                f"Start it with: {FALKORDB_DOCKER_CMD}"
            )
        for key, path in ledgermind_cache_paths():
            if path.is_file():
                lines.append(f"ok   ledgermind cache {key}: {path}")
            else:
                fail(f"ledgermind cache path missing ({key}): {path}")

    if check_disk:
        probe_root = plans[0].out_dir.parent if plans else ROOT
        ancestor = probe_root
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        try:
            free = shutil.disk_usage(ancestor).free
        except OSError as exc:
            fail(f"free space in runs root {probe_root} unreadable: {exc}")
        else:
            free_gib = free / (1024**3)
            need_gib = MIN_FREE_BYTES / (1024**3)
            if free >= MIN_FREE_BYTES:
                lines.append(
                    f"ok   free space at {ancestor}: {free_gib:.1f} GiB "
                    f"(>= {need_gib:.0f} GiB)"
                )
            else:
                fail(
                    f"free space at {ancestor}: {free_gib:.1f} GiB < "
                    f"{need_gib:.0f} GiB required"
                )
    return failures, lines


# ---------------------------------------------------------------------------
# Chain execution.
# ---------------------------------------------------------------------------


def _mark_failed(step: dict[str, Any], stage: str, reason: str) -> None:
    step["status"] = "failed"
    step["stage_failed"] = stage
    step["error"] = reason
    step["finished_at"] = _now_iso()


def _mark_complete(step: dict[str, Any]) -> None:
    step["status"] = "complete"
    step["stage_failed"] = None
    step["error"] = None
    step["finished_at"] = _now_iso()


def run_chain(
    *,
    label: str,
    plans: list[StepPlan],
    state: dict[str, Any],
    state_path: Path,
    work_dir: Path,
    configs_dir: Path,
    resume: bool,
) -> int:
    """Run/continue the chain.  Returns the process exit code."""

    by_id = _steps_by_id(state)
    if resume:
        # On resume the step order recorded in state.json governs
        # (an operator may defer a step to the end of the queue by
        # moving its record last); fresh runs use the plan order.
        # Steps missing from state (should not happen after resume
        # validation) keep their plan position at the end.
        recorded = [
            s.get("id")
            for s in state.get("steps") or []
            if isinstance(s, dict) and isinstance(s.get("id"), str)
        ]
        by_plan = {plan.step_id: plan for plan in plans}
        ordered = [by_plan[sid] for sid in recorded if sid in by_plan]
        ordered += [
            plan for plan in plans if plan.step_id not in {p.step_id for p in ordered}
        ]
        plans = ordered
    runs_root = plans[0].out_dir.parent if plans else ROOT
    resume_hint = (
        f"resume: python3 {ROOT / 'tools' / 'run_cycle.py'} --resume "
        f"--cycle-label {label} --runs-root {runs_root} --work-dir {work_dir}"
    )

    def stop(step_id: str, stage: str, reason: str, *, hint: str) -> int:
        print(
            f"STOP at step {step_id} stage {stage}: {reason}; {hint}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    for plan in plans:
        step = by_id[plan.step_id]
        try:
            if step.get("status") == "skipped":
                # Owner-decision skip recorded in state (e.g. an arm
                # structurally unable to finish within the barrier in
                # this cycle): never launched, never a gate failure,
                # reported as skipped — not complete.
                reason = step.get("skip_reason") or "owner decision"
                print(
                    f"STEP {plan.step_id} SKIP (skipped-by-owner: {reason})",
                    flush=True,
                )
                continue

            if resume and step.get("status") == "complete":
                error = verify_completed_step(plan, step)
                if error is not None:
                    _mark_failed(step, "resume-verify", error)
                    # digest_ok in the recorded entries no longer holds
                    for entry in step.get("bundles") or []:
                        entry["digest_ok"] = False
                    save_state(state_path, state)
                    return stop(
                        plan.step_id,
                        "resume-verify",
                        error,
                        hint="a complete step diverged on disk; use a new "
                        "--cycle-label (overwrite is forbidden)",
                    )
                print(f"STEP {plan.step_id} SKIP (complete, verified)", flush=True)
                continue

            if (
                resume
                and step.get("status") == "failed"
                and (step.get("stage_failed") == "G7")
            ):
                # Bundles passed G1-G6 when recorded; re-verify that from
                # disk, then retry ONLY the digest stage.
                failure = evaluate_existing_bundles(plan, step)
                if failure is not None:
                    stage, reason = failure
                    _mark_failed(step, stage, reason)
                    save_state(state_path, state)
                    return stop(
                        plan.step_id,
                        stage,
                        reason,
                        hint="previous G7-only failure no longer re-verifies "
                        "at G1-G6; use a new --cycle-label (overwrite is "
                        "forbidden)",
                    )
                failure = run_digest_stage(step, runs_root=plan.out_dir.parent)
                if failure is not None:
                    stage, reason = failure
                    _mark_failed(step, stage, reason)
                    save_state(state_path, state)
                    return stop(plan.step_id, stage, reason, hint=resume_hint)
                _mark_complete(step)
                save_state(state_path, state)
                print(f"STEP {plan.step_id} OK (digest retried, verified)", flush=True)
                continue

            if resume and step.get("status") in ("failed", "interrupted", "running"):
                stage = str(step.get("stage_failed") or step.get("status"))
                return stop(
                    plan.step_id,
                    stage,
                    f"step is {step.get('status')} in state"
                    f" (stage_failed={step.get('stage_failed')!r}); --resume "
                    f"cannot rerun it (out_dir overwrite is forbidden)",
                    hint="use a new --cycle-label for a fresh chain",
                )

            # Pending step: full invocation, then gates G1-G7 in order.
            # Re-check out_dir immediately before launching the runner:
            # preflight ran earlier, and the runner itself creates
            # out_dir with exist_ok — an out_dir that appeared in the
            # meantime must stop the chain untouched, never be written
            # into.  (Pending steps have no covering state record by
            # construction: complete and G7-failed steps are handled
            # above and never reach this branch.)
            if plan.out_dir.exists():
                reason = (
                    f"out_dir appeared before the runner started and is "
                    f"not covered by a complete state record (overwrite "
                    f"is forbidden): {plan.out_dir}"
                )
                _mark_failed(step, "preflight", reason)
                save_state(state_path, state)
                return stop(
                    plan.step_id,
                    "preflight",
                    reason,
                    hint="use a new --cycle-label (overwrite is forbidden)",
                )
            step["status"] = "running"
            step["stage_failed"] = None
            step["error"] = None
            step["rc"] = None
            step["bundles"] = []
            step["started_at"] = _now_iso()
            step["finished_at"] = None
            save_state(state_path, state)
            log_path = work_dir / "logs" / f"{plan.step_id}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            config_path = plan.config_path(configs_dir)
            print(
                f"STEP {plan.step_id} START python={plan.python_path} "
                f"config={config_path} out_dir={plan.out_dir}",
                flush=True,
            )
            rc, _output = run_process(
                runner_argv(plan, config_path), cwd=ROOT, log_path=log_path
            )
            step["rc"] = rc
            if rc != 0:
                reason = f"runner rc={rc} (log {log_path})"
                _mark_failed(step, "G1", reason)
                save_state(state_path, state)
                return stop(plan.step_id, "G1", reason, hint=resume_hint)
            failure = evaluate_existing_bundles(plan, step)
            if failure is None:
                failure = run_digest_stage(step, runs_root=plan.out_dir.parent)
            if failure is not None:
                stage, reason = failure
                _mark_failed(step, stage, reason)
                save_state(state_path, state)
                return stop(plan.step_id, stage, reason, hint=resume_hint)
            _mark_complete(step)
            save_state(state_path, state)
            print(f"STEP {plan.step_id} OK (gates G1-G7 passed)", flush=True)
        except KeyboardInterrupt:
            step["status"] = "interrupted"
            step["stage_failed"] = None
            step["error"] = "KeyboardInterrupt"
            step["finished_at"] = _now_iso()
            try:
                save_state(state_path, state)
            except OSError:
                pass
            print(
                f"STOP at step {plan.step_id} stage interrupted: "
                f"KeyboardInterrupt; nothing further is launched",
                file=sys.stderr,
                flush=True,
            )
            return 130
    complete_n = sum(1 for s in by_id.values() if s.get("status") == "complete")
    skipped_n = sum(1 for s in by_id.values() if s.get("status") == "skipped")
    print(
        f"CYCLE {label} DONE: {complete_n} invocations complete, "
        f"{skipped_n} skipped-by-owner (of {len(plans)})",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def print_plan(
    plans: list[StepPlan], *, label: str, runs_root: Path, work_dir: Path
) -> None:
    print(f"Cycle plan label={label} runs_root={runs_root} work_dir={work_dir}")
    total = 0
    for index, plan in enumerate(plans, 1):
        total += plan.expected_bundles
        env = f"yes ({plan.env_sh})" if plan.needs_env else "no"
        print(
            f" {index:2d}. {plan.step_id} scenario={plan.scenario_path} "
            f"python={plan.python_path} env.sh={env} "
            f"config={work_dir / 'configs' / f'{plan.step_id}.json'} "
            f"out_dir={plan.out_dir} expected_bundles={plan.expected_bundles}"
        )
    print(
        f"{len(plans)} invocations / {total} arms; budget cap ${BUDGET_CAP_USD:.1f} each"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_cycle.py",
        description=(
            "Run one full live benchmark cycle: 16 sequential invocations "
            "(18 arms) in VALID_ARMS order with a $3.0 budget cap per "
            "invocation, strict gates G1-G7 after each invocation, and "
            "stop-on-first-failure.  FalkorDB (graphiti) and the local "
            "reranker/embedding services must already be running; this "
            "driver only probes them."
        ),
        epilog=(
            "examples:\n"
            "  python3 tools/run_cycle.py --dry-run\n"
            "  python3 tools/run_cycle.py --preflight-only\n"
            "  python3 tools/run_cycle.py --cycle-label cycle3-v9\n"
            "  python3 tools/run_cycle.py --resume --cycle-label cycle3-v9\n"
            "\n"
            "gates: G1 runner rc==0; G2 expected bundle count; "
            "G3 audit_bundle; G4 manifest protocol_version == current "
            "ACTION_PROTOCOL_VERSION; G5 broken_probes==0, "
            "probes_total==24, fields_total==110; G6 cost_complete or "
            "complete simulated price (harness.run_summary logic, "
            "factual cost_complete disclosed in state); G7 bundle_digest publish "
            "(no --replace) + verify.  A failed gate stops the chain "
            "and exits non-zero; Ctrl-C marks the running step "
            "interrupted and exits 130.  --resume skips verified "
            "complete steps, retries only the digest stage of a "
            "G7-only failure, and refuses failed/interrupted steps "
            "(use a new --cycle-label; out_dir is never overwritten).  "
            "A step recorded in state as skipped (status='skipped', "
            "skipped-by-owner with a skip_reason) is never launched "
            "and is reported as skipped, not complete."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cycle-label",
        default=DEFAULT_LABEL,
        help=f"out_dir/work-dir label suffix (default {DEFAULT_LABEL})",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=ROOT.parent / "memroi-runs",
        help="runs root (default: <repo-parent>/memroi-runs, resolved absolute)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="cycle state dir (default: <runs-root>/_cycle-<label>-state)",
    )
    parser.add_argument(
        "--env-root",
        type=Path,
        default=ROOT.parent / "memroi-env",
        help="memroi-env tree holding env.sh and per-arm venvs "
        "(default: <repo-parent>/memroi-env)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from an existing state.json in the work dir",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the 16-step plan and exit 0, creating nothing",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="run preflight checks only (no paid calls, nothing launched); "
        "effective configs are generated in a temporary directory",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    label = str(args.cycle_label)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label) or ".." in label:
        parser.error(f"invalid --cycle-label: {label!r}")
    runs_root = Path(args.runs_root).resolve()
    env_root = Path(args.env_root).resolve()
    work_dir = (
        Path(args.work_dir).resolve()
        if args.work_dir is not None
        else (runs_root / f"_cycle-{label}-state").resolve()
    )
    configs_dir = work_dir / "configs"
    state_path = work_dir / "state.json"
    plans = build_plans(label, runs_root, env_root)

    if args.dry_run:
        print_plan(plans, label=label, runs_root=runs_root, work_dir=work_dir)
        return 0

    if args.preflight_only:
        if args.resume and not state_path.is_file():
            print(
                f"PREFLIGHT FAIL: --resume given but no state file at {state_path}",
                file=sys.stderr,
            )
            return 1
        state_by_id: dict[str, dict[str, Any]] = {}
        if state_path.is_file():
            try:
                state_by_id = _steps_by_id(load_state(state_path))
            except (OSError, ValueError) as exc:
                print(
                    f"PREFLIGHT FAIL: unreadable state {state_path}: {exc}",
                    file=sys.stderr,
                )
                return 1
        # Validation configs go to a TemporaryDirectory: a fresh one
        # inside the work dir when that already exists from a launch,
        # else a plain system temp dir.  No state.json is created here.
        if work_dir.is_dir():
            tmp_ctx = tempfile.TemporaryDirectory(dir=str(work_dir))
        else:
            tmp_ctx = tempfile.TemporaryDirectory()
        with tmp_ctx as tmp:
            failures, lines = run_preflight(
                plans, Path(tmp) / "configs", state_by_id=state_by_id
            )
        for line in lines:
            print(line)
        if failures:
            print(
                f"PREFLIGHT FAIL: {len(failures)} check(s) failed; "
                f"nothing was launched",
                file=sys.stderr,
            )
            return 1
        print("PREFLIGHT OK: nothing launched")
        return 0

    state_by_id = {}
    state: dict[str, Any] | None = None
    if args.resume:
        if not state_path.is_file():
            print(
                f"REFUSE --resume: no state file at {state_path}; "
                f"start fresh (without --resume) or pass the right "
                f"--work-dir/--runs-root",
                file=sys.stderr,
            )
            return 1
        try:
            state = load_state(state_path)
        except (OSError, ValueError) as exc:
            print(
                f"REFUSE --resume: unreadable state {state_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        if state.get("label") != label:
            print(
                f"REFUSE --resume: state label {state.get('label')!r} != "
                f"--cycle-label {label!r}; refusing to mix cycles",
                file=sys.stderr,
            )
            return 1
        state_by_id = _steps_by_id(state)
        for plan in plans:
            recorded = state_by_id.get(plan.step_id)
            if recorded is None:
                print(
                    f"REFUSE --resume: state has no step {plan.step_id}",
                    file=sys.stderr,
                )
                return 1
            if str(recorded.get("out_dir")) != str(plan.out_dir):
                print(
                    f"REFUSE --resume: step {plan.step_id} out_dir in state "
                    f"is {recorded.get('out_dir')!r}, current plan says "
                    f"{plan.out_dir}; use a new --cycle-label",
                    file=sys.stderr,
                )
                return 1
        failures, lines = run_preflight(plans, configs_dir, state_by_id=state_by_id)
        for line in lines:
            print(line)
        if failures:
            print(
                f"PREFLIGHT FAIL: {len(failures)} check(s) failed; "
                f"nothing was launched",
                file=sys.stderr,
            )
            return 1
        assert state is not None
        return run_chain(
            label=label,
            plans=plans,
            state=state,
            state_path=state_path,
            work_dir=work_dir,
            configs_dir=configs_dir,
            resume=True,
        )

    if state_path.is_file():
        print(
            f"REFUSE fresh start: state file already exists at "
            f"{state_path}; use --resume to continue, or a new "
            f"--cycle-label/--work-dir for a fresh chain",
            file=sys.stderr,
        )
        return 1
    failures, lines = run_preflight(plans, configs_dir, state_by_id={})
    for line in lines:
        print(line)
    if failures:
        print(
            f"PREFLIGHT FAIL: {len(failures)} check(s) failed; nothing was launched",
            file=sys.stderr,
        )
        return 1
    state = new_state(label, plans)
    (work_dir / "logs").mkdir(parents=True, exist_ok=True)
    save_state(state_path, state)
    print(
        f"CYCLE {label} START: {len(plans)} invocations, "
        f"runs_root={runs_root}, work_dir={work_dir}",
        flush=True,
    )
    return run_chain(
        label=label,
        plans=plans,
        state=state,
        state_path=state_path,
        work_dir=work_dir,
        configs_dir=configs_dir,
        resume=False,
    )


if __name__ == "__main__":
    raise SystemExit(main())
