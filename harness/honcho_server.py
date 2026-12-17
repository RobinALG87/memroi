"""Local self-hosted Honcho server for the ``honcho`` arm.

One pinned Honcho deployment serves every family of a run, as the
developer's ``docker-compose.yml.example`` lays it out: a pgvector
Postgres database, a Redis cache, the API container
(``sh docker/entrypoint.sh``: provisions the schema, then serves
FastAPI on port 8000) and the deriver worker
(``python -m src.deriver``), all from pinned images on one run-scoped
docker network. Nothing runs in Honcho's cloud: the plugin is pointed
at this server, authentication stays off (the developer's local
default) and no cloud key exists anywhere.

Families are isolated by workspace (``memroi-hon-{run_token}-{scenario}``,
see ``honcho_workspace_name``). The workspace, its peers and its session
are created by the plugin's own hooks; this module makes only
observational calls (``/health``, ``/openapi.json`` for the version,
the workspace queue status, explicit-conclusion counts) plus the
developer's ``schedule_dream`` endpoint, which the backend uses to run
Honcho's dream thresholds on the recorded session clock.

All provider egress (deriver, summaries, dreams, dialectic and
embeddings) goes through the run's ``GatewayProxy`` on the ``honcho``
route (or an owned ``MeteringProxy`` listener in autonomous use): the
containers receive the proxy route URL and the proxy's dummy client
key, never the upstream credentials.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from harness.honcho_backend import (
    ResolvedHonchoConfig,
    honcho_workspace_name,
    resolve_secret,
)
from harness.metering_proxy import GatewayProxy, MeteringProxy
from harness.session_action_baselines import SessionActionError

DockerRunner = Callable[[Sequence[str]], tuple[int, str, str]]

# Workspace names are built from [A-Za-z0-9_-] only (honcho_workspace_name);
# the SQL literal in workspace_db_counts relies on that.
_WORKSPACE_RE = re.compile(r"[A-Za-z0-9_-]+")

_DEFAULT_RATES: dict[str, float] = {
    "input": 0.07,
    "cached_input": 0.002,
    "output": 0.35,
}

# Every Honcho module that makes an LLM call (src/config.py at v3.8.0).
# Each gets the run model through the proxy with the openai transport.
_LLM_MODULE_PREFIXES: tuple[str, ...] = (
    "DERIVER_MODEL_CONFIG",
    "SUMMARY_MODEL_CONFIG",
    "DREAM_DEDUCTION_MODEL_CONFIG",
    "DREAM_INDUCTION_MODEL_CONFIG",
    "DIALECTIC_LEVELS__minimal__MODEL_CONFIG",
    "DIALECTIC_LEVELS__low__MODEL_CONFIG",
    "DIALECTIC_LEVELS__medium__MODEL_CONFIG",
    "DIALECTIC_LEVELS__high__MODEL_CONFIG",
    "DIALECTIC_LEVELS__max__MODEL_CONFIG",
)

_THINKING_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)


def _subprocess_docker_runner(argv: Sequence[str]) -> tuple[int, str, str]:
    completed = subprocess.run(
        [str(item) for item in argv],
        capture_output=True,
        text=True,
        timeout=300,
        shell=False,
        check=False,
    )
    return completed.returncode, completed.stdout or "", completed.stderr or ""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _final_llm_rejection(row: Mapping[str, Any]) -> tuple[int, bool] | None:
    """``(status, upstream)`` of a route answer the container got as final 4xx.

    Route retries (429 and 500/502/503/504) are rows of their own, flagged as
    retries, and a call that succeeded after them is a 200 row. The route
    refuses two requests itself, and the container gets the status it sends:
    a wrong key is 401 (``rejected_auth``, metering_proxy.py:672 and 676) and
    a streamed body is 400 (``rejected_stream``, metering_proxy.py:690 and
    694-696). Both rows carry upstream_status 0, so ``upstream`` is False for
    them; an answer the provider sent is ``upstream`` True.
    """

    if row.get("kind") != "llm":
        return None
    if row.get("rate_limited_retry") or row.get("upstream_overload_retry"):
        return None
    if row.get("rejected_auth"):
        return 401, False
    if row.get("rejected_stream"):
        return 400, False
    status = row.get("upstream_status")
    if isinstance(status, int) and not isinstance(status, bool) and 400 <= status < 500:
        return status, True
    return None


def _final_embedding_rejection(row: Mapping[str, Any]) -> int | None:
    """A final 4xx on the embedding leg (the reconciler repairs those rows)."""

    if row.get("kind") != "embedding":
        return None
    if row.get("rejected_auth"):
        return 401
    status = row.get("upstream_status")
    if isinstance(status, int) and not isinstance(status, bool) and 400 <= status < 500:
        return status
    return None


_INIT_SQL = (
    "CREATE EXTENSION IF NOT EXISTS vector;\n"
    "CREATE EXTENSION IF NOT EXISTS pg_trgm;\n"
    "CREATE EXTENSION IF NOT EXISTS btree_gin;\n"
)


class HonchoServer:
    """One local Honcho deployment for the whole run."""

    def __init__(
        self,
        resolved: ResolvedHonchoConfig,
        *,
        workdir: str | Path,
        run_token: str,
        rates: Mapping[str, float] | None = None,
        docker_runner: DockerRunner | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        http_timeout_s: float = 30.0,
        limiter: Any | None = None,
        gateway: GatewayProxy | None = None,
        memory_reasoning_effort: str | None = None,
        cache_chain_block_tokens: int | None = None,
        deriver_workers: int = 1,
    ) -> None:
        if memory_reasoning_effort is not None and (
            str(memory_reasoning_effort) not in _THINKING_EFFORTS
        ):
            raise SessionActionError(
                f"honcho server: memory_reasoning_effort "
                f"{memory_reasoning_effort!r} is not a Honcho thinking_effort "
                f"({sorted(_THINKING_EFFORTS)})"
            )
        if isinstance(deriver_workers, bool) or not isinstance(deriver_workers, int) or not (1 <= deriver_workers <= 512):
            raise SessionActionError(
                f"honcho server: deriver_workers must be an integer in 1..512, "
                f"got {deriver_workers!r}"
            )
        self.config = resolved
        self.deriver_workers = deriver_workers
        self._cache_chain_block_tokens = cache_chain_block_tokens
        self.workdir = Path(workdir).expanduser().resolve()
        self.run_token = str(run_token)
        self._rates = dict(rates) if rates else dict(_DEFAULT_RATES)
        self._docker_runner = docker_runner or _subprocess_docker_runner
        self._sleep = sleep_fn
        self._clock = clock
        self._http_timeout_s = float(http_timeout_s)
        self._limiter = limiter
        self._gateway = gateway
        self.memory_reasoning_effort = memory_reasoning_effort
        self.proxy: MeteringProxy | None = None
        # Run-wide telescoping-settle baseline, taken before the
        # embedding preflight writes its ledger row.
        self.proxy_baseline0: dict[str, Any] = {}
        self._started = False
        self.closed = False
        self._families: set[str] = set()
        self._families_lock = threading.Lock()
        self._api_port: int | None = None
        self._env_files: list[Path] = []
        self._containers: list[str] = []
        self._network_created = False
        self.container_starts_ms: list[float] = []
        self.image_digest = resolved.image_digest
        self.api_version: str | None = None
        # Final 4xx answers of the provider legs, read incrementally from
        # the proxy ledger (complete lines only; see _scan_ledger_locked).
        self._ledger_path: Path | None = None
        self._ledger_offset = 0
        self._ledger_lock = threading.Lock()
        self._ledger_llm_rejections: list[tuple[float, int, bool]] = []
        self._ledger_embedding_rejections = 0

    # -- identity / urls ------------------------------------------------------

    @staticmethod
    def _safe_token(run_token: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]", "-", str(run_token))

    def _name(self, role: str) -> str:
        return f"memroi-hon-{role}-{self._safe_token(self.run_token)}"

    @property
    def network_name(self) -> str:
        return self._name("net")

    @property
    def base_url(self) -> str:
        if self._api_port is None:
            raise SessionActionError("honcho server: api container is not started")
        return f"http://127.0.0.1:{self._api_port}"

    def workspace_name(self, scenario_id: str) -> str:
        return honcho_workspace_name(self.run_token, str(scenario_id))

    # -- docker helpers ---------------------------------------------------------

    def _docker(self, argv: Sequence[str]) -> tuple[int, str, str]:
        try:
            return self._docker_runner(list(argv))
        except FileNotFoundError as exc:
            raise SessionActionError(
                "honcho server: docker CLI is not available on PATH"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SessionActionError(
                f"honcho server: docker command timed out: {list(argv)[:3]}"
            ) from exc

    def _write_private_file(self, name: str, text: str, *, track: bool) -> Path:
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.workdir / name
        path.write_text(text, encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        if track:
            self._env_files.append(path)
        return path

    def _run_container(self, name: str, argv_tail: Sequence[str], label: str) -> None:
        exit_code, stdout, stderr = self._docker(
            ["docker", "run", "-d", "--name", name, "--network", self.network_name]
            + list(argv_tail)
        )
        if exit_code != 0:
            raise SessionActionError(
                f"honcho server: docker run ({label}) failed "
                f"(exit={exit_code}): {(stderr or stdout).strip()[:400]}"
            )
        self._containers.append(name)

    def _proxy_kwargs(self) -> dict[str, Any]:
        """``reasoning_effort`` only where the proxy supports it (PR #8)."""

        params = inspect.signature(MeteringProxy.__init__).parameters
        if self.memory_reasoning_effort and "reasoning_effort" in params:
            return {"reasoning_effort": self.memory_reasoning_effort}
        return {}

    def server_env_lines(self, *, route_base: str, client_key: str) -> list[str]:
        """Honcho settings for the API and deriver containers.

        Everything not listed keeps the developer's default; see the
        module docstring and the PR notes for each choice.
        """

        cfg = self.config
        db_host = self._name("db")
        cache_host = self._name("cache")
        lines = [
            f"DB_CONNECTION_URI=postgresql+psycopg://postgres:postgres@{db_host}:5432/postgres",
            f"CACHE_URL=redis://{cache_host}:6379/0?suppress=true",
            "CACHE_ENABLED=true",
            "AUTH_USE_AUTH=false",
            "LOG_LEVEL=INFO",
            f"TZ={cfg.timezone}",
            # LLM egress: OpenAI-compatible transport into the metering proxy.
            f"LLM_OPENAI_API_KEY={client_key}",
            f"LLM_OPENAI_BASE_URL={route_base}",
            # Embeddings: local Nemotron through the proxy at 1536 dims.
            f"EMBEDDING_MODEL_CONFIG__MODEL={cfg.embedding_model}",
            "EMBEDDING_MODEL_CONFIG__TRANSPORT=openai",
            f"EMBEDDING_MODEL_CONFIG__OVERRIDES__BASE_URL={route_base}",
            f"EMBEDDING_MODEL_CONFIG__OVERRIDES__API_KEY={client_key}",
            f"EMBEDDING_VECTOR_DIMENSIONS={int(cfg.embedding_dimensions)}",
            # Dreams: the auto idle timer is pushed past any run; the
            # backend applies the developer's thresholds on the recorded
            # clock and schedules through the developer's endpoint.
            "DREAM_ENABLED=true",
            "DREAM_IDLE_TIMEOUT_MINUTES=1440",
            # Keep 512-token work units; lower age-flush to 120s so sub-512-token
            # stage tails flush without a 30-minute wall-clock stall; worker
            # count scales with parallel families (1 per family).
            f"DERIVER_WORKERS={self.deriver_workers}",
            "DERIVER_REPRESENTATION_BATCH_MAX_AGE_SECONDS=120",
        ]
        for prefix in _LLM_MODULE_PREFIXES:
            lines.append(f"{prefix}__MODEL={cfg.llm_model}")
            lines.append(f"{prefix}__TRANSPORT=openai")
            if self.memory_reasoning_effort:
                lines.append(f"{prefix}__THINKING_EFFORT={self.memory_reasoning_effort}")
        return lines

    # -- lifecycle --------------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        if self.config.llm_request_timeout_s is None:
            raise SessionActionError(
                "honcho server: the proxy hop needs the run provider's timeout_s; "
                "without it no call has a bounded hop timeout"
            )
        cfg = self.config
        llm_key = resolve_secret(cfg.llm_api_key_env, cfg.llm_api_key_token_file, "llm")
        embedding_key = resolve_secret(
            cfg.embedding_api_key_env, cfg.embedding_api_key_token_file, "embedding"
        )
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        ledger_path = self.workdir / f"honcho-proxy-ledger-{self.run_token}.jsonl"
        self._ledger_path = ledger_path
        embedded = self._gateway is not None
        self.proxy = MeteringProxy(
            upstream_llm_base_url=cfg.llm_base_url,
            upstream_embedding_base_url=cfg.embedding_upstream_base_url,
            llm_api_key=llm_key,
            embedding_api_key=embedding_key,
            rates=self._rates,
            ledger_path=ledger_path,
            limiter=self._limiter,
            # The run provider's timeout_s (validate_honcho_config): a call
            # the provider may finish is not cut at the hop.
            request_timeout_s=cfg.llm_request_timeout_s,
            embedded=embedded,
            # Honcho picks encoding_format="float" itself for hosts it
            # does not know to accept base64 (resolve_encoding_format).
            normalize_embedding_encoding_format=False,
            **self._proxy_kwargs(),
            # 429s here come from the benchmark's shared quota, not from
            # what a real user would see: the hop waits and retries.
            retry_rate_limited=True,
            cache_chain=True,
            cache_chain_block_tokens=self._cache_chain_block_tokens,
        )
        self.proxy_baseline0 = self.proxy.snapshot()
        started = self._clock()
        try:
            if embedded:
                assert self._gateway is not None
                self._gateway.register_route("honcho", self.proxy)
            else:
                self.proxy.start()
            route_base = self.proxy.base_url  # container-reachable .../v1
            self._start_containers(route_base)
            self._started = True
            self._wait_healthy()
            self.container_starts_ms.append(
                float((self._clock() - started) * 1000.0)
            )
            # Preflight is part of start(): a version/embedding mismatch
            # must tear down everything raised so far, not leak it.
            self._verify_preflight()
        except BaseException:
            self._teardown_after_failed_start()
            raise

    def _start_containers(self, route_base: str) -> None:
        cfg = self.config
        assert self.proxy is not None
        code, stdout, stderr = self._docker(
            ["docker", "network", "create", self.network_name]
        )
        if code != 0:
            raise SessionActionError(
                f"honcho server: docker network create failed (exit={code}): "
                f"{(stderr or stdout).strip()[:400]}"
            )
        self._network_created = True
        token = self._safe_token(self.run_token)
        self._run_container(
            self._name("db"),
            [
                "-e",
                "POSTGRES_DB=postgres",
                "-e",
                "POSTGRES_USER=postgres",
                "-e",
                "POSTGRES_PASSWORD=postgres",
                "-e",
                "POSTGRES_HOST_AUTH_METHOD=trust",
                cfg.database_image_ref,
                "postgres",
                "-c",
                "max_connections=200",
            ],
            "database",
        )
        self._run_container(self._name("cache"), [cfg.cache_image_ref], "cache")
        self._wait_database()
        # The developer's database/init.sql, run once the server is up.
        code, stdout, stderr = self._docker(
            ["docker", "exec", self._name("db"), "psql", "-v", "ON_ERROR_STOP=1",
             "-h", "127.0.0.1", "-U", "postgres", "-d", "postgres", "-c", _INIT_SQL]
        )
        if code != 0:
            raise SessionActionError(
                f"honcho server: database init.sql failed (exit={code}): "
                f"{(stderr or stdout).strip()[:400]}"
            )
        env_file = self._write_private_file(
            f"honcho-srv-{token}.env",
            "\n".join(
                self.server_env_lines(
                    route_base=route_base, client_key=self.proxy.client_api_key
                )
            )
            + "\n",
            track=True,
        )
        self._api_port = _free_port()
        self._run_container(
            self._name("api"),
            [
                "--add-host=host.docker.internal:host-gateway",
                "-p",
                f"127.0.0.1:{self._api_port}:{cfg.service_port}",
                "--env-file",
                str(env_file),
                "--entrypoint",
                "sh",
                cfg.image_ref,
                "docker/entrypoint.sh",
            ],
            "api",
        )
        self._run_container(
            self._name("deriver"),
            [
                "--add-host=host.docker.internal:host-gateway",
                "--env-file",
                str(env_file),
                "--entrypoint",
                "/app/.venv/bin/python",
                cfg.image_ref,
                "-m",
                "src.deriver",
            ],
            "deriver",
        )

    def _wait_database(self) -> None:
        deadline = self._clock() + float(self.config.limits.startup_timeout_s)
        while True:
            code, _out, _err = self._docker(
                [
                    "docker",
                    "exec",
                    self._name("db"),
                    "pg_isready",
                    # TCP, not the socket: the image's init-time server
                    # listens on the socket only and then restarts.
                    "-h",
                    "127.0.0.1",
                    "-U",
                    "postgres",
                    "-d",
                    "postgres",
                ]
            )
            if code == 0:
                return
            if self._clock() >= deadline:
                raise SessionActionError(
                    "honcho server: database did not become ready within "
                    f"{self.config.limits.startup_timeout_s}s"
                )
            self._sleep(1.0)

    def start_family(self, scenario_id: str) -> str:
        """Register a family and return its workspace name.

        The workspace itself is created by the plugin's hooks
        (``getOrCreate`` in the SDK); this module never creates it.
        """

        if not self._started:
            self.start()
        scenario_id = str(scenario_id)
        with self._families_lock:
            self._families.add(scenario_id)
        return self.workspace_name(scenario_id)

    @property
    def families(self) -> list[str]:
        with self._families_lock:
            return sorted(self._families)

    def _teardown_containers(self) -> None:
        for name in reversed(self._containers):
            try:
                self._docker(["docker", "rm", "-f", "-v", name])
            except SessionActionError:
                pass
        self._containers.clear()
        if self._network_created:
            try:
                self._docker(["docker", "network", "rm", self.network_name])
            except SessionActionError:
                pass
            self._network_created = False

    def _teardown_after_failed_start(self) -> None:
        """Undo a failed start(): containers, network, proxy, env files.

        ``closed`` stays False so a later ``start()`` retries from
        scratch (including a fresh preflight) instead of being a no-op.
        """

        self._started = False
        try:
            self._teardown_containers()
        finally:
            self._api_port = None
            for path in self._env_files:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._env_files.clear()
            if self.proxy is not None:
                try:
                    if not self.proxy.embedded:
                        self.proxy.stop()
                finally:
                    self.proxy = None

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._teardown_containers()
        finally:
            self._started = False
            self._api_port = None
            for path in self._env_files:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._env_files.clear()
            if self.proxy is not None:
                if not self.proxy.embedded:
                    self.proxy.stop()
                self.proxy = None

    # -- observational calls -----------------------------------------------------

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body_obj: Any = None,
        timeout: float | None = None,
    ) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body_obj).encode("utf-8") if body_obj is not None else None
        request = urllib.request.Request(url, data=data, method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        eff_timeout = self._http_timeout_s if timeout is None else float(timeout)
        try:
            with urllib.request.urlopen(request, timeout=eff_timeout) as response:
                raw = response.read()
                return int(response.status), json.loads(raw or b"null")
        except urllib.error.HTTPError as exc:
            raw = exc.read() if exc.fp is not None else b""
            try:
                return int(exc.code), json.loads(raw or b"null")
            except (ValueError, UnicodeDecodeError):
                return int(exc.code), None

    def health(self) -> bool:
        if self._api_port is None:
            return False
        try:
            status, body = self._request_json("GET", "/health")
        except Exception:
            return False
        return status == 200 and isinstance(body, Mapping) and body.get("status") == "ok"

    def version(self) -> str:
        try:
            status, body = self._request_json("GET", "/openapi.json")
        except Exception:
            return ""
        if status != 200 or not isinstance(body, Mapping):
            return ""
        info = body.get("info")
        return str(info.get("version") or "") if isinstance(info, Mapping) else ""

    def queue_status(self, workspace: str) -> dict[str, Any] | None:
        """Deriver queue status of one workspace (None when unreadable)."""

        if self._api_port is None:
            return None
        path = f"/v3/workspaces/{urllib.parse.quote(str(workspace), safe='')}/queue/status"
        try:
            status, body = self._request_json("GET", path)
        except Exception:
            return None
        if status == 404:
            # Fail closed: by the time the barrier polls, the workspace
            # exists (the seed recall created it), so a 404 means a
            # broken route/API shape, not an empty queue. Returning
            # zeros here would fake a drained queue; None makes the
            # barrier wait and then fail loudly at its deadline.
            return None
        if status != 200 or not isinstance(body, Mapping):
            return None
        return dict(body)

    def explicit_conclusion_count(
        self, workspace: str, observer: str, observed: str
    ) -> int | None:
        """Explicit conclusions of one collection (the dream threshold count)."""

        return self._conclusion_total(
            workspace,
            {
                "observer_id": str(observer),
                "observed_id": str(observed),
                "level": "explicit",
            },
        )

    def explicit_conclusion_total(self, workspace: str) -> int | None:
        """Explicit conclusions of the whole workspace (the family check)."""

        return self._conclusion_total(workspace, {"level": "explicit"})

    def _conclusion_total(self, workspace: str, filters: Mapping[str, Any]) -> int | None:
        if self._api_port is None:
            return None
        path = (
            f"/v3/workspaces/{urllib.parse.quote(str(workspace), safe='')}"
            "/conclusions/list?page=1&size=1"
        )
        try:
            status, body = self._request_json(
                "POST", path, body_obj={"filters": dict(filters)}
            )
        except Exception:
            return None
        if status != 200 or not isinstance(body, Mapping):
            return None
        total = body.get("total")
        return int(total) if isinstance(total, int) and not isinstance(total, bool) else None

    def schedule_dream(
        self, workspace: str, observer: str, observed: str, session_name: str
    ) -> bool:
        """The developer's manual dream endpoint (omni dream, 204 on success)."""

        if self._api_port is None:
            return False
        path = f"/v3/workspaces/{urllib.parse.quote(str(workspace), safe='')}/schedule_dream"
        body_obj = {
            "observer": str(observer),
            "observed": str(observed),
            "dream_type": "omni",
            "session_id": str(session_name),
        }
        status, _body = self._request_json("POST", path, body_obj=body_obj)
        return status in (200, 202, 204)

    def _peer_post(
        self,
        workspace: str,
        peer: str,
        action: str,
        body_obj: Mapping[str, Any],
        *,
        timeout: float | None = None,
    ) -> Any:
        if self._api_port is None:
            raise RuntimeError("honcho server is not started")
        ws_quoted = urllib.parse.quote(str(workspace), safe="")
        peer_quoted = urllib.parse.quote(str(peer), safe="")
        path = f"/v3/workspaces/{ws_quoted}/peers/{peer_quoted}/{action}"
        status, body = self._request_json(
            "POST", path, body_obj=dict(body_obj), timeout=timeout
        )
        if status < 200 or status >= 300:
            raise RuntimeError(f"honcho {action} HTTP {status}: {body!r:.200}")
        return body

    def peer_search(
        self, workspace: str, peer: str, query: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Semantic search over a peer's stored messages (POST .../search)."""

        body = self._peer_post(
            workspace, peer, "search", {"query": str(query), "limit": int(limit)}
        )
        if not isinstance(body, list):
            return []
        return [dict(item) for item in body if isinstance(item, Mapping)]

    def workspace_search(
        self, workspace: str, query: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Semantic search over every message in the workspace.

        Local Honcho v3.8.0 contract (``routers/workspaces.py``
        ``search_workspace``): ``WorkspaceMessageSearchOptions`` body
        ``{query, limit}`` (``scope``/``filters`` default unset, so the
        search spans all peers) and a bare ``list[Message]`` response.
        """

        if self._api_port is None:
            raise RuntimeError("honcho server is not started")
        ws_quoted = urllib.parse.quote(str(workspace), safe="")
        path = f"/v3/workspaces/{ws_quoted}/search"
        status, body = self._request_json(
            "POST", path, body_obj={"query": str(query), "limit": int(limit)}
        )
        if status < 200 or status >= 300:
            raise RuntimeError(f"honcho search HTTP {status}: {body!r:.200}")
        if not isinstance(body, list):
            return []
        return [dict(item) for item in body if isinstance(item, Mapping)]

    def session_search(
        self, workspace: str, session_id: str, query: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Semantic search over one session's messages (POST .../search)."""

        if self._api_port is None:
            raise RuntimeError("honcho server is not started")
        ws_quoted = urllib.parse.quote(str(workspace), safe="")
        session_quoted = urllib.parse.quote(str(session_id), safe="")
        path = f"/v3/workspaces/{ws_quoted}/sessions/{session_quoted}/search"
        status, body = self._request_json(
            "POST", path, body_obj={"query": str(query), "limit": int(limit)}
        )
        if status < 200 or status >= 300:
            raise RuntimeError(f"honcho search HTTP {status}: {body!r:.200}")
        if not isinstance(body, list):
            return []
        return [dict(item) for item in body if isinstance(item, Mapping)]

    def peer_representation(
        self, workspace: str, peer: str, search_query: str, *, search_top_k: int = 10
    ) -> str:
        """Query-conditioned peer representation (POST .../representation)."""

        body = self._peer_post(
            workspace,
            peer,
            "representation",
            {"search_query": str(search_query), "search_top_k": int(search_top_k)},
        )
        if isinstance(body, Mapping):
            rep = body.get("representation")
            return str(rep) if rep is not None else ""
        return str(body or "")

    def peer_context(
        self,
        workspace: str,
        peer_id: str,
        *,
        target_peer_id: str | None = None,
        search_query: str | None = None,
        max_conclusions: int | None = None,
    ) -> dict[str, Any]:
        """Representation + peer card for a peer (GET .../peers/{id}/context).

        Local v3.8.0 contract (``routers/peers.py`` ``get_peer_context``):
        the target query parameter is named ``target`` (not
        ``target_peer_id``); ``search_query``/``max_conclusions`` are
        optional. The response is ``PeerContext``
        ``{peer_id, target_id, representation, peer_card}`` with
        ``peer_card`` a ``list[str] | None``.
        """

        if self._api_port is None:
            raise RuntimeError("honcho server is not started")
        ws_quoted = urllib.parse.quote(str(workspace), safe="")
        peer_quoted = urllib.parse.quote(str(peer_id), safe="")
        params: dict[str, Any] = {}
        if target_peer_id is not None:
            params["target"] = str(target_peer_id)
        if search_query is not None:
            params["search_query"] = str(search_query)
        if max_conclusions is not None:
            params["max_conclusions"] = int(max_conclusions)
        query_string = urllib.parse.urlencode(params)
        path = f"/v3/workspaces/{ws_quoted}/peers/{peer_quoted}/context"
        if query_string:
            path = f"{path}?{query_string}"
        status, body = self._request_json("GET", path)
        if status < 200 or status >= 300:
            raise RuntimeError(f"honcho context HTTP {status}: {body!r:.200}")
        if not isinstance(body, Mapping):
            raise RuntimeError(f"honcho context malformed response: {body!r:.200}")
        raw_card = body.get("peer_card")
        if isinstance(raw_card, list):
            peer_card = [str(item) for item in raw_card]
        elif isinstance(raw_card, str):
            peer_card = raw_card.splitlines()
        else:
            peer_card = []
        representation = body.get("representation")
        target_id = body.get("target_id")
        peer_out = body.get("peer_id")
        return {
            "peer_id": str(peer_out) if peer_out is not None else str(peer_id),
            "target_id": (
                str(target_id)
                if target_id is not None
                else str(target_peer_id or peer_id)
            ),
            "representation": str(representation) if representation is not None else "",
            "peer_card": peer_card,
        }

    def peer_chat(
        self,
        workspace: str,
        peer: str,
        query: str,
        *,
        reasoning_level: str | None = None,
        target_peer_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Natural-language dialectic question against Honcho (POST .../chat).

        Local v3.8.0 ``DialecticOptions`` names the observed-peer field
        ``target`` (not ``target_peer_id``) and accepts ``session_id``.
        """

        payload: dict[str, Any] = {"query": str(query), "stream": False}
        if reasoning_level:
            payload["reasoning_level"] = str(reasoning_level)
        if target_peer_id is not None:
            payload["target"] = str(target_peer_id)
        if session_id is not None:
            payload["session_id"] = str(session_id)
        body = self._peer_post(
            workspace,
            peer,
            "chat",
            payload,
            timeout=max(self._http_timeout_s, 180.0),
        )
        if isinstance(body, Mapping):
            content = body.get("content")
            return str(content) if content is not None else ""
        return str(body or "")

    def workspace_db_counts(self, workspace: str) -> dict[str, int]:
        """Counts only the server's own Postgres can show (one SELECT).

        ``failed_items``: queue items of the workspace processed with an error
        (the cleanup keeps those for the retention window), of any task type
        (representation, summary, dream and the rest).
        ``messages``: stored, not deleted. ``dreams_manual`` and ``dreams_auto``:
        ``dream_runs`` rows by trigger reason (manual is the ``schedule_dream``
        trigger; the other rows are the product's own). ``dreams_failed``,
        ``dreams_interrupted`` and ``dreams_unfinished``: ``dream_runs`` rows of
        any trigger with status ``failed`` (crud/dream_history.py:131),
        ``interrupted`` (set only by the 24-hour sweep, crud/dream_history.py:
        589-595) or ``running`` (still open). ``embeddings_pending_due``: the
        workspace's pending, backoff-eligible rows of ``documents`` (not deleted)
        and ``message_embeddings``, the two stores the dreamer's searches read
        (reconciler/sync_vectors.py:43-54), counted live and summed.
        ``embedding_sync_failed``: the same two stores' rows with sync_state
        ``failed``, the vendor having given up after MAX_SYNC_ATTEMPTS
        (reconciler/sync_vectors.py:40, :222, :245).
        """

        name = str(workspace)
        if not _WORKSPACE_RE.fullmatch(name):
            raise SessionActionError(f"honcho server: unsafe workspace name {name!r}")
        literal = f"'{name}'"
        # The backoff window is the reconciler's SYNC_BACKOFF (10 minutes).
        backoff = "(last_sync_at IS NULL OR last_sync_at < now() - interval '10 minutes')"
        sql = (
            "SELECT"
            f" (SELECT count(*) FROM queue WHERE workspace_name = {literal}"
            " AND processed AND error IS NOT NULL),"
            f" (SELECT count(*) FROM messages WHERE workspace_name = {literal}"
            " AND deleted_at IS NULL),"
            f" (SELECT count(*) FROM dream_runs WHERE workspace_name = {literal}"
            " AND trigger_reason = 'manual'),"
            f" (SELECT count(*) FROM dream_runs WHERE workspace_name = {literal}"
            " AND trigger_reason IS DISTINCT FROM 'manual'),"
            f" (SELECT count(*) FROM dream_runs WHERE workspace_name = {literal}"
            " AND status = 'failed'),"
            f" (SELECT count(*) FROM dream_runs WHERE workspace_name = {literal}"
            " AND status = 'interrupted'),"
            f" (SELECT count(*) FROM dream_runs WHERE workspace_name = {literal}"
            " AND status = 'running'),"
            " ((SELECT count(*) FILTER (WHERE sync_state = 'pending'"
            f" AND {backoff})"
            f" FROM message_embeddings WHERE workspace_name = {literal})"
            " + (SELECT count(*) FILTER (WHERE sync_state = 'pending'"
            " AND deleted_at IS NULL"
            f" AND {backoff})"
            f" FROM documents WHERE workspace_name = {literal})),"
            " ((SELECT count(*) FILTER (WHERE sync_state = 'failed')"
            f" FROM message_embeddings WHERE workspace_name = {literal})"
            " + (SELECT count(*) FILTER (WHERE sync_state = 'failed'"
            " AND deleted_at IS NULL)"
            f" FROM documents WHERE workspace_name = {literal}))"
        )
        code, stdout, stderr = self._docker(
            [
                "docker",
                "exec",
                self._name("db"),
                "psql",
                "-h",
                "127.0.0.1",
                "-U",
                "postgres",
                "-d",
                "postgres",
                "-X",
                "-q",
                "-t",
                "-A",
                "-F",
                ",",
                "-c",
                sql,
            ]
        )
        if code != 0:
            raise SessionActionError(
                f"honcho server: workspace count query failed (exit={code}): "
                f"{(stderr or stdout).strip()[:400]}"
            )
        fields = stdout.strip().split(",")
        if len(fields) != 9 or not all(field.isdigit() for field in fields):
            raise SessionActionError(
                f"honcho server: unreadable workspace counts {stdout.strip()[:200]!r}"
            )
        (
            failed,
            messages,
            manual,
            auto,
            dreams_failed,
            interrupted,
            unfinished,
            due,
            sync_failed,
        ) = (int(field) for field in fields)
        return {
            "failed_items": failed,
            "messages": messages,
            "dreams_manual": manual,
            "dreams_auto": auto,
            "dreams_failed": dreams_failed,
            "dreams_interrupted": interrupted,
            "dreams_unfinished": unfinished,
            "embeddings_pending_due": due,
            "embedding_sync_failed": sync_failed,
        }

    # -- provider-leg answers (proxy ledger) ---------------------------------------

    def _scan_ledger_locked(self) -> None:
        """Parse the ledger rows appended since the last scan (complete lines only)."""

        if self._ledger_path is None:
            return
        try:
            with self._ledger_path.open("rb") as handle:
                handle.seek(self._ledger_offset)
                data = handle.read()
        except FileNotFoundError:
            return
        cut = data.rfind(b"\n")
        if cut < 0:
            return
        llm: list[tuple[float, int, bool]] = []
        embedding = 0
        for raw in data[: cut + 1].splitlines():
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError as exc:
                # Nothing of this chunk is kept: the offset stays, so a
                # later scan fails the same way instead of skipping rows.
                raise SessionActionError(
                    "honcho server: the proxy ledger holds an unreadable row"
                ) from exc
            if not isinstance(row, Mapping):
                continue
            rejection = _final_llm_rejection(row)
            if rejection is not None:
                status, upstream = rejection
                llm.append((float(row.get("ts") or 0.0), status, upstream))
            elif _final_embedding_rejection(row) is not None:
                embedding += 1
        self._ledger_offset += cut + 1
        self._ledger_llm_rejections.extend(llm)
        self._ledger_embedding_rejections += embedding

    def llm_rejections_between(
        self, start: float, end: float
    ) -> list[tuple[float, int, bool]]:
        """Final LLM 4xx answers stamped by the ledger inside ``[start, end]``.

        Each is ``(ts, status, upstream)``, the route's own refusals included
        (see ``_final_llm_rejection``); ``upstream`` is False for those. The
        backend counts a 400 as silent only when ``upstream`` is True.
        Wall-clock seconds, the same clock as the ledger's ``ts``.
        """

        with self._ledger_lock:
            self._scan_ledger_locked()
            return [
                (stamp, status, upstream)
                for stamp, status, upstream in self._ledger_llm_rejections
                if start <= stamp <= end
            ]

    def llm_rejections_total(self) -> int:
        with self._ledger_lock:
            self._scan_ledger_locked()
            return len(self._ledger_llm_rejections)

    def embedding_rejections_total(self) -> int:
        with self._ledger_lock:
            self._scan_ledger_locked()
            return int(self._ledger_embedding_rejections)

    # -- preflight ------------------------------------------------------------------

    def _wait_healthy(self) -> None:
        deadline = self._clock() + float(self.config.limits.startup_timeout_s)
        while True:
            if self.health():
                return
            if self._clock() >= deadline:
                raise SessionActionError(
                    "honcho server: api did not become healthy within "
                    f"{self.config.limits.startup_timeout_s}s"
                )
            self._sleep(1.0)

    def _verify_preflight(self) -> None:
        assert self.proxy is not None
        api_version = self.version()
        expected = self.config.server_version
        if api_version != expected:
            raise SessionActionError(
                f"honcho server: api version {api_version!r} does not match the "
                f"pinned image {self.config.image_tag!r}; refusing live run"
            )
        self.api_version = api_version
        # Embedding preflight through the metering route: the local
        # upstream must answer vectors of the configured size when asked
        # with ``dimensions`` (Honcho sends it because the vector size is
        # set explicitly).
        payload = {
            "model": self.config.embedding_model,
            "input": ["honcho preflight"],
            "encoding_format": "float",
            "dimensions": int(self.config.embedding_dimensions),
        }
        request = urllib.request.Request(
            f"{self.proxy.host_base_url}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.proxy.client_api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._http_timeout_s) as response:
                reply = json.loads(response.read() or b"{}")
        except Exception as exc:
            raise SessionActionError(
                f"honcho server: embedding preflight failed: {type(exc).__name__}: {exc}"
            ) from exc
        data = reply.get("data") if isinstance(reply, Mapping) else None
        first = data[0] if isinstance(data, list) and data else None
        embedding = first.get("embedding") if isinstance(first, Mapping) else None
        dims = len(embedding) if isinstance(embedding, list) else None
        if dims != int(self.config.embedding_dimensions):
            raise SessionActionError(
                f"honcho server: embedding preflight dims {dims!r} != template "
                f"{self.config.embedding_dimensions}; the upstream must honor "
                f"'dimensions' (Honcho's pgvector store caps at 2000); refusing live run"
            )
