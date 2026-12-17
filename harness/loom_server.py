"""Local Loom server lifecycle for the ``loom`` arm.

One ClickHouse Loom stack (Loom server + ClickHouse + loom-extractor,
all pinned by tag+digest in ``configs/loom.json``) serves every
family; isolation is per-family namespaces
(``memroi-loom-{run_token}-{scenario_id}``), which the plugin resolves
from the synthesized per-family config in the backend. This module
makes only observational calls (health, extraction status, workers
status) plus token minting (``docker exec loom mint-token`` — the
vendor's operator path): memory delivery and recall happen inside the
pinned plugin hook entrypoints and the readonly MCP connection (see
``harness/loom_backend.py``) — this module never calls memory
write/read APIs.

All provider egress (LLM extraction and embeddings) goes through the
run's single ``GatewayProxy`` on the ``loom`` route (or an owned
``MeteringProxy`` listener in autonomous use): the containers receive
the route URL and present the proxy's dummy key as a workload bearer
(``LOOM_INFERENCE_WORKLOAD_TOKEN_MODE=bearer``); real upstream
credentials never leave the host process. Per-run generated secrets
(JWT signing key, extractor token, ClickHouse password, minted Loom
tokens) live only in 0600 env files / host memory and are deleted at
``close()``.

Phase-0 facts (report in ``.opencode/analysis/``): the vendor compose
defaults ClickHouse to ``latest``, which currently breaks loom 1.4.2
boot migrations; the shipped pin is the vendor's own
``clickhouse/clickhouse-server:26.9.18.11`` (helm values in the same
checkout). The server refuses a non-loopback bind without a public URL
(``LOOM_BIND_HOST=127.0.0.1`` is part of the env), and auth is real
JWT: a writer token (org-wide, for hooks/barrier), a platform-admin
token (workers.status) and one viewer token per family (probe MCP
connection, namespace bound by the token) are minted at start.
"""

from __future__ import annotations

import json
import os
import re
import secrets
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

from harness.loom_backend import (
    LOOM_ORG,
    LoomStatusError,
    ResolvedLoomConfig,
    _mcp_url_for,
    loom_namespace,
    parse_loom_version,
    resolve_secret,
    sha256_file,
)
from harness.metering_proxy import GatewayProxy, MeteringProxy
from harness.session_action_baselines import SessionActionError, reasoning_style

DockerRunner = Callable[[Sequence[str]], tuple[int, str, str]]

_DEFAULT_RATES: dict[str, float] = {
    "input": 0.07,
    "cached_input": 0.002,
    "output": 0.35,
}

# Finite upstream timeout for the loom metering proxy (extraction calls
# are long-tailed; 180s bounds a hung upstream instead of stalling a
# stage barrier — same bound as the hindsight route).
LOOM_PROXY_REQUEST_TIMEOUT_S = 180.0

_CH_CONFIG_FILES = (
    "lemmatizers.xml",
    "keeper.xml",
    "access_control.xml",
    "system_logs.xml",
)
_CH_USER_CONFIG_FILES = ("nlp_user_settings.xml",)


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


class LoomServer:
    """One local Loom stack (ClickHouse + Loom + extractor) per run."""

    def __init__(
        self,
        resolved: ResolvedLoomConfig,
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
    ) -> None:
        self.config = resolved
        self._memory_reasoning_effort = memory_reasoning_effort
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
        self.proxy: MeteringProxy | None = None
        # Run-wide telescoping-settle baseline (loom_backend): snapshot
        # taken right after proxy creation, BEFORE the containers (and
        # their startup LLM/embedding probes) write to the same ledger.
        self.proxy_baseline0: dict[str, Any] = {}
        self._started = False
        self.closed = False
        self._cleanup_done = False
        self._families: set[str] = set()
        self._families_lock = threading.Lock()
        self._api_port: int | None = None
        self._env_files: list[Path] = []
        self._extra_files: list[Path] = []
        self.container_starts_ms: list[float] = []
        self.image_digest = resolved.image_digest
        self.extractor_image_digest = resolved.extractor_image_digest
        self.clickhouse_image_digest = resolved.clickhouse_image_digest
        self.api_version: str | None = None
        self.writer_token: str | None = None
        self.admin_token: str | None = None
        self._viewer_tokens: dict[str, str] = {}
        self._startup_error_log_tail = ""

    # -- identity / urls ------------------------------------------------------

    @staticmethod
    def _safe_token(run_token: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]", "-", str(run_token))

    @property
    def _network(self) -> str:
        return f"memroi-loom-{self._safe_token(self.run_token)}"

    @property
    def _ext_network(self) -> str:
        return f"memroi-loom-ext-{self._safe_token(self.run_token)}"

    @property
    def _ch_name(self) -> str:
        return f"memroi-loom-ch-{self._safe_token(self.run_token)}"

    @property
    def _server_name(self) -> str:
        return f"memroi-loom-srv-{self._safe_token(self.run_token)}"

    @property
    def _extractor_name(self) -> str:
        return f"memroi-loom-ext-{self._safe_token(self.run_token)}"

    @property
    def base_url(self) -> str:
        if self._api_port is None:
            raise SessionActionError("loom server: container is not started")
        return f"http://127.0.0.1:{self._api_port}"

    def mcp_url(self) -> str:
        return _mcp_url_for(self.base_url, self.config)

    def namespace_for(self, scenario_id: str) -> str:
        return loom_namespace(self.run_token, str(scenario_id))

    # -- docker helpers ---------------------------------------------------------

    def _docker(self, argv: Sequence[str]) -> tuple[int, str, str]:
        try:
            return self._docker_runner(list(argv))
        except FileNotFoundError as exc:
            raise SessionActionError(
                "loom server: docker CLI is not available on PATH"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SessionActionError(
                f"loom server: docker command timed out: {argv[:3]}"
            ) from exc

    def _remove_container(self, name: str) -> None:
        self._docker(["docker", "rm", "-f", name])

    def _write_env_file(self, name: str, lines: Sequence[str]) -> Path:
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.workdir / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        self._env_files.append(path)
        return path

    def _write_private_file(self, name: str, text: str) -> Path:
        # Files bind-mounted into containers (ClickHouse config, the
        # gateway bearer token) must be readable by the container user
        # (phase-A smoke: a 0600 host-owned named_collections.xml made
        # ClickHouse refuse its config). 0644 inside the 0700 workdir
        # keeps host-side access gated; the bearer file only ever holds
        # the per-run dummy proxy key, never an upstream credential.
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.workdir / name
        path.write_text(text, encoding="utf-8")
        try:
            os.chmod(path, 0o644)
        except OSError:
            pass
        self._extra_files.append(path)
        return path

    def _logs_tail(self, name: str) -> str:
        try:
            code, stdout, stderr = self._docker(["docker", "logs", name])
        except SessionActionError:
            return ""
        text = (stdout or "") + (stderr or "")
        return text[-2000:] if code == 0 else ""

    # -- lifecycle ----------------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        cfg = self.config
        llm_key = resolve_secret(cfg.llm_api_key_env, cfg.llm_api_key_token_file, "llm")
        embedding_key = resolve_secret(
            cfg.embedding_api_key_env,
            cfg.embedding_api_key_token_file,
            "embedding",
        )
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        ledger_path = self.workdir / f"loom-proxy-ledger-{self.run_token}.jsonl"
        embedded = self._gateway is not None
        self.proxy = MeteringProxy(
            upstream_llm_base_url=cfg.llm_base_url,
            upstream_embedding_base_url=cfg.embedding_upstream_base_url,
            llm_api_key=llm_key,
            embedding_api_key=embedding_key,
            rates=self._rates,
            ledger_path=ledger_path,
            limiter=self._limiter,
            request_timeout_s=LOOM_PROXY_REQUEST_TIMEOUT_S,
            embedded=embedded,
            # No route normalization: phase-0 G2 measured the compatible
            # embedding client sends float itself and the local LLM
            # client never streams.
            retry_rate_limited=True,
            cache_chain=True,
            cache_chain_block_tokens=self._cache_chain_block_tokens,
            reasoning_effort=self._memory_reasoning_effort,
            reasoning_style=reasoning_style(cfg.llm_base_url),
        )
        self.proxy_baseline0 = self.proxy.snapshot()
        if embedded:
            assert self._gateway is not None
            self._gateway.register_route("loom", self.proxy)
        else:
            self.proxy.start()
        assert self.proxy is not None
        route_base = self.proxy.base_url  # container-reachable .../loom/v1

        # ClickHouse config mounts come from the plugin checkout (vendor
        # compose semantics) and are sha256-pinned in the template
        # (review finding, phase A): a tampered or drifted checkout file
        # fails the start before any container. named_collections.xml is
        # always synthesized from the pinned template (the checkout's
        # bootstrapped copy, if any, is ignored for determinism).
        repo_root = cfg.plugin_repo_root
        ch_cfg = repo_root / "deploy" / "clickhouse-config"
        lemma_dir = repo_root / "deploy" / "lemmagen3"
        for rel, expected in sorted(cfg.clickhouse_config_sha256.items()):
            path = repo_root / rel
            if not path.is_file():
                raise SessionActionError(
                    f"loom server: pinned ClickHouse config missing: {path} "
                    "(check out ClickHouse/loom at the pinned revision; "
                    "LOOM_PLUGIN_ROOT must point at its "
                    "integrations/codex-plugin directory)"
                )
            actual = sha256_file(path)
            if actual != expected:
                raise SessionActionError(
                    f"loom server: ClickHouse config {rel} sha256 {actual} "
                    f"does not match the pin {expected}"
                )
        template = ch_cfg / "named_collections.xml.template"
        named_mount = self._write_private_file(
            f"named_collections-{self.run_token}.xml",
            template.read_text(encoding="utf-8"),
        )
        inference_token_path = self._write_private_file(
            f"inference-token-{self.run_token}.txt", self.proxy.client_api_key + "\n"
        )

        ch_password = secrets.token_urlsafe(24)
        extractor_token = secrets.token_urlsafe(32)
        jwt_secret = secrets.token_urlsafe(48)
        ch_env = self._write_env_file(
            f"ch-{self.run_token}.env",
            [
                "CLICKHOUSE_DB=loom",
                "CLICKHOUSE_USER=loom",
                f"CLICKHOUSE_PASSWORD={ch_password}",
                "CLICKHOUSE_DEFAULT_ACCESS_MANAGEMENT=1",
            ],
        )

        started = self._clock()
        for network_argv in (
            ["docker", "network", "create", self._network],
            ["docker", "network", "create", "--internal", self._ext_network],
        ):
            exit_code, _out, _err = self._docker(network_argv)
            # Existing network from a previous start is fine (tests).
            _ = exit_code

        mounts: list[str] = [
            "-v",
            f"{lemma_dir}:/var/lib/clickhouse/lemmagen3:ro",
        ]
        for name in _CH_CONFIG_FILES:
            mounts += [
                "-v",
                f"{ch_cfg / name}:/etc/clickhouse-server/config.d/{name}:ro",
            ]
        for name in _CH_USER_CONFIG_FILES:
            mounts += [
                "-v",
                f"{ch_cfg / name}:/etc/clickhouse-server/users.d/{name}:ro",
            ]
        mounts += [
            "-v",
            f"{named_mount}:/etc/clickhouse-server/config.d/named_collections.xml:ro",
        ]
        exit_code, stdout, stderr = self._docker(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self._ch_name,
                "--network",
                self._network,
                "--env-file",
                str(ch_env),
                "--ulimit",
                "nofile=262144:262144",
                *mounts,
                cfg.clickhouse_image_ref,
            ]
        )
        if exit_code != 0:
            self._startup_error_log_tail = self._logs_tail(self._ch_name)
            raise SessionActionError(
                "loom server: clickhouse docker run failed "
                f"(exit={exit_code}): {(stderr or stdout).strip()[:400]}"
            )
        self._wait_ch_ready()

        srv_env = self._write_env_file(
            f"srv-{self.run_token}.env",
            [
                "LOOM_DEPLOYMENT=1",
                "LOOM_INSTANCE_LABEL=deploy:standalone",
                "LOOM_BIND_HOST=127.0.0.1",
                f"LOOM_CH_HOST={self._ch_name}",
                "LOOM_CH_PORT=8123",
                "LOOM_CH_USER=loom",
                f"LOOM_CH_PASSWORD={ch_password}",
                f"LOOM_DOCUMENT_EXTRACTOR_TOKEN={extractor_token}",
                f"LOOM_DOCUMENT_EXTRACTOR_URL=http://{self._extractor_name}:8790",
                f"LOOM_JWT_SECRET={jwt_secret}",
                "LOOM_AUTH_REQUIRED=true",
                "LOOM_LLM_PROVIDER=local",
                f"LOOM_LOCAL_LLM_BASE_URL={route_base}",
                # The gateway-required validator checks both hosted roots
                # even with the local provider selected (phase-A smoke:
                # boot refused on the default api.openai.com root).
                f"LOOM_OPENAI_BASE_URL={route_base}",
                f"LOOM_ANTHROPIC_BASE_URL={route_base}",
                f"LOOM_LLM_MODEL={cfg.llm_model}",
                # Explicit run model, not "": the resolver's client
                # (get_llm_client_without_fallback) does not implement the
                # catalogued "" = llm_model semantics and sent model=""
                # (400s in the prelim full run; diagnosis in
                # .opencode/analysis/loom-empty-model-diagnosis-2026-12-17.md).
                f"LOOM_CONFLICT_RESOLVER_MODEL={cfg.llm_model}",
                "LOOM_SESSION_BRIEF_LLM_MODEL=",
                "LOOM_RETRIEVAL_JUDGE_MODEL=",
                "LOOM_CODE_BISECT_LLM_RERANK_MODEL=",
                "LOOM_TRACKER_DUPCHECK_RERANK_MODEL=",
                f"LOOM_MEMORY_EXTRACT_VERIFY_MODELS={cfg.llm_model}",
                "LOOM_INFERENCE_WORKLOAD_TOKEN_MODE=bearer",
                "LOOM_INFERENCE_WORKLOAD_TOKEN_FILE=/run/loom/inference-token",
                "LOOM_INFERENCE_GATEWAY_REQUIRED=true",
                "LOOM_INFERENCE_GATEWAY_HOSTS=host.docker.internal",
                "LOOM_EMBEDDING_PROVIDER=compatible",
                f"LOOM_EMBEDDING_BASE_URL={route_base}",
                f"LOOM_EMBEDDING_MODEL={cfg.embedding_model}",
                f"LOOM_EMBEDDING_DIM={int(cfg.embedding_dimensions)}",
                "LOOM_EMBEDDING_SEND_DIMENSIONS=false",
                "LOOM_CODE_INTEL_ENABLED=false",
                "LOOM_ADOPTION_TELEMETRY_ENABLED=false",
                "LOOM_ASSISTANT_ENABLED=false",
                "LOOM_WEB_WORKERS=2",
                f"TZ={cfg.timezone}",
            ],
        )
        self._api_port = _free_port()
        exit_code, stdout, stderr = self._docker(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self._server_name,
                "--network",
                self._network,
                "--add-host=host.docker.internal:host-gateway",
                "-p",
                f"127.0.0.1:{self._api_port}:7777",
                "--env-file",
                str(srv_env),
                "--stop-timeout",
                "75",
                "--ulimit",
                "nofile=65536:65536",
                "--tmpfs",
                "/run/loom:uid=999,gid=999,mode=0700",
                "-v",
                f"{inference_token_path}:/run/loom/inference-token:ro",
                cfg.image_ref,
            ]
        )
        if exit_code != 0:
            self._startup_error_log_tail = self._logs_tail(self._server_name)
            self._remove_container(self._ch_name)
            self._api_port = None
            raise SessionActionError(
                "loom server: loom docker run failed "
                f"(exit={exit_code}): {(stderr or stdout).strip()[:400]}"
            )
        self._docker(
            ["docker", "network", "connect", self._ext_network, self._server_name]
        )
        self._started = True
        self._wait_healthy()
        exit_code, stdout, stderr = self._docker(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self._extractor_name,
                "--network",
                self._ext_network,
                "--read-only",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges:true",
                "--memory",
                "1536m",
                "--cpus",
                "1",
                "--pids-limit",
                "64",
                "-e",
                f"LOOM_EXTRACTOR_TOKEN={extractor_token}",
                cfg.extractor_image_ref,
            ]
        )
        if exit_code != 0:
            self._startup_error_log_tail = self._logs_tail(self._extractor_name)
            raise SessionActionError(
                "loom server: extractor docker run failed "
                f"(exit={exit_code}): {(stderr or stdout).strip()[:400]}"
            )
        self.container_starts_ms.append(float((self._clock() - started) * 1000.0))
        self._mint_run_tokens()
        self._verify_preflight()

    def _wait_ch_ready(self) -> None:
        deadline = self._clock() + float(self.config.limits.startup_timeout_s)
        while True:
            exit_code, _out, _err = self._docker(
                ["docker", "exec", self._ch_name, "clickhouse-client", "-q", "SELECT 1"]
            )
            if exit_code == 0:
                return
            if self._clock() >= deadline:
                self._startup_error_log_tail = self._logs_tail(self._ch_name)
                self._remove_container(self._ch_name)
                raise SessionActionError(
                    "loom server: clickhouse did not become ready within "
                    f"{self.config.limits.startup_timeout_s}s"
                )
            self._sleep(0.5)

    def _wait_healthy(self) -> None:
        deadline = self._clock() + float(self.config.limits.startup_timeout_s)
        while True:
            if self._health_ready():
                return
            if self._clock() >= deadline:
                self._startup_error_log_tail = self._logs_tail(self._server_name)
                self._remove_container(self._server_name)
                self._remove_container(self._ch_name)
                self._api_port = None
                raise SessionActionError(
                    "loom server: container did not become ready within "
                    f"{self.config.limits.startup_timeout_s}s"
                )
            self._sleep(0.5)

    def start_family(self, scenario_id: str) -> str:
        """Register a family and return its deterministic namespace."""

        if not self._started:
            self.start()
        scenario_id = str(scenario_id)
        with self._families_lock:
            self._families.add(scenario_id)
        return self.namespace_for(scenario_id)

    @property
    def families(self) -> list[str]:
        with self._families_lock:
            return sorted(self._families)

    def family_viewer_token(self, scenario_id: str) -> str:
        """Per-family readonly MCP token (minted once, host memory only)."""

        scenario_id = str(scenario_id)
        cached = self._viewer_tokens.get(scenario_id)
        if cached:
            return cached
        if not self._started:
            self.start()
        namespace = self.namespace_for(scenario_id)
        subject = f"sa:memroi-viewer-{re.sub(r'[^A-Za-z0-9._-]', '-', scenario_id)}"[
            :63
        ]
        token = self._mint_token(
            subject=subject,
            extra_args=["--namespace-role", f"{namespace}=viewer"],
        )
        self._viewer_tokens[scenario_id] = token
        return token

    def close(self) -> None:
        # Every cleanup step is isolated (review finding, phase A): a
        # failing docker rm must not skip the remaining containers, the
        # networks, the env-file deletion or the proxy stop. The
        # cleanup runs at most once; `closed` flips only after it.
        if self.closed or getattr(self, "_cleanup_done", False):
            return
        self._cleanup_done = True

        def _step(fn: Callable[[], Any]) -> None:
            try:
                fn()
            except Exception:  # noqa: BLE001 - cleanup must continue
                pass

        _step(lambda: self._remove_container(self._server_name))
        _step(lambda: self._remove_container(self._extractor_name))
        _step(lambda: self._remove_container(self._ch_name))
        _step(lambda: self._docker(["docker", "network", "rm", self._network]))
        _step(lambda: self._docker(["docker", "network", "rm", self._ext_network]))
        self._started = False
        self._api_port = None
        for path in [*self._env_files, *self._extra_files]:
            _step(lambda p=path: p.unlink(missing_ok=True))
        self._env_files.clear()
        self._extra_files.clear()
        self.writer_token = None
        self.admin_token = None
        self._viewer_tokens.clear()
        if self.proxy is not None:
            if not self.proxy.embedded:
                _step(self.proxy.stop)
            self.proxy = None
        self.closed = True

    # -- observational calls ---------------------------------------------------------

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        token: str | None,
        body: Mapping[str, Any] | None = None,
    ) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = json.dumps(dict(body)).encode("utf-8") if body is not None else None
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=self._http_timeout_s) as response:
                raw = response.read()
                try:
                    parsed = json.loads(raw or b"{}")
                except ValueError:
                    parsed = None
                return int(response.status), parsed
        except urllib.error.HTTPError as exc:
            raw = exc.read() if exc.fp else b""
            try:
                parsed = json.loads(raw or b"{}")
            except ValueError:
                parsed = None
            return int(exc.code), parsed
        except Exception as exc:  # noqa: BLE001 - transport judged by caller
            raise LoomStatusError(
                f"loom server: {method} {path} transport failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _health_ready(self) -> bool:
        if self._api_port is None:
            return False
        try:
            status, _body = self._request_json("GET", "/v1/health/ready", token=None)
        except LoomStatusError:
            return False
        return status == 200

    def health(self) -> dict[str, Any]:
        status, body = self._request_json("GET", "/v1/health", token=None)
        return dict(body) if status == 200 and isinstance(body, Mapping) else {}

    def extraction_status(self, scope: Mapping[str, Any]) -> dict[str, Any]:
        """Observational deferred-extraction status in ``scope``."""

        if self._api_port is None:
            raise LoomStatusError("loom server: container is not started")
        keys = (
            "org",
            "namespace",
            "agent",
            "user_id",
            "session_id",
            "run_id",
            "queue_id",
            "status",
            "limit",
        )
        body = {key: scope[key] for key in keys if key in scope}
        status, parsed = self._request_json(
            "POST", "/v1/memory.extraction_status", token=self.writer_token, body=body
        )
        if status != 200:
            raise LoomStatusError(
                f"loom server: extraction_status answered HTTP {status}",
                status_code=status,
            )
        if not isinstance(parsed, Mapping):
            raise LoomStatusError(
                "loom server: extraction_status answered a non-object body",
                status_code=status,
            )
        return dict(parsed)

    def workers_status(self) -> dict[str, Any]:
        """Observational worker snapshot (platform-admin token)."""

        if self._api_port is None:
            raise LoomStatusError("loom server: container is not started")
        status, parsed = self._request_json(
            "GET", "/v1/admin/workers.status", token=self.admin_token
        )
        if status != 200:
            raise LoomStatusError(
                f"loom server: workers.status answered HTTP {status}",
                status_code=status,
            )
        if not isinstance(parsed, Mapping):
            raise LoomStatusError(
                "loom server: workers.status answered a non-object body",
                status_code=status,
            )
        return dict(parsed)

    # -- token minting (operator path: docker exec loom mint-token) ---------------------

    def _mint_token(
        self,
        *,
        subject: str,
        extra_args: Sequence[str],
        platform_admin: bool = False,
        ttl_days: int | None = None,
    ) -> str:
        argv = [
            "docker",
            "exec",
            self._server_name,
            "loom",
            "mint-token",
            "--subject",
            subject,
            "--org",
            LOOM_ORG,
            *extra_args,
        ]
        if platform_admin:
            argv.append("--platform-admin")
        if ttl_days is not None:
            argv += ["--ttl-days", str(int(ttl_days))]
        exit_code, stdout, stderr = self._docker(argv)
        token = (stdout or "").strip()
        if exit_code != 0 or token.count(".") != 2 or any(c.isspace() for c in token):
            raise SessionActionError(
                f"loom server: mint-token for {subject} failed "
                f"(exit={exit_code}): {(stderr or stdout).strip()[:300]}"
            )
        return token

    def _mint_run_tokens(self) -> None:
        self.writer_token = self._mint_token(
            subject="sa:memroi",
            extra_args=[
                "--namespaces",
                "*",
                "--roles",
                "viewer",
                "writer",
                "admin",
            ],
        )
        self.admin_token = self._mint_token(
            subject="sa:memroi-admin",
            extra_args=["--namespaces", "*"],
            platform_admin=True,
            ttl_days=7,
        )

    # -- preflight ---------------------------------------------------------------------------

    def _verify_preflight(self) -> None:
        assert self.proxy is not None
        health = self.health()
        version = health.get("version")
        parsed = parse_loom_version(version)
        expected = parse_loom_version(self.config.server_version)
        if parsed is None or parsed != expected:
            raise SessionActionError(
                f"loom server: api version {version!r} does not match the "
                f"template pin {self.config.server_version!r}; refusing run"
            )
        self.api_version = str(version)
        # Worker contract: extraction_queue must be effective before spend.
        try:
            workers = self.workers_status()
        except LoomStatusError as exc:
            raise SessionActionError(
                f"loom server: workers.status preflight failed: {exc}"
            ) from exc
        workers_map = workers.get("workers") if isinstance(workers, Mapping) else None
        entry = (
            workers_map.get("extraction_queue")
            if isinstance(workers_map, Mapping)
            else None
        )
        if not isinstance(entry, Mapping) or entry.get("effective") is not True:
            raise SessionActionError(
                "loom server: extraction_queue worker is not effective at "
                "preflight; refusing live run"
            )
        # Status-contract probe on a fresh scope (must answer zeros).
        try:
            status_body = self.extraction_status(
                {
                    "org": LOOM_ORG,
                    "namespace": self.namespace_for("__preflight__"),
                    "agent": "memroi-loom",
                    "session_id": "__preflight__",
                }
            )
        except LoomStatusError as exc:
            raise SessionActionError(
                f"loom server: extraction_status preflight failed: {exc}"
            ) from exc
        if (
            status_body.get("pending") != 0
            or status_body.get("failed") != 0
            or not isinstance(status_body.get("batches"), list)
        ):
            raise SessionActionError(
                "loom server: extraction_status preflight answered an "
                f"unexpected shape: {status_body!r}"
            )
        # Embedding preflight through the metering route: the local
        # upstream must answer 2048-dim vectors. This lands before any
        # family snapshot (baseline0 predates the containers).
        payload = {
            "model": self.config.embedding_model,
            "input": ["loom preflight"],
            "encoding_format": "float",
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
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=self._http_timeout_s) as response:
                reply = json.loads(response.read() or b"{}")
        except Exception as exc:
            raise SessionActionError(
                f"loom server: embedding preflight failed: {type(exc).__name__}: {exc}"
            ) from exc
        data = reply.get("data") if isinstance(reply, Mapping) else None
        first = data[0] if isinstance(data, list) and data else None
        embedding = first.get("embedding") if isinstance(first, Mapping) else None
        dims = len(embedding) if isinstance(embedding, list) else None
        if dims != int(self.config.embedding_dimensions):
            raise SessionActionError(
                f"loom server: embedding preflight dims {dims!r} != "
                f"template {self.config.embedding_dimensions}; refusing run"
            )


__all__ = ["LoomServer", "LOOM_PROXY_REQUEST_TIMEOUT_S"]
