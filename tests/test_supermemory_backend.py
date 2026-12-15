"""Offline tests for the supermemory arm (no node, no server, no network).

A fake plugin directory carries stand-in entrypoint files whose sha256
pins are patched into the resolved config; a fake hook runner plays
the three plugin hooks against an in-memory store keyed by the
``projectContainerTag`` the backend writes into each home, a fake
status fetcher plays the v5 document status endpoint, and a fake
Supermemory Local server exposes base_url, its printed key and a
metering proxy whose counters move when the plugin saves (the local
server's memory LLM calls).
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from harness import session_action_baselines as sab  # noqa: E402
from harness import supermemory_backend as smb  # noqa: E402
from harness import supermemory_server as sms  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"
TEMPLATE = ROOT / "configs" / "supermemory.json"


def _raw_template() -> dict[str, Any]:
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))


def _fake_plugin(tmp_path: Path) -> Path:
    root = tmp_path / "plugin"
    hooks = root / "dist" / "hooks"
    hooks.mkdir(parents=True)
    for name in ("session-start.js", "recall.js", "flush.js"):
        (hooks / name).write_text(f"// fake {name}\n", encoding="utf-8")
    (root / "package.json").write_text(
        '{"name": "codex-supermemory"}\n', encoding="utf-8"
    )
    (root / "codex-supermemory-1.2.1.tgz").write_bytes(b"fake tarball")
    return root


def _resolved(tmp_path: Path, **overrides: Any) -> smb.ResolvedSupermemoryConfig:
    root = _fake_plugin(tmp_path)
    raw = _raw_template()
    raw["plugin"]["root"] = str(root)
    raw["plugin"]["node"] = sys.executable
    resolved = smb.validate_supermemory_config(
        raw, run_model="muse-ember-1.1", run_base_url="https://api.meta.ai/v1"
    )
    shas = {
        key: smb.sha256_file(root / rel) for key, rel in resolved.entrypoints.items()
    }
    limits = dataclasses.replace(
        resolved.limits, settle_s=0.0, poll_interval_s=0.01, barrier_timeout_s=5.0
    )
    return dataclasses.replace(
        resolved,
        entrypoint_sha256=shas,
        package_json_sha256=smb.sha256_file(root / "package.json"),
        tarball_sha256=smb.sha256_file(root / "codex-supermemory-1.2.1.tgz"),
        limits=limits,
        **overrides,
    )


_PROXY_KEYS = (
    "llm_calls",
    "llm_prompt_tokens",
    "llm_completion_tokens",
    "llm_cached_tokens",
    "llm_cost_usd",
    "embedding_calls",
    "embedding_tokens",
)


# Stand-in for the plugin's ``sha256(destination)[:16]`` cursor key.
_CURSOR_KEY = "0123456789abcdef"


def _cursor_offset(path: Path) -> int:
    if not path.exists():
        return 0
    return int(json.loads(path.read_text(encoding="utf-8"))["offset"])


class FakeProxy:
    def __init__(self) -> None:
        self.counters = {key: 0 for key in _PROXY_KEYS}
        self.counters["llm_cost_usd"] = 0.0
        self.broken = False

    def bump(self, calls: int = 1) -> None:
        self.counters["llm_calls"] += calls
        self.counters["llm_prompt_tokens"] += 100 * calls
        self.counters["llm_completion_tokens"] += 20 * calls
        self.counters["llm_cost_usd"] += 0.001 * calls

    def snapshot(self) -> dict[str, Any]:
        return {} if self.broken else dict(self.counters)


class FakeServer:
    base_url = "http://127.0.0.1:6767"
    api_key = "sm-local-key"

    def __init__(self) -> None:
        self.proxy = FakeProxy()
        self.proxy_baseline0 = self.proxy.snapshot()
        self.started = False
        self.closed = False
        # The process dies after this many alive() checks (None: never).
        self.die_after_checks: int | None = None
        self.alive_checks = 0

    def start(self) -> None:
        self.started = True

    def alive(self) -> bool:
        self.alive_checks += 1
        if self.die_after_checks is not None:
            if self.alive_checks > self.die_after_checks:
                return False
        return not self.closed

    def manifest(self) -> dict[str, Any]:
        return {"binary_version": "0.0.9", "binary_sha256": "f" * 64}

    def close(self) -> None:
        self.closed = True


class FakePlugin:
    """In-memory stand-in for the three plugin hooks + document status."""

    def __init__(self, server: FakeServer | None = None) -> None:
        self.server = server or FakeServer()
        self.store: dict[str, list[str]] = {}
        self.calls: list[dict[str, Any]] = []
        # One entry per Stop call, in order: "saved" (cursor commits, marker
        # printed), "empty" (cursor commits, no marker, nothing stored),
        # "missed" (POST not accepted, cursor stays), "crash" (hook exits 1),
        # "crash_after_save" (POST accepted, cursor moves, then hook exits 1).
        # Default "saved".
        self.stop_script: list[str] = []
        # (document status, linked memory count) per status poll.
        self.status_script: list[tuple[str, int]] = []
        self.status_calls: list[dict[str, Any]] = []
        self.search_calls: list[dict[str, Any]] = []
        self.search_script: list[tuple[int, Any]] = []
        self.profile_unavailable = False
        self.not_active = False
        self.fail_session_start = False

    def _container(self, env: dict[str, str]) -> str:
        config = json.loads(
            (Path(env["HOME"]) / ".codex" / "supermemory.json").read_text(
                encoding="utf-8"
            )
        )
        return str(config["projectContainerTag"])

    def hook_runner(self, argv, payload_text, *, timeout, cwd, env):
        payload = json.loads(payload_text)
        entry = Path(argv[-1]).name
        self.calls.append(
            {
                "entry": entry,
                "payload": payload,
                "env": dict(env),
                "timeout": timeout,
            }
        )
        container = self._container(env)
        facts = self.store.setdefault(container, [])
        if entry == "flush.js":
            action = self.stop_script.pop(0) if self.stop_script else "saved"
            if action == "crash":
                return 1, "", "boom"
            if action == "missed":
                return 0, "", ""
            # Like flush.js: the cursor file is per session and destination,
            # and it moves to the end of the complete lines it has read.
            cursor = (
                Path(env["HOME"])
                / ".codex-supermemory"
                / "session"
                / f"{payload['session_id']}.{_CURSOR_KEY}.json"
            )
            cursor.parent.mkdir(parents=True, exist_ok=True)
            start = _cursor_offset(cursor)
            data = Path(payload["transcript_path"]).read_bytes()
            end = data.rfind(b"\n") + 1
            if action != "empty":
                for line in data[start:end].decode("utf-8").splitlines():
                    row = json.loads(line)
                    item = row.get("payload") or {}
                    if row.get("type") == "response_item" and item.get("role") == "user":
                        text = " ".join(
                            part.get("text", "") for part in item.get("content", [])
                        )
                        facts.append(f"user said: {text}")
            cursor.write_text(
                json.dumps(
                    {"offset": end, "generation": 0, "headHash": "", "hidden": False}
                ),
                encoding="utf-8",
            )
            if action == "crash_after_save":
                return 1, "", "boom"
            if action == "empty":
                return 0, "", ""
            # The local server's memory LLM runs on the saved document.
            self.server.proxy.bump()
            return (
                0,
                json.dumps({"systemMessage": "◪ supermemory · saved this turn"}),
                "",
            )
        if self.not_active:
            return (
                0,
                json.dumps(
                    {
                        "hookSpecificOutput": {
                            "additionalContext": "[SUPERMEMORY] Memory is installed but NOT active"
                        }
                    }
                ),
                "",
            )
        if entry == "session-start.js":
            if self.fail_session_start:
                return 1, "", "boom"
            if self.profile_unavailable:
                return (
                    0,
                    json.dumps(
                        {
                            "systemMessage": "◪ supermemory · profile unavailable; continuing"
                        }
                    ),
                    "",
                )
            if not facts:
                return 0, json.dumps({"systemMessage": "no memories saved yet"}), ""
            lines = "\n".join(f"{i + 1}. ◪ {fact}" for i, fact in enumerate(facts[:5]))
            block = f"<supermemory-context>\n[Memory Profile]\n{lines}\n</supermemory-context>"
            return (
                0,
                json.dumps({"hookSpecificOutput": {"additionalContext": block}}),
                "",
            )
        if entry == "recall.js":
            if self.profile_unavailable:
                return (
                    0,
                    json.dumps(
                        {
                            "systemMessage": "◪ supermemory · recall unavailable; continuing"
                        }
                    ),
                    "",
                )
            fresh = facts[5:10]
            if not fresh:
                return 0, "", ""
            lines = "\n".join(f"- ◪ {fact}" for fact in fresh)
            block = f"<supermemory-recall>\n{lines}\n</supermemory-recall>"
            return (
                0,
                json.dumps({"hookSpecificOutput": {"additionalContext": block}}),
                "",
            )
        raise AssertionError(f"unexpected entry {entry}")

    def status_fetcher(self, url, *, headers, timeout):
        self.status_calls.append(
            {"url": url, "headers": dict(headers), "timeout": timeout}
        )
        if self.status_script:
            entry = self.status_script.pop(0)
            if len(entry) == 3:
                status, dreaming_status, memories = entry
            else:
                status, memories = entry
                dreaming_status = None
        else:
            status, dreaming_status, memories = "done", None, 1
        if status == "boom":
            raise OSError("connection reset")
        if status == "404":
            return 404, {}
        if status == "500":
            return 500, {}
        if status == "401":
            return 401, {}
        if status == "text":
            # A 2xx body that is not a JSON object: the default fetcher answers
            # None for it, and the barrier reads it as unreadable.
            return 200, None
        if status == "nosystem":
            # A 2xx JSON object with no system.status: unreadable, not a status.
            return 200, {"id": "x", "memories": []}
        if status == "nostatus":
            # system.status present but not a string: unreadable too.
            return 200, {"id": "x", "system": {"status": None}, "memories": []}
        if dreaming_status is not None:
            return 200, {
                "id": "x",
                "status": status,
                "dreamingStatus": dreaming_status,
                "memories": [{"id": f"m{index}"} for index in range(memories)],
            }
        return 200, {
            "id": "x",
            "system": {"status": status},
            "memories": [{"id": f"m{index}"} for index in range(memories)],
        }

    def search_fetcher(self, url, *, headers, payload, timeout):
        self.search_calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": dict(payload),
                "timeout": timeout,
            }
        )
        if self.search_script:
            status, body = self.search_script.pop(0)
            if status == "boom":
                raise OSError("search connection reset")
            return int(status), body
        prefix = "/ns/"
        tag = ""
        if prefix in url and url.endswith("/search"):
            import urllib.parse

            encoded = url.split(prefix, 1)[1][: -len("/search")]
            tag = urllib.parse.unquote(encoded)
        facts = self.store.get(tag, [])
        limit = int(payload.get("limit") or 10)
        results = [
            {
                "id": f"mem-{i}",
                "memory": fact,
                "score": round(0.95 - 0.01 * i, 4),
                "resultType": "memory",
            }
            for i, fact in enumerate(facts[:limit])
        ]
        return 200, {"results": results, "total": len(results)}


class FakeClock:
    """Virtual time: sleeps advance it, so barrier deadlines cost nothing."""

    def __init__(self) -> None:
        self.now_s = 1_000.0

    def now(self) -> float:
        return self.now_s

    def sleep(self, seconds: float) -> None:
        self.now_s += max(0.0, float(seconds))


def _segments(count: int = 7) -> list[dict[str, Any]]:
    segments = []
    for index in range(count):
        base = 1_700_000_000 + index * 100
        segments.append(
            {
                "round_id": f"S-r{index + 1}",
                "messages": [
                    {
                        "role": "user",
                        "content": f"fact number {index}",
                        "timestamp": base,
                    },
                    {
                        "role": "assistant",
                        "content": f"noted {index}",
                        "timestamp": base + 5,
                    },
                ],
            }
        )
    return segments


def _backend(
    tmp_path: Path, plugin: FakePlugin, **kwargs: Any
) -> smb.SupermemoryBackend:
    resolved = kwargs.pop("resolved", None) or _resolved(tmp_path)
    clock = kwargs.pop("clock", None) or FakeClock()
    return smb.SupermemoryBackend(
        resolved,
        scenario_id="S1",
        workdir=tmp_path / "work",
        budget_tokens=4096,
        top_k=8,
        hook_runner=plugin.hook_runner,
        status_fetcher=plugin.status_fetcher,
        search_fetcher=plugin.search_fetcher,
        run_token="tok12345",
        server=kwargs.pop("server", None) or plugin.server,
        sleep_fn=clock.sleep,
        clock=clock.now,
        **kwargs,
    )


# -- config -------------------------------------------------------------------


def test_shipped_template_validates_with_installer_defaults() -> None:
    resolved = smb.validate_supermemory_config(
        _raw_template(),
        run_model="muse-ember-1.1",
        run_base_url="https://api.meta.ai/v1",
    )
    assert resolved.plugin_package == "codex-supermemory"
    assert resolved.plugin_version == "1.2.1"
    assert resolved.server_version == "0.0.9"
    assert set(resolved.server_binary_sha256) == {
        "linux-x64",
        "linux-arm64",
        "darwin-x64",
        "darwin-arm64",
    }
    assert resolved.server_binary.endswith("supermemory-server")
    assert resolved.api_version == "v5"
    assert resolved.llm_model == "muse-ember-1.1"
    assert resolved.llm_base_url == "https://api.meta.ai/v1"
    assert resolved.llm_api_key_env == "MODEL_API_KEY"
    assert resolved.embedding_model == "nemotron-3-embed-1b-bf16"
    assert resolved.embedding_dimensions == 1536
    assert resolved.plugin_config == {"recallMode": "direct", "captureEveryNTurns": 0}
    redacted = json.dumps(resolved.redacted_dict())
    assert "api.supermemory.ai" not in redacted


def test_template_has_no_cloud_service() -> None:
    raw = _raw_template()
    assert "service" not in raw
    assert "supermemory.ai" not in json.dumps(raw)


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    [
        ("plugin_config", "recallMode", "advisory", "recallMode"),
        ("plugin_config", "captureEveryNTurns", 3, "captureEveryNTurns"),
        ("server", "version", "0.0.8", "0.0.9 or newer"),
        ("server", "version", "latest", "release version"),
        ("limits", "stop_attempts", 0, "stop_attempts"),
        ("limits", "stage_deadline_s", 0, "stage_deadline_s"),
        ("limits", "user_prompt_hook_timeout_s", 0, "user_prompt_hook_timeout_s"),
    ],
)
def test_template_rejects_non_product_settings(section, key, value, match) -> None:
    raw = _raw_template()
    raw[section][key] = value
    with pytest.raises(SessionActionError, match=match):
        smb.validate_supermemory_config(raw, run_model="m", run_base_url="https://x/v1")


def test_template_rejects_unknown_keys() -> None:
    raw = _raw_template()
    raw["plugin_config"]["maxMemories"] = 50
    with pytest.raises(SessionActionError, match="unknown keys"):
        smb.validate_supermemory_config(raw, run_model="m", run_base_url="https://x/v1")


def test_template_rejects_hosted_service_section() -> None:
    raw = _raw_template()
    raw["service"] = {"base_url": "https://api.supermemory.ai"}
    with pytest.raises(SessionActionError, match="unknown keys"):
        smb.validate_supermemory_config(raw, run_model="m", run_base_url="https://x/v1")


def test_llm_inherits_run_model_or_fails() -> None:
    with pytest.raises(SessionActionError, match="no run model"):
        smb.validate_supermemory_config(_raw_template(), run_base_url="https://x/v1")


# -- prepare ----------------------------------------------------------------------


def test_prepare_rejects_pin_mismatch(tmp_path: Path) -> None:
    resolved = _resolved(tmp_path)
    bad = dataclasses.replace(
        resolved, entrypoint_sha256={**resolved.entrypoint_sha256, "stop": "0" * 64}
    )
    backend = _backend(tmp_path, FakePlugin(), resolved=bad)
    with pytest.raises(SessionActionError, match="sha256 mismatch"):
        backend.prepare()


def test_backend_requires_server(tmp_path: Path) -> None:
    with pytest.raises(SessionActionError, match="Supermemory Local server"):
        smb.SupermemoryBackend(
            _resolved(tmp_path),
            scenario_id="S1",
            workdir=tmp_path / "work",
            budget_tokens=4096,
            top_k=8,
            run_token="tok12345",
        )


def test_prepare_requires_the_server_key(tmp_path: Path) -> None:
    server = FakeServer()
    server.api_key = ""
    plugin = FakePlugin(server)
    backend = _backend(tmp_path, plugin)
    with pytest.raises(SessionActionError, match="gave no API key"):
        backend.prepare()


def test_home_holds_installer_config_and_family_container(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.prepare()
    home = backend.family_dir / "home_seed"
    config = json.loads(
        (home / ".codex" / "supermemory.json").read_text(encoding="utf-8")
    )
    assert config == {
        "recallMode": "direct",
        "captureEveryNTurns": 0,
        "projectContainerTag": "memroi_sm_tok12345_S1",
        "baseUrl": "http://127.0.0.1:6767",
        "apiVersion": "v5",
    }
    hooks = json.loads((home / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    assert set(hooks["hooks"]) == {"SessionStart", "UserPromptSubmit", "Stop"}
    assert hooks["hooks"]["Stop"][0]["hooks"][0]["async"] is True
    assert hooks["hooks"]["UserPromptSubmit"][0]["hooks"][0]["timeout"] == 60
    first = plugin.calls[0]
    assert first["entry"] == "session-start.js"
    env = first["env"]
    assert env["HOME"] == str(home)
    assert env["SUPERMEMORY_USER_TAG"] == env["USER"]
    assert "tok12345" in env["USER"]
    assert env["TZ"] == "UTC"
    assert env["SUPERMEMORY_API_URL"] == "http://127.0.0.1:6767"
    assert env["SUPERMEMORY_API_VERSION"] == "v5"
    assert env["SUPERMEMORY_CODEX_API_KEY"] == "sm-local-key"
    assert "127.0.0.1" in env["NO_PROXY"].split(",")


def test_seed_session_start_failure_fails_prepare_and_stays_unprepared(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    plugin.fail_session_start = True
    backend = _backend(tmp_path, plugin)
    with pytest.raises(SessionActionError, match="seed SessionStart hook failed"):
        backend.prepare()
    assert backend._prepared is False
    assert backend.stats()["hook_failures"] >= 1


def test_hook_env_ceils_git_discovery_at_workdir(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(1))
    assert plugin.calls
    assert all(
        call["env"]["GIT_CEILING_DIRECTORIES"] == str(backend.workdir)
        for call in plugin.calls
    )


# -- ingest / barrier -------------------------------------------------------------


def _resolved_barrier(tmp_path: Path, **limits: Any) -> smb.ResolvedSupermemoryConfig:
    """Resolved config with the barrier limits, not the 0.01 s test pace."""

    resolved = _resolved(tmp_path)
    return dataclasses.replace(
        resolved, limits=dataclasses.replace(resolved.limits, **limits)
    )


def test_ingest_fires_one_stop_per_answered_segment_and_holds_the_window(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    # Done at the first poll: the window is held in full anyway, because no
    # completion signal exists (status=done precedes the memory agent).
    plugin.status_script = [("done", 1)]
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=5.0
        ),
    )
    stats = backend.ingest_rounds(_segments(3))
    stops = [call for call in plugin.calls if call["entry"] == "flush.js"]
    assert len(stops) == 3
    assert {call["timeout"] for call in stops} == {60.0}
    assert all(
        call["payload"]["session_id"] == "memroi-sm-S1-tok12345-seed" for call in stops
    )
    assert stats["captures"] == 3
    assert stats["capture_missing"] == 0
    assert stats["barrier_waits"] == 1
    # 1800 s after the last Stop, polled every 5 s, both ends included.
    assert stats["barrier_polls"] == 361
    assert stats["barrier_wait_s"] == pytest.approx(1800.0)
    assert stats["documents_done"] == 1
    assert stats["documents_unfinished"] == 0
    assert plugin.status_calls[-1]["url"] == (
        "http://127.0.0.1:6767/v3/documents/memroi-sm-S1-tok12345-seed"
        "?namespace=memroi_sm_tok12345_S1"
    )
    assert plugin.status_calls[-1]["headers"]["Authorization"] == "Bearer sm-local-key"
    # No seed UserPromptSubmit: recall only reads, its output is discarded.
    assert not [call for call in plugin.calls if call["entry"] == "recall.js"]
    rows = [
        json.loads(line)
        for line in backend._transcript_path.read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["type"] == "session_meta"
    assert sum(1 for row in rows if row["type"] == "session_meta") == 1
    user_rows = [
        row
        for row in rows
        if row["type"] == "response_item" and row["payload"].get("role") == "user"
    ]
    assert [row["payload"]["content"][0]["text"] for row in user_rows] == [
        "fact number 0",
        "fact number 1",
        "fact number 2",
    ]
    assert user_rows[0]["timestamp"].startswith("2023-11-14T22:13:20")


def test_segment_without_answer_rides_on_next_stop(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    segments = [
        {
            "round_id": "S-r1-part1",
            "messages": [{"role": "user", "content": "first half"}],
        },
        {
            "round_id": "S-r1-part2",
            "messages": [{"role": "assistant", "content": "answer"}],
        },
    ]
    stats = backend.ingest_rounds(segments)
    assert stats["segments_incomplete"] == 1
    assert stats["captures"] == 1
    assert plugin.store["memroi_sm_tok12345_S1"] == ["user said: first half"]


def test_stop_missed_is_resent_by_one_extra_stop_without_loss(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.stop_script = ["missed"]
    backend = _backend(tmp_path, plugin)
    stats = backend.ingest_rounds(_segments(1))
    flushes = [call for call in plugin.calls if call["entry"] == "flush.js"]
    assert len(flushes) == 2
    assert stats["stop_retries"] == 1
    assert stats["captures"] == 1
    assert stats["capture_missing"] == 1
    assert plugin.store["memroi_sm_tok12345_S1"] == ["user said: fact number 0"]


def test_mid_stage_miss_is_recovered_by_the_next_stop(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.stop_script = ["saved", "missed", "saved"]
    backend = _backend(tmp_path, plugin)
    stats = backend.ingest_rounds(_segments(3))
    assert stats["captures"] == 2
    assert stats["capture_missing"] == 1
    assert stats["stop_retries"] == 0
    assert plugin.store["memroi_sm_tok12345_S1"] == [
        "user said: fact number 0",
        "user said: fact number 1",
        "user said: fact number 2",
    ]


def test_empty_delta_is_normal_and_fails_nothing(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.stop_script = ["empty"]
    backend = _backend(tmp_path, plugin)
    stats = backend.ingest_rounds(_segments(1))
    assert stats["captures"] == 0
    assert stats["capture_missing"] == 0
    assert stats["stop_retries"] == 0
    assert plugin.status_calls == []
    assert not stats.get("error")


def test_tail_stop_fires_once_and_only_when_the_last_delta_missed(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    plugin.stop_script = ["saved", "missed"]
    backend = _backend(tmp_path, plugin)
    stats = backend.ingest_rounds(_segments(2))
    flushes = [call for call in plugin.calls if call["entry"] == "flush.js"]
    assert len(flushes) == 3
    assert stats["stop_retries"] == 1
    assert stats["captures"] == 2
    assert stats["capture_missing"] == 1
    assert plugin.store["memroi_sm_tok12345_S1"] == [
        "user said: fact number 0",
        "user said: fact number 1",
    ]


def test_no_saved_stop_fails_the_family(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.stop_script = ["missed"] * 3
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="no capture saved"):
        backend.ingest_rounds(_segments(2))
    assert backend.stats()["error"]


def test_hook_crash_fails_the_family_at_once(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.stop_script = ["crash", "crash"]
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="Stop hook failed"):
        backend.ingest_rounds(_segments(1))
    # One Stop only: a failed hook process is not retried by the extra Stop.
    flushes = [call for call in plugin.calls if call["entry"] == "flush.js"]
    assert len(flushes) == 1
    stats = backend.stats()
    assert stats["hook_failures"] == 1
    assert stats["stop_retries"] == 0
    assert stats["captures"] == 0
    assert stats["capture_missing"] == 0


def test_hook_failure_after_the_cursor_moved_is_still_a_memory_error(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    # The POST went through and the cursor moved, then the hook exited 1.
    plugin.stop_script = ["crash_after_save"]
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="Stop hook failed"):
        backend.ingest_rounds(_segments(1))
    assert plugin.store["memroi_sm_tok12345_S1"] == ["user said: fact number 0"]
    stats = backend.stats()
    assert stats["hook_failures"] == 1
    assert stats["captures"] == 0
    assert stats["capture_missing"] == 0
    assert stats["error"] and "Stop hook failed" in stats["error"]


def test_partial_capture_fails_the_stage_loud(tmp_path: Path) -> None:
    plugin = FakePlugin()
    # Segment 1 saves; segment 2 misses, and so does the one extra Stop.
    plugin.stop_script = ["saved", "missed", "missed"]
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="partial capture"):
        backend.ingest_rounds(_segments(2))
    stats = backend.stats()
    assert stats["captures"] == 1
    assert stats["capture_missing"] == 2
    assert stats["error"] and "partial capture" in stats["error"]


def test_failed_document_is_a_product_result_not_an_error(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("failed", 0)] * 10_000
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=5.0
        ),
    )
    stats = backend.ingest_rounds(_segments(1))
    assert stats["documents_failed"] == 1
    assert stats["documents_done"] == 0
    assert stats["documents_unfinished"] == 0
    # A failed document does not end the window early.
    assert stats["barrier_polls"] == 361
    assert stats["barrier_wait_s"] == pytest.approx(1800.0)
    assert not stats.get("error")


@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        (("queued", 0), "documents_unfinished"),
        (("processing", 0), "documents_unfinished"),
        (("done", 0), "documents_done"),
    ],
)
def test_window_end_status_is_the_stage_product_result(
    tmp_path: Path, status: tuple[str, int], outcome: str
) -> None:
    plugin = FakePlugin()
    plugin.status_script = [status] * 10_000
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=5.0
        ),
    )
    stats = backend.ingest_rounds(_segments(1))
    assert stats[outcome] == 1
    # The three counters are disjoint: one outcome per stage.
    assert (
        stats["documents_done"]
        + stats["documents_failed"]
        + stats["documents_unfinished"]
        == 1
    )
    assert stats["barrier_wait_s"] == pytest.approx(1800.0)
    assert not stats.get("error")


def test_stage_window_runs_stage_deadline_after_the_last_stop(tmp_path: Path) -> None:
    resolved = _resolved(tmp_path)
    limits = dataclasses.replace(
        resolved.limits,
        stage_deadline_s=60.0,
        barrier_timeout_s=3600.0,
        poll_interval_s=10.0,
    )
    resolved = dataclasses.replace(resolved, limits=limits)
    plugin = FakePlugin()
    plugin.status_script = [("queued", 0)] * 100
    backend = _backend(tmp_path, plugin, resolved=resolved)
    stats = backend.ingest_rounds(_segments(1))
    assert stats["documents_unfinished"] == 1
    assert stats["barrier_wait_s"] == pytest.approx(60.0)
    # Polls at 0, 10, ..., 60 seconds after the Stop.
    assert stats["barrier_polls"] == 7


def test_barrier_timeout_caps_the_window(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("queued", 0)] * 100
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=90.0, poll_interval_s=10.0
        ),
    )
    stats = backend.ingest_rounds(_segments(1))
    assert stats["documents_unfinished"] == 1
    assert stats["barrier_wait_s"] == pytest.approx(90.0)


@pytest.mark.parametrize("kind", ["boom", "500", "text", "nosystem", "nostatus"])
def test_single_failed_poll_is_retried_and_counted(tmp_path: Path, kind: str) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("queued", 0), (kind, 0)]
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=5.0
        ),
    )
    stats = backend.ingest_rounds(_segments(1))
    assert not stats.get("error")
    assert stats["status_poll_failures"] == 1
    # The failed poll is one of the 361 polls of the window.
    assert stats["barrier_polls"] == 361
    assert stats["documents_done"] == 1


def test_many_failed_polls_inside_the_window_are_counted_not_fatal(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    # Every poll inside the window fails, one after another. The poll at the
    # window's end (poll 361, 1800 s) answers "queued".
    kinds = ["boom", "500", "text"]
    plugin.status_script = [
        (kinds[index % len(kinds)], 0) for index in range(360)
    ] + [("queued", 0)]
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=5.0
        ),
    )
    stats = backend.ingest_rounds(_segments(1))
    assert not stats.get("error")
    assert stats["status_poll_failures"] == 360
    assert stats["barrier_polls"] == 361
    assert stats["barrier_wait_s"] == pytest.approx(1800.0)
    assert stats["documents_unfinished"] == 1


def test_failed_polls_are_counted_whether_or_not_they_are_consecutive(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    plugin.status_script = [
        ("boom", 0),
        ("boom", 0),
        ("queued", 0),
        ("500", 0),
        ("500", 0),
        ("done", 1),
    ]
    backend = _backend(tmp_path, plugin)
    stats = backend.ingest_rounds(_segments(1))
    assert not stats.get("error")
    assert stats["status_poll_failures"] == 4
    assert stats["documents_done"] == 1


def test_failed_read_at_the_window_end_is_retried_after_one_poll(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    # Polls 1 to 360 read done. Poll 361, at the window's end (1800 s), fails;
    # poll 362, 5 s later, is the first successful read at or after the end.
    plugin.status_script = [("done", 1)] * 360 + [("boom", 0), ("done", 1)]
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=5.0
        ),
    )
    stats = backend.ingest_rounds(_segments(1))
    assert not stats.get("error")
    assert stats["status_poll_failures"] == 1
    assert stats["barrier_polls"] == 362
    assert stats["barrier_wait_s"] == pytest.approx(1805.0)
    assert stats["documents_done"] == 1


def test_end_of_window_read_without_a_status_is_retried_until_it_answers(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    # Polls 1 to 360 read done. Poll 361, at the window's end (1800 s), has no
    # system.status, so it is unreadable and retried; poll 362, at 1805 s,
    # answers.
    plugin.status_script = [("done", 1)] * 360 + [("nosystem", 0), ("done", 1)]
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=5.0
        ),
    )
    stats = backend.ingest_rounds(_segments(1))
    assert not stats.get("error")
    assert stats["status_poll_failures"] == 1
    assert stats["barrier_polls"] == 362
    assert stats["barrier_wait_s"] == pytest.approx(1805.0)
    assert stats["documents_done"] == 1
    assert stats["documents_unfinished"] == 0


def test_end_of_window_read_is_retried_every_poll_until_it_answers(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    # Polls 1 to 360 read done. Poll 361, at the window's end (1800 s), and
    # poll 362 fail; poll 363, at 1810 s, answers.
    plugin.status_script = [("done", 1)] * 360 + [
        ("boom", 0),
        ("500", 0),
        ("done", 1),
    ]
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=5.0
        ),
    )
    stats = backend.ingest_rounds(_segments(1))
    assert not stats.get("error")
    assert stats["status_poll_failures"] == 2
    assert stats["barrier_polls"] == 363
    assert stats["barrier_wait_s"] == pytest.approx(1810.0)
    assert stats["documents_done"] == 1


def test_end_of_window_read_unanswered_for_the_grace_is_memory_error(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    # The first poll reads "queued"; every later read fails with the process
    # alive.
    plugin.status_script = [("queued", 0)] + [("boom", 0)] * 10_000
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=7.0
        ),
    )
    with pytest.raises(
        MemoryBackendError,
        match="server alive but not answering status reads for 120 s",
    ):
        backend.ingest_rounds(_segments(1))
    stats = backend.stats()
    # The window ends at 1800 s; the failed reads there are retried every 7 s,
    # and the last attempt is made exactly 120 s after the window's end.
    assert stats["barrier_wait_s"] == pytest.approx(1920.0)
    assert stats["documents_unfinished"] == 0


def test_end_of_window_reads_without_a_status_for_the_grace_is_memory_error(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    # The first poll reads "queued"; every later read answers 2xx with no
    # system.status, so the window and the grace reads are all unreadable.
    plugin.status_script = [("queued", 0)] + [("nosystem", 0)] * 10_000
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=7.0
        ),
    )
    with pytest.raises(
        MemoryBackendError,
        match="server alive but not answering status reads for 120 s",
    ):
        backend.ingest_rounds(_segments(1))
    stats = backend.stats()
    # The same timing as the grace test above: the last attempt is made exactly
    # 120 s after the window's end, and every read after the first one failed.
    assert stats["barrier_wait_s"] == pytest.approx(1920.0)
    assert stats["status_poll_failures"] == stats["barrier_polls"] - 1
    assert stats["documents_unfinished"] == 0


def test_dead_server_during_the_end_of_window_grace_fails_at_once(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("queued", 0)] + [("boom", 0)] * 10_000
    # Polls 361 (1800 s) and 362 (1805 s) fail with the process alive; the
    # process is dead at poll 363 (1810 s), which reads nothing.
    plugin.server.die_after_checks = 362
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=5.0
        ),
    )
    with pytest.raises(MemoryBackendError, match="local server process is not running"):
        backend.ingest_rounds(_segments(1))
    assert len(plugin.status_calls) == 362
    assert backend.stats()["status_poll_failures"] == 361


def test_dead_server_after_a_failed_poll_fails_at_once(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("boom", 0)] * 10_000
    # The first check passes and its read fails; the second check finds the
    # process dead, so no further read follows.
    plugin.server.die_after_checks = 1
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="local server process is not running"):
        backend.ingest_rounds(_segments(1))
    assert len(plugin.status_calls) == 1
    assert backend.stats()["status_poll_failures"] == 1


def test_refused_status_is_memory_error_at_once(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("401", 0)]
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="refused"):
        backend.ingest_rounds(_segments(1))
    stats = backend.stats()
    assert stats["barrier_polls"] == 1
    assert stats["status_poll_failures"] == 0


class _CannedResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_CannedResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _urllib_answer(monkeypatch, answer: Any) -> Any:
    """Run the default status fetcher against a canned response or error."""

    class _Opener:
        def open(self, request, timeout):
            if isinstance(answer, BaseException):
                raise answer
            return answer

    monkeypatch.setattr(smb.urllib.request, "build_opener", lambda *_: _Opener())
    return smb._urllib_status_fetcher("http://127.0.0.1:1/x", headers={}, timeout=1.0)


def test_default_fetcher_reports_an_unreadable_body_as_none(monkeypatch) -> None:
    html = _CannedResponse(b"<html>not json</html>")
    assert _urllib_answer(monkeypatch, html) == (200, None)
    assert _urllib_answer(monkeypatch, _CannedResponse(b"")) == (200, None)


def test_default_fetcher_parses_a_json_object_and_reports_http_errors(
    monkeypatch,
) -> None:
    body = _CannedResponse(b'{"system": {"status": "done"}, "memories": []}')
    assert _urllib_answer(monkeypatch, body) == (
        200,
        {"system": {"status": "done"}, "memories": []},
    )
    error = smb.urllib.error.HTTPError(
        "http://127.0.0.1:1/x", 404, "Not Found", {}, None
    )
    assert _urllib_answer(monkeypatch, error) == (404, {})


def test_document_missing_after_a_saved_stop_is_memory_error(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("404", 0)]
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="although a Stop of it was saved"):
        backend.ingest_rounds(_segments(1))
    assert backend.stats()["captures"] == 1


def test_dead_server_is_memory_error_before_any_status_read(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.server.die_after_checks = 0
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="local server process is not running"):
        backend.ingest_rounds(_segments(1))
    assert plugin.status_calls == []


def test_server_death_mid_window_fails_on_the_next_poll(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("queued", 0)] * 100
    plugin.server.die_after_checks = 2
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="local server process is not running"):
        backend.ingest_rounds(_segments(1))
    assert len(plugin.status_calls) == 2
    assert backend.stats()["documents_unfinished"] == 0


def test_second_stage_holds_its_own_window_on_the_same_document(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path, barrier_timeout_s=3600.0, poll_interval_s=5.0
        ),
    )
    backend.ingest_rounds(_segments(1))
    second = [
        dict(segment, round_id="S2-" + segment["round_id"])
        for segment in _segments(2)[1:]
    ]
    stats = backend.ingest_rounds(second)
    # The second stage's Stop posts the same document id; its window is not
    # shortened by the first stage's done status.
    assert stats["barrier_waits"] == 2
    assert stats["barrier_wait_s"] == pytest.approx(3600.0)
    assert stats["documents_done"] == 2


def test_round_cap_per_run(tmp_path: Path) -> None:
    resolved = _resolved(tmp_path)
    capped = dataclasses.replace(
        resolved, limits=dataclasses.replace(resolved.limits, max_rounds_per_run=2)
    )
    backend = _backend(tmp_path, FakePlugin(), resolved=capped)
    with pytest.raises(MemoryBackendError, match="round cap per run"):
        backend.ingest_rounds(_segments(3))
    assert backend.stats()["cap_exceeded"] is True


# -- recall ---------------------------------------------------------------------


def test_recall_returns_profile_and_recall_blocks_verbatim(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(7))
    memory = backend.recall("what is fact number 6", probe_id="P1")
    assert len(memory.chunks) == 2
    assert memory.chunks[0].startswith("<supermemory-context>")
    assert memory.chunks[1].startswith("<supermemory-recall>")
    assert memory.item_count == 7
    diag = memory.diagnostics
    assert diag["backend"] == "supermemory"
    assert diag["profile_items"] == 5
    assert diag["recall_items"] == 2
    assert diag["container_tag"] == "memroi_sm_tok12345_S1"
    assert diag["document_status"] == "done"
    assert diag["document_memories"] == 1
    assert diag["barrier_outcome"] == "done"
    fork_calls = [
        call
        for call in plugin.calls
        if call["payload"].get("session_id") == "P1-tok12345-fork"
    ]
    assert [call["entry"] for call in fork_calls] == ["session-start.js", "recall.js"]
    # UserPromptSubmit waits longer than the plugin's own 60 s recall timeout.
    assert fork_calls[1]["timeout"] == 75.0
    assert all(call["env"]["HOME"].endswith("home_fork") for call in fork_calls)
    assert fork_calls[1]["payload"]["prompt"] == "what is fact number 6"
    # A probe never writes memory.
    assert not [c for c in fork_calls if c["entry"] == "flush.js"]


def test_recall_budget_drops_whole_blocks(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.budget_tokens = 40
    backend.ingest_rounds(_segments(7))
    memory = backend.recall("query long enough", probe_id="P1")
    assert memory.omitted_count >= 1
    assert memory.tokens <= 40


def test_returned_count_counts_items_left_after_the_budget_cut(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(7))
    full = backend.recall("what is fact number 6", probe_id="P1")
    assert full.diagnostics["selected_indices"] == [0, 1]
    assert len(full.chunks) == 2
    # A budget that cannot hold both blocks whole: single items go,
    # the blocks themselves do not vanish whole.
    recall_tokens = sab.token_count(full.chunks[1])
    assert sab.token_count(full.chunks[0]) > recall_tokens
    backend.budget_tokens = recall_tokens
    memory = backend.recall("what is fact number 6", probe_id="P2")
    diag = memory.diagnostics
    # profile_items / recall_items stay pre-packing diagnostics, as emitted.
    assert diag["profile_items"] == 5
    assert diag["recall_items"] == 2
    assert memory.tokens <= recall_tokens
    assert memory.omitted_count >= 1
    delivered = sum(smb.count_memory_items(chunk) for chunk in memory.chunks)
    assert diag["returned_count"] == delivered == memory.item_count
    assert 0 < delivered < 7


def test_recall_empty_memory_is_not_an_error(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    memory = backend.recall("nothing stored yet", probe_id="P0")
    assert memory.text == ""
    assert memory.item_count == 0


def test_recall_unavailable_with_nothing_injected_is_memory_error(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(1))
    plugin.profile_unavailable = True
    with pytest.raises(MemoryBackendError, match="unavailable"):
        backend.recall("query long enough", probe_id="P1")
    assert backend.stats()["fork_errors"]


def test_recall_not_active_is_memory_error(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    plugin.not_active = True
    with pytest.raises(MemoryBackendError, match="not active"):
        backend.recall("query long enough", probe_id="P1")


def test_stats_delta_and_close_drop_key(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    before = backend.stats()
    backend.ingest_rounds(_segments(2))
    row = backend.stats_delta(before)
    assert row["captures"] == 2
    assert row["extraction_calls"] == 2
    assert row["extraction_cost_usd"] == pytest.approx(0.002)
    assert row["metering_complete"] is True
    backend.close()
    assert backend._api_key is None


# -- runner -----------------------------------------------------------------------


def _offline_config(tmp_path: Path, plugin: FakePlugin) -> dict[str, Any]:
    config = runner.load_config(MINI_CONFIG)
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        workers=1,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    for prefix in ("mem0", "ledgermind", "reme"):
        config.pop(f"_{prefix}_config", None)
        config[f"{prefix}_file"] = None
        config[f"{prefix}_file_sha256"] = ""
        config[f"{prefix}_config_digest"] = ""
        config[prefix] = {}
    config["out_dir"] = str(tmp_path / "out")
    config["arms"] = ["supermemory"]
    resolved = _resolved(tmp_path)
    config["_supermemory_config"] = resolved

    def factory(resolved_config, **kwargs):
        return smb.SupermemoryBackend(
            resolved_config,
            hook_runner=plugin.hook_runner,
            status_fetcher=plugin.status_fetcher,
            search_fetcher=plugin.search_fetcher,
            sleep_fn=lambda _s: None,
            **kwargs,
        )

    def server_factory(resolved_config, **kwargs):
        plugin.server_kwargs = dict(kwargs)
        return plugin.server

    config["_supermemory_backend_factory"] = factory
    config["_supermemory_server_factory"] = server_factory
    shipped = runner.load_config(
        ROOT / "configs" / "scenarios" / "all-supermemory.json"
    )
    config["supermemory_file_sha256"] = shipped["supermemory_file_sha256"]
    config["supermemory_config_digest"] = shipped["supermemory_config_digest"]
    config["supermemory_plugin_sha256"] = shipped["supermemory_plugin_sha256"]
    config["supermemory"] = dict(shipped["supermemory"])
    runner.validate_config(config)
    return config


def test_offline_validation_requires_backend_seam(tmp_path: Path) -> None:
    plugin = FakePlugin()
    config = _offline_config(tmp_path, plugin)
    config.pop("_supermemory_backend_factory")
    with pytest.raises(SessionActionError, match="supermemory arm requires live mode"):
        runner.validate_config(config)


def test_shipped_scenario_loads_supermemory_block() -> None:
    shipped = runner.load_config(
        ROOT / "configs" / "scenarios" / "all-supermemory.json"
    )
    assert shipped["arms"] == ["supermemory"]
    block = shipped["supermemory"]
    assert block["plugin"]["package"] == "codex-supermemory"
    assert block["plugin"]["version"] == "1.2.1"
    assert block["part2_format"] == "clean_split"
    assert block["metering"]["status"] == "metered_proxy"
    assert block["topology"] == "local_server"
    assert block["server"]["version"] == "0.0.9"
    assert block["metering"]["memory_reasoning_effort"] == "minimal"
    assert block["server"]["ingest_concurrency"] == 12
    assert block["server"]["embedding_ram_limit"] == "2gb"
    assert block["limits"]["stage_deadline_s"] == 1800
    assert block["limits"]["user_prompt_hook_timeout_s"] == 75
    assert any("stage barrier" in item for item in block["deviations"])
    assert any(
        "SUPERMEMORY_INGEST_CONCURRENCY=12" in item for item in block["deviations"]
    )
    assert any(
        "dreamingStatus" in item and "status=done" in item
        for item in block["deviations"]
    )
    assert len(shipped["supermemory_file_sha256"]) == 64


def test_runner_offline_full_run_with_real_backend_and_fake_plugin(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    config = _offline_config(tmp_path, plugin)
    families = runner._supermemory_families(runner.build_jobs(config)[0])
    expected = runner._supermemory_expected_captures(config, families)
    assert expected > 0

    runner.run(config)
    bundle_dir = Path(config["out_dir"]) / config["name"] / "supermemory"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    block = manifest["supermemory"]
    assert block["render_deviation"] == smb.SUPERMEMORY_RENDER_DEVIATION
    assert block["probe_read_path"] == "plugin_hook_fork_recall_plus_supermemory_tools"
    assert block["agent_tools"]["tools"] == ["search_memory"]
    assert block["continuous"]["probe_read_path"] == "plugin_hook_fork_recall_plus_supermemory_tools"
    for contract in manifest["output_contracts_by_probe"].values():
        names = [tool["function"]["name"] for tool in contract["tools"]]
        assert names[-1] == "finish"
        assert "search_memory" in names
    assert block["continuous"]["expected_captures"] == expected
    assert block["continuous"]["part2_format"] == "clean_split"
    for family in block["continuous"]["families"]:
        assert family["container_tag"].startswith("memroi_sm_")
    assert "sm-local-key" not in json.dumps(manifest)
    assert block["server"]["started"]["binary_version"] == "0.0.9"
    assert plugin.server.started and plugin.server.closed
    assert plugin.server_kwargs["memory_reasoning_effort"] == "minimal"

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "metered_proxy"
    assert extraction["captures"] == expected
    assert extraction["extraction_calls"] == expected
    assert extraction["metering_complete"] is True
    assert extraction["family_errors"] == []
    costs = metrics["costs"]
    assert costs["memory_cost_status"] == "metered_proxy"
    assert costs["memory_cost_usd"] == pytest.approx(0.001 * expected)
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert probes and all(row["status"] != "memory_error" for row in probes)
    # Each probe read through its own fresh session, never through Stop.
    fork_sessions = {
        call["payload"]["session_id"]
        for call in plugin.calls
        if call["entry"] == "recall.js"
    }
    assert len(fork_sessions) == len(probes)


def test_capture_without_any_metered_call_is_metered_zero(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.server.proxy.bump = lambda calls=1: None  # memory LLM bypassed the proxy
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="metered zero"):
        backend.ingest_rounds(_segments(2))
    assert backend.stats()["metering_complete"] is False


def test_broken_proxy_snapshot_fails_loud(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    plugin.server.proxy.broken = True
    with pytest.raises(MemoryBackendError, match="snapshot unavailable"):
        backend.ingest_rounds(_segments(1))


def test_recall_books_search_time_llm_calls(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(2))
    before = backend.stats()
    plugin.server.proxy.bump(3)  # e.g. late dreaming / search-time calls
    backend.recall("query long enough", probe_id="P1")
    assert backend.stats_delta(before)["extraction_calls"] == 3


# -- local server -------------------------------------------------------------------


class FakeProcess:
    def __init__(self, lines: list[str], exit_code: int | None = None) -> None:
        import io

        self.stdout = io.StringIO("".join(line + "\n" for line in lines))
        self._exit_code = exit_code
        self.terminated = False

    def poll(self) -> int | None:
        return self._exit_code if not self.terminated else 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


_BANNER = [
    "",
    "\x1b[1m╭────────────────────────────────────────────╮\x1b[0m",
    "│  → supermemory ready                        │",
    "│                                             │",
    "│  url       http://localhost:41234           │",
    "│  database  encrypted local storage (/x)     │",
    "│  api key   sm_abcDEF123_xyz                 │",
    "╰────────────────────────────────────────────╯",
    "  every request needs this key: Authorization: Bearer <api key>",
]


def test_banner_parsing_boxed_and_plain() -> None:
    assert sms.parse_ready_banner(_BANNER) == "sm_abcDEF123_xyz"
    plain = [
        "  → supermemory ready",
        "    url      http://localhost:1",
        "    api key  sm_k1",
    ]
    assert sms.parse_ready_banner(plain) == "sm_k1"
    assert sms.parse_ready_banner(["    api key  sm_k1"]) is None


def _server_config(tmp_path: Path) -> tuple[smb.ResolvedSupermemoryConfig, Path]:
    binary = tmp_path / "bin" / "supermemory-server"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"fake server binary")
    (binary.parent / "supermemory-server.version").write_text(
        "0.0.9\n", encoding="utf-8"
    )
    resolved = dataclasses.replace(
        _resolved(tmp_path),
        server_binary=str(binary),
        server_binary_sha256={"linux-x64": smb.sha256_file(binary)},
        server_model_cache_dir=str(tmp_path / "models"),
        llm_base_url="https://upstream.invalid/v1",
    )
    return resolved, binary


def test_local_server_starts_with_metered_llm_slot(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "provider-secret")
    monkeypatch.setenv("LEDGERMIND_INFERENCE_TOKEN", "emb-test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-leak")
    resolved, binary = _server_config(tmp_path)
    launched: dict[str, Any] = {}

    def factory(argv, *, env, cwd):
        launched.update(argv=list(argv), env=dict(env), cwd=cwd)
        return FakeProcess(_BANNER)

    server = sms.SupermemoryLocalServer(
        resolved,
        workdir=tmp_path / "work",
        run_token="tok12345",
        memory_reasoning_effort="minimal",
        process_factory=factory,
        port_probe=lambda _port: True,
        platform_label="linux-x64",
        sleep_fn=lambda _s: None,
    )
    try:
        server.start()
        assert server.api_key == "sm_abcDEF123_xyz"
        assert server.base_url == f"http://127.0.0.1:{server.port}"
        env = launched["env"]
        assert launched["argv"] == [str(binary)]
        assert env["OPENAI_BASE_URL"] == server.proxy.host_base_url
        assert env["OPENAI_API_KEY"] == server.proxy.client_api_key
        assert env["OPENAI_MODEL"] == "muse-ember-1.1"
        assert env["SUPERMEMORY_EMBEDDING_PROVIDER"] == "openai-compatible"
        assert env["SUPERMEMORY_EMBEDDING_BASE_URL"] == server.proxy.host_base_url
        assert env["SUPERMEMORY_EMBEDDING_API_KEY"] == server.proxy.client_api_key
        assert env["SUPERMEMORY_EMBEDDING_MODEL"] == "nemotron-3-embed-1b-bf16"
        assert env["SUPERMEMORY_EMBEDDING_DIMENSIONS"] == "1536"
        assert env["SUPERMEMORY_HOST"] == "127.0.0.1"
        assert env["SUPERMEMORY_DATA_DIR"] == str(server.data_dir)
        assert env["SUPERMEMORY_DISABLE_TELEMETRY"] == "1"
        assert env["SUPERMEMORY_NO_UPDATE_CHECK"] == "1"
        assert "provider-secret" not in json.dumps(env)
        assert "emb-test-key" not in json.dumps(env)
        assert "ANTHROPIC_API_KEY" not in env
        assert (server.data_dir / "models").is_symlink()
        manifest = server.manifest()
        assert manifest["binary_version"] == "0.0.9"
        assert manifest["memory_reasoning_effort"] == "minimal"
        assert server.proxy_baseline0["llm_calls"] == 0
    finally:
        server.close()
    log = server.log_path.read_text(encoding="utf-8")
    assert "sm_abcDEF123_xyz" not in log
    assert server.api_key is None


def test_local_server_rejects_binary_mismatch(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "provider-secret")
    resolved, binary = _server_config(tmp_path)
    binary.write_bytes(b"another build")
    server = sms.SupermemoryLocalServer(
        resolved,
        workdir=tmp_path / "work",
        run_token="tok12345",
        process_factory=lambda *a, **k: pytest.fail("must not start"),
        platform_label="linux-x64",
    )
    with pytest.raises(SessionActionError, match="sha256 mismatch"):
        server.start()


def test_local_server_rejects_other_installed_version(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "provider-secret")
    resolved, binary = _server_config(tmp_path)
    (binary.parent / "supermemory-server.version").write_text(
        "0.0.8\n", encoding="utf-8"
    )
    server = sms.SupermemoryLocalServer(
        resolved,
        workdir=tmp_path / "work",
        run_token="tok12345",
        platform_label="linux-x64",
    )
    with pytest.raises(SessionActionError, match="not the pinned 0.0.9"):
        server.start()


def test_local_server_exit_before_ready_fails(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "provider-secret")
    resolved, _binary = _server_config(tmp_path)
    server = sms.SupermemoryLocalServer(
        resolved,
        workdir=tmp_path / "work",
        run_token="tok12345",
        process_factory=lambda argv, *, env, cwd: FakeProcess(["boom"], exit_code=1),
        port_probe=lambda _port: True,
        platform_label="linux-x64",
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(SessionActionError, match="exited with code 1"):
        server.start()
    assert server.closed


class _EnvProxy:
    host_base_url = "http://127.0.0.1:9999/v1"
    client_api_key = "client-key"


def test_server_env_sets_the_vendor_knobs_from_config(tmp_path: Path) -> None:
    resolved = _resolved(tmp_path)
    server = sms.SupermemoryLocalServer(
        resolved, workdir=tmp_path / "srv", run_token="tok12345"
    )
    server.port = 6767
    env = server._server_env(_EnvProxy())
    assert env["SUPERMEMORY_INGEST_CONCURRENCY"] == "12"
    assert env["SUPERMEMORY_EMBEDDING_RAM_LIMIT"] == "2gb"
    knobs = server.manifest()["vendor_knobs"]
    assert knobs["SUPERMEMORY_INGEST_CONCURRENCY"]["set"] == 12
    assert knobs["SUPERMEMORY_INGEST_CONCURRENCY"]["vendor_default"] == 2
    assert knobs["SUPERMEMORY_EMBEDDING_RAM_LIMIT"]["set"] == "2gb"
    assert knobs["SUPERMEMORY_EMBEDDING_RAM_LIMIT"]["vendor_default"] == "1gb"
    assert knobs["SUPERMEMORY_INGEST_SLOT_TIMEOUT_MS"]["set"] is None


def test_server_env_keeps_vendor_defaults_when_keys_are_absent(
    tmp_path: Path,
) -> None:
    raw = _raw_template()
    del raw["server"]["ingest_concurrency"]
    del raw["server"]["embedding_ram_limit"]
    resolved = smb.validate_supermemory_config(
        raw, run_model="muse-ember-1.1", run_base_url="https://api.meta.ai/v1"
    )
    assert resolved.server_ingest_concurrency is None
    assert resolved.server_embedding_ram_limit is None
    server = sms.SupermemoryLocalServer(
        resolved, workdir=tmp_path / "srv", run_token="tok12345"
    )
    server.port = 6767
    env = server._server_env(_EnvProxy())
    assert "SUPERMEMORY_INGEST_CONCURRENCY" not in env
    assert "SUPERMEMORY_EMBEDDING_RAM_LIMIT" not in env
    knobs = server.manifest()["vendor_knobs"]
    assert knobs["SUPERMEMORY_INGEST_CONCURRENCY"]["set"] is None
    assert knobs["SUPERMEMORY_EMBEDDING_RAM_LIMIT"]["set"] is None


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("ingest_concurrency", 0, "server.ingest_concurrency"),
        ("ingest_concurrency", "12", "server.ingest_concurrency"),
        ("embedding_ram_limit", 2, "server.embedding_ram_limit"),
    ],
)
def test_server_vendor_knobs_are_validated(key: str, value: Any, match: str) -> None:
    raw = _raw_template()
    raw["server"][key] = value
    with pytest.raises(SessionActionError, match=match):
        smb.validate_supermemory_config(raw, run_model="m", run_base_url="https://x/v1")


def test_over_budget_blocks_lose_items_not_whole_blocks() -> None:
    from harness.supermemory_backend import fit_blocks_by_item
    from harness.session_action_baselines import token_count

    profile = "<supermemory-context>\nRecalled memory.\n\n[Memory Profile]\n" + "\n".join(
        f"{i}. ◪ profile fact number {i} " + "x" * 40 for i in range(1, 6)
    ) + "\n</supermemory-context>"
    recall = "<supermemory-recall>\n◪ Recalled:\n" + "\n".join(
        f"- ◪ recalled memory {i} " + "y" * 40 for i in range(1, 6)
    ) + "\n</supermemory-recall>"
    whole, dropped = fit_blocks_by_item([profile, recall], 10_000)
    assert whole == [profile, recall] and dropped == 0
    budget = token_count(profile + "\n\n" + recall) - 20
    fitted, dropped = fit_blocks_by_item([profile, recall], budget)
    assert dropped >= 1
    assert len(fitted) == 2
    assert token_count("\n\n".join(fitted)) <= budget
    assert "recalled memory 1 " in fitted[1]
    assert "recalled memory 5 " not in fitted[1]
    assert fitted[0] == profile
    assert fitted[1].startswith("<supermemory-recall>") and fitted[1].endswith("</supermemory-recall>")


def test_barrier_exits_early_when_dreaming_status_becomes_done(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [
        ("done", "dreaming", 0),
        ("done", "dreaming", 1),
        ("done", "done", 2),
        ("done", "done", 2),
        ("done", "done", 2),
    ]
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path,
            stage_deadline_s=1800.0,
            barrier_timeout_s=3600.0,
            poll_interval_s=5.0,
            settle_s=10.0,
        ),
    )
    stats = backend.ingest_rounds(_segments(1))
    assert stats["documents_done"] == 1
    assert stats["documents_unfinished"] == 0
    assert stats["barrier_polls"] == 5
    assert stats["barrier_wait_s"] < 60.0


def test_barrier_exits_early_on_failed_with_dreaming_status(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("failed", "done", 0)]
    backend = _backend(
        tmp_path,
        plugin,
        resolved=_resolved_barrier(
            tmp_path,
            stage_deadline_s=1800.0,
            barrier_timeout_s=3600.0,
            poll_interval_s=5.0,
            settle_s=10.0,
        ),
    )
    stats = backend.ingest_rounds(_segments(1))
    assert stats["documents_failed"] == 1
    assert stats["barrier_polls"] == 1
    assert stats["barrier_wait_s"] < 20.0


def test_server_env_omits_embedding_when_section_absent(tmp_path: Path) -> None:
    raw = _raw_template()
    del raw["embedding"]
    resolved = smb.validate_supermemory_config(
        raw, run_model="muse-ember-1.1", run_base_url="https://api.meta.ai/v1"
    )
    server = sms.SupermemoryLocalServer(
        resolved, workdir=tmp_path / "srv", run_token="tok12345"
    )
    server.port = 6767
    env = server._server_env(_EnvProxy())
    assert "SUPERMEMORY_EMBEDDING_PROVIDER" not in env


def test_embedding_dimensions_above_hnsw_cap_rejected() -> None:
    raw = _raw_template()
    raw["embedding"]["dimensions"] = 2048
    with pytest.raises(SessionActionError, match="pgvector HNSW cap"):
        smb.validate_supermemory_config(raw, run_model="m", run_base_url="https://x/v1")


def test_probe_tools_search_memory_unclipped_and_metered(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(2))

    long_fact = "A" * 450 + " tail-marker-unclipped"
    plugin.search_script = [
        (
            200,
            {
                "results": [
                    {
                        "id": "mem-long",
                        "chunk": long_fact,
                        "similarity": 0.91234,
                        "title": "Design note",
                        "metadata": {"filepath": "docs/spec.md"},
                        "updatedAt": "2026-01-01T00:00:00Z",
                        "resultType": "chunk",
                    }
                ]
            },
        ),
        (200, {"results": []}),
    ]
    before = backend.stats()
    plugin.server.proxy.bump(2)
    tools = backend.probe_tools()
    assert [d["function"]["name"] for d in tools.definitions] == ["search_memory"]

    content, is_error = tools.call(
        "search_memory",
        {
            "query": "design note",
            "limit": "5",
            "containerTag": backend.container_tag,
        },
    )
    assert is_error is False
    parsed = json.loads(content)
    assert parsed["container_tag"] == backend.container_tag
    assert parsed["count"] == 1
    assert parsed["results"][0]["text"] == long_fact
    assert parsed["results"][0]["title"] == "Design note"
    assert parsed["results"][0]["filepath"] == "docs/spec.md"
    assert parsed["results"][0]["score"] == 0.9123

    assert len(plugin.search_calls) == 1
    req = plugin.search_calls[0]
    assert req["url"].endswith(f"/ns/{backend.container_tag}/search")
    assert req["payload"] == {
        "query": "design note",
        "limit": 5,
        "searchMode": "hybrid",
    }

    empty_out, empty_err = tools.call("search_memory", {"query": "absent"})
    assert empty_err is False
    assert "No matching memories" in empty_out

    delta = backend.stats_delta(before)
    assert delta["mcp_tool_calls"] == 2
    assert delta["mcp_tool_errors"] == 0
    assert delta["mcp_tool_limit_hits"] == 0
    assert delta["extraction_calls"] == 2


def test_probe_tools_search_memory_validation_errors_and_limit(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    tools = backend.probe_tools()

    for bad_args in (
        {"query": "   "},
        {"query": "ok", "limit": 0},
        {"query": "ok", "limit": True},
        {"query": "ok", "containerTag": "wrong-container"},
        {"query": "ok", "containerTag": 123},
    ):
        _msg, is_err = tools.call("search_memory", bad_args)
        assert is_err is True
    assert len(plugin.search_calls) == 0

    plugin.search_script = [(500, {})]
    with pytest.raises(MemoryBackendError, match="HTTP 500"):
        tools.call("search_memory", {"query": "trigger 500"})

    plugin.server.closed = True
    with pytest.raises(MemoryBackendError, match="not running"):
        tools.call("search_memory", {"query": "dead server"})
    plugin.server.closed = False

    tools.note_limit_hit()

    stats = backend.stats()
    assert stats["mcp_tool_errors"] == 7
    assert stats["mcp_tool_limit_hits"] == 1


def test_runner_supermemory_agent_invokes_search_memory_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = FakePlugin()
    config = _offline_config(tmp_path, plugin)

    original_factory = runner.create_chat_provider

    class _ToolUsingProvider:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.records = inner.records

        def act(self, messages, *, task_id=None, step=None, output_contract=None):
            if step == 1 and len(messages) == 2:
                record = {
                    "task_id": task_id,
                    "step": step,
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "cached_tokens": 0,
                    "cost_usd": 0.0001,
                }
                self.records.append(record)
                return {
                    "action": "search_memory",
                    "summary": "search supermemory",
                    "parameters": [
                        {"name": "query", "value": "fact number 0"},
                        {"name": "limit", "value": "3"},
                    ],
                }
            return self._inner.act(
                messages,
                task_id=task_id,
                step=step,
                output_contract=output_contract,
            )

    monkeypatch.setattr(
        runner,
        "create_chat_provider",
        lambda *a, **kw: _ToolUsingProvider(original_factory(*a, **kw)),
    )
    runner.run(config)

    bundle_dir = Path(config["out_dir"]) / config["name"] / "supermemory"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert extraction["mcp_tool_calls"] == len(probes)
    assert extraction["mcp_tool_errors"] == 0
    assert len(plugin.search_calls) == len(probes)
    assert all(row["memory_tool_call_count"] == 1 for row in probes)
