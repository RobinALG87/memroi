"""Offline tests for the Graphiti arm (no FalkorDB, no network).

The live client (graphiti-core + the MCP server's own factories) is
replaced by a fake through the backend's ``client_factory`` seam; the
metering proxy by a fake with ``snapshot()``. The runner test drives
the canonical runner on the mini config end to end with those seams.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import hashlib
import json
import logging
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from harness import graphiti_backend as gb  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

GRAPHITI_JSON = ROOT / "configs" / "graphiti.json"
MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"
RUN_URL = "https://api.meta.ai/v1"
RUN_MODEL = "muse-ember-1.1"
COST_PER_EPISODE = 0.002


def _raw() -> dict[str, Any]:
    return json.loads(GRAPHITI_JSON.read_text(encoding="utf-8"))


def _resolved(**overrides: Any) -> gb.ResolvedGraphitiConfig:
    raw = _raw()
    for dotted, value in overrides.items():
        section, key = dotted.split(".")
        raw[section][key] = value
    return gb.validate_graphiti_config(raw, run_base_url=RUN_URL, run_model=RUN_MODEL)


class FakeMeter:
    """Counts one LLM call and one embedding per episode/search."""

    def __init__(self) -> None:
        self.state = {
            "llm_calls": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_cached_tokens": 0,
            "llm_cost_usd": 0.0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
        }
        self.lock = threading.Lock()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.state)

    def charge(self, *, llm: bool) -> None:
        with self.lock:
            if llm:
                self.state["llm_calls"] += 3
                self.state["llm_prompt_tokens"] += 300
                self.state["llm_completion_tokens"] += 30
                self.state["llm_cost_usd"] += COST_PER_EPISODE
            self.state["embedding_calls"] += 1
            self.state["embedding_tokens"] += 10


class FakeClient:
    def __init__(self, meter: FakeMeter | None = None, *, metered: bool = True) -> None:
        self.meter = meter
        self.metered = metered
        self.episodes: list[dict[str, Any]] = []
        self.queries: list[str] = []
        self.fail_add = False
        self.fail_search = False
        self.closed = False
        self.facts: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        # Shipped embedding.dimensions (configs/graphiti.json).
        self.embedding_width_value = 2048
        self.width_probes = 0
        # (message, args) logged on graphiti-core's edge logger during add_episode.
        self.log_messages: list[tuple[str, tuple[Any, ...]]] = []
        # (message, args) logged at DEBUG on the temporal-date logger by add_episode.
        self.date_debug_messages: list[tuple[str, tuple[Any, ...]]] = []
        # Edges graphiti-core drops for an empty fact, counted by the LLM wrapper.
        self.empty_fact_edges = 0

    def add_episode(self, **kwargs: Any) -> dict[str, int]:
        if self.fail_add:
            raise RuntimeError("falkordb down")
        self.episodes.append(kwargs)
        for message, args in self.log_messages:
            logging.getLogger(gb.EDGE_TIMESTAMP_LOGGER).warning(message, *args)
        for message, args in self.date_debug_messages:
            logging.getLogger(gb.TEMPORAL_DATE_LOGGER).debug(message, *args)
        for _ in range(self.empty_fact_edges):
            gb._count_edge_warning_stat("edges_dropped_empty_fact")
        if self.meter is not None and self.metered:
            self.meter.charge(llm=True)
        return {"nodes": 2, "edges": 1}

    def embedding_width(self) -> int:
        self.width_probes += 1
        if self.meter is not None:
            self.meter.charge(llm=False)
        return self.embedding_width_value

    def search_facts(self, query: str, limit: int) -> list[dict[str, Any]]:
        if self.fail_search:
            raise RuntimeError("search broke")
        self.queries.append(query)
        if self.meter is not None:
            self.meter.charge(llm=False)
        if self.facts:
            return self.facts[:limit]
        return [
            {
                "fact": f"{ep['name']}: {ep['body'][:40]}",
                "valid_at": ep["reference_time"],
                "invalid_at": None,
            }
            for ep in self.episodes
        ][:limit]

    def search_nodes(self, query: str, limit: int) -> list[dict[str, Any]]:
        if self.nodes:
            return self.nodes[:limit]
        return [{"name": "memroi", "summary": "benchmark repository"}][:limit]

    def build_communities(self) -> int:
        return 1

    def close(self) -> None:
        self.closed = True


class LoopBackedClient(FakeClient):
    """Emits edge warnings from tasks on its own loop, as LiveGraphitiClient does.

    ``kind``: "timestamp" (WARNING on edge_operations), "valid_at" (WARNING on
    edge_operations), "empty_endpoint" (WARNING on edge_operations: one edge
    dropped), "empty_fact" (one edge dropped for an empty fact, counted by the
    counter itself, as the LLM wrapper does) or "debug_date" (DEBUG on
    temporal_edge_utils).
    """

    def __init__(self, warnings_per_episode: int, *, kind: str = "timestamp") -> None:
        super().__init__()
        self.warnings_per_episode = warnings_per_episode
        self.kind = kind
        self.loop = gb._LoopThread("fake-graphiti-loop")

    async def _emit_warnings(self, name: str) -> None:
        edge_logger = logging.getLogger(gb.EDGE_TIMESTAMP_LOGGER)
        date_logger = logging.getLogger(gb.TEMPORAL_DATE_LOGGER)

        async def one(index: int) -> None:
            await asyncio.sleep(0)
            if self.kind == "timestamp":
                edge_logger.warning(gb.EDGE_TIMESTAMP_WARNING, f"{name}-{index}")
            elif self.kind == "valid_at":
                edge_logger.warning(gb.EDGE_VALID_AT_WARNING)
            elif self.kind == "empty_endpoint":
                edge_logger.warning(gb.EDGE_EMPTY_ENDPOINT_WARNING)
            elif self.kind == "empty_fact":
                gb._count_edge_warning_stat("edges_dropped_empty_fact")
            else:
                date_logger.debug("Error parsing valid_at: %s", f"{name}-{index}")

        await asyncio.gather(*(one(i) for i in range(self.warnings_per_episode)))

    def add_episode(self, **kwargs: Any) -> dict[str, int]:
        self.episodes.append(kwargs)
        self.loop.run(self._emit_warnings(kwargs["name"]), 5.0)
        return {"nodes": 1, "edges": 1}

    def close(self) -> None:
        self.closed = True
        self.loop.stop()


class Guard:
    def __init__(self, max_reserves: int | None = None) -> None:
        self.reserved = 0
        self.cost = 0.0
        self.max_reserves = max_reserves

    def reserve(self) -> None:
        if self.max_reserves is not None and self.reserved >= self.max_reserves:
            raise RuntimeError("budget exhausted")
        self.reserved += 1

    def record_cost(self, usd: float) -> None:
        self.cost += usd


def _backend(
    client: FakeClient,
    *,
    resolved: gb.ResolvedGraphitiConfig | None = None,
    meter: FakeMeter | None = None,
    guard: Guard | None = None,
    budget: int = 4096,
    run_counter: dict[str, int] | None = None,
) -> gb.GraphitiBackend:
    return gb.GraphitiBackend(
        resolved or _resolved(),
        scenario_id="E2",
        budget_tokens=budget,
        run_token="tok12345",
        run_counter=run_counter,
        guard=guard,
        meter=meter,
        client_factory=lambda cfg, **kw: client,
    )


def _record(ordinal: int, *, ts: float | None = 1_780_000_000.0, tool: bool = True):
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": f"fix bug {ordinal}"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "shell"}}],
        },
    ]
    if tool:
        messages.append({"role": "tool", "content": "pytest output ..."})
    messages.append({"role": "assistant", "content": f"done {ordinal}"})
    if ts is not None:
        for offset, message in enumerate(messages):
            message["timestamp"] = ts + ordinal * 100 + offset
    return {"round_id": f"E2-r{ordinal}", "ordinal": ordinal, "messages": messages}


# -- config -------------------------------------------------------------------


def test_shipped_config_resolves_run_model_and_pins() -> None:
    resolved = _resolved()
    assert resolved.core_version == gb.GRAPHITI_CORE_VERSION == "0.32.0"
    assert resolved.mcp_version == gb.GRAPHITI_MCP_VERSION == "1.1.5"
    assert resolved.mcp_commit == "231ebdcf6409c7e9bcf57bea328108cd64297777"
    assert set(resolved.mcp_file_sha256) == set(gb._MCP_FILES)
    assert resolved.llm_model == RUN_MODEL
    assert resolved.llm_base_url == RUN_URL
    # MCP server defaults
    assert resolved.llm_temperature is None
    assert resolved.llm_max_tokens == 4096
    assert resolved.llm_structured_output_mode == "json_schema"
    assert resolved.semaphore_limit == 10
    assert resolved.max_facts == 10 and resolved.max_nodes == 10
    assert resolved.update_communities is False
    assert resolved.build_communities_after_stage is False
    assert resolved.db_port == 6379
    assert resolved.image_ref.startswith("falkordb/falkordb:v4.24.0@sha256:")


def test_redacted_dict_holds_references_never_secret_values(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "sk-super-secret")
    monkeypatch.setenv("FALKORDB_PASSWORD", "db-secret")
    dumped = json.dumps(_resolved().redacted_dict())
    assert "sk-super-secret" not in dumped
    assert "db-secret" not in dumped
    assert '"api_key_env": "MODEL_API_KEY"' in dumped
    assert '"password_env": "FALKORDB_PASSWORD"' in dumped


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda raw: raw.update(extra=1), "unknown keys"),
        (lambda raw: raw["graphiti_core"].update(version="0.32.1"), "adapter pin"),
        (lambda raw: raw["mcp_server"].update(version="2.0.0"), "adapter pin"),
        (
            lambda raw: raw["mcp_server"]["file_sha256"].update(
                {"src/config/schema.py": "nope"}
            ),
            "sha256",
        ),
        (
            lambda raw: raw["mcp_server"]["file_sha256"].pop("config/config.yaml"),
            "pin exactly",
        ),
        (lambda raw: raw["database"].update(provider="neo4j"), "falkordb"),
        (lambda raw: raw["llm"].update(structured_output_mode="tools"), "structured"),
        (lambda raw: raw["recall"].update(max_facts=0), "max_facts"),
        (
            lambda raw: raw["llm"].update(api_key_env=None, api_key_token_file=None),
            "api_key",
        ),
    ],
)
def test_config_rejects_bad_values(mutate, message) -> None:
    raw = copy.deepcopy(_raw())
    mutate(raw)
    with pytest.raises(SessionActionError, match=message):
        gb.validate_graphiti_config(raw, run_base_url=RUN_URL, run_model=RUN_MODEL)


def test_config_requires_a_model_when_llm_model_is_null() -> None:
    with pytest.raises(SessionActionError, match="no model"):
        gb.validate_graphiti_config(_raw(), run_base_url=RUN_URL, run_model=None)


# -- rendering ------------------------------------------------------------------


def test_render_episode_keeps_dialogue_and_real_time() -> None:
    episode = gb.render_episode(_record(3))
    assert episode is not None
    assert episode.name == "E2-r3"
    assert episode.body == "user: fix bug 3\nassistant: done 3"
    assert episode.tool_messages_skipped == 2  # tool call + tool result
    assert episode.reference_time_source == "recorded"
    assert episode.reference_time == datetime.fromtimestamp(
        1_780_000_300.0, tz=timezone.utc
    )


def test_render_episode_logical_clock_without_timestamps() -> None:
    episode = gb.render_episode(_record(2, ts=None))
    assert episode is not None
    assert episode.reference_time_source == "logical"
    assert episode.reference_time == datetime.fromtimestamp(
        gb._LOGICAL_EPOCH + 120.0, tz=timezone.utc
    )


def test_render_episode_without_dialogue_is_none() -> None:
    record = {
        "round_id": "E2-r1",
        "ordinal": 1,
        "messages": [{"role": "tool", "content": "x"}],
    }
    assert gb.render_episode(record) is None


def test_group_id_is_safe_for_graphiti_and_falkordb() -> None:
    group = gb.group_id_for("tok", "scenario E2/p.1")
    assert group == "memroi-tok-scenario_E2_p_1"


# -- ingest -----------------------------------------------------------------------


def test_ingest_writes_one_episode_per_round_in_order_and_settles_cost() -> None:
    meter = FakeMeter()
    client = FakeClient(meter)
    guard = Guard()
    backend = _backend(client, meter=meter, guard=guard)
    result = backend.ingest_rounds([_record(1), _record(2)])
    assert result == {"episodes": 2}
    assert [ep["name"] for ep in client.episodes] == ["E2-r1", "E2-r2"]
    assert client.episodes[0]["reference_time"] < client.episodes[1]["reference_time"]
    assert client.episodes[0]["source_description"] == "coding agent conversation"
    assert guard.reserved == 2
    assert guard.cost == pytest.approx(2 * COST_PER_EPISODE)
    stats = backend.stats()
    assert stats["episodes"] == 2
    assert stats["extraction_calls"] == 6
    assert stats["tool_messages_skipped"] == 4
    assert stats["nodes_written"] == 4 and stats["edges_written"] == 2
    assert stats["group_id"] == "memroi-tok12345-E2"


def test_ingest_rejects_duplicate_round_ids() -> None:
    backend = _backend(FakeClient())
    backend.ingest_rounds([_record(1)])
    with pytest.raises(MemoryBackendError, match="duplicate"):
        backend.ingest_rounds([_record(1)])


def test_ingest_skips_dialogue_free_records_without_reserving() -> None:
    guard = Guard()
    client = FakeClient()
    backend = _backend(client, guard=guard)
    empty = {"round_id": "E2-r9", "ordinal": 9, "messages": []}
    assert backend.ingest_rounds([empty]) == {"episodes": 0}
    assert guard.reserved == 0
    assert backend.stats()["empty_records"] == 1


def test_ingest_failure_is_memory_backend_error() -> None:
    client = FakeClient()
    client.fail_add = True
    backend = _backend(client)
    with pytest.raises(MemoryBackendError, match="add_episode failed"):
        backend.ingest_rounds([_record(1)])
    assert "falkordb down" in backend.stats()["error"]


def test_family_and_run_episode_caps() -> None:
    resolved = _resolved(**{"limits.max_episodes_per_family": 1})
    backend = _backend(FakeClient(), resolved=resolved)
    backend.ingest_rounds([_record(1)])
    with pytest.raises(MemoryBackendError, match="per family"):
        backend.ingest_rounds([_record(2)])
    assert backend.stats()["cap_exceeded"] is True

    resolved = _resolved(**{"limits.max_episodes_per_run": 1})
    counter = {"episodes": 1}
    other = _backend(FakeClient(), resolved=resolved, run_counter=counter)
    with pytest.raises(MemoryBackendError, match="per run"):
        other.ingest_rounds([_record(1)])


def test_budget_guard_rejection_is_memory_backend_error() -> None:
    backend = _backend(FakeClient(), guard=Guard(max_reserves=0))
    with pytest.raises(MemoryBackendError, match="budget guard"):
        backend.ingest_rounds([_record(1)])


def test_unmetered_episode_is_refused() -> None:
    meter = FakeMeter()
    backend = _backend(FakeClient(meter, metered=False), meter=meter)
    with pytest.raises(MemoryBackendError, match="no LLM call"):
        backend.ingest_rounds([_record(1)])


def test_communities_built_after_stage_only_when_enabled() -> None:
    resolved = _resolved(**{"graphiti.build_communities_after_stage": True})
    backend = _backend(FakeClient(), resolved=resolved)
    backend.ingest_rounds([_record(1)])
    assert backend.stats()["community_builds"] == 1
    default = _backend(FakeClient())
    default.ingest_rounds([_record(1)])
    assert default.stats()["community_builds"] == 0


# -- recall -----------------------------------------------------------------------


def test_recall_returns_empty_because_graphiti_uses_mcp_tools() -> None:
    client = FakeClient()
    backend = _backend(client)
    backend.ingest_rounds([_record(1)])
    memory = backend.recall("fix the bug")
    assert client.queries == []
    assert memory.text == ""
    assert memory.chunks == []
    assert memory.item_count == 0
    assert memory.tokens == 0
    assert memory.diagnostics["probe_read_path"] == "mcp_tools_only"


def test_probe_tools_search_facts_and_nodes_and_settle_metering() -> None:
    meter = FakeMeter()
    client = FakeClient(meter)
    backend = _backend(client, meter=meter)
    backend.ingest_rounds([_record(1)])
    tools = backend.probe_tools()
    assert [d["function"]["name"] for d in tools.definitions] == [
        "search_memory_facts",
        "search_nodes",
    ]
    assert tools.max_calls == 8

    facts_text, facts_err = tools.call(
        "search_memory_facts", {"query": "fix the bug", "max_facts": "5"}
    )
    assert facts_err is False
    assert "FACTS and ENTITIES" in facts_text
    assert "FACT " in facts_text
    assert '"invalid_at": "Present"' in facts_text

    nodes_text, nodes_err = tools.call("search_nodes", {"query": "worker"})
    assert nodes_err is False
    assert "ENTITY " in nodes_text
    assert client.queries == ["fix the bug"]
    assert backend.stats()["embedding_calls"] == meter.snapshot()["embedding_calls"]

    empty_text, empty_err = tools.call("search_memory_facts", {"query": "   "})
    assert empty_err is True and "non-empty" in empty_text

    stats = backend.stats()
    assert stats["search_calls"] == 2
    assert stats["mcp_tool_calls"] == 3
    assert stats["mcp_tool_errors"] == 1
    tools.note_limit_hit()
    assert backend.stats()["mcp_tool_limit_hits"] == 1


def test_probe_tool_failure_is_memory_backend_error() -> None:
    client = FakeClient()
    backend = _backend(client)
    tools = backend.probe_tools()
    client.fail_search = True
    with pytest.raises(MemoryBackendError, match="search_memory_facts failed"):
        tools.call("search_memory_facts", {"query": "q"})


def test_stats_delta_is_additive() -> None:
    backend = _backend(FakeClient())
    before = backend.stats()
    backend.ingest_rounds([_record(1)])
    backend.recall("q")
    tools = backend.probe_tools()
    tools.call("search_memory_facts", {"query": "q"})
    tools.call("search_nodes", {"query": "q"})
    delta = backend.stats_delta(before)
    assert delta["episodes"] == 1
    assert delta["search_calls"] == 2
    assert delta["mcp_tool_calls"] == 2


# -- start check: embedding width ------------------------------------------------------


@pytest.mark.parametrize("width", [1536, 4096])
def test_embedding_width_mismatch_refuses_to_start(width) -> None:
    meter = FakeMeter()
    client = FakeClient(meter)
    client.embedding_width_value = width
    backend = _backend(client, meter=meter)
    with pytest.raises(SessionActionError, match="embedding.dimensions is 2048"):
        backend.prepare()
    assert client.closed is True
    assert client.episodes == []


@pytest.mark.parametrize("width", [1536, 4096])
def test_embedding_width_mismatch_runs_no_ingest(width) -> None:
    client = FakeClient()
    client.embedding_width_value = width
    backend = _backend(client)
    with pytest.raises(SessionActionError, match="embedding.dimensions is 2048"):
        backend.ingest_rounds([_record(1), _record(2)])
    assert client.episodes == []


def test_matching_embedding_width_is_probed_once_and_metered() -> None:
    meter = FakeMeter()
    client = FakeClient(meter)
    backend = _backend(client, meter=meter)
    backend.prepare()
    backend.prepare()
    assert client.width_probes == 1
    assert client.closed is False
    assert backend.stats()["embedding_calls"] == 1


def test_embedding_width_probe_failure_is_session_error() -> None:
    client = FakeClient()

    def broken() -> int:
        raise RuntimeError("embeddings route down")

    client.embedding_width = broken  # type: ignore[method-assign]
    backend = _backend(client)
    with pytest.raises(SessionActionError, match="width probe failed"):
        backend.prepare()
    assert client.closed is True


@pytest.mark.parametrize("raw_width", [4096, 2048])
def test_width_probe_reads_the_raw_vector_before_graphiti_core_slices_it(
    raw_width,
) -> None:
    embedder_module = pytest.importorskip("graphiti_core.embedder.openai")

    async def create(*, input: Any, model: str) -> Any:
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.5] * raw_width)])

    fake_openai = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    config = embedder_module.OpenAIEmbedderConfig(
        embedding_model="probe-model", embedding_dim=2048
    )
    embedder = embedder_module.OpenAIEmbedder(config=config, client=fake_openai)
    # create() keeps the first embedding_dim values, so a wider vector is hidden there.
    assert len(asyncio.run(embedder.create("probe"))) == 2048
    assert asyncio.run(gb._raw_embedding_width(embedder, "probe")) == raw_width


# -- edge timestamps (graphiti-core logs and swallows them) ---------------------------


@pytest.fixture(autouse=True)
def _temporal_logger_as_shipped():
    # graphiti-core ships the temporal-date logger without a level (WARNING in
    # effect). Each test starts there, so the DEBUG counts depend on the install
    # that GraphitiBackend does, not on an earlier test in the same process.
    date_logger = logging.getLogger(gb.TEMPORAL_DATE_LOGGER)
    saved = date_logger.level
    date_logger.setLevel(logging.NOTSET)
    try:
        yield
    finally:
        date_logger.setLevel(saved)


@pytest.mark.parametrize(
    ("kind", "stat"),
    [
        ("timestamp", "edge_timestamp_failures"),
        ("valid_at", "edge_date_parse_failures"),
        ("debug_date", "edge_date_parse_failures"),
        ("empty_endpoint", "edges_dropped"),
        ("empty_fact", "edges_dropped_empty_fact"),
    ],
)
def test_edge_warnings_are_counted_on_their_own_family(kind, stat) -> None:
    # Families ingest in parallel; each warning must land on the family whose
    # add_episode caused it, through the loop task that inherits the context.
    clients = {
        "E1": LoopBackedClient(3, kind=kind),
        "E2": LoopBackedClient(1, kind=kind),
    }
    backends = {
        scenario: gb.GraphitiBackend(
            _resolved(),
            scenario_id=scenario,
            budget_tokens=4096,
            run_token="tok12345",
            client_factory=lambda cfg, *, group_id, scenario_id: clients[scenario_id],
        )
        for scenario in clients
    }
    errors: list[BaseException] = []

    def ingest(backend: gb.GraphitiBackend) -> None:
        try:
            backend.ingest_rounds([_record(1), _record(2)])
        except BaseException as exc:  # reported below, never swallowed
            errors.append(exc)

    threads = [threading.Thread(target=ingest, args=(b,)) for b in backends.values()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    try:
        assert errors == []
        other = {
            "edge_timestamp_failures",
            "edge_date_parse_failures",
            "edges_dropped",
            "edges_dropped_empty_fact",
        } - {stat}
        assert backends["E1"].stats()["episodes"] == 2
        assert backends["E1"].stats()[stat] == 2 * 3
        assert backends["E2"].stats()[stat] == 2 * 1
        assert all(backends[name].stats()[o] == 0 for name in backends for o in other)
    finally:
        for client in clients.values():
            client.close()


@pytest.mark.parametrize(
    "message", [gb.EDGE_EMPTY_ENDPOINT_WARNING, gb.EDGE_NODE_NOT_FOUND_WARNING]
)
def test_dropped_edges_are_counted_as_edges_dropped_not_as_failures(message) -> None:
    # One warning is one edge graphiti-core dropped: a data-quality count of its
    # own, never a failure stat.
    client = FakeClient()
    client.log_messages = [(message, ()), (message, ())]
    backend = _backend(client)
    backend.ingest_rounds([_record(1)])
    assert backend.stats()["edges_dropped"] == 2
    assert backend.stats()["edge_timestamp_failures"] == 0
    assert backend.stats()["edge_date_parse_failures"] == 0


def test_another_warning_on_the_edge_logger_is_not_counted_as_a_drop() -> None:
    # A WARNING on the same logger that does not drop an edge (the notice that
    # dangling endpoints were materialized; the edge is kept) is not edges_dropped.
    client = FakeClient()
    client.log_messages = [
        ("Materialized %d dangling edge endpoint node(s) for group_id=%s", (1, "g")),
    ]
    backend = _backend(client)
    backend.ingest_rounds([_record(1)])
    assert backend.stats()["edges_dropped"] == 0
    assert backend.stats()["edge_timestamp_failures"] == 0
    assert backend.stats()["edge_date_parse_failures"] == 0


def test_edge_drop_warning_without_a_family_is_arm_level() -> None:
    gb.install_edge_warning_counter()
    before = gb.unattributed_edge_warnings()["edges_dropped"]
    logging.getLogger(gb.EDGE_TIMESTAMP_LOGGER).warning(
        gb.EDGE_EMPTY_ENDPOINT_WARNING
    )
    assert gb.unattributed_edge_warnings()["edges_dropped"] == before + 1


def test_install_lowers_only_the_temporal_logger_to_debug() -> None:
    date_logger = logging.getLogger(gb.TEMPORAL_DATE_LOGGER)
    assert not date_logger.isEnabledFor(logging.DEBUG)
    gb.install_edge_warning_counter()
    assert date_logger.isEnabledFor(logging.DEBUG)
    assert not logging.getLogger(gb.EDGE_TIMESTAMP_LOGGER).isEnabledFor(logging.DEBUG)


class _AnswerLLM:
    """Stands in for the LLM: every call gets the same canned answer."""

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer
        self.calls = 0

    async def generate_response(self, messages, response_model=None, **kwargs):
        self.calls += 1
        return self.answer


def _edge_answer(source: str, target: str, fact: str) -> dict[str, Any]:
    return {
        "source_entity_name": source,
        "target_entity_name": target,
        "relation_type": "KNOWS",
        "fact": fact,
        "valid_at": None,
        "invalid_at": None,
    }


def _extract_edges_from(edges: list[dict[str, Any]]) -> list[Any]:
    """Runs graphiti-core's own extract_edges on one canned ExtractedEdges answer.

    The wrapper installed on the fake LLM is the one the harness installs.
    """
    from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
    from graphiti_core.utils.maintenance import edge_operations

    now = datetime.now(timezone.utc)
    episode = EpisodicNode(
        name="episode",
        group_id="g",
        source=EpisodeType.message,
        source_description="test",
        content="user: Alice knows Bob",
        valid_at=now,
        created_at=now,
    )
    nodes = [
        EntityNode(name=name, group_id="g", labels=[], created_at=now)
        for name in ("Alice", "Bob")
    ]
    llm = _AnswerLLM({"edges": edges})
    gb.install_empty_fact_counter(llm)
    extracted, _ = asyncio.run(
        edge_operations.extract_edges(
            SimpleNamespace(llm_client=llm), episode, nodes, [], {}, group_id="g"
        )
    )
    assert llm.calls == 1
    return extracted


def test_empty_fact_edges_are_counted_once_and_kept_out_of_the_graph() -> None:
    pytest.importorskip("graphiti_core")
    client = FakeClient()
    backend = _backend(client)
    answer = [
        _edge_answer("Alice", "Bob", "Alice knows Bob"),  # kept
        _edge_answer("Alice", "Bob", "   "),  # empty fact: counted by the wrapper
        _edge_answer("", "Bob", ""),  # empty source: a WARNING, not a fact count
        _edge_answer("Alice", " ", "Alice knows Bob too"),  # empty target: WARNING
    ]
    unattributed = gb.unattributed_edge_warnings()
    token = gb._family_edge_warning_sink.set(backend._count_edge_warning)
    try:
        extracted = _extract_edges_from(answer)
    finally:
        gb._family_edge_warning_sink.reset(token)
    assert [edge.fact for edge in extracted] == ["Alice knows Bob"]
    assert backend.stats()["edges_dropped_empty_fact"] == 1
    assert backend.stats()["edges_dropped"] == 2
    assert gb.unattributed_edge_warnings() == unattributed


def test_empty_fact_edge_without_a_family_is_arm_level() -> None:
    pytest.importorskip("graphiti_core")
    gb.install_edge_warning_counter()
    before = gb.unattributed_edge_warnings()["edges_dropped_empty_fact"]
    _extract_edges_from([_edge_answer("Alice", "Bob", "")])
    assert gb.unattributed_edge_warnings()["edges_dropped_empty_fact"] == before + 1


def test_install_raises_the_edge_logger_to_warning_when_it_is_quieter() -> None:
    edge_logger = logging.getLogger(gb.EDGE_TIMESTAMP_LOGGER)
    saved = edge_logger.level
    edge_logger.setLevel(logging.ERROR)
    try:
        gb.install_edge_warning_counter()
        assert edge_logger.isEnabledFor(logging.WARNING)
    finally:
        edge_logger.setLevel(saved)


def test_live_client_hands_graphiti_the_llm_client_with_the_empty_fact_counter(
    monkeypatch,
) -> None:
    if not _pinned_checkout_requested():
        pytest.skip("no pinned graphiti mcp-v1.1.5 checkout: set GRAPHITI_MCP_ROOT")
    # The harness builds the LLM client itself, and the counter must be on that
    # client before Graphiti receives it. Only the network call, the graph driver
    # and Graphiti are replaced here.
    graphiti_core = pytest.importorskip("graphiti_core")
    from graphiti_core.driver import falkordb_driver
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
    from graphiti_core.graphiti_types import GraphitiClients
    from graphiti_core.prompts.extract_edges import ExtractedEdges

    seen: dict[str, Any] = {}

    class FakeGraphiti:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)
            # No prompt routing: the clients bundle has neither field set.
            self.clients = GraphitiClients.model_construct()

        async def build_indices_and_constraints(self) -> None:
            return None

        async def close(self) -> None:
            return None

    async def canned_answer(self, messages, response_model=None, **kwargs):
        return {"edges": [_edge_answer("Alice", "Bob", "")]}

    monkeypatch.setattr(graphiti_core, "Graphiti", FakeGraphiti)
    monkeypatch.setattr(falkordb_driver, "FalkorDriver", lambda **kwargs: object())
    monkeypatch.setattr(OpenAIGenericClient, "generate_response", canned_answer)
    client = gb.LiveGraphitiClient(
        _resolved(),
        group_id="g",
        llm_base_url="http://unused.invalid/v1",
        embedding_base_url="http://unused.invalid/v1",
        api_key="test-key",
    )
    try:
        llm_client = seen["llm_client"]
        before = gb.unattributed_edge_warnings()["edges_dropped_empty_fact"]
        asyncio.run(llm_client.generate_response([], response_model=ExtractedEdges))
        after = gb.unattributed_edge_warnings()["edges_dropped_empty_fact"]
        assert after == before + 1
    finally:
        client.close()


@pytest.mark.parametrize("routing", ["prompt_library", "llm_runtime"])
def test_live_client_refuses_graphiti_prompt_routing(monkeypatch, routing) -> None:
    if not _pinned_checkout_requested():
        pytest.skip("no pinned graphiti mcp-v1.1.5 checkout: set GRAPHITI_MCP_ROOT")
    graphiti_core = pytest.importorskip("graphiti_core")
    from graphiti_core.driver import falkordb_driver
    from graphiti_core.graphiti_types import GraphitiClients

    class RoutedGraphiti:
        def __init__(self, **kwargs: Any) -> None:
            # Graphiti keeps what the caller passed, and its clients bundle then
            # routes prompts through it (graphiti_types.uses_prompt_routing).
            self.clients = GraphitiClients.model_construct(**{routing: object()})

    monkeypatch.setattr(graphiti_core, "Graphiti", RoutedGraphiti)
    monkeypatch.setattr(falkordb_driver, "FalkorDriver", lambda **kwargs: object())
    with pytest.raises(SessionActionError, match="prompt_library or llm_runtime"):
        gb.LiveGraphitiClient(
            _resolved(),
            group_id="g",
            llm_base_url="http://unused.invalid/v1",
            embedding_base_url="http://unused.invalid/v1",
            api_key="test-key",
        )


# Each counted message, as the installed graphiti-core logs it: (module, level,
# message, positional args after the message, f-string fields). The counters match
# the whole message, so the source must match it exactly, with the same arguments.
_VENDOR_LOG_CALLS = [
    ("utils/maintenance/edge_operations.py", "warning",
     gb.EDGE_TIMESTAMP_WARNING, 1, 0),
    ("utils/maintenance/edge_operations.py", "warning",
     gb.EDGE_VALID_AT_WARNING, 0, 0),
    ("utils/maintenance/edge_operations.py", "warning",
     gb.EDGE_INVALID_AT_WARNING_PREFIX, 0, 2),
    ("utils/maintenance/edge_operations.py", "warning",
     gb.EDGE_EMPTY_ENDPOINT_WARNING, 0, 0),
    ("utils/maintenance/edge_operations.py", "warning",
     gb.EDGE_NODE_NOT_FOUND_WARNING, 0, 0),
    ("utils/maintenance/temporal_edge_utils.py", "debug",
     gb.TEMPORAL_DATE_DEBUG_MESSAGES[0], 1, 0),
    ("utils/maintenance/temporal_edge_utils.py", "debug",
     gb.TEMPORAL_DATE_DEBUG_MESSAGES[1], 1, 0),
]


def _logged_message(call: ast.Call) -> tuple[str, int, int] | None:
    """(literal text, positional args after it, f-string fields) of a logger call."""
    first = call.args[0]
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return first.value, len(call.args) - 1, 0
    if isinstance(first, ast.JoinedStr):
        leading = first.values[0]
        text = leading.value if isinstance(leading, ast.Constant) else ""
        fields = sum(isinstance(part, ast.FormattedValue) for part in first.values)
        return text, len(call.args) - 1, fields
    return None


@pytest.mark.parametrize(
    ("module", "level", "message", "args", "fields"), _VENDOR_LOG_CALLS
)
def test_counted_messages_match_the_installed_graphiti_core(
    module, level, message, args, fields
) -> None:
    graphiti_core = pytest.importorskip("graphiti_core")
    source = (Path(graphiti_core.__file__).parent / module).read_text(encoding="utf-8")
    calls = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == level
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "logger"
        and node.args
    ]
    logged = [_logged_message(call) for call in calls]
    assert (message, args, fields) in logged, (
        f"{message!r} is not logged with logger.{level}() in {module} with "
        f"{args} argument(s) and {fields} f-string field(s)"
    )


def test_counted_loggers_are_the_installed_modules() -> None:
    graphiti_core = pytest.importorskip("graphiti_core")
    package = Path(graphiti_core.__file__).parent
    assert gb.EDGE_TIMESTAMP_LOGGER == "graphiti_core.utils.maintenance.edge_operations"
    assert gb.TEMPORAL_DATE_LOGGER == (
        "graphiti_core.utils.maintenance.temporal_edge_utils"
    )
    assert (package / "utils/maintenance/edge_operations.py").is_file()
    assert (package / "utils/maintenance/temporal_edge_utils.py").is_file()


def test_edge_timestamp_failures_are_additive_stage_deltas() -> None:
    client = FakeClient()
    client.log_messages = [(gb.EDGE_TIMESTAMP_WARNING, ("uuid",))]
    backend = _backend(client)
    before = backend.stats()
    backend.ingest_rounds([_record(1), _record(2)])
    assert backend.stats_delta(before)["edge_timestamp_failures"] == 2


def test_edge_timestamp_warning_without_a_family_is_arm_level() -> None:
    gb.install_edge_warning_counter()
    backend = _backend(FakeClient())
    before = gb.unattributed_edge_warnings()
    logging.getLogger(gb.EDGE_TIMESTAMP_LOGGER).warning(
        gb.EDGE_TIMESTAMP_WARNING, "uuid-outside"
    )
    after = gb.unattributed_edge_warnings()
    assert after["edge_timestamp_failures"] == before["edge_timestamp_failures"] + 1
    assert after["edge_date_parse_failures"] == before["edge_date_parse_failures"]
    assert backend.stats()["edge_timestamp_failures"] == 0


def test_edge_date_warnings_are_counted_as_date_parse_failures() -> None:
    client = FakeClient()
    client.log_messages = [
        (gb.EDGE_VALID_AT_WARNING, ()),
        (f"{gb.EDGE_INVALID_AT_WARNING_PREFIX}ValueError. Input: soon", ()),
    ]
    backend = _backend(client)
    before = backend.stats()
    backend.ingest_rounds([_record(1), _record(2)])
    assert backend.stats()["edge_date_parse_failures"] == 4
    assert backend.stats()["edge_timestamp_failures"] == 0
    assert backend.stats_delta(before)["edge_date_parse_failures"] == 4


@pytest.mark.parametrize(
    "message",
    [
        "Error parsing valid_at date, skipping extra",
        "Error parsing invalid_at date: ValueError. Input: soon",
        "Error parsing valid_at: 2026-13-40",
    ],
)
def test_similar_warnings_are_not_counted_as_date_parse_failures(message) -> None:
    client = FakeClient()
    client.log_messages = [(message, ())]
    backend = _backend(client)
    backend.ingest_rounds([_record(1)])
    assert backend.stats()["edge_date_parse_failures"] == 0


def test_edge_date_warning_without_a_family_is_arm_level() -> None:
    gb.install_edge_warning_counter()
    backend = _backend(FakeClient())
    before = gb.unattributed_edge_warnings()
    logging.getLogger(gb.EDGE_TIMESTAMP_LOGGER).warning(gb.EDGE_VALID_AT_WARNING)
    after = gb.unattributed_edge_warnings()
    assert after["edge_date_parse_failures"] == before["edge_date_parse_failures"] + 1
    assert after["edge_timestamp_failures"] == before["edge_timestamp_failures"]
    assert backend.stats()["edge_date_parse_failures"] == 0


def test_temporal_date_drops_are_counted_on_their_own_family() -> None:
    client = FakeClient()
    client.date_debug_messages = [
        ("Error parsing valid_at: %s", ("2026-13-40",)),
        ("Error parsing invalid_at: %s", ("tomorrow",)),
    ]
    backend = _backend(client)
    before = backend.stats()
    backend.ingest_rounds([_record(1), _record(2)])
    assert backend.stats()["edge_date_parse_failures"] == 4
    assert backend.stats()["edge_timestamp_failures"] == 0
    assert backend.stats_delta(before)["edge_date_parse_failures"] == 4


class _RootRecorder(logging.Handler):
    """Keeps every record that reaches a root handler (no level, no filter)."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _module_messages(recorder: _RootRecorder) -> list[str]:
    return [
        r.getMessage() for r in recorder.records if r.name == gb.TEMPORAL_DATE_LOGGER
    ]


def test_temporal_debug_lines_are_counted_and_never_reach_root_handlers() -> None:
    gb.install_edge_warning_counter()
    before = gb.unattributed_edge_warnings()
    recorder = _RootRecorder()
    root = logging.getLogger()
    root.addHandler(recorder)
    try:
        date_logger = logging.getLogger(gb.TEMPORAL_DATE_LOGGER)
        date_logger.debug("Error parsing valid_at: %s", "2026-13-40")
        date_logger.debug("Error parsing invalid_at: %s", "tomorrow")
        date_logger.debug("an unrelated debug line of the module")
    finally:
        root.removeHandler(recorder)
    after = gb.unattributed_edge_warnings()
    assert after["edge_date_parse_failures"] == before["edge_date_parse_failures"] + 2
    assert _module_messages(recorder) == []


def test_temporal_module_warnings_still_reach_root_handlers() -> None:
    gb.install_edge_warning_counter()
    before = gb.unattributed_edge_warnings()
    recorder = _RootRecorder()
    root = logging.getLogger()
    root.addHandler(recorder)
    try:
        logging.getLogger(gb.TEMPORAL_DATE_LOGGER).warning("module warning %s", "kept")
    finally:
        root.removeHandler(recorder)
    assert _module_messages(recorder) == ["module warning kept"]
    assert gb.unattributed_edge_warnings() == before


def test_real_apply_extracted_timestamps_drop_is_counted_and_silent() -> None:
    # Guards the exact vendor templates; runs only where graphiti-core is installed.
    temporal = pytest.importorskip(
        "graphiti_core.utils.maintenance.temporal_edge_utils"
    )
    gb.install_edge_warning_counter()
    before = gb.unattributed_edge_warnings()
    recorder = _RootRecorder()
    root = logging.getLogger()
    root.addHandler(recorder)
    edge = SimpleNamespace(fact="memroi fact", valid_at=None, invalid_at=None)
    try:
        temporal.apply_extracted_timestamps(edge, "not a date", None, None)
    finally:
        root.removeHandler(recorder)
    after = gb.unattributed_edge_warnings()
    assert after["edge_date_parse_failures"] == before["edge_date_parse_failures"] + 1
    assert _module_messages(recorder) == []
    assert edge.valid_at is None


# -- pinned MCP checkout ----------------------------------------------------------


def _fake_mcp_root(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    shas: dict[str, str] = {}
    for name in gb._MCP_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {name}\n", encoding="utf-8")
        shas[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return tmp_path, shas


def test_verify_mcp_root_accepts_matching_checkout(tmp_path) -> None:
    root, shas = _fake_mcp_root(tmp_path)
    raw = _raw()
    raw["mcp_server"]["root"] = str(root)
    raw["mcp_server"]["file_sha256"] = shas
    resolved = gb.validate_graphiti_config(
        raw, run_base_url=RUN_URL, run_model=RUN_MODEL
    )
    assert gb.verify_mcp_root(resolved) == root


def test_verify_mcp_root_rejects_changed_file_and_missing_root(tmp_path) -> None:
    root, shas = _fake_mcp_root(tmp_path)
    (root / "src/services/factories.py").write_text("changed\n", encoding="utf-8")
    raw = _raw()
    raw["mcp_server"]["root"] = str(root)
    raw["mcp_server"]["file_sha256"] = shas
    resolved = gb.validate_graphiti_config(
        raw, run_base_url=RUN_URL, run_model=RUN_MODEL
    )
    with pytest.raises(SessionActionError, match="differs from the pin"):
        gb.verify_mcp_root(resolved)
    raw["mcp_server"]["root"] = str(tmp_path / "missing")
    resolved = gb.validate_graphiti_config(
        raw, run_base_url=RUN_URL, run_model=RUN_MODEL
    )
    with pytest.raises(SessionActionError, match="GRAPHITI_MCP_ROOT"):
        gb.verify_mcp_root(resolved)


def _pinned_checkout_requested() -> bool:
    """The pin check runs when GRAPHITI_MCP_ROOT is set or the default checkout exists."""

    if os.environ.get("GRAPHITI_MCP_ROOT"):
        return True  # an explicit path is always checked; a wrong one fails loudly
    try:
        return Path(_resolved().mcp_root).expanduser().is_dir()
    except SessionActionError:
        return True


@pytest.mark.skipif(
    not _pinned_checkout_requested(),
    reason="no pinned graphiti mcp-v1.1.5 checkout: set GRAPHITI_MCP_ROOT "
    "(env.sh does) or clone it to ~/Проекты/memroi-env/graphiti-mcp-1.1.5",
)
def test_real_pinned_checkout_matches_shipped_pins() -> None:
    resolved = _resolved()
    gb.verify_mcp_root(resolved)


def test_default_mcp_root_is_the_memroi_env_checkout(monkeypatch) -> None:
    monkeypatch.delenv("GRAPHITI_MCP_ROOT", raising=False)
    assert _resolved().mcp_root == str(
        Path.home() / "Проекты" / "memroi-env" / "graphiti-mcp-1.1.5" / "mcp_server"
    )


def test_graphiti_mcp_root_env_overrides_the_default(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("GRAPHITI_MCP_ROOT", str(tmp_path))
    assert _resolved().mcp_root == str(tmp_path)


# -- runner -------------------------------------------------------------------------


def _trim_offline(config: dict) -> dict:
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        workers=1,
        generation_concurrency=None,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    for arm in ("mem0", "ledgermind", "reme", "hindsight", "cognee"):
        config.pop(f"_{arm}_config", None)
        config[f"{arm}_file"] = None
        config[f"{arm}_file_sha256"] = ""
        config[f"{arm}_config_digest"] = ""
        config[arm] = {}
    config["ledgermind_shards"] = None
    config["reme_shards"] = None
    return config


def _offline_graphiti_config(tmp_path: Path, clients: dict[str, FakeClient]) -> dict:
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["graphiti"]
    shipped = runner.load_config(ROOT / "configs" / "scenarios" / "all-graphiti.json")
    config["_graphiti_config"] = shipped["_graphiti_config"]
    config["graphiti"] = dict(shipped["graphiti"])
    config["graphiti_file_sha256"] = shipped["graphiti_file_sha256"]
    config["graphiti_config_digest"] = shipped["graphiti_config_digest"]
    meters: dict[str, FakeMeter] = {}

    def meter_factory(scenario_id: str) -> FakeMeter:
        meters[scenario_id] = FakeMeter()
        return meters[scenario_id]

    def client_factory(resolved, *, group_id: str, scenario_id: str) -> FakeClient:
        client = FakeClient(meters.get(scenario_id))
        clients[scenario_id] = client
        return client

    config["_graphiti_meter_factory"] = meter_factory
    config["_graphiti_client_factory"] = client_factory
    runner.validate_config(config)
    return config


def test_runner_offline_full_run_with_fake_graphiti_client(tmp_path) -> None:
    clients: dict[str, FakeClient] = {}
    config = _offline_graphiti_config(tmp_path, clients)
    jobs = runner.build_jobs(config)[0]
    planned = runner._graphiti_planned_episodes(jobs)
    assert planned > 0

    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "graphiti"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    block = manifest["graphiti"]
    assert manifest["graphiti_file_sha256"] == config["graphiti_file_sha256"]
    assert block["render_deviation"] == gb.GRAPHITI_RENDER_DEVIATION
    assert block["graphiti_core"] == "0.32.0"
    assert block["mcp_server"]["version"] == "1.1.5"
    assert block["continuous"]["episodes_planned"] == planned
    assert block["agent_tools"]["tools"] == ["search_memory_facts", "search_nodes"]
    for contract in manifest["output_contracts_by_probe"].values():
        names = [t["function"]["name"] for t in contract["tools"]]
        assert names[-1] == "finish"
        assert {"search_memory_facts", "search_nodes"} <= set(names)

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "metered_proxy"
    written = sum(len(c.episodes) for c in clients.values())
    assert extraction["episodes"] == written > 0
    assert extraction["metering_complete"] is True
    assert extraction["mcp_tool_calls"] == 0
    assert extraction["edge_timestamp_failures"] == 0
    assert extraction["edge_timestamp_failures_unattributed"] == 0
    assert extraction["edge_date_parse_failures"] == 0
    assert extraction["edge_date_parse_failures_unattributed"] == 0
    assert any("temperature null" in line for line in block["deviations"])
    assert any("budget_tokens=None" in line for line in block["deviations"])
    assert extraction["extraction_cost_usd"] == pytest.approx(written * COST_PER_EPISODE)
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert metrics["probes_total"] == len(probes) == 3
    assert all(row["status"] != "memory_error" for row in probes)
    assert all(client.closed for client in clients.values())
    costs = metrics["costs"]
    assert costs["memory_cost_status"] == "metered_proxy"
    assert costs["memory_cost_usd"] == pytest.approx(extraction["extraction_cost_usd"])


def test_runner_ingest_failure_poisons_only_its_family(tmp_path) -> None:
    clients: dict[str, FakeClient] = {}
    config = _offline_graphiti_config(tmp_path, clients)
    inner = config["_graphiti_client_factory"]

    def failing_factory(resolved, *, group_id: str, scenario_id: str) -> FakeClient:
        client = inner(resolved, group_id=group_id, scenario_id=scenario_id)
        client.fail_add = True
        return client

    config["_graphiti_client_factory"] = failing_factory
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "graphiti"
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert probes and all(row["status"] == "memory_error" for row in probes)
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["memory_extraction"]["family_errors"]


def test_offline_graphiti_without_seam_is_rejected(tmp_path) -> None:
    config = _offline_graphiti_config(tmp_path, {})
    config.pop("_graphiti_client_factory")
    with pytest.raises(SessionActionError, match="graphiti arm requires live mode"):
        runner.validate_config(config)


def test_runner_counts_edge_timestamp_failures_without_failing_families(tmp_path) -> None:
    clients: dict[str, FakeClient] = {}
    config = _offline_graphiti_config(tmp_path, clients)
    inner = config["_graphiti_client_factory"]

    def warning_factory(resolved, *, group_id: str, scenario_id: str) -> FakeClient:
        client = inner(resolved, group_id=group_id, scenario_id=scenario_id)
        client.log_messages = [(gb.EDGE_TIMESTAMP_WARNING, ("uuid",))]
        return client

    config["_graphiti_client_factory"] = warning_factory
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "graphiti"
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    written = sum(len(c.episodes) for c in clients.values())
    assert written > 0
    assert extraction["edge_timestamp_failures"] == written
    assert extraction["edge_timestamp_failures_unattributed"] == 0
    assert extraction["family_errors"] == []
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert probes and all(row["status"] != "memory_error" for row in probes)


def test_runner_counts_edge_date_failures_without_failing_families(tmp_path) -> None:
    clients: dict[str, FakeClient] = {}
    config = _offline_graphiti_config(tmp_path, clients)
    inner = config["_graphiti_client_factory"]

    def date_factory(resolved, *, group_id: str, scenario_id: str) -> FakeClient:
        client = inner(resolved, group_id=group_id, scenario_id=scenario_id)
        client.log_messages = [
            (gb.EDGE_VALID_AT_WARNING, ()),
            (f"{gb.EDGE_INVALID_AT_WARNING_PREFIX}ValueError. Input: soon", ()),
        ]
        client.date_debug_messages = [
            ("Error parsing valid_at: %s", ("2026-13-40",)),
            ("Error parsing invalid_at: %s", ("soon",)),
        ]
        return client

    config["_graphiti_client_factory"] = date_factory
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "graphiti"
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    written = sum(len(c.episodes) for c in clients.values())
    assert written > 0
    assert extraction["edge_date_parse_failures"] == 4 * written
    assert extraction["edge_date_parse_failures_unattributed"] == 0
    assert extraction["edge_timestamp_failures"] == 0
    assert extraction["family_errors"] == []
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert probes and all(row["status"] != "memory_error" for row in probes)


def test_runner_counts_edge_drops_without_failing_families(
    tmp_path, monkeypatch
) -> None:
    clients: dict[str, FakeClient] = {}
    config = _offline_graphiti_config(tmp_path, clients)
    inner = config["_graphiti_client_factory"]

    def drop_factory(resolved, *, group_id: str, scenario_id: str) -> FakeClient:
        client = inner(resolved, group_id=group_id, scenario_id=scenario_id)
        client.log_messages = [(gb.EDGE_NODE_NOT_FOUND_WARNING, ())]
        client.empty_fact_edges = 3
        return client

    config["_graphiti_client_factory"] = drop_factory
    rows_by_family: dict[str, list[dict[str, Any]]] = {}
    real_delta = gb.GraphitiBackend.stats_delta

    def recording(self, before):
        row = real_delta(self, before)
        rows_by_family.setdefault(self.scenario_id, []).append(row)
        return row

    monkeypatch.setattr(gb.GraphitiBackend, "stats_delta", recording)
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "graphiti"
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    written = sum(len(c.episodes) for c in clients.values())
    assert written > 0
    assert extraction["edges_dropped"] == written
    assert extraction["edges_dropped_unattributed"] == 0
    assert extraction["edges_dropped_empty_fact"] == 3 * written
    assert extraction["edges_dropped_empty_fact_unattributed"] == 0
    assert extraction["family_errors"] == []
    # The stage rows (stats_delta, _ADDITIVE) add up to the same counts per family.
    for scenario_id, rows in rows_by_family.items():
        episodes = len(clients[scenario_id].episodes)
        assert sum(row["edges_dropped"] for row in rows) == episodes
        assert sum(row["edges_dropped_empty_fact"] for row in rows) == 3 * episodes


def test_runner_counts_the_start_probe_in_the_first_stage(
    tmp_path, monkeypatch
) -> None:
    # The start probe (one width request in prepare) must be in each family's
    # first stage row, so the stage rows add up to the family's own meter.
    clients: dict[str, FakeClient] = {}
    config = _offline_graphiti_config(tmp_path, clients)
    rows_by_family: dict[str, list[dict[str, Any]]] = {}
    real_stats_delta = gb.GraphitiBackend.stats_delta

    def recording_stats_delta(self, before):
        row = real_stats_delta(self, before)
        rows_by_family.setdefault(self.scenario_id, []).append(row)
        return row

    monkeypatch.setattr(gb.GraphitiBackend, "stats_delta", recording_stats_delta)
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "graphiti"
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]

    assert rows_by_family and set(rows_by_family) == set(clients)
    for scenario_id, rows in rows_by_family.items():
        client = clients[scenario_id]
        assert client.width_probes == 1
        # FakeMeter charges one embedding per add_episode and one per width probe
        # (mock provider calls no MCP search tools in this offline fixture).
        first, rest = rows[0], rows[1:]
        assert first["embedding_calls"] == 1 + first["episodes"]
        assert all(row["embedding_calls"] == row["episodes"] for row in rest)
        family_meter = client.meter.snapshot()
        row_calls = sum(row["embedding_calls"] for row in rows)
        row_tokens = sum(row["embedding_tokens"] for row in rows)
        assert row_calls == family_meter["embedding_calls"]
        assert row_tokens == family_meter["embedding_tokens"]
    metered = [client.meter.snapshot() for client in clients.values()]
    assert extraction["embedding_calls"] == sum(m["embedding_calls"] for m in metered)
    assert extraction["embedding_tokens"] == sum(m["embedding_tokens"] for m in metered)


def test_runner_refuses_to_start_on_embedding_width_mismatch(tmp_path) -> None:
    clients: dict[str, FakeClient] = {}
    config = _offline_graphiti_config(tmp_path, clients)
    inner = config["_graphiti_client_factory"]

    def narrow_factory(resolved, *, group_id: str, scenario_id: str) -> FakeClient:
        client = inner(resolved, group_id=group_id, scenario_id=scenario_id)
        client.embedding_width_value = 1536
        return client

    config["_graphiti_client_factory"] = narrow_factory
    with pytest.raises(SessionActionError, match="embedding.dimensions is 2048"):
        runner.run(config)
    assert clients
    assert all(client.episodes == [] for client in clients.values())


SECOND_FAMILY = "LG"


def _add_second_family(monkeypatch) -> None:
    """Runs the offline family next to a second family with its own scenario id."""
    real = runner._scenario_families

    def two_families(jobs, **kwargs):
        (first,) = real(jobs, **kwargs)
        return [first, dict(first, scenario_id=SECOND_FAMILY)]

    monkeypatch.setattr(runner, "_scenario_families", two_families)


def test_width_mismatch_in_any_family_stops_the_run_before_any_ingest(
    tmp_path, monkeypatch
) -> None:
    # The start check covers every family. The second family is narrow; the first
    # one is correct and must not ingest either.
    _add_second_family(monkeypatch)
    clients: dict[str, FakeClient] = {}
    config = _offline_graphiti_config(tmp_path, clients)
    config["workers"] = 2
    inner = config["_graphiti_client_factory"]

    def factory(resolved, *, group_id: str, scenario_id: str) -> FakeClient:
        client = inner(resolved, group_id=group_id, scenario_id=scenario_id)
        if scenario_id == SECOND_FAMILY:
            client.embedding_width_value = 1536
        return client

    config["_graphiti_client_factory"] = factory
    with pytest.raises(SessionActionError, match="embedding.dimensions is 2048"):
        runner.run(config)
    assert len(clients) == 2 and SECOND_FAMILY in clients
    assert clients[SECOND_FAMILY].width_probes >= 1
    assert all(client.episodes == [] for client in clients.values())


class _LoopMeteredClient(LoopBackedClient):
    """LoopBackedClient that charges its meter once per add_episode, as FakeClient does.

    The first add_episode of each family waits at ``rendezvous``, so both families
    are inside add_episode at the same time: the families really run in parallel.
    """

    def __init__(self, warnings_per_episode: int, *, rendezvous) -> None:
        super().__init__(warnings_per_episode, kind="timestamp")
        self.rendezvous = rendezvous
        self.thread_id: int | None = None

    def add_episode(self, **kwargs: Any) -> dict[str, int]:
        if self.thread_id is None:
            self.thread_id = threading.get_ident()
            self.rendezvous.wait()
        result = super().add_episode(**kwargs)
        if self.meter is not None:
            self.meter.charge(llm=True)
        return result


def test_two_parallel_families_attribute_loop_warnings_to_their_own_rows(
    tmp_path, monkeypatch
) -> None:
    # Two families on two workers. Each family's loop warnings land in its own stage
    # rows, and the rows add up to the warnings that family caused.
    _add_second_family(monkeypatch)
    per_episode = {SECOND_FAMILY: 1}
    rendezvous = threading.Barrier(2, timeout=30)
    clients: dict[str, _LoopMeteredClient] = {}
    meters: dict[str, FakeMeter] = {}
    config = _offline_graphiti_config(tmp_path, {})
    config["workers"] = 2
    meter_inner = config["_graphiti_meter_factory"]

    def meter_factory(scenario_id: str) -> FakeMeter:
        meters[scenario_id] = meter_inner(scenario_id)
        return meters[scenario_id]

    def client_factory(resolved, *, group_id: str, scenario_id: str):
        client = _LoopMeteredClient(
            per_episode.get(scenario_id, 3), rendezvous=rendezvous
        )
        client.meter = meters.get(scenario_id)
        clients[scenario_id] = client
        return client

    config["_graphiti_meter_factory"] = meter_factory
    config["_graphiti_client_factory"] = client_factory
    rows: dict[str, list[dict]] = {}
    real_delta = gb.GraphitiBackend.stats_delta

    def recording(self, before):
        row = real_delta(self, before)
        rows.setdefault(self.scenario_id, []).append(row)
        return row

    monkeypatch.setattr(gb.GraphitiBackend, "stats_delta", recording)
    runner.run(config)
    try:
        metrics = json.loads(
            (tmp_path / config["name"] / "graphiti" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        extraction = metrics["memory_extraction"]
        assert set(rows) == set(clients) and len(rows) == 2
        assert len({client.thread_id for client in clients.values()}) == 2
        assert extraction["edge_timestamp_failures_unattributed"] == 0
        assert extraction["family_errors"] == []
        for scenario, family_rows in rows.items():
            episodes = sum(row["episodes"] for row in family_rows)
            assert episodes > 0
            expected = per_episode.get(scenario, 3) * episodes
            assert (
                sum(row["edge_timestamp_failures"] for row in family_rows) == expected
            )
            assert sum(row["embedding_calls"] for row in family_rows) == (
                meters[scenario].snapshot()["embedding_calls"]
            )
    finally:
        for client in clients.values():
            client.close()


class _ExtractingClient(LoopBackedClient):
    """Runs graphiti-core's extract_edges on its loop, with the counter installed.

    Every add_episode drops ``empty_facts`` edges for an empty fact inside the
    vendor's own loop. The first add_episode of each family waits at
    ``rendezvous``, so both families are inside add_episode at the same time.
    """

    def __init__(self, empty_facts: int, *, rendezvous) -> None:
        super().__init__(0, kind="timestamp")
        self.rendezvous = rendezvous
        self.thread_id: int | None = None
        answer = {"edges": [_edge_answer("Alice", "Bob", "")] * empty_facts}
        self.llm = _AnswerLLM(answer)
        gb.install_empty_fact_counter(self.llm)

    async def _extract(self) -> None:
        from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
        from graphiti_core.utils.maintenance import edge_operations

        now = datetime.now(timezone.utc)
        episode = EpisodicNode(
            name="episode",
            group_id="g",
            source=EpisodeType.message,
            source_description="test",
            content="user: Alice knows Bob",
            valid_at=now,
            created_at=now,
        )
        nodes = [
            EntityNode(name=name, group_id="g", labels=[], created_at=now)
            for name in ("Alice", "Bob")
        ]
        await edge_operations.extract_edges(
            SimpleNamespace(llm_client=self.llm), episode, nodes, [], {}, group_id="g"
        )

    def add_episode(self, **kwargs: Any) -> dict[str, int]:
        self.episodes.append(kwargs)
        if self.thread_id is None:
            self.thread_id = threading.get_ident()
            self.rendezvous.wait()
        self.loop.run(self._extract(), 30.0)
        if self.meter is not None:
            self.meter.charge(llm=True)
        return {"nodes": 2, "edges": 0}


def test_two_families_count_their_own_empty_fact_drops(tmp_path, monkeypatch) -> None:
    # Two families on two workers, each running the real extract_edges with the
    # real counter. Each drop must land in the stage rows of the family that
    # caused it, and nothing may be unattributed.
    pytest.importorskip("graphiti_core")
    _add_second_family(monkeypatch)
    empty_facts = {SECOND_FAMILY: 1}
    rendezvous = threading.Barrier(2, timeout=30)
    clients: dict[str, _ExtractingClient] = {}

    config = _offline_graphiti_config(tmp_path, {})
    config["workers"] = 2
    meter_inner = config["_graphiti_meter_factory"]
    meters: dict[str, Any] = {}

    def meter_factory(scenario_id: str):
        meters[scenario_id] = meter_inner(scenario_id)
        return meters[scenario_id]

    def client_factory(resolved, *, group_id: str, scenario_id: str):
        client = _ExtractingClient(
            empty_facts.get(scenario_id, 3), rendezvous=rendezvous
        )
        client.meter = meters.get(scenario_id)
        clients[scenario_id] = client
        return client

    config["_graphiti_meter_factory"] = meter_factory
    config["_graphiti_client_factory"] = client_factory
    rows: dict[str, list[dict]] = {}
    real_delta = gb.GraphitiBackend.stats_delta

    def recording(self, before):
        row = real_delta(self, before)
        rows.setdefault(self.scenario_id, []).append(row)
        return row

    monkeypatch.setattr(gb.GraphitiBackend, "stats_delta", recording)
    try:
        runner.run(config)
        metrics = json.loads(
            (tmp_path / config["name"] / "graphiti" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        extraction = metrics["memory_extraction"]
        assert set(rows) == set(clients) and len(rows) == 2
        assert len({client.thread_id for client in clients.values()}) == 2
        assert extraction["family_errors"] == []
        assert extraction["edges_dropped_empty_fact_unattributed"] == 0
        # The arm total is not asserted: _add_second_family gives both families
        # the same job indices, and the arm aggregate is keyed by job index.
        for scenario, family_rows in rows.items():
            episodes = len(clients[scenario].episodes)
            assert episodes > 0
            assert sum(row["episodes"] for row in family_rows) == episodes
            expected = empty_facts.get(scenario, 3) * episodes
            got = sum(row["edges_dropped_empty_fact"] for row in family_rows)
            assert got == expected
    finally:
        for client in clients.values():
            client.close()
