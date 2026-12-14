"""LangMem in-process memory arm (``langmem``) for the action-task benchmark.

LangMem (LangChain, ``pip install langmem``) ships two ways to give an
agent long-term memory: *hot-path* tools the agent itself calls
(``create_manage_memory_tool`` / ``create_search_memory_tool``) and the
*background* memory manager (``create_memory_store_manager``) that reads
finished conversation turns and extracts, updates and consolidates
memories into a LangGraph ``BaseStore``. The benchmark agent speaks a
fixed action protocol and cannot call extra tools, so this arm uses the
background manager, wired exactly like LangMem's own background
quickstart (https://langchain-ai.github.io/langmem/background_quickstart,
the link in the langmem 0.0.30 README):

* one ``create_memory_store_manager(model, namespace=("memories",))``
  per scenario family, every other argument left at the shipped default
  (``schemas`` = the built-in ``Memory`` string schema, the built-in
  ``_MEMORY_INSTRUCTIONS``, ``enable_inserts=True``,
  ``enable_deletes=False``, ``query_limit=5``, no ``query_model``, no
  ``phases``, no ``default``, no ``default_factory``). The fixed
  ``("memories",)`` namespace is the background quickstart's pattern,
  not the factory default (``("memories", "{langgraph_user_id}")``);
  ``enable_updates`` is not a factory parameter at all (see
  ``LANGMEM_MANAGER_DEFAULTS``);
* the store is LangGraph's ``InMemoryStore`` with an embedding index
  (``{"dims": ..., "embed": ...}``, default ``fields=["$"]``), as in the
  quickstart; the embedder is the benchmark's shared embedding endpoint;
* after each finished turn the manager is invoked with that turn's
  messages in OpenAI chat format (``{"messages": [...]}``). A benchmark
  turn is one planner record (a whole round, or a boundary fragment of
  one): the user message plus the assistant messages, their tool calls
  and the tool results, verbatim and in source order. ``system``
  messages are not conversation turns and are not passed;
* LangMem has no separate reflection/consolidation pass beyond the
  manager itself (``phases`` are opt-in and off by default). The
  ``ReflectionExecutor`` only debounces manager calls in wall-clock
  time; a replay has no idle gaps, so each turn is processed to
  completion before the next one (equivalent to the executor with
  ``after_seconds=0`` awaited per turn), which is the family's stage
  barrier before the probe;
* the probe reads with ``store.search(("memories",), query=...)`` at the
  store's default ``limit=10`` -- the retrieval the LangMem docs put in
  the agent's prompt function -- and injects each hit's memory text in
  rank order, whole records only, with no benchmark injection cap.
  The scenario ``top_k=8`` is not applied by this arm: the probe limit
  stays at the shipped ``store.search`` default of 10.

LangMem takes no event-time input: memory items carry the store's write
time, which is never shown to the extraction model or the agent here.
The real session timestamps on the corpus messages are therefore not
passed (there is no field for them in the shipped API).

Provider egress: the manager's LLM calls and its embedding calls go
through the run's own ``/langmem/`` gateway route
(``tools/run_session_baselines.py``, ``_make_langmem_route_proxy``). The
route applies the run's one ``memory_reasoning_effort``, normalizes the
``tool_choice`` and embedding ``encoding_format`` values the upstreams
accept, retries shared-quota 429 and 500/502/503/504 answers on the LLM leg
only, and gives up before the client does (min(30 s, a quarter of the client's
timeout) before the client's timeout). The chat client keeps the openai SDK's default
retries. Each SDK attempt is one request through the route and one ledger
row, so the ledger can hold more LLM rows than the arm has generations; the
runner reports the difference as ``llm_extra_attempts``. A retry by the SDK
after an unanswered row (``upstream_status`` 0) is a new request: its answer is
metered, the abandoned request's cost is not. The route sends a
forced ``tool_choice`` as "auto": the upstream answered 400 to "required"
(live probe, 2026-12-13), so a forced call answered with text is re-asked
with the same request (``ManagerMeter.generate``).

Failures: a failed store write is recorded by ``recording_store_class``,
because LangMem never reads its write futures. A failed generation is
recovered when its turn completes anyway: in trustcall's ``extract_updates``
node by a later success there (trustcall runs that node again after an error:
``_ExtractUpdates.invoke`` answers with a "Fix the validation error" message,
``trustcall/_base.py:1016-1030``, and ``validate_or_retry`` routes the turn back,
``:343-351``; that success is a retry of the same task),
or by a run of the turn that completes (which also supersedes the store
writes of the earlier run). A forced call still missing after its re-asks
fails the round (``required_tool_call_unrecovered``): the forced request was
answered without a tool call after its re-asks.
An exception in trustcall's ``extract`` node leaves the turn (``_Extract``
has no try). The harness runs a turn again only for transient errors
(``_is_transient``), up to ``manager_max_retries`` times
(``LangMemBackend._process``), and the shipped ``configs/langmem.json`` sets
that to 0, so such a failure fails the round. A failure in trustcall's
``patch`` node is not recovered: ``_Patch.invoke`` swallows the model
exception and ends the branch (``trustcall/_base.py:1096-1101``), so the
fixable call is lost. Invalid tool calls are repaired by that node
(``PatchFunctionErrors``); a patch reply with no tool call applies nothing,
and trustcall then reads ``tool_call_id`` from a state that lacks it
(``trustcall/_base.py:1106``, AttributeError). The forced-call re-asks cover
that node, so the round fails with that error only once they are exhausted.
That AttributeError occurs only when a patch-node answer carries no tool call,
which a provider that honours ``required`` does not return
(``trustcall/_base.py:1106``; ExtractionState has no tool_call_id).
Any failure left unrecovered, and any failed store write of the completed
try, fails the round, and so the family. A generation the arm's call budget
refuses sends no request: it is a failed generation of its node that no later
generation settles, and the round fails with ``BudgetExceeded`` (the probe's
status is ``budget_exceeded``), even where trustcall absorbed the refusal.

The heavy optional dependencies (``langmem``, ``langchain-openai``,
``langgraph``) are imported lazily, only inside the production factory.
Unit tests inject a fake ``engine_factory``.
"""

from __future__ import annotations

import functools
import importlib.metadata
import json
import logging
import os
import re
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable

from harness.codex_transcript import as_text, tool_call_parts, tool_result_id
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError
from harness.session_action_baselines import (
    MemoryContext,
    SessionActionError,
    pack_complete_context,
    token_count,
)
from harness.session_action_providers import (
    BudgetExceeded,
    GenerationGate,
    estimate_prompt_tokens,
)

LANGMEM_PIN = "0.0.30"
# The openai SDK under langchain_openai's ChatOpenAI and OpenAIEmbeddings:
# the version this arm is measured with (pyproject extra ``langmem``).
OPENAI_PIN = "2.6.1"
# LangMem's quickstarts store memories under a fixed namespace; the
# per-user template ``("memories", "{langgraph_user_id}")`` is the
# function default, but the background quickstart passes ``("memories",)``
# and every family here owns its own store anyway.
LANGMEM_NAMESPACE: tuple[str, ...] = ("memories",)
# ``BaseStore.search`` default ``limit`` (langgraph.store.base); the
# scenario ``top_k=8`` is not applied by this arm.
LANGMEM_SEARCH_LIMIT = 10
# Shipped ``create_memory_store_manager`` defaults, recorded in the
# manifest so a reader can see nothing was tuned. ``enable_updates``
# is recorded as the effective value only: it is NOT a factory
# parameter (``MemoryStoreManager`` never passes it), so the shipped
# ``create_memory_manager`` default (True) governs. ``namespace`` here
# is the quickstart pattern this arm passes explicitly, not the
# factory default.
LANGMEM_MANAGER_DEFAULTS: dict[str, Any] = {
    "schemas": "Memory (built-in)",
    "instructions": "_MEMORY_INSTRUCTIONS (built-in)",
    "enable_inserts": True,
    "enable_updates": True,
    "enable_deletes": False,
    "query_model": None,
    "query_limit": 5,
    "phases": [],
    "default": None,
    "default_factory": None,
    "namespace": list(LANGMEM_NAMESPACE),
}
# A forced tool call (tool_choice required, any or a named function) that
# comes back as text is re-asked with the same request this many times. The
# provider answered 400 to "required" in a live probe on 2026-12-13 (see the
# manifest), so the choice is emulated here; each re-ask is one metered
# generation of its own.
LANGMEM_REQUIRED_REASKS = 2
# trustcall (LangMem's extractor) validates every tool call and may re-ask the
# model to patch invalid ones, up to DEFAULT_MAX_ATTEMPTS=3; each of those
# generations may itself be re-asked (LANGMEM_REQUIRED_REASKS). Guard reserve
# per manager call for the derived ``max_calls``.
LANGMEM_CALLS_PER_INVOKE_RESERVE = 3 * (1 + LANGMEM_REQUIRED_REASKS)

LANGMEM_RENDER_DEVIATION = (
    "langmem background memory manager (create_memory_store_manager, "
    "langmem 0.0.30, background_quickstart pattern): one manager invoke "
    "per finished turn (planner record: whole round or boundary "
    "fragment) with that turn's messages in OpenAI chat format -- user, "
    "assistant text, assistant tool_calls and tool results verbatim in "
    "source order; system messages are not passed. The namespace "
    '("memories",) is the background quickstart\'s pattern, not the '
    'factory default ("memories", "{langgraph_user_id}"); each '
    "family owns its own store, so no per-user templating applies. "
    "Shipped manager defaults (Memory schema, built-in instructions, "
    "inserts on, deletes off, query_limit 5, no query_model, no "
    "phases, no default, no default_factory). enable_updates is not a "
    "create_memory_store_manager parameter and MemoryStoreManager does "
    "not pass one, so create_memory_manager's shipped default (True) "
    "is the effective value. InMemoryStore with an embedding index on "
    "the shared embedder. No separate reflection pass exists in the "
    "product; ReflectionExecutor debouncing collapses to per-turn "
    "processing in a replay. Probe reads store.search at the shipped "
    "BaseStore.search default limit 10 (the scenario top_k=8 is not "
    "applied by this arm) and injects memory texts in rank order "
    "with no benchmark injection cap. Session timestamps are not passed: "
    "LangMem has no event-time input."
)

_TRANSIENT_MARKERS = (
    "429",
    "502",
    "503",
    "504",
    "rate limit",
    "rate_limit",
    "too many requests",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "timed out",
    "timeout",
)
_PLACEHOLDER_RE = re.compile(r"<[^>]+>")

_TOP_KEYS = frozenset({"schema_version", "llm", "embedder", "limits"})
_LLM_KEYS = frozenset({"model", "base_url", "api_key_env", "api_key_token_file"})
_EMBEDDER_KEYS = frozenset(
    {"base_url", "model", "dimensions", "api_key_env", "api_key_token_file"}
)
_LIMITS_KEYS = frozenset(
    {
        "max_manager_calls_per_family",
        "max_manager_calls_per_run",
        "timeout_s",
        "manager_max_retries",
        "search_max_retries",
    }
)


# ---------------------------------------------------------------------------
# Config validation / resolution
# ---------------------------------------------------------------------------


def _fail(message: str) -> SessionActionError:
    return SessionActionError(f"langmem config: {message}")


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    extra = sorted(set(obj) - allowed)
    if extra:
        raise _fail(f"unknown keys in {label}: {extra}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise _fail(f"{key} must be an object")
    return value


def _non_empty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{label} must be a non-empty string")
    if _PLACEHOLDER_RE.search(value):
        raise _fail(f"{label} still contains a <placeholder>")
    return value


def _optional_name(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{label} must be a non-empty string or null")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _fail(f"{label} must be a positive integer")
    return value


def _non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _fail(f"{label} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class ResolvedLangMemConfig:
    llm_model: str
    llm_base_url: str
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    embedder_base_url: str
    embedder_model: str
    embedder_dimensions: int
    embedder_api_key_env: str | None
    embedder_api_key_token_file: str | None
    max_manager_calls_per_family: int
    max_manager_calls_per_run: int
    timeout_s: float
    manager_max_retries: int
    search_max_retries: int
    # Shared run settings (provider.json), filled by the runner.
    temperature: float = 0.0
    reasoning_effort: str | None = None

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        return {
            "llm": {
                "client": "langchain_openai.ChatOpenAI",
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "temperature": self.temperature,
                "reasoning_effort": self.reasoning_effort,
                "api_key": None,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
            },
            "embedder": {
                "client": "langchain_openai.OpenAIEmbeddings",
                "base_url": self.embedder_base_url,
                "model": self.embedder_model,
                "dimensions": self.embedder_dimensions,
                "api_key": None,
                "api_key_env": self.embedder_api_key_env,
                "api_key_token_file": self.embedder_api_key_token_file,
            },
            "store": {
                "provider": "langgraph.store.memory.InMemoryStore",
                "index_fields": ["$"],
                "scope": "one store per scenario family",
            },
            "manager": dict(LANGMEM_MANAGER_DEFAULTS),
            "search": {"limit": LANGMEM_SEARCH_LIMIT},
            "limits": {
                "max_manager_calls_per_family": self.max_manager_calls_per_family,
                "max_manager_calls_per_run": self.max_manager_calls_per_run,
                "timeout_s": self.timeout_s,
                "manager_max_retries": self.manager_max_retries,
                "search_max_retries": self.search_max_retries,
            },
        }


def validate_langmem_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None,
    run_model: str | None = None,
) -> ResolvedLangMemConfig:
    """Validate the LangMem template strictly; resolve run inheritance."""

    if not isinstance(raw, Mapping):
        raise _fail("expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise _fail(str(exc)) from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise _fail("schema_version must be 1")

    llm = _section(raw, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    model = llm.get("model")
    if model is None:
        model = run_model
    llm_model = _non_empty(model, "llm.model")
    base_url = llm.get("base_url")
    if base_url is None:
        if not run_base_url:
            raise _fail("llm.base_url is null and no run base_url to inherit")
        base_url = run_base_url
    llm_base_url = _non_empty(base_url, "llm.base_url")

    embedder = _section(raw, "embedder")
    _check_keys(embedder, _EMBEDDER_KEYS, "embedder")
    emb_base = _non_empty(embedder.get("base_url"), "embedder.base_url")
    emb_model = _non_empty(embedder.get("model"), "embedder.model")
    dimensions = _positive_int(embedder.get("dimensions"), "embedder.dimensions")

    limits = _section(raw, "limits")
    _check_keys(limits, _LIMITS_KEYS, "limits")
    timeout_raw = limits.get("timeout_s", 300)
    if (
        isinstance(timeout_raw, bool)
        or not isinstance(timeout_raw, (int, float))
        or float(timeout_raw) <= 0
    ):
        raise _fail("limits.timeout_s must be > 0")

    return ResolvedLangMemConfig(
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_api_key_env=_optional_name(llm.get("api_key_env"), "llm.api_key_env"),
        llm_api_key_token_file=_optional_name(
            llm.get("api_key_token_file"), "llm.api_key_token_file"
        ),
        embedder_base_url=emb_base,
        embedder_model=emb_model,
        embedder_dimensions=dimensions,
        embedder_api_key_env=_optional_name(
            embedder.get("api_key_env"), "embedder.api_key_env"
        ),
        embedder_api_key_token_file=_optional_name(
            embedder.get("api_key_token_file"), "embedder.api_key_token_file"
        ),
        max_manager_calls_per_family=_positive_int(
            limits.get("max_manager_calls_per_family"),
            "limits.max_manager_calls_per_family",
        ),
        max_manager_calls_per_run=_positive_int(
            limits.get("max_manager_calls_per_run"),
            "limits.max_manager_calls_per_run",
        ),
        timeout_s=float(timeout_raw),
        manager_max_retries=_non_negative_int(
            limits.get("manager_max_retries", 0), "limits.manager_max_retries"
        ),
        search_max_retries=_non_negative_int(
            limits.get("search_max_retries", 0), "limits.search_max_retries"
        ),
    )


def resolve_secret(env_name: str | None, token_file: str | None, label: str) -> str:
    """Resolve a credential by reference (env name wins, else token file).

    Values are returned for in-memory use only and are never logged or
    placed into manifests/digests.
    """

    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    if token_file:
        from pathlib import Path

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


# ---------------------------------------------------------------------------
# Turn rendering: corpus messages -> OpenAI chat messages
# ---------------------------------------------------------------------------


def _raw_tool_calls(message: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """(id, name, arguments-string) per call; the source string kept verbatim."""

    out: list[tuple[str, str, str]] = []
    raw = message.get("tool_calls")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return out
    parsed = tool_call_parts(message)
    position = 0
    for call in raw:
        if not isinstance(call, Mapping):
            continue
        call_id, name, parsed_args = parsed[position]
        position += 1
        function = call.get("function")
        source = (
            function.get("arguments")
            if isinstance(function, Mapping)
            else call.get("arguments", call.get("input"))
        )
        if isinstance(source, str):
            arguments = source
        else:
            arguments = json.dumps(
                parsed_args if parsed_args is not None else {}, ensure_ascii=False
            )
        out.append((call_id, name, arguments))
    return out


@dataclass
class TurnCounts:
    messages_fed: int = 0
    user_messages: int = 0
    assistant_messages: int = 0
    tool_calls: int = 0
    tool_results: int = 0
    system_dropped: int = 0
    empty_dropped: int = 0
    tool_results_without_id: int = 0


def openai_turn(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], TurnCounts]:
    """One finished turn as the OpenAI-format messages LangMem reads.

    Only the fields of the chat format are kept (``role``, ``content``,
    ``tool_calls``, ``tool_call_id``); harness-only keys such as the
    recorded ``timestamp`` are dropped because the format has no field
    for them. ``system`` messages and assistant messages with neither
    text nor tool calls are dropped; a tool result without a call id
    cannot be expressed in the format and is dropped and counted.
    """

    out: list[dict[str, Any]] = []
    counts = TurnCounts()
    for message in messages:
        role = str(message.get("role") or "")
        content = as_text(message.get("content"))
        if role == "user":
            if not content.strip():
                counts.empty_dropped += 1
                continue
            out.append({"role": "user", "content": content})
            counts.user_messages += 1
        elif role == "assistant":
            calls = _raw_tool_calls(message)
            if not content.strip() and not calls:
                counts.empty_dropped += 1
                continue
            row: dict[str, Any] = {"role": "assistant", "content": content}
            if calls:
                row["tool_calls"] = [
                    {
                        "id": call_id or f"call_{len(out)}_{position}",
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                    for position, (call_id, name, arguments) in enumerate(calls)
                ]
                counts.tool_calls += len(calls)
            out.append(row)
            counts.assistant_messages += 1
        elif role == "tool":
            call_id = tool_result_id(message)
            if not call_id:
                counts.tool_results_without_id += 1
                continue
            out.append({"role": "tool", "content": content, "tool_call_id": call_id})
            counts.tool_results += 1
        elif role == "system":
            counts.system_dropped += 1
        else:
            counts.empty_dropped += 1
    counts.messages_fed = len(out)
    return out, counts


# ---------------------------------------------------------------------------
# Metering of manager LLM calls
# ---------------------------------------------------------------------------


def _usage_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _usage_from_chat_result(
    result: Any,
) -> tuple[tuple[int, int, int], bool]:
    """(prompt, completion, cached) tokens plus whether usage was found.

    ``parsed`` is False when neither a generation's ``usage_metadata``
    mapping nor the result's ``llm_output`` token-usage mapping is
    present: the generation happened but its token usage could not be
    read, so its cost cannot be settled honestly.
    """

    prompt = completion = cached = 0
    found = False
    for generation in getattr(result, "generations", None) or ():
        message = getattr(generation, "message", None)
        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, Mapping):
            found = True
            prompt += _usage_int(usage.get("input_tokens"))
            completion += _usage_int(usage.get("output_tokens"))
            details = usage.get("input_token_details")
            if isinstance(details, Mapping):
                cached += _usage_int(details.get("cache_read"))
    if found:
        return (prompt, completion, cached), True
    llm_output = getattr(result, "llm_output", None)
    token_usage = (
        llm_output.get("token_usage") if isinstance(llm_output, Mapping) else None
    )
    if isinstance(token_usage, Mapping):
        prompt = _usage_int(token_usage.get("prompt_tokens"))
        completion = _usage_int(token_usage.get("completion_tokens"))
        details = token_usage.get("prompt_tokens_details")
        if isinstance(details, Mapping):
            cached = _usage_int(details.get("cached_tokens"))
        return (prompt, completion, cached), True
    return (prompt, completion, cached), False


def usage_from_chat_result(result: Any) -> tuple[int, int, int]:
    """(prompt, completion, cached) tokens from a LangChain ``ChatResult``."""

    return _usage_from_chat_result(result)[0]


def _describe_exception(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def tool_call_required(tool_choice: Any) -> bool:
    """True when a bound ``tool_choice`` demands a tool call.

    ``bind_tools`` has already mapped ``any`` to ``required`` and a tool
    name to a named-function object; ``any`` is accepted as well for a
    caller that binds the raw value. ``auto`` and ``none`` demand nothing.
    """

    if isinstance(tool_choice, str):
        return tool_choice in ("required", "any")
    if isinstance(tool_choice, Mapping):
        return tool_choice.get("type") == "function"
    return False


class StoreWriteRecorder:
    """Failed and in-flight store writes of one family (thread-safe).

    LangMem submits its store writes to a thread pool and never reads the
    futures, so a write that raises is otherwise lost without a trace.
    The recording store counts every write that raised here, and the
    backend waits for the writes still in flight (``wait_idle``) before it
    judges a round.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._in_flight = 0
        self.started = 0
        self.failed = 0
        self.last_error: str | None = None

    @contextmanager
    def write(self) -> Iterator[None]:
        with self._cond:
            self._in_flight += 1
            self.started += 1
        try:
            yield
        except BaseException as exc:
            with self._cond:
                self.failed += 1
                self.last_error = _describe_exception(exc)
            raise
        finally:
            with self._cond:
                self._in_flight -= 1
                self._cond.notify_all()

    def failed_count(self) -> int:
        with self._cond:
            return self.failed

    def wait_idle(self, timeout_s: float) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self._in_flight == 0, timeout=timeout_s)


@functools.lru_cache(maxsize=1)
def recording_store_class() -> type:
    """The quickstart's InMemoryStore, recording its failed batch writes.

    ``BaseStore.put``/``aput`` delegate to ``batch``/``abatch``, so wrapping
    those two covers every write. Search ops pass through unrecorded: a
    failed search is not a lost write (it raises to the caller). Langgraph
    is imported here, lazily, like the rest of the production path.
    """

    from langgraph.store.base import PutOp
    from langgraph.store.memory import InMemoryStore

    class RecordingInMemoryStore(InMemoryStore):
        def __init__(self, *, index: Any, recorder: StoreWriteRecorder) -> None:
            super().__init__(index=index)
            self._recorder = recorder

        def batch(self, ops):  # type: ignore[no-untyped-def]
            ops = list(ops)
            if not any(isinstance(op, PutOp) for op in ops):
                return super().batch(ops)
            with self._recorder.write():
                return super().batch(ops)

        async def abatch(self, ops):  # type: ignore[no-untyped-def]
            ops = list(ops)
            if not any(isinstance(op, PutOp) for op in ops):
                return await super().abatch(ops)
            with self._recorder.write():
                return await super().abatch(ops)

    return RecordingInMemoryStore


# Trustcall (LangMem's extractor) logs every tool call it drops on the
# "extraction" logger at WARNING or ERROR (validation, patch or unknown-
# schema failures; retries are silent and are not counted). The family
# meter is carried in a context variable: langgraph copies the context
# into the threads that run trustcall's nodes, so a drop is attributed to
# the family whose turn produced it.
_TRUSTCALL_LOGGER = "extraction"
_ACTIVE_METER: ContextVar[Any] = ContextVar("memroi_langmem_meter", default=None)
_observer_lock = threading.Lock()
_observer_installed = False


class _TrustcallDropObserver(logging.Handler):
    """Counts WARNING and ERROR records on trustcall's logger into the family
    whose turn is running (``trustcall_drop_warnings``). One lost tool call
    can log several records, so this counts records, not dropped calls."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        meter = _ACTIVE_METER.get()
        if meter is not None and meter.observe_hook is not None:
            meter.observe_hook("trustcall_drop_warnings")


def install_trustcall_observer() -> None:
    """Attach the drop counter to trustcall's logger once per process."""

    global _observer_installed
    with _observer_lock:
        if not _observer_installed:
            logging.getLogger(_TRUSTCALL_LOGGER).addHandler(_TrustcallDropObserver())
            _observer_installed = True


# trustcall re-runs its extract_updates node after an error (validate_or_retry
# loops back to that node), so an error there can be recovered by a later
# generation of that node. Its extract node has no retry (the error leaves the
# graph) and its patch node ends the branch on an error with no retry (that
# memory update is dropped). Those errors stand unless the turn is run again
# and completes. The patch branches run in parallel, so a patch generation is
# only ever matched to its own re-ask loop.
_IN_NODE_RECOVERABLE = "extract_updates"


@dataclass(frozen=True)
class _Generation:
    """One metered generation of a round, for the recovery rule."""

    loop: int
    node: str | None
    attempt: int
    failed: bool
    forced: bool
    answered: bool
    detail: str | None = None
    # A refusal by the arm's call budget: no request was sent (see ManagerMeter.run).
    budget: bool = False


@dataclass(frozen=True)
class RoundOutcome:
    """How one round's generations settle (see ``_classify_round``)."""

    recovered: int = 0
    unrecovered: int = 0
    required_unrecovered: int = 0
    detail: str | None = None
    budget_refused: int = 0


def _graph_node(run_manager: Any) -> str | None:
    metadata = getattr(run_manager, "metadata", None) or {}
    node = metadata.get("langgraph_node")
    return str(node) if node else None


def _answered_with_call(result: Any) -> bool:
    return any(
        getattr(getattr(generation, "message", None), "tool_calls", None)
        for generation in getattr(result, "generations", None) or ()
    )


def _classify_round(
    events: list[_Generation], final_attempt: int, succeeded: bool
) -> RoundOutcome:
    """Judge a round's failed generations and forced calls still missing.

    A generation refused by the arm's call budget is never settled: it sent no
    request, and the guard stays exhausted for every later generation of the
    arm, so the round fails with the budget as its cause. Any other event is
    settled when the turn ran again and completed (the event belongs to an
    earlier attempt than the one that completed), or when it is a failure in
    ``extract_updates`` and a later generation of that same node succeeded
    (trustcall re-runs that node after an error, trustcall/_base.py:343-351).
    A failure that is not settled is unrecovered and fails the round. A forced
    call still missing is counted once, at the last reply of its re-ask loop,
    and only when that loop is not settled.
    """

    recovered = unrecovered = required = refused = 0
    detail: str | None = None
    for index, event in enumerate(events):
        if event.budget:
            refused += 1
            unrecovered += 1
            detail = event.detail
            continue
        if not event.failed and (not event.forced or event.answered):
            continue
        later = events[index + 1 :]
        settled = (
            (succeeded and event.attempt < final_attempt)
            or (
                event.node == _IN_NODE_RECOVERABLE
                and any(
                    other.node == event.node
                    and not other.failed
                    and (not other.forced or other.answered)
                    for other in later
                )
            )
        )
        if event.failed:
            if settled:
                recovered += 1
            else:
                unrecovered += 1
                detail = event.detail
        elif not settled and not any(other.loop == event.loop for other in later):
            required += 1
    return RoundOutcome(recovered, unrecovered, required, detail, refused)


class ManagerMeter:
    """Routes every manager LLM generation through the arm's GenerationGate.

    Order per generation: semaphore -> guard.reserve() -> limiter.acquire()
    -> HTTP, then the USD cost is settled from the provider-reported
    usage. A failed generation keeps its reserved guard slot and settles
    zero. ``settle_hook(prompt, completion, cached, cost, failed,
    unparsed)`` feeds the backend's counters: ``failed`` marks a call
    that raised (its upstream spend, if any, is unknown) and
    ``unparsed`` a completed call whose token usage could not be read. A
    generation the arm's call budget refuses sends no request: it is recorded
    as a failed generation of its node (``budget``) and settles nothing.

    ``generate`` is the chat model's entry point. It meters one attempt per
    ``run``; for a forced tool choice answered without a tool call it
    re-asks the same request (``LANGMEM_REQUIRED_REASKS`` times). The
    backend brackets each turn with ``begin_round``/``end_round`` and
    numbers the turn's tries with ``begin_attempt``; ``end_round`` judges
    the turn's generations (``_classify_round``).

    ``observe_hook(name)`` counts what a reply shows (``_observe_reply``),
    the forced-call re-asks and the trustcall drop warnings of this family.
    ``writes`` records the family's store writes; the engine's store is built
    on it.
    """

    def __init__(
        self,
        gate: GenerationGate | None,
        settle_hook: Callable[[int, int, int, float, bool, bool], None] | None = None,
        observe_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.gate = gate
        self.settle_hook = settle_hook
        self.observe_hook = observe_hook
        self.writes = StoreWriteRecorder()
        self._lock = threading.Lock()
        self._events: list[_Generation] = []
        self._attempt = -1
        self._loops = 0

    # -- the round's bookkeeping -------------------------------------------------

    def begin_round(self) -> None:
        with self._lock:
            self._events = []
            self._attempt = -1

    def begin_attempt(self) -> None:
        with self._lock:
            self._attempt += 1

    def end_round(self, succeeded: bool) -> RoundOutcome:
        with self._lock:
            events, self._events = self._events, []
            final_attempt = self._attempt
        return _classify_round(events, final_attempt, succeeded)

    # -- generations -------------------------------------------------------------

    def generate(
        self,
        messages: Any,
        call: Callable[[], Any],
        *,
        tool_required: bool = False,
        node: str | None = None,
    ) -> Any:
        loop = self._next_loop()
        reply = self.run(
            messages, call, tool_required=tool_required, node=node, loop=loop
        )
        reasks = 0
        while tool_required and not _answered_with_call(reply):
            self._count("required_tool_call_missing")
            if reasks == LANGMEM_REQUIRED_REASKS:
                break
            reasks += 1
            self._count("required_tool_call_reasked")
            reply = self.run(
                messages, call, tool_required=tool_required, node=node, loop=loop
            )
        return reply

    def run(
        self,
        messages: Any,
        call: Callable[[], Any],
        *,
        tool_required: bool = False,
        node: str | None = None,
        loop: int | None = None,
    ) -> Any:
        if loop is None:
            loop = self._next_loop()
        gate = self.gate
        if gate is None:
            try:
                result = call()
            except BaseException as exc:
                self._failed(loop, node, tool_required, exc)
                if self.settle_hook is not None:
                    self.settle_hook(0, 0, 0, 0.0, True, False)
                raise
            (prompt, completion, cached), parsed = _usage_from_chat_result(result)
            self._answered(loop, node, tool_required, result)
            if self.settle_hook is not None:
                self.settle_hook(prompt, completion, cached, 0.0, False, not parsed)
            return result
        with gate.semaphore:
            try:
                gate.guard.reserve()
            except BudgetExceeded as exc:
                # A refused reserve sends no request: it takes no slot, spends
                # nothing, settles nothing and has no route row. It is still a
                # failed generation of its node, and the round fails on it.
                self._failed(loop, node, tool_required, exc, budget=True)
                raise
            prompt = completion = cached = 0
            failed = False
            unparsed = False
            try:
                if gate.limiter is not None:
                    gate.limiter.acquire(estimate_prompt_tokens(_jsonable(messages)))
                result = call()
                (prompt, completion, cached), parsed = _usage_from_chat_result(result)
                unparsed = not parsed
                self._answered(loop, node, tool_required, result)
                return result
            except BaseException as exc:
                failed = True
                self._failed(loop, node, tool_required, exc)
                raise
            finally:
                cost = gate.cost_usd(prompt, completion, cached)
                gate.guard.record_cost(cost)
                if self.settle_hook is not None:
                    self.settle_hook(prompt, completion, cached, cost, failed, unparsed)

    def _next_loop(self) -> int:
        with self._lock:
            self._loops += 1
            return self._loops

    def _failed(
        self,
        loop: int,
        node: str | None,
        forced: bool,
        exc: BaseException,
        *,
        budget: bool = False,
    ) -> None:
        self._record(
            loop=loop,
            node=node,
            forced=forced,
            failed=True,
            answered=False,
            detail=_describe_exception(exc),
            budget=budget,
        )

    def _answered(
        self, loop: int, node: str | None, forced: bool, result: Any
    ) -> None:
        self._observe_reply(result)
        self._record(
            loop=loop,
            node=node,
            forced=forced,
            failed=False,
            answered=_answered_with_call(result),
        )

    def _record(
        self,
        *,
        loop: int,
        node: str | None,
        forced: bool,
        failed: bool,
        answered: bool = False,
        detail: str | None = None,
        budget: bool = False,
    ) -> None:
        with self._lock:
            self._events.append(
                _Generation(
                    loop, node, self._attempt, failed, forced, answered, detail, budget
                )
            )

    def _count(self, name: str) -> None:
        if self.observe_hook is not None:
            self.observe_hook(name)

    def _observe_reply(self, result: Any) -> None:
        """Count what one completed reply shows: finish_reason ``length``
        (``length_truncations``) and neither text nor a tool call
        (``empty_responses``). Counters only; neither fails a round."""

        if self.observe_hook is None:
            return
        for generation in getattr(result, "generations", None) or ():
            message = getattr(generation, "message", None)
            info = getattr(generation, "generation_info", None) or {}
            meta = getattr(message, "response_metadata", None) or {}
            finish = info.get("finish_reason") or meta.get("finish_reason")
            if finish == "length":
                self._count("length_truncations")
            tool_calls = getattr(message, "tool_calls", None) or []
            if not tool_calls and not as_text(getattr(message, "content", "")).strip():
                self._count("empty_responses")


def _jsonable(messages: Any) -> Any:
    out = []
    for message in messages or ():
        content = getattr(message, "content", message)
        out.append(content if isinstance(content, (str, list, dict)) else str(content))
    return out


def metered_chat_class(base_cls: type) -> type:
    """Subclass a LangChain chat model so each generation is metered.

    LangMem binds tools on the model and calls it through trustcall; every
    path ends in ``_generate``/``_agenerate`` of the same instance, so the
    override sees every generation exactly once.
    """

    from pydantic import PrivateAttr

    class MeteredChatModel(base_cls):  # type: ignore[misc, valid-type]
        _memroi_meter: Any = PrivateAttr(default=None)

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            meter = self._memroi_meter
            parent = super()._generate
            if meter is None:
                return parent(messages, stop=stop, run_manager=run_manager, **kwargs)
            # The bound tool_choice is read here, before the route rewrites
            # it for the provider (the route's ledger shows the rewrite).
            return meter.generate(
                messages,
                lambda: parent(messages, stop=stop, run_manager=run_manager, **kwargs),
                tool_required=tool_call_required(kwargs.get("tool_choice")),
                node=_graph_node(run_manager),
            )

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            # The arm only calls the sync path; keep async metered too by
            # delegating to the sync generation in a worker thread.
            import asyncio

            return await asyncio.to_thread(
                self._generate, messages, stop, None, **kwargs
            )

    MeteredChatModel.__name__ = f"Metered{base_cls.__name__}"
    return MeteredChatModel


# ---------------------------------------------------------------------------
# Engine: the LangMem store + manager of one family
# ---------------------------------------------------------------------------


class LangMemEngine:
    """One family's LangMem objects: an indexed store and its manager."""

    def __init__(self, manager: Any, store: Any) -> None:
        self.manager = manager
        self.store = store

    def process_turn(self, messages: list[dict[str, Any]]) -> Any:
        return self.manager.invoke({"messages": messages})

    def search(self, query: str) -> list[Any]:
        return list(
            self.store.search(LANGMEM_NAMESPACE, query=query, limit=LANGMEM_SEARCH_LIMIT)
        )

    def close(self) -> None:
        self.manager = None
        self.store = None


def build_engine(
    chat_model: Any,
    embeddings: Any,
    dims: int,
    recorder: StoreWriteRecorder | None = None,
) -> LangMemEngine:
    """Wire LangMem exactly as the background quickstart does.

    The store is the quickstart's InMemoryStore with its failed writes
    recorded on ``recorder`` (a new one when the caller shares none).
    """

    from langmem import create_memory_store_manager

    recorder = recorder if recorder is not None else StoreWriteRecorder()
    store = recording_store_class()(
        index={"dims": int(dims), "embed": embeddings}, recorder=recorder
    )
    manager = create_memory_store_manager(
        chat_model, namespace=LANGMEM_NAMESPACE, store=store
    )
    return LangMemEngine(manager, store)


def langmem_installed_version() -> str:
    try:
        return importlib.metadata.version("langmem")
    except importlib.metadata.PackageNotFoundError:
        return ""


def openai_installed_version() -> str:
    try:
        return importlib.metadata.version("openai")
    except importlib.metadata.PackageNotFoundError:
        return ""


def dependency_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in (
        "langmem",
        "langgraph",
        "langchain-core",
        "langchain-openai",
        "trustcall",
        "openai",
    ):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = ""
    return out


def production_engine(
    config: ResolvedLangMemConfig, meter: ManagerMeter
) -> LangMemEngine:
    """Build the real LangMem engine. Lazy imports; version pinned."""

    version = langmem_installed_version()
    if not version:
        raise SessionActionError(
            "langmem arm requires the langmem extra: pip install '.[langmem]' "
            f"(langmem=={LANGMEM_PIN})"
        )
    if version != LANGMEM_PIN:
        raise SessionActionError(
            f"langmem arm requires langmem=={LANGMEM_PIN}, found {version}: "
            "pip install '.[langmem]'"
        )
    openai_version = openai_installed_version()
    if openai_version != OPENAI_PIN:
        raise SessionActionError(
            f"langmem arm requires openai=={OPENAI_PIN}, found "
            f"{openai_version or 'none'}: pip install '.[langmem]'"
        )
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    llm_key = resolve_secret(
        config.llm_api_key_env, config.llm_api_key_token_file, "llm"
    )
    emb_key = resolve_secret(
        config.embedder_api_key_env, config.embedder_api_key_token_file, "embedder"
    )
    # No reasoning option on the chat model: the run's /langmem/ route
    # sets memory_reasoning_effort on every LLM call, in the upstream's own
    # request style (one owner, as for the mem0 route). Setting it here as
    # well would send a second effort that the route then replaces.
    chat_kwargs: dict[str, Any] = {
        "model": config.llm_model,
        "base_url": config.llm_base_url,
        "api_key": llm_key,
        "temperature": config.temperature,
        "timeout": config.timeout_s,
        # max_retries is not set: the SDK's default retries are separate route
        # requests, each ledgered (see the module docstring).
    }
    chat_model = metered_chat_class(ChatOpenAI)(**chat_kwargs)
    chat_model._memroi_meter = meter
    # check_embedding_ctx_length=False: send text, not tiktoken ids, to a
    # non-OpenAI OpenAI-compatible embedding server.
    embeddings = OpenAIEmbeddings(
        model=config.embedder_model,
        base_url=config.embedder_base_url,
        api_key=emb_key,
        check_embedding_ctx_length=False,
        timeout=config.timeout_s,
    )
    probe = embeddings.embed_query("dimension probe")
    if len(probe) != config.embedder_dimensions:
        raise SessionActionError(
            "langmem config: embedder returned "
            f"{len(probe)} dims, config says {config.embedder_dimensions}"
        )
    return build_engine(
        chat_model, embeddings, config.embedder_dimensions, recorder=meter.writes
    )


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


def _is_transient(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if isinstance(status, int) and status in (429, 502, 503, 504):
        return True
    text = f"{type(exc).__name__}: {exc}".casefold()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def memory_text(item: Any) -> str:
    """The memory text of one store hit (``Memory`` schema: its content)."""

    value = getattr(item, "value", item)
    if not isinstance(value, Mapping):
        return ""
    content = value.get("content", value)
    if isinstance(content, Mapping):
        if set(content) == {"content"} and isinstance(content["content"], str):
            return content["content"]
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


@dataclass
class _Counters:
    manager_calls: int = 0
    retried_manager_calls: int = 0
    llm_calls: int = 0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_cached_tokens: int = 0
    llm_cost_usd: float = 0.0
    # Generations that raised: no answer came back. Counted at the meter, so a
    # failure that trustcall absorbed and retried past is counted too; a round
    # with one fails the family (see _close_round).
    failed_generations: int = 0
    recovered_generation_failures: int = 0
    unrecovered_generation_failures: int = 0
    # Generations the arm's call budget refused before any request was sent.
    # They are unrecovered failures too, but not failed_generations: no call
    # was made, so no spend is unknown and no call is metered.
    budget_refused_generations: int = 0
    store_put_failures: int = 0
    empty_extractions: int = 0
    length_truncations: int = 0
    empty_responses: int = 0
    required_tool_call_missing: int = 0
    required_tool_call_reasked: int = 0
    required_tool_call_unrecovered: int = 0
    trustcall_drop_warnings: int = 0
    unparsed_generations: int = 0
    metering_complete: bool = False
    search_calls: int = 0
    retried_search_calls: int = 0
    records_submitted: int = 0
    empty_records: int = 0
    messages_fed: int = 0
    tool_calls_fed: int = 0
    tool_results_fed: int = 0
    system_dropped: int = 0
    tool_results_without_id: int = 0
    fed_benchmark_tokens: int = 0
    manager_duration_ms_max: float = 0.0
    manager_duration_ms_last: float = 0.0
    search_duration_ms_max: float = 0.0
    search_duration_ms_last: float = 0.0
    cap_exceeded: bool = False


# Counters that a completed reply or a trustcall drop can increment.
_OBSERVED_COUNTERS = frozenset(
    {
        "length_truncations",
        "empty_responses",
        "required_tool_call_missing",
        "required_tool_call_reasked",
        "trustcall_drop_warnings",
    }
)

EngineFactory = Callable[[ResolvedLangMemConfig, ManagerMeter], Any]


class LangMemBackend:
    """Continuous LangMem memory of one scenario family."""

    name = "langmem"

    def __init__(
        self,
        config: ResolvedLangMemConfig,
        *,
        scenario_id: str,
        budget_tokens: int | None,
        engine_factory: EngineFactory | None = None,
        run_counter: dict[str, int] | None = None,
        run_lock: threading.Lock | None = None,
        generation_gate: GenerationGate | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.scenario_id = str(scenario_id)
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        self._engine_factory = engine_factory or production_engine
        self._run_counter = run_counter if run_counter is not None else {}
        self._run_counter.setdefault("manager_calls", 0)
        self._run_lock = run_lock or threading.Lock()
        self._stats = _Counters()
        self._stats_lock = threading.Lock()
        self._error: BaseException | None = None
        self._engine: Any = None
        self._sleep = sleep
        self._meter = ManagerMeter(
            generation_gate, settle_hook=self._settle, observe_hook=self._observe
        )

    # -- lifecycle -------------------------------------------------------------

    def prepare(self) -> None:
        install_trustcall_observer()
        if self._engine is None:
            self._engine = self._engine_factory(self.config, self._meter)

    def close(self) -> None:
        engine = self._engine
        self._engine = None
        close = getattr(engine, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _settle(
        self,
        prompt: int,
        completion: int,
        cached: int,
        cost: float,
        failed: bool = False,
        unparsed: bool = False,
    ) -> None:
        with self._stats_lock:
            s = self._stats
            s.llm_calls += 1
            s.llm_prompt_tokens += int(prompt)
            s.llm_completion_tokens += int(completion)
            s.llm_cached_tokens += int(cached)
            s.llm_cost_usd += float(cost)
            if failed:
                s.failed_generations += 1
            if unparsed:
                s.unparsed_generations += 1
            # Metering is complete only when every generation so far
            # completed and its usage was parsed and settled; a failed
            # or unparsed generation may have spent upstream money we
            # did not book, so the settled cost is a lower bound.
            s.metering_complete = (
                s.failed_generations == 0 and s.unparsed_generations == 0
            )

    def _observe(self, name: str) -> None:
        if name not in _OBSERVED_COUNTERS:
            raise KeyError(f"unknown langmem counter {name!r}")
        with self._stats_lock:
            setattr(self._stats, name, getattr(self._stats, name) + 1)

    # -- ingest ----------------------------------------------------------------

    def _claim_call(self) -> None:
        cfg = self.config
        with self._stats_lock:
            if self._stats.manager_calls >= cfg.max_manager_calls_per_family:
                self._stats.cap_exceeded = True
                raise MemoryBackendError(
                    f"langmem family {self.scenario_id} exceeded "
                    f"max_manager_calls_per_family={cfg.max_manager_calls_per_family}"
                )
        with self._run_lock:
            if self._run_counter["manager_calls"] >= cfg.max_manager_calls_per_run:
                with self._stats_lock:
                    self._stats.cap_exceeded = True
                raise MemoryBackendError(
                    "langmem run exceeded "
                    f"max_manager_calls_per_run={cfg.max_manager_calls_per_run}"
                )
            self._run_counter["manager_calls"] += 1
        with self._stats_lock:
            self._stats.manager_calls += 1

    def ingest_rounds(self, segments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Process each planner record as one finished turn, in order.

        The return is the stage barrier: every manager call (and its
        store writes) has finished before this method returns.
        """

        self.prepare()
        submitted = 0
        for record in segments:
            messages, counts = openai_turn(record.get("messages") or ())
            with self._stats_lock:
                s = self._stats
                s.system_dropped += counts.system_dropped
                s.tool_results_without_id += counts.tool_results_without_id
                if not messages:
                    s.empty_records += 1
            if not messages:
                continue
            self._claim_call()
            with self._stats_lock:
                s = self._stats
                s.records_submitted += 1
                s.messages_fed += counts.messages_fed
                s.tool_calls_fed += counts.tool_calls
                s.tool_results_fed += counts.tool_results
                s.fed_benchmark_tokens += token_count(
                    json.dumps(messages, ensure_ascii=False)
                )
            self._process(messages, str(record.get("round_id") or ""))
            submitted += 1
        return {"records_submitted": submitted}

    def _process(self, messages: list[dict[str, Any]], round_id: str) -> None:
        meter = self._meter
        meter.begin_round()
        round_writes_before = meter.writes.failed_count()
        attempts = 0
        while True:
            started = time.perf_counter()
            meter.begin_attempt()
            attempt_writes_before = meter.writes.failed_count()
            token = _ACTIVE_METER.set(meter)
            try:
                result = self._engine.process_turn(messages)
            except Exception as exc:
                self._record_duration("manager", started)
                if attempts < self.config.manager_max_retries and _is_transient(exc):
                    attempts += 1
                    with self._stats_lock:
                        self._stats.retried_manager_calls += 1
                    self._sleep(0.5 * (2 ** (attempts - 1)))
                    continue
                # The error left the turn and no harness retry completed it.
                meter.writes.wait_idle(self.config.timeout_s)
                outcome, _writes_failed = self._settle_round(False, round_writes_before)
                if outcome.budget_refused:
                    # The budget is the cause whatever trustcall did with the
                    # refusal (a swallowed one, or a loop that ended in an error).
                    budget = self._budget_error(outcome, round_id)
                    self._error = budget
                    raise budget from exc
                self._error = exc
                cause = ""
                if outcome.required_unrecovered:
                    cause = (
                        " (cause: the forced request was answered without a tool "
                        f"call: {outcome.required_unrecovered} forced call(s) still "
                        f"missing after {LANGMEM_REQUIRED_REASKS} re-asks)"
                    )
                raise MemoryBackendError(
                    f"langmem manager failed for family {self.scenario_id} "
                    f"record {round_id}: {type(exc).__name__}: {exc}{cause}"
                ) from exc
            finally:
                _ACTIVE_METER.reset(token)
            self._record_duration("manager", started)
            self._close_round(
                result, round_id, round_writes_before, attempt_writes_before
            )
            return

    def _settle_round(
        self, succeeded: bool, writes_before: int
    ) -> tuple[RoundOutcome, int]:
        """Judge the round's generations and count its failed store writes."""

        outcome = self._meter.end_round(succeeded)
        writes_failed = self._meter.writes.failed_count() - writes_before
        with self._stats_lock:
            s = self._stats
            s.recovered_generation_failures += outcome.recovered
            s.unrecovered_generation_failures += outcome.unrecovered
            s.required_tool_call_unrecovered += outcome.required_unrecovered
            s.budget_refused_generations += outcome.budget_refused
            s.store_put_failures += writes_failed
        return outcome, writes_failed

    def _budget_error(self, outcome: RoundOutcome, round_id: str) -> BudgetExceeded:
        text = (
            f"langmem call budget exhausted for family {self.scenario_id} "
            f"record {round_id}: {outcome.budget_refused} manager generation(s) "
            f"refused by the arm's call budget"
        )
        if outcome.detail:
            text += f" (last: {outcome.detail})"
        return BudgetExceeded(text)

    def _close_round(
        self,
        result: Any,
        round_id: str,
        round_writes_before: int,
        attempt_writes_before: int,
    ) -> None:
        """Judge one finished round; a failure poisons the family.

        LangMem joins its own store writes before ``invoke`` returns, so the
        wait for the writes only bounds a write that did not. The round then
        fails on a generation the arm's call budget refused (the error is
        BudgetExceeded, whatever trustcall did with the refusal), on an
        unrecovered generation failure, on a forced call still missing after
        its re-asks, or on a failed store write of the completed try (see
        ``_classify_round``). A write that failed in an earlier try
        which the harness ran again is superseded by the completed try; it is
        counted in store_put_failures only. An empty extraction (the manager
        returned no memory write) is counted, not failed.
        """

        writes = self._meter.writes
        settled = writes.wait_idle(self.config.timeout_s)
        outcome, _round_writes_failed = self._settle_round(True, round_writes_before)
        writes_failed = writes.failed_count() - attempt_writes_before
        with self._stats_lock:
            if isinstance(result, list) and not result:
                self._stats.empty_extractions += 1
        if not settled:
            error = MemoryBackendError(
                f"langmem store writes did not settle within "
                f"{self.config.timeout_s:g}s for family {self.scenario_id} "
                f"record {round_id}"
            )
            self._error = error
            raise error
        if outcome.budget_refused:
            budget = self._budget_error(outcome, round_id)
            self._error = budget
            raise budget
        if outcome.unrecovered or outcome.required_unrecovered or writes_failed:
            parts = []
            if outcome.unrecovered:
                parts.append(
                    f"{outcome.unrecovered} LLM call(s) failed and were not recovered"
                )
            if outcome.required_unrecovered:
                parts.append(
                    f"{outcome.required_unrecovered} forced tool call(s) still "
                    f"missing after {LANGMEM_REQUIRED_REASKS} re-asks (each answered "
                    f"without a tool call)"
                )
            if writes_failed:
                parts.append(f"{writes_failed} store write(s) failed")
            detail = outcome.detail or (writes.last_error if writes_failed else None)
            text = (
                f"langmem round failed for family {self.scenario_id} "
                f"record {round_id}: {', '.join(parts)}"
            )
            if detail:
                text += f" (last: {detail})"
            error = MemoryBackendError(text)
            self._error = error
            raise error

    def _record_duration(self, kind: str, started: float) -> None:
        duration = (time.perf_counter() - started) * 1000.0
        with self._stats_lock:
            s = self._stats
            if kind == "manager":
                s.manager_duration_ms_last = duration
                s.manager_duration_ms_max = max(s.manager_duration_ms_max, duration)
            else:
                s.search_duration_ms_last = duration
                s.search_duration_ms_max = max(s.search_duration_ms_max, duration)

    # -- recall ----------------------------------------------------------------

    def recall(self, query: str) -> MemoryContext:
        self.prepare()
        attempts = 0
        while True:
            started = time.perf_counter()
            with self._stats_lock:
                self._stats.search_calls += 1
            try:
                hits = self._engine.search(query)
            except Exception as exc:
                self._record_duration("search", started)
                if attempts < self.config.search_max_retries and _is_transient(exc):
                    attempts += 1
                    with self._stats_lock:
                        self._stats.retried_search_calls += 1
                    self._sleep(0.5 * (2 ** (attempts - 1)))
                    continue
                self._error = exc
                raise MemoryBackendError(
                    f"langmem search failed for family {self.scenario_id}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            self._record_duration("search", started)
            break
        chunks = [text for text in (memory_text(hit) for hit in hits) if text.strip()]
        text, tokens, truncated, omitted, selected = pack_complete_context(
            chunks, self.budget_tokens, min_items=0
        )
        return MemoryContext(
            text=text,
            chunks=[chunks[index] for index in selected],
            tokens=tokens,
            item_count=len(selected),
            omitted_count=omitted,
            diagnostics={
                "backend": self.name,
                "scenario_id": self.scenario_id,
                "deviation": LANGMEM_RENDER_DEVIATION,
                "search_limit": LANGMEM_SEARCH_LIMIT,
                "returned_count": len(chunks),
                "selected_indices": selected,
                "omitted_count": omitted,
                "truncated": truncated,
            },
        )

    # -- stats -----------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            s = self._stats
            return {
                "scenario_id": self.scenario_id,
                "manager_calls": s.manager_calls,
                "retried_manager_calls": s.retried_manager_calls,
                "extraction_calls": s.llm_calls,
                "extraction_prompt_tokens": s.llm_prompt_tokens,
                "extraction_completion_tokens": s.llm_completion_tokens,
                "extraction_cached_tokens": s.llm_cached_tokens,
                "extraction_cost_usd": s.llm_cost_usd,
                "failed_generations": s.failed_generations,
                "recovered_generation_failures": s.recovered_generation_failures,
                "unrecovered_generation_failures": s.unrecovered_generation_failures,
                "budget_refused_generations": s.budget_refused_generations,
                "store_put_failures": s.store_put_failures,
                "empty_extractions": s.empty_extractions,
                "length_truncations": s.length_truncations,
                "empty_responses": s.empty_responses,
                "required_tool_call_missing": s.required_tool_call_missing,
                "required_tool_call_reasked": s.required_tool_call_reasked,
                "required_tool_call_unrecovered": s.required_tool_call_unrecovered,
                "trustcall_drop_warnings": s.trustcall_drop_warnings,
                "unparsed_generations": s.unparsed_generations,
                "metering_complete": bool(s.metering_complete),
                "search_calls": s.search_calls,
                "retried_search_calls": s.retried_search_calls,
                "records_submitted": s.records_submitted,
                "empty_records": s.empty_records,
                "messages_fed": s.messages_fed,
                "tool_calls_fed": s.tool_calls_fed,
                "tool_results_fed": s.tool_results_fed,
                "system_dropped": s.system_dropped,
                "tool_results_without_id": s.tool_results_without_id,
                "fed_benchmark_tokens": s.fed_benchmark_tokens,
                "manager_duration_ms_max": round(s.manager_duration_ms_max, 3),
                "manager_duration_ms_last": round(s.manager_duration_ms_last, 3),
                "search_duration_ms_max": round(s.search_duration_ms_max, 3),
                "search_duration_ms_last": round(s.search_duration_ms_last, 3),
                "cap_exceeded": s.cap_exceeded,
                "error": (
                    f"{type(self._error).__name__}: {self._error}"
                    if self._error is not None
                    else None
                ),
            }

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        delta: dict[str, Any] = {}
        for key, value in after.items():
            if key.endswith("_ms_max") or key.endswith("_ms_last"):
                delta[key] = value
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                delta[key] = value
            else:
                delta[key] = value - (before.get(key) or 0)
        if isinstance(delta.get("extraction_cost_usd"), float):
            delta["extraction_cost_usd"] = round(delta["extraction_cost_usd"], 10)
        return delta


def expected_manager_calls(segments: Sequence[Mapping[str, Any]]) -> int:
    """Offline count of manager calls a planner stage will make."""

    return sum(1 for record in segments if openai_turn(record.get("messages") or ())[0])
