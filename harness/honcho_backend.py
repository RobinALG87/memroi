"""Honcho memory arm (``honcho``) via the official Codex plugin hooks.

The adapter emulates a Codex CLI host for the pinned official Honcho
Codex plugin (``@honcho-ai/codex-honcho`` 0.1.1, repo
``plastic-labs/codex-honcho`` @ 2b0444cc; pins in
``configs/honcho.json``) against a self-hosted Honcho server
(``ghcr.io/plastic-labs/honcho`` v3.8.0, see ``harness/honcho_server.py``).
It runs the plugin's single bundled entrypoint
(``node dist/codex-honcho.mjs <verb>``) as a subprocess with
Codex-shaped JSON on stdin, exactly as ``codex-honcho install`` registers
it in ``~/.codex/hooks.json``:

- ``SessionStart`` -> ``recall`` (injects ``additionalContext``)
- ``UserPromptSubmit`` -> ``prompt`` (injects only with
  ``injectPerPrompt``; product default off, so it returns nothing)
- ``PostToolUse`` -> ``observe`` (queues a one-line tool summary)
- ``Stop`` / ``PreCompact`` -> ``writeback`` (reads new user/assistant
  messages from the rollout file, queues them, then flushes the queue
  to Honcho with ``session.addMessages``)

Memory delivery and recall happen only inside those hooks. This module
never calls Honcho's message endpoints itself; the sibling server
module makes the observational calls (health, version, queue status,
conclusion counts), the developer's own manual dream endpoint for the
dream gate described below, and the read-only probe-tool calls
(workspace/peer/session search, peer context, peer chat) behind
``probe_tools()``.

How a stage runs (the user's arm rule: ingest, then the memory's own
reflection, then the probe):

1. Ingest. Per planner segment the harness renders the Codex rollout
   rows with the shared renderer, fires ``prompt`` for the user turn,
   ``observe`` for every completed tool pair of the segment in source
   order, appends the rows to the family's rollout file and fires
   ``writeback`` (synchronous, as the plugin itself requires: "Codex
   kills detached children").
2. Barrier. Any queue entries a ``writeback`` could not deliver (the
   plugin swallows errors and keeps them queued) are delivered with
   the plugin's own ``flush`` verb; the barrier then waits until the
   Honcho deriver queue of this family's workspace is drained. The
   deriver keeps the developer's batching defaults (a work unit waits
   for 512 tokens or 30 minutes of wall time), so a small tail can
   hold a barrier for up to 30 minutes. The barrier then waits for the
   family's own due embedding work twice: before the dream request (the
   dreamer's searches read those vectors) and after the dream gate
   (``_wait_embeddings``: a live count of its workspace's documents and
   message_embeddings; a timeout or a failed read is counted, not
   failed, and the dream gate keeps its budget). It settles the metering,
   and then checks the family for what the deriver can lose without an
   error (``_check_family``): an upstream 400 on the LLM leg inside the
   family's window (Honcho's structured-output path stores it as an empty
   result), queue items that ended in an error, a vector the vendor gave
   up on, torn plugin queue lines, dream runs that ended failed, and
   messages that never reached the server. Dream runs that were
   interrupted or are still running at the check are counted, not
   failed. A workspace with no explicit conclusions is a warning, not a
   failure.
3. Dreams. Honcho consolidates ("dreams") per collection after 50 new
   explicit conclusions, once the collection has been idle for 60
   minutes, and at most once per 8 hours. Those gates run on the wall
   clock, which in a replay compresses days of recorded sessions into
   minutes. The server therefore runs with the idle timer set to its
   maximum (1440 minutes, so it never fires inside a run) and the
   barrier applies the developer's thresholds on the recorded session
   clock instead: when a collection has 50 or more explicit
   conclusions since its last dream and 8 recorded hours have passed
   since that dream, the barrier schedules a dream through the
   developer's ``schedule_dream`` endpoint and waits for the queue
   again.
4. Probe. A recall-only fork (fresh plugin home, fresh Codex session
   id) fires ``SessionStart`` -> ``recall`` and ``UserPromptSubmit`` ->
   ``prompt`` with the probe query; nothing is written.

Recall shaping: ``recall`` returns the ``<honcho-memory>`` block (at
most five representation lines plus the peer card) and the plugin's
tool hint line; the unreachable ``app.honcho.dev`` web link is dropped.
The harness keeps the whole block (the plugin's own 5-line limit; no
harness item cap) with no benchmark injection cap, and exposes
read-only probe tools (``honcho_search``, ``honcho_get_peer_context``,
``honcho_chat``) via ``probe_tools()`` that mirror the official Honcho
MCP tool schemas contemporary with ``codex-honcho`` 0.1.1 over the
local Honcho API; the ``honcho_`` prefix is a harness naming
convention, not a registered MCP server. Every tool call settles its
LLM/embedding spend through the metering proxy.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from harness.codex_transcript import (
    as_text,
    first_segment_timestamp,
    render_codex_rollout,
    session_meta_record,
    tool_call_parts,
    tool_result_id,
)
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError, split_rounds
from harness.run_retention import KEEP_STORE_DEFAULT
from harness.session_action_baselines import (
    CallableMemoryTools,
    DEFAULT_MEMORY_TOOL_MAX_CALLS,
    MemoryContext,
    SessionActionError,
    pack_complete_context,
    token_count,
)
from harness.session_action_providers import BudgetGuard

ROOT = Path(__file__).resolve().parents[1]
CLOCK_SHIM_PATH = Path(__file__).resolve().parent / "honcho_clock.mjs"

HONCHO_RENDER_DEVIATION = (
    "honcho: the shared renderer writes the Codex rollout rows for each "
    "segment; the pinned plugin's writeback reads only response_item "
    "message rows (user and assistant, including commentary), and "
    "observe turns each completed tool call into a one-line summary "
    "(Hermes tool names in the corpus become 'used <tool>')"
)

HONCHO_INGEST_FORMAT = (
    "codex hooks: UserPromptSubmit->prompt, PostToolUse->observe per "
    "completed tool pair (source tool-result time), Stop->writeback "
    "(rollout file, synchronous flush to session.addMessages with "
    "createdAt = recorded row time)"
)

HONCHO_DEVIATIONS: tuple[str, ...] = (
    "self-hosted only: the developer's own Docker deployment (api + deriver "
    "from ghcr.io/plastic-labs/honcho v3.8.0 by digest, pgvector Postgres, "
    "Redis) on a run-scoped docker network; auth off as in the developer's "
    "local setup; Honcho cloud (api.honcho.dev, app.honcho.dev, "
    "mcp.honcho.dev) is never contacted and no cloud key exists",
    "native Codex hook ingest exactly as codex-honcho install registers it: "
    "UserPromptSubmit->prompt, PostToolUse->observe per completed tool pair "
    "in source order, Stop->writeback (synchronous, as the plugin requires); "
    "intermediate commentary is read by writeback from the rollout file like "
    "any assistant message; system/developer texts have no hook and are not fed",
    "plugin settings stay at product defaults (sessionStrategy per-directory, "
    "injectPerPrompt off, saveMessages on, aiPeer codex) except three values "
    "a local install must set: endpoint.baseUrl = the local server, "
    "workspace = one per family, peerName fixed to 'user' (the machine login "
    "name never reaches memory); apiKey is a placeholder the plugin requires",
    "observe timestamps: the plugin stamps a queued tool summary with the "
    "wall clock; a Node preload (harness/honcho_clock.mjs, observe verb only) "
    "makes that the recorded tool-result time so tool entries keep real "
    "session time like the rollout messages",
    "probe-fork is recall-only: a fresh plugin home and Codex session id fire "
    "SessionStart->recall and UserPromptSubmit->prompt with the probe query; "
    "the plugin's recall is the peer context (representation + peer card), "
    "plus harness read-only probe tools (honcho_search, "
    "honcho_get_peer_context, honcho_chat) that mirror the official Honcho "
    "MCP schemas contemporary with codex-honcho@0.1.1 over the local Honcho "
    "API (the honcho_ prefix is a harness naming convention); honcho_search "
    "without peer_id/session_id searches the whole workspace (user and codex "
    "messages alike), and honcho_chat / honcho_get_peer_context require an "
    "explicit peer_id with no 'user' default",
    "recall shaping: the <honcho-memory> block and the plugin's MCP tool hint "
    "are kept (no benchmark injection cap), while the unreachable "
    "app.honcho.dev web link is dropped; probe-time honcho_search / "
    "honcho_get_peer_context / honcho_chat calls run read-only against the "
    "family workspace on the local server and settle through the metering "
    "proxy; they mirror the contemporary official MCP schemas (search is "
    "workspace-wide by default, peer_id is required in chat/context)",
    "deriver batching keeps 512-token work units; age-flushing max age is "
    "set to 120 s (wall clock; vendor default 1800 s) so sub-512-token "
    "stage tails flush without a 30-minute idle stall; DERIVER_WORKERS "
    "scales with the run's workers (1 worker per parallel family, matching "
    "1 worker per user in real usage) so parallel families do not serialize "
    "behind a single worker; barrier_timeout_s=3600; when a scenario has "
    "no recorded message timestamps, _dream_gate falls back to the "
    "monotonic rendered rollout clock",
    "dreams: the developer's thresholds (50 new explicit conclusions, 8 hours "
    "between dreams) are applied on the recorded session clock at each "
    "barrier and scheduled through the developer's schedule_dream endpoint; "
    "the wall-clock idle timer is set to its maximum (1440 min) so it never "
    "fires on replay time; dream_requests counts schedule_dream answers (204, "
    "also when the deriver deduplicates the request), dreams_confirmed and "
    "dreams_auto count the server's dream_runs rows by trigger (manual, or "
    "the product's own backlog rule, which can fire on the wall clock); "
    "dreams_failed, dreams_interrupted and dreams_unfinished count the "
    "workspace's dream_runs rows with those statuses; only failed fails its "
    "family. failed: the dreamer catches its specialists' exceptions "
    "(dreamer/orchestrator.py:311-316 and 343-344), so the queue item completes "
    "and only the run row shows the failure. interrupted is counted, not failed: "
    "only the reconciler's 24-hour sweep sets it, for a run that stayed running "
    "after a worker crash or kill (crud/dream_history.py:46 and 547-595; "
    "deriver/consumer.py:477-479). The queue reclaims that attempt and re-runs "
    "the item as a new run (crud/deriver.py:433 and 465), so the row does not "
    "prove lost changes. A close write that fails is swallowed "
    "(crud/dream_history.py:120-136) and leaves the row running until the same "
    "sweep, so interrupted can also mark a dream that completed. unfinished "
    "(still running at the check) is counted, not failed: the dream may still "
    "finish, and a stale row is marked by the same sweep later",
    "embeddings via the /honcho/ metering route to the local 127.0.0.1:8766 "
    "Nemotron, a `dimensions` cut of the 2048 that the other arms configure "
    "(1536 through the request's dimensions parameter): Honcho's vector schema is "
    "1536 and its pgvector HNSW store caps at 2000, so 2048 would need a replaced "
    "vector store; the preflight checks the returned size; Honcho sends "
    "encoding_format=float itself for unknown hosts",
    "LLM proxy hop timeout = the run provider's timeout_s (configs/provider.json, "
    "300 s), passed to validate_honcho_config; the template has no timeout of its "
    "own. The hop gives up first: the Honcho client's read timeout is 600 s "
    "(openai 2.36.0 DEFAULT_TIMEOUT), so a call the provider runs past 300 s comes "
    "back to the client as a 502, which the SDK retries. The ledger keeps each such "
    "attempt as a kind=llm row with upstream_status 0, tokens 0 and cost 0, so the "
    "cost of a call the provider may have finished is not measured",
    "recall is the plugin's SessionStart snapshot as shipped: recall.ts reads "
    "userPeer.context({maxConclusions, includeMostFrequent}) with no search "
    "query (recall.ts:34). The server embeds only a search query "
    "(routers/peers.py:746 guards it, 758 embeds it), so the snapshot neither "
    "depends on the probe query nor on embeddings, and the probe does not wait "
    "for embedding work; the UserPromptSubmit prompt hook injects nothing "
    "(injectPerPrompt off)",
    "every Honcho LLM module (deriver, summary, dream deduction/induction, "
    "dialectic levels) uses the run model through the metering route with "
    "thinking_effort = provider.json memory_reasoning_effort; the organizer "
    "(experimental, off without its own key) and telemetry stay off as shipped",
    "one server for the run with one workspace per family "
    "(memroi-hon-{run_token}-{scenario_id}); deriver/dream LLM calls run "
    "inside Honcho beyond memroi GenerationGate, counted via the /honcho/ "
    "metering route (BudgetGuard.reserve per capture + record_cost settle)",
    "Hermes tool names in the corpus (terminal, read_file, ...) are not Codex "
    "shell names, so the plugin's summarizer records them as 'used <tool>'",
    "hook timeouts: the harness bounds every hook at limits.hook_timeout_s "
    "(60 s); the plugin's own bounds are recall 30 s, prompt 20 s, observe 10 s, "
    "writeback 30 s (codex.ts:44-74). A hook slower than its plugin bound is "
    "counted in hooks_over_vendor_timeout and is not failed: the harness is "
    "more tolerant under the benchmark's parallel load, which never lowers "
    "the product's result",
    "created_at of documents and conclusions is the server's insertion time "
    "(crud/document.py:284, crud/collection.py:312-350), not the recorded "
    "session time; messages keep the recorded row time (the plugin's createdAt). "
    "Recent-first ordering of conclusions follows the replay's insertion order",
    "embedding_cost_usd = 0.0 is a constant by design, not a measurement: "
    "the local embedding infrastructure is not tariffed; mcp_tool_calls, "
    "mcp_tool_errors and mcp_tool_limit_hits are measured per probe from the "
    "read-only Honcho API tool turns (honcho_search, honcho_get_peer_context, "
    "honcho_chat, capped at 8 calls per probe); these are harness wrappers "
    "over the local Honcho HTTP API, not a registered MCP server, mirroring "
    "the official Honcho MCP tool schemas contemporary with codex-honcho@0.1.1 "
    "under harness honcho_ names; caps (at most 50) on the limit "
    "(honcho_search, default 10) and max_conclusions "
    "(honcho_get_peer_context) arguments are harness-added, not official "
    "MCP limits; tool results are rendered as flat text (search lines "
    "'[created_at] peer_id: content'; get_peer_context as representation + "
    "peer_card sections), not the official MCP JSON payload, with all "
    "message content and scoping preserved",
    "plugin.commit (2b0444cc, configs/honcho.json) is the developer's stated "
    "commit and is not confirmed by the artifact; the run verifies the entrypoint "
    "and package.json sha256 pins only",
    "embedding gate around the dream: the barrier waits, twice, until the family's "
    "own workspace has no due embedding work: before the dream request and again "
    "after the dream gate. The dreamer's vector searches read two stores of the "
    "workspace: documents (search_memory, img:/app/src/utils/agent_tools.py:543) and "
    "message_embeddings (search_messages, img:/app/src/utils/agent_tools.py:577). "
    "Both are counted together: rows with sync_state 'pending' and backoff-eligible "
    "(the reconciler's rule, reconciler/sync_vectors.py:43-54; documents also "
    "deleted_at NULL), counted live with the workspace counts. Rows still in sync "
    "backoff (up to 20 tries, 10 minutes apart) are not waited for, so one failing "
    "row cannot hold a barrier for hours. A read that fails is not ready yet "
    "(embedding_wait_read_errors); the wait polls on, and a wait still due at the "
    "barrier deadline is counted as embedding_wait_timeouts. Neither fails the "
    "family. The pre-dream wait does not shorten the dream: the dream gate's deadline "
    "moves by the time that wait took. So the barrier can run up to "
    "barrier_timeout_s plus the pre-dream embedding wait. A vector the vendor "
    "gave up on (sync_state "
    "'failed' after MAX_SYNC_ATTEMPTS=20, reconciler/sync_vectors.py:40, :222, :245) "
    "is a proven loss and fails the family (embedding_sync_failed). The settle check "
    "reads the same counts fail-closed, and embedding calls made after the settle are "
    "not in this family's metering",
    "provider 4xx and the family window: Honcho's structured-output path catches "
    "BadRequestError (HTTP 400) and stores an empty result with no error "
    "(llm/backends/openai.py:291-312), the only silent answer in the shipped "
    "configuration (`structured_output_mode` unset; in `json_object` mode an empty "
    "200 also becomes an empty result, img:/app/src/llm/backends/openai.py:233-242). "
    "A final 400 that the provider sent inside a family's window fails that family "
    "(llm_4xx_silent). Every family whose LLM window covers it fails, including "
    "families whose own calls succeeded: the route is shared and its ledger names "
    "no family. A silent 400 is a proven loss, so the arm is not comparable either "
    "way; failing every covering family keeps the family that lost data from being "
    "scored as memory weakness. A 400 that the route refuses itself, a streamed body "
    "(metering_proxy.py:690 and 694-696; ledger row upstream_status 0 with "
    "rejected_stream), is not silent: Honcho's streaming path has no BadRequestError "
    "catch (openai.py:338-390), so that 400 propagates. Only a streaming call reaches "
    "that refusal: the deriver and the dreamer do not stream in this image "
    "(img:/app/src/deriver/deriver.py:196-212), so the harness never hits it. With no "
    "fallback configured (none in the shipped config), the LLM layer does not retry a "
    "request-level 4xx (llm/errors.py:100-122), and the queue marks the item as "
    "errored (queue_manager.py:703-730), which fails the family exactly by workspace. "
    "The route's own wrong-key refusal is a 401 (metering_proxy.py:672 and 676) and is "
    "not silent. Other 4xx raise, and the queue check fails the family exactly by "
    "workspace when the item ends with an error; 408, 409 and 429 are retried by the "
    "SDK and do not fail the window. llm_4xx counts every final 4xx in the window, the "
    "route's own refusals included",
    "deriver_failed_items counts a queue item of the family's workspace that ended "
    "with an error, of any task type (representation, summary, dream and the rest); "
    "any such item fails the family by workspace",
    "extraction_length_truncated: a cut that still has explicit facts is counted; "
    "a cut with none is refused by the deriver (`refuse_degraded_empty`, "
    "img:/app/src/deriver/deriver.py:171-191), retried, and its queue item ends "
    "with an error, which fails the family",
    "torn plugin queue lines: a non-blank line of the plugin's queue file that does "
    "not parse is a capture the plugin skipped silently (codex-honcho-0.1.1/src/"
    "queue.ts:52-56); torn_queue_lines fails the family. The file is read as UTF-8 "
    "with replacement, blank means JavaScript trim, and NaN and Infinity do not "
    "parse, as in the plugin's JSON.parse",
    "workspace counts reads: a failed read is retried up to 3 times with a 2 s "
    "pause (db_read_retries counts the repeats); only the last failed read fails "
    "the family",
    "explicit conclusion total: a count that does not come back as an integer is "
    "counted (conclusion_read_errors) and warned on stderr; it does not fail the "
    "family, since the conclusions only feed the zero-conclusion warning",
    "a family without explicit conclusions after its captures is a warning, not a "
    "failure: families_without_conclusions and conclusion_warning go into the stats "
    "and a WARNING line goes to stderr. The deriver may derive nothing from a "
    "family's messages; zero conclusions is a quality signal, not proof of loss. "
    "Messages and queue items are checked on their own, so a missing message or a "
    "failed queue item still fails the family",
    "timezone=UTC in hook env and server TZ",
)

PEER_NAME = "user"
AI_PEER = "codex"

_PLACEHOLDER_RE = re.compile(r"<[^>]+>")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_MEMORY_BLOCK_RE = re.compile(
    r"<honcho-memory(?:\s[^>]*)?>\n?(.*?)\n?</honcho-memory>", re.DOTALL
)
_MEMORY_OPEN_RE = re.compile(r"<honcho-memory(?:\s[^>]*)?>")

_TOP_KEYS = frozenset(
    {
        "schema_version",
        "image",
        "database_image",
        "cache_image",
        "plugin",
        "service",
        "llm",
        "embedding",
        "dream",
        "limits",
    }
)
_IMAGE_KEYS = frozenset({"name", "tag", "digest", "commit"})
_AUX_IMAGE_KEYS = frozenset({"name", "tag", "digest"})
_PLUGIN_KEYS = frozenset(
    {
        "root",
        "package",
        "version",
        "commit",
        "tarball_sha256",
        "tarball_integrity",
        "package_json_sha256",
        "entrypoint",
        "entrypoint_sha256",
        "runtime",
    }
)
_SERVICE_KEYS = frozenset({"port", "timezone"})
_LLM_KEYS = frozenset({"model", "base_url", "api_key_env", "api_key_token_file"})
_EMBEDDING_KEYS = frozenset(
    {"upstream_base_url", "model", "dimensions", "api_key_env", "api_key_token_file"}
)
_DREAM_KEYS = frozenset({"mode", "document_threshold", "min_hours_between_dreams"})
_LIMITS_KEYS = frozenset(
    {
        "max_rounds_per_probe",
        "max_rounds_per_run",
        "hook_timeout_s",
        "barrier_timeout_s",
        "poll_interval_s",
        "settle_s",
        "startup_timeout_s",
    }
)

# pgvector's HNSW index (Honcho's default vector store) accepts at most
# 2000 dimensions, and Honcho ships its schema at 1536.
_MAX_PGVECTOR_HNSW_DIMS = 2000

# A fork recall that failed inside the plugin (it swallows every error
# and returns nothing) is retried with backoff; an empty but successful
# recall is never retried.
_RECALL_RETRY_BACKOFFS_S = (5.0, 15.0)
# Barrier flush attempts before a stuck plugin queue poisons the family.
_MAX_FLUSH_ATTEMPTS = 5

_TELESCOPE_SETTLED_KEYS: dict[str, str] = {
    "llm_calls": "honcho_settled_llm_calls",
    "llm_prompt_tokens": "honcho_settled_llm_prompt_tokens",
    "llm_completion_tokens": "honcho_settled_llm_completion_tokens",
    "llm_cached_tokens": "honcho_settled_llm_cached_tokens",
    "llm_cost_usd": "honcho_settled_llm_cost_usd",
    "embedding_calls": "honcho_settled_embedding_calls",
    "embedding_tokens": "honcho_settled_embedding_tokens",
}

# The pinned plugin's own hook bounds (src/connectors/codex.ts:44-74). The
# harness runs every hook under limits.hook_timeout_s; a hook slower than the
# plugin's bound would have been killed by a real Codex host.
_VENDOR_HOOK_TIMEOUT_S: dict[str, float] = {
    "recall": 30.0,
    "prompt": 20.0,
    "observe": 10.0,
    "writeback": 30.0,
}

# The plugin's flush (src/hooks/flush.ts:13-40) splits an entry longer than
# MAX_CHARS into parts and sends at most BATCH_LIMIT parts per entry. Mirrored
# so the server's message count can be compared with what was queued.
_PLUGIN_MAX_CHARS = 24000
_PLUGIN_BATCH_LIMIT = 100
# What JavaScript's trimStart() strips (WhiteSpace and LineTerminator).
_JS_WHITESPACE = (
    "\t\n\x0b\x0c\r         "
    "         　﻿"
)
_WORKSPACE_RE = re.compile(r"[A-Za-z0-9_-]+")

# Final route 4xx answers that Honcho's deriver stores as an empty result with
# no error: the structured-output path catches BadRequestError
# (llm/backends/openai.py:291) and returns the fallback content (line 312).
# Every other 4xx raises; the queue item then ends with an error.
HONCHO_SILENT_LLM_STATUSES: frozenset[int] = frozenset({400})

# The workspace counts read is retried before a family fails: up to this many
# attempts, pausing this long between them (db_read_retries counts the repeats).
WORKSPACE_COUNTS_ATTEMPTS = 3
WORKSPACE_COUNTS_PAUSE_S = 2.0


def is_silent_llm_rejection(status: int, *, upstream: bool) -> bool:
    """True for a final 4xx the deriver swallows: a 400 the provider sent.

    ``upstream`` is False for the route's own refusals (a wrong key, a
    streamed body; metering_proxy.py:672 and 690). Those are counted as 4xx,
    but a streamed body's 400 propagates out of Honcho's streaming path
    (llm/backends/openai.py:338-390) instead of being swallowed.
    """

    return bool(upstream) and int(status) in HONCHO_SILENT_LLM_STATUSES


# The plugin splits its queue file on "\n" and drops a line that is blank to
# JavaScript's trim() (codex-honcho-0.1.1/src/queue.ts:39-56). JSON.parse
# rejects NaN and Infinity, which Python json accepts, so they are torn here too.
_JS_TRIM_CHARS = (
    "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
    "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _plugin_queue_rows(raw: str) -> tuple[list[Any], int]:
    """(parsed lines, torn lines) of a plugin queue file, read as the plugin reads it.

    A line the plugin skips silently (queue.ts:52-56) is torn: the capture on
    it is lost, so the family check fails on it.
    """

    entries: list[Any] = []
    torn = 0
    for line in raw.split("\n"):
        if not line.strip(_JS_TRIM_CHARS):
            continue
        try:
            entries.append(json.loads(line, parse_constant=_reject_json_constant))
        except ValueError:
            torn += 1
    return entries, torn


# ---------------------------------------------------------------------------
# Config validation / resolution
# ---------------------------------------------------------------------------


def _err(message: str) -> SessionActionError:
    return SessionActionError(f"honcho config: {message}")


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


def _optional_name(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _err(f"{label} must be a non-empty string or null")
    return value


def _absolute_path(value: str, label: str) -> str:
    if not Path(value).expanduser().is_absolute():
        raise _err(f"{label} must be an absolute path, got {value!r}")
    return value


def _token_file_ref(value: Any, label: str) -> str | None:
    resolved = _optional_name(value, label)
    return _absolute_path(resolved, label) if resolved is not None else None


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


def _digest_ref(value: Any, label: str) -> str:
    text = _required_string(value, label)
    core = text[len("sha256:") :] if text.startswith("sha256:") else text
    _sha256_value(core, label)
    return f"sha256:{core}"


def _pinned_tag(value: Any, label: str) -> str:
    tag = _required_string(value, label)
    if "latest" in tag:
        raise _err(f"{label} must be a pinned version, not latest")
    return tag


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
            raise _err(f"{label} token file is not readable: {path}") from exc
        if value:
            return value
        raise _err(f"{label} token file is empty: {path}")
    expected = env_name or token_file or "<unset>"
    raise _err(f"{label} credential is not available (expected env {expected})")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(value))


def honcho_workspace_name(run_token: str, scenario_id: str) -> str:
    """Deterministic per-family Honcho workspace (server + backend agree)."""

    return f"memroi-hon-{_safe(run_token)}-{_safe(scenario_id)}"


@dataclass(frozen=True)
class HonchoLimits:
    max_rounds_per_probe: int
    max_rounds_per_run: int
    hook_timeout_s: float
    barrier_timeout_s: float
    poll_interval_s: float
    settle_s: float
    startup_timeout_s: float


@dataclass(frozen=True)
class ResolvedHonchoConfig:
    image_name: str
    image_tag: str
    image_digest: str
    image_commit: str
    database_image_name: str
    database_image_tag: str
    database_image_digest: str
    cache_image_name: str
    cache_image_tag: str
    cache_image_digest: str
    plugin_root: str
    plugin_package: str
    plugin_version: str
    plugin_commit: str
    tarball_sha256: str
    tarball_integrity: str
    package_json_sha256: str
    entrypoint: str
    entrypoint_sha256: str
    runtime: str
    service_port: int
    timezone: str
    llm_model: str
    llm_base_url: str
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    # The run provider's timeout_s: the proxy hop's timeout. None when the run
    # gave no provider timeout; the server refuses to start without one.
    llm_request_timeout_s: float | None
    embedding_upstream_base_url: str
    embedding_model: str
    embedding_dimensions: int
    embedding_api_key_env: str | None
    embedding_api_key_token_file: str | None
    dream_mode: str
    dream_document_threshold: int
    dream_min_hours_between_dreams: float
    limits: HonchoLimits

    def resolved_root(self) -> Path:
        return Path(self.plugin_root).expanduser()

    def resolved_entrypoint_path(self) -> Path:
        return self.resolved_root() / self.entrypoint

    def resolved_package_json_path(self) -> Path:
        return self.resolved_root() / "package.json"

    def resolved_runtime_path(self) -> Path:
        return Path(self.runtime).expanduser()

    @property
    def image_ref(self) -> str:
        return f"{self.image_name}:{self.image_tag}@{self.image_digest}"

    @property
    def database_image_ref(self) -> str:
        return (
            f"{self.database_image_name}:{self.database_image_tag}"
            f"@{self.database_image_digest}"
        )

    @property
    def cache_image_ref(self) -> str:
        return (
            f"{self.cache_image_name}:{self.cache_image_tag}@{self.cache_image_digest}"
        )

    @property
    def server_version(self) -> str:
        return self.image_tag[1:] if self.image_tag.startswith("v") else self.image_tag

    def plugin_pins(self) -> dict[str, Any]:
        return {
            "package": self.plugin_package,
            "version": self.plugin_version,
            "commit": self.plugin_commit,
            "tarball_sha256": self.tarball_sha256,
            "tarball_integrity": self.tarball_integrity,
            "package_json_sha256": self.package_json_sha256,
            "entrypoint": self.entrypoint,
            "entrypoint_sha256": self.entrypoint_sha256,
            "runtime": self.runtime,
        }

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        return {
            "image": {
                "name": self.image_name,
                "tag": self.image_tag,
                "digest": self.image_digest,
                "commit": self.image_commit,
            },
            "database_image": {
                "name": self.database_image_name,
                "tag": self.database_image_tag,
                "digest": self.database_image_digest,
            },
            "cache_image": {
                "name": self.cache_image_name,
                "tag": self.cache_image_tag,
                "digest": self.cache_image_digest,
            },
            "plugin": {"root": self.plugin_root, **self.plugin_pins()},
            "service": {"port": self.service_port, "timezone": self.timezone},
            "llm": {
                "model": self.llm_model,
                "base_url": self.llm_base_url,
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
            "dream": {
                "mode": self.dream_mode,
                "document_threshold": self.dream_document_threshold,
                "min_hours_between_dreams": self.dream_min_hours_between_dreams,
            },
            "limits": {
                "max_rounds_per_probe": self.limits.max_rounds_per_probe,
                "max_rounds_per_run": self.limits.max_rounds_per_run,
                "hook_timeout_s": self.limits.hook_timeout_s,
                "barrier_timeout_s": self.limits.barrier_timeout_s,
                "poll_interval_s": self.limits.poll_interval_s,
                "settle_s": self.limits.settle_s,
                "startup_timeout_s": self.limits.startup_timeout_s,
            },
        }


def _image_section(raw: Mapping[str, Any], key: str, keys: frozenset[str]) -> tuple[str, str, str]:
    image = _section(raw, key)
    _check_keys(image, keys, key)
    name = _required_string(image.get("name"), f"{key}.name")
    tag = _pinned_tag(image.get("tag"), f"{key}.tag")
    digest = _digest_ref(image.get("digest"), f"{key}.digest")
    return name, tag, digest


def validate_honcho_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None = None,
    run_model: str | None = None,
    run_timeout_s: float | None = None,
) -> ResolvedHonchoConfig:
    """Validate the honcho template strictly; inherit run model/url.

    ``run_timeout_s`` is the run provider's ``timeout_s`` and becomes the
    proxy hop's timeout (``llm_request_timeout_s``). The template has no
    timeout of its own, so the hop never cuts a call the provider may finish.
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

    image_name, image_tag, image_digest = _image_section(raw, "image", _IMAGE_KEYS)
    image_commit = _required_string(_section(raw, "image").get("commit"), "image.commit")
    if not _COMMIT_RE.fullmatch(image_commit):
        raise _err("image.commit must be a 40-hex git commit")
    db_name, db_tag, db_digest = _image_section(raw, "database_image", _AUX_IMAGE_KEYS)
    cache_name, cache_tag, cache_digest = _image_section(
        raw, "cache_image", _AUX_IMAGE_KEYS
    )

    plugin = _section(raw, "plugin")
    _check_keys(plugin, _PLUGIN_KEYS, "plugin")
    plugin_root = _absolute_path(
        _required_string(plugin.get("root"), "plugin.root"), "plugin.root"
    )
    plugin_package = _required_string(plugin.get("package"), "plugin.package")
    plugin_version = _required_string(plugin.get("version"), "plugin.version")
    plugin_commit = _required_string(plugin.get("commit"), "plugin.commit")
    if not _COMMIT_RE.fullmatch(plugin_commit):
        raise _err("plugin.commit must be a 40-hex git commit")
    tarball_sha = _sha256_value(plugin.get("tarball_sha256"), "plugin.tarball_sha256")
    integrity = _required_string(
        plugin.get("tarball_integrity"), "plugin.tarball_integrity"
    )
    if not integrity.startswith("sha512-"):
        raise _err("plugin.tarball_integrity must be an npm sha512- integrity string")
    package_json_sha = _sha256_value(
        plugin.get("package_json_sha256"), "plugin.package_json_sha256"
    )
    entrypoint = _required_string(plugin.get("entrypoint"), "plugin.entrypoint")
    root_path = Path(plugin_root).expanduser()
    if not (root_path / entrypoint).resolve().is_relative_to(root_path.resolve()):
        raise _err("plugin.entrypoint escapes plugin.root")
    entrypoint_sha = _sha256_value(
        plugin.get("entrypoint_sha256"), "plugin.entrypoint_sha256"
    )
    runtime = _absolute_path(
        _required_string(plugin.get("runtime"), "plugin.runtime"), "plugin.runtime"
    )

    service = _section(raw, "service")
    _check_keys(service, _SERVICE_KEYS, "service")
    service_port = _positive_int(service.get("port"), "service.port")
    timezone_name = _required_string(service.get("timezone"), "service.timezone")

    llm = _section(raw, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    llm_model = llm.get("model")
    if llm_model is None:
        if not run_model:
            raise _err("llm.model is null and no run model to inherit")
        llm_model = run_model
    llm_model = _required_string(llm_model, "llm.model")
    llm_base_url = llm.get("base_url")
    if llm_base_url is None:
        if not run_base_url:
            raise _err("llm.base_url is null and no run base_url to inherit")
        llm_base_url = run_base_url
    llm_base_url = _required_string(llm_base_url, "llm.base_url")
    llm_key_env = _optional_name(llm.get("api_key_env"), "llm.api_key_env")
    llm_key_file = _token_file_ref(llm.get("api_key_token_file"), "llm.api_key_token_file")
    if not llm_key_env and not llm_key_file:
        raise _err(
            "llm credential reference is required (api_key_env or api_key_token_file)"
        )
    llm_timeout = (
        None
        if run_timeout_s is None
        else _positive_float(run_timeout_s, "run provider timeout_s")
    )

    embedding = _section(raw, "embedding")
    _check_keys(embedding, _EMBEDDING_KEYS, "embedding")
    emb_base = _required_string(
        embedding.get("upstream_base_url"), "embedding.upstream_base_url"
    )
    emb_model = _required_string(embedding.get("model"), "embedding.model")
    emb_dims = _positive_int(embedding.get("dimensions"), "embedding.dimensions")
    if emb_dims > _MAX_PGVECTOR_HNSW_DIMS:
        raise _err(
            f"embedding.dimensions must be <= {_MAX_PGVECTOR_HNSW_DIMS}: Honcho's "
            "default pgvector store builds HNSW indexes, which pgvector caps "
            "at 2000 dimensions"
        )
    emb_key_env = _optional_name(embedding.get("api_key_env"), "embedding.api_key_env")
    emb_key_file = _token_file_ref(
        embedding.get("api_key_token_file"), "embedding.api_key_token_file"
    )
    if not emb_key_env and not emb_key_file:
        raise _err(
            "embedding credential reference is required "
            "(api_key_env or api_key_token_file)"
        )

    dream = _section(raw, "dream")
    _check_keys(dream, _DREAM_KEYS, "dream")
    dream_mode = _required_string(dream.get("mode"), "dream.mode")
    if dream_mode != "source_clock_gate":
        raise _err(
            "dream.mode must be 'source_clock_gate' (the developer's dream "
            "thresholds applied on the recorded session clock)"
        )
    dream_threshold = _positive_int(
        dream.get("document_threshold"), "dream.document_threshold"
    )
    dream_min_hours = _positive_float(
        dream.get("min_hours_between_dreams"), "dream.min_hours_between_dreams"
    )

    limits_raw = _section(raw, "limits")
    _check_keys(limits_raw, _LIMITS_KEYS, "limits")
    limits = HonchoLimits(
        max_rounds_per_probe=_positive_int(
            limits_raw.get("max_rounds_per_probe"), "limits.max_rounds_per_probe"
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
        settle_s=_non_negative_float(limits_raw.get("settle_s"), "limits.settle_s"),
        startup_timeout_s=_positive_float(
            limits_raw.get("startup_timeout_s"), "limits.startup_timeout_s"
        ),
    )
    if limits.barrier_timeout_s < 1800 + 60:
        raise _err(
            "limits.barrier_timeout_s must leave room for the deriver's "
            "30-minute batch age flush (>= 1860 s)"
        )

    return ResolvedHonchoConfig(
        image_name=image_name,
        image_tag=image_tag,
        image_digest=image_digest,
        image_commit=image_commit,
        database_image_name=db_name,
        database_image_tag=db_tag,
        database_image_digest=db_digest,
        cache_image_name=cache_name,
        cache_image_tag=cache_tag,
        cache_image_digest=cache_digest,
        plugin_root=plugin_root,
        plugin_package=plugin_package,
        plugin_version=plugin_version,
        plugin_commit=plugin_commit,
        tarball_sha256=tarball_sha,
        tarball_integrity=integrity,
        package_json_sha256=package_json_sha,
        entrypoint=entrypoint,
        entrypoint_sha256=entrypoint_sha,
        runtime=runtime,
        service_port=service_port,
        timezone=timezone_name,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_api_key_env=llm_key_env,
        llm_api_key_token_file=llm_key_file,
        llm_request_timeout_s=llm_timeout,
        embedding_upstream_base_url=emb_base,
        embedding_model=emb_model,
        embedding_dimensions=emb_dims,
        embedding_api_key_env=emb_key_env,
        embedding_api_key_token_file=emb_key_file,
        dream_mode=dream_mode,
        dream_document_threshold=dream_threshold,
        dream_min_hours_between_dreams=dream_min_hours,
        limits=limits,
    )


# ---------------------------------------------------------------------------
# Tool events, hook output, recall shaping
# ---------------------------------------------------------------------------


def _message_time(message: Mapping[str, Any]) -> float | None:
    stamp = message.get("timestamp")
    if isinstance(stamp, (int, float)) and not isinstance(stamp, bool):
        return float(stamp)
    return None


def extract_tool_events(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Completed tool pairs of a segment, in result (completion) order.

    Assistant ``tool_calls`` register pending calls by id; a
    ``role=tool`` message whose id matches emits one PostToolUse event
    at that moment, carrying the result message's recorded time.
    Orphan results and calls still pending at segment end have no
    completed PostToolUse moment and are returned as dropped counts
    ``(events, orphan_results, calls_without_result)``.
    """

    pending: dict[str, tuple[str, Any]] = {}
    events: list[dict[str, Any]] = []
    orphan_results = 0
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "")
        if role == "assistant":
            for call_id, name, arguments in tool_call_parts(message):
                if call_id:
                    pending[call_id] = (name, arguments)
        elif role == "tool":
            result_id = tool_result_id(message)
            call = pending.pop(result_id, None) if result_id else None
            if call is None:
                orphan_results += 1
                continue
            name, arguments = call
            events.append(
                {
                    "tool_name": name,
                    "tool_input": dict(arguments)
                    if isinstance(arguments, Mapping)
                    else arguments,
                    "tool_response": as_text(message.get("content")),
                    "timestamp": _message_time(message),
                }
            )
    return events, orphan_results, len(pending)


def extract_additional_context(result: Mapping[str, Any]) -> str:
    hook_output = result.get("hookSpecificOutput")
    if isinstance(hook_output, Mapping):
        value = hook_output.get("additionalContext")
        if isinstance(value, str):
            return value
    value = result.get("additionalContext")
    return value if isinstance(value, str) else ""


def honcho_recall_items(additional_context: str) -> tuple[list[str], str, int]:
    """Lines of the ``<honcho-memory>`` blocks in a hook injection.

    Returns ``(items, open_tag, dropped_lines)``: one item per
    representation line or peer-card line (in plugin order, duplicates
    across blocks removed), the first block's opening tag, and how many
    non-memory lines (the MCP tool hint, the web-app link) were dropped.
    """

    items: list[str] = []
    seen: set[str] = set()
    open_tag = ""
    covered = 0
    for match in _MEMORY_BLOCK_RE.finditer(additional_context):
        if not open_tag:
            opener = _MEMORY_OPEN_RE.search(match.group(0))
            open_tag = opener.group(0) if opener else ""
        covered += match.group(0).count("\n") + 1
        for line in match.group(1).splitlines():
            text = line.strip()
            if text and text not in seen:
                seen.add(text)
                items.append(text)
    total_lines = len([line for line in additional_context.splitlines() if line.strip()])
    dropped = max(0, total_lines - covered)
    return items, open_tag, dropped


def _utf16_units(text: str) -> str:
    """The text with one Python character per UTF-16 code unit.

    The plugin measures and cuts strings in UTF-16 code units, where an
    emoji is two units; counting code points would split long texts apart.
    """

    data = text.encode("utf-16-le", "surrogatepass")
    return "".join(chr(data[i] | (data[i + 1] << 8)) for i in range(0, len(data), 2))


def _plugin_split(text: str, max_len: int) -> list[str]:
    """Mirror of the plugin's splitText (flush.ts), on UTF-16 code units."""

    chunks: list[str] = []
    rest = text
    while len(rest) > max_len:
        cut = rest.rfind("\n", 0, max_len + 1)
        if cut < max_len * 0.25:
            cut = rest.rfind(" ", 0, max_len + 1)
        if cut < max_len * 0.25:
            cut = max_len
        chunks.append(rest[:cut])
        rest = rest[cut:].lstrip(_JS_WHITESPACE)
    if rest:
        chunks.append(rest)
    return chunks


def plugin_message_parts(role: str, text: str) -> int:
    """Messages the plugin's flush sends for one queue entry (chunkText mirror).

    A tool entry is sent as ``[tool] <text>``; an entry above the plugin's
    character ceiling is sent as ``[part i/n]`` pieces, at most the batch limit.
    """

    body = _utf16_units(f"[tool] {text}" if role == "tool" else text)
    if len(body) <= _PLUGIN_MAX_CHARS:
        return 1
    total = 1
    chunks: list[str] = []
    for _ in range(16):
        label_budget = len(f"[part {total}/{total}] ")
        chunks = _plugin_split(body, max(1, _PLUGIN_MAX_CHARS - label_budget))
        if len(chunks) == total or (
            len(f"[part {len(chunks)}/{len(chunks)}] ") == label_budget
        ):
            total = len(chunks)
            break
        total = len(chunks)
    return min(len(chunks), _PLUGIN_BATCH_LIMIT)


# ---------------------------------------------------------------------------
# Hook subprocess
# ---------------------------------------------------------------------------

HookRunner = Callable[..., tuple[int, str, str]]


def _subprocess_hook_runner(
    argv: Sequence[str],
    payload_text: str,
    *,
    timeout: float,
    cwd: Path | None,
    env: Mapping[str, str],
) -> tuple[int, str, str]:
    try:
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
    except subprocess.TimeoutExpired:
        return 124, "", "hook timeout"
    return completed.returncode, completed.stdout or "", completed.stderr or ""


@dataclass
class _Counters:
    rounds_claimed: int = 0
    captures: int = 0
    capture_missing: int = 0
    segments_incomplete: int = 0
    dropped_tool_messages: int = 0
    dropped_intermediate_assistant: int = 0
    dropped_system_messages: int = 0
    tool_fed: int = 0
    tool_queued: int = 0
    tool_orphan_results: int = 0
    tool_calls_without_result: int = 0
    seed_recall_calls: int = 0
    prompt_hook_calls: int = 0
    hook_calls: int = 0
    hook_failures: int = 0
    recall_calls: int = 0
    recall_retries: int = 0
    recall_lines_dropped: int = 0
    mcp_tool_calls: int = 0
    mcp_tool_errors: int = 0
    mcp_tool_limit_hits: int = 0
    flush_calls: int = 0
    messages_queued: int = 0
    dream_requests: int = 0
    dreams_confirmed: int = 0
    dreams_auto: int = 0
    dreams_failed: int = 0
    dreams_interrupted: int = 0
    dreams_unfinished: int = 0
    barrier_wait_s: float = 0.0
    embedding_wait_s: float = 0.0
    embedding_wait_timeouts: int = 0
    embedding_wait_read_errors: int = 0
    embedding_sync_failed: int = 0
    db_read_retries: int = 0
    conclusion_read_errors: int = 0
    torn_queue_lines: int = 0
    llm_4xx: int = 0
    llm_4xx_silent: int = 0
    deriver_failed_items: int = 0
    explicit_conclusions: int = 0
    families_without_conclusions: int = 0
    conclusion_warning: str | None = None
    hooks_over_vendor_timeout: int = 0
    messages_on_server: int = 0
    messages_expected: int = 0
    duplicate_messages: int = 0
    extraction_calls: int = 0
    extraction_prompt_tokens: int = 0
    extraction_completion_tokens: int = 0
    extraction_cached_tokens: int = 0
    extraction_cost_usd: float = 0.0
    embedding_calls: int = 0
    embedding_tokens: int = 0
    metering_complete: bool = False
    cap_exceeded: bool = False
    queue_drained_last: bool = False


_STATS_INT_KEYS = (
    "captures",
    "capture_missing",
    "segments_incomplete",
    "dropped_tool_messages",
    "dropped_intermediate_assistant",
    "dropped_system_messages",
    "tool_fed",
    "tool_queued",
    "tool_orphan_results",
    "tool_calls_without_result",
    "seed_recall_calls",
    "prompt_hook_calls",
    "hook_calls",
    "hook_failures",
    "recall_calls",
    "recall_retries",
    "recall_lines_dropped",
    "search_calls",
    "mcp_tool_calls",
    "mcp_tool_errors",
    "mcp_tool_limit_hits",
    "flush_calls",
    "messages_queued",
    "dream_requests",
    "dreams_confirmed",
    "dreams_auto",
    "dreams_failed",
    "dreams_interrupted",
    "dreams_unfinished",
    "embedding_wait_timeouts",
    "embedding_wait_read_errors",
    "embedding_sync_failed",
    "db_read_retries",
    "conclusion_read_errors",
    "torn_queue_lines",
    "llm_4xx",
    "llm_4xx_silent",
    "deriver_failed_items",
    "explicit_conclusions",
    "families_without_conclusions",
    "hooks_over_vendor_timeout",
    "messages_on_server",
    "messages_expected",
    "duplicate_messages",
    "extraction_calls",
    "extraction_prompt_tokens",
    "extraction_completion_tokens",
    "extraction_cached_tokens",
    "embedding_calls",
    "embedding_tokens",
)


class HonchoBackend:
    """Per-family Honcho backend over the plugin hook subprocesses.

    Retention follows ``KEEP_STORE_DEFAULT`` (``harness/run_retention.py``):
    with the shipped ``"always"`` policy the family directory (rollout
    file, seed and fork plugin homes with their queues and cursors) is
    kept as run evidence.
    """

    name = "honcho"

    def __init__(
        self,
        resolved_config: ResolvedHonchoConfig,
        *,
        scenario_id: str,
        workdir: str | Path,
        budget_tokens: int | None,
        top_k: int,
        server: Any,
        hook_runner: HookRunner | None = None,
        run_token: str | None = None,
        run_counter: dict[str, Any] | None = None,
        run_lock: threading.Lock | None = None,
        guard: BudgetGuard | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
    ) -> None:
        if (budget_tokens is not None and budget_tokens <= 0) or top_k <= 0:
            raise SessionActionError("honcho backend budgets must be positive")
        if not str(scenario_id).strip():
            raise SessionActionError("honcho backend requires a scenario_id")
        self.config = resolved_config
        self.scenario_id = str(scenario_id)
        self.workdir = Path(workdir).expanduser().resolve()
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        self.top_k = int(top_k)
        self.server = server
        self._hook_runner = hook_runner or _subprocess_hook_runner
        self.run_token = run_token or uuid.uuid4().hex[:8]
        self._run_counter: dict[str, Any] = (
            run_counter if run_counter is not None else {"rounds": 0}
        )
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
        self._tool_lock = threading.Lock()
        with self._run_lock:
            self._ensure_telescope_baseline_locked()
        self.guard = guard
        self._sleep = sleep_fn or time.sleep
        self._clock = clock or time.monotonic
        # Wall clock: the proxy ledger stamps rows with time.time(), so the
        # family window and the settle gate are compared on that clock.
        self._wall = wall_clock or time.time
        # The family window opens at its first hook call (see _call_hook).
        self._window_start_wall: float | None = None
        self._stats = _Counters()
        self._error: BaseException | None = None
        self._prepared = False
        self._closed = False
        self._fork_seq = 0
        self._ts_base: float | None = None
        self._ts_tick = 0.0
        self._history_start: float | None = None
        self._history_floor: float | None = None
        self._last_rendered_ts: float | None = None
        self._last_tool_ts: float | None = None
        # Dream gate state per observed peer, on the recorded clock.
        self._dream_baseline: dict[str, int] = {}
        self._last_dream_ts: dict[str, float] = {}
        self.dream_log: list[dict[str, Any]] = []

    # -- paths / ids ------------------------------------------------------------

    @property
    def family_dir(self) -> Path:
        return self.workdir / f"{_safe(self.scenario_id)}-{self.run_token}"

    @property
    def _seed_home(self) -> Path:
        return self.family_dir / "home_seed"

    @property
    def _cwd(self) -> Path:
        # per-directory session strategy: the Honcho session is named
        # after this directory's basename.
        return self.family_dir / "repo" / f"memroi-{_safe(self.scenario_id)}"

    @property
    def _transcript_path(self) -> Path:
        return self.family_dir / "rollout.jsonl"

    @property
    def workspace(self) -> str:
        return honcho_workspace_name(self.run_token, self.scenario_id)

    @property
    def session_name(self) -> str:
        # The plugin's per-directory sessionName: slug(basename(cwd)).
        return re.sub(r"[^a-z0-9-_]", "-", self._cwd.name.lower())

    def _seed_session_id(self) -> str:
        return f"memroi-hon-{_safe(self.scenario_id)}-{self.run_token}-seed"

    def _next_ts(self) -> float:
        if self._ts_base is None:
            self._ts_base = (
                self._history_start if self._history_start is not None else time.time()
            )
        value = self._ts_base + self._ts_tick
        self._ts_tick += 1.0
        if self._history_floor is not None and value <= self._history_floor:
            value = self._history_floor + 0.001
            self._history_floor = value
        return value

    def _api_url(self) -> str:
        base = getattr(self.server, "base_url", None)
        if callable(base):
            base = base()
        if not base:
            raise SessionActionError("honcho backend: server exposes no base_url")
        return str(base).rstrip("/")

    # -- plugin home ----------------------------------------------------------

    def _write_home(self, home: Path) -> None:
        """Plugin config: the documented ``~/.honcho/config.json`` shape.

        ``apiKey`` is a placeholder (the local server runs with auth off,
        the plugin only refuses to run without one); ``peerName`` is fixed
        so the machine's login name never reaches memory; the codex host
        block points at this family's workspace on the local server. All
        other settings stay at plugin defaults.
        """

        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        config = {
            "apiKey": "memroi-local-no-auth",
            "peerName": PEER_NAME,
            "hosts": {
                "codex": {
                    "workspace": self.workspace,
                    "endpoint": {"baseUrl": self._api_url()},
                }
            },
        }
        path = home / "config.json"
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def _check_pin(self, path: Path, expected: str, label: str) -> None:
        if not path.is_file():
            raise SessionActionError(f"honcho: {label} is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise SessionActionError(
                f"honcho: {label} sha256 mismatch "
                f"(template {expected}, actual {actual}): {path}"
            )

    def _queue_raw(self, home: Path, session_id: str) -> str:
        """The plugin queue file of one session, read as the plugin reads it (UTF-8)."""

        queue_dir = home / "codex" / "queue"
        key = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
        try:
            return (queue_dir / f"{key}.jsonl").read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            return ""

    def _queue_lines(self, home: Path, session_id: str) -> tuple[int, int]:
        """Plugin queue receipts: (queued entries, entries sent)."""

        entries, _torn = _plugin_queue_rows(self._queue_raw(home, session_id))
        queue_dir = home / "codex" / "queue"
        key = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
        try:
            sent = int((queue_dir / f"{key}.sent").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            sent = 0
        return len(entries), max(0, sent)

    def _queue_torn_lines(self, home: Path, session_id: str) -> int:
        """Non-blank plugin queue lines that do not parse (the plugin skips them)."""

        return _plugin_queue_rows(self._queue_raw(home, session_id))[1]

    def _queue_entries(self, home: Path, session_id: str) -> list[Mapping[str, Any]]:
        """The plugin's queue entries (``{role, text, at}`` lines) of one session."""

        entries, _torn = _plugin_queue_rows(self._queue_raw(home, session_id))
        return [item for item in entries if isinstance(item, Mapping)]

    def _context_cache_written(self, home: Path, session_id: str) -> bool:
        key = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
        return (home / "codex" / "context" / f"{key}.json").is_file()

    # -- prepare ---------------------------------------------------------------

    def prepare(self) -> None:
        """Verify pins, write the seed home and fire SessionStart once.

        Pin and runtime problems are configuration errors
        (``SessionActionError``) so the runner aborts before probes.
        """

        if self._prepared:
            return
        self._check_pin(
            self.config.resolved_entrypoint_path(),
            self.config.entrypoint_sha256,
            "plugin entrypoint",
        )
        self._check_pin(
            self.config.resolved_package_json_path(),
            self.config.package_json_sha256,
            "plugin package.json",
        )
        runtime = self.config.resolved_runtime_path()
        if not runtime.is_file():
            raise SessionActionError(f"honcho: node runtime is missing: {runtime}")
        if not CLOCK_SHIM_PATH.is_file():
            raise SessionActionError(f"honcho: clock preload is missing: {CLOCK_SHIM_PATH}")
        self.family_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._write_home(self._seed_home)
        transcript = self._transcript_path
        if not transcript.exists():
            meta = session_meta_record(
                self._seed_session_id(), timestamp=self._next_ts(), cwd=str(self._cwd)
            )
            transcript.write_text(
                json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            try:
                os.chmod(transcript, 0o600)
            except OSError:
                pass
        self._prepared = True
        # SessionStart -> recall: creates the session with both peers (as
        # in real Codex life); the injection is discarded in the seed.
        self._stats.seed_recall_calls += 1
        self._call_hook(
            "recall",
            {
                "hook_event_name": "SessionStart",
                "session_id": self._seed_session_id(),
                "source": "startup",
                "transcript_path": str(self._transcript_path),
                "cwd": str(self._cwd),
            },
            home=self._seed_home,
        )

    # -- hooks -----------------------------------------------------------------

    def _hook_env(self, home: Path, clock_ms: int | None) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(home),
            "HONCHO_CONFIG_DIR": str(home),
            "TZ": self.config.timezone,
            "LANG": "C.UTF-8",
        }
        if clock_ms is not None:
            env["MEMROI_HOOK_CLOCK_MS"] = str(int(clock_ms))
        for key, value in os.environ.items():
            if key.startswith("FAKE_HONCHO_"):
                env[key] = value
        return env

    def _argv(self, verb: str, *, clock: bool) -> list[str]:
        argv = [str(self.config.resolved_runtime_path())]
        if clock:
            argv += ["--import", CLOCK_SHIM_PATH.as_uri()]
        argv += [str(self.config.resolved_entrypoint_path()), verb]
        return argv

    def _call_hook(
        self,
        verb: str,
        payload: Mapping[str, Any],
        *,
        home: Path,
        clock_ms: int | None = None,
    ) -> tuple[dict[str, Any], bool]:
        self._stats.hook_calls += 1
        if self._window_start_wall is None:
            self._window_start_wall = self._wall()
        started = time.monotonic()
        try:
            code, stdout, _stderr = self._hook_runner(
                self._argv(verb, clock=clock_ms is not None),
                json.dumps(dict(payload), ensure_ascii=False),
                timeout=self.config.limits.hook_timeout_s,
                cwd=self._cwd,
                env=self._hook_env(home, clock_ms),
            )
        except Exception:
            self._note_hook_duration(verb, started)
            self._stats.hook_failures += 1
            return {}, False
        self._note_hook_duration(verb, started)
        if code != 0:
            self._stats.hook_failures += 1
            return {}, False
        text = (stdout or "").strip()
        if not text:
            return {}, True
        try:
            parsed = json.loads(text.splitlines()[-1])
        except ValueError:
            return {"additionalContext": text}, True
        return (dict(parsed) if isinstance(parsed, Mapping) else {}), True

    def _note_hook_duration(self, verb: str, started: float) -> None:
        bound = _VENDOR_HOOK_TIMEOUT_S.get(verb)
        if bound is not None and time.monotonic() - started > bound:
            self._stats.hooks_over_vendor_timeout += 1

    def _fail(self, message: str, exc: BaseException | None = None) -> Any:
        error = MemoryBackendError(message)
        self._error = error
        raise error from exc

    # -- caps / guard ----------------------------------------------------------

    def _claim_round_slot(self) -> None:
        limits = self.config.limits
        if self._stats.rounds_claimed >= limits.max_rounds_per_probe:
            self._stats.cap_exceeded = True
            self._fail(
                f"honcho: round cap per probe reached ({limits.max_rounds_per_probe}) "
                f"for scenario {self.scenario_id}"
            )
        with self._run_lock:
            if int(self._run_counter.get("rounds", 0) or 0) >= limits.max_rounds_per_run:
                self._stats.cap_exceeded = True
                self._fail(
                    f"honcho: round cap per run reached ({limits.max_rounds_per_run}) "
                    f"at scenario {self.scenario_id}"
                )
            self._run_counter["rounds"] = int(self._run_counter.get("rounds", 0) or 0) + 1
        self._stats.rounds_claimed += 1
        if self.guard is not None:
            try:
                self.guard.reserve()
            except Exception as exc:
                self._fail(
                    f"honcho: budget guard rejected round for scenario "
                    f"{self.scenario_id}: {type(exc).__name__}: {exc}",
                    exc,
                )

    # -- ingest ----------------------------------------------------------------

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
                    {"round_id": f"{self.scenario_id}-r{index + 1}", "messages": list(item)}
                )
        return records

    def _tool_clock_ms(self, stamp: float | None, fallback: float) -> int:
        value = stamp if stamp is not None else fallback
        if self._last_tool_ts is not None and value <= self._last_tool_ts:
            value = self._last_tool_ts + 0.001
        self._last_tool_ts = value
        return int(round(value * 1000.0))

    def ingest_rounds(self, segments: Sequence[Any]) -> dict[str, Any]:
        """Seed planner segments through the plugin hooks, then the barrier."""

        if self._history_start is None and self._ts_base is None:
            self._history_start = first_segment_timestamp(list(segments))
        self.prepare()
        records = self._normalize_records(list(segments))
        seed_session = self._seed_session_id()
        captures_before = self._stats.captures
        attempted_complete = 0
        for record in records:
            turn_id = str(record["round_id"])
            rendered = render_codex_rollout(
                record["messages"],
                turn_id=turn_id,
                session_id=seed_session,
                base_ts=self._next_ts(),
                floor_ts=self._history_floor,
            )
            if rendered.real_time:
                self._history_floor = rendered.last_ts
            if rendered.last_ts is not None:
                self._last_rendered_ts = float(rendered.last_ts)
            if len(rendered.records) > 1:
                self._ts_tick += float(len(rendered.records) - 1)
            self._stats.dropped_intermediate_assistant += int(
                rendered.dropped_intermediate_assistant
            )
            self._stats.dropped_system_messages += int(rendered.dropped_system_messages)
            user_text = rendered.first_user_text
            if not user_text:
                self._stats.segments_incomplete += 1
                continue
            self._claim_round_slot()
            base_payload = {
                "session_id": seed_session,
                "turn_id": turn_id,
                "transcript_path": str(self._transcript_path),
                "cwd": str(self._cwd),
            }
            self._stats.prompt_hook_calls += 1
            self._call_hook(
                "prompt",
                {**base_payload, "hook_event_name": "UserPromptSubmit", "prompt": user_text},
                home=self._seed_home,
            )
            tool_events, orphans, without_result = extract_tool_events(record["messages"])
            self._stats.tool_orphan_results += int(orphans)
            self._stats.tool_calls_without_result += int(without_result)
            self._stats.dropped_tool_messages += int(orphans) + int(without_result)
            fallback_ts = float(rendered.last_ts) if rendered.last_ts else self._next_ts()
            for event in tool_events:
                queued_before, _sent = self._queue_lines(self._seed_home, seed_session)
                _result, ok = self._call_hook(
                    "observe",
                    {
                        **base_payload,
                        "hook_event_name": "PostToolUse",
                        "tool_name": event["tool_name"],
                        "tool_input": event["tool_input"],
                        "tool_response": event["tool_response"],
                    },
                    home=self._seed_home,
                    clock_ms=self._tool_clock_ms(event.get("timestamp"), fallback_ts),
                )
                if ok:
                    self._stats.tool_fed += 1
                queued_after, _sent = self._queue_lines(self._seed_home, seed_session)
                self._stats.tool_queued += max(0, queued_after - queued_before)
            skip_meta = (
                bool(rendered.records)
                and rendered.records[0].get("type") == "session_meta"
                and self._transcript_path.exists()
                and self._transcript_path.stat().st_size > 0
            )
            with self._transcript_path.open("a", encoding="utf-8") as handle:
                for row in rendered.records[1:] if skip_meta else rendered.records:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not rendered.complete:
                self._stats.segments_incomplete += 1
                continue
            attempted_complete += 1
            queued_before, _sent = self._queue_lines(self._seed_home, seed_session)
            _result, ok = self._call_hook(
                "writeback",
                {
                    **base_payload,
                    "hook_event_name": "Stop",
                    "last_assistant_message": rendered.final_text,
                    "stop_hook_active": False,
                },
                home=self._seed_home,
            )
            queued_after, _sent = self._queue_lines(self._seed_home, seed_session)
            captured = queued_after - queued_before
            if not ok or captured <= 0:
                self._stats.capture_missing += 1
                continue
            self._stats.messages_queued += captured
            self._stats.captures += 1
        stage_captures = self._stats.captures - captures_before
        if attempted_complete > 0 and stage_captures == 0:
            self._fail(
                f"honcho: no captures for scenario {self.scenario_id} "
                f"(complete={attempted_complete}, "
                f"capture_missing={self._stats.capture_missing}, "
                f"hook_failures={self._stats.hook_failures})"
            )
        if stage_captures > 0:
            self._wait_barrier(stage_captures=stage_captures)
        return self.stats()

    # -- barrier ----------------------------------------------------------------

    def _flush_queue(self, deadline: float) -> None:
        """Deliver what writeback left queued, with the plugin's own flush."""

        seed_session = self._seed_session_id()
        attempts = 0
        while True:
            total, sent = self._queue_lines(self._seed_home, seed_session)
            if sent >= total:
                return
            if attempts >= _MAX_FLUSH_ATTEMPTS or self._clock() >= deadline:
                self._fail(
                    f"honcho: plugin queue still holds {total - sent} undelivered "
                    f"entries for scenario {self.scenario_id} after {attempts} "
                    f"flush attempts"
                )
            if attempts:
                self._sleep(self.config.limits.poll_interval_s * attempts)
            attempts += 1
            self._stats.flush_calls += 1
            self._call_hook(
                "flush",
                {"session_id": seed_session, "cwd": str(self._cwd)},
                home=self._seed_home,
            )

    def _queue_status(self) -> Mapping[str, Any] | None:
        fn = getattr(self.server, "queue_status", None)
        if not callable(fn):
            return None
        try:
            status = fn(self.workspace)
        except Exception:
            return None
        return status if isinstance(status, Mapping) else None

    def _wait_drained(self, deadline: float, *, phase: str) -> None:
        """Wait until this workspace's deriver queue is empty for settle_s."""

        limits = self.config.limits
        quiet_since: float | None = None
        last: Mapping[str, Any] | None = None
        while True:
            now = self._clock()
            status = self._queue_status()
            if status is not None:
                last = status
                busy = int(status.get("pending_work_units") or 0) + int(
                    status.get("in_progress_work_units") or 0
                )
                if busy == 0:
                    if quiet_since is None:
                        quiet_since = now
                    if now - quiet_since >= limits.settle_s:
                        self._stats.queue_drained_last = True
                        return
                else:
                    quiet_since = None
            else:
                quiet_since = None
            if now >= deadline:
                self._stats.queue_drained_last = False
                self._fail(
                    f"honcho: deriver queue for scenario {self.scenario_id} not "
                    f"drained within {limits.barrier_timeout_s}s ({phase}; "
                    f"last status={dict(last) if last else None})"
                )
            self._sleep(limits.poll_interval_s)

    def _explicit_count(self, observer: str) -> int | None:
        fn = getattr(self.server, "explicit_conclusion_count", None)
        if not callable(fn):
            return None
        try:
            value = fn(self.workspace, observer, observer)
        except Exception:
            return None
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else None

    def _dream_gate(self, deadline: float) -> None:
        """Developer dream thresholds on the recorded session clock."""

        schedule = getattr(self.server, "schedule_dream", None)
        if not callable(schedule):
            # Fail closed: without the endpoint the thresholds cannot be
            # applied at all, and silently skipping every dream would
            # pass the barrier with dreams never scheduled.
            self._fail(
                "honcho: dream gate requires the server schedule_dream "
                f"endpoint (scenario {self.scenario_id})"
            )
        source_now = (
            self._history_floor
            if self._history_floor is not None
            else self._last_rendered_ts
        )
        if source_now is None:
            # Fail closed: without any recorded or rendered rollout clock the
            # min-hours-between-dreams threshold cannot be evaluated;
            # scheduling anyway would bypass it silently.
            self._fail(
                "honcho: dream gate has no recorded source clock "
                f"(_history_floor is None) for scenario {self.scenario_id}; "
                "refusing to guess the dream thresholds"
            )
        scheduled = False
        for observer in (PEER_NAME, AI_PEER):
            count = self._explicit_count(observer)
            if count is None:
                # Fail closed: an unknown conclusion count must not be
                # read as "below threshold" (that skipped dreams silently).
                self._fail(
                    "honcho: explicit conclusion count unknown for observer "
                    f"{observer} (scenario {self.scenario_id}); refusing to "
                    "skip the dream gate silently"
                )
            since = count - int(self._dream_baseline.get(observer, 0))
            if since < self.config.dream_document_threshold:
                continue
            last = self._last_dream_ts.get(observer)
            if last is not None:
                hours = (source_now - last) / 3600.0
                if hours < self.config.dream_min_hours_between_dreams:
                    continue
            try:
                ok = bool(
                    schedule(self.workspace, observer, observer, self.session_name)
                )
            except Exception as exc:
                self._fail(
                    f"honcho: schedule_dream failed for scenario {self.scenario_id} "
                    f"({observer}): {type(exc).__name__}: {exc}",
                    exc,
                )
            if not ok:
                self._fail(
                    f"honcho: schedule_dream refused for scenario {self.scenario_id} "
                    f"({observer})"
                )
            self._dream_baseline[observer] = count
            self._last_dream_ts[observer] = source_now
            self._stats.dream_requests += 1
            self.dream_log.append(
                {
                    "observer": observer,
                    "explicit_conclusions": count,
                    "since_last_dream": since,
                    "source_ts": source_now,
                }
            )
            scheduled = True
        if scheduled:
            self._wait_drained(deadline, phase="dream")

    def _wait_barrier(self, *, stage_captures: int) -> None:
        started = self._clock()
        deadline = started + self.config.limits.barrier_timeout_s
        self._flush_queue(deadline)
        self._wait_drained(deadline, phase="derive")
        # The dreamer's searches read this workspace's documents and vectors, so
        # the due embedding work is waited for before the dream request. The dream
        # gate keeps the budget the barrier had before this wait: its deadline
        # moves by the time the wait took.
        before_dream = self._clock()
        self._wait_embeddings(deadline)
        deadline += max(0.0, self._clock() - before_dream)
        self._dream_gate(deadline)
        self._wait_embeddings(deadline)
        self._stats.barrier_wait_s += max(0.0, self._clock() - started)
        self._settle_proxy(stage_captures=stage_captures)
        self._check_family()

    def _server_call(self, name: str, *args: Any) -> Any:
        """A server observation the family check needs; unknown means failure.

        The workspace counts are read up to WORKSPACE_COUNTS_ATTEMPTS times,
        pausing WORKSPACE_COUNTS_PAUSE_S between attempts (db_read_retries counts
        the repeats). Only the last failed read fails the family.
        """

        fn = getattr(self.server, name, None)
        if not callable(fn):
            self._fail(
                f"honcho: server exposes no {name}; the family check cannot run "
                f"for scenario {self.scenario_id}"
            )
        retries = WORKSPACE_COUNTS_ATTEMPTS - 1 if name == "workspace_db_counts" else 0
        for _ in range(retries):
            try:
                return fn(*args)
            except MemoryBackendError:
                raise
            except Exception:
                self._stats.db_read_retries += 1
                self._sleep(WORKSPACE_COUNTS_PAUSE_S)
        try:
            return fn(*args)
        except MemoryBackendError:
            raise
        except Exception as exc:
            self._fail(
                f"honcho: {name} failed for scenario {self.scenario_id}: "
                f"{type(exc).__name__}: {exc}",
                exc,
            )

    def _embeddings_due_quietly(self) -> int | None:
        """The family's due embedding rows now, or None when this read failed.

        The wait only polls, so a failed read means "not ready yet". The read
        bypasses _server_call on purpose: _fail would also set the family's
        error, and the settle check still reads its counts fail-closed.
        """

        fn = getattr(self.server, "workspace_db_counts", None)
        if not callable(fn):
            return None
        try:
            value = fn(self.workspace)
        except Exception:
            return None
        if not isinstance(value, Mapping):
            return None
        due = value.get("embeddings_pending_due")
        if not isinstance(due, int) or isinstance(due, bool):
            return None
        return int(due)

    def _wait_embeddings(self, deadline: float) -> None:
        """Wait for the family's due embedding work before the dream and the settle.

        The barrier calls this twice: before the dream request and after the
        dream gate. The gate is this family's own workspace, counted live on the
        server's Postgres with the workspace counts: the pending, backoff-eligible
        rows of ``documents`` (not deleted) and ``message_embeddings``, the two
        stores the dreamer's searches read (reconciler/sync_vectors.py:43-54).
        Rows still in sync backoff are not waited for, so one failing row cannot
        hold a barrier for hours. A read that fails is "not ready yet"
        (embedding_wait_read_errors): the wait polls on. A wait still due at the
        barrier deadline is counted (embedding_wait_timeouts). Neither fails the
        family: a timeout is not proof that a vector was lost. A vector the vendor
        gave up on is a different count (embedding_sync_failed) and does fail it.
        The settle check reads the same counts fail-closed (_workspace_db_counts).
        """

        started = self._clock()
        while True:
            due = self._embeddings_due_quietly()
            if due is None:
                self._stats.embedding_wait_read_errors += 1
            elif due == 0:
                self._stats.embedding_wait_s += max(0.0, self._clock() - started)
                return
            if self._clock() >= deadline:
                self._stats.embedding_wait_s += max(0.0, self._clock() - started)
                self._stats.embedding_wait_timeouts += 1
                return
            self._sleep(self.config.limits.poll_interval_s)

    def _expected_plugin_messages(self) -> int:
        total = 0
        for entry in self._queue_entries(self._seed_home, self._seed_session_id()):
            text = entry.get("text")
            total += plugin_message_parts(
                str(entry.get("role") or ""), text if isinstance(text, str) else ""
            )
        return total

    def _check_family(self) -> None:
        """What the deriver can lose without an error, checked after settle.

        The LLM window is ``[first hook call, now]`` of this family. Only a 400
        the provider sent (HONCHO_SILENT_LLM_STATUSES: Honcho's structured-output
        path stores it as an empty result) fails the family through the window.
        The route is shared by the parallel families and its ledger names no
        family: every family whose LLM window covers it fails, including families
        whose own calls succeeded. A silent 400 is a proven loss, so the arm is
        not comparable either way; failing every covering family keeps the family
        that lost data from being scored as memory weakness. Other 4xx raise and
        reach the queue check. A dream run that ended failed fails the family;
        interrupted and still-running runs are counted only. A vector row the
        vendor gave up on, a torn plugin queue line and a failed workspace count
        read (after its retries) fail the family too; an unreadable conclusion
        total only warns. Server-side counts are read per workspace (the family's
        own).
        """

        window_end = self._wall()
        window_start = (
            self._window_start_wall
            if self._window_start_wall is not None
            else window_end
        )
        rejections = self._server_call(
            "llm_rejections_between", window_start, window_end
        )
        self._stats.llm_4xx = len(rejections)
        silent = [
            int(status)
            for _at, status, upstream in rejections
            if is_silent_llm_rejection(int(status), upstream=bool(upstream))
        ]
        self._stats.llm_4xx_silent = len(silent)
        if silent:
            codes = sorted(set(silent))
            self._fail(
                "honcho: "
                f"{len(silent)} LLM call(s) answered HTTP "
                f"{'/'.join(str(code) for code in codes)} inside family "
                f"{self.scenario_id}'s window; Honcho's structured-output path "
                "stores such a call as an empty result without an error, so this "
                "family's memory may be incomplete. The route is shared by the "
                "parallel families and its ledger names no family, so a silent 4xx "
                "fails every family whose window covers it, including families whose "
                "own calls succeeded. A silent 4xx is a proven loss, so the arm is not "
                "comparable either way; failing every covering family keeps the family "
                "that lost data from being scored as memory weakness"
            )
        counts = self._workspace_db_counts()
        self._stats.deriver_failed_items = counts["failed_items"]
        self._stats.dreams_confirmed = counts["dreams_manual"]
        self._stats.dreams_auto = counts["dreams_auto"]
        self._stats.dreams_failed = counts["dreams_failed"]
        self._stats.dreams_interrupted = counts["dreams_interrupted"]
        self._stats.dreams_unfinished = counts["dreams_unfinished"]
        if counts["failed_items"] > 0:
            self._fail(
                f"honcho: {counts['failed_items']} deriver queue item(s) ended in "
                f"an error for scenario {self.scenario_id}; their messages were "
                "not derived"
            )
        self._stats.embedding_sync_failed = counts["embedding_sync_failed"]
        if counts["embedding_sync_failed"] > 0:
            self._fail(
                f"honcho: {counts['embedding_sync_failed']} vector row(s) of scenario "
                f"{self.scenario_id} ended failed: the vendor gave up after 20 tries "
                "(MAX_SYNC_ATTEMPTS, reconciler/sync_vectors.py:40, :222, :245), so "
                "the vector is lost"
            )
        # A dream's specialists are caught by the dreamer (dreamer/orchestrator.py
        # :311-316, :343-344), so the queue item completes and only the run row
        # shows the failure. That is breakage of the family's dream, so it fails
        # the family.
        if counts["dreams_failed"] > 0:
            self._fail(
                f"honcho: {counts['dreams_failed']} dream run(s) of scenario "
                f"{self.scenario_id} ended failed: dream run failed; the dreamer "
                "swallowed a specialist exception, so the dream's changes are "
                "partly lost (a broken probe, not weak memory)"
            )
        # interrupted (only the 24-hour sweep sets it: crud/dream_history.py:589-595)
        # and unfinished (still running at the check) are counted, not failed. The
        # queue reclaims and re-runs a cut-off attempt as a new run (crud/deriver.py
        # :465), so the row does not prove lost changes.
        # Every queued entry was delivered before this point (_flush_queue),
        # and the server stores each message it receives (create_messages
        # does not deduplicate). So fewer stored messages than the plugin's
        # split of the queue is a loss; more is a duplicate: a batch the plugin
        # sends again after a failed upload (src/hooks/flush.ts:136-143), counted
        # and not failed.
        queued = self._queue_lines(self._seed_home, self._seed_session_id())[0]
        expected = self._expected_plugin_messages()
        self._stats.messages_on_server = counts["messages"]
        self._stats.messages_expected = expected
        self._stats.duplicate_messages = max(0, counts["messages"] - expected)
        if counts["messages"] < expected:
            self._fail(
                f"honcho: {expected - counts['messages']} message(s) of the plugin "
                f"queue never reached the server for scenario {self.scenario_id} "
                f"({counts['messages']} stored, {expected} expected from "
                f"{queued} queued entries)"
            )
        torn = self._queue_torn_lines(self._seed_home, self._seed_session_id())
        self._stats.torn_queue_lines = torn
        if torn > 0:
            self._fail(
                f"honcho: {torn} torn line(s) in the plugin queue of scenario "
                f"{self.scenario_id}: a write was interrupted mid-append, so the "
                "capture on that line is lost; the plugin skips such a line silently "
                "(codex-honcho-0.1.1/src/queue.ts:52-56)"
            )
        explicit = self._explicit_conclusions_total()
        if explicit is None:
            print(
                "WARNING honcho: explicit conclusion total unreadable for scenario "
                f"{self.scenario_id}; the conclusion check is skipped (counted, not failed)",
                file=sys.stderr,
            )
            return
        self._stats.explicit_conclusions = explicit
        if explicit == 0 and self._stats.captures > 0:
            self._stats.families_without_conclusions = 1
            if self._stats.conclusion_warning is None:
                message = (
                    f"no explicit conclusions in workspace of scenario "
                    f"{self.scenario_id} after {self._stats.captures} captures: the "
                    "deriver derived nothing from this family (counted, not failed)"
                )
                self._stats.conclusion_warning = f"honcho: {message}"
                print(f"WARNING honcho: {message}", file=sys.stderr)

    def _workspace_db_counts(self) -> dict[str, int]:
        value = self._server_call("workspace_db_counts", self.workspace)
        keys = (
            "failed_items",
            "messages",
            "dreams_manual",
            "dreams_auto",
            "dreams_failed",
            "dreams_interrupted",
            "dreams_unfinished",
            "embeddings_pending_due",
            "embedding_sync_failed",
        )
        if not isinstance(value, Mapping) or any(
            not isinstance(value.get(key), int) or isinstance(value.get(key), bool)
            for key in keys
        ):
            self._fail(
                f"honcho: database counts unreadable for scenario {self.scenario_id}"
            )
        return {key: int(value[key]) for key in keys}

    def _explicit_conclusions_total(self) -> int | None:
        """The workspace's explicit conclusion total, or None when no count came back.

        An unknown total is a counted warning, not a failure: the conclusions
        only feed the zero-conclusion warning, and a failed count loses no
        message or vector. An exception from the server still fails closed.
        """

        value = self._server_call("explicit_conclusion_total", self.workspace)
        if not isinstance(value, int) or isinstance(value, bool):
            self._stats.conclusion_read_errors += 1
            return None
        return int(value)

    # -- metering (telescoping settle) ---------------------------------------------

    def _ensure_telescope_baseline_locked(self) -> dict[str, Any]:
        existing = self._run_counter.get("honcho_proxy_baseline")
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
        self._run_counter["honcho_proxy_baseline0"] = dict(stored)
        self._run_counter["honcho_proxy_baseline"] = stored
        return stored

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

    def _settle_proxy(self, *, stage_captures: int) -> None:
        with self._run_lock:
            baseline = self._ensure_telescope_baseline_locked()
            now = self._proxy_snapshot()
            if not baseline or not now:
                self._fail(
                    f"honcho: proxy snapshot unavailable at settle for scenario "
                    f"{self.scenario_id}; refusing delta from zero"
                )
            missing = [
                key for key in _TELESCOPE_SETTLED_KEYS if key not in now or key not in baseline
            ]
            if missing:
                self._fail(
                    f"honcho: proxy snapshot missing counters {missing} at settle "
                    f"for scenario {self.scenario_id}"
                )
            deltas = {
                key: float(now.get(key) or 0.0) - float(baseline.get(key) or 0.0)
                for key in _TELESCOPE_SETTLED_KEYS
            }
            negative = [key for key, value in deltas.items() if value < 0]
            if negative:
                self._fail(
                    f"honcho: proxy counters moved backwards {negative} at settle "
                    f"for scenario {self.scenario_id}"
                )
            self._run_counter["honcho_proxy_baseline"] = dict(now)
            for key, settled_key in _TELESCOPE_SETTLED_KEYS.items():
                if key == "llm_cost_usd":
                    self._run_counter[settled_key] = float(
                        self._run_counter.get(settled_key, 0.0) or 0.0
                    ) + deltas[key]
                else:
                    self._run_counter[settled_key] = int(
                        self._run_counter.get(settled_key, 0) or 0
                    ) + int(deltas[key])
            self._run_counter["honcho_memory_settled_usd"] = float(
                self._run_counter.get("honcho_memory_settled_usd", 0.0) or 0.0
            ) + deltas["llm_cost_usd"]
            global_llm_calls = int(
                self._run_counter.get("honcho_settled_llm_calls", 0) or 0
            )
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
                f"honcho: metered zero for scenario {self.scenario_id} "
                f"(stage_captures={stage_captures}, settled_llm_calls_run_wide=0); "
                f"refusing silent unmetered memory"
            )
        self._stats.metering_complete = stage_captures == 0 or global_llm_calls > 0

    # -- recall (probe fork) ------------------------------------------------------

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        """Probe read through a recall-only hook fork (nothing is written)."""

        self.prepare()
        self._stats.recall_calls += 1
        self._fork_seq += 1
        if probe_id:
            fork_session = f"{_safe(probe_id)}-{self.run_token}-fork{self._fork_seq}"
        else:
            fork_session = f"fork-{self.run_token}-{self._fork_seq}"
        fork_home = self.family_dir / f"home_fork_{self._fork_seq}"
        self._write_home(fork_home)
        backoffs = tuple(float(value) for value in _RECALL_RETRY_BACKOFFS_S)
        start_result: dict[str, Any] = {}
        attempts = 0
        for attempt in range(len(backoffs) + 1):
            attempts = attempt + 1
            start_result, ok = self._call_hook(
                "recall",
                {
                    "hook_event_name": "SessionStart",
                    "session_id": fork_session,
                    "source": "startup",
                    "transcript_path": str(fork_home / "rollout.jsonl"),
                    "cwd": str(self._cwd),
                },
                home=fork_home,
            )
            # The plugin writes its context cache only after a successful
            # peer-context fetch; without it the recall failed silently.
            if ok and self._context_cache_written(fork_home, fork_session):
                break
            if attempt < len(backoffs):
                self._stats.recall_retries += 1
                self._sleep(backoffs[attempt])
                continue
            raise MemoryBackendError(
                f"honcho: fork recall failed for probe {probe_id or fork_session} "
                f"(no peer context after {attempts} attempts)"
            )
        prompt_result, _ok = self._call_hook(
            "prompt",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": fork_session,
                "turn_id": f"{fork_session}-t1",
                "prompt": query,
                "transcript_path": str(fork_home / "rollout.jsonl"),
                "cwd": str(self._cwd),
            },
            home=fork_home,
        )
        injected = "\n".join(
            text
            for text in (
                extract_additional_context(start_result),
                extract_additional_context(prompt_result),
            )
            if text
        )
        items_all, open_tag, dropped = honcho_recall_items(injected)
        self._stats.recall_lines_dropped += int(dropped)
        # No harness item cap: the plugin's own renderContext limits
        # bound the hook output, and real Codex injects it whole.
        chunks = items_all
        open_tag = open_tag or f'<honcho-memory peer="{PEER_NAME}">'
        close_tag = "</honcho-memory>"
        wrapper_tokens = token_count(open_tag) + token_count(close_tag)
        body, _tokens, _truncated, omitted, selected = pack_complete_context(
            chunks,
            None
            if self.budget_tokens is None
            else max(1, self.budget_tokens - wrapper_tokens),
            separator="\n",
        )
        text = f"{open_tag}\n{body}\n{close_tag}" if body else ""
        hint_lines = [
            line.strip()
            for line in injected.splitlines()
            if "honcho memory tools" in line.casefold()
            and "honcho.dev" not in line.casefold()
        ]
        if hint_lines:
            candidate = f"{text}\n{hint_lines[0]}" if text else hint_lines[0]
            if (
                self.budget_tokens is None
                or token_count(candidate) <= self.budget_tokens
            ):
                text = candidate
        omitted_total = int(omitted)
        diagnostics: dict[str, Any] = {
            "backend": self.name,
            "deviation": HONCHO_RENDER_DEVIATION,
            "probe_read_path": "plugin_hook_fork_recall_plus_honcho_tools",
            "context_limit": None,
            "returned_count": len(items_all),
            "selected_indices": selected,
            "omitted_count": omitted_total,
            "non_memory_lines_dropped": int(dropped),
            "recall_attempts": int(attempts),
            "hook_failures": self._stats.hook_failures,
            "seed_recall_discarded": self._stats.seed_recall_calls,
            "workspace": self.workspace,
            "dream_requests": self._stats.dream_requests,
        }
        return MemoryContext(
            text=text,
            chunks=[chunks[index] for index in selected],
            tokens=token_count(text),
            item_count=len(selected),
            omitted_count=omitted_total,
            diagnostics=diagnostics,
        )

    # -- read-only probe tools ---------------------------------------------------

    def _run_honcho_tool(
        self, tool_name: str, fn: Callable[[], str]
    ) -> tuple[str, bool]:
        self.prepare()
        try:
            text = fn()
        except Exception as exc:
            with self._tool_lock:
                self._stats.mcp_tool_calls += 1
                self._stats.mcp_tool_errors += 1
            raise MemoryBackendError(
                f"honcho: {tool_name} failed for scenario {self.scenario_id}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        finally:
            if self._proxy_snapshot():
                self._settle_proxy(stage_captures=0)
        with self._tool_lock:
            self._stats.mcp_tool_calls += 1
        return text, False

    def _tool_honcho_search(self, arguments: Mapping[str, Any]) -> tuple[str, bool]:
        query = str(arguments.get("query") or "").strip()
        if not query:
            with self._tool_lock:
                self._stats.mcp_tool_calls += 1
                self._stats.mcp_tool_errors += 1
            return "query must be a non-empty string", True
        scope_peer_id = str(arguments.get("peer_id") or "").strip()
        scope_session_id = str(arguments.get("session_id") or "").strip()
        # Official MCP (contemporary with 0.1.1) checks session_id
        # first: with both scopes given, the search is session-scoped.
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
        limit = min(int(raw_limit), 50)

        def _exec() -> str:
            if scope_session_id:
                rows = self.server.session_search(
                    self.workspace, scope_session_id, query, limit=limit
                )
            elif scope_peer_id:
                rows = self.server.peer_search(
                    self.workspace, scope_peer_id, query, limit=limit
                )
            else:
                rows = self.server.workspace_search(self.workspace, query, limit=limit)
            if not rows:
                return "No matching messages found in Honcho."
            lines: list[str] = []
            for row in rows:
                stamp = row.get("created_at") or ""
                peer_id = row.get("peer_id") or ""
                content = str(row.get("content") or "").strip()
                prefix = f"[{stamp}] " if stamp else ""
                who = f"{peer_id}: " if peer_id else ""
                if content:
                    lines.append(f"{prefix}{who}{content}")
            return "\n".join(lines) or "No matching messages found in Honcho."

        return self._run_honcho_tool("honcho_search", _exec)

    def _tool_honcho_get_peer_context(
        self, arguments: Mapping[str, Any]
    ) -> tuple[str, bool]:
        peer_id = str(arguments.get("peer_id") or "").strip()
        if not peer_id:
            with self._tool_lock:
                self._stats.mcp_tool_calls += 1
                self._stats.mcp_tool_errors += 1
            return "peer_id must be a non-empty string", True
        target_peer_id = str(arguments.get("target_peer_id") or "").strip() or None
        search_query = str(arguments.get("search_query") or "").strip() or None
        raw_max = arguments.get("max_conclusions")
        max_conclusions: int | None = None
        if raw_max is not None:
            if (
                isinstance(raw_max, bool)
                or not isinstance(raw_max, (int, float))
                or int(raw_max) <= 0
            ):
                with self._tool_lock:
                    self._stats.mcp_tool_calls += 1
                    self._stats.mcp_tool_errors += 1
                return "max_conclusions must be a positive integer", True
            max_conclusions = min(int(raw_max), 50)

        def _exec() -> str:
            ctx = self.server.peer_context(
                self.workspace,
                peer_id,
                target_peer_id=target_peer_id,
                search_query=search_query,
                max_conclusions=max_conclusions,
            )
            representation = str(ctx.get("representation") or "").strip()
            peer_card = [
                str(item).strip()
                for item in (ctx.get("peer_card") or [])
                if str(item).strip()
            ]
            parts: list[str] = []
            if representation:
                parts.append(f"representation:\n{representation}")
            if peer_card:
                parts.append(
                    "peer_card:\n" + "\n".join(f"- {item}" for item in peer_card)
                )
            return "\n".join(parts) or "No peer context conclusions found."

        return self._run_honcho_tool("honcho_get_peer_context", _exec)

    def _tool_honcho_chat(self, arguments: Mapping[str, Any]) -> tuple[str, bool]:
        peer_id = str(arguments.get("peer_id") or "").strip()
        if not peer_id:
            with self._tool_lock:
                self._stats.mcp_tool_calls += 1
                self._stats.mcp_tool_errors += 1
            return "peer_id must be a non-empty string", True
        target_peer_id = str(arguments.get("target_peer_id") or "").strip() or None
        session_id = str(arguments.get("session_id") or "").strip() or None
        query = str(arguments.get("query") or "").strip()
        if not query:
            with self._tool_lock:
                self._stats.mcp_tool_calls += 1
                self._stats.mcp_tool_errors += 1
            return "query must be a non-empty string", True
        level = arguments.get("reasoning_level")
        level_str = (
            str(level).strip() if isinstance(level, str) and level.strip() else None
        )
        if level_str is not None and level_str not in {
            "minimal",
            "low",
            "medium",
            "high",
            "max",
        }:
            with self._tool_lock:
                self._stats.mcp_tool_calls += 1
                self._stats.mcp_tool_errors += 1
            return (
                "reasoning_level must be one of minimal, low, medium, high, max",
                True,
            )

        def _exec() -> str:
            answer = self.server.peer_chat(
                self.workspace,
                peer_id,
                query,
                reasoning_level=level_str,
                target_peer_id=target_peer_id,
                session_id=session_id,
            )
            return answer.strip() or "No answer found in Honcho memory."

        return self._run_honcho_tool("honcho_chat", _exec)

    def _note_tool_limit_hit(self) -> None:
        with self._tool_lock:
            self._stats.mcp_tool_limit_hits += 1

    def probe_tools(self) -> CallableMemoryTools:
        """Harness read-only probe tools mirroring the official Honcho MCP
        schemas contemporary with codex-honcho@0.1.1 over the local Honcho
        API; the ``honcho_`` prefix is a harness naming convention.
        """

        self.prepare()
        tools = [
            {
                "name": "honcho_search",
                "description": (
                    "Semantic lookup over past user/assistant messages in "
                    "Honcho. Without peer_id or session_id it searches the "
                    "whole workspace, including assistant (codex) messages; "
                    "when both peer_id and session_id are given, "
                    "session_id takes priority (session-scoped search, "
                    "as in the official MCP)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query.",
                        },
                        "peer_id": {
                            "type": "string",
                            "description": (
                                "Optional peer to restrict the search to "
                                "(typically 'user' or 'codex'). Ignored "
                                "when session_id is also given "
                                "(session_id takes priority)."
                            ),
                        },
                        "session_id": {
                            "type": "string",
                            "description": (
                                "Optional session to restrict the search to. "
                                "Takes priority over peer_id when both are "
                                "given."
                            ),
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of messages to return (default 10, harness cap 50).",
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "honcho_get_peer_context",
                "description": (
                    "Query a peer's structured representation and peer card "
                    "(conclusions and facts) in Honcho. peer_id is required "
                    "(the observer peer, typically 'user' or 'codex'); "
                    "target_peer_id, when set, is the peer whose context is "
                    "read from peer_id's perspective and defaults to peer_id."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "peer_id": {
                            "type": "string",
                            "description": (
                                "Required observer peer (typically 'user' or 'codex')."
                            ),
                        },
                        "target_peer_id": {
                            "type": "string",
                            "description": (
                                "Optional peer to get the context for, from "
                                "peer_id's perspective (defaults to peer_id)."
                            ),
                        },
                        "search_query": {
                            "type": "string",
                            "description": "Optional semantic search query to curate the representation around.",
                        },
                        "max_conclusions": {
                            "type": "integer",
                            "description": "Optional maximum number of conclusions to include (harness cap 50).",
                        },
                    },
                    "required": ["peer_id"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "honcho_chat",
                "description": (
                    "Ask Honcho's dialectic agent a natural-language question "
                    "about a peer's history, decisions, and exact values. "
                    "peer_id is required (typically 'user' or 'codex'); "
                    "target_peer_id, when set, is the peer the answer is "
                    "about, from peer_id's perspective."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "peer_id": {
                            "type": "string",
                            "description": (
                                "Required peer to ask (typically 'user' or 'codex')."
                            ),
                        },
                        "query": {
                            "type": "string",
                            "description": "Natural-language question about the peer's history.",
                        },
                        "target_peer_id": {
                            "type": "string",
                            "description": (
                                "Optional peer to get the answer for, from "
                                "peer_id's perspective (defaults to peer_id)."
                            ),
                        },
                        "session_id": {
                            "type": "string",
                            "description": "Optional session to scope the answer to.",
                        },
                        "reasoning_level": {
                            "type": "string",
                            "enum": ["minimal", "low", "medium", "high", "max"],
                            "description": "Optional reasoning depth (default server 'low').",
                        },
                    },
                    "required": ["peer_id", "query"],
                    "additionalProperties": False,
                },
            },
        ]
        return CallableMemoryTools(
            tools,
            handlers={
                "honcho_search": self._tool_honcho_search,
                "honcho_get_peer_context": self._tool_honcho_get_peer_context,
                "honcho_chat": self._tool_honcho_chat,
            },
            max_calls=DEFAULT_MEMORY_TOOL_MAX_CALLS,
            on_limit_hit=self._note_tool_limit_hit,
        )

    # -- stats / close ------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        s = self._stats
        return {
            "scenario_id": self.scenario_id,
            "captures": s.captures,
            "rounds_submitted": s.captures,
            "capture_missing": s.capture_missing,
            "segments_incomplete": s.segments_incomplete,
            "dropped_tool_messages": s.dropped_tool_messages,
            "dropped_intermediate_assistant": s.dropped_intermediate_assistant,
            "dropped_system_messages": s.dropped_system_messages,
            "tool_fed": s.tool_fed,
            "tool_queued": s.tool_queued,
            "tool_orphan_results": s.tool_orphan_results,
            "tool_calls_without_result": s.tool_calls_without_result,
            "seed_recall_calls": s.seed_recall_calls,
            "prompt_hook_calls": s.prompt_hook_calls,
            "hook_calls": s.hook_calls,
            "hook_failures": s.hook_failures,
            "recall_calls": s.recall_calls,
            "recall_retries": s.recall_retries,
            "recall_lines_dropped": s.recall_lines_dropped,
            "search_calls": s.recall_calls,
            "flush_calls": s.flush_calls,
            "messages_queued": s.messages_queued,
            "dream_requests": s.dream_requests,
            "dreams_confirmed": s.dreams_confirmed,
            "dreams_auto": s.dreams_auto,
            "dreams_failed": s.dreams_failed,
            "dreams_interrupted": s.dreams_interrupted,
            "dreams_unfinished": s.dreams_unfinished,
            "llm_4xx": s.llm_4xx,
            "llm_4xx_silent": s.llm_4xx_silent,
            "deriver_failed_items": s.deriver_failed_items,
            "explicit_conclusions": s.explicit_conclusions,
            "families_without_conclusions": s.families_without_conclusions,
            "conclusion_warning": s.conclusion_warning,
            "hooks_over_vendor_timeout": s.hooks_over_vendor_timeout,
            "messages_on_server": s.messages_on_server,
            "messages_expected": s.messages_expected,
            "duplicate_messages": s.duplicate_messages,
            "barrier_wait_s": round(s.barrier_wait_s, 3),
            "embedding_wait_s": round(s.embedding_wait_s, 3),
            "embedding_wait_timeouts": s.embedding_wait_timeouts,
            "embedding_wait_read_errors": s.embedding_wait_read_errors,
            "embedding_sync_failed": s.embedding_sync_failed,
            "db_read_retries": s.db_read_retries,
            "conclusion_read_errors": s.conclusion_read_errors,
            "torn_queue_lines": s.torn_queue_lines,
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
            "queue_drained_last": bool(s.queue_drained_last),
            "mcp_tool_calls": s.mcp_tool_calls,
            "mcp_tool_errors": s.mcp_tool_errors,
            "mcp_tool_limit_hits": s.mcp_tool_limit_hits,
            "workspace": self.workspace,
            "error": (
                f"{type(self._error).__name__}: {self._error}"
                if self._error is not None
                else None
            ),
        }

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        row: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key in _STATS_INT_KEYS:
            row[key] = int(after.get(key) or 0) - int(before.get(key) or 0)
        row["extraction_cost_usd"] = float(after.get("extraction_cost_usd") or 0.0) - float(
            before.get("extraction_cost_usd") or 0.0
        )
        row["barrier_wait_s"] = round(
            float(after.get("barrier_wait_s") or 0.0)
            - float(before.get("barrier_wait_s") or 0.0),
            3,
        )
        row["embedding_wait_s"] = round(
            float(after.get("embedding_wait_s") or 0.0)
            - float(before.get("embedding_wait_s") or 0.0),
            3,
        )
        row["embedding_cost_usd"] = 0.0
        row["rounds_submitted"] = row["captures"]
        row["queue_drained_last"] = bool(after.get("queue_drained_last"))
        row["metering_complete"] = bool(after.get("metering_complete"))
        row["cap_exceeded"] = bool(after.get("cap_exceeded"))
        row["workspace"] = self.workspace
        row["conclusion_warning"] = after.get("conclusion_warning")
        row["error"] = after.get("error")
        return row

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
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
