"""Cross-arm summary of one run: accuracy, cost and cost per correct answer.

The benchmark's question is whether a memory system pays for itself, so
the summary puts each arm's accuracy next to what it cost and compares
both with ``raw_history`` (the whole history in context), the reference
any memory system has to beat on cost without losing accuracy.

Every number is read from the arms' ``metrics.json``; nothing is
re-estimated. ``cost_usd`` is what the budget guard settled for the arm
(agent and judge calls, plus memory-system calls where the memory cost
is metered). ROI figures (cost per passed probe / per correct field
and the vs-raw-history cost ratio) are computed from the agent share
only (``costs.cost_agent_usd``; legacy bundles without it fall back to
total minus judge and metered memory), so judging an arm never makes
the arm itself look more expensive. ``cost_complete`` is false when
the arm's own metrics say memory calls were not priced (mem0's
extraction calls today), and also when a memory-route proxy call was
sent upstream and never answered (a terminal ``upstream_status`` 0 row
with no usage: the provider may have charged for it, so the recorded
memory cost is a lower bound). New bundles price that through the
``extraction_unanswered_calls`` metric (the runner's per-arm delta of
the proxy counter, memory routes only — the agent leg's ``/runner/``
route is out of scope); bundles without the key fall back to a scan of
the arm's own proxy ledger, and when no such ledger exists the count
is ``None`` (unknown, flag untouched) rather than clean. Route refusals
(``rejected_auth`` / ``rejected_stream``), absorbed 429/overload
retries and deadline-before-send attempts never count. So a
cheaper-looking arm is never silently compared on partial cost. Local infrastructure (embedding and
reranker servers) is not priced in any arm. ``memory_cache_warm`` marks
an arm whose metered memory calls came back almost entirely from the
provider's prompt cache, left by an earlier run of the same arm; its
memory cost is understated and it is not compared with ``raw_history``.

``probes_broken`` counts the probes whose termination is broken:
``memory_error`` or ``provider_error`` (the runner replaced the trace with
an empty one because the memory or the provider failed) and
``budget_exceeded`` (the benchmark's own budget guard stopped the probe).
That probe's fail says nothing about the memory. Broken fails stay in the
accuracy denominators (leaving them out would let an arm that fails its
hard probes look better). Instead an arm with a broken probe is not
``comparable``, and neither is a comparison with a broken ``raw_history``,
until the broken families are rerun. ``context_overflow`` is not broken:
the memory injected more than the context holds, which is a memory failure.
Metrics written by code before commit 3978ea9 (2026-12-08) have no
``termination_reasons``: their broken count is ``None`` (unknown, not zero)
and does not block a comparison.

``fields_total`` is the rubric field count of every probe, empty traces
included. Metrics that lack the key (written by code that does not write it
yet) take the count of ``field_statuses`` entries instead. That count leaves
out the fields of empty traces, so for an arm with empty traces its field
accuracy is overstated; without empty traces it is exact.
``fields_total_source`` says which count an arm used.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:
    from harness.cache_cost_sim import (
        resolve_cache_params,
        resolve_rates,
        simulate_agent_bundle,
        simulate_memory_chains,
    )
except ImportError:  # pragma: no cover - loaded with harness/ on sys.path
    from cache_cost_sim import (  # type: ignore[no-redef]
        resolve_cache_params,
        resolve_rates,
        simulate_agent_bundle,
        simulate_memory_chains,
    )

REFERENCE_ARM = "raw_history"
SUMMARY_VERSION = 4
COMPLETE_COST_STATUSES = frozenset(
    {
        "not_applicable",
        "metered_proxy",
        "metered_gateway_jev_telemetry",
        "metered_generation_gate",
    }
)
METERED_COST_STATUSES = frozenset(
    {"metered_proxy", "metered_gateway_jev_telemetry", "metered_generation_gate"}
)
# Termination reasons that break a probe. memory_error and provider_error are
# the traces the runner writes in place of the agent loop when the memory or
# the provider failed (tools/run_session_baselines.py _memory_error_trace and
# _provider_error_trace). budget_exceeded is the benchmark's own budget guard
# stopping a probe (harness/session_action_baselines.py). context_overflow is
# not one of them: a memory injection that does not fit is a memory failure.
BROKEN_PROBE_REASONS = ("memory_error", "provider_error", "budget_exceeded")


# Warm provider cache on memory calls. The provider caches prompt
# prefixes across runs: a per-run ``prompt_cache_key`` does not isolate
# them (v5 mem0 check: the agent's first call of a probe, under a fresh
# run key, came back 2420 of 2431 tokens cached). A memory system's write
# calls each carry transcript the run has not sent before, so in a cold
# run every call leaves at least that new text uncached (v5: ReMe ~1500,
# Hindsight ~2400, Cognee ~1170, LedgerMind core ~950 uncached tokens per
# call). An average below this floor means the memory's prompts, new
# transcript included, were already in the provider cache from an
# earlier run of the same arm, so its memory cost is understated (v5
# mem0 rerun: 237 per call, 97.7% cached, memory $0.0147 against about
# $0.025 cold). The provider caches in 128-token blocks, so a cold call
# leaves at most a block of rounding on top of its new text. The share
# guard keeps small prompts (100 tokens/call, nothing cached) from
# reading as warm on the <512 rule alone.
WARM_CACHE_UNCACHED_TOKENS_PER_CALL = 512
WARM_CACHE_MIN_CACHED_SHARE = 0.5


def memory_cache_check(metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    """Uncached input per metered memory LLM call; ``warm`` when implausibly low.

    ``warm`` needs both fewer than 512 uncached tokens per call on
    average and at least half of prompt tokens cached, so small prompts
    with little cached do not read as warm. Reads the arm's own
    ``memory_extraction`` counters. LedgerMind's money calls are its
    core gateway calls (its ``extraction_*`` tokens are telemetry over
    every http event, and its jev leg reports no cached tokens); the
    core-gateway counters are read only for that arm. Returns ``None``
    when the arm has no metered memory calls, does not record cached
    tokens, or any counter is not a non-negative ``int`` (``bool``
    excluded), so a hand-edited or buggy bundle claims nothing either
    way instead of raising.
    """

    stats = metrics.get("memory_extraction")
    if not isinstance(stats, Mapping):
        return None
    if metrics.get("arm") == "ledgermind":
        prefix, source = "core_gateway", "ledgermind core gateway"
    else:
        prefix, source = "extraction", "memory extraction"
    calls = stats.get(f"{prefix}_calls")
    prompt = stats.get(f"{prefix}_prompt_tokens")
    cached = stats.get(f"{prefix}_cached_tokens")
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for value in (calls, prompt, cached)
    ):
        return None
    if calls <= 0 or prompt <= 0:
        return None
    cached = min(max(cached, 0), prompt)
    per_call = (prompt - cached) / calls
    cached_share = cached / prompt
    return {
        "source": source,
        "calls": calls,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "cached_share": round(cached_share, 4),
        "uncached_tokens_per_call": round(per_call, 1),
        "floor": WARM_CACHE_UNCACHED_TOKENS_PER_CALL,
        "warm": (
            per_call < WARM_CACHE_UNCACHED_TOKENS_PER_CALL
            and cached_share >= WARM_CACHE_MIN_CACHED_SHARE
        ),
    }


def memory_cache_warning(metrics: Mapping[str, Any]) -> str | None:
    check = memory_cache_check(metrics)
    if check is None or not check["warm"]:
        return None
    return (
        f"memory calls hit a warm provider cache: {check['source']} "
        f"{check['calls']} calls, {check['cached_share']:.1%} of input cached, "
        f"{check['uncached_tokens_per_call']:.0f} uncached tokens per call "
        f"(cold floor {check['floor']}); memory cost is understated, "
        "rerun the arm once the provider cache has expired"
    )


def _broken_reason(reason: Any) -> bool:
    return isinstance(reason, str) and reason in BROKEN_PROBE_REASONS


def broken_probe_check(metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    """Probes whose termination is broken, counted apart from the rest.

    Reads ``termination_reasons``, one entry per trace in the order the
    metrics builder used for ``field_statuses``. ``metrics.json`` keeps key
    order, so the ``field_statuses`` keys pair with the reasons; ``ids`` is
    ``None`` unless there is exactly one key per reason. Returns ``None``
    when the metrics carry no ``termination_reasons`` (written by code before
    commit 3978ea9): the count is unknown there, not zero.
    """

    reasons = metrics.get("termination_reasons")
    if not isinstance(reasons, list):
        return None
    by_reason = {reason: 0 for reason in BROKEN_PROBE_REASONS}
    for reason in reasons:
        if _broken_reason(reason):
            by_reason[reason] += 1
    ids = None
    statuses = metrics.get("field_statuses")
    if isinstance(statuses, Mapping) and len(statuses) == len(reasons):
        ids = [
            str(probe_id)
            for probe_id, reason in zip(statuses, reasons)
            if _broken_reason(reason)
        ]
    return {
        "probes_broken": sum(by_reason.values()),
        "by_reason": by_reason,
        "ids": ids,
    }


def _broken_text(count: int, by_reason: Mapping[str, int]) -> str:
    noun = "probe" if count == 1 else "probes"
    detail = ", ".join(
        f"{reason}: {by_reason[reason]}" for reason in BROKEN_PROBE_REASONS
    )
    return (
        f"{count} {noun} broken ({detail}): the arm is not comparable; "
        "rerun the broken families"
    )


def broken_probes_warning(metrics: Mapping[str, Any]) -> str | None:
    check = broken_probe_check(metrics)
    if check is None or not check["probes_broken"]:
        return None
    return _broken_text(check["probes_broken"], check["by_reason"])


def _ratio(value: float | None, base: float | None) -> float | None:
    if value is None or base in (None, 0):
        return None
    return round(value / base, 4)


def _per(cost: float, count: int) -> float | None:
    return round(cost / count, 8) if count else None


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


# Legacy fallback for bundles written before the
# ``extraction_unanswered_calls`` metric existed: arm-attributable proxy
# ledgers next to the arm bundles in the run directory, as the runner
# lays them out (``_egress_ledger_path`` names for in-process routes;
# server backends ledger under their ``<arm>_work`` directories, ReMe
# one file per shard). The shared ``provider_proxy`` ledger is never
# scanned: it is the agent leg's (out of scope) and one file for a
# whole suite, so no row in it can be attributed to one arm. The same
# layout feeds the memory hash-chain simulation (one arm may span
# several files; the simulator aggregates them in ``ts`` order). Arms
# with no attributable ledger here stay unknown (``None``) until a
# bundle carries the metric.
ARM_LEDGER_PATTERNS: dict[str, tuple[str, ...]] = {
    "mem0_oss": ("mem0_proxy/ledger.jsonl",),
    "ledgermind": ("ledgermind_core_proxy/ledger.jsonl",),
    "langmem": ("langmem_proxy/ledger.jsonl",),
    "claude_mem": ("claude-mem-*/ledger.jsonl",),
    "graphiti": ("graphiti-*/ledger.jsonl",),
    "reme": ("reme_work/shard-*/proxy-ledger-*.jsonl",),
    "hindsight": ("hindsight_work/hindsight-proxy-ledger-*.jsonl",),
    "cognee": ("cognee_work/cognee-proxy-ledger-*.jsonl",),
    "memobase": ("memobase_work/memobase-proxy-ledger-*.jsonl",),
    "letta": ("letta_work/letta-proxy-ledger-*.jsonl",),
    "honcho": ("honcho_work/honcho-proxy-ledger-*.jsonl",),
    "supermemory": ("supermemory_work/supermemory-proxy-ledger-*.jsonl",),
}


def _is_unanswered_row(row: Any) -> bool:
    """A terminal forwarded status-0 LLM row (no answer, possibly paid).

    Pending-retry rows never carry status 0 in the proxy ledger (they
    carry the absorbed 429/500/502/503/504), and route refusals are marked
    ``rejected_auth`` / ``rejected_stream``, so the predicate is exactly
    the rows the proxy marks ``upstream_unanswered`` today.
    """

    return (
        isinstance(row, Mapping)
        and row.get("kind") == "llm"
        and _is_count(row.get("upstream_status"))
        and row.get("upstream_status") == 0
        and not row.get("rejected_auth")
        and not row.get("rejected_stream")
        and not row.get("rate_limited_retry")
        and not row.get("upstream_overload_retry")
    )


def _legacy_unanswered_calls(run_dir: Path, arm: str) -> int | None:
    """Terminal status-0 count from the arm's own ledgers, or ``None``.

    ``None`` when no attributable ledger exists in the run directory
    (unknown, not clean); an empty or all-clean ledger counts as found
    and returns 0. Unreadable lines are skipped, not fatal.
    """

    patterns = ARM_LEDGER_PATTERNS.get(arm) or (f"{arm}_proxy/ledger.jsonl",)
    total = 0
    found = False
    for pattern in patterns:
        for path in sorted(run_dir.glob(pattern)):
            found = True
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if _is_unanswered_row(row):
                    total += 1
    return total if found else None


def _round8(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return round(float(value), 8)


def _agent_cache_cost(
    bundle_dir: Path | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Simulated agent price from the bundle's own calls + manifest.

    ``None`` with a reason when the bundle carries no simulation
    inputs (legacy bundles without ``calls.jsonl``/``manifest.json``);
    a malformed bundle claims nothing either way instead of raising.
    """
    if bundle_dir is None:
        return None, "no bundle directory known for this row"
    if (
        not (bundle_dir / "calls.jsonl").is_file()
        or not (bundle_dir / "manifest.json").is_file()
    ):
        return None, "no calls.jsonl/manifest.json in bundle"
    try:
        result = simulate_agent_bundle(bundle_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"agent simulation failed: {exc}"
    scored = result["calls_scored"]
    skipped = result["calls_skipped_no_usage"]
    total_calls = scored + skipped
    # Coverage gate (plan milestone 4.2): calls the provider answered
    # without usage never enter the simulation, so when they exceed
    # 5% of the arm's calls the simulated price is flagged instead of
    # being silently compared.
    coverage_warning = bool(total_calls) and skipped / total_calls > 0.05
    return (
        {
            "cost_model_version": result["cost_model_version"],
            "simulated_usd": round(result["simulated_usd"], 8),
            "no_cache_usd": round(result["no_cache_usd"], 8),
            "actual_usd": round(result["actual_usd"], 8),
            "sim_matched_tokens": round(result["sim_matched_tokens"]),
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "calls_scored": scored,
            "calls_skipped_no_usage": skipped,
            "actual_cached_tokens": result["actual_cached_tokens"],
            "assumed_params": bool(result["assumed_params"]),
            "coverage_warning": coverage_warning,
            "coverage_reason": (
                f"calls_skipped_no_usage {skipped}/{total_calls} "
                f"({skipped / total_calls:.1%}) exceeds 5% of agent calls"
                if coverage_warning
                else None
            ),
        },
        None,
    )


def _memory_ledger_rows(run_dir: Path | None, arm: str) -> list[dict[str, Any]]:
    """Rows of the arm's own memory-proxy ledgers (the same layout the
    legacy unanswered scan reads). Empty when run_dir is unknown or no
    attributable ledger exists."""
    if run_dir is None:
        return []
    patterns = ARM_LEDGER_PATTERNS.get(arm) or (f"{arm}_proxy/ledger.jsonl",)
    rows: list[dict[str, Any]] = []
    for pattern in patterns:
        for path in sorted(run_dir.glob(pattern)):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    rows.append(value)
    return rows


def _manifest_of(bundle_dir: Path | None) -> dict[str, Any] | None:
    if bundle_dir is None:
        return None
    try:
        value = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _memory_cache_cost(
    metrics: Mapping[str, Any],
    status: str,
    *,
    bundle_dir: Path | None,
    run_dir: Path | None,
) -> dict[str, Any]:
    """Simulated memory-leg price from ledger hash chains (branch b).

    An arm with no metered memory leg is trivially complete (nothing
    to simulate); a metered arm without chained ledger rows -- every
    cycle1 bundle -- is incomplete with the factual memory cost kept
    as ``actual_usd``. The judge never enters any of these numbers.
    """
    memory_cost = _round8(
        (metrics.get("costs") or {}).get("memory_cost_usd")
        if isinstance(metrics.get("costs"), Mapping)
        else None
    )
    metered = (
        status.removesuffix("_incomplete") in METERED_COST_STATUSES
        or memory_cost is not None
    )
    rows = _memory_ledger_rows(run_dir, str(metrics.get("arm") or ""))
    llm_rows = [row for row in rows if row.get("kind") == "llm"]
    if not llm_rows:
        if not metered:
            return {
                "simulated_usd": None,
                "no_cache_usd": None,
                "actual_usd": None,
                "complete": True,
                "reason": "no metered memory leg",
            }
        return {
            "simulated_usd": None,
            "no_cache_usd": None,
            "actual_usd": memory_cost,
            "complete": False,
            "reason": "no memory ledger with cache chains found",
        }
    manifest = _manifest_of(bundle_dir)
    result = simulate_memory_chains(
        rows,
        params=resolve_cache_params(manifest),
        rates=resolve_rates(manifest),
    )
    return {
        "simulated_usd": _round8(result["simulated_usd"]),
        "no_cache_usd": _round8(result["no_cache_usd"]),
        "actual_usd": _round8(result["actual_usd"]),
        "complete": bool(result["complete"]),
        "reason": result["reason"],
    }


def arm_row(
    metrics: Mapping[str, Any],
    *,
    legacy_unanswered: int | None = None,
    bundle_dir: Path | None = None,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    statuses = metrics.get("field_statuses") or {}
    # The denominator is every probe's rubric field count (``fields_total``).
    # Metrics without it fall back to the field_statuses entries, which leave
    # out the fields of empty traces; the source is recorded so that the
    # fallback is never mistaken for the real denominator.
    if _is_count(metrics.get("fields_total")):
        fields_total = metrics["fields_total"]
        fields_total_source = "metrics"
    else:
        fields_total = sum(len(item) for item in statuses.values())
        fields_total_source = "legacy_field_statuses"
    probes_total = int(metrics.get("probes_total") or 0)
    probes_passed = int(metrics.get("probes_passed") or 0)
    fields_correct = int(metrics.get("fields_correct") or 0)
    costs = metrics.get("costs") or {}
    cost = float(costs.get("cost_usd") or 0.0)
    judge_block = (
        metrics.get("judge") if isinstance(metrics.get("judge"), Mapping) else {}
    )
    judge_cost = float(
        costs.get("cost_judge_usd")
        if costs.get("cost_judge_usd") is not None
        else (judge_block.get("cost_usd") or 0.0)
    )
    if costs.get("cost_agent_usd") is not None:
        agent_cost = float(costs["cost_agent_usd"])
    elif costs.get("agent_and_judge_cost_usd") is not None:
        agent_cost = float(costs["agent_and_judge_cost_usd"]) - judge_cost
    else:
        agent_cost = cost - judge_cost - float(costs.get("memory_cost_usd") or 0.0)
    agent_cost = round(max(0.0, agent_cost), 8)
    status = str(costs.get("memory_cost_status") or "")
    memory_extraction = metrics.get("memory_extraction") or {}
    if status in METERED_COST_STATUSES and not memory_extraction.get(
        "metering_complete", False
    ):
        status = f"{status}_incomplete"
    # Terminal forwarded status-0 memory-proxy calls: the metric key
    # when the bundle carries a valid count, else the caller's legacy
    # ledger scan, else unknown (None, flag untouched). A bad-typed key
    # is ignored, never trusted and never fatal.
    unanswered_raw = (
        memory_extraction.get("extraction_unanswered_calls")
        if isinstance(memory_extraction, Mapping)
        else None
    )
    if _is_count(unanswered_raw):
        unanswered_proxy_calls: int | None = unanswered_raw
    elif _is_count(legacy_unanswered):
        unanswered_proxy_calls = legacy_unanswered
    else:
        unanswered_proxy_calls = None
    if unanswered_proxy_calls and status and not status.endswith("_incomplete"):
        status = f"{status}_incomplete"
    row = {
        "arm": metrics.get("arm"),
        "probes_total": probes_total,
        "probes_passed": probes_passed,
        "probe_accuracy": round(probes_passed / probes_total, 4)
        if probes_total
        else None,
        "fields_total": fields_total,
        "fields_total_source": fields_total_source,
        "fields_correct": fields_correct,
        "field_accuracy": round(fields_correct / fields_total, 4)
        if fields_total
        else None,
        "cost_usd": round(cost, 8),
        "cost_agent_usd": agent_cost,
        "cost_judge_usd": round(judge_cost, 8),
        "memory_cost_usd": costs.get("memory_cost_usd"),
        "memory_cost_status": status,
        "cost_complete": status in COMPLETE_COST_STATUSES,
        "unanswered_proxy_calls": unanswered_proxy_calls,
        # ROI: agent spend only — judge (and metered memory) excluded.
        "cost_per_passed_probe_usd": _per(agent_cost, probes_passed),
        "cost_per_correct_field_usd": _per(agent_cost, fields_correct),
        "memory_injection_tokens": metrics.get("memory_injection_tokens"),
        "agent_tokens": (metrics.get("tokens") or {}).get("agent"),
        "provider_calls": metrics.get("provider_calls"),
    }
    cache = memory_cache_check(metrics)
    row["memory_cache"] = cache
    row["memory_cache_warm"] = bool(cache and cache["warm"])
    broken = broken_probe_check(metrics)
    row["probes_broken"] = None if broken is None else broken["probes_broken"]
    row["probes_broken_by_reason"] = None if broken is None else broken["by_reason"]
    row["probes_broken_ids"] = None if broken is None else broken["ids"]
    # A None count (legacy metrics) is unknown and does not block comparison.
    row["comparable"] = bool(
        row["cost_complete"]
        and not row["memory_cache_warm"]
        and not row["probes_broken"]
    )
    judge = metrics.get("judge")
    if isinstance(judge, Mapping):
        row["judge_upgraded_fields"] = judge.get("upgraded")
        row["judge_cost_usd"] = judge.get("cost_usd")
    # Cache-independent comparative price (summary v4): simulated
    # agent leg (empty cache per run x arm x leg x model), simulated
    # memory leg from ledger hash chains, and JEV's input-only
    # reported cost as its own factual line -- JEV runs outside the
    # gateway with no cache to simulate. The judge's cost enters none
    # of these sums, ever; the runner's budget guard keeps settling
    # the factual provider bill (judge included) independently.
    agent_block, agent_reason = _agent_cache_cost(bundle_dir)
    row["agent_cache_cost"] = agent_block
    row["agent_cache_cost_reason"] = agent_reason
    memory_block = _memory_cache_cost(
        metrics, status, bundle_dir=bundle_dir, run_dir=run_dir
    )
    row["memory_cache_cost"] = memory_block
    jev_reported = _round8(
        memory_extraction.get("jev_cost_usd")
        if isinstance(memory_extraction, Mapping)
        else None
    )
    row["jev_reported_usd"] = jev_reported
    if agent_block is None:
        row["total_simulated_usd"] = None
        row["total_simulated_reason"] = f"agent simulation unavailable: {agent_reason}"
    elif not memory_block["complete"]:
        row["total_simulated_usd"] = None
        row["total_simulated_reason"] = (
            f"memory cache cost incomplete: {memory_block['reason']}"
        )
    else:
        row["total_simulated_usd"] = round(
            agent_block["simulated_usd"]
            + (memory_block["simulated_usd"] or 0.0)
            + (jev_reported or 0.0),
            8,
        )
        row["total_simulated_reason"] = None
    return row


def summarize_run(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    rows = []
    for metrics_path in sorted(root.glob("*/metrics.json")):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        extraction = metrics.get("memory_extraction")
        raw_unanswered = (
            extraction.get("extraction_unanswered_calls")
            if isinstance(extraction, Mapping)
            else None
        )
        legacy_unanswered = None
        if not _is_count(raw_unanswered):
            legacy_unanswered = _legacy_unanswered_calls(
                root, str(metrics.get("arm") or metrics_path.parent.name)
            )
        rows.append(
            arm_row(
                metrics,
                legacy_unanswered=legacy_unanswered,
                bundle_dir=metrics_path.parent,
                run_dir=root,
            )
        )
    if not rows:
        raise FileNotFoundError(f"{root}: no <arm>/metrics.json")
    reference = next((row for row in rows if row["arm"] == REFERENCE_ARM), None)
    for row in rows:
        if reference is None:
            continue
        row["vs_raw_history"] = {
            "field_accuracy_delta": (
                None
                if row["field_accuracy"] is None or reference["field_accuracy"] is None
                else round(row["field_accuracy"] - reference["field_accuracy"], 4)
            ),
            "probes_passed_delta": row["probes_passed"] - reference["probes_passed"],
            "cost_ratio": _ratio(row["cost_agent_usd"], reference["cost_agent_usd"]),
            "simulated_cost_ratio": _ratio(
                row.get("total_simulated_usd"), reference.get("total_simulated_usd")
            ),
            # Each side must be comparable on its own: cost complete, cache not
            # warm, no broken probe (see arm_row).
            "comparable": bool(row["comparable"] and reference["comparable"]),
        }
    return {
        "summary_version": SUMMARY_VERSION,
        "run": root.name,
        "reference_arm": REFERENCE_ARM if reference is not None else None,
        "arms": rows,
    }


def _fmt(value: Any, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def render_table(summary: Mapping[str, Any]) -> str:
    header = (
        f"{'arm':<14}{'probes':>9}{'fields':>9}{'cost $':>11}{'sim $':>11}"
        f"{'$/probe':>11}{'$/field':>11}{'vs raw $':>10}"
    )
    arms = summary["arms"]
    lines = [header]
    for row in arms:
        versus = row.get("vs_raw_history") or {}
        ratio = _fmt(versus.get("cost_ratio"), ".2f")
        if versus and not versus.get("comparable"):
            ratio += "*"
        cost_text = _fmt(row["cost_usd"], ".4f")
        if row.get("memory_cache_warm"):
            cost_text += "w"
        # Probe markers: b = broken probes counted, ? = count unknown (legacy).
        probes_text = f"{row['probes_passed']:>4}/{row['probes_total']}"
        broken = row.get("probes_broken")
        if broken:
            probes_text += "b"
        elif broken is None:
            probes_text += "?"
        # Field marker: l = denominator counted from field_statuses (legacy).
        fields_text = f"{row['fields_correct']:>4}/{row['fields_total']}"
        if row.get("fields_total_source") == "legacy_field_statuses":
            fields_text += "l"
        agent_block = row.get("agent_cache_cost")
        sim_text = (
            _fmt(agent_block.get("simulated_usd"), ".4f")
            if isinstance(agent_block, Mapping)
            else "-"
        )
        lines.append(
            f"{row['arm']:<14}"
            f"{probes_text:<9}"
            f"{fields_text:<9}"
            f"{cost_text:>11}"
            f"{sim_text:>11}"
            f"{_fmt(row['cost_per_passed_probe_usd'], '.4f'):>11}"
            f"{_fmt(row['cost_per_correct_field_usd'], '.4f'):>11}"
            f"{ratio:>10}"
        )
    starred = any(
        (row.get("vs_raw_history") or {}).get("comparable") is False for row in arms
    )
    # A star means a broken arm or reference, an incompletely priced cost, or
    # a warm cache on either side; the legend names the causes in the table.
    causes = []
    if any(row.get("probes_broken") for row in arms):
        causes.append("a broken arm or reference (broken probes)")
    if any(not row["cost_complete"] for row in arms):
        causes.append("memory cost not fully priced (a lower bound)")
    if any(row.get("unanswered_proxy_calls") for row in arms):
        causes.append(
            "unanswered memory-proxy calls (sent, no answer, cost unrecorded)"
        )
    if any(row.get("memory_cache_warm") for row in arms):
        causes.append("a warm provider cache on memory calls")
    if starred and causes:
        lines.append(
            "* not comparable with raw_history, because of: " + "; ".join(causes)
        )
    elif any(not row["cost_complete"] for row in arms):
        lines.append("memory cost not fully priced for some arm; cost is a lower bound")
    if any(row.get("memory_cache_warm") for row in arms):
        lines.append(
            "w memory calls hit a warm provider cache from an earlier run; "
            "memory cost is understated, rerun once the cache has expired"
        )
    for row in arms:
        if row.get("probes_broken"):
            lines.append(
                f"b {row['arm']}: "
                + _broken_text(row["probes_broken"], row["probes_broken_by_reason"])
            )
    if any(row.get("fields_total_source") == "legacy_field_statuses" for row in arms):
        lines.append(
            "l fields counted from field_statuses (metrics without fields_total): "
            "the fields of empty traces, if any, are missing from the denominator"
        )
    if any(row.get("probes_broken") is None for row in arms):
        lines.append(
            "? broken probes unknown: metrics written by code before commit 3978ea9 "
            "(2026-12-08) have no termination_reasons; not counted as broken"
        )
    missing_sim = [
        str(row.get("arm")) for row in arms if row.get("agent_cache_cost") is None
    ]
    if missing_sim:
        lines.append(
            "sim $ unavailable for "
            + ", ".join(missing_sim)
            + " (no calls.jsonl/manifest.json in bundle)"
        )
    return "\n".join(lines)
