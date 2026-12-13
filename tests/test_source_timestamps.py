"""Real recorded message times reach every arm (not the run's wall clock)."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import run_session_baselines as runner

from harness import session_action_baselines as sab
from harness.codex_transcript import (
    REAL_TIME_STEP,
    first_segment_timestamp,
    render_codex_rollout,
)

REAL = ROOT / "data" / "memory-lifecycle-2026-11-22"
CONFIG = ROOT / "configs" / "scenarios" / "mini.json"


def _epoch(stamp: str) -> float:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def _real_jobs(tmp_path: Path) -> list[dict]:
    config = runner.load_config(CONFIG)
    config.update(
        corpus=str(REAL / "corpus.json"),
        sessions=str(REAL / "sessions.json"),
        rubric=str(REAL / "rubric.json"),
        out_dir=str(tmp_path),
        scenarios=None,
    )
    jobs, _, _ = runner.build_jobs(config)
    return jobs


def test_jobs_carry_the_corpus_source_time_of_every_message(tmp_path: Path) -> None:
    corpus = json.loads((REAL / "corpus.json").read_text(encoding="utf-8"))
    sessions = json.loads((REAL / "sessions.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in sessions["scenarios"]}
    jobs = _real_jobs(tmp_path)
    for job in jobs:
        meta = by_id[job["scenario_id"]]["meta"]
        assert job["messages"], job["probe_id"]
        for index, message in enumerate(job["messages"]):
            if job["timestamp_clock"] == "logical":
                # Implausible recorded times (storage dump steps) are
                # dropped for the whole family; see the logical-clock
                # tests below for the exact classification.
                assert "timestamp" not in message
                continue
            source = corpus["sources"][str(meta[index]["source_key"])]
            assert message["timestamp"] == float(source["timestamp"])
    # The history spans weeks of real work, not seconds of a benchmark run.
    timed = [
        m["timestamp"] for job in jobs for m in job["messages"] if "timestamp" in m
    ]
    assert max(timed) - min(timed) > 7 * 24 * 3600


def test_message_without_source_time_is_left_alone() -> None:
    scenario = {"meta": [{"source_key": "1"}, {"source_key": "2"}]}
    sources = {"1": {"timestamp": 100.5}, "2": {"role": "user"}}
    out = sab.attach_source_timestamps(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
        scenario,
        sources,
    )
    assert out[0]["timestamp"] == 100.5
    assert "timestamp" not in out[1]


def test_iso_string_source_timestamps_are_parsed_to_epoch() -> None:
    # Mini-corpus style: every source timestamp is an ISO string, not epoch.
    scenario = {"meta": [{"source_key": str(i)} for i in range(1, 7)]}
    sources = {
        "1": {"timestamp": "2026-11-22T10:01:00Z"},
        "2": {"timestamp": "2026-11-22T10:02:00Z"},
        # Naive ISO is treated as UTC, offsets are honoured.
        "3": {"timestamp": "2026-11-22T10:03:00"},
        "4": {"timestamp": "2026-11-22T12:04:00+02:00"},
        # Unparsable / non-numeric, non-string values keep the old fallback:
        # the message is returned unchanged, nothing is invented.
        "5": {"timestamp": "not-a-timestamp"},
        "6": {"timestamp": True},
    }
    out = sab.attach_source_timestamps(
        [{"role": "user", "content": str(i)} for i in range(6)],
        scenario,
        sources,
    )
    assert out[0]["timestamp"] == _epoch("2026-11-22T10:01:00Z")
    assert out[1]["timestamp"] == _epoch("2026-11-22T10:02:00Z")
    assert out[2]["timestamp"] == _epoch("2026-11-22T10:03:00Z")
    assert out[3]["timestamp"] == _epoch("2026-11-22T10:04:00Z")
    assert [m["timestamp"] for m in out[:4]] == sorted(m["timestamp"] for m in out[:4])
    assert "timestamp" not in out[4]
    assert "timestamp" not in out[5]


def test_iso_string_timestamps_keep_renderer_monotonic() -> None:
    scenario = {"meta": [{"source_key": "1"}, {"source_key": "2"}, {"source_key": "3"}]}
    sources = {
        "1": {"timestamp": "2026-11-22T10:01:00Z"},
        "2": {"timestamp": "2026-11-22T10:02:00Z"},
        "3": {"timestamp": "2026-11-22T10:03:00Z"},
    }
    messages = sab.attach_source_timestamps(
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ],
        scenario,
        sources,
    )
    rendered = render_codex_rollout(messages, turn_id="t", session_id="s", base_ts=9e9)
    stamps = [_epoch(row["timestamp"]) for row in rendered.records]
    assert rendered.real_time is True
    assert stamps == sorted(stamps)
    assert abs(stamps[0] - _epoch("2026-11-22T10:01:00Z")) < 1e-6
    assert all(s < _epoch("2026-11-22T10:04:00Z") for s in stamps)


def test_raw_history_shows_time_and_fts5_shows_but_does_not_index_it() -> None:
    messages = [
        {"role": "user", "content": "deploy the pipeline", "timestamp": 1782176775.4},
        {
            "role": "assistant",
            "content": "pipeline deployed",
            "timestamp": 1782176800.0,
        },
    ]
    raw = sab.RawHistoryBackend(messages, context_budget_tokens=10_000).recall("x")
    payload = json.loads(raw.text)["raw_history"]
    # Fractional source times keep their microseconds (1782176775.4).
    assert payload[0]["time"] == "2026-06-23T01:06:15.400000Z"
    assert payload[1]["time"] == "2026-06-23T01:06:40Z"
    assert "timestamp" not in payload[0]

    backend = sab.FTS5Backend(messages, top_k=8, budget=4096)
    try:
        hit = backend.recall("pipeline")
        assert "[#0 2026-06-23T01:06:15.400000Z]" in hit.text
        # Date tokens are not searchable: the time column is UNINDEXED.
        assert backend.recall("2026").item_count == 0
    finally:
        backend.close()


def test_iso_utc_keeps_microsecond_differences_within_one_second() -> None:
    early = sab.iso_utc(1700000000.123456)
    late = sab.iso_utc(1700000000.654321)
    assert early != late
    assert early.endswith(".123456Z")
    assert late.endswith(".654321Z")
    assert early < late
    # Integral source times render exactly as before (no fraction).
    assert "." not in sab.iso_utc(1700000000.0)
    assert sab.iso_utc(1700000000) == sab.iso_utc(1700000000.0)

    scenario = {"meta": [{"source_key": "1"}, {"source_key": "2"}]}
    sources = {
        "1": {"timestamp": 1700000000.123456},
        "2": {"timestamp": 1700000000.654321},
    }
    messages = sab.attach_source_timestamps(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
        scenario,
        sources,
    )
    assert messages[0]["timestamp"] == 1700000000.123456
    assert messages[1]["timestamp"] == 1700000000.654321
    projected = [sab.project_event(m)["time"] for m in messages]
    assert projected[0].endswith(".123456Z")
    assert projected[1].endswith(".654321Z")
    assert projected == sorted(projected)


def test_renderer_stamps_rows_at_real_message_times_monotonically() -> None:
    messages = [
        {"role": "user", "content": "start", "timestamp": 1000.0},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "run", "arguments": "{}"}}
            ],
            "timestamp": 1060.0,
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok", "timestamp": 1061.0},
        # Out-of-order source time is clamped forward, never backwards.
        {"role": "assistant", "content": "done", "timestamp": 1050.0},
    ]
    rendered = render_codex_rollout(messages, turn_id="t", session_id="s", base_ts=9e9)
    stamps = [_epoch(row["timestamp"]) for row in rendered.records]
    assert rendered.real_time is True
    assert abs(stamps[0] - 1000.0) < 1e-6  # session starts at the first message
    assert stamps == sorted(stamps)
    assert len(set(stamps)) == len(stamps)
    assert any(abs(s - 1060.0) < 1e-6 for s in stamps)
    assert all(s < 1062.0 for s in stamps)  # base_ts (run clock) is ignored
    assert abs(rendered.last_ts - stamps[-1]) < 1e-6

    floored = render_codex_rollout(
        messages, turn_id="t", session_id="s", floor_ts=5000.0
    )
    assert _epoch(floored.records[0]["timestamp"]) >= 5000.0 + REAL_TIME_STEP - 1e-6


def test_renderer_without_times_keeps_logical_ticks() -> None:
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
    ]
    rendered = render_codex_rollout(messages, turn_id="t", session_id="s", base_ts=10.0)
    assert rendered.real_time is False
    stamps = [_epoch(row["timestamp"]) for row in rendered.records]
    assert stamps == [10.0 + i for i in range(len(stamps))]


def test_first_segment_timestamp_reads_records_and_bare_lists() -> None:
    assert first_segment_timestamp([]) is None
    assert first_segment_timestamp([[{"role": "user"}]]) is None
    assert (
        first_segment_timestamp(
            [{"messages": [{"role": "user", "timestamp": 7.0}]}, [{"timestamp": 3.0}]]
        )
        == 7.0
    )


# -- Logical clocks for implausible recorded times -----------------------------
#
# Rule: over adjacent pairs where both ends parsed, a pair is fast when
# the step is strictly below 10 ms (exactly 10 ms is not fast, negative
# steps are fast). A family goes logical when fast pairs are strictly
# more than half of the judged pairs (at least one pair must exist).


def _stamps(steps: list[float], start: float = 1000.0) -> list[float]:
    out = [start]
    for step in steps:
        out.append(out[-1] + step)
    return out


def test_logical_clock_threshold_boundaries() -> None:
    recorded = _stamps([0.001] * 49 + [5.0] * 51)
    stats = sab.recorded_time_stats(recorded)
    assert stats["pairs"] == 100
    assert stats["fast_pairs"] == 49
    assert stats["fast_fraction"] == 0.49
    assert sab.family_uses_logical_clock(recorded) is False

    logical = _stamps([0.001] * 51 + [5.0] * 49)
    assert sab.recorded_time_stats(logical)["fast_fraction"] == 0.51
    assert sab.family_uses_logical_clock(logical) is True

    # Exactly half is not enough (strictly greater than 0.5 required).
    half = _stamps([0.001, 5.0])
    assert sab.recorded_time_stats(half)["fast_fraction"] == 0.5
    assert sab.family_uses_logical_clock(half) is False


def test_logical_clock_exactly_ten_ms_is_not_fast() -> None:
    exact = _stamps([0.010] * 10)
    stats = sab.recorded_time_stats(exact)
    assert stats["fast_pairs"] == 0
    assert stats["fast_fraction"] == 0.0
    assert sab.family_uses_logical_clock(exact) is False

    # The strict "<" is pinned from both sides in one sequence.
    mixed = _stamps([0.0099, 0.0100, 0.0101])
    mixed_stats = sab.recorded_time_stats(mixed)
    assert mixed_stats["pairs"] == 3
    assert mixed_stats["fast_pairs"] == 1
    assert sab.family_uses_logical_clock(mixed) is False


def test_logical_clock_single_pair_decides() -> None:
    assert sab.family_uses_logical_clock(_stamps([0.001])) is True
    assert sab.family_uses_logical_clock(_stamps([5.0])) is False


def test_logical_clock_no_judged_pairs_never_triggers() -> None:
    for stamps in (
        [],
        [1000.0],
        [None, None],
        [None, 1000.0, None],
        [True, False],
        ["not-a-time", None],
        [True, 1000.0],
    ):
        stats = sab.recorded_time_stats(stamps)
        assert stats["pairs"] == 0
        assert stats["fast_pairs"] == 0
        assert stats["median_step_s"] is None
        assert sab.family_uses_logical_clock(stamps) is False
    # scenario_timestamps normalises the same garbage to None in place.
    scenario = {
        "meta": [
            {"source_key": "1"},
            {"source_key": "2"},
            {"source_key": "3"},
            {"source_key": "4"},
        ]
    }
    sources = {
        "1": {"timestamp": True},
        "2": {"timestamp": "not-a-time"},
        "3": {"timestamp": 1000.0},
        "4": {},
    }
    assert sab.scenario_timestamps(scenario, sources) == [None, None, 1000.0, None]
    assert (
        sab.family_uses_logical_clock(sab.scenario_timestamps(scenario, sources))
        is False
    )


def test_logical_clock_pairs_need_both_ends_and_negative_steps_are_fast() -> None:
    # Pairs touching a None end are excluded from numerator and
    # denominator: only the last pair is judged, and it is fast.
    stamps = [1000.0, None, 1000.001, 1000.002]
    stats = sab.recorded_time_stats(stamps)
    assert stats["pairs"] == 1
    assert stats["fast_pairs"] == 1
    assert sab.family_uses_logical_clock(stamps) is True

    negative = [1000.0, 1000.0 - 0.000001]
    neg_stats = sab.recorded_time_stats(negative)
    assert neg_stats["fast_pairs"] == 1
    assert neg_stats["median_step_s"] < 0
    assert sab.family_uses_logical_clock(negative) is True


def test_logical_clock_e1_like_head_and_real_families() -> None:
    # E1 shape: an 87-message head of ~1 microsecond steps, then a
    # realistic tail. The family as a whole still goes logical.
    e1_like = _stamps([9.5367431640625e-07] * 86 + [19.15] + [5.0] * 49)
    assert len(e1_like) == 137
    e1_stats = sab.recorded_time_stats(e1_like)
    assert e1_stats["pairs"] == 136
    assert e1_stats["fast_pairs"] == 86
    assert sab.family_uses_logical_clock(e1_like) is True

    # A real conversation: median ~7 s, a few fast tool bursts.
    real = _stamps([0.001] * 3 + [7.0] * 97)
    real_stats = sab.recorded_time_stats(real)
    assert real_stats["fast_pairs"] == 3
    assert real_stats["median_step_s"] == 7.0
    assert sab.family_uses_logical_clock(real) is False

    # R1 profile: 12% fast pairs stays recorded.
    r1_like = _stamps([0.001] * 12 + [2.4] * 88)
    assert sab.recorded_time_stats(r1_like)["fast_fraction"] == 0.12
    assert sab.family_uses_logical_clock(r1_like) is False


def test_attach_drop_timestamps_removes_even_preexisting() -> None:
    scenario = {"meta": [{"source_key": "1"}, {"source_key": "2"}]}
    sources = {"1": {"timestamp": 1000.0}, "2": {"timestamp": 1000.001}}
    messages = [
        {"role": "user", "content": "a", "timestamp": 42.0},
        {"role": "assistant", "content": "b"},
    ]
    dropped = sab.attach_source_timestamps(
        messages, scenario, sources, drop_timestamps=True
    )
    assert all("timestamp" not in message for message in dropped)
    # The caller's dicts are not mutated.
    assert messages[0]["timestamp"] == 42.0
    # Default behaviour is unchanged.
    kept = sab.attach_source_timestamps(messages, scenario, sources)
    assert kept[0]["timestamp"] == 1000.0
    assert kept[1]["timestamp"] == 1000.001


# messages, pairs, fast_pairs per family on the real corpus (plan table).
EXPECTED_FAMILY_STATS = {
    "I1": (133, 132, 132),
    "I2": (298, 297, 9),
    "I3": (488, 487, 12),
    "K1": (281, 280, 8),
    "K2": (163, 162, 162),
    "K3": (488, 487, 12),
    "E1": (137, 136, 110),
    "E2": (126, 125, 125),
    "E3": (488, 487, 12),
    "R1": (155, 154, 18),
    "R2": (163, 162, 162),
    "R3": (467, 466, 31),
}
LOGICAL_FAMILIES = {"E1", "E2", "I1", "K2", "R2"}


def test_real_corpus_logical_families_carry_no_timestamps(tmp_path: Path) -> None:
    jobs = _real_jobs(tmp_path)
    by_family: dict[str, list[dict]] = {}
    for job in jobs:
        by_family.setdefault(job["scenario_id"], []).append(job)
    assert set(by_family) == set(EXPECTED_FAMILY_STATS)

    for scenario_id, family_jobs in by_family.items():
        messages, pairs, fast_pairs = EXPECTED_FAMILY_STATS[scenario_id]
        stats = family_jobs[0]["timestamp_clock_stats"]
        assert stats["messages"] == messages
        assert stats["pairs"] == pairs
        assert stats["fast_pairs"] == fast_pairs
        # Both probes of a family share one clock decision.
        assert {job["timestamp_clock"] for job in family_jobs} == {
            "logical" if scenario_id in LOGICAL_FAMILIES else "recorded"
        }
        for job in family_jobs:
            if scenario_id in LOGICAL_FAMILIES:
                assert all("timestamp" not in m for m in job["messages"])
            else:
                assert all("timestamp" in m for m in job["messages"])

    logical = {
        job["scenario_id"] for job in jobs if job["timestamp_clock"] == "logical"
    }
    assert logical == LOGICAL_FAMILIES

    # Prefix continuity survives the strip: the family planner accepts
    # both probes of every family as one cumulative conversation.
    families = runner._scenario_families(jobs, part2_full_round=False)
    assert len(families) == 12


def test_stripped_messages_use_each_arms_no_time_fallback() -> None:
    from harness import graphiti_backend as gb
    from harness.memobase_backend import chat_blob_messages

    scenario = {"meta": [{"source_key": str(i)} for i in range(1, 4)]}
    sources = {
        "1": {"timestamp": 1000.0},
        "2": {"timestamp": 1000.000001},
        "3": {"timestamp": 1000.000002},
    }
    stripped = sab.attach_source_timestamps(
        [
            {"role": "user", "content": "deploy the unique_zebra pipeline"},
            {"role": "assistant", "content": "pipeline deployed"},
            {"role": "user", "content": "verify the unique_zebra pipeline"},
        ],
        scenario,
        sources,
        drop_timestamps=True,
    )
    assert all("timestamp" not in message for message in stripped)

    # Codex transcript renderers: no real time, 1.0 s logical steps.
    rendered = render_codex_rollout(stripped, turn_id="t", session_id="s", base_ts=10.0)
    assert rendered.real_time is False
    stamps = [_epoch(row["timestamp"]) for row in rendered.records]
    assert stamps == [10.0 + i for i in range(len(stamps))]

    # Graphiti: logical reference times, +60 s per segment ordinal.
    episodes = [
        gb.render_episode(
            {"round_id": f"E-r{ordinal}", "ordinal": ordinal, "messages": stripped}
        )
        for ordinal in (1, 2, 3)
    ]
    assert all(ep is not None for ep in episodes)
    assert [ep.reference_time_source for ep in episodes if ep] == ["logical"] * 3
    times = [ep.reference_time.timestamp() for ep in episodes if ep]
    assert times == [gb._LOGICAL_EPOCH + 60.0 * ordinal for ordinal in (1, 2, 3)]

    # Raw history projection carries no time field.
    assert all("time" not in sab.project_event(m) for m in stripped)

    # FTS5 recall renders [#seq] without a time.
    backend = sab.FTS5Backend(stripped, top_k=8, budget=4096)
    try:
        hit = backend.recall("unique_zebra")
        assert "[#0]:" in hit.text
        assert "2026-" not in hit.text
    finally:
        backend.close()

    # Memobase passes no created_at and counts every message missing.
    _rows, counts = chat_blob_messages(stripped)
    assert counts.timestamps_passed == 0
    assert counts.timestamps_missing == len(_rows) == 3


def test_manifest_timestamp_clock_block_only_when_supplied() -> None:
    block = {
        "rule": "family_uses_logical_clock",
        "fast_pair_threshold_s": 0.01,
        "fast_pair_fraction_gt": 0.5,
        "logical_clock_families": ["K2", "E1"],
        "families": {
            "K2": {
                "messages": 163,
                "pairs": 162,
                "fast_pairs": 162,
                "fast_fraction": 1.0,
                "median_step_s": 9.5367431640625e-07,
                "clock": "logical",
            },
            "E1": {
                "messages": 137,
                "pairs": 136,
                "fast_pairs": 110,
                "fast_fraction": 0.8088,
                "median_step_s": 9.5367431640625e-07,
                "clock": "logical",
            },
        },
    }

    def manifest_for(config: dict) -> dict:
        return sab.build_manifest(
            config=config,
            tasks={},
            rubrics={},
            prompts={},
            catalogs={},
            source_hashes={},
            derived=False,
        )

    with_block = manifest_for(
        {"arms": [], "mode": "offline", "_timestamp_clock": block}
    )
    emitted = with_block["timestamp_clock"]
    # The emitted list is sorted regardless of the supplied order.
    assert emitted["logical_clock_families"] == ["E1", "K2"]
    assert emitted["families"]["E1"]["fast_fraction"] == 0.8088
    assert emitted["families"]["K2"]["clock"] == "logical"
    assert emitted["rule"] == "family_uses_logical_clock"
    assert emitted["fast_pair_threshold_s"] == 0.01
    assert emitted["fast_pair_fraction_gt"] == 0.5

    without_block = manifest_for({"arms": [], "mode": "offline"})
    assert "timestamp_clock" not in without_block

    # A present-but-empty mapping still emits the block (the runner
    # always supplies the key on v7 runs).
    empty_block = manifest_for({"arms": [], "mode": "offline", "_timestamp_clock": {}})
    assert empty_block["timestamp_clock"] == {}
