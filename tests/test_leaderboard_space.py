"""Space gates: raw data hashes, static text gates, independent grid cross-check."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "spaces" / "leaderboard"
DATA = SPACE / "data"
ASSETS = SPACE / "assets"

EXPECTED_SHA256 = {
    "leaderboard.json": "860c5c197931de024220a90b6b204ddf10f224e3dca1e57ed79346a61facd729",
    "leaderboard.csv": "4ed5b84c6c6bf9b352225690bf8747da1622929491b9e1d84c285bb4935fc045",
    "field-outcomes.json": "a28962644fe8d4cbf62351638ae9b6c52647c46d10105a02b975f1aa76421b2d",
    "cost-simulated.json": "102c48ca4e310d7b71bce4cf526a0ec78d0632c85b23d34feb1fba257b5f1171",
}
F = 110
LAMBDA_AXIS = (1, 2, 5, 10, 20)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- static gates


def test_raw_data_files_are_byte_identical():
    for name, expected in EXPECTED_SHA256.items():
        assert _sha256(DATA / name) == expected, name


def test_git_diff_check_clean():
    if not shutil.which("git"):
        pytest.skip("git unavailable")
    result = subprocess.run(
        ["git", "diff", "--check"], cwd=str(ROOT), capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _space_texts():
    paths = [
        SPACE / "index.html",
        SPACE / "README.md",
        ASSETS / "app.js",
        ASSETS / "model.js",
        ASSETS / "style.css",
    ]
    return {
        p.relative_to(SPACE).as_posix(): p.read_text(encoding="utf-8") for p in paths
    }


def test_no_banned_review_wording_or_cyrillic_or_booked_numbers():
    import re

    texts = _space_texts()
    for name, text in texts.items():
        assert not re.search(
            r"manually|manual verification|manual-review|manual review|manual independent|вручную",
            text,
            re.I,
        ), name
        assert not re.search(r"[А-Яа-яЁё]", text), name
        assert not re.search(r"0\.1236|0\.001124", text), name
        assert not re.search(r'"booked"', text), name


def test_no_upper_bound_or_not_metered_lexicon_in_space_files():
    texts = _space_texts()
    banned = (
        "upper bound",
        "upper-bound",
        "upperbound",
        "build not metered",
        "not metered",
        "not free memory",
    )
    for name, text in texts.items():
        lowered = text.lower()
        for phrase in banned:
            assert phrase not in lowered, f"{name}: {phrase}"


def test_required_space_texts_and_structure():
    import re

    html = (SPACE / "index.html").read_text(encoding="utf-8")
    readme = (SPACE / "README.md").read_text(encoding="utf-8")
    app = (ASSETS / "app.js").read_text(encoding="utf-8")
    model = (ASSETS / "model.js").read_text(encoding="utf-8")
    combined = "\n".join([html, readme, app, model])
    required = [
        "cost-simulated.json",
        "MemROI Index",
        "memory histogram",
        "Accuracy",
        "Build cost",
        "Agent cost",
        "normalised",
        "equal weights",
        "local build",
        "local build (no API charge)",
        "opencode/deepseek-v4.1-flash",
        "658 judged field rows",
        "language model",
        "not by a human",
        "comparable",
        "reproducible",
        "first run",
        "Cost per use",
        "ceil",
        "empty cache",
        "tools/cost_snapshot.py",
        "Unknown mean",
        "summary v4",
        "derived snapshot",
        "human judge audit",
        "simulated empty-cache prices",
    ]
    for token in required:
        assert token.lower() in combined.lower(), token
    # §01 vertical histogram / whisker / table tokens (all texts are English)
    for token in [
        "vertical",
        "column",
        "whisker",
        "5-repeat",
        "min–max",
        "not a confidence interval",
        "index-col",
        "index-whisker",
        "index-table",
        "index-table-body",
    ]:
        assert token.lower() in combined.lower(), token
    assert "column height = I" in html
    assert "descriptive range, not a confidence interval" in html.lower()
    assert "linear rather than clamped" in html
    assert "Per-repeat values can fall outside the range of the arm means" in html
    assert "mean(I_r) = I" in html
    # No old pattern/segment vocabulary or CSS pattern primitives in §01
    for name, text in _space_texts().items():
        lowered = text.lower()
        for banned in (
            "repeating-linear-gradient",
            "radial-gradient",
            "index-seg-",
            "index-seg-b",
            "index-seg-g",
            "index-track",
            "swatch-b",
            "swatch-g",
            "--index-pat",
            "(stripes)",
            "(dots)",
            "a/3 + b/3 + g/3",
            "bar segments show",
        ):
            assert banned not in lowered, f"{name}: {banned}"
        assert not re.search(r"\bstripes\b|\bdots\b", lowered), name
    # Layer structure and anchors
    for anchor in [
        'id="memroi-index"',
        'id="verdict"',
        'id="why"',
        'id="robustness"',
        'id="method"',
        'id="data"',
        'id="index-title"',
        'id="index-intro"',
        'id="index-chart"',
        'id="index-legend"',
        'id="index-ranges"',
        'id="index-references"',
        'id="index-table"',
        'id="index-table-body"',
        'id="index-caption"',
    ]:
        assert anchor in html, anchor
    for href in [
        'href="#memroi-index"',
        'href="#verdict"',
        'href="#why"',
        'href="#robustness"',
        'href="#method"',
        'href="#data"',
    ]:
        assert href in html, href
    for heading in [
        '<span class="sec-no">01</span>MemROI Index — memory histogram',
        '<span class="sec-no">02</span>Verdict',
        '<span class="sec-no">03</span>Why',
        '<span class="sec-no">04</span>Robustness',
        '<span class="sec-no">05</span>Method',
        '<span class="sec-no">06</span>Data',
    ]:
        assert heading in html, heading
    import re as _re

    nav_match = _re.search(r'<nav class="masthead-nav"[^>]*>(.*?)</nav>', html, _re.S)
    assert nav_match, "masthead nav missing"
    nav = nav_match.group(1)
    nav_order = [
        'href="#memroi-index"',
        'href="#verdict"',
        'href="#why"',
        'href="#robustness"',
        'href="#method"',
        'href="#data"',
    ]
    positions = [nav.index(item) for item in nav_order]
    assert positions == sorted(positions), "nav order"
    for label in [
        ">Index<",
        ">Verdict<",
        ">Why<",
        ">Robustness<",
        ">Method<",
        ">Data<",
    ]:
        assert label in nav, label
    # §01 rows inherit per-arm colours from ARM_META (armMetaOf fallback for rows without hue/lightL)
    assert (
        'if (x.hue == null && x.lightL == null && typeof x.arm === "string") return meta(x.arm);'
        in app
    )
    assert (
        "function indexRowHtml(r)" in app
        and "armStyle(r)" in app
        and "markerHtml(r)" in app
    )
    assert (
        "function indexRefRowHtml(r)" in app
        and "armStyle(r)" in app
        and "markerHtml(r)" in app
    )
    assert "function indexColHtml(r)" in app
    assert "function indexAxisHtml()" in app
    assert "index-whisker-inner" in app and "index-range-inline" in app
    style = (ASSETS / "style.css").read_text(encoding="utf-8")
    for token in [
        ".index-col",
        ".index-bar",
        ".index-whisker",
        ".index-table",
        ".index-chart-wrap",
    ]:
        assert token in style, token
    # §01 rendered from base snapshots, independent of controls
    assert (
        "state.index = MODEL.memroiIndex(state.data, state.outcomes, state.simulated)"
        in app
    )
    assert "function renderIndex()" in app
    for ident in [
        '"index-chart"',
        '"index-references"',
        '"index-ranges"',
        '"index-table-body"',
    ]:
        assert ident in app, ident
    # renderIndex and the error cleanup clear the table body too
    render_index = app[
        app.index("function renderIndex()") : app.index("/* ---------- §02 Verdict")
    ]
    assert (
        "index-table-body" in render_index
        and 'tableBody.innerHTML = ""' in render_index
    )
    empty_error = app[
        app.index("function ensureDynamicEmptyOnError()") : app.index(
            "Promise.allSettled(["
        )
    ]
    assert '"index-table-body"' in empty_error
    assert (
        'id="efficiency"' not in html
        and 'id="performance-cost"' not in html
        and 'id="economics"' not in html
        and 'id="arms"' not in html
    )
    # model.js loaded before app.js
    assert html.index('src="assets/model.js"') < html.index('src="assets/app.js"')
    # Error notice and required containers
    for ident in [
        'id="load-error"',
        'id="field-outcomes-error"',
        'id="cost-simulated-error"',
        'id="verdict-body"',
        'id="triangle-body"',
        'id="perf-body"',
        'id="cost-body"',
        'id="lambda-body"',
        'id="nstar-body"',
        'id="spread-body"',
        'id="booked-body"',
        'id="roi-bars"',
        'id="cost-stack"',
        'id="roi-curves"',
        'id="method-example"',
    ]:
        assert ident in html, ident
    # Triangle table detail row uses colspan 13
    assert 'colspan="13"' in app
    assert "source_runs" in combined and "repeat_ids" in combined
    # Not a transcribed snapshot
    snapshot_text = (DATA / "cost-simulated.json").read_text(encoding="utf-8").lower()
    assert "transcribed" not in snapshot_text
    for key in (
        "generated_by",
        "cost_model",
        "derived_from",
        "dataset_revision",
        "schema_version",
    ):
        assert key in snapshot_text, key


def test_snapshot_dataset_canonical_and_source_paths_relative():
    snap = _load("cost-simulated.json")
    lb = _load("leaderboard.json")
    fo = _load("field-outcomes.json")
    assert snap["dataset"] == "memroi/memroi-benchmark"
    assert snap["dataset_revision"] == lb["dataset_revision"] == fo["dataset_revision"]
    assert lb["dataset"] == "memroi/memroi-runs"
    assert fo["dataset"] == "memroi/memroi-runs"
    for entry in snap["arms"]:
        assert entry["repeat_ids"] == [1, 2, 3, 4, 5]
        assert all(
            not Path(p).is_absolute() and not p.startswith("/")
            for p in entry["source_runs"]
        )
        assert len(set(entry["source_runs"])) == 5


# ------------------------------------------------------ independent model (py)


def _validate_files():
    lb = _load("leaderboard.json")
    fo = _load("field-outcomes.json")
    sim = _load("cost-simulated.json")
    return lb, fo, sim


def _ceil_nstar(v):
    return math.ceil(v - 1e-9)


def _verdict_text(arm, role, destructive, nstar_kind, nstar_value, N, lam):
    if role == "baseline":
        return "Baseline — ROI 0% by definition"
    if role == "calibration":
        return "Calibration — not ranked (Q = 0)"
    if destructive:
        return f"Destroys value at λ={lam} (Q ≤ 0); N* never"
    if nstar_kind == "never":
        return "Never pays back (D ≤ 0)"
    if nstar_kind == "zero":
        return "Pays back from the 1st use; C_build = $0"
    if nstar_value <= 1:
        return "Pays back from the 1st use"
    if nstar_value <= N:
        return f"Pays back from reuse {_ceil_nstar(nstar_value)}"
    return f"Not yet at N={N} — pays back at reuse {_ceil_nstar(nstar_value)}"


def _py_derive(lb, fo, sim, N, lam, k):
    fields = fo["fields_total"]
    sim_by = {a["arm"]: a for a in sim["arms"]}
    out_by = {a["arm"]: a for a in fo["arms"]}
    C_R0 = sim_by["raw_history"]["agent_usd_mean"]
    V = k * C_R0 / fields
    rows = {}
    for arm in lb["arms"]:
        name = arm["arm"]
        o = out_by[name]
        s = sim_by[name]
        P, W, U = (
            out_by[name]["correct_mean"],
            out_by[name]["incorrect_mean"],
            out_by[name]["unknown_mean"],
        )
        Q = fields - U - lam * W
        build = s["memory_usd_mean"]
        agent0 = s["agent_usd_mean"]
        agent = k * agent0
        total = build + agent
        c_at_n = build / N + agent
        role = (
            "baseline"
            if name == "raw_history"
            else "calibration"
            if name == "no_memory"
            else "memory"
        )
        roi = 0.0 if role == "baseline" else Q * V / c_at_n - 1
        D = Q * V - agent
        delta = N * D - build
        destructive = role == "memory" and Q <= 0
        if role == "baseline":
            nstar_kind, nstar_value = "baseline", None
        elif not (D > 0) or destructive:
            nstar_kind, nstar_value = "never", None
        elif build == 0:
            nstar_kind, nstar_value = "zero", 0.0
        else:
            nstar_kind, nstar_value = "value", build / D
        lambda_star = (fields - U - c_at_n / V) / W if W > 0 else None
        cpcf = c_at_n / P if P > 0 else None
        roi_at1 = 0.0 if role == "baseline" else Q * V / (build + agent) - 1
        roi_inf = 0.0 if role == "baseline" else Q * V / agent - 1
        # per-repeat (direct simulated values, repeats 1..5)
        ids = s["repeat_ids"]
        idx = {rid: i for i, rid in enumerate(ids)}
        qs, b_r, a_r, t_r, roi_r = [], [], [], [], []
        for r in range(1, 6):
            i = idx[r]
            oi = r - 1
            qr = (
                fields
                - o["unknown_per_repeat"][oi]
                - lam * o["incorrect_per_repeat"][oi]
            )
            br = s["memory_usd_per_repeat"][i]
            ar = k * s["agent_usd_per_repeat"][i]
            tr = br + ar
            qs.append(qr)
            b_r.append(br)
            a_r.append(ar)
            t_r.append(tr)
            roi_r.append(qr * V / (br / N + ar) - 1)
        rows[name] = {
            "role": role,
            "P": P,
            "W": W,
            "U": U,
            "Q": Q,
            "build": build,
            "agent0": agent0,
            "agent": agent,
            "total": total,
            "roi": roi,
            "roiAt1": roi_at1,
            "roiInf": roi_inf,
            "delta": delta,
            "D": D,
            "nstar_kind": nstar_kind,
            "nstar_value": nstar_value,
            "lambda_star": lambda_star,
            "cpcf": cpcf,
            "destructive": destructive,
            "local_build": role == "memory"
            and "not_applicable" in (arm.get("memory_cost_status") or []),
            "per_repeat_q": qs,
            "per_repeat_roi": roi_r,
            "per_repeat_build": b_r,
            "per_repeat_agent": a_r,
            "per_repeat_total": t_r,
            "verdict": _verdict_text(
                name,
                role,
                destructive,
                nstar_kind,
                nstar_value,
                N,
                lam,
            ),
            "rank": None,
        }
    # Stable tie-break by arm name
    arm_of = {id(v): name for name, v in rows.items()}
    memory_rows = [rows[name] for name in rows if rows[name]["role"] == "memory"]
    memory_rows.sort(key=lambda r: (-r["roi"], -r["P"], arm_of[id(r)]))
    for i, r in enumerate(memory_rows, 1):
        r["rank"] = i
    # per-repeat ranks and ranges
    for r in memory_rows:
        r["per_repeat_roi"] = r["per_repeat_roi"]
        r["rank_per_repeat"] = [None] * 5
    for i in range(5):
        ordered = sorted(
            memory_rows, key=lambda r: (-r["per_repeat_roi"][i], -r["P"], arm_of[id(r)])
        )
        for idx, r in enumerate(ordered, 1):
            r["rank_per_repeat"][i] = idx
    for r in memory_rows:
        vals = r["per_repeat_roi"]
        r["roi_range"] = [min(vals), max(vals)]
        rks = r["rank_per_repeat"]
        r["rank_range"] = [min(rks), max(rks)]
    return rows


def _py_booked(lb, fo, sim):
    fields = fo["fields_total"]
    sim_by = {a["arm"]: a for a in sim["arms"]}
    out_by = {a["arm"]: a for a in fo["arms"]}
    lb_by = {a["arm"]: a for a in lb["arms"]}
    C_R_booked = lb_by["raw_history"]["cost_agent_usd_mean"]
    C_R_sim = sim_by["raw_history"]["agent_usd_mean"]
    V_booked = C_R_booked / fields
    V_sim = C_R_sim / fields
    rows = {}
    for arm in lb["arms"]:
        name = arm["arm"]
        if name == "no_memory":
            continue
        o = out_by[name]
        Q = fields - o["unknown_mean"] - 10 * o["incorrect_mean"]
        a = lb_by[name]
        status = a.get("memory_cost_status") or []
        booked_build = (
            0.0
            if a.get("memory_cost_usd_mean") is None or "not_applicable" in status
            else float(a["memory_cost_usd_mean"])
        )
        booked_agent = float(a["cost_agent_usd_mean"])
        s = sim_by[name]
        sim_build = s["memory_usd_mean"]
        sim_agent = s["agent_usd_mean"]
        role = "baseline" if name == "raw_history" else "memory"
        roi_b = (
            0.0
            if role == "baseline"
            else Q * V_booked / (booked_build / 10 + booked_agent) - 1
        )
        roi_s = (
            0.0 if role == "baseline" else Q * V_sim / (sim_build / 10 + sim_agent) - 1
        )
        rows[name] = {
            "P": o["correct_mean"],
            "booked_build": booked_build,
            "sim_build": sim_build,
            "booked_agent": booked_agent,
            "sim_agent": sim_agent,
            "roi_booked": roi_b,
            "roi_sim": roi_s,
        }
    for key, rank_key in (("roi_booked", "rank_booked"), ("roi_sim", "rank_sim")):
        mem = [rows[name] for name in rows if name != "raw_history"]
        names = [name for name in rows if name != "raw_history"]
        pairs = sorted(zip(mem, names), key=lambda x: (-x[0][key], -x[0]["P"], x[1]))
        for idx, (row, _) in enumerate(pairs, 1):
            row[rank_key] = idx
    return {
        "bookedProfitable": sum(
            1 for n, r in rows.items() if n != "raw_history" and r["roi_booked"] > 0
        ),
        "simProfitable": sum(
            1 for n, r in rows.items() if n != "raw_history" and r["roi_sim"] > 0
        ),
        "C_R_booked": C_R_booked,
        "C_R_sim": C_R_sim,
        "V_booked": V_booked,
        "V_sim": V_sim,
        "rows": rows,
    }


def _py_index(lb, fo, sim):
    fields = fo["fields_total"]
    sim_by = {a["arm"]: a for a in sim["arms"]}
    out_by = {a["arm"]: a for a in fo["arms"]}
    rows = []
    for arm in lb["arms"]:
        name = arm["arm"]
        o = out_by[name]
        s = sim_by[name]
        role = (
            "baseline"
            if name == "raw_history"
            else "calibration"
            if name == "no_memory"
            else "memory"
        )
        P = o["correct_mean"]
        build = s["memory_usd_mean"]
        agent0 = s["agent_usd_mean"]
        status = arm.get("memory_cost_status") or []
        rows.append(
            {
                "arm": name,
                "role": role,
                "P": P,
                "F": fields,
                "build": build,
                "agent0": agent0,
                "total": build + agent0,
                "rank": None,
                "local_build": role == "memory" and "not_applicable" in status,
            }
        )
    b_min = min(r["build"] for r in rows)
    b_max = max(r["build"] for r in rows)
    a_min = min(r["agent0"] for r in rows)
    a_max = max(r["agent0"] for r in rows)

    def lower(value, lo, hi):
        if not (hi > lo):
            return 100.0
        return min(100.0, max(0.0, 100.0 * (hi - value) / (hi - lo)))

    for r in rows:
        r["A"] = 100.0 * r["P"] / fields if fields > 0 else 0.0
        r["B"] = lower(r["build"], b_min, b_max)
        r["G"] = lower(r["agent0"], a_min, a_max)
        r["I"] = (r["A"] + r["B"] + r["G"]) / 3.0

    def lower_linear(value, lo, hi):
        if not (hi > lo):
            return 100.0
        return 100.0 * (hi - value) / (hi - lo)

    for r in rows:
        o = out_by[r["arm"]]
        s = sim_by[r["arm"]]
        reps = len(o["correct_per_repeat"])
        r["a_per_repeat"] = [
            100.0 * o["correct_per_repeat"][j] / fields if fields > 0 else 0.0
            for j in range(reps)
        ]
        r["b_per_repeat"] = [
            lower_linear(s["memory_usd_per_repeat"][j], b_min, b_max)
            for j in range(reps)
        ]
        r["g_per_repeat"] = [
            lower_linear(s["agent_usd_per_repeat"][j], a_min, a_max)
            for j in range(reps)
        ]
        r["i_per_repeat"] = [
            (r["a_per_repeat"][j] + r["b_per_repeat"][j] + r["g_per_repeat"][j]) / 3.0
            for j in range(reps)
        ]
        r["i_range"] = {
            "min": min(r["i_per_repeat"]),
            "max": max(r["i_per_repeat"]),
        }
    ranked = sorted(
        [r for r in rows if r["role"] == "memory"],
        key=lambda r: (-r["I"], -r["A"], r["build"] + r["agent0"], r["arm"]),
    )
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    reference = [r for r in rows if r["role"] != "memory"]
    return {
        "rows": ranked + reference,
        "ranked": ranked,
        "reference": reference,
        "ranges": {
            "F": fields,
            "build": {"min": b_min, "max": b_max},
            "agent": {"min": a_min, "max": a_max},
        },
        "weights": {"A": 1.0 / 3.0, "B": 1.0 / 3.0, "G": 1.0 / 3.0},
    }


# ---------------------------------------------------- Node model bridge output

NODE_SCRIPT = r"""
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
const [modelPath, dataDir] = process.argv.slice(-2);
await import(pathToFileURL(modelPath).href);
const M = globalThis.MemROIModel;
const lb = JSON.parse(fs.readFileSync(path.join(dataDir, "leaderboard.json"), "utf8"));
const fo = JSON.parse(fs.readFileSync(path.join(dataDir, "field-outcomes.json"), "utf8"));
const sim = JSON.parse(fs.readFileSync(path.join(dataDir, "cost-simulated.json"), "utf8"));
const outcomes = M.validateOutcomes(lb, fo);
M.validateSimulated(lb, sim);
const grid = {};
for (const lam of [1, 2, 5, 10, 20]) {
  for (const N of [1, 5, 10, 20]) {
    for (const k of [0.5, 1, 2, 10]) {
      const rows = M.deriveArms(lb, outcomes, sim, N, lam, k);
      const out = {};
      for (const r of rows) {
        out[r.arm] = {
          roi: r.roi, rank: r.rank, delta: r.deltaAtN, nstar_kind: r.nstarKind,
          nstar_value: r.nstarValue, verdict: M.verdictText(r, N, lam),
          lambda_star: r.lambdaStar, cpcf: r.cpcfAtN,
          build: r.buildUsed, agent: r.agent, total: r.total,
          per_repeat_q: r.perRepeatQ, per_repeat_roi: r.perRepeatRoi,
          rank_per_repeat: r.rankPerRepeat, roi_range: r.roiRange, rank_range: r.rankRange,
          destructive: r.destructive,
          local_build: r.localBuild,
          upper_bound: "upperBound" in r,
        };
      }
      grid[lam + "-" + N + "-" + k] = out;
    }
  }
}
const booked = M.bookedComparison(lb, outcomes, sim);
const bookedOut = {
  bookedProfitable: booked.bookedProfitable, simProfitable: booked.simProfitable,
  C_R_booked: booked.C_R_booked, C_R_sim: booked.C_R_sim,
  V_booked: booked.V_booked, V_sim: booked.V_sim, rows: {},
};
for (const r of booked.rows) {
  bookedOut.rows[r.arm] = {
    booked_build: r.bookedBuild, sim_build: r.simBuild, booked_agent: r.bookedAgent,
    sim_agent: r.simAgent, roi_booked: r.roiBooked, roi_sim: r.roiSim,
    rank_booked: r.rankBooked, rank_sim: r.rankSim,
  };
}
function didThrow(mutator) {
  const copy = JSON.parse(JSON.stringify(sim));
  mutator(copy);
  try { M.validateSimulated(lb, copy); return false; } catch (e) { return true; }
}
const validationProbes = {
  missing_arm: didThrow((s) => { s.arms.pop(); }),
  weak_repeats: didThrow((s) => { s.arms[0].agent_usd_per_repeat.pop(); }),
  total_mismatch: didThrow((s) => { s.arms[2].total_usd_mean += 0.01; }),
  transcribed: didThrow((s) => { s.derived_from = "transcribed"; }),
  negative: didThrow((s) => { s.arms[1].memory_usd_per_repeat[0] = -1; }),
  boolean: didThrow((s) => { s.arms[1].agent_usd_per_repeat[0] = true; }),
  abs_path: didThrow((s) => { s.arms[1].source_runs[0] = "/abs/path"; }),
  bad_repeat_ids: didThrow((s) => { s.arms[1].repeat_ids = [1, 1, 2, 3, 4]; }),
  sqlite_build_nonzero: didThrow((s) => {
    const a = s.arms.find((x) => x.arm === "sqlite_fts5");
    a.memory_usd_mean = 0.01; a.memory_usd_per_repeat = [0.01, 0.01, 0.01, 0.01, 0.01];
    a.total_usd_mean = 0.01 + a.agent_usd_mean;
  }),
};
const index = M.memroiIndex(lb, outcomes, sim);
const indexOut = {
  rows: index.rows.map((r) => ({
    arm: r.arm, role: r.role, P: r.P, F: r.F, A: r.A, B: r.B, G: r.G, I: r.I,
    build: r.buildUsed, agent0: r.agent0, total: r.total, rank: r.rank,
    local_build: r.localBuild,
    i_per_repeat: r.iPerRepeat, i_range: r.iRange,
  })),
  ranked: index.ranked.map((r) => r.arm),
  reference: index.reference.map((r) => r.arm),
  ranges: index.ranges,
  weights: index.weights,
};
const layer1Rows = M.deriveArms(lb, outcomes, sim, 10, 10, 1);
const csvRows = layer1Rows.filter((r) => r.role === "memory").slice().sort((a, b) => a.rank - b.rank);
const csv = M.csvView(csvRows, layer1Rows, { horizon: 10, lambda: 10, k: 1 });
const csvOut = {
  header: csv.header,
  rows: csv.lines.slice(1),
  verdicts: csvRows.map((r) => M.verdictText(r, 10, 10)),
};
const badFo = JSON.parse(JSON.stringify(fo));
badFo.arms[0].correct_mean += 1;
let outcomesThrow = false;
try { M.validateOutcomes(lb, badFo); } catch (e) { outcomesThrow = true; }
console.log(JSON.stringify({ grid, booked: bookedOut, index: indexOut, csv: csvOut, validationProbes, outcomesThrow }));
"""


@lru_cache(maxsize=1)
def _node_output():
    node = shutil.which("node")
    assert node, "node is required for the leaderboard model cross-check"
    script = NODE_SCRIPT
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            script,
            str(ASSETS / "model.js"),
            str(DATA),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stderr + result.stdout
    return json.loads(result.stdout)


def _close(a, b, tol, label):
    if a is None or b is None:
        assert a is None and b is None, f"{label}: got {a!r}, expected {b!r}"
        return
    assert abs(float(a) - float(b)) <= tol, (
        f"{label}: got {a!r}, expected {b!r} (tol {tol})"
    )


def test_grid_matches_independent_python_model():
    lb, fo, sim = _validate_files()
    node = _node_output()
    count = 0
    for lam in LAMBDA_AXIS:
        for N in (1, 5, 10, 20):
            for k in (0.5, 1, 2, 10):
                ref = _py_derive(lb, fo, sim, N, lam, k)
                key = f"{lam}-{N}-{k}"
                assert key in node["grid"], key
                got = node["grid"][key]
                for arm, exp in ref.items():
                    g = got[arm]
                    label = f"{key} {arm}"
                    _close(g["roi"], exp["roi"], 1e-9, label + " roi")
                    assert g["rank"] == exp["rank"], label + " rank"
                    _close(g["delta"], exp["delta"], 1e-9, label + " delta")
                    assert g["nstar_kind"] == exp["nstar_kind"], label + " nstar_kind"
                    _close(
                        g["nstar_value"],
                        exp["nstar_value"],
                        1e-9,
                        label + " nstar_value",
                    )
                    assert g["verdict"] == exp["verdict"], label + " verdict"
                    _close(
                        g["lambda_star"], exp["lambda_star"], 1e-9, label + " lambda*"
                    )
                    _close(g["cpcf"], exp["cpcf"], 1e-12, label + " cpcf")
                    _close(g["build"], exp["build"], 1e-12, label + " build")
                    _close(g["agent"], exp["agent"], 1e-12, label + " agent")
                    _close(g["total"], exp["total"], 1e-12, label + " total")
                    assert g["destructive"] == exp["destructive"], (
                        label + " destructive"
                    )
                    assert g["local_build"] == exp["local_build"], (
                        label + " local_build"
                    )
                    assert g["upper_bound"] is False, label + " no upperBound flag"
                    for i in range(5):
                        _close(
                            g["per_repeat_q"][i],
                            exp["per_repeat_q"][i],
                            1e-12,
                            label + f" q_r{i}",
                        )
                        if exp["role"] == "memory":
                            _close(
                                g["per_repeat_roi"][i],
                                exp["per_repeat_roi"][i],
                                1e-9,
                                label + f" roi_r{i}",
                            )
                    if exp["role"] == "memory":
                        assert g["rank_per_repeat"] == exp["rank_per_repeat"], (
                            label + " rank_per_repeat"
                        )
                        _close(
                            g["roi_range"][0],
                            exp["roi_range"][0],
                            1e-9,
                            label + " roi_range min",
                        )
                        _close(
                            g["roi_range"][1],
                            exp["roi_range"][1],
                            1e-9,
                            label + " roi_range max",
                        )
                        assert g["rank_range"] == exp["rank_range"], (
                            label + " rank_range"
                        )
                    count += 1
    assert count == 80 * 15


def test_control_values_match_plan_facts():
    lb, fo, sim = _validate_files()
    node = _node_output()
    grid = node["grid"]
    lam10 = grid["10-10-1"]
    order = sorted(
        [(v["rank"], arm) for arm, v in lam10.items() if v["rank"] is not None]
    )
    expected_order = [
        "ledgermind",
        "langmem",
        "hindsight",
        "claude_mem",
        "mem0_oss",
        "honcho",
        "reme",
        "graphiti",
        "letta",
        "memobase",
        "sqlite_fts5",
        "cognee",
        "supermemory",
    ]
    assert [arm for _, arm in order] == expected_order
    _close(lam10["ledgermind"]["roi"], 3.4801, 0.01, "ledgermind ROI")
    _close(lam10["ledgermind"]["nstar_value"], 1.33, 0.01, "ledgermind N*")
    _close(lam10["ledgermind"]["lambda_star"], 40.6, 0.2, "ledgermind lambda*")
    _close(lam10["graphiti"]["nstar_value"], 15.88, 0.05, "graphiti N*")
    _close(lam10["letta"]["nstar_value"], 22.01, 0.05, "letta N*")
    assert lam10["graphiti"]["verdict"] == "Not yet at N=10 — pays back at reuse 16"
    assert lam10["letta"]["verdict"] == "Not yet at N=10 — pays back at reuse 23"
    assert lam10["sqlite_fts5"]["roi"] < 0 and lam10["sqlite_fts5"]["destructive"]
    lam1 = grid["1-10-1"]
    assert lam1["sqlite_fts5"]["rank"] == 1
    _close(lam1["sqlite_fts5"]["roi"], 7.335, 0.02, "sqlite λ=1 ROI")
    assert (
        lam1["sqlite_fts5"]["nstar_kind"] == "zero"
        and lam1["sqlite_fts5"]["nstar_value"] == 0
    )
    assert lam1["sqlite_fts5"]["verdict"] == "Pays back from the 1st use; C_build = $0"
    _close(lam1["mem0_oss"]["nstar_value"], 0.1662, 0.001, "mem0_oss λ=1 N*")
    assert lam1["mem0_oss"]["verdict"] == "Pays back from the 1st use"
    assert grid["20-10-1"]["mem0_oss"]["nstar_kind"] == "never"
    _close(grid["10-10-1"]["raw_history"]["roi"], 0.0, 1e-12, "raw_history ROI")
    _close(grid["10-10-1"]["no_memory"]["roi"], -1.0, 1e-12, "no_memory ROI")
    _close(grid["10-20-1"]["ledgermind"]["roi"], 5.10, 0.01, "ledgermind N=20 ROI")
    _close(grid["20-10-1"]["ledgermind"]["roi"], 2.341, 0.01, "ledgermind λ=20 ROI")


def test_memroi_index_matches_independent_python_and_control_table():
    lb, fo, sim = _validate_files()
    node = _node_output()["index"]
    ref = _py_index(lb, fo, sim)
    assert len(node["rows"]) == 15
    assert len(node["ranked"]) == 13
    assert node["reference"] == ["raw_history", "no_memory"]
    expected_order = [
        "ledgermind",
        "sqlite_fts5",
        "langmem",
        "hindsight",
        "mem0_oss",
        "claude_mem",
        "honcho",
        "reme",
        "memobase",
        "graphiti",
        "letta",
        "cognee",
        "supermemory",
    ]
    assert node["ranked"] == expected_order
    assert [r["arm"] for r in ref["ranked"]] == expected_order
    ref_by = {r["arm"]: r for r in ref["rows"]}
    for got in node["rows"]:
        exp = ref_by[got["arm"]]
        label = "index " + got["arm"]
        assert got["role"] == exp["role"], label + " role"
        _close(got["A"], exp["A"], 1e-12, label + " A")
        _close(got["B"], exp["B"], 1e-12, label + " B")
        _close(got["G"], exp["G"], 1e-12, label + " G")
        _close(got["I"], exp["I"], 1e-12, label + " I")
        _close(got["P"], exp["P"], 1e-12, label + " P")
        _close(got["build"], exp["build"], 1e-12, label + " build")
        _close(got["agent0"], exp["agent0"], 1e-12, label + " agent0")
        _close(got["total"], exp["total"], 1e-12, label + " total")
        assert got["rank"] == exp["rank"], label + " rank"
        assert got["local_build"] == exp["local_build"], label + " local_build"
        assert len(got["i_per_repeat"]) == 5, label + " i_per_repeat length"
        for j in range(5):
            _close(
                got["i_per_repeat"][j],
                exp["i_per_repeat"][j],
                1e-12,
                label + f" i_per_repeat[{j}]",
            )
        _close(
            got["i_range"]["min"], exp["i_range"]["min"], 1e-12, label + " i_range min"
        )
        _close(
            got["i_range"]["max"], exp["i_range"]["max"], 1e-12, label + " i_range max"
        )
        assert got["i_range"]["min"] <= got["i_range"]["max"], (
            label + " i_range ordered"
        )
        assert got["i_range"]["min"] <= got["I"] <= got["i_range"]["max"], (
            label + " I inside i_range"
        )
        mean_ir = sum(got["i_per_repeat"]) / 5
        # 1e-6 covers snapshot rounding of the mean fields (max diff ~5.7e-7).
        _close(mean_ir, got["I"], 1e-6, label + " mean(I_r) ~ I")
        # sqlite_fts5 has $0 build on every repeat -> B_r = 100 everywhere
        if got["arm"] == "sqlite_fts5":
            assert all(v == 100.0 for v in exp["b_per_repeat"]), "sqlite B_r = 100"
    # Control table (plan §3.3), one-decimal display values
    control = {
        "ledgermind": (1, 96.7, 77.3, 95.8, 89.9),
        "sqlite_fts5": (2, 69.3, 100.0, 95.7, 88.3),
        "langmem": (3, 95.6, 66.6, 96.5, 86.2),
        "hindsight": (4, 82.0, 77.5, 98.8, 86.1),
        "mem0_oss": (5, 62.0, 97.8, 97.3, 85.7),
        "claude_mem": (6, 98.0, 58.7, 92.1, 82.9),
        "honcho": (7, 82.4, 70.7, 91.4, 81.5),
        "reme": (8, 74.0, 73.1, 95.5, 80.9),
        "memobase": (9, 21.5, 94.8, 97.8, 71.3),
        "graphiti": (10, 70.9, 50.7, 89.8, 70.5),
        "letta": (11, 52.2, 60.3, 93.5, 68.7),
        "cognee": (12, 59.6, 48.0, 93.0, 66.9),
        "supermemory": (13, 52.4, 0.0, 80.1, 44.2),
    }
    by_arm = {r["arm"]: r for r in node["rows"]}
    for arm, (rank, A, B, G, I) in control.items():
        r = by_arm[arm]
        assert r["rank"] == rank, arm + " rank"
        _close(r["A"], A, 0.05, arm + " control A")
        _close(r["B"], B, 0.05, arm + " control B")
        _close(r["G"], G, 0.05, arm + " control G")
        _close(r["I"], I, 0.05, arm + " control I")
    sqlite = by_arm["sqlite_fts5"]
    assert sqlite["rank"] == 2 and sqlite["build"] == 0 and sqlite["B"] == 100
    assert sqlite["local_build"] is True
    assert by_arm["ledgermind"]["local_build"] is False
    assert by_arm["raw_history"]["rank"] is None and by_arm["no_memory"]["rank"] is None
    _close(by_arm["raw_history"]["A"], 100.0, 1e-12, "raw_history A")
    _close(by_arm["raw_history"]["B"], 100.0, 1e-12, "raw_history B")
    _close(by_arm["raw_history"]["G"], 0.0, 1e-12, "raw_history G")
    _close(by_arm["no_memory"]["A"], 0.0, 1e-12, "no_memory A")
    _close(by_arm["no_memory"]["B"], 100.0, 1e-12, "no_memory B")
    _close(by_arm["no_memory"]["G"], 100.0, 1e-12, "no_memory G")
    # Ranges over all 15 arms vs independent Python
    assert node["ranges"]["F"] == ref["ranges"]["F"] == 110
    for key in ("build", "agent"):
        for edge in ("min", "max"):
            _close(
                node["ranges"][key][edge],
                ref["ranges"][key][edge],
                1e-12,
                f"index range {key} {edge}",
            )
    _close(node["ranges"]["build"]["min"], 0.0, 1e-12, "build min")
    _close(node["ranges"]["build"]["max"], 1.00324868, 1e-9, "build max")
    _close(node["ranges"]["agent"]["min"], 0.01027248, 1e-9, "agent min")
    _close(node["ranges"]["agent"]["max"], 0.2441337, 1e-9, "agent max")
    for key in ("A", "B", "G"):
        _close(node["weights"][key], 1.0 / 3.0, 1e-12, "index weight " + key)
    # Control 5-repeat min–max ranges (descriptive range, not a confidence interval)
    control_ranges = {
        "ledgermind": (89.13, 90.23),
        "sqlite_fts5": (88.23, 88.54),
        "langmem": (85.53, 86.78),
        "hindsight": (85.49, 86.79),
        "mem0_oss": (85.35, 86.07),
        "claude_mem": (82.44, 83.35),
        "honcho": (81.07, 81.80),
        "reme": (79.08, 82.80),
        "memobase": (68.27, 74.20),
        "graphiti": (69.22, 72.07),
        "letta": (66.21, 70.70),
        "cognee": (63.56, 69.76),
        "supermemory": (41.96, 48.71),
        "raw_history": (66.64, 66.71),
        "no_memory": (66.63, 66.69),
    }
    for arm, (lo, hi) in control_ranges.items():
        got = by_arm[arm]
        _close(got["i_range"]["min"], lo, 0.01, arm + " range min")
        _close(got["i_range"]["max"], hi, 0.01, arm + " range max")


def test_csv_view_uses_local_build_and_no_upper_bound_wording():
    node = _node_output()["csv"]
    header = node["header"]
    assert "local_build" in header
    assert "upper_bound" not in header
    assert all("upper" not in col.lower() for col in header if col != "upper_bound")
    col = {name: i for i, name in enumerate(header)}
    for line in node["rows"]:
        cells = line.split(",")
        arm = cells[col["arm"]]
        assert cells[col["local_build"]] == (
            "true" if arm == "sqlite_fts5" else "false"
        ), arm + " local_build"
    joined = "\n".join(node["rows"] + node["verdicts"]).lower()
    for phrase in ("upper bound", "upper-bound", "not metered", "not free memory"):
        assert phrase not in joined, phrase


def test_booked_comparison_matches_independent_python():
    lb, fo, sim = _validate_files()
    node = _node_output()["booked"]
    ref = _py_booked(lb, fo, sim)
    assert node["bookedProfitable"] == ref["bookedProfitable"] == 4
    assert node["simProfitable"] == ref["simProfitable"] == 7
    _close(node["C_R_booked"], ref["C_R_booked"], 1e-12, "booked baseline")
    _close(node["C_R_sim"], ref["C_R_sim"], 1e-12, "sim baseline")
    _close(node["V_booked"], ref["V_booked"], 1e-12, "booked V")
    _close(node["V_sim"], ref["V_sim"], 1e-12, "sim V")
    assert set(node["rows"]) == set(ref["rows"])
    for arm, exp in ref["rows"].items():
        got = node["rows"][arm]
        for key in (
            "booked_build",
            "sim_build",
            "booked_agent",
            "sim_agent",
            "roi_booked",
            "roi_sim",
        ):
            _close(got[key], exp[key], 1e-9, f"booked {arm} {key}")
        assert got["rank_booked"] == exp.get("rank_booked"), f"booked {arm} rank_booked"
        assert got["rank_sim"] == exp.get("rank_sim"), f"booked {arm} rank_sim"
    assert (
        node["rows"]["graphiti"]["rank_booked"] == 9
        and node["rows"]["graphiti"]["rank_sim"] == 8
    )
    assert (
        node["rows"]["letta"]["rank_booked"] == 8
        and node["rows"]["letta"]["rank_sim"] == 9
    )
    _close(node["rows"]["letta"]["booked_build"], 0.1784, 1e-9, "letta booked build")
    _close(node["rows"]["letta"]["sim_build"], 0.39843169, 1e-6, "letta sim build")


def test_js_validators_throw_on_corruption_and_removal():
    node = _node_output()
    probes = node["validationProbes"]
    assert probes, "turn on node probes"
    for name, did_throw in probes.items():
        assert did_throw, name
    assert node["outcomesThrow"] is True


def test_removing_cost_simulated_breaks_check():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "cost_snapshot", ROOT / "tools" / "cost_snapshot.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    snapshot = _load("cost-simulated.json")
    lb = _load("leaderboard.json")
    mod.check_snapshot(snapshot, lb)
    bad = json.loads(json.dumps(snapshot))
    bad["arms"] = bad["arms"][:-1]
    with pytest.raises(ValueError):
        mod.check_snapshot(bad, lb)
    corrupted = json.loads(json.dumps(snapshot))
    corrupted["derived_from"] = "transcribed table"
    with pytest.raises(ValueError):
        mod.check_snapshot(corrupted, lb)
