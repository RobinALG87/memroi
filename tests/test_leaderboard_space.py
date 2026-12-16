"""Space gates: raw data hashes, static text gates, independent grid cross-check."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import statistics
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
    style = (ASSETS / "style.css").read_text(encoding="utf-8")
    combined = "\n".join([html, readme, app, model])
    required = [
        "cost-simulated.json",
        "MemROI Index",
        "Accuracy",
        "Build cost",
        "Agent cost",
        "normalised",
        "local build",
        "local build (no API charge)",
        "opencode/deepseek-v4.1-flash",
        "658 judged field rows",
        "language model",
        "not by a human",
        "not a human judge audit",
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
        "cold-start prefix-cache simulation",
        "judge excluded",
        "memroi/memroi-benchmark",
        "2026-12-15",
        # new three-index tokens
        "S_build",
        "S_agent",
        "I_final",
        "Build Efficiency",
        "Agent Efficiency",
        "×median",
        "median",
        "geometric",
        "t = 1",
        "λ = 1/(1−t)",
        "not a confidence interval",
        "5-repeat",
        "min–max",
        "vertical",
        "column",
        "whisker",
        "Q = (F − U − λ·W)/F",
        "D_build = 1 + C_build/M_build",
        "D_agent = 1 + C_agent/M_agent",
        "sign(Q)",
    ]
    for token in required:
        assert token.lower() in combined.lower(), token
    # Old model / old Verdict wording must be gone from the Space files
    for name, text in _space_texts().items():
        lowered = text.lower()
        for banned in (
            "(a + b + g) / 3",
            "equal weights",
            "equal weights 1/3",
            "a = 100 × p / 110",
            "lowerisbetterscore",
            "lowerisbetterrepeatscore",
            "iperrepeat",
            "verdict — is memory worth it?",
            "memory histogram",
            "column height = i",
            "linear rather than clamped",
            "per-repeat values can fall outside the range of the arm means",
            "mean(i_r) = i",
            "renderverdict",
            "verdict-summary",
            "verdict-table",
            "verdict-body",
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
            "index-whisker-inner",
        ):
            assert banned not in lowered, f"{name}: {banned}"
        assert not re.search(r"\bstripes\b|\bdots\b", lowered), name
        assert not re.search(r"\biPerRepeat\b|\biRange\b", text), name
        assert ".defs" not in text, name
    # §01/§02 markup has no visible dollars; raw dollars live in tooltip/aria/details
    index_section_html = html[html.index('<section id="memroi-index"'):html.index('<section id="why"')]
    assert "$" not in index_section_html, "visible dollar in §01/§02 markup"
    assert 'id="index-raw"' in html and "Raw data (simulated costs, 5 repeats)" in html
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
        'id="index-raw"',
        'id="index-raw-body"',
        'id="plane-build-chart"',
        'id="plane-agent-chart"',
        'id="plane-summary"',
        'id="plane-caption"',
        'id="controls-panel"',
        'id="index-w-controls"',
        'id="lambda-readout"',
        'id="error-penalty-lambda"',
        'id="horizon-n"',
        'id="agent-price"',
        'id="view-csv-btn"',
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
        '<span class="sec-no">01</span>Main ranking — MemROI Index',
        '<span class="sec-no">02</span>Two independent planes — Build and Agent efficiency',
        '<span class="sec-no">03</span>Why',
        '<span class="sec-no">04</span>Robustness',
        '<span class="sec-no">05</span>Method',
        '<span class="sec-no">06</span>Data',
    ]:
        assert heading in html, heading
    nav_match = re.search(r'<nav class="masthead-nav"[^>]*>(.*?)</nav>', html, re.S)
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
    for label in [">Index<", ">Planes<", ">Why<", ">Robustness<", ">Method<", ">Data<"]:
        assert label in nav, label
    assert ">Verdict<" not in nav
    # Removed old Verdict section containers and renderer
    assert 'id="verdict-summary"' not in html and 'id="verdict-table"' not in html
    assert 'id="verdict-body"' not in html and 'class="defs"' not in html
    assert "function renderVerdict" not in app
    # Main table columns in exact order
    table_start = html.index('<table id="index-table"')
    table_head = html[table_start:html.index("</thead>", table_start)]
    columns = [
        "Rank", "Arm", "MemROI Index (I_final)", "Build Index (S_build)",
        "Agent Index (S_agent)", "Accuracy %", "Errors %", "Unknown %", "Q %",
        "Build (×median)", "Agent (×median)", "% of raw",
    ]
    positions = [table_head.index(col) for col in columns]
    assert positions == sorted(positions), "index table column order"
    assert table_head.count("data-index-sortbtn=") == 12
    # Controls: λ presets 2/5/10/20 (no preset 1), custom input min=1, w presets, t readout
    for lam in ("2", "5", "10", "20"):
        assert f'data-lambda-preset="{lam}"' in html, lam
    assert 'data-lambda-preset="1"' not in html
    lambda_input = html[html.index('id="error-penalty-lambda"'):html.index(">", html.index('id="error-penalty-lambda"'))]
    assert 'min="1"' in lambda_input
    for w in ("0.5", "0.75", "0.25"):
        assert f'data-w-preset="{w}"' in html, w
    for label in ("Balanced 50/50", "Expensive agent 25/75", "Build-heavy 75/25"):
        assert label in html, label
    assert "t = 1 − 1/λ" in html and "90%" in html
    assert "memroi-index-w" in app
    assert 'state.index = MODEL.memroiIndex(state.data, state.outcomes, state.simulated, { lambda: state.lambdaErr, w: state.w })' in app
    assert "LAMBDA_AXIS = [1, 2, 5, 10, 20]" in model
    assert "const axis = [1, 2, 5, 10, 20];" in app
    # §01/§02 rendering, tip/aria, raw details, cap, ref lines
    for fn in [
        "function indexColHtml(r, scale)",
        "function indexRowHtml(r)",
        "function indexRefRowHtml(r)",
        "function renderIndex()",
        "function renderIndexTable()",
        "function renderIndexReferences()",
        "function renderIndexRaw()",
        "function renderPlanes()",
        "function planeColHtml(r, plane, scale)",
        "function indexTip(r, reference, mode)",
        "function indexAria(r, reference, mode)",
        "function wireSyncHighlight()",
        "function updateIndexSortHeaders()",
    ]:
        assert fn in app, fn
    assert "index-cap-break" in app and "index-cap-break" in style
    assert "is-capped" in app and "is-capped" in style
    assert "index-zero-line" in app and "index-zero-line" in style
    assert "index-ref-line" in app and "index-ref-line" in style
    assert "index-whisker" in app and "index-whisker" in style
    assert "plane-bar" in app and "plane-bar" in style
    assert "plane-whisker" in app and "plane-whisker" in style
    assert "index-whisker-inner" not in app
    assert "index-raw-body" in app
    # Visible §01 template functions do not emit raw dollar amounts (tips/aria/details only)
    col_seg = app[app.index("function indexColHtml(r, scale)"):app.index("function indexChartHtml(idx)")]
    assert "fmtMoney" not in col_seg
    row_seg = app[app.index("function indexRowHtml(r)"):app.index("function renderIndexTable()")]
    assert "fmtMoney" not in row_seg
    ref_seg = app[app.index("function indexRefRowHtml(r)"):app.index("function renderIndexReferences()")]
    assert "fmtMoney" not in ref_seg
    raw_seg = app[app.index("function renderIndexRaw()"):app.index("function renderIndex()")]
    assert "fmtMoney" in raw_seg and "Raw data (simulated costs, 5 repeats)" in html
    # Tooltip/aria include raw dollars, formulas, repeats, λ/w/t, cold-start, judge excluded, k=1, local build
    tip_seg = app[app.index("function indexTip(r, reference, mode)"):app.index("function indexAria(r, reference, mode)")]
    aria_seg = app[app.index("function indexAria(r, reference, mode)"):app.index("function indexColHtml(r, scale)")]
    for seg, name in ((tip_seg, "indexTip"), (aria_seg, "indexAria")):
        for token in [
            "C_build", "C_agent", "M_build", "M_agent", "D_build", "D_agent",
            "S_build", "S_agent", "I_final", "Q", "P", "W", "U",
            "not a confidence interval", "5-repeat", "min–max",
        ]:
            assert token in seg, name + " missing " + token
    for token in ["fmtMoney", "cold-start prefix-cache simulation", "judge excluded", "k=1", "local build (no API charge)"]:
        assert token in tip_seg or token in aria_seg, token
    # Visible controls readouts/scenario must not carry dollar amounts (they sit in the sticky panel)
    scenario_seg = app[
        app.index('const scenario = document.getElementById("controls-scenario")'):app.index('const summary03')
    ]
    assert "fmtMoney" not in scenario_seg and "$" not in scenario_seg, "controls-scenario dollar leak"
    assert "simulated empty-cache prices" in scenario_seg and "judge excluded" in scenario_seg
    price_seg = app[
        app.index('const readout = document.getElementById("agent-price-readout")'):app.index("updateLambdaReadout();")
    ]
    assert "fmtMoney" not in price_seg and "$" not in price_seg, "agent-price-readout dollar leak"
    # λ/w readouts are visible (not hidden by .horizon-controls > .caption)
    assert ".horizon-controls > .caption { display: none; }" in style
    assert re.search(r"\.horizon-controls\s*>\s*#lambda-readout[^{]*\{[^}]*display:\s*inline", style), "lambda-readout must be visible"
    assert re.search(r"\.horizon-controls\s*>\s*#index-w-readout[^{]*\{[^}]*display:\s*inline", style), "index-w-readout must be visible"
    assert "function updateLambdaReadout()" in app and "function updateWReadout()" in app
    # §02 plane tooltips use plane-specific cap/ranges and do not duplicate the I_final cap block
    plane_tip_seg = app[app.index("function planeTip(r, plane)"):app.index("function planeAria(r, plane)")]
    plane_aria_seg = app[app.index("function planeAria(r, plane)"):app.index("function planeColHtml(r, plane, scale)")]
    assert "indexTip(r, false, plane)" in plane_tip_seg
    assert "indexAria(r, false, plane)" in plane_aria_seg
    assert "exact I_final" in tip_seg and "exact I_final" in aria_seg
    assert "if (!planeKey && (r.I_final < -10 || r.I_finalRange.min < -10))" in tip_seg
    assert "(!planeKey && (r.I_final < -10 || r.I_finalRange.min < -10))" in aria_seg
    assert "if (!planeKey)" in tip_seg and "I_final_r (5 repeats)" in tip_seg
    # Sorting and synchronous hover highlight
    assert 'indexSortKey: "I_final"' in app and 'indexSortDir: -1' in app
    assert "aria-sort" in app
    assert "state.indexSortKey" in app and "state.sortDir" in app
    assert "is-hot" in style and "is-hot" in app
    for evt in ("mouseover", "mouseout", "focusin", "focusout"):
        assert evt in app, evt
    # Controls moved after Hero and before §01
    hero_end = html.index("</section>", html.index('<section class="hero"'))
    controls_pos = html.index('id="controls-panel"')
    index_pos = html.index('id="memroi-index"')
    assert hero_end < controls_pos < index_pos, "controls panel position after Hero before §01"
    # §01 rows inherit per-arm colours from ARM_META
    assert (
        'if (x.hue == null && x.lightL == null && typeof x.arm === "string") return meta(x.arm);'
        in app
    )
    # Error cleanup clears all new §01/§02 containers and legacy ones
    empty_error = app[
        app.index("function ensureDynamicEmptyOnError()"):app.index("Promise.allSettled([")
    ]
    for ident in [
        "index-chart", "index-references", "index-ranges", "index-table-body", "index-caption",
        "index-raw-body", "plane-build-chart", "plane-agent-chart", "plane-summary",
        "triangle-body", "perf-body", "cost-body", "lambda-body", "nstar-body",
        "spread-body", "booked-body", "roi-bars", "roi-curves", "cost-stack",
    ]:
        assert f'"{ident}"' in empty_error, ident
    # CSS required classes and responsive layout
    for token in [
        ".index-col", ".index-bar", ".index-whisker", ".index-table", ".index-chart-wrap",
        ".index-cap-break", ".index-ref-line", ".index-zero-line", ".index-raw-details",
        ".plane-grid", ".plane-panel", ".plane-col", ".plane-bar", ".plane-whisker",
        ".is-hot", "repeat(2, minmax(0, 1fr))", "overflow-x: auto",
    ]:
        assert token in style, token
    assert ".verdict-table" not in style and ".defs" not in style
    # Old ids absent and model script order
    assert (
        'id="efficiency"' not in html
        and 'id="performance-cost"' not in html
        and 'id="economics"' not in html
        and 'id="arms"' not in html
    )
    assert html.index('src="assets/model.js"') < html.index('src="assets/app.js"')
    # Error notice and required containers
    for ident in [
        'id="load-error"',
        'id="field-outcomes-error"',
        'id="cost-simulated-error"',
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
    # Method/Limitations content
    assert "cold-start prefix-cache simulation" in html
    assert "λ = 1/(1−t)" in html
    assert "median normalisation" in html.lower()
    assert "editorial" in html.lower()
    assert "visual" in html.lower() and "cap" in html.lower()
    # Not a transcribed snapshot
    snapshot_text = (DATA / "cost-simulated.json").read_text(encoding="utf-8").lower()
    assert "transcribed" not in snapshot_text
    for key in ("generated_by", "cost_model", "derived_from", "dataset_revision", "schema_version"):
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


def _py_memroi_index(lb, fo, sim, lam=10, w=0.5):
    fields = fo["fields_total"]
    sim_by = {a["arm"]: a for a in sim["arms"]}
    out_by = {a["arm"]: a for a in fo["arms"]}
    raw_rows = []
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
        W = o["incorrect_mean"]
        U = o["unknown_mean"]
        C_build = s["memory_usd_mean"]
        C_agent = s["agent_usd_mean"]
        status = arm.get("memory_cost_status") or []
        raw_rows.append(
            {
                "arm": name,
                "role": role,
                "rank": None,
                "P": P,
                "W": W,
                "U": U,
                "C_build": C_build,
                "C_agent": C_agent,
                "local_build": role == "memory" and "not_applicable" in status,
                "out": o,
                "sim": s,
            }
        )
    memory = [r for r in raw_rows if r["role"] == "memory"]
    M_build = statistics.median(r["C_build"] for r in memory)
    M_agent = statistics.median(r["C_agent"] for r in memory)
    raw_agent = sim_by.get("raw_history", {}).get("agent_usd_mean")
    if not (isinstance(raw_agent, (int, float)) and raw_agent > 0):
        raw_agent = None

    def sign_safe(q, d):
        return 100.0 * q / d if q >= 0 else 100.0 * q * d

    def combine(sb, sa, q):
        if q == 0:
            return 0.0
        return math.copysign(abs(sb) ** (1 - w) * abs(sa) ** w, q)

    for r in raw_rows:
        o = r.pop("out")
        s = r.pop("sim")
        Q = (fields - r["U"] - lam * r["W"]) / fields
        D_build = 1.0 + r["C_build"] / M_build
        D_agent = 1.0 + r["C_agent"] / M_agent
        S_build = sign_safe(Q, D_build)
        S_agent = sign_safe(Q, D_agent)
        I_final = combine(S_build, S_agent, Q)
        Q_r, S_build_r, S_agent_r, I_final_r = [], [], [], []
        C_build_r, C_agent_r = [], []
        for j in range(len(o["correct_per_repeat"])):
            qr = (fields - o["unknown_per_repeat"][j] - lam * o["incorrect_per_repeat"][j]) / fields
            dbr = 1.0 + s["memory_usd_per_repeat"][j] / M_build
            dar = 1.0 + s["agent_usd_per_repeat"][j] / M_agent
            sbr = sign_safe(qr, dbr)
            sar = sign_safe(qr, dar)
            Q_r.append(qr)
            S_build_r.append(sbr)
            S_agent_r.append(sar)
            I_final_r.append(combine(sbr, sar, qr))
            C_build_r.append(s["memory_usd_per_repeat"][j])
            C_agent_r.append(s["agent_usd_per_repeat"][j])
        r.update(
            {
                "F": fields,
                "repeats": len(Q_r),
                "accuracy": r["P"] / fields,
                "errors": r["W"] / fields,
                "unknown": r["U"] / fields,
                "Q": Q,
                "lambda": lam,
                "w": w,
                "t": 1.0 - 1.0 / lam,
                "M_build": M_build,
                "M_agent": M_agent,
                "D_build": D_build,
                "D_agent": D_agent,
                "buildMult": r["C_build"] / M_build,
                "agentMult": r["C_agent"] / M_agent,
                "S_build": S_build,
                "S_agent": S_agent,
                "I_final": I_final,
                "Q_r": Q_r,
                "S_build_r": S_build_r,
                "S_agent_r": S_agent_r,
                "I_final_r": I_final_r,
                "C_build_r": C_build_r,
                "C_agent_r": C_agent_r,
                "S_buildRange": {"min": min(S_build_r), "max": max(S_build_r)},
                "S_agentRange": {"min": min(S_agent_r), "max": max(S_agent_r)},
                "I_finalRange": {"min": min(I_final_r), "max": max(I_final_r)},
                "agentRatioRaw": r["C_agent"] / raw_agent if raw_agent else None,
            }
        )
    ranked = sorted(
        memory,
        key=lambda r: (-r["I_final"], -r["S_build"], -r["S_agent"], r["arm"]),
    )
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    anchors = [r for r in raw_rows if r["role"] != "memory"]
    rows = ranked + anchors
    return {
        "rows": rows,
        "by_arm": {r["arm"]: r for r in rows},
        "ranked": ranked,
        "anchors": anchors,
        "medians": {"build": M_build, "agent": M_agent},
        "lambda": lam,
        "w": w,
        "t": 1.0 - 1.0 / lam,
        "fieldsTotal": fields,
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
function indexRowOut(r) {
  return {
    arm: r.arm, role: r.role, rank: r.rank, F: r.F, repeats: r.repeats,
    P: r.P, W: r.W, U: r.U, accuracy: r.accuracy, errors: r.errors, unknown: r.unknown,
    Q: r.Q, lambda: r.lambda, w: r.w, t: r.t,
    C_build: r.C_build, C_agent: r.C_agent, M_build: r.M_build, M_agent: r.M_agent,
    D_build: r.D_build, D_agent: r.D_agent, buildMult: r.buildMult, agentMult: r.agentMult,
    S_build: r.S_build, S_agent: r.S_agent, I_final: r.I_final,
    Q_r: r.Q_r, S_build_r: r.S_build_r, S_agent_r: r.S_agent_r, I_final_r: r.I_final_r,
    C_build_r: r.C_build_r, C_agent_r: r.C_agent_r,
    S_buildRange: r.S_buildRange, S_agentRange: r.S_agentRange, I_finalRange: r.I_finalRange,
    local_build: r.localBuild, agentRatioRaw: r.agentRatioRaw,
  };
}
const indexGrid = {};
for (const lam of [2, 5, 10, 20]) {
  for (const w of [0.25, 0.5, 0.75]) {
    const res = M.memroiIndex(lb, outcomes, sim, { lambda: lam, w });
    indexGrid[lam + "-" + w] = {
      medians: res.medians, lambda: res.lambda, w: res.w, t: res.t, fieldsTotal: res.fieldsTotal,
      ranked: res.ranked.map((r) => r.arm),
      anchors: res.anchors.map((r) => r.arm),
      rows: Object.fromEntries(res.rows.map((r) => [r.arm, indexRowOut(r)])),
    };
  }
}
const indexDefaultFull = M.memroiIndex(lb, outcomes, sim);
const oldIndexInfo = {
  oldExports: ["lowerIsBetterScore", "lowerIsBetterRepeatScore", "INDEX_RANGE_ZERO_SCORE"].filter((k) => k in M),
  oldResultKeys: ["ranges", "weights", "reference"].filter((k) => k in indexDefaultFull),
  oldRowFields: ["A", "B", "G", "I", "iPerRepeat", "iRange"].filter((k) => k in indexDefaultFull.rows[0]),
};
const indexLam1 = M.memroiIndex(lb, outcomes, sim, { lambda: 1, w: 0.5 });
const indexLam1Out = {
  lambda: indexLam1.lambda, t: indexLam1.t,
  rows: Object.fromEntries(indexLam1.rows.map((r) => [r.arm, indexRowOut(r)])),
  ranked: indexLam1.ranked.map((r) => r.arm),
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
console.log(JSON.stringify({
  grid, booked: bookedOut, indexGrid, indexLam1: indexLam1Out, oldIndexInfo,
  csv: csvOut, validationProbes, outcomesThrow,
}));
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


def _row_close(got, exp, label, tol=1e-9):
    for key in (
        "P", "W", "U", "accuracy", "errors", "unknown", "Q",
        "C_build", "C_agent", "M_build", "M_agent", "D_build", "D_agent",
        "buildMult", "agentMult", "S_build", "S_agent", "I_final", "agentRatioRaw",
    ):
        _close(got[key], exp[key], tol, label + " " + key)
    for key in ("lambda", "w", "t"):
        _close(got[key], exp[key], 1e-12, label + " " + key)
    assert got["rank"] == exp["rank"], label + " rank"
    assert got["role"] == exp["role"], label + " role"
    assert got["local_build"] == exp["local_build"], label + " local_build"
    assert got["F"] == exp["F"] and got["repeats"] == exp["repeats"], label + " shape"
    for key in ("Q_r", "S_build_r", "S_agent_r", "I_final_r", "C_build_r", "C_agent_r"):
        assert len(got[key]) == exp["repeats"], label + " " + key + " length"
        for j in range(exp["repeats"]):
            _close(got[key][j], exp[key][j], tol, label + f" {key}[{j}]")
    for key in ("S_buildRange", "S_agentRange", "I_finalRange"):
        for edge in ("min", "max"):
            _close(got[key][edge], exp[key][edge], tol, label + f" {key}.{edge}")
        assert got[key]["min"] <= got[key]["max"], label + " " + key + " ordered"
    assert got["I_finalRange"]["min"] <= got["I_final"] <= got["I_finalRange"]["max"], label + " I_final in range"
    for old_key in ("A", "B", "G", "I", "iPerRepeat", "iRange"):
        assert old_key not in got, label + " old field " + old_key


def test_memroi_index_matches_independent_python_grid():
    lb, fo, sim = _validate_files()
    node = _node_output()
    grid = node["indexGrid"]
    count = 0
    for lam in (2, 5, 10, 20):
        for w in (0.25, 0.5, 0.75):
            key = f"{lam}-{w}"
            assert key in grid, key
            got = grid[key]
            ref = _py_memroi_index(lb, fo, sim, lam, w)
            assert got["ranked"] == [r["arm"] for r in ref["ranked"]], key + " ranked"
            assert got["anchors"] == [r["arm"] for r in ref["anchors"]], key + " anchors"
            _close(got["medians"]["build"], ref["medians"]["build"], 1e-12, key + " M_build")
            _close(got["medians"]["agent"], ref["medians"]["agent"], 1e-12, key + " M_agent")
            _close(got["lambda"], ref["lambda"], 1e-12, key + " lambda")
            _close(got["w"], ref["w"], 1e-12, key + " w")
            _close(got["t"], ref["t"], 1e-12, key + " t")
            assert got["fieldsTotal"] == ref["fieldsTotal"] == 110, key + " fieldsTotal"
            assert set(got["rows"]) == set(ref["by_arm"]), key + " row arms"
            for arm, exp in ref["by_arm"].items():
                _row_close(got["rows"][arm], exp, f"{key} {arm}", 1e-9)
            count += 1
    assert count == 12
    # λ=1 is supported as a custom model setting (t=0)
    lam1 = node["indexLam1"]
    ref1 = _py_memroi_index(lb, fo, sim, 1, 0.5)
    assert lam1["lambda"] == 1 and lam1["t"] == 0, "λ=1 t=0"
    assert lam1["ranked"] == [r["arm"] for r in ref1["ranked"]], "λ=1 ranked"
    for arm, exp in ref1["by_arm"].items():
        _row_close(lam1["rows"][arm], exp, f"λ=1 {arm}", 1e-9)
    # Old index symbols/result fields removed
    assert node["oldIndexInfo"]["oldExports"] == []
    assert node["oldIndexInfo"]["oldResultKeys"] == []
    assert node["oldIndexInfo"]["oldRowFields"] == []


def test_memroi_index_control_points_per_repeat_and_lambda_w():
    node = _node_output()
    default = node["indexGrid"]["10-0.5"]
    by = default["rows"]
    _close(default["medians"]["build"], 0.29414218, 1e-9, "M_build reference")
    _close(default["medians"]["agent"], 0.02068598, 1e-9, "M_agent reference")
    _close(default["t"], 0.9, 1e-12, "t at λ=10")
    expected_order = [
        "ledgermind", "langmem", "claude_mem", "hindsight", "honcho", "reme",
        "graphiti", "mem0_oss", "letta", "memobase", "sqlite_fts5", "cognee", "supermemory",
    ]
    assert default["ranked"] == expected_order
    assert default["anchors"] == ["raw_history", "no_memory"]
    assert [by[arm]["rank"] for arm in expected_order] == list(range(1, 14))
    assert by["raw_history"]["rank"] is None and by["no_memory"]["rank"] is None
    control_i = {
        "ledgermind": 42.083, "langmem": 40.989, "claude_mem": 38.835, "hindsight": 32.846,
        "honcho": 17.176, "reme": 11.052, "graphiti": 10.030, "mem0_oss": 9.266,
        "letta": 7.780, "memobase": -2.089, "sqlite_fts5": -6.142, "cognee": -60.016,
        "supermemory": -751.512, "raw_history": 27.949, "no_memory": 0.0,
    }
    for arm, val in control_i.items():
        _close(by[arm]["I_final"], val, 0.002, arm + " control I_final")
    ctrl = {
        "ledgermind": {"S_build": 44.340, "S_agent": 39.940, "Qpct": 78.727, "buildMult": 0.776, "agentMult": 0.971},
        "langmem": {"S_build": 38.592, "S_agent": 43.534, "Qpct": 82.545},
        "claude_mem": {"S_build": 38.651, "S_agent": 39.021, "Qpct": 93.091},
        "hindsight": {"S_build": 31.557, "S_agent": 34.188, "Qpct": 55.818},
        "sqlite_fts5": {"S_build": -4.364, "S_agent": -8.644, "C_build": 0.0},
        "supermemory": {"S_build": -815.590, "S_agent": -692.468, "Qpct": -184.909},
    }
    for arm, e in ctrl.items():
        r = by[arm]
        if "S_build" in e:
            _close(r["S_build"], e["S_build"], 0.002, arm + " S_build")
        if "S_agent" in e:
            _close(r["S_agent"], e["S_agent"], 0.002, arm + " S_agent")
        if "Qpct" in e:
            _close(r["Q"] * 100, e["Qpct"], 0.002, arm + " Q%")
        if "buildMult" in e:
            _close(r["buildMult"], e["buildMult"], 0.002, arm + " buildMult")
        if "agentMult" in e:
            _close(r["agentMult"], e["agentMult"], 0.002, arm + " agentMult")
        if "C_build" in e:
            _close(r["C_build"], e["C_build"], 1e-12, arm + " C_build")
    raw = by["raw_history"]
    _close(raw["I_final"], 27.949, 0.002, "raw_history I_final")
    _close(raw["S_build"], 100.0, 1e-9, "raw_history S_build")
    _close(raw["S_agent"], 7.811, 0.002, "raw_history S_agent")
    _close(raw["Q"], 1.0, 1e-12, "raw_history Q")
    _close(raw["D_build"], 1.0, 1e-12, "raw_history D_build")
    _close(raw["D_agent"], 12.802, 0.002, "raw_history D_agent")
    nomem = by["no_memory"]
    assert nomem["I_final"] == 0.0 and nomem["S_build"] == 0.0 and nomem["S_agent"] == 0.0 and nomem["Q"] == 0.0
    assert by["sqlite_fts5"]["local_build"] is True and by["sqlite_fts5"]["C_build"] == 0.0
    _close(by["raw_history"]["agentRatioRaw"], 1.0, 1e-12, "raw_history % of raw")
    # raw_history w behaviour and no_memory = 0 any w
    for w, expected in ((0.25, 52.867), (0.5, 27.949), (0.75, 14.776)):
        grid = node["indexGrid"][f"10-{w}"]["rows"]
        _close(grid["raw_history"]["I_final"], expected, 0.002, f"raw_history w={w}")
        assert grid["no_memory"]["I_final"] == 0.0, f"no_memory 0 w={w}"
    # λ effects
    for lam, expected in ((2, 6.397), (5, -215.77), (10, -751.512), (20, -1822.99)):
        _close(node["indexGrid"][f"{lam}-0.5"]["rows"]["supermemory"]["I_final"], expected, 0.05, f"supermemory λ={lam}")
    assert node["indexGrid"]["2-0.5"]["rows"]["supermemory"]["I_final"] > 0, "supermemory positive at λ=2"
    assert node["indexGrid"]["20-0.5"]["ranked"][0] == "claude_mem", "λ=20 top-1 claude_mem"
    _close(node["indexGrid"]["20-0.5"]["rows"]["claude_mem"]["I_final"], 36.56, 0.01, "λ=20 claude_mem")
    _close(node["indexGrid"]["20-0.5"]["rows"]["ledgermind"]["I_final"], 31.39, 0.01, "λ=20 ledgermind")
    # Per-repeat top-4 statistics (sample SD), headline from mean fields
    per_repeat = {
        "ledgermind": {
            "S_build": (39.488, 44.338, 50.724, 4.514),
            "S_agent": (34.906, 39.945, 44.185, 3.956),
            "I_final": (37.127, 42.080, 47.342, 4.171),
        },
        "langmem": {
            "S_build": (36.904, 38.582, 41.581, 2.016),
            "S_agent": (40.096, 43.552, 47.259, 2.835),
            "I_final": (38.467, 40.990, 44.329, 2.384),
        },
        "claude_mem": {
            "S_build": (36.846, 38.654, 41.111, 1.973),
            "S_agent": (35.759, 39.068, 41.957, 2.728),
            "I_final": (36.405, 38.858, 41.532, 2.320),
        },
        "hindsight": {
            "S_build": (26.925, 31.557, 38.264, 4.694),
            "S_agent": (28.629, 34.226, 41.655, 5.375),
            "I_final": (27.764, 32.864, 39.924, 5.021),
        },
    }
    for arm, stats in per_repeat.items():
        r = by[arm]
        for key, arr_key in (("S_build", "S_build_r"), ("S_agent", "S_agent_r"), ("I_final", "I_final_r")):
            vals = r[arr_key]
            lo, mean, hi, sd = stats[key]
            _close(min(vals), lo, 0.005, f"{arm} {key} min")
            _close(sum(vals) / len(vals), mean, 0.005, f"{arm} {key} mean")
            _close(max(vals), hi, 0.005, f"{arm} {key} max")
            _close(statistics.stdev(vals), sd, 0.005, f"{arm} {key} sample SD")
    led = by["ledgermind"]
    assert abs(sum(led["I_final_r"]) / 5 - led["I_final"]) > 1e-4, "headline is not mean(I_final_r)"
    _close(led["I_final"], 42.083, 0.002, "headline ledgermind from mean fields")
    def _ov(a, b):
        return a["min"] <= b["max"] and b["min"] <= a["max"]
    rl, rg, rc = (
        by["ledgermind"]["I_finalRange"],
        by["langmem"]["I_finalRange"],
        by["claude_mem"]["I_finalRange"],
    )
    assert _ov(rl, rg) and _ov(rl, rc) and _ov(rg, rc), "top-3 ranges overlap"
    assert _ov(by["hindsight"]["I_finalRange"], rc), "hindsight range overlaps claude_mem range"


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
