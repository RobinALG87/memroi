"""Space gates: raw data hashes, static text gates, independent index cross-check."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _validate_files():
    lb = _load("leaderboard.json")
    fo = _load("field-outcomes.json")
    sim = _load("cost-simulated.json")
    return lb, fo, sim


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


def test_no_old_roi_lexicon_in_space_files_or_readme():
    texts = _space_texts()
    patterns = [
        r"\bROI\b",
        r"\bpayback\b",
        r"\bN\*",
        r"λ\*",
        r"\bCPCF\b",
        r"\bbooked\b",
        r"\bLayer 1\b",
        r"\bk\s*=\s*1",
        r"cost stack",
        r"cost per use",
        r"first run",
        r"reuse horizon",
        r"\btriangle\b",
        r"\bsensitivity\b",
        r"economic model",
        r"ROI lens",
        r"\bC_R\(k\)",
        r"\bV\(k\)",
        r"Δ\$",
        r"ROI@",
    ]
    for name, text in texts.items():
        # The legacy storage key is the single permitted historical roi token.
        cleaned = text.replace("memroi-roi-lambda", "")
        for pat in patterns:
            assert not re.search(pat, cleaned, re.I if pat == r"\bROI\b" else 0), (
                f"{name}: old lexicon {pat}"
            )


def test_required_space_texts_and_structure():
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
        "build cost",
        "agent cost",
        "normalised",
        "local build",
        "local build (no API charge)",
        "opencode/deepseek-v4.1-flash",
        "658 judged field rows",
        "451 judge upgrades",
        "207 judge refusals",
        "language model",
        "not by a human",
        "not a human judge audit",
        "comparable",
        "reproducible",
        "empty cache",
        "tools/cost_snapshot.py",
        "summary v4",
        "derived snapshot",
        "human judge audit",
        "simulated empty-cache prices",
        "cold-start prefix-cache simulation",
        "judge excluded",
        "memroi/memroi-benchmark",
        "2026-12-15",
        "manual_fields_correct_mean",
        "5 repeats",
        # three-index tokens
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
        "Two independent planes",
        "Planes",
        "descending (best left)",
        "sorted by S_build descending (best left)",
        "sorted by S_agent descending (best left)",
        "I_final rank",
        "P + W + U = 110",
    ]
    for token in required:
        assert token.lower() in combined.lower(), token
    # Removed old-verdict / pre-index wording must stay gone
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
    # Exactly four sections with the new numbering and headings
    assert re.findall(r'<section id="([^"]+)"', html) == [
        "memroi-index",
        "verdict",
        "method",
        "data",
    ]
    for heading in [
        '<span class="sec-no">01</span>Main ranking — MemROI Index',
        '<span class="sec-no">02</span>Two independent planes — Build and Agent efficiency',
        '<span class="sec-no">03</span>Method',
        '<span class="sec-no">04</span>Data &amp; links',
    ]:
        assert heading in html, heading
    # Old layers/ROI sections and controls are gone from HTML (and JS cleanup)
    for ident in [
        "why",
        "robustness",
        "layers",
        "horizon-n",
        "agent-price",
        "agent-price-readout",
        "view-csv-btn",
        "method-example",
        "controls-summary-03",
        "count-all",
        "count-builtin",
        "count-external",
        "triangle-body",
        "triangle-table",
        "perf-body",
        "cost-body",
        "cost-stack",
        "roi-bars",
        "roi-curves",
        "lambda-body",
        "nstar-body",
        "spread-body",
        "booked-body",
    ]:
        assert f'id="{ident}"' not in html, ident
    for attr in [
        "data-filter",
        "data-horizon-preset",
        "data-agent-preset",
        "data-sortbtn",
        "data-expand",
        'data-lambda-preset="1"',
    ]:
        assert attr not in html, attr
    # Visible §01/§02 markup and the first screen (hero + controls) carry no dollars
    index_html = html[
        html.index('<section id="memroi-index"') : html.index('<section id="verdict"')
    ]
    planes_html = html[
        html.index('<section id="verdict"') : html.index('<section id="method"')
    ]
    controls_html = html[
        html.index('<div class="controls-wrap"') : html.index(
            '<section id="memroi-index"'
        )
    ]
    hero_html = html[
        html.index('<section class="hero"') : html.index(
            "</section>", html.index('<section class="hero"')
        )
    ]
    assert "$" not in index_html, "visible dollar in §01 markup"
    assert "$" not in planes_html, "visible dollar in §02 markup"
    assert "$" not in controls_html, "visible dollar in controls/caption"
    assert "$" not in hero_html, "visible dollar in hero"
    assert 'id="index-raw"' in html and "Raw data (simulated costs, 5 repeats)" in html
    assert 'id="index-raw"' in html and "<details" in html
    # Required anchors and controls
    for anchor in [
        'id="memroi-index"',
        'id="verdict"',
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
        'id="index-w-readout"',
        'id="error-penalty-lambda"',
        'id="controls-scenario"',
        'id="controls-caption"',
    ]:
        assert anchor in html, anchor
    for href in [
        'href="#memroi-index"',
        'href="#verdict"',
        'href="#method"',
        'href="#data"',
    ]:
        assert href in html, href
    assert 'href="#why"' not in html and 'href="#robustness"' not in html
    nav_match = re.search(r'<nav class="masthead-nav"[^>]*>(.*?)</nav>', html, re.S)
    assert nav_match, "masthead nav missing"
    nav = nav_match.group(1)
    nav_order = [
        'href="#memroi-index"',
        'href="#verdict"',
        'href="#method"',
        'href="#data"',
    ]
    positions = [nav.index(item) for item in nav_order]
    assert positions == sorted(positions), "nav order"
    for label in [">Index<", ">Planes<", ">Method<", ">Data<"]:
        assert label in nav, label
    assert ">Why<" not in nav and ">Robustness<" not in nav
    assert ">Verdict<" not in nav
    # Plane chart containers declare independent descending sort
    assert (
        'id="plane-build-chart" class="plane-chart" role="list" data-sort-key="S_build" data-sort-dir="desc"'
        in html
    )
    assert (
        'id="plane-agent-chart" class="plane-chart" role="list" data-sort-key="S_agent" data-sort-dir="desc"'
        in html
    )
    assert "sorted by S_build descending (best left)" in html
    assert "sorted by S_agent descending (best left)" in html
    # Main table columns in exact order
    table_start = html.index('<table id="index-table"')
    table_head = html[table_start : html.index("</thead>", table_start)]
    columns = [
        "Rank",
        "Arm",
        "MemROI Index (I_final)",
        "Build Index (S_build)",
        "Agent Index (S_agent)",
        "Accuracy %",
        "Errors %",
        "Unknown %",
        "Q %",
        "Build (×median)",
        "Agent (×median)",
        "% of raw",
    ]
    positions = [table_head.index(col) for col in columns]
    assert positions == sorted(positions), "index table column order"
    assert table_head.count("data-index-sortbtn=") == 12
    # Controls: λ presets 2/5/10/20 (no preset 1), custom input min=1, w presets, t readout
    for lam in ("2", "5", "10", "20"):
        assert f'data-lambda-preset="{lam}"' in html, lam
    assert 'data-lambda-preset="1"' not in html
    lambda_input = html[
        html.index('id="error-penalty-lambda"') : html.index(
            ">", html.index('id="error-penalty-lambda"')
        )
    ]
    assert 'min="1"' in lambda_input
    for w in ("0.5", "0.75", "0.25"):
        assert f'data-w-preset="{w}"' in html, w
    for label in ("Balanced 50/50", "Expensive agent 25/75", "Build-heavy 75/25"):
        assert label in html, label
    assert "t = 1 − 1/λ" in html and "90%" in html
    assert "w = 0.50" in html
    # Controls state and localStorage migration contract
    assert 'LAMBDA_STORAGE_KEY = "memroi-index-lambda"' in app
    assert 'LEGACY_LAMBDA_STORAGE_KEY = "memroi-roi-lambda"' in app
    assert "localStorage.setItem(LAMBDA_STORAGE_KEY" in app
    assert "localStorage.getItem(LAMBDA_STORAGE_KEY)" in app
    assert "localStorage.getItem(LEGACY_LAMBDA_STORAGE_KEY)" in app
    assert "memroi-index-w" in app
    assert "function clampHorizon" not in app
    assert "function clampLambda(raw)" in app
    assert "function clampW(raw)" in app
    for old in [
        "syncHorizonControls",
        "applyHorizon",
        "syncAgentControls",
        "applyAgentPrice",
        "downloadViewCsv",
        "csvView",
        "view-csv-btn",
        "horizon-n",
        "agent-price",
        "clampAgentPrice",
        "storedHorizon",
        "storedAgentPrice",
    ]:
        assert old not in app, old
    assert (
        "state.index = MODEL.memroiIndex(state.data, state.outcomes, state.simulated, { lambda: state.lambdaErr, w: state.w })"
        in app
    )
    # Model exports and removal of the old ROI layer
    assert "function sortPlaneRows(rows, key, dir)" in model
    assert 'dir === undefined ? "desc" : dir' in model
    assert 'key !== "S_build" && key !== "S_agent"' in model
    for old in [
        "LAYER1",
        "LAMBDA_AXIS",
        "baselineOf",
        "bookedBaselineOf",
        "ceilNStar",
        "perRepeatSpread",
        "perRepeatRoi",
        "deriveArm",
        "deriveArms",
        "bookedComparison",
        "lambdaSensitivity",
        "verdictKind",
        "verdictText",
        "csvCell",
        "csvView",
    ]:
        assert old not in model, old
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
    col_seg = app[
        app.index("function indexColHtml(r, scale)") : app.index(
            "function indexChartHtml(idx)"
        )
    ]
    assert "fmtMoney" not in col_seg
    row_seg = app[
        app.index("function indexRowHtml(r)") : app.index("function renderIndexTable()")
    ]
    assert "fmtMoney" not in row_seg
    ref_seg = app[
        app.index("function indexRefRowHtml(r)") : app.index(
            "function renderIndexReferences()"
        )
    ]
    assert "fmtMoney" not in ref_seg
    raw_seg = app[
        app.index("function renderIndexRaw()") : app.index("function renderIndex()")
    ]
    assert "fmtMoney" in raw_seg and "Raw data (simulated costs, 5 repeats)" in html
    # Tooltip/aria include raw dollars, formulas, repeats, λ/w/t, cold-start, judge excluded, local build
    tip_seg = app[
        app.index("function indexTip(r, reference, mode)") : app.index(
            "function indexAria(r, reference, mode)"
        )
    ]
    aria_seg = app[
        app.index("function indexAria(r, reference, mode)") : app.index(
            "function indexColHtml(r, scale)"
        )
    ]
    for seg, name in ((tip_seg, "indexTip"), (aria_seg, "indexAria")):
        for token in [
            "C_build",
            "C_agent",
            "M_build",
            "M_agent",
            "D_build",
            "D_agent",
            "S_build",
            "S_agent",
            "I_final",
            "Q",
            "P",
            "W",
            "U",
            "not a confidence interval",
            "5-repeat",
            "min–max",
        ]:
            assert token in seg, name + " missing " + token
    for token in [
        "fmtMoney",
        "cold-start prefix-cache simulation",
        "judge excluded",
        "local build (no API charge)",
    ]:
        assert token in tip_seg or token in aria_seg, token
    assert "k=1" not in tip_seg and "k = 1×" not in tip_seg
    assert "k=1" not in aria_seg and "k = 1×" not in aria_seg
    # Visible controls readouts/scenario must not carry dollar amounts (they sit in the sticky panel)
    scenario_start = app.index(
        'const scenario = document.getElementById("controls-scenario")'
    )
    scenario_end = app.index("updateStickyMetrics();", scenario_start)
    scenario_seg = app[scenario_start:scenario_end]
    assert "fmtMoney" not in scenario_seg and "$" not in scenario_seg, (
        "controls-scenario dollar leak"
    )
    assert (
        "simulated empty-cache prices" in scenario_seg
        and "judge excluded" in scenario_seg
    )
    assert "N=" not in scenario_seg and "k=" not in scenario_seg
    # λ/w readouts are visible (not hidden by .index-controls > .caption)
    assert ".index-controls > .caption { display: none; }" in style
    assert re.search(
        r"\.index-controls\s*>\s*#lambda-readout[^{]*\{[^}]*display:\s*inline", style
    ), "lambda-readout must be visible"
    assert re.search(
        r"\.index-controls\s*>\s*#index-w-readout[^{]*\{[^}]*display:\s*inline", style
    ), "index-w-readout must be visible"
    assert 'class="index-controls"' in html
    assert 'class="index-input"' in html
    assert 'class="index-label"' in html
    for old_cls in (
        ".horizon-controls",
        ".horizon-input",
        ".horizon-label",
        "horizon-controls",
        "horizon-input",
        "horizon-label",
    ):
        assert old_cls not in html, old_cls
        assert old_cls not in style, old_cls
        assert old_cls not in app, old_cls
    assert ".panels" not in style
    assert "HF_DATASET" not in app and "const GH =" not in app
    assert "function setArmVars" not in app
    # storedLambda: a present but invalid new key must not fall back to legacy
    stored_seg = app[
        app.index("function storedLambda()") : app.index("function clampW(raw)")
    ]
    assert "const rawCurrent = localStorage.getItem(LAMBDA_STORAGE_KEY)" in stored_seg
    assert stored_seg.index("const rawCurrent") < stored_seg.index(
        "if (rawCurrent !== null)"
    )
    assert stored_seg.index("if (rawCurrent !== null)") < stored_seg.index(
        "const rawLegacy"
    )
    assert 'localStorage.setItem(LAMBDA_STORAGE_KEY, "10")' in stored_seg
    assert "localStorage.setItem(LAMBDA_STORAGE_KEY, String(legacy))" in stored_seg
    assert "rawCurrent !== null" in stored_seg and "rawLegacy !== null" in stored_seg
    assert (
        "function updateLambdaReadout()" in app and "function updateWReadout()" in app
    )
    # §02 plane tooltips use plane-specific cap/ranges and do not duplicate the I_final cap block
    plane_tip_seg = app[
        app.index("function planeTip(r, plane)") : app.index(
            "function planeAria(r, plane)"
        )
    ]
    plane_aria_seg = app[
        app.index("function planeAria(r, plane)") : app.index(
            "function planeColHtml(r, plane, scale)"
        )
    ]
    assert "indexTip(r, false, plane)" in plane_tip_seg
    assert "indexAria(r, false, plane)" in plane_aria_seg
    assert "exact I_final" in tip_seg and "exact I_final" in aria_seg
    assert "if (!planeKey && (r.I_final < -10 || r.I_finalRange.min < -10))" in tip_seg
    assert "(!planeKey && (r.I_final < -10 || r.I_finalRange.min < -10))" in aria_seg
    assert "if (!planeKey)" in tip_seg and "I_final_r (5 repeats)" in tip_seg
    assert "I_final rank" in plane_tip_seg and "I_final rank" in app
    assert "sorted by " in plane_tip_seg and "descending (best left)" in plane_tip_seg
    assert "sorted by " in plane_aria_seg and "descending (best left)" in plane_aria_seg
    # Sorting and synchronous hover highlight
    assert 'indexSortKey: "I_final"' in app and "indexSortDir: -1" in app
    assert "aria-sort" in app
    assert "state.indexSortKey" in app and "state.indexSortDir" in app
    assert "is-hot" in style and "is-hot" in app
    for evt in ("mouseover", "mouseout", "focusin", "focusout"):
        assert evt in app, evt
    # §02 independent plane sort wiring
    plane_chart_seg = app[
        app.index("function planeChartHtml(idx, plane)") : app.index(
            "function renderPlanes()"
        )
    ]
    assert 'MODEL.sortPlaneRows(idx.ranked, key, "desc")' in plane_chart_seg
    assert 'const key = plane === "build" ? "S_build" : "S_agent";' in app
    assert "idx.ranked.map" not in plane_chart_seg
    assert (
        'data-sort-key="' in plane_chart_seg
        and 'data-sort-dir="desc"' in plane_chart_seg
    )
    plane_col_seg = app[
        app.index("function planeColHtml(r, plane, scale)") : app.index(
            "function planeChartHtml(idx, plane)"
        )
    ]
    assert "index-rank" not in plane_col_seg and "r.rank" not in plane_col_seg
    assert 'setAttribute("data-sort-key", "S_build")' in app
    assert 'setAttribute("data-sort-key", "S_agent")' in app
    assert 'setAttribute("data-sort-dir", "desc")' in app
    # Controls moved after Hero and before §01
    hero_end = html.index("</section>", html.index('<section class="hero"'))
    controls_pos = html.index('id="controls-panel"')
    index_pos = html.index('id="memroi-index"')
    assert hero_end < controls_pos < index_pos, (
        "controls panel position after Hero before §01"
    )
    # §01 rows inherit per-arm colours from ARM_META
    assert (
        'if (x.hue == null && x.lightL == null && typeof x.arm === "string") return meta(x.arm);'
        in app
    )
    # Error cleanup clears only new §01/§02 containers
    empty_error = app[
        app.index("function ensureDynamicEmptyOnError()") : app.index(
            "Promise.allSettled(["
        )
    ]
    for ident in [
        "index-chart",
        "index-references",
        "index-ranges",
        "index-table-body",
        "index-caption",
        "index-raw-body",
        "plane-build-chart",
        "plane-agent-chart",
        "plane-summary",
    ]:
        assert f'"{ident}"' in empty_error, ident
    for old_ident in [
        "triangle-body",
        "perf-body",
        "cost-body",
        "lambda-body",
        "nstar-body",
        "spread-body",
        "booked-body",
        "roi-bars",
        "roi-curves",
        "cost-stack",
        "method-example",
    ]:
        assert old_ident not in empty_error, old_ident
    assert "state.index = null" in empty_error
    assert "method-example" not in app
    for notice in [
        'id="load-error"',
        'id="field-outcomes-error"',
        'id="cost-simulated-error"',
    ]:
        assert notice in html, notice
    assert "state.fieldOutcomes" not in app and "state.rows" not in app
    assert "baselineCheck" in app and "function baselineCheck(lb, outcomes, sim)" in app
    # CSS required classes and responsive layout
    for token in [
        ".index-col",
        ".index-bar",
        ".index-whisker",
        ".index-table",
        ".index-chart-wrap",
        ".index-cap-break",
        ".index-ref-line",
        ".index-zero-line",
        ".index-raw-details",
        ".plane-grid",
        ".plane-panel",
        ".plane-col",
        ".plane-bar",
        ".plane-whisker",
        ".is-hot",
        "repeat(2, minmax(0, 1fr))",
        "overflow-x: auto",
        ".controls-wrap",
        ".segmented",
        ".layer-fixed",
        ".shape-legend",
        ".table-scroll",
        ".sort-arrow",
        ".arm-id",
        ".arm-badge",
        ".tooltip",
        ".method-list",
        ".limitations",
        ".data-grid",
        ".site-footer",
    ]:
        assert token in style, token
    for old_sel in [
        ".reference-strip",
        ".econ-panels",
        ".rank-panels",
        ".arm-fill",
        ".svg-fill",
        ".svg-stroke",
        ".bars",
        ".bar-row",
        ".roi-chart",
        ".rank-table",
        ".board-panel",
        ".expand-btn",
        ".detail-card",
        ".repeat-card",
        ".econ-defs",
        ".sens-table",
        ".triangle-table",
        ".booked-table",
        ".layers",
        ".controls-download",
        ".legend-swatch",
        ".plane-col-label .index-rank",
    ]:
        assert old_sel not in style, old_sel
    assert ".verdict-table" not in style and ".defs" not in style
    # Script order and required source/provenance text
    assert html.index('src="assets/model.js"') < html.index('src="assets/app.js"')
    assert "source_runs" in combined and "repeat_ids" in combined
    assert "cold-start prefix-cache simulation" in html
    assert "λ = 1/(1−t)" in html
    assert "median normalisation" in html.lower()
    assert "editorial" in html.lower()
    assert "visual" in html.lower() and "cap" in html.lower()
    # Method/README: links kept, old economic sources removed
    for link in [
        "docs/EVALUATION_INTEGRITY.md",
        "GOVERNANCE.md",
        "tools/cost_snapshot.py",
        "https://github.com/sl4m3/memroi",
        "memroi-benchmark",
    ]:
        assert link in html, link
    for gone in [
        "Zellinger",
        "DolphinBench",
        "2507.03834",
        "2609.24971",
        "Incremental_cost-effectiveness_ratio",
        "Cost-effectiveness_analysis",
        "Economic model sources",
    ]:
        assert gone not in html, gone
        assert gone not in readme, gone
    # README structure: exactly four sections, controls λ/w, no old ROI formulas
    for heading in [
        "01 Main ranking — MemROI Index",
        "02 Two independent planes — Build and Agent efficiency",
        "03 Method",
        "04 Data & links",
    ]:
        assert heading in readme, heading
    readme_flat = re.sub(r"\s+", " ", readme)
    for token in [
        "sorted independently by its own index descending (best left first)",
        "Build Efficiency by `S_build` descending and Agent Efficiency by",
        "tie-break",
        "memroi-index-lambda",
        "memroi-index-w",
        "legacy key `memroi-roi-lambda`",
        "three dimensionless MemROI indices",
        "cold-start prefix-cache simulation",
        "judge excluded",
        "not a human judge audit",
        "658 judged field rows",
        "memroi/memroi-benchmark",
        "Apache-2.0",
        "CC BY 4.0",
    ]:
        assert token in readme_flat, token
    assert "03 Why" not in readme and "04 Robustness" not in readme
    assert "Booked vs simulated" not in readme
    assert "θ" not in readme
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
            qr = (
                fields - o["unknown_per_repeat"][j] - lam * o["incorrect_per_repeat"][j]
            ) / fields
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


def _close(a, b, tol, label):
    if a is None or b is None:
        assert a is None and b is None, f"{label}: got {a!r}, expected {b!r}"
        return
    assert abs(float(a) - float(b)) <= tol, (
        f"{label}: got {a!r}, expected {b!r} (tol {tol})"
    )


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
const badFo = JSON.parse(JSON.stringify(fo));
badFo.arms[0].correct_mean += 1;
let outcomesThrow = false;
try { M.validateOutcomes(lb, badFo); } catch (e) { outcomesThrow = true; }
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
const indexLam1 = M.memroiIndex(lb, outcomes, sim, { lambda: 1, w: 0.5 });
const indexLam1Out = {
  lambda: indexLam1.lambda, t: indexLam1.t,
  rows: Object.fromEntries(indexLam1.rows.map((r) => [r.arm, indexRowOut(r)])),
  ranked: indexLam1.ranked.map((r) => r.arm),
};
const removedModelExports = [
  "LAYER1", "LAMBDA_AXIS", "baselineOf", "bookedBaselineOf", "ceilNStar",
  "perRepeatSpread", "perRepeatRoi", "deriveArm", "deriveArms", "bookedComparison",
  "lambdaSensitivity", "verdictKind", "verdictText", "csvCell", "csvView",
].filter((k) => k in M);
const oldIndexInfo = {
  oldExports: ["lowerIsBetterScore", "lowerIsBetterRepeatScore", "INDEX_RANGE_ZERO_SCORE"].filter((k) => k in M),
  oldResultKeys: ["ranges", "weights", "reference"].filter((k) => k in indexDefaultFull),
  oldRowFields: ["A", "B", "G", "I", "iPerRepeat", "iRange"].filter((k) => k in indexDefaultFull.rows[0]),
  removedModelExports,
};
const planeRows = indexDefaultFull.ranked;
const planeSort = {};
for (const key of ["S_build", "S_agent"]) {
  for (const dir of ["desc", "asc"]) {
    planeSort[key + "-" + dir] = M.sortPlaneRows(planeRows, key, dir).map((r) => r.arm);
  }
}
planeSort["build-default"] = M.sortPlaneRows(planeRows, "S_build").map((r) => r.arm);
const planeInputSnapshot = planeRows.map((r) => r.arm).join(",");
M.sortPlaneRows(planeRows, "S_build", "desc");
planeSort["input-preserved"] = planeRows.map((r) => r.arm).join(",") === planeInputSnapshot;
planeSort["returns-new-array"] = M.sortPlaneRows(planeRows, "S_build") !== planeRows;
const emptyInput = [];
const emptyOut = M.sortPlaneRows(emptyInput, "S_build");
planeSort["empty"] = Array.isArray(emptyOut) && emptyOut.length === 0 && emptyOut !== emptyInput;
const tieRows = [
  { arm: "b", S_build: 10, S_agent: 1, I_final: 99, rank: 3 },
  { arm: "a", S_build: 10, S_agent: 1, I_final: -99, rank: 12 },
  { arm: "c", S_build: 20, S_agent: 1, I_final: 0, rank: 7 },
];
planeSort["tie-desc"] = M.sortPlaneRows(tieRows, "S_build", "desc").map((r) => r.arm);
planeSort["tie-asc"] = M.sortPlaneRows(tieRows, "S_build", "asc").map((r) => r.arm);
function planeThrows(fn) {
  try { fn(); return false; } catch (e) { return /^sortPlaneRows:/.test(String(e.message)); }
}
planeSort["errors"] = {
  non_array: planeThrows(() => M.sortPlaneRows(null, "S_build")),
  bad_key: planeThrows(() => M.sortPlaneRows(planeRows, "I_final")),
  bad_dir: planeThrows(() => M.sortPlaneRows(planeRows, "S_build", "sideways")),
  nan_value: planeThrows(() => M.sortPlaneRows([{ arm: "a", S_build: NaN }], "S_build")),
  infinity_value: planeThrows(() => M.sortPlaneRows([{ arm: "a", S_build: Infinity }], "S_build")),
  missing_arm: planeThrows(() => M.sortPlaneRows([{ S_build: 1 }], "S_build")),
  non_object: planeThrows(() => M.sortPlaneRows([42], "S_build")),
};
console.log(JSON.stringify({
  indexGrid, indexLam1: indexLam1Out, oldIndexInfo, planeSort,
  validationProbes, outcomesThrow,
}));
"""


@lru_cache(maxsize=1)
def _node_output():
    node = shutil.which("node")
    assert node, "node is required for the leaderboard model cross-check"
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            NODE_SCRIPT,
            str(ASSETS / "model.js"),
            str(DATA),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stderr + result.stdout
    return json.loads(result.stdout)


def _row_close(got, exp, label, tol=1e-9):
    for key in (
        "P",
        "W",
        "U",
        "accuracy",
        "errors",
        "unknown",
        "Q",
        "C_build",
        "C_agent",
        "M_build",
        "M_agent",
        "D_build",
        "D_agent",
        "buildMult",
        "agentMult",
        "S_build",
        "S_agent",
        "I_final",
        "agentRatioRaw",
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
    assert got["I_finalRange"]["min"] <= got["I_final"] <= got["I_finalRange"]["max"], (
        label + " I_final in range"
    )
    for old_key in ("A", "B", "G", "I", "iPerRepeat", "iRange"):
        assert old_key not in got, label + " old field " + old_key


def test_plane_sort_matches_independent_python():
    lb, fo, sim = _validate_files()
    node = _node_output()
    plane_sort = node["planeSort"]
    ref = _py_memroi_index(lb, fo, sim)
    rows = ref["ranked"]
    for key in ("S_build", "S_agent"):
        for direction in ("desc", "asc"):
            ordered = sorted(rows, key=lambda r: r["arm"])
            ordered.sort(key=lambda r: r[key], reverse=(direction == "desc"))
            expected = [r["arm"] for r in ordered]
            assert plane_sort[f"{key}-{direction}"] == expected, f"{key} {direction}"
        assert plane_sort[f"{key}-desc"][0] == (
            "ledgermind" if key == "S_build" else "langmem"
        )
        assert plane_sort[f"{key}-desc"][-1] == "supermemory"
        assert plane_sort[f"{key}-desc"] != [r["arm"] for r in rows], (
            f"{key} differs from I_final order"
        )
    assert plane_sort["build-default"] == plane_sort["S_build-desc"]
    assert plane_sort["input-preserved"] is True
    assert plane_sort["returns-new-array"] is True
    assert plane_sort["empty"] is True
    assert plane_sort["tie-desc"] == ["c", "a", "b"]
    assert plane_sort["tie-asc"] == ["a", "b", "c"]
    for name, did_throw in plane_sort["errors"].items():
        assert did_throw, name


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
            assert got["anchors"] == [r["arm"] for r in ref["anchors"]], (
                key + " anchors"
            )
            _close(
                got["medians"]["build"],
                ref["medians"]["build"],
                1e-12,
                key + " M_build",
            )
            _close(
                got["medians"]["agent"],
                ref["medians"]["agent"],
                1e-12,
                key + " M_agent",
            )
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
    assert node["oldIndexInfo"]["removedModelExports"] == []


def test_memroi_index_control_points_per_repeat_and_lambda_w():
    node = _node_output()
    default = node["indexGrid"]["10-0.5"]
    by = default["rows"]
    _close(default["medians"]["build"], 0.29414218, 1e-9, "M_build reference")
    _close(default["medians"]["agent"], 0.02068598, 1e-9, "M_agent reference")
    _close(default["t"], 0.9, 1e-12, "t at λ=10")
    expected_order = [
        "ledgermind",
        "langmem",
        "claude_mem",
        "hindsight",
        "honcho",
        "reme",
        "graphiti",
        "mem0_oss",
        "letta",
        "memobase",
        "sqlite_fts5",
        "cognee",
        "supermemory",
    ]
    assert default["ranked"] == expected_order
    assert default["anchors"] == ["raw_history", "no_memory"]
    assert [by[arm]["rank"] for arm in expected_order] == list(range(1, 14))
    assert by["raw_history"]["rank"] is None and by["no_memory"]["rank"] is None
    control_i = {
        "ledgermind": 42.083,
        "langmem": 40.989,
        "claude_mem": 38.835,
        "hindsight": 32.846,
        "honcho": 17.176,
        "reme": 11.052,
        "graphiti": 10.030,
        "mem0_oss": 9.266,
        "letta": 7.780,
        "memobase": -2.089,
        "sqlite_fts5": -6.142,
        "cognee": -60.016,
        "supermemory": -751.512,
        "raw_history": 27.949,
        "no_memory": 0.0,
    }
    for arm, val in control_i.items():
        _close(by[arm]["I_final"], val, 0.002, arm + " control I_final")
    ctrl = {
        "ledgermind": {
            "S_build": 44.340,
            "S_agent": 39.940,
            "Qpct": 78.727,
            "buildMult": 0.776,
            "agentMult": 0.971,
        },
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
    assert (
        nomem["I_final"] == 0.0
        and nomem["S_build"] == 0.0
        and nomem["S_agent"] == 0.0
        and nomem["Q"] == 0.0
    )
    assert (
        by["sqlite_fts5"]["local_build"] is True and by["sqlite_fts5"]["C_build"] == 0.0
    )
    _close(by["raw_history"]["agentRatioRaw"], 1.0, 1e-12, "raw_history % of raw")
    # raw_history w behaviour and no_memory = 0 any w
    for w, expected in ((0.25, 52.867), (0.5, 27.949), (0.75, 14.776)):
        grid = node["indexGrid"][f"10-{w}"]["rows"]
        _close(grid["raw_history"]["I_final"], expected, 0.002, f"raw_history w={w}")
        assert grid["no_memory"]["I_final"] == 0.0, f"no_memory 0 w={w}"
    # λ effects
    for lam, expected in ((2, 6.397), (5, -215.77), (10, -751.512), (20, -1822.99)):
        _close(
            node["indexGrid"][f"{lam}-0.5"]["rows"]["supermemory"]["I_final"],
            expected,
            0.05,
            f"supermemory λ={lam}",
        )
    assert node["indexGrid"]["2-0.5"]["rows"]["supermemory"]["I_final"] > 0, (
        "supermemory positive at λ=2"
    )
    assert node["indexGrid"]["20-0.5"]["ranked"][0] == "claude_mem", (
        "λ=20 top-1 claude_mem"
    )
    _close(
        node["indexGrid"]["20-0.5"]["rows"]["claude_mem"]["I_final"],
        36.56,
        0.01,
        "λ=20 claude_mem",
    )
    _close(
        node["indexGrid"]["20-0.5"]["rows"]["ledgermind"]["I_final"],
        31.39,
        0.01,
        "λ=20 ledgermind",
    )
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
        for key, arr_key in (
            ("S_build", "S_build_r"),
            ("S_agent", "S_agent_r"),
            ("I_final", "I_final_r"),
        ):
            vals = r[arr_key]
            lo, mean, hi, sd = stats[key]
            _close(min(vals), lo, 0.005, f"{arm} {key} min")
            _close(sum(vals) / len(vals), mean, 0.005, f"{arm} {key} mean")
            _close(max(vals), hi, 0.005, f"{arm} {key} max")
            _close(statistics.stdev(vals), sd, 0.005, f"{arm} {key} sample SD")
    led = by["ledgermind"]
    assert abs(sum(led["I_final_r"]) / 5 - led["I_final"]) > 1e-4, (
        "headline is not mean(I_final_r)"
    )
    _close(led["I_final"], 42.083, 0.002, "headline ledgermind from mean fields")

    def _ov(a, b):
        return a["min"] <= b["max"] and b["min"] <= a["max"]

    rl, rg, rc = (
        by["ledgermind"]["I_finalRange"],
        by["langmem"]["I_finalRange"],
        by["claude_mem"]["I_finalRange"],
    )
    assert _ov(rl, rg) and _ov(rl, rc) and _ov(rg, rc), "top-3 ranges overlap"
    assert _ov(by["hindsight"]["I_finalRange"], rc), (
        "hindsight range overlaps claude_mem range"
    )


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
