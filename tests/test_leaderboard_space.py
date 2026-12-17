"""Space gates: pinned Space data hashes, static text gates, independent index cross-check."""

from __future__ import annotations

import csv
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
    "leaderboard.json": "b5add1ae8d42052239fbfba0f5c21455758cfb92d1e9581e23512be0321862e8",
    "leaderboard.csv": "81232ce121b1196849c809c3455e3c8d5200cac7860e6f91ef9ef15c4b63f688",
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


def test_space_data_files_match_pinned_sha256():
    for name, expected in EXPECTED_SHA256.items():
        assert _sha256(DATA / name) == expected, name


def test_space_leaderboard_has_no_unused_provider_cost_fields():
    lb = _load("leaderboard.json")
    json_keys = (
        "cost_usd_mean",
        "cost_usd_min",
        "cost_usd_max",
        "cost_usd_per_repeat",
        "cost_agent_usd_mean",
        "cost_judge_usd_mean",
        "memory_cost_usd_mean",
        "memory_cost_usd_per_repeat",
        "cost_per_correct_field_usd",
    )
    assert len(lb["arms"]) == 15
    for arm in lb["arms"]:
        for key in json_keys:
            assert key not in arm, key
        assert "memory_cost_status" in arm
        assert isinstance(arm["memory_cost_status"], list)

    csv_keys = (
        "cost_usd_mean",
        "cost_usd_min",
        "cost_usd_max",
        "cost_agent_usd_mean",
        "cost_judge_usd_mean",
        "memory_cost_usd_mean",
        "cost_per_correct_field_usd",
    )
    with open(DATA / "leaderboard.csv", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames is not None
    for key in csv_keys:
        assert key not in reader.fieldnames, key
    assert "memory_cost_status" in reader.fieldnames
    assert len(rows) == 15
    assert [row["arm"] for row in rows] == [arm["arm"] for arm in lb["arms"]]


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
        SPACE / "details.html",
        SPACE / "README.md",
        ASSETS / "app.js",
        ASSETS / "details.js",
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
    index_html = (SPACE / "index.html").read_text(encoding="utf-8")
    details_html = (SPACE / "details.html").read_text(encoding="utf-8")
    readme = (SPACE / "README.md").read_text(encoding="utf-8")
    app = (ASSETS / "app.js").read_text(encoding="utf-8")
    details_js = (ASSETS / "details.js").read_text(encoding="utf-8")
    model = (ASSETS / "model.js").read_text(encoding="utf-8")
    style = (ASSETS / "style.css").read_text(encoding="utf-8")
    combined = "\n".join([index_html, details_html, readme, app, details_js, model])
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
        # §03 Accuracy & cost tokens
        "03 Accuracy & cost",
        "Memory formation cost",
        "Agent work cost",
        "P / W / U",
        "$0 · local build (no API charge)",
        "5-repeat accuracy",
        "× median",
        # two-page tokens
        "Method & calculations",
        "details.html",
        "index.html",
        "Leaderboard",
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
    # Two pages: three sections on the main page, two on details, new numbering
    assert re.findall(r'<section id="([^"]+)"', index_html) == [
        "memroi-index",
        "verdict",
        "accuracy-cost",
    ]
    assert re.findall(r'<section id="([^"]+)"', details_html) == [
        "method",
        "data",
    ]
    for heading in [
        '<span class="sec-no">01</span>MemROI Index',
        '<span class="sec-no">02</span>Build &amp; Agent efficiency',
        '<span class="sec-no">03</span>Accuracy &amp; cost',
    ]:
        assert heading in index_html, heading
    for heading in [
        '<span class="sec-no">04</span>Method',
        '<span class="sec-no">05</span>Data &amp; links',
    ]:
        assert heading in details_html, heading
    for gone_heading in [
        "Main ranking",
        "Two independent planes",
        "controls-scenario",
        "index-ranges",
        "plane-summary",
        "plane-note",
        "index-axis-note",
    ]:
        assert gone_heading not in index_html, gone_heading
    assert "§03" not in details_html, "details section mentions must use §04/§05"
    # Old layers/ROI sections and controls are gone from both pages (and JS cleanup)
    for doc_name, doc in (("index.html", index_html), ("details.html", details_html)):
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
            assert f'id="{ident}"' not in doc, f"{doc_name}: {ident}"
        for attr in [
            "data-filter",
            "data-horizon-preset",
            "data-agent-preset",
            "data-sortbtn",
            "data-expand",
            'data-lambda-preset="1"',
        ]:
            assert attr not in doc, f"{doc_name}: {attr}"
    # Main page is a compact leaderboard: no Method/Data/spec/raw/assumptions/prose
    assert 'data-page="index"' in index_html
    assert 'data-page="details"' in details_html
    assert "details.html" in index_html
    assert "details.html#method" in index_html and "details.html#data" in index_html
    assert '<a href="details.html">Method &amp; data</a>' in index_html
    for forbidden in [
        'id="method"',
        'id="data"',
        'id="index-raw"',
        'id="index-raw-body"',
        'id="index-assumptions"',
        'id="verdict-assumptions"',
        'id="index-caption"',
        'id="plane-caption"',
        'id="sp-arms"',
        'id="limitations-title"',
        '<aside class="spec"',
        'class="method-list"',
        'class="limitations"',
        'class="data-grid"',
        "Canonical files live",
        "Q = (F − U − λ·W)/F",
        "D_build = 1 + C_build/M_build",
        "Limitations",
    ]:
        assert forbidden not in index_html, forbidden
    # Visible §01/§02 markup and the first screen (hero + controls + caption) carry no dollars;
    # §02 slice ends before the new §03 Accuracy & cost section.
    index_section = index_html[
        index_html.index('<section id="memroi-index"') : index_html.index(
            '<section id="verdict"'
        )
    ]
    planes_html = index_html[
        index_html.index('<section id="verdict"') : index_html.index(
            '<section id="accuracy-cost"'
        )
    ]
    accuracy_html = index_html[
        index_html.index('<section id="accuracy-cost"') : index_html.index("</main>")
    ]
    controls_html = index_html[
        index_html.index('<div class="controls-wrap"') : index_html.index(
            '<section id="memroi-index"'
        )
    ]
    hero_html = index_html[
        index_html.index('<section class="hero"') : index_html.index(
            "</section>", index_html.index('<section class="hero"')
        )
    ]
    caption_html = index_html[
        index_html.index('id="controls-caption"') : index_html.index(
            "</p>", index_html.index('id="controls-caption"')
        )
    ]
    assert "$" not in index_section, "visible dollar in §01 markup"
    assert "$" not in planes_html, "visible dollar in §02 markup"
    assert "$" not in controls_html, "visible dollar in controls/caption"
    assert "$" not in hero_html, "visible dollar in hero"
    assert "$" not in caption_html, "visible dollar in controls caption"
    assert "details.html#method" in caption_html
    assert "simulated empty-cache prices" in caption_html
    assert "judge excluded" in caption_html
    assert "Index controls — affect §01–§02" in controls_html
    caption_text = re.sub(r"<[^>]+>", "", caption_html)
    assert len(caption_text) <= 200, "controls caption must be one short line"
    # Hero: one-sentence subtitle, short snapshot facts, CTA without the old plane button
    subtitle = re.search(r'<p class="subtitle">(.*?)</p>', hero_html, re.S)
    assert subtitle, "hero subtitle missing"
    subtitle_text = re.sub(r"<[^>]+>", "", subtitle.group(1)).strip()
    assert subtitle_text.count(".") <= 1, "hero subtitle must be one sentence"
    assert len(subtitle_text) <= 160
    for token in (
        "Three indices",
        "13 memory arms",
        "simulated empty-cache costs",
        "5 repeats",
        "judge excluded",
    ):
        assert token in subtitle_text, token
    for cta in (
        ">View ranking<",
        ">Accuracy &amp; cost<",
        ">Method &amp; data<",
        ">Download snapshot CSV<",
    ):
        assert cta in hero_html, cta
    assert "Compare the planes" not in index_html
    assert "View the ranking" not in index_html
    assert "Method &amp; calculations</a>" not in hero_html
    assert (
        "13 memory arms · 658 judged rows · 5 repeats · simulated empty-cache prices"
        in hero_html
    )
    assert (
        "simulated empty-cache prices" in index_html
        and "cold-start prefix-cache simulation" in index_html
        and "judge excluded" in index_html
    )
    assert "Q = (F − U − λ·W)/F" not in caption_html
    assert "D_build" not in caption_html
    # Short section intros and compact legend/meta (no long prose or removed taxonomy)
    index_intro = re.search(r'id="index-intro">(.*?)</p>', index_html, re.S)
    verdict_intro = re.search(r'id="verdict-intro">(.*?)</p>', index_html, re.S)
    accuracy_intro = re.search(r'id="accuracy-cost-intro">(.*?)</p>', index_html, re.S)
    for match, name in (
        (index_intro, "index-intro"),
        (verdict_intro, "verdict-intro"),
        (accuracy_intro, "accuracy-cost-intro"),
    ):
        assert match, name
        text = re.sub(r"<[^>]+>", "", match.group(1))
        assert len(text) <= 240, name + " intro too long"
    assert "sorted by I_final descending" in index_intro.group(1)
    assert "not a confidence interval" in index_intro.group(1)
    assert "sorted by its own index" in verdict_intro.group(1)
    assert "sorted by accuracy descending" in accuracy_intro.group(1)
    legend_start = index_html.index('id="index-legend"')
    legend_seg = index_html[legend_start : index_html.index("</div>", legend_start)]
    for token in (
        "index-swatch-arm",
        "index-swatch-whisker",
        "raw_history",
        "no_memory = 0",
        "cap −10",
    ):
        assert token in legend_seg, token
    assert "geometric aggregate" not in legend_seg
    legend_visible = re.sub(r"<[^>]+>", "", legend_seg[legend_seg.index(">") + 1 :])
    assert len(legend_visible.strip()) <= 160
    assert (
        '<span class="caption" id="plane-build-meta">sorted by S_build descending (best left)</span>'
        in index_html
    )
    assert (
        '<span class="caption" id="plane-agent-meta">sorted by S_agent descending (best left)</span>'
        in index_html
    )
    assert 'id="plane-build-meta">λ' not in index_html
    assert 'id="plane-agent-meta">λ' not in index_html
    # Required anchors, notices and controls on the main page
    for anchor in [
        'id="memroi-index"',
        'id="verdict"',
        'id="accuracy-cost"',
        'id="index-title"',
        'id="index-intro"',
        'id="index-chart"',
        'id="index-legend"',
        'id="index-references"',
        'id="index-table"',
        'id="index-table-body"',
        'id="plane-build-chart"',
        'id="plane-agent-chart"',
        'id="plane-build-title"',
        'id="plane-agent-title"',
        'id="plane-build-meta"',
        'id="plane-agent-meta"',
        'id="verdict-title"',
        'id="verdict-intro"',
        'id="accuracy-cost-title"',
        'id="accuracy-cost-intro"',
        'id="accuracy-cost-caption"',
        'id="accuracy-chart"',
        'id="accuracy-legend"',
        'id="build-cost-title"',
        'id="build-cost-table"',
        'id="build-cost-body"',
        'id="agent-cost-title"',
        'id="agent-cost-table"',
        'id="agent-cost-body"',
        'id="controls-panel"',
        'id="index-w-controls"',
        'id="lambda-readout"',
        'id="index-w-readout"',
        'id="error-penalty-lambda"',
        'id="controls-caption"',
        'id="hero-badge"',
        'id="hero-snapshot-line"',
        'id="load-error"',
        'id="field-outcomes-error"',
        'id="cost-simulated-error"',
        'id="theme-toggle"',
        'id="theme-toggle-label"',
        'id="colorbar"',
        'id="footer-meta"',
        'id="tooltip"',
        'id="page-title"',
        'id="top"',
    ]:
        assert anchor in index_html, anchor
    for href in [
        'href="#memroi-index"',
        'href="#verdict"',
        'href="#accuracy-cost"',
        'href="details.html"',
        'href="details.html#method"',
        'href="details.html#data"',
        'href="#top"',
    ]:
        assert href in index_html, href
    for absent in [
        'href="#method"',
        'href="#data"',
        'href="#why"',
        'href="#robustness"',
        'id="controls-scenario"',
        'id="index-ranges"',
        'id="plane-summary"',
        'class="index-axis-note caption"',
        'class="caption plane-note"',
    ]:
        assert absent not in index_html, absent
    # Main navigation order and labels
    nav_match = re.search(
        r'<nav class="masthead-nav"[^>]*>(.*?)</nav>', index_html, re.S
    )
    assert nav_match, "main masthead nav missing"
    nav = nav_match.group(1)
    nav_order = [
        'href="#memroi-index"',
        'href="#verdict"',
        'href="#accuracy-cost"',
        'href="details.html"',
    ]
    positions = [nav.index(item) for item in nav_order]
    assert positions == sorted(positions), "main nav order"
    for label in [">Index<", ">Planes<", ">Accuracy<", ">Method &amp; data<"]:
        assert label in nav, label
    assert ">Why<" not in nav and ">Robustness<" not in nav
    assert ">Verdict<" not in nav
    # §03 tables: headers and static structure
    for token in (
        "Memory formation cost",
        "Agent work cost",
        '<th scope="col">Arm</th>',
        '<th scope="col">Mean</th>',
        '<th scope="col">5-repeat min–max</th>',
        '<th scope="col">× median</th>',
        '<th scope="col">% of raw</th>',
        "accuracy-swatch-p",
        "accuracy-swatch-w",
        "accuracy-swatch-u",
    ):
        assert token in accuracy_html, token
    assert "Q = (F − U − λ·W)/F" not in accuracy_html
    assert "D_build" not in accuracy_html
    assert "M_build" not in accuracy_html
    # Plane chart containers declare independent descending sort
    assert (
        'id="plane-build-chart" class="plane-chart" role="list" data-sort-key="S_build" data-sort-dir="desc"'
        in index_html
    )
    assert (
        'id="plane-agent-chart" class="plane-chart" role="list" data-sort-key="S_agent" data-sort-dir="desc"'
        in index_html
    )
    assert "sorted by S_build descending (best left)" in index_html
    assert "sorted by S_agent descending (best left)" in index_html
    # Main table columns in exact order
    table_start = index_html.index('<table id="index-table"')
    table_head = index_html[table_start : index_html.index("</thead>", table_start)]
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
        assert f'data-lambda-preset="{lam}"' in index_html, lam
    assert 'data-lambda-preset="1"' not in index_html
    lambda_input = index_html[
        index_html.index('id="error-penalty-lambda"') : index_html.index(
            ">", index_html.index('id="error-penalty-lambda"')
        )
    ]
    assert 'min="1"' in lambda_input
    for w in ("0.5", "0.75", "0.25"):
        assert f'data-w-preset="{w}"' in index_html, w
    for label in ("Balanced 50/50", "Expensive agent 25/75", "Build-heavy 75/25"):
        assert label in index_html, label
    assert "t = 1 − 1/λ" in index_html and "90%" in index_html
    assert "w = 0.50" in index_html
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
    # §01/§02/§03 rendering, tip/aria, cap, ref lines (main JS only; raw moved to details.js)
    for fn in [
        "function indexColHtml(r, scale)",
        "function indexRowHtml(r)",
        "function indexRefRowHtml(r)",
        "function renderIndex()",
        "function renderIndexTable()",
        "function renderIndexReferences()",
        "function renderPlanes()",
        "function planeColHtml(r, plane, scale)",
        "function indexTip(r, reference, mode)",
        "function indexAria(r, reference, mode)",
        "function accuracySortedRows(rows)",
        "function costSortedRows(rows, key)",
        "function accuracyRangeOf(r)",
        "function accuracyTip(r, range)",
        "function costTip(r, kind, range, idx)",
        "function renderAccuracyCost(idx)",
        "function wireSyncHighlight()",
        "function updateIndexSortHeaders()",
    ]:
        assert fn in app, fn
    assert "function renderIndexRaw" not in app
    assert (
        "function renderDynamic()" in app and "renderAccuracyCost(state.index);" in app
    )
    render_dynamic = app[
        app.index("function renderDynamic()") : app.index("/* ---------- controls")
    ]
    assert render_dynamic.index("renderIndex();") < render_dynamic.index(
        "renderPlanes();"
    )
    assert render_dynamic.index("renderPlanes();") < render_dynamic.index(
        "renderAccuracyCost(state.index);"
    )
    # Saved λ/w are reflected in .js-index-* spans on init even if data fails to load
    assert "function syncIndexSpans(lam, w)" in app
    for token in [".js-index-lambda", ".js-index-w", ".js-index-t"]:
        assert token in app, token
    sync_init_pos = app.index("syncIndexSpans(state.lambdaErr, state.w);")
    assert sync_init_pos < app.index("Promise.allSettled([")
    refresh_seg = app[
        app.index("function refreshDerived()") : app.index(
            "function updateStickyMetrics()"
        )
    ]
    assert "syncIndexSpans(state.lambdaErr, state.w);" in refresh_seg
    assert "controls-scenario" not in refresh_seg
    assert "controls-scenario" not in app
    assert "index-ranges" not in refresh_seg
    assert "plane-summary" not in refresh_seg
    assert "plane-note" not in app and "index-axis-note" not in app
    assert "index-cap-break" in app and "index-cap-break" in style
    assert "is-capped" in app and "is-capped" in style
    assert "index-zero-line" in app and "index-zero-line" in style
    assert "index-ref-line" in app and "index-ref-line" in style
    assert "index-whisker" in app and "index-whisker" in style
    assert "plane-bar" in app and "plane-bar" in style
    assert "plane-whisker" in app and "plane-whisker" in style
    assert "index-whisker-inner" not in app
    assert "index-raw-body" in details_js
    assert "index-raw-body" not in app
    # Visible §01/§02 template functions do not emit raw dollar amounts (tips/aria only)
    visible_template_segs = [
        app[
            app.index("function indexColHtml(r, scale)") : app.index(
                "function indexChartHtml(idx)"
            )
        ],
        app[
            app.index("function indexChartHtml(idx)") : app.index(
                "function indexSubRange(range)"
            )
        ],
        app[
            app.index("function indexRowHtml(r)") : app.index(
                "function renderIndexTable()"
            )
        ],
        app[
            app.index("function indexRefRowHtml(r)") : app.index(
                "function renderIndexReferences()"
            )
        ],
        app[
            app.index("function renderIndex()") : app.index(
                "function planeTip(r, plane)"
            )
        ],
        app[
            app.index("function planeColHtml(r, plane, scale)") : app.index(
                "function planeChartHtml(idx, plane)"
            )
        ],
        app[
            app.index("function planeChartHtml(idx, plane)") : app.index(
                "function renderPlanes()"
            )
        ],
        app[
            app.index("function renderPlanes()") : app.index(
                "/* ---------- §03 Accuracy & cost"
            )
        ],
    ]
    for seg in visible_template_segs:
        assert "fmtMoney" not in seg
        assert "$" not in seg
    # Raw table lives on details.html / details.js and renders dollars there
    raw_seg = details_js[
        details_js.index("function renderIndexRaw(idx)") : details_js.index(
            "function ensureRawHiddenOnError()"
        )
    ]
    assert "fmtMoney" in raw_seg
    assert "Raw data (simulated costs, 5 repeats)" in details_html
    assert "Raw data (simulated costs, 5 repeats)" not in index_html
    # Compact tooltip/aria facts: shared helpers, facts present, formulas/arrays removed
    for fn in [
        "function compactAccuracyFacts(r)",
        "function compactCostFacts(r)",
        "function compactPricesFact()",
        "function compactCapFact(keyName, val, range, planeNote)",
    ]:
        assert fn in app, fn
    facts_seg = app[
        app.index("function compactAccuracyFacts(r)") : app.index(
            "function indexColHtml(r, scale)"
        )
    ]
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
            "I_final",
            "S_build",
            "S_agent",
            "I_final rank",
            "§01 rank, not plane rank",
            "sorted by ",
            "descending (best left)",
            "5-repeat",
            "min–max",
            "not a confidence interval",
            "compactAccuracyFacts(r)",
            "compactCostFacts(r)",
            "compactCapFact(",
            "reference anchor, not ranked",
            "excluded from medians and cost tables",
        ]:
            assert token in seg, name + " missing " + token
        for banned in [
            "Q = ",
            "Q_r",
            "M_build",
            "M_agent",
            "D_build",
            "D_agent",
            "buildMult",
            "agentMult",
            "S_build_r",
            "S_agent_r",
            "I_final_r",
            "C_build_r",
            "C_agent_r",
            ".map(",
            "k=1",
            "k = 1×",
        ]:
            assert banned not in seg, name + " still contains " + banned
    for token in [
        "fmtMoney",
        "$0 · local build (no API charge)",
        "local build (no API charge)",
        "simulated empty-cache prices",
        "cold-start prefix-cache simulation",
        "judge excluded",
        "Accuracy ",
        "errors ",
        "unknown ",
        "of raw",
        "at λ ",
        "Cap −10",
    ]:
        assert token in facts_seg, token
    assert "compactPricesFact()" in tip_seg and "compactPricesFact()" in aria_seg
    assert "simulated empty-cache prices" in facts_seg and "judge excluded" in facts_seg
    assert "on this plane" in facts_seg
    assert "if (r.I_final < -10 || r.I_finalRange.min < -10)" in tip_seg
    assert "if (r.I_final < -10 || r.I_finalRange.min < -10)" in aria_seg
    assert "if (val < -10 || range.min < -10)" in tip_seg
    assert "if (val < -10 || range.min < -10)" in aria_seg
    # Aria carries the same plane cap note ("on this plane") and prices disclaimer as tip
    assert "compactCapFact(planeKey, val, range, true)" in tip_seg
    assert "compactCapFact(planeKey, val, range, true)" in aria_seg
    assert "compactCapFact(planeKey, val, range, false)" not in aria_seg
    assert 'compactCapFact("I_final", r.I_final, r.I_finalRange, false)' in tip_seg
    assert 'compactCapFact("I_final", r.I_final, r.I_finalRange, false)' in aria_seg
    # Visible controls/footer carry mandatory facts; the scenario node is gone
    assert "controls-scenario" not in index_html
    assert "controls-scenario" not in app
    footer_html = index_html[
        index_html.index("<footer") : index_html.index("</footer>")
    ]
    for token in [
        "simulated empty-cache prices",
        "cold-start prefix-cache simulation",
        "judge excluded",
        "Apache-2.0",
        "CC BY 4.0",
        "details.html#data",
    ]:
        assert token in footer_html, token
    # λ/w readouts are visible (not hidden by .index-controls > .caption)
    assert ".index-controls > .caption { display: none; }" in style
    assert re.search(
        r"\.index-controls\s*>\s*#lambda-readout[^{]*\{[^}]*display:\s*inline", style
    ), "lambda-readout must be visible"
    assert re.search(
        r"\.index-controls\s*>\s*#index-w-readout[^{]*\{[^}]*display:\s*inline", style
    ), "index-w-readout must be visible"
    assert 'class="index-controls"' in index_html
    assert 'class="index-input"' in index_html
    assert 'class="index-label"' in index_html
    for old_cls in (
        ".horizon-controls",
        ".horizon-input",
        ".horizon-label",
        "horizon-controls",
        "horizon-input",
        "horizon-label",
    ):
        assert old_cls not in index_html, old_cls
        assert old_cls not in details_html, old_cls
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
    assert "I_final rank" in tip_seg and "I_final rank" in aria_seg
    assert "sorted by " in tip_seg and "descending (best left)" in tip_seg
    assert "sorted by " in aria_seg and "descending (best left)" in aria_seg
    assert "exact " in facts_seg and "exact range " in facts_seg
    assert "whisker truncated" in facts_seg
    assert "compactCapFact(" in tip_seg and "compactCapFact(" in aria_seg
    # Sorting and synchronous hover highlight (including §03)
    assert 'indexSortKey: "I_final"' in app and "indexSortDir: -1" in app
    assert "aria-sort" in app
    assert "state.indexSortKey" in app and "state.indexSortDir" in app
    assert "is-hot" in style and "is-hot" in app
    assert "#accuracy-cost [data-arm]" in app
    assert 'target.closest("#memroi-index, #verdict, #accuracy-cost")' in app
    assert 'document.getElementById("accuracy-cost")' in app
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
    # Controls moved after Hero and before §01; §01, §02, §03, then footer
    hero_end = index_html.index("</section>", index_html.index('<section class="hero"'))
    controls_pos = index_html.index('id="controls-panel"')
    index_pos = index_html.index('id="memroi-index"')
    verdict_pos = index_html.index('id="verdict"')
    accuracy_pos = index_html.index('id="accuracy-cost"')
    footer_pos = index_html.index("<footer")
    assert (
        hero_end < controls_pos < index_pos < verdict_pos < accuracy_pos < footer_pos
    ), "section order: hero, controls, §01, §02, §03, footer"
    # §01 rows inherit per-arm colours from ARM_META
    assert (
        'if (x.hue == null && x.lightL == null && typeof x.arm === "string") return meta(x.arm);'
        in app
    )
    # Error cleanup clears the old seven ids plus the new §03 containers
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
        "plane-build-chart",
        "plane-agent-chart",
        "plane-summary",
        "accuracy-chart",
        "build-cost-body",
        "agent-cost-body",
    ]:
        assert f'"{ident}"' in empty_error, ident
    for gone in ["index-raw-body", "index-caption", "index-raw", "index-assumptions"]:
        assert f'"{gone}"' not in empty_error, gone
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
        assert f'"{old_ident}"' not in empty_error, old_ident
    assert "state.index = null" in empty_error
    assert "method-example" not in app
    for notice in [
        'id="load-error"',
        'id="field-outcomes-error"',
        'id="cost-simulated-error"',
    ]:
        assert notice in index_html, notice
    for notice in [
        'id="details-load-error"',
        'id="details-outcomes-error"',
        'id="details-cost-simulated-error"',
    ]:
        assert notice in details_html, notice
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
        ".accuracy-col",
        ".accuracy-seg",
        ".accuracy-seg-p",
        ".accuracy-seg-w",
        ".accuracy-seg-u",
        ".accuracy-chart-wrap",
        ".accuracy-swatch",
        ".cost-grid",
        ".cost-panel",
        ".cost-table",
        ".cost-table-scroll",
        ".cost-row",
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
    for removed_style in (
        ".controls-scenario",
        ".index-axis-note",
        ".index-ranges",
        ".plane-note",
    ):
        assert removed_style not in style, removed_style
    # Script order on both pages and required source/provenance text
    assert index_html.index('src="assets/model.js"') < index_html.index(
        'src="assets/app.js"'
    )
    assert "assets/details.js" not in index_html
    assert details_html.index('src="assets/model.js"') < details_html.index(
        'src="assets/details.js"'
    )
    assert "assets/app.js" not in details_html
    assert 'href="assets/style.css"' in index_html
    assert 'href="assets/style.css"' in details_html
    assert "source_runs" in combined and "repeat_ids" in combined
    assert "cold-start prefix-cache simulation" in index_html
    assert "λ = 1/(1−t)" in details_html
    assert "median normalisation" in details_html.lower()
    assert "editorial" in details_html.lower()
    assert "visual" in details_html.lower() and "cap" in details_html.lower()
    # Method/README: links kept, old economic sources removed
    for link in [
        "docs/EVALUATION_INTEGRITY.md",
        "GOVERNANCE.md",
        "tools/cost_snapshot.py",
        "https://github.com/sl4m3/memroi",
        "memroi-benchmark",
    ]:
        assert link in details_html, link
    for gone in [
        "Zellinger",
        "DolphinBench",
        "2507.03834",
        "2609.24971",
        "Incremental_cost-effectiveness_ratio",
        "Cost-effectiveness_analysis",
        "Economic model sources",
    ]:
        assert gone not in index_html, gone
        assert gone not in details_html, gone
        assert gone not in readme, gone
    # README structure: headings for two pages, controls λ/w, §03 policy, no old ROI formulas
    for heading in [
        "01 MemROI Index",
        "02 Build & Agent efficiency",
        "03 Accuracy & cost",
        "04 Method",
        "05 Data & links",
        "Page structure",
        "Local preview and checks",
    ]:
        assert heading in readme, heading
    for gone_heading in (
        "01 Main ranking — MemROI Index",
        "02 Two independent planes — Build and Agent efficiency",
        "03 Method",
        "04 Data & links",
    ):
        assert gone_heading not in readme, gone_heading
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
        "Method & calculations",
        "details.html",
        "index.html",
        "Memory formation cost",
        "Agent work cost",
        "P + W + U = 110",
        "sorted by accuracy descending",
        "5-repeat accuracy",
        "sqlite_fts5",
        "$0 · local build (no API charge)",
        "independent of λ and w",
        "Visible text on the hero, controls, §01 and §02 contains no `$`",
        "Limitations are listed in §04",
    ]:
        assert token in readme_flat, token
    assert "Limitations are listed in §03" not in readme_flat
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


def test_tip_aria_parity_and_compact_lengths():
    node = shutil.which("node")
    assert node, "node is required for tip/aria parity checks"
    script = r"""
const fs = require("node:fs");
const app = fs.readFileSync(process.argv[1], "utf8");
const fmtSeg = app.slice(app.indexOf("function fmt1(v)"), app.indexOf("/* ---------- tooltip"));
const factSeg = app.slice(
  app.indexOf("function compactAccuracyFacts(r)"),
  app.indexOf("function indexColHtml(r, scale)")
);
const { indexTip, indexAria } = new Function(
  fmtSeg + "\n" + factSeg + "\n;return { indexTip, indexAria };"
)();
function fail(msg) { throw new Error(msg); }
function check(cond, msg) { if (!cond) fail(msg); }
const base = {
  arm: "supermemory", role: "memory", rank: 13, lambda: 10, w: 0.5,
  I_final: -20.123, I_finalRange: { min: -25.5, max: -12.25 },
  S_build: -30.123, S_buildRange: { min: -40.5, max: -20.25 },
  S_agent: -15.123, S_agentRange: { min: -20.5, max: -10.25 },
  accuracy: 0.6, P: 66, F: 110, errors: 0.2, unknown: 0.2,
  C_build: 0.123456, C_agent: 1.2345, agentRatioRaw: 0.4567, localBuild: false,
};
const common = [
  "not a confidence interval", "5-repeat", "min–max", "5 repeats",
  "simulated empty-cache prices", "cold-start prefix-cache simulation", "judge excluded",
  "of raw", "$",
];
function checkPair(label, tip, aria, ref, mode, r) {
  check(!aria.includes("\n"), label + ": aria must be one line");
  check(aria.length <= 520, label + ": aria too long (" + aria.length + ")");
  check(tip.split("\n").length <= 6, label + ": tip has too many lines");
  if (ref) {
    for (const token of ["reference anchor, not ranked", "excluded from medians and cost tables", "S_build", "S_agent"]) {
      check(tip.includes(token), label + ": ref tip missing " + token);
      check(aria.includes(token), label + ": ref aria missing " + token);
    }
    check(!tip.includes("$") && !aria.includes("$"), label + ": ref must not show cost");
    check(!tip.includes("local build") && !aria.includes("local build"), label + ": ref must not show local build");
    return;
  }
  for (const token of common) {
    check(tip.includes(token), label + ": tip missing " + token);
    check(aria.includes(token), label + ": aria missing " + token);
  }
  if (mode) {
    for (const token of ["I_final rank", "§01 rank, not plane rank", "sorted by ", "descending (best left)"]) {
      check(tip.includes(token), label + ": plane tip missing " + token);
      check(aria.includes(token), label + ": plane aria missing " + token);
    }
  } else {
    check(tip.includes("rank ") && aria.includes("rank "), label + ": missing rank");
  }
  if (r.localBuild) {
    check(tip.includes("local build (no API charge)") && aria.includes("local build (no API charge)"), label + ": missing local build");
  }
  const capLine = tip.split("\n").find((line) => line.startsWith("Cap −10"));
  if (capLine) {
    check(aria.includes(capLine), label + ": aria cap note differs from tip");
    if (mode) {
      check(capLine.includes("on this plane") && aria.includes("on this plane"), label + ": plane cap must say on this plane");
    }
  }
}
for (const [name, r] of [["capped", base], ["local", { ...base, arm: "sqlite_fts5", localBuild: true, I_final: 10, I_finalRange: { min: 8, max: 12 }, S_build: 10, S_buildRange: { min: 8, max: 12 }, S_agent: 10, S_agentRange: { min: 8, max: 12 } }]]) {
  checkPair(name + " index", indexTip(r, false), indexAria(r, false), false, null, r);
  for (const mode of ["build", "agent"]) {
    checkPair(name + " " + mode, indexTip(r, false, mode), indexAria(r, false, mode), false, mode, r);
  }
}
const ref = { ...base, arm: "raw_history", role: "baseline", P: 110, accuracy: 1, errors: 0, unknown: 0,
  I_final: 100, I_finalRange: { min: 100, max: 100 } };
checkPair("reference", indexTip(ref, true), indexAria(ref, true), true, null, ref);
"""
    result = subprocess.run(
        [node, "-e", script, str(ASSETS / "app.js")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_details_page_content_and_spec():
    details_html = (SPACE / "details.html").read_text(encoding="utf-8")
    index_html = (SPACE / "index.html").read_text(encoding="utf-8")
    for anchor in [
        'id="method"',
        'id="data"',
        'id="method-title"',
        'id="data-title"',
        'id="limitations-title"',
        'id="index-assumptions"',
        'id="verdict-assumptions"',
        'id="index-caption"',
        'id="plane-caption"',
        'id="controls-caption-details"',
        'id="index-raw"',
        'id="index-raw-body"',
        'id="sp-arms"',
        'id="sp-repeats"',
        'id="sp-fields"',
        'id="sp-protocol"',
        'id="sp-rubric"',
        'id="sp-corpus"',
        'id="sp-benchmark"',
        'id="sp-generated"',
        'id="sp-revision"',
        'id="sp-dataset"',
        'id="sp-price-source"',
        'id="details-load-error"',
        'id="details-outcomes-error"',
        'id="details-cost-simulated-error"',
        'id="details-snapshot-line"',
        'id="theme-toggle"',
        'id="theme-toggle-label"',
        'id="masthead-meta"',
    ]:
        assert anchor in details_html, anchor
    for forbidden in [
        'id="index-chart"',
        'id="plane-build-chart"',
        'id="plane-agent-chart"',
        'id="accuracy-chart"',
        'id="build-cost-body"',
        'id="agent-cost-body"',
        'id="error-penalty-lambda"',
        "data-lambda-preset",
        "data-w-preset",
        'id="controls-panel"',
        'id="index-table-body"',
        'id="tooltip"',
        'id="colorbar"',
    ]:
        assert forbidden not in details_html, forbidden
    for token in [
        "Raw data (simulated costs, 5 repeats)",
        "Summary v4",
        "658 judged field rows",
        "451 judge upgrades",
        "207 judge refusals",
        "opencode/deepseek-v4.1-flash",
        "2026-12-15",
        "not a human judge audit",
        "memroi/memroi-benchmark",
        "memroi/memroi-runs",
        "sqlite_fts5",
        "local build (no API charge)",
        "$0",
        "docs/EVALUATION_INTEGRITY.md",
        "GOVERNANCE.md",
        "tools/cost_snapshot.py",
        "https://github.com/sl4m3/memroi",
        "Q = (F − U − λ·W)/F",
        "D_build = 1 + C_build/M_build",
        "S_build = Q ≥ 0",
        "I_final = Q = 0 ? 0",
        "t = 1 − 1/λ",
        "Limitations",
        "cold-start prefix-cache simulation",
        "simulated empty-cache prices",
        "judge excluded",
        "5 repeats",
        "not a confidence interval",
    ]:
        if token == "Summary v4":
            assert "Summary v4" in details_html or "summary v4" in details_html, token
        else:
            assert token in details_html, token
    # Raw block is a closed <details> with the summary and body placeholder
    raw_start = details_html.index('<details id="index-raw"')
    raw_tag = details_html[raw_start : details_html.index(">", raw_start) + 1]
    assert raw_tag.startswith("<details")
    assert " open" not in raw_tag
    assert " hidden" in raw_tag, "raw block must be hidden until JS succeeds"
    assert "<summary>Raw data (simulated costs, 5 repeats)</summary>" in details_html
    assert '<div id="index-raw-body" class="index-raw-body"></div>' in details_html
    # Specification sheet is a static fallback with all sp-* fields
    assert '<aside class="spec" aria-label="Snapshot specification">' in details_html
    assert '<span id="sp-price-source">' not in details_html, (
        "sp-price-source must stay static dd"
    )
    assert 'id="sp-price-source"' in details_html
    # Data grid has exactly 14 cards and all previous targets
    data_start = details_html.index('<div class="data-grid">')
    data_grid = details_html[data_start : details_html.index("</div>", data_start)]
    assert data_grid.count('class="data-card"') == 14
    for href in [
        "https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1",
        "https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1/runs",
        "https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1/traces",
        "https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1/analysis",
        "https://huggingface.co/datasets/memroi/memroi-benchmark/blob/v9-season1/leaderboard/leaderboard.json",
        "https://huggingface.co/datasets/memroi/memroi-benchmark/blob/v9-season1/leaderboard/leaderboard.csv",
        'href="data/leaderboard.json"',
        'href="data/leaderboard.csv"',
        'href="data/field-outcomes.json"',
        'href="data/cost-simulated.json"',
        "https://github.com/sl4m3/memroi/blob/main/tools/cost_snapshot.py",
        "https://github.com/sl4m3/memroi",
        "https://github.com/sl4m3/memroi/blob/main/docs/README.md",
        "https://github.com/sl4m3/memroi/blob/main/CITATION.cff",
    ]:
        assert href in data_grid, href
    # Details navigation order/labels and cross-page links
    nav_match = re.search(
        r'<nav class="masthead-nav"[^>]*>(.*?)</nav>', details_html, re.S
    )
    assert nav_match, "details masthead nav missing"
    nav = nav_match.group(1)
    nav_order = [
        'href="index.html"',
        'href="index.html#memroi-index"',
        'href="index.html#verdict"',
        'href="#method"',
        'href="#data"',
    ]
    positions = [nav.index(item) for item in nav_order]
    assert positions == sorted(positions), "details nav order"
    for label in [">Leaderboard<", ">Index<", ">Planes<", ">Method<", ">Data<"]:
        assert label in nav, label
    assert 'href="#memroi-index"' not in details_html
    assert 'href="#verdict"' not in details_html
    assert 'href="index.html#top"' in details_html
    assert 'href="index.html"' in details_html
    assert "Back to leaderboard" in details_html
    assert "MemROI Leaderboard · Details" in details_html
    # Main page has no details-only ids or links
    assert 'id="index-raw"' not in index_html
    assert 'id="index-raw-body"' not in index_html


def test_inline_theme_scripts_identical():
    index_html = (SPACE / "index.html").read_text(encoding="utf-8")
    details_html = (SPACE / "details.html").read_text(encoding="utf-8")

    def extract(html):
        match = re.search(
            r"<script>\s*(\(function \(\) \{.*?memroi-theme.*?\}\)\(\);)\s*</script>",
            html,
            re.S,
        )
        assert match, "inline theme script missing"
        return re.sub(r"\s+", " ", match.group(1)).strip()

    a = extract(index_html)
    b = extract(details_html)
    assert a == b, "inline theme scripts must be identical"
    for token in [
        'localStorage.getItem("memroi-theme")',
        '"data-theme"',
        "prefers-color-scheme",
        "document.documentElement.setAttribute",
    ]:
        assert token in a, token


def test_app_js_contracts_and_legacy_redirect():
    app = (ASSETS / "app.js").read_text(encoding="utf-8")
    # Early legacy redirect for the moved #method/#data anchors
    legacy_at = app.index('location.hash === "#method" || location.hash === "#data"')
    assert legacy_at < app.index("const state = {")
    assert 'location.replace("details.html" + location.hash)' in app
    assert '"use strict"' in app
    rest = app[app.index("/* MemROI Leaderboard") :]
    assert 'href="#method"' not in rest and 'href="#data"' not in rest
    for token in [
        "sp-",
        "index-raw",
        "index-caption",
        "plane-caption",
        "index-assumptions",
        "verdict-assumptions",
        "renderIndexRaw",
    ]:
        assert token not in app, token
    # realignHashTarget whitelist is main-only
    realign = app[
        app.index("function realignHashTarget()") : app.index(
            "function clampLambda(raw)"
        )
    ]
    assert '["memroi-index", "verdict", "accuracy-cost"]' in realign
    assert "accuracy-cost" in realign
    assert "method" not in realign and "data" not in realign
    assert 'if (location.hash === "#method" || location.hash === "#data")' in app
    # ensureDynamicEmptyOnError list is the old seven ids plus the new §03 containers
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
        "plane-build-chart",
        "plane-agent-chart",
        "plane-summary",
        "accuracy-chart",
        "build-cost-body",
        "agent-cost-body",
    ]:
        assert f'"{ident}"' in empty_error, ident
    for gone in ["index-raw-body", "index-caption", "index-raw"]:
        assert f'"{gone}"' not in empty_error, gone
    assert "state.index = null" in empty_error
    # renderHero uses guards and short snapshot facts; footer carries provenance/disclaimers
    hero = app[
        app.index("function renderHero(d)") : app.index(
            "/* ---------- §01 MemROI Index"
        )
    ]
    assert "sp-" not in hero
    assert 'getElementById("hero-badge")' in hero and "if (badge)" in hero
    assert 'getElementById("masthead-meta")' in hero and "if (mast)" in hero
    assert 'getElementById("hero-snapshot-line")' in hero and "if (snap)" in hero
    assert 'getElementById("footer-meta")' in hero and "if (footer)" in hero
    assert "historical JSON field" not in app
    assert "$" not in hero
    assert "memory arms" in hero and "judged rows" in hero and "repeats" in hero
    assert "simulated empty-cache prices" in hero
    assert "cold-start prefix-cache simulation" in hero
    assert "judge excluded" in hero
    assert "Snapshot generated" not in hero
    # renderIndex is compact: no removed nodes, no dollar amounts
    render_index = app[
        app.index("function renderIndex()") : app.index("function planeTip(r, plane)")
    ]
    assert "index-raw" not in render_index and "index-caption" not in render_index
    assert "index-ranges" not in render_index and "plane-summary" not in render_index
    assert "fmtMoney" not in render_index and "$" not in render_index
    assert "controls-scenario" not in app
    # renderPlanes is compact: no summary, no dollar amounts
    render_planes_seg = app[
        app.index("function renderPlanes()") : app.index(
            "/* ---------- §03 Accuracy & cost"
        )
    ]
    assert "fmtMoney" not in render_planes_seg and "$" not in render_planes_seg
    assert "plane-summary" not in render_planes_seg
    assert "index-ranges" not in render_planes_seg
    # §03 Accuracy & cost: render, sorting, ranges from outcomes, costs, guards
    accuracy_cost_seg = app[
        app.index("/* ---------- §03 Accuracy & cost") : app.index(
            "/* ---------- synchronous hover/focus highlight"
        )
    ]
    for token in [
        "function accuracySortedRows(rows)",
        "function costSortedRows(rows, key)",
        "function accuracyRangeOf(r)",
        "function accuracyTip(r, range)",
        "function accuracyAria(r, range)",
        "function costMultOf(r, kind, idx)",
        "function costTip(r, kind, range, idx)",
        "function costAria(r, kind, range, idx)",
        "function renderAccuracyCost(idx)",
        'r.role === "memory"',
        "a.accuracy",
        "a.errors",
        "a.unknown",
        "a[key]",
        "C_build",
        "C_agent",
        "C_build_r",
        "C_agent_r",
        "buildMult",
        "agentMult",
        "agentRatioRaw",
        "localBuild",
        "idx.medians",
        "correct_per_repeat",
        "accuracy-seg-p",
        "accuracy-seg-w",
        "accuracy-seg-u",
        "data-arm",
        "data-tip",
        "aria-label",
        "Memory formation cost",
        "Agent work cost",
        "local build (no API charge)",
        "fmtMoney",
        "$0 · local build (no API charge)",
        "5-repeat accuracy min–max",
        "not a confidence interval",
        "mean of 5 repeats",
        "median",
        " of raw",
        "accuracy-chart",
        "build-cost-body",
        "agent-cost-body",
        "if (!idx)",
        "if (!memoryRows.length)",
        "if (chartEl)",
        "if (buildBody)",
        "if (agentBody)",
    ]:
        assert token in accuracy_cost_seg, token
    for banned in (
        "idx.lambda",
        "idx.w",
        "state.w",
        "state.lambdaErr",
        "I_final",
        "Q = ",
        "D_build",
        "M_build",
    ):
        assert banned not in accuracy_cost_seg, (
            "§03 must not depend on λ/w/formulas: " + banned
        )
    assert 'costSortedRows(memoryRows, "C_build")' in accuracy_cost_seg
    assert 'costSortedRows(memoryRows, "C_agent")' in accuracy_cost_seg
    assert "accuracySortedRows(memoryRows)" in accuracy_cost_seg
    assert "accuracyRangeOf(r)" in accuracy_cost_seg
    assert "renderAccuracyCost(state.index);" in app
    # Theme button guarded
    sync_theme = app[
        app.index("function syncThemeBtn()") : app.index("function initControls()")
    ]
    assert 'getElementById("theme-toggle")' in sync_theme
    assert 'getElementById("theme-toggle-label")' in sync_theme
    assert "if (label)" in sync_theme and "if (btn)" in sync_theme


def test_details_js_contracts():
    details_js = (ASSETS / "details.js").read_text(encoding="utf-8")
    assert '"use strict"' in details_js
    assert 'LAMBDA_STORAGE_KEY = "memroi-index-lambda"' in details_js
    assert 'LEGACY_LAMBDA_STORAGE_KEY = "memroi-roi-lambda"' in details_js
    assert "memroi-index-w" in details_js
    assert "memroi-theme" in details_js
    assert "function clampLambda(raw)" in details_js
    assert "function clampW(raw)" in details_js
    stored_seg = details_js[
        details_js.index("function storedLambda()") : details_js.index(
            "function clampW(raw)"
        )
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
    for fn in [
        "function syncThemeBtn()",
        "function updateMastheadHeight()",
        "function renderDetailsSpec(d)",
        "function renderIndexRaw(idx)",
        "function ensureRawHiddenOnError()",
        "function realignHashTarget()",
        "function fetchJson(url, source)",
        "function baselineCheck(sim)",
    ]:
        assert fn in details_js, fn
    # Theme contract
    assert 'document.documentElement.setAttribute("data-theme"' in details_js
    assert 'localStorage.setItem("memroi-theme"' in details_js
    assert "theme-toggle" in details_js and "theme-toggle-label" in details_js
    assert "aria-pressed" in details_js and "aria-label" in details_js
    assert "--masthead-height" in details_js and "ResizeObserver" in details_js
    # Storage/index span fill
    for token in [".js-index-lambda", ".js-index-w", ".js-index-t"]:
        assert token in details_js, token
    assert "Number(w).toFixed(2)" in details_js
    assert "fmtT(lam)" in details_js
    # Spec filling with guards, static price source not overwritten
    spec_seg = details_js[
        details_js.index("function renderDetailsSpec(d)") : details_js.index(
            "/* ---------- raw table"
        )
    ]
    for ident in [
        "sp-arms",
        "sp-repeats",
        "sp-fields",
        "sp-protocol",
        "sp-rubric",
        "sp-corpus",
        "sp-benchmark",
        "sp-generated",
        "sp-revision",
        "sp-dataset",
        "masthead-meta",
        "details-snapshot-line",
    ]:
        assert f'"{ident}"' in spec_seg, ident
    assert "sp-price-source" not in details_js
    for token in [".js-protocol", ".js-rubric", ".js-corpus", "canonicalDataset"]:
        assert token in spec_seg, token
    # Fetch/validate/compute with saved λ/w and baseline check
    for url in [
        "data/leaderboard.json",
        "data/field-outcomes.json",
        "data/cost-simulated.json",
    ]:
        assert url in details_js, url
    assert "Promise.allSettled([" in details_js
    assert "MODEL.validateOutcomes(d, foRes.value)" in details_js
    assert "MODEL.validateSimulated(d, simRes.value)" in details_js
    assert (
        "MODEL.memroiIndex(d, outcomes, simRes.value, { lambda: storedLambda(), w: storedW() })"
        in details_js
    )
    assert "raw_history.agent_usd_mean" in details_js
    assert "Number(raw.agent_usd_mean) > 0" in details_js
    assert "if (!MODEL)" in details_js
    # Raw table: formatting, 16 columns, local build note, footer formulas
    raw_seg = details_js[
        details_js.index("function renderIndexRaw(idx)") : details_js.index(
            "function ensureRawHiddenOnError()"
        )
    ]
    assert "fmtMoney" in raw_seg
    assert '"$" + Number(v).toFixed(4)' in details_js
    for col in [
        "Arm",
        "Role / Rank",
        "P",
        "W",
        "U",
        "Q",
        "C_build",
        "C_agent",
        "buildMult",
        "agentMult",
        "S_build",
        "S_agent",
        "I_final",
        "C_build per repeat (5)",
        "C_agent per repeat (5)",
        "I_final_r (5)",
    ]:
        assert col in raw_seg, col
    assert 'id="index-raw-body"' not in raw_seg
    assert "index-raw-body" in details_js
    assert "local build, no API charge" in raw_seg
    for token in [
        "M_build",
        "M_agent",
        "λ",
        "t = 1 − 1/λ",
        "F = ",
        "5 repeats",
        "cold-start prefix-cache simulation",
        "simulated empty-cache prices",
        "judge excluded",
        "S_build = Q ≥ 0 ? 100·Q/D_build : 100·Q·D_build",
        "I_final = Q = 0 ? 0 : sign(Q)",
    ]:
        assert token in raw_seg, token
    # ensureRawHiddenOnError clears and hides raw, resets open
    hide_seg = details_js[
        details_js.index("function ensureRawHiddenOnError()") : details_js.index(
            "/* ---------- notices / hash"
        )
    ]
    assert 'getElementById("index-raw-body")' in hide_seg
    assert 'innerHTML = ""' in hide_seg
    assert 'getElementById("index-raw")' in hide_seg
    assert "raw.open = false" in hide_seg
    assert "raw.hidden = true" in hide_seg
    assert "raw.hidden = false" in details_js
    # Missing model.js hides raw and shows the load error instead of leaving an empty block
    nomodel_seg = details_js[
        details_js.index("if (!MODEL)") : details_js.index("Promise.allSettled([")
    ]
    assert "ensureRawHiddenOnError();" in nomodel_seg
    assert "showLoadError();" in nomodel_seg
    # realignHashTarget whitelist is details-only
    realign = details_js[
        details_js.index("function realignHashTarget()") : details_js.index(
            "/* ---------- fetch / validation / calculation"
        )
    ]
    assert '["method", "data"]' in realign
    assert "memroi-index" not in realign and "verdict" not in realign
    # Error notice ids
    for ident in [
        "details-load-error",
        "details-outcomes-error",
        "details-cost-simulated-error",
    ]:
        assert ident in details_js, ident
    # No main-only controls/charts/listeners in details.js
    for token in [
        "error-penalty-lambda",
        "data-lambda-preset",
        "data-w-preset",
        "controls-panel",
        "index-chart",
        "plane-build-chart",
        "plane-agent-chart",
        "renderPlanes",
        "wireSyncHighlight",
        "tooltip",
        "colorbar",
    ]:
        assert token not in details_js, token


def test_css_page_scoping_and_details_styles():
    style = (ASSETS / "style.css").read_text(encoding="utf-8")
    # Base section offset uses masthead height only
    base_section = re.search(r"(?m)^\s*section\s*\{[^}]*\}", style)
    assert base_section, "base section rule missing"
    base_rule = base_section.group(0)
    assert "scroll-margin-top: calc(var(--masthead-height, 58px) + 26px)" in base_rule
    assert "--controls-sticky-height" not in base_rule
    # Sticky controls and sticky scroll offset are scoped to index.html
    assert 'body[data-page="index"] .controls-wrap' in style
    assert re.search(
        r'body\[data-page="index"\]\s+section\s*\{[^}]*--controls-sticky-height',
        style,
    ), "controls sticky scroll-margin must be scoped to index"
    assert style.count("--controls-sticky-height") == 1
    for match in re.finditer(r"([^{}]*?)\.controls-wrap\s*\{([^}]*)\}", style):
        if "position: sticky" in match.group(2):
            assert 'body[data-page="index"]' in match.group(1), (
                "sticky controls must be scoped to index"
            )
    # Single-column hero on the main page and details hero styles
    assert 'body[data-page="index"] .hero' in style
    assert re.search(
        r'body\[data-page="index"\]\s+\.hero\s*\{[^}]*grid-template-columns:\s*1fr',
        style,
    )
    assert ".hero.hero-details" in style
    assert ".details-caption" in style and ".details-prose" in style
    assert ".index-raw-hint" in style
    # Existing selectors preserved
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
        ".accuracy-col",
        ".accuracy-seg",
        ".accuracy-chart-wrap",
        ".accuracy-swatch",
        ".cost-grid",
        ".cost-panel",
        ".cost-table",
        ".cost-table-scroll",
        ".cost-row",
        ".is-hot",
        ".controls-wrap",
        ".segmented",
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


def test_page_ids_anchors_and_local_assets_resolve():
    index_html = (SPACE / "index.html").read_text(encoding="utf-8")
    details_html = (SPACE / "details.html").read_text(encoding="utf-8")
    for name, html in (("index.html", index_html), ("details.html", details_html)):
        ids = re.findall(r'id="([^"]+)"', html)
        assert len(ids) == len(set(ids)), f"{name}: duplicate id"
        for frag in re.findall(r'href="#([^"]+)"', html):
            assert frag in ids, f"{name}: unresolved #{frag}"
        for ref in re.findall(r'(?:href|src)="([^"]+)"', html):
            if ref.startswith(("http://", "https://", "data:", "#")):
                continue
            assert not ref.startswith("/"), f"{name}: absolute local path {ref}"
            path = ref.split("#")[0].split("?")[0]
            assert path, f"{name}: empty local path"
            assert (SPACE / path).exists(), f"{name}: missing local target {ref}"
    index_ids = set(re.findall(r'id="([^"]+)"', index_html))
    details_ids = set(re.findall(r'id="([^"]+)"', details_html))
    for frag in re.findall(r'href="details\.html#([^"]+)"', index_html):
        assert frag in details_ids, f"index -> details.html#{frag}"
    for frag in re.findall(r'href="index\.html#([^"]+)"', details_html):
        assert frag in index_ids, f"details -> index.html#{frag}"
    assert "details.html#method" in index_html and "details.html#data" in index_html
    assert 'href="#method"' not in index_html and 'href="#data"' not in index_html
    assert 'href="#accuracy-cost"' in index_html
    assert 'id="accuracy-cost"' in index_html
    assert 'href="#memroi-index"' not in details_html
    assert 'href="#verdict"' not in details_html
    assert 'href="#accuracy-cost"' not in details_html
    assert 'id="index-raw"' in details_html
    assert 'id="index-raw-body"' in details_html
    assert 'id="index-raw"' not in index_html
    assert 'id="index-raw-body"' not in index_html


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


def test_accuracy_cost_data_contract():
    lb, fo, sim = _validate_files()
    F = fo["fields_total"]
    assert F == 110
    sim_by = {a["arm"]: a for a in sim["arms"]}
    fo_by = {a["arm"]: a for a in fo["arms"]}
    lb_by = {a["arm"]: a for a in lb["arms"]}
    anchors = {"raw_history", "no_memory"}
    memory = [a["arm"] for a in lb["arms"] if a["arm"] not in anchors]
    assert len(memory) == 13
    rows = {}
    for arm in memory:
        o = fo_by[arm]
        s = sim_by[arm]
        assert (
            abs(o["correct_mean"] + o["incorrect_mean"] + o["unknown_mean"] - F) < 1e-9
        )
        assert len(o["correct_per_repeat"]) == 5
        assert len(s["memory_usd_per_repeat"]) == 5
        assert len(s["agent_usd_per_repeat"]) == 5
        acc = [v / F for v in o["correct_per_repeat"]]
        rows[arm] = {
            "P": o["correct_mean"],
            "W": o["incorrect_mean"],
            "U": o["unknown_mean"],
            "accuracy": o["correct_mean"] / F,
            "errors": o["incorrect_mean"] / F,
            "unknown": o["unknown_mean"] / F,
            "acc_min": min(acc),
            "acc_max": max(acc),
            "C_build": s["memory_usd_mean"],
            "C_agent": s["agent_usd_mean"],
            "build_min": min(s["memory_usd_per_repeat"]),
            "build_max": max(s["memory_usd_per_repeat"]),
            "agent_min": min(s["agent_usd_per_repeat"]),
            "agent_max": max(s["agent_usd_per_repeat"]),
            "local": "not_applicable" in (lb_by[arm].get("memory_cost_status") or []),
        }
    acc_order = sorted(
        memory,
        key=lambda arm: (
            -rows[arm]["accuracy"],
            rows[arm]["errors"],
            rows[arm]["unknown"],
            arm,
        ),
    )
    build_order = sorted(memory, key=lambda arm: (rows[arm]["C_build"], arm))
    agent_order = sorted(memory, key=lambda arm: (rows[arm]["C_agent"], arm))
    assert acc_order == [
        "claude_mem",
        "ledgermind",
        "langmem",
        "honcho",
        "hindsight",
        "reme",
        "graphiti",
        "sqlite_fts5",
        "mem0_oss",
        "cognee",
        "supermemory",
        "letta",
        "memobase",
    ]
    assert build_order == [
        "sqlite_fts5",
        "mem0_oss",
        "memobase",
        "hindsight",
        "ledgermind",
        "reme",
        "honcho",
        "langmem",
        "letta",
        "claude_mem",
        "graphiti",
        "cognee",
        "supermemory",
    ]
    assert agent_order == [
        "hindsight",
        "memobase",
        "mem0_oss",
        "langmem",
        "ledgermind",
        "sqlite_fts5",
        "reme",
        "letta",
        "cognee",
        "claude_mem",
        "honcho",
        "graphiti",
        "supermemory",
    ]
    assert rows["sqlite_fts5"]["local"] is True
    assert rows["sqlite_fts5"]["C_build"] == 0.0
    assert all(not rows[arm]["local"] for arm in memory if arm != "sqlite_fts5")
    assert rows["claude_mem"]["acc_min"] == 107 / F
    assert rows["claude_mem"]["acc_max"] == 108 / F
    assert rows["supermemory"]["errors"] == 29.0 / F
    # Cost/accuracy fields and orders do not depend on λ or w
    node = _node_output()
    default = node["indexGrid"]["10-0.5"]["rows"]
    invariant_keys = (
        "accuracy",
        "errors",
        "unknown",
        "C_build",
        "C_agent",
        "buildMult",
        "agentMult",
        "C_build_r",
        "C_agent_r",
        "agentRatioRaw",
        "local_build",
    )
    for key, grid in node["indexGrid"].items():
        for arm in memory:
            for field in invariant_keys:
                assert grid["rows"][arm][field] == default[arm][field], (
                    key,
                    arm,
                    field,
                )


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
