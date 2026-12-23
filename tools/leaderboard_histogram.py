#!/usr/bin/env python3
"""Render the leaderboard histogram PNGs (light/dark) from the Space snapshots.

Deterministic render of section 01 (MemROI Index) bars at the headline
defaults lambda=10, k=10: memory arms sorted by mean index descending,
5-repeat min-max whiskers, raw_history / no_memory reference lines and
the visual cap at -10 (exact values stay in the labels). Inputs are
``spaces/leaderboard/data/field-outcomes.json`` and
``spaces/leaderboard/data/cost-simulated.json``; outputs are
``docs/assets/leaderboard-histogram-{light,dark}.png``.

Development dependency: matplotlib (not a core dependency; create a
throwaway venv, e.g. ``uv venv --python 3.12 <venv>`` +
``uv pip install --python <venv>/bin/python matplotlib``, and run this
script with it). Two runs must produce byte-identical files.

Usage::

    python tools/leaderboard_histogram.py [--data-dir DIR] [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import colorsys
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "spaces" / "leaderboard" / "data"
DEFAULT_OUT = ROOT / "docs" / "assets"

LAMBDA = 10.0
K = 10.0
ROUNDS_TOTAL = 323
CAP = -10.0

# arm -> (hue, light lightness %, group); mirrors ARM_META in
# spaces/leaderboard/assets/app.js (permanent color slots).
ARM_META = {
    "no_memory": (42, 34, "built-in"),
    "raw_history": (210, 49, "built-in"),
    "sqlite_fts5": (114, 30, "built-in"),
    "mem0_oss": (282, 56, "external"),
    "ledgermind": (186, 32, "external"),
    "reme": (138, 30, "external"),
    "hindsight": (330, 53, "external"),
    "cognee": (90, 29, "external"),
    "claude_mem": (18, 47, "external"),
    "memobase": (234, 58, "external"),
    "honcho": (162, 30, "external"),
    "letta": (258, 58, "external"),
    "supermemory": (66, 27, "external"),
    "graphiti": (306, 50, "external"),
    "langmem": (354, 55, "external"),
    "mnemocore": (212, 42, "external"),
    "kyb_journal": (150, 45, "external"),
}

THEMES = {
    "light": {
        "bg": "#f2eee3",
        "panel": "#f8f5ee",
        "ink": "#2b2620",
        "muted": "#7a7264",
        "grid": "#ddd6c6",
        "rust": "#b3402a",
        "orange": "#b45309",
        "dark_lightness": None,
    },
    "dark": {
        "bg": "#191410",
        "panel": "#201b16",
        "ink": "#ece5d8",
        "muted": "#a89c8a",
        "grid": "#3d362d",
        "rust": "#e06a4a",
        "orange": "#e08a3c",
        "dark_lightness": 66,
    },
}


def hsl(hue, lightness_pct, sat=0.85):
    return colorsys.hls_to_rgb(hue / 360.0, lightness_pct / 100.0, sat)


def index_value(q, turn):
    if q > 0:
        return 100.0 * q / math.sqrt(turn)
    if q < 0:
        return 100.0 * q * math.sqrt(turn)
    return 0.0


def compute_rows(data_dir):
    fo = json.loads((data_dir / "field-outcomes.json").read_text(encoding="utf-8"))
    sim = json.loads((data_dir / "cost-simulated.json").read_text(encoding="utf-8"))
    fields = fo["fields_total"]
    rounds_per_probe = ROUNDS_TOTAL / 24
    fo_by = {a["arm"]: a for a in fo["arms"]}
    sim_by = {a["arm"]: a for a in sim["arms"]}
    c_no = sim_by["no_memory"]["agent_usd_mean"]

    def per_repeat(arm):
        o, s = fo_by[arm], sim_by[arm]
        out = []
        for j in range(5):
            q = (
                fields
                - o["unknown_per_repeat"][j]
                - LAMBDA * o["incorrect_per_repeat"][j]
            ) / fields
            ax = s["agent_usd_per_repeat"][j] / c_no
            bx = s["memory_usd_per_repeat"][j] / (rounds_per_probe * K * c_no)
            out.append(index_value(q, max(ax + bx, 1.0)))
        return out

    def mean_index(arm):
        o, s = fo_by[arm], sim_by[arm]
        q = (fields - o["unknown_mean"] - LAMBDA * o["incorrect_mean"]) / fields
        ax = s["agent_usd_mean"] / c_no
        bx = s["memory_usd_mean"] / (rounds_per_probe * K * c_no)
        return index_value(q, max(ax + bx, 1.0))

    memory = [a for a in fo_by if a not in ("raw_history", "no_memory")]
    rows = [{"arm": a, "mean": mean_index(a), "repeats": per_repeat(a)} for a in memory]
    rows.sort(key=lambda r: -r["mean"])
    return rows, mean_index("raw_history")


def render(rows, raw_value, theme_name, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    th = THEMES[theme_name]
    n = len(rows)
    fig = plt.figure(figsize=(12.4, 7.5375), dpi=160)
    fig.patch.set_facecolor(th["bg"])

    # header
    fig.text(
        0.015,
        0.935,
        "01",
        fontsize=30,
        family="serif",
        style="italic",
        color=th["rust"],
        va="center",
        ha="left",
    )
    fig.text(
        0.082,
        0.935,
        "MemROI Index",
        fontsize=30,
        family="serif",
        color=th["ink"],
        va="center",
        ha="left",
    )
    line = Line2D(
        [0.012, 0.988],
        [0.895, 0.895],
        transform=fig.transFigure,
        color=th["ink"],
        linewidth=1.2,
    )
    fig.add_artist(line)
    sub_color = th["muted"] if theme_name == "light" else "#b7ab98"
    fig.text(
        0.012,
        0.858,
        "Sorted by MemROI Index descending (best left); 100 = ideal memory (accuracy of raw_history, zero build",
        fontsize=11.5,
        color=sub_color,
        va="center",
        ha="left",
    )
    fig.text(
        0.012,
        0.822,
        "cost, agent cost of no_memory); whiskers = 5-repeat min–max, not a confidence interval. λ = 10, k = 10.",
        fontsize=11.5,
        color=sub_color,
        va="center",
        ha="left",
    )

    ax = fig.add_axes([0.012, 0.285, 0.976, 0.48])
    ax.set_facecolor(th["panel"])
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-12.5, 74)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(th["muted"])
        spine.set_linewidth(1.0)
    for tick in (-10, 20, 40, 50, 60):
        ax.axhline(tick, color=th["grid"], linewidth=0.9, zorder=0)
        ax.text(
            -0.45,
            tick,
            str(tick),
            fontsize=10,
            family="monospace",
            color=th["ink"],
            va="center",
            ha="left",
            zorder=6,
        )
    ax.axhline(0, color=th["ink"], linewidth=1.8, zorder=4)
    ax.text(
        -0.45,
        0,
        "0",
        fontsize=10,
        family="monospace",
        color=th["ink"],
        va="center",
        ha="left",
        zorder=6,
    )
    ax.axhline(
        raw_value, color=th["rust"], linewidth=1.2, linestyle=(0, (4, 3)), zorder=4
    )
    ax.text(
        n - 0.5,
        raw_value + 7.0,
        f"raw_history {raw_value:.2f}",
        fontsize=10.5,
        family="monospace",
        color=th["rust"],
        ha="right",
        va="bottom",
        zorder=6,
    )
    ax.text(
        n - 0.55,
        -3.4,
        "no_memory 0.0",
        fontsize=10,
        family="monospace",
        color=th["ink"],
        ha="right",
        va="center",
        zorder=7,
        bbox=dict(facecolor=th["panel"], edgecolor="none", pad=2.0),
    )

    for i, row in enumerate(rows):
        hue, light_l, group = ARM_META[row["arm"]]
        lightness = th["dark_lightness"] if th["dark_lightness"] else light_l
        color = hsl(hue, lightness)
        value = row["mean"]
        shown = max(value, CAP)
        ax.bar(i, shown, width=0.62, color=color, zorder=3)
        if value < CAP:
            xs = [i - 0.31 + 0.62 * j / 6 for j in range(7)]
            ys = [-9.5 + (0.55 if j % 2 else -0.15) for j in range(7)]
            ax.plot(xs, ys, color=th["panel"], linewidth=1.4, zorder=5)
            ax.plot(
                [i - 0.18, i + 0.18],
                [-10.6, -10.6],
                color=th["orange"],
                linewidth=2.2,
                zorder=6,
            )
        lo = max(min(row["repeats"]), CAP)
        hi = max(row["repeats"])
        ax.plot([i, i], [lo, hi], color=th["ink"], linewidth=1.5, zorder=5)
        ax.plot(
            [i - 0.18, i + 0.18], [hi, hi], color=th["ink"], linewidth=1.5, zorder=5
        )
        if min(row["repeats"]) >= CAP:
            ax.plot(
                [i - 0.18, i + 0.18], [lo, lo], color=th["ink"], linewidth=1.5, zorder=5
            )
        else:
            ax.plot(
                [i - 0.18, i + 0.18],
                [-10.4, -10.4],
                color=th["orange"],
                linewidth=2.2,
                zorder=6,
            )

    # legend (inside panel, top-left)
    ly = 0.738
    fig.text(0.028, ly, "■", fontsize=13, color="#1f7ae0", va="center")
    fig.text(
        0.048,
        ly,
        "MemROI Index (signed scale)",
        fontsize=10.5,
        family="monospace",
        color=th["muted"],
        va="center",
    )
    for artist in (
        Line2D(
            [0.295, 0.295],
            [ly - 0.016, ly + 0.016],
            transform=fig.transFigure,
            color=th["ink"],
            linewidth=1.6,
        ),
        Line2D(
            [0.287, 0.303],
            [ly + 0.016, ly + 0.016],
            transform=fig.transFigure,
            color=th["ink"],
            linewidth=1.6,
        ),
        Line2D(
            [0.287, 0.303],
            [ly - 0.016, ly - 0.016],
            transform=fig.transFigure,
            color=th["ink"],
            linewidth=1.6,
        ),
    ):
        fig.add_artist(artist)
    fig.text(
        0.310,
        ly,
        "5-repeat min–max",
        fontsize=10.5,
        family="monospace",
        color=th["muted"],
        va="center",
    )
    fig.add_artist(
        Line2D(
            [0.452, 0.482],
            [ly, ly],
            transform=fig.transFigure,
            color=th["rust"],
            linewidth=1.6,
            linestyle=(0, (4, 3)),
        )
    )
    fig.text(
        0.488,
        ly,
        "raw_history",
        fontsize=10.5,
        family="monospace",
        color=th["muted"],
        va="center",
    )
    fig.add_artist(
        Line2D(
            [0.588, 0.618],
            [ly, ly],
            transform=fig.transFigure,
            color=th["ink"],
            linewidth=1.8,
        )
    )
    fig.text(
        0.624,
        ly,
        "no_memory = 0",
        fontsize=10.5,
        family="monospace",
        color=th["muted"],
        va="center",
    )
    fig.text(
        0.028,
        0.708,
        "cap −10 (exact value in label, tooltip and aria)",
        fontsize=10.5,
        family="monospace",
        color=th["muted"],
        va="center",
    )

    # bottom labels
    def xfig(i):
        return 0.012 + (i + 0.6) / (n + 0.2) * 0.976

    for i, row in enumerate(rows):
        hue, light_l, group = ARM_META[row["arm"]]
        lightness = th["dark_lightness"] if th["dark_lightness"] else light_l
        color = hsl(hue, lightness)
        x = xfig(i)
        fig.text(
            x,
            0.242,
            str(i + 1),
            fontsize=12,
            weight="bold",
            color=th["ink"],
            ha="center",
            va="center",
        )
        marker = "◆" if group == "built-in" else "●"
        fig.text(x, 0.212, marker, fontsize=10, color=color, ha="center", va="center")
        fig.text(
            x,
            0.184,
            row["arm"],
            fontsize=8.2,
            weight="bold",
            color=th["ink"],
            ha="center",
            va="center",
        )
        fig.text(
            x,
            0.156,
            group.upper(),
            fontsize=8.5,
            color=th["muted"],
            ha="center",
            va="center",
        )
        fig.add_artist(
            Line2D(
                [x - 0.028, x + 0.028],
                [0.143, 0.143],
                transform=fig.transFigure,
                color=color,
                linewidth=1.4,
            )
        )
        vcol = th["orange"] if row["mean"] < CAP else th["ink"]
        fig.text(
            x,
            0.114,
            f"{row['mean']:.1f}",
            fontsize=12,
            weight="bold",
            color=vcol,
            ha="center",
            va="center",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=th["bg"], metadata={})
    plt.close(fig)
    print(f"wrote {out_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    rows, raw_value = compute_rows(args.data_dir)
    for theme in ("light", "dark"):
        render(
            rows,
            raw_value,
            theme,
            args.output_dir / f"leaderboard-histogram-{theme}.png",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
