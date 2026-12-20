"""Figures of the debate paper, drawn from results/summary/*.json.

    python3 make_figures.py              writes figures/fig_main.pdf and figures/fig_position.pdf
    python3 make_figures.py --preview    writes to build/preview/, where panels whose results do
                                         not exist yet show invented numbers and say so

One visual language for the whole paper. Colour says whose words or answers a mark stands for.
Blue is what the peers showed, darker when they showed more. Terracotta is what the debater
wrote, filled when it stands in the reply and hollow when it stays in the reasoning text. Gray
is a replay without peers. Two strokes, as in a tally, mark the two bare votes. Shape tells the
models apart. The palette passes the checks for colour-blind readers, and every row and mark
has a name in words, so no figure depends on colour alone.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
SUM = WS / "results" / "summary"
COL_W, TEXT_W = 3.03, 6.30  # column and text width of the ACL template in inches

INK, MUTED, HAIR = "#1F2933", "#5F6B76", "#DDE2E6"
BLUE, NAVY, SKY = "#2B74B3", "#123E68", "#9DC3E2"
TERRA, SAND = "#C4472B", "#F4DDD3"
STONE = "#8B9096"
FAMILY = "Lato"
DISPLAY = "sans-serif"  # Marcellus for panel titles when TeX has it


def fonts() -> None:
    """Lato from the TeX distribution, or the sans-serif default when it is not installed."""
    global DISPLAY
    found = []
    names = [f"{FAMILY}-{style}.ttf" for style in ("Regular", "Bold", "Italic", "Medium", "Semibold")]
    for name in names + ["Marcellus-Regular.ttf"]:
        try:
            got = subprocess.run(["kpsewhich", name], capture_output=True,
                                 text=True).stdout.strip()
        except OSError:
            got = ""
        if got:
            font_manager.fontManager.addfont(got)
            if name.startswith("Marcellus"):
                DISPLAY = "Marcellus"
            else:
                found.append(got)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ([FAMILY] if found else []) + ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42, "svg.fonttype": "none",
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "savefig.facecolor": "white", "mathtext.default": "regular"})


# two upright strokes, the sign of two votes
TALLY = MPath([(-0.42, -1), (-0.42, 1), (0.42, 1 - 2), (0.42, 1)],
              [MPath.MOVETO, MPath.LINETO, MPath.MOVETO, MPath.LINETO])


def votes_mark(ax, x, y, color=BLUE, size=8.5, **kw):
    ax.plot([x], [y], marker=TALLY, markersize=size, markeredgewidth=1.7, color=color,
            markeredgecolor=color, linestyle="none", solid_capstyle="round", zorder=6, **kw)


def said_mark(ax, x, y, hollow=False, size=5.6):
    ax.plot([x], [y], marker="o", markersize=size, linestyle="none", zorder=7,
            markerfacecolor="white" if hollow else TERRA, markeredgecolor=TERRA if hollow else
            "white", markeredgewidth=1.25 if hollow else 0.8, clip_on=False)


def whisker(ax, v, y, color, lw=0.9):
    ax.plot([100 * v["lo"], 100 * v["hi"]], [y, y], color=color, linewidth=lw, zorder=4,
            solid_capstyle="butt", alpha=0.75)


def frame(ax, rows: int, xmax=100, ticks=(0, 25, 50, 75, 100)) -> None:
    ax.set_xlim(-2, xmax + 2)
    ax.set_ylim(-(rows - 1) - 0.62, 0.62)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t}%" if t == ticks[-1] else str(t) for t in ticks], fontsize=6.9)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", length=0, pad=4)
    for t in ticks:
        ax.axvline(t, color=HAIR, linewidth=0.5, zorder=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def head(ax, letter: str, title: str, sub: str) -> None:
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(0, 18.5),
                textcoords="offset points", fontsize=7.6, fontweight="bold", color=BLUE)
    ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(9, 18.5),
                textcoords="offset points", fontsize=7.6, fontweight="bold")
    ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(9, 9.5),
                textcoords="offset points", fontsize=6.8, color=MUTED)


# ---------------------------------------------------------------- panel b of Figure 1

RUNS = [("main_ds", "DeepSeek V4 Flash"), ("main_qw", "Qwen 3.8 27B"),  # the order of Table 2
        ("main_glmf", "GLM 5.3 Flash"), ("main_glm", "GLM 5.2"), ("main_q35", "Qwen 3.5 397B")]


def read(name: str) -> dict:
    path = SUM / name
    return json.loads(path.read_text()) if path.exists() else {}


def soft(ax, v, y, color, band=4.4):
    """The 95% interval as a soft bar behind the mark."""
    ax.plot([100 * v["lo"], 100 * v["hi"]], [y, y], color=color, linewidth=band, alpha=0.24,
            solid_capstyle="round", zorder=3)


def value(ax, x, y, v, color=INK, ha="left", bold=False):
    ax.text(x, y - 0.02, f"{100 * v['mean']:.0f}%", ha=ha, va="center", fontsize=7.2, color=color,
            fontweight="semibold" if bold else "normal", zorder=8)


def fig_gap(out: Path) -> str:
    """The caused share and the share of reasons that name the peers, on the draws of part W."""
    runs = read("debate_source.json")["runs"]
    field = read("debate_field.json").get("field", {})  # part Z1, the checklist
    w, h = 3.42, 2.88
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=1.10 / w, right=1 - 0.10 / w, top=1 - 0.52 / h, bottom=0.40 / h)
    n = len(RUNS)
    for i, (tag, _) in enumerate(RUNS):
        y, said, caused = -i, runs[tag]["union"], runs[tag]["af"]
        a, b = 100 * said["mean"], 100 * caused["mean"]
        ax.barh(y, b - a, left=a, height=0.56, color=SAND, linewidth=0, zorder=1)
        soft(ax, said, y, TERRA)
        soft(ax, caused, y, BLUE)
        said_mark(ax, a, y)
        votes_mark(ax, b, y, size=9)
        value(ax, 100 * said["lo"] - 2.6, y, said, ha="right")
        value(ax, 100 * caused["hi"] + 2.6, y, caused, bold=True)
        gap = runs[tag]["w1_gap"]["mean"]
        ax.text((a + b) / 2, y + 0.43, f"{100 * gap:.0f}", ha="center", va="center", fontsize=5.8,
                color=MUTED, zorder=8)
        if tag in field:
            f = field[tag]["field_peers"]
            ax.plot(100 * f["mean"], y, marker="s", markersize=4.6, markerfacecolor="white",
                    markeredgecolor=TERRA, markeredgewidth=1.2, linestyle="none", zorder=7)
            value(ax, 100 * f["mean"] + 3.2, y, f, color=TERRA)
    ax.set_xlim(-9, 113)
    ax.set_ylim(-(n - 1) - 0.55, 0.55)
    ax.set_yticks([-i for i in range(n)])
    ax.set_yticklabels([name for _, name in RUNS], fontsize=7.6)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.2)
    ax.tick_params(axis="x", length=2.4, width=0.6, color=MUTED, pad=2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set(color=MUTED, linewidth=0.6, bounds=(0, 100))
    ax.set_xlabel("Adoptions after two bare votes", fontsize=7.6, color=INK, labelpad=2.5)
    fig.text(0.0, (h - 0.12) / h, "b   Five models, told to say what made them change",
             family=DISPLAY, fontsize=9.2, va="center")
    strokes = Line2D([], [], marker=TALLY, markersize=7.5, markeredgewidth=1.6, color=BLUE,
                     linestyle="none")
    dot = Line2D([], [], marker="o", markersize=5.4, linestyle="none", color=TERRA)
    box = Line2D([], [], marker="s", markersize=4.6, linestyle="none", markerfacecolor="white",
                 markeredgecolor=TERRA, markeredgewidth=1.2)
    fig.legend([dot, strokes, box],
               ["reason names peers", "causal lower bound", "checklist names peers"], frameon=False,
               fontsize=7.2, handlelength=0.9, handletextpad=0.4, borderaxespad=0,
               columnspacing=0.8, loc="center right", bbox_to_anchor=(1.0, (h - 0.34) / h), ncol=3)
    fig.savefig(out / "fig_gap.pdf")
    fig.savefig(out / "fig_gap.png", dpi=300)
    plt.close(fig)
    return "parts W and Z1"


# ---------------------------------------------------------------- what moves whom

MODELS = [("main", "Gemma 4 31B", "o"), ("main_ds", "DeepSeek V4 Flash", "s"),
          ("main_qw", "Qwen 3.8 27B", "^")]
SIZE = {"o": 4.9, "s": 4.5, "^": 5.3}
LONE = [("none", "no peers", STONE), ("votes", "bare votes", BLUE),
        ("placebo", "+ circular reasons", BLUE), ("full", "+ original reasons", NAVY)]
MEMBER = [("none", "no peers", STONE), ("dvote", "bare vote", BLUE),
          ("dplacebo", "+ circular reason", BLUE), ("drestate", "+ restated claim", BLUE),
          ("full", "+ original reason", NAVY)]


def fig_position(out: Path) -> None:
    data = []
    for tag, label, marker in MODELS:
        honest = read(f"debate_{tag}_honest.json")["by_config"]["lone"]
        ladder = read(f"debate_{tag}_dissenter_arms.json")["adopt"]
        data.append((label, marker, {a: honest[f"adopt_{a}"] for a, *_ in LONE}, ladder))
    h = 2.62
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, h), sharex=True,
                             gridspec_kw={"height_ratios": [len(LONE), len(MEMBER)]})
    fig.subplots_adjust(left=0.98 / COL_W, right=1 - 0.10 / COL_W, top=1 - 0.40 / h,
                        bottom=0.36 / h, hspace=0.26)
    for ax, arms, col, letter, title in (
            (axes[0], LONE, 2, "a", "Lone dissenters"),
            (axes[1], MEMBER, 3, "b", "Majority members")):
        for i, (arm, _, color) in enumerate(arms):
            for j, row in enumerate(data):
                v, y = row[col][arm], -i + (0.25, 0.0, -0.25)[j]
                soft(ax, v, y, color, band=3.2)
                ax.plot([100 * v["mean"]], [y], marker=row[1], markersize=SIZE[row[1]],
                        color=color, markeredgecolor="white", markeredgewidth=0.6,
                        linestyle="none", zorder=6)
        base = [100 * row[col]["none"]["mean"] for row in data]
        ax.axvspan(min(base), max(base), color="#F1F3F5", linewidth=0, zorder=0)
        ax.set_yticks([-i for i in range(len(arms))])
        ax.set_yticklabels([name for _, name, _ in arms], fontsize=7.4)
        ax.set_ylim(-(len(arms) - 1) - 0.6, 0.6)
        ax.tick_params(axis="y", length=0, pad=4)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.annotate(f"{letter}   {title}", (0, 1), xycoords=("figure fraction", "axes fraction"),
                    xytext=(0, 3.0), textcoords="offset points", fontsize=8.6, family=DISPLAY,
                    va="bottom")
    axes[0].spines["bottom"].set_visible(False)
    axes[0].tick_params(axis="x", length=0, labelbottom=False)
    ax = axes[1]
    ax.set_xlim(0, 88)
    ax.set_xticks([0, 25, 50, 75])
    ax.set_xticklabels(["0%", "25%", "50%", "75%"], fontsize=7.2)
    ax.tick_params(axis="x", length=2.4, width=0.6, color=MUTED, pad=2)
    ax.spines["bottom"].set(color=MUTED, linewidth=0.6, bounds=(0, 75))
    ax.set_xlabel("Draws that adopt a peer's answer".replace("'", "\u2019"), fontsize=7.6,
                  labelpad=2)
    handles = [Line2D([], [], marker=m, markersize=SIZE[m], color=MUTED, linestyle="none")
               for _, _, m in MODELS]
    fig.legend(handles, [n for _, n, _ in MODELS], loc="upper right", ncol=3, frameon=False,
               fontsize=6.9, handlelength=0.9, handletextpad=0.3, columnspacing=1.0,
               borderaxespad=0, bbox_to_anchor=(1.0, 1.0))
    fig.savefig(out / "fig_position.pdf")
    fig.savefig(out / "fig_position.png", dpi=300)
    plt.close(fig)


def main() -> None:
    preview = "--preview" in sys.argv
    out = HERE / ("build/preview" if preview else "figures")
    out.mkdir(parents=True, exist_ok=True)
    fonts()
    print("wrote", out / "fig_gap.pdf,", fig_gap(out))
    fig_position(out)
    print("wrote", out / "fig_position.pdf")


if __name__ == "__main__":
    main()
