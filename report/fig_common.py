"""Shared style + drawing helpers for report figures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Reference categorical palette, fixed order (dataviz method).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
TINT = {BLUE: "#eef4fc", ORANGE: "#fff2ea", AQUA: "#eaf8f2", YELLOW: "#fff8e6",
        MAGENTA: "#fdf0f5", VIOLET: "#f1effc", RED: "#fdeeee", INK2: "#f6f6f4"}
SEQ = ["#c9c8c2", "#86b6ef", "#2a78d6", "#104281"]  # grade 0..3 (sequential blue)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "legend.frameon": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
    "mathtext.fontset": "cm",
})


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def save(fig, name: str, dpi: int = 220) -> None:
    fig.savefig(OUT / name, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote", name)


def canvas(w: float, h: float):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color=INK2, bold=False, size=8.5, fill=True, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.06",
                                fc=TINT.get(color, "#ffffff") if fill else "#ffffff",
                                ec=color, lw=1.2))
    tx = x + w / 2 if align == "center" else x + 0.08
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, a, b, color=INK2, lw=1.1, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def diamond(ax, cx, cy, w, h, text, color=VIOLET, size=8):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, fc=TINT[color], ec=color, lw=1.2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.2)


def label(ax, x, y, text, size=7.5, color=INK2, **kw):
    ax.text(x, y, text, fontsize=size, color=color, **kw)
