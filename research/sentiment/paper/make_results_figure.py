"""Draw the two-panel Amazon results figure from the committed confirmation reports.

Left: macro-F1 of every model on the 16,000 held-out confirmation reviews.
Right: how much better fine labels are than coarse labels (coarse minus fine
log-loss) as the training set grows, for the relation-gate model.

Run from the repository root:
    uv run --no-project --python 3.11 --with matplotlib==3.9.2 --with numpy==1.26.4 \
        python -B research/sentiment/paper/make_results_figure.py
(matplotlib 3.9.2 fails on Python 3.15, so pin 3.11 as in the project environment.)
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path("research/sentiment/results")
OUT = Path("research/sentiment/paper/figures")
STANDARDS = [("deu.rst.pcc", "PCC"), ("nld.rst.nldt", "NLDT"), ("eng.erst.gum", "GUM/eRST"),
             ("eng.rst.rstdt", "RST-DT")]
# Validated categorical slots 1-4 (adjacent CVD and normal-vision checks pass on white).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#1d2329", "#5b6672", "#e3e8ee"


def load(name):
    return json.loads((RESULTS / name).read_text())


def main():
    comparison = load("amazon-confirm-baseline-comparison-v1.json")["conditions"]
    primary = load("amazon-confirm-primary-report-v1.json")["conditions"]
    curve = load("amazon-confirm-curve-report-v1.json")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.05, 1]})

    # Left panel: one row per model family; RST rows show one dot per standard.
    rows = [
        ("Fine-tuned roberta-base", [comparison["roberta-base"]["macro_f1"]], None),
        ("RST gate, fine labels", [primary[f"{key}/fine"]["macro_f1"] for key, _ in STANDARDS], COLORS),
        ("RST gate, coarse labels", [primary[f"{key}/coarse"]["macro_f1"] for key, _ in STANDARDS], COLORS),
        ("RST gate, unlabeled links", [primary[f"{key}/unlabeled"]["macro_f1"] for key, _ in STANDARDS], COLORS),
        ("Bag of words (TF-IDF)", [comparison["tfidf_lr"]["macro_f1"]], None),
    ]
    for y, (label, values, colors) in enumerate(reversed(rows)):
        if colors is None:
            left.scatter(values, [y] * len(values), s=70, color=INK, zorder=3, edgecolor="white", linewidth=1.5)
            left.annotate(f"{values[0]:.3f}", (values[0], y), xytext=(0, 9), textcoords="offset points",
                          ha="center", fontsize=9, color=INK)
        else:
            left.hlines(y, min(values), max(values), color=INK2, linewidth=1, zorder=1)
            left.scatter(values, [y] * len(values), s=60, c=colors, zorder=3, edgecolor="white", linewidth=1.5)
            left.annotate(f"{min(values):.3f}–{max(values):.3f}", (max(values), y), xytext=(8, -3),
                          textcoords="offset points", fontsize=9, color=INK)
    left.set_yticks(range(len(rows)))
    left.set_yticklabels([label for label, _, _ in reversed(rows)])
    left.set_xlim(0.86, 0.955)
    left.set_ylim(-0.6, len(rows) - 0.4)
    left.grid(axis="x", color=GRID, linewidth=0.8)
    left.set_axisbelow(True)
    left.set_xlabel("Macro-F1 on 16,000 held-out Amazon reviews (higher is better)")
    left.set_title("Where every model lands", loc="left", fontsize=12, fontweight="bold", color=INK)

    # Right panel: fine's advantage over coarse as training data grows.
    sizes = curve["sizes"]
    numeric = [12800 if size == "full" else size for size in sizes]
    for (key, name), color in zip(STANDARDS, COLORS):
        rows_by_size = curve["inventories"][key]["by_training_size"]
        advantage = [-1000 * rows_by_size[str(size)]["fine_minus_coarse"] for size in sizes]
        right.plot(numeric, advantage, color=color, linewidth=2, marker="o", markersize=6,
                   markeredgecolor="white", markeredgewidth=1.2, zorder=3, label=name)
        right.annotate(name, (numeric[-1], advantage[-1]), xytext=(8, 0), textcoords="offset points",
                       va="center", fontsize=9, color=INK)
    right.axhline(0, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    right.text(5600, -0.15, "no difference", fontsize=8.5, color=INK2, va="top", ha="center")
    right.axvline(1600, color=GRID, linewidth=6, zorder=1)
    right.text(1750, 4.25, "earlier 2,000-review\nexperiment", fontsize=8.5, color=INK2, ha="left", va="top")
    right.set_xscale("log", base=2)
    right.set_xticks(numeric)
    right.set_xticklabels(["1k", "2k", "4k", "8k", "12.8k"])
    right.minorticks_off()
    right.set_xlim(900, 21000)
    right.set_ylim(-2.0, 4.4)
    right.grid(axis="y", color=GRID, linewidth=0.8)
    right.set_axisbelow(True)
    right.set_xlabel("Training reviews per fold (log scale)")
    right.set_ylabel("Fine labels better by (log-loss × 10⁻³)")
    right.set_title("Fine labels pay off with more data", loc="left", fontsize=12,
                    fontweight="bold", color=INK)
    right.legend(loc="lower right", frameon=False, fontsize=8.5, ncol=2)

    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.01, 0.035, "Coloured dots and lines: the four RST standards. Random guessing scores 0.50, "
             "off the left panel's scale.", fontsize=8.5, color=INK2)
    fig.text(0.01, 0.005, "Amazon Reviews '23 confirmation cohort, five-fold held-out predictions. "
             "Fine beat coarse in all four standards at full size (Holm p ≤ .014). "
             "Source: research/sentiment/results/amazon-confirm-*-v1.json",
             fontsize=8, color=INK2)
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"amazon-results.{suffix}", dpi=200, facecolor="white", bbox_inches="tight",
                    pad_inches=0.15)
    print(f"Wrote {OUT}/amazon-results.png and .pdf")


if __name__ == "__main__":
    main()
