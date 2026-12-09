"""Generate report figures from the project's saved JSON artifacts only.

This script performs no model inference or training. Run it from any directory;
all paths are resolved relative to this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


REPORT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = REPORT_DIR.parent
FIGURE_DIR = REPORT_DIR / "figures"
COMPARISON_PATH = PROJECT_ROOT / "results" / "comparison" / "comparison_results.json"
ATTACK_PATH = (
    PROJECT_ROOT
    / "results"
    / "baseline_paper_5"
    / "adversarial_attacks"
    / "adversarial_results.json"
)

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#8B5CF6"
GRAY = "#5B6573"
LIGHT_BLUE = "#56B4E9"
DARK_BLUE = "#004C6D"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.5,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "figure.dpi": 180,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.pdf")
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=300)
    plt.close(fig)


def workflow_figure() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 2.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    nodes = [
        (0.15, 2.15, 1.55, 0.65, "Upstream HyperSL\nsource + weights", BLUE),
        (2.15, 2.15, 1.55, 0.65, "Project wrapper\nand Indian Pines", GREEN),
        (4.15, 2.15, 1.55, 0.65, "Clean downstream\nfine-tuning", ORANGE),
        (6.15, 2.15, 1.55, 0.65, "Gaussian, FGSM,\nand PGD tests", PURPLE),
        (4.15, 0.45, 1.55, 0.65, "PGD-10 adversarial\nfine-tuning", ORANGE),
        (6.15, 0.45, 1.55, 0.65, "Defended-model\nevaluation", PURPLE),
        (8.15, 1.30, 1.55, 0.65, "Robustness\ncomparison", GRAY),
    ]
    for x, y, w, h, label, color in nodes:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.06",
            facecolor="white", edgecolor=color, linewidth=1.4,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=5.9)

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        ax.annotate("", xy=end, xytext=start,
                    arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#333333"})

    arrow((1.70, 2.48), (2.15, 2.48))
    arrow((3.70, 2.48), (4.15, 2.48))
    arrow((5.70, 2.48), (6.15, 2.48))
    arrow((4.93, 2.15), (4.93, 1.10))
    arrow((5.70, 0.78), (6.15, 0.78))
    arrow((7.70, 2.48), (8.53, 1.95))
    arrow((7.70, 0.78), (8.53, 1.30))
    save(fig, "workflow")


def gaussian_figure(comparison: dict) -> None:
    baseline = comparison["baseline"]
    defended = comparison["finetuned"]
    x = np.array([row["sigma"] for row in baseline["noise"]])
    y_base = 100 * np.array([row["overall_accuracy"] for row in baseline["noise"]])
    y_def = 100 * np.array([row["overall_accuracy"] for row in defended["noise"]])
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.plot(x, y_base, "o-", color=BLUE, label="Clean fine-tuned")
    ax.plot(x, y_def, "s--", color=ORANGE, label="Adversarially fine-tuned")
    ax.set_xscale("log")
    ax.set_xlabel(r"Gaussian standard deviation $\sigma$ (log scale)")
    ax.set_ylabel("Overall accuracy (%)")
    ax.set_xticks(
        x,
        [
            "$1\\times10^{-3}$",
            "$5\\times10^{-3}$",
            "$1\\times10^{-2}$",
            "$5\\times10^{-2}$",
            "$1\\times10^{-1}$",
        ],
        rotation=30,
    )
    ax.get_xaxis().set_tick_params(which="minor", labelbottom=False)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower left", frameon=True)
    save(fig, "gaussian_noise")


def attack_series(rows: list[dict], steps: int | None = None) -> np.ndarray:
    selected = rows if steps is None else [r for r in rows if r["num_iterations"] == steps]
    selected = sorted(selected, key=lambda r: r["eps"])
    return 100 * np.array([r["robust_accuracy"] for r in selected])


def baseline_attack_figure(attacks: dict) -> None:
    eps = np.array(sorted({row["eps"] for row in attacks["fgsm"]}))
    labels = ["0.001", "0.005", "0.010"]
    pos = np.arange(len(eps))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), constrained_layout=True)
    bars = axes[0].bar(pos, attack_series(attacks["fgsm"]), width=0.58, color=BLUE)
    axes[0].bar_label(bars, fmt="%.1f", padding=2, fontsize=7)
    axes[0].set_title("(a) FGSM vulnerability")
    axes[0].set_xlabel(r"Perturbation budget $\epsilon$")
    axes[0].set_ylabel("Robust overall accuracy (%)")
    axes[0].set_xticks(pos, labels)
    axes[0].set_ylim(0, 100)

    width = 0.25
    for offset, steps, color in [(-width, 10, LIGHT_BLUE), (0, 20, BLUE), (width, 30, DARK_BLUE)]:
        bars = axes[1].bar(
            pos + offset, attack_series(attacks["pgd"], steps), width,
            color=color, label=f"PGD-{steps}",
        )
        axes[1].bar_label(bars, fmt="%.1f", padding=2, fontsize=6.2)
    axes[1].set_title("(b) PGD vulnerability")
    axes[1].set_xlabel(r"Perturbation budget $\epsilon$")
    axes[1].set_ylabel("Robust overall accuracy (%)")
    axes[1].set_xticks(pos, labels)
    axes[1].set_ylim(0, 100)
    axes[1].legend(loc="upper right", frameon=True, ncol=3, columnspacing=0.7, handlelength=1.2)
    save(fig, "baseline_attacks")


def defense_figure(comparison: dict) -> None:
    labels = ["0.001", "0.005", "0.010"]
    baseline = comparison["baseline"]
    defended = comparison["finetuned"]
    pos = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45))
    for ax, key, title in [
        (axes[0], "fgsm", "(a) FGSM robustness"),
        (axes[1], "pgd", "(b) PGD-20 robustness"),
    ]:
        y_base = 100 * np.array([r["robust_accuracy"] for r in baseline[key]])
        y_def = 100 * np.array([r["robust_accuracy"] for r in defended[key]])
        bars_base = ax.bar(pos - width / 2, y_base, width, color=BLUE, label="Clean fine-tuned")
        bars_def = ax.bar(pos + width / 2, y_def, width, color=ORANGE, label="Adversarially fine-tuned")
        for bars in (bars_base, bars_def):
            for bar in bars:
                value = bar.get_height()
                if value >= 90:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value - 2.2,
                        f"{value:.1f}",
                        ha="center",
                        va="top",
                        color="white",
                        fontsize=6.5,
                    )
                else:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 2.0,
                        f"{value:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                    )
        ax.set_title(title)
        ax.set_xlabel(r"Perturbation budget $\epsilon$")
        ax.set_ylabel("Robust overall accuracy (%)")
        ax.set_xticks(pos, labels)
        ax.set_ylim(0, 100)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.23, top=0.78, wspace=0.34)
    save(fig, "defense_comparison")


def waterfall_figure(comparison: dict) -> None:
    clean = 100 * comparison["baseline"]["clean"]["overall_accuracy"]
    attacked = 100 * next(
        row["robust_accuracy"] for row in comparison["baseline"]["pgd"]
        if row["eps"] == 0.005
    )
    defended = 100 * next(
        row["robust_accuracy"] for row in comparison["finetuned"]["pgd"]
        if row["eps"] == 0.005
    )
    reduction = clean - attacked
    improvement = defended - attacked
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    x = np.arange(4)
    ax.bar(x[0], clean, color=BLUE, width=0.62)
    ax.bar(x[1], -reduction, bottom=clean, color="#CC6677", width=0.62)
    ax.bar(x[2], improvement, bottom=attacked, color="#44AA99", width=0.62)
    ax.bar(x[3], defended, color=ORANGE, width=0.62)
    ax.plot([x[0] + 0.31, x[1] - 0.31], [clean, clean], color=GRAY, lw=0.8)
    ax.plot([x[1] + 0.31, x[2] - 0.31], [attacked, attacked], color=GRAY, lw=0.8)
    ax.plot([x[2] + 0.31, x[3] - 0.31], [defended, defended], color=GRAY, lw=0.8)
    ax.text(x[0], clean - 3, f"{clean:.2f}", ha="center", va="top", fontsize=7, color="white")
    ax.text(x[1], clean - reduction / 2, f"-{reduction:.2f} pp", ha="center", va="center", fontsize=7, color="white", rotation=90)
    ax.text(x[1], attacked - 3, f"{attacked:.2f}", ha="center", va="top", fontsize=7)
    ax.text(x[2], attacked + improvement / 2, f"+{improvement:.2f} pp", ha="center", va="center", fontsize=7, color="white", rotation=90)
    ax.text(x[3], defended - 3, f"{defended:.2f}", ha="center", va="top", fontsize=7, color="white")
    ax.set_xticks(x, ["Clean", "PGD-20\nreduction", "Adversarial\ntraining gain", "Defended\nPGD-20"])
    ax.set_ylabel("Overall accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title(r"Representative PGD-20 result ($\epsilon=0.005$)")
    save(fig, "pgd20_waterfall")


def per_class_figure(comparison: dict) -> None:
    baseline = 100 * np.array(comparison["baseline"]["clean"]["per_class_accuracy"])
    defended = 100 * np.array(comparison["finetuned"]["clean"]["per_class_accuracy"])
    classes = np.arange(1, 17)
    labels = [
        "Alfalfa", "Corn\nno-till", "Corn\nmin-till", "Corn", "Grass\npasture", "Grass\ntrees",
        "Grass\nmowed", "Hay\nwindrowed", "Oats", "Soybean\nno-till", "Soybean\nmin-till",
        "Soybean\nclean", "Wheat", "Woods", "Bldg.-grass-\ntrees", "Stone-steel\ntowers",
    ]
    width = 0.39
    fig, ax = plt.subplots(figsize=(7.1, 2.55))
    ax.bar(classes - width / 2, baseline, width, color=BLUE, label="Clean fine-tuned")
    ax.bar(classes + width / 2, defended, width, color=ORANGE, label="Adversarially fine-tuned")
    ax.set_xlabel("Indian Pines class")
    ax.set_ylabel("Per-class accuracy (%)")
    ax.set_xticks(classes, labels, rotation=45, ha="right")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=True, ncol=2)
    save(fig, "per_class_accuracy")


def main() -> None:
    ieee_style()
    comparison = load_json(COMPARISON_PATH)
    attacks = load_json(ATTACK_PATH)
    workflow_figure()
    gaussian_figure(comparison)
    baseline_attack_figure(attacks)
    defense_figure(comparison)
    waterfall_figure(comparison)
    per_class_figure(comparison)
    print(f"Generated figures in {FIGURE_DIR}")


if __name__ == "__main__":
    main()
