"""Plot the Level-1 (face-aware CF-384) confusion matrix on the internal test partition.

Reads outputs/visual_frozen_threshold_evaluation/in_distribution_test.json (the frozen,
validation-selected theta_v evaluation on combined_dataset/test) and renders a
publication-quality confusion matrix as both SVG (editable vector) and PNG (300 dpi).

Rows are ground truth ("Real", "AI-generated"); columns are the Level-1 decision
("Below AI-support threshold", "AI-positive visual support"). Cells show counts
and row-percentages. A below-threshold outcome is NOT labelled "Real": it means
insufficient visual AI-origin support, not proof of real origin.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from src import PROJECT_ROOT


def _load_counts(results_path: Path) -> tuple[dict[str, int], float]:
    with results_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    metrics = payload["metrics"] if "metrics" in payload else payload["in_distribution"]
    cm = metrics["confusion_matrix"]
    return cm, float(metrics["threshold"])


def plot_confusion_matrix(
    cm: dict[str, int],
    theta_v: float,
    out_svg: Path,
    out_png: Path,
) -> None:
    counts = np.array(
        [
            [cm["tn"], cm["fp"]],  # Real
            [cm["fn"], cm["tp"]],  # AI-generated
        ],
        dtype=int,
    )
    row_totals = counts.sum(axis=1, keepdims=True)
    row_pct = counts / row_totals * 100.0

    # Accessible colour scheme: single-hue sequential blue (colour-blind safe;
    # ordering is preserved in greyscale). Off-diagonals are not recoloured red
    # to avoid a good/bad valence — magnitude alone is encoded.
    cmap = LinearSegmentedColormap.from_list(
        "level1_blues",
        ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
    )

    fig, ax = plt.subplots(figsize=(6.6, 5.4), constrained_layout=True)
    im = ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=100, aspect="equal")

    row_labels = ["Real", "AI-generated"]
    col_labels = ["Below AI-support\nthreshold", "AI-positive\nvisual support"]

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(col_labels, fontsize=11)
    ax.set_yticklabels(row_labels, fontsize=11, rotation=90, va="center")
    ax.set_xlabel("Level-1 result", fontsize=12, labelpad=8)
    ax.set_ylabel("Ground truth", fontsize=12, labelpad=8)
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Annotate cells: count (bold) and row-percentage (smaller, muted).
    for i in range(2):
        for j in range(2):
            count = counts[i, j]
            pct = row_pct[i, j]
            text_colour = "white" if pct >= 55 else "#111111"
            ax.text(
                j, i - 0.12,
                f"{count:,}",
                ha="center", va="center",
                fontsize=18, fontweight="bold", color=text_colour,
            )
            ax.text(
                j, i + 0.20,
                f"{pct:.1f}% of row",
                ha="center", va="center",
                fontsize=10, color=text_colour,
            )

    # Row-total annotations on the right.
    for i, total in enumerate(row_totals.ravel()):
        ax.text(
            1.62, i,
            f"n = {int(total):,}",
            ha="left", va="center",
            fontsize=10, color="#333333",
        )

    cbar = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.14)
    cbar.set_label("Row-percentage (%)", fontsize=10)
    cbar.outline.set_visible(False)

    ax.set_title(
        "Level-1 (face-aware CF-384) confusion matrix\n"
        f"Internal test partition · N = {int(counts.sum()):,} · "
        rf"$\theta_v \approx {theta_v:.5f}$",
        fontsize=12, pad=10,
    )

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    results_path = (
        PROJECT_ROOT
        / "outputs"
        / "visual_frozen_threshold_evaluation"
        / "in_distribution_test.json"
    )
    cm, theta_v = _load_counts(results_path)
    assert cm == {"tn": 1355, "fp": 377, "fn": 551, "tp": 1179}, (
        f"Confusion-matrix counts drifted from the dissertation value: {cm}"
    )
    out_dir = PROJECT_ROOT / "outputs" / "figures" / "level1_confusion_matrix"
    plot_confusion_matrix(
        cm,
        theta_v,
        out_dir / "level1_face_aware_cf384_test_confusion_matrix.svg",
        out_dir / "level1_face_aware_cf384_test_confusion_matrix.png",
    )
    print(f"Wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
