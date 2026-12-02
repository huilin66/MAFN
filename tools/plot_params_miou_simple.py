"""Compact parameter--mIoU trend for the MAFN branch configurations.

This is the baseline-free version of ``plot_params_miou_tradeoff.py`` intended
as a small auxiliary panel (for example below Fig. 1).  Only the 1--4 branch
capacity curves and the complete MAFN are drawn; the seven external baseline
models are intentionally omitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

from plot_params_miou_tradeoff import (
    BACKBONE_MARKERS,
    BRANCH_COLORS,
    FULL_MAFN,
    MAFN,
)


def plot(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(2.75, 1.65))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.set_xscale("log")
    ax.set_xlim(20, 230)
    ax.set_ylim(0.795, 0.875)
    ax.set_xticks([30, 60, 120, 200])
    ax.set_xticklabels(["30", "60", "120", "200"])
    ax.set_yticks([0.80, 0.82, 0.84, 0.86])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel("Params (M)", fontsize=7, labelpad=2)
    ax.set_ylabel("mIoU", fontsize=7, labelpad=2)
    ax.tick_params(axis="both", labelsize=6, length=2.5, pad=2)
    ax.grid(axis="both", color="#B0B8C1", alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)

    for branch in sorted(BRANCH_COLORS):
        points = [item for item in MAFN if item[1] == branch]
        points.sort(key=lambda item: item[3])
        ax.plot(
            [item[3] for item in points],
            [item[4] for item in points],
            color=BRANCH_COLORS[branch],
            linewidth=1.25,
            alpha=0.78,
            zorder=2,
        )
        for short, _, backbone, params, miou in points:
            ax.scatter(
                params,
                miou,
                s=24,
                marker=BACKBONE_MARKERS[backbone],
                facecolors=BRANCH_COLORS[branch],
                edgecolors="white",
                linewidths=0.5,
                zorder=5,
            )

    ax.scatter(
        FULL_MAFN[1],
        FULL_MAFN[2],
        s=72,
        marker="*",
        facecolors="#D62728",
        edgecolors="#8B0000",
        linewidths=0.7,
        zorder=7,
    )

    # Label only the curve endpoints and the complete model; the compact
    # panel does not need a second legend.
    endpoints = []
    for branch in sorted(BRANCH_COLORS):
        points = sorted([item for item in MAFN if item[1] == branch], key=lambda item: item[3])
        endpoints.append((f"{branch}B", points[-1][3], points[-1][4], BRANCH_COLORS[branch]))
    for label, x, y, color in endpoints:
        offset = (-12, -3) if label == "4B" else (4, 4)
        ax.annotate(
            label,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.2,
            color=color,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    ax.annotate(
        "MAFN ({:.4f})".format(FULL_MAFN[2]),
        xy=(FULL_MAFN[1], FULL_MAFN[2]),
        xytext=(-16, 11),
        textcoords="offset points",
        fontsize=6.2,
        color="#B22222",
        fontweight="bold",
        ha="right",
        va="bottom",
        arrowprops={
            "arrowstyle": "-|>",
            "color": "#B22222",
            "linewidth": 0.9,
            "shrinkA": 2,
            "shrinkB": 4,
        },
        annotation_clip=False,
    )

    # Backbone marker key in the lower-right corner.  The branch curves encode
    # the number of streams, while the marker shape encodes the ConvNeXt size.
    backbone_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="none",
            markerfacecolor="#9CA3AF",
            markeredgecolor="white",
            markersize=5.2,
            label=backbone,
        )
        for backbone, marker in BACKBONE_MARKERS.items()
    ]
    ax.legend(
        handles=backbone_handles,
        title="ConvNeXt Backbone",
        loc="lower right",
        bbox_to_anchor=(0.995, 0.015),
        ncol=2,
        fontsize=5.6,
        title_fontsize=5.8,
        frameon=True,
        framealpha=0.92,
        edgecolor="#D1D5DB",
        handletextpad=0.25,
        columnspacing=0.65,
        borderpad=0.3,
        labelspacing=0.25,
    )

    fig.tight_layout(pad=0.25)
    pdf_path = output_dir / "params_miou_tradeoff_simple.pdf"
    png_path = output_dir / "params_miou_tradeoff_simple.png"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pdf_path, png_path = plot(args.output_dir)
    print(f"wrote {pdf_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
