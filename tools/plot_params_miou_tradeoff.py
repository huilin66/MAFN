"""Plot the C2Seg-BW parameter--mIoU trade-off for the paper.

The baseline and MAFN values are taken from the IEEE manuscript's BW tables.
The two newly completed capacity runs use the best-validation checkpoints:
2B-Base (mIoU 0.8547) and 3B-Small (mIoU 0.8592).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import Bbox


BASELINES = [
    ("UNet", 13.48, 0.7086),
    ("OCRNet", 12.19, 0.7283),
    ("HighDAN", 16.65, 0.7269),
    ("DeepLabV3+", 26.83, 0.7825),
    ("SegFormer", 27.73, 0.7464),
    ("UPerNet", 30.01, 0.8025),
    ("CMX", 141.81, 0.7765),
]


MAFN = [
    ("1B-T", 1, "Tiny", 30.01, 0.8025),
    ("1B-S", 1, "Small", 51.65, 0.8203),
    ("1B-B", 1, "Base", 90.05, 0.8301),
    ("1B-L", 1, "Large", 199.28, 0.8379),
    ("2B-T", 2, "Tiny", 58.50, 0.8342),
    ("2B-S", 2, "Small", 101.77, 0.8460),
    ("2B-B", 2, "Base", 178.51, 0.8547),
    ("3B-T", 3, "Tiny", 87.00, 0.8496),
    ("3B-S", 3, "Small", 151.90, 0.8592),
    ("4B-T", 4, "Tiny", 115.49, 0.8642),
]


FULL_MAFN = ("MAFN", 116.51, 0.8694)

BRANCH_COLORS = {
    1: "#4C78A8",
    2: "#F58518",
    3: "#54A24B",
    4: "#7B2CBF",
}
BACKBONE_MARKERS = {
    "Tiny": "o",
    "Small": "s",
    "Base": "D",
    "Large": "^",
}


LABEL_CANDIDATES = (
    (3, 3),
    (3, -6),
    (-3, 3),
    (-3, -6),
    (8, 0),
    (-8, 0),
    (6, 7),
    (-6, 7),
    (6, -10),
    (-6, -10),
    (12, 3),
    (-12, 3),
    (12, -10),
    (-12, -10),
)


def _overlap_area(first: Bbox, second: Bbox) -> float:
    left = max(first.x0, second.x0)
    bottom = max(first.y0, second.y0)
    right = min(first.x1, second.x1)
    top = min(first.y1, second.y1)
    return max(0.0, right - left) * max(0.0, top - bottom)


def _expand_bbox(box: Bbox, padding: float) -> Bbox:
    return Bbox.from_extents(
        box.x0 - padding,
        box.y0 - padding,
        box.x1 + padding,
        box.y1 + padding,
    )


def _point_bbox(ax, fig, x: float, y: float, marker_size: float) -> Bbox:
    x_display, y_display = ax.transData.transform((x, y))
    # ``scatter(s=...)`` uses points squared. Add a small safety margin so a
    # label does not visually sit on top of its marker.
    radius = max(5.0, math.sqrt(marker_size) * fig.dpi / 144.0 + 1.0)
    return Bbox.from_extents(
        x_display - radius,
        y_display - radius,
        x_display + radius,
        y_display + radius,
    )


def _make_annotation(ax, request, offset):
    label, x, y, color, weight = request
    return ax.annotate(
        label,
        xy=(x, y),
        xytext=offset,
        textcoords="offset points",
        fontsize=7.2,
        color=color,
        fontweight=weight,
        ha="left" if offset[0] >= 0 else "right",
        va="bottom" if offset[1] >= 0 else "top",
        annotation_clip=True,
        zorder=8,
    )


def place_auto_labels(ax, fig, requests, point_obstacles, legends):
    """Place labels using display-space collision checks.

    Matplotlib's annotation offsets are measured in points while the x-axis is
    logarithmic, so fixed data-coordinate offsets are especially fragile here.
    Each label is tried at several directions and the candidate with the least
    overlap against markers, legends, and already placed labels is retained.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    obstacles = [
        _point_bbox(ax, fig, x, y, marker_size)
        for x, y, marker_size in point_obstacles
    ]
    obstacles.extend(
        _expand_bbox(legend.get_window_extent(renderer), 3.0)
        for legend in legends
    )

    centers = [
        ax.transData.transform((request[1], request[2]))
        for request in requests
    ]

    # Place the most crowded points first, giving them first choice of the
    # available directions. This makes the result stable without a dependency
    # on adjustText or another external layout package.
    order = sorted(
        range(len(requests)),
        key=lambda index: min(
            (
                math.hypot(
                    centers[index][0] - centers[other][0],
                    centers[index][1] - centers[other][1],
                )
                for other in range(len(requests))
                if other != index
            ),
            default=float("inf"),
        ),
    )

    for index in order:
        request = requests[index]
        best = None
        for offset in LABEL_CANDIDATES:
            candidate = _make_annotation(ax, request, offset)
            fig.canvas.draw()
            candidate_box = _expand_bbox(
                candidate.get_window_extent(renderer), 1.5
            )
            overlap = sum(
                _overlap_area(candidate_box, obstacle)
                for obstacle in obstacles
            )
            outside = (
                max(0.0, axes_box.x0 - candidate_box.x0)
                + max(0.0, candidate_box.x1 - axes_box.x1)
                + max(0.0, axes_box.y0 - candidate_box.y0)
                + max(0.0, candidate_box.y1 - axes_box.y1)
            )
            distance = math.hypot(offset[0], offset[1])
            score = outside * 100000.0 + overlap * 1000.0 + distance
            candidate.remove()
            if best is None or score < best[0]:
                best = (score, offset, candidate_box)

        _, offset, candidate_box = best
        placed = _make_annotation(ax, request, offset)
        obstacles.append(candidate_box)
        fig.canvas.draw()


def plot(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.65))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # A log parameter axis keeps the 12--200M range readable while preserving
    # the ordering of all models.
    ax.set_xscale("log")
    ax.set_xlim(10, 230)
    ax.set_ylim(0.695, 0.875)
    ax.set_xticks([10, 20, 30, 50, 100, 200])
    ax.set_xticklabels(["10", "20", "30", "50", "100", "200"])
    ax.set_yticks([0.70, 0.73, 0.76, 0.79, 0.82, 0.85, 0.87])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel("Parameters (M, log scale)", labelpad=7)
    ax.set_ylabel("mIoU", labelpad=7)
    ax.grid(axis="both", color="#B0B8C1", alpha=0.28, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Baseline models: neutral open circles.
    for name, params, miou in BASELINES:
        ax.scatter(
            params,
            miou,
            s=54,
            marker="o",
            facecolors="white",
            edgecolors="#6B7280",
            linewidths=1.2,
            zorder=4,
        )

    # MAFN branch-count curves and capacity points.
    for branch in sorted(BRANCH_COLORS):
        points = [item for item in MAFN if item[1] == branch]
        points.sort(key=lambda item: item[3])
        ax.plot(
            [item[3] for item in points],
            [item[4] for item in points],
            color=BRANCH_COLORS[branch],
            linewidth=1.55,
            alpha=0.72,
            zorder=2,
        )
        for short, _, backbone, params, miou in points:
            ax.scatter(
                params,
                miou,
                s=62,
                marker=BACKBONE_MARKERS[backbone],
                facecolors=BRANCH_COLORS[branch],
                edgecolors="white",
                linewidths=0.8,
                zorder=5,
            )

    # The complete model is separated from the branch-count control series.
    ax.scatter(
        FULL_MAFN[1],
        FULL_MAFN[2],
        s=175,
        marker="*",
        facecolors="#D62728",
        edgecolors="#8B0000",
        linewidths=1.0,
        zorder=7,
    )
    branch_handles = [
        Line2D(
            [0],
            [0],
            color=BRANCH_COLORS[branch],
            marker="o",
            markerfacecolor=BRANCH_COLORS[branch],
            markeredgecolor="white",
            linewidth=1.4,
            markersize=6,
            label=f"{branch} branch",
        )
        for branch in sorted(BRANCH_COLORS)
    ]
    legend_branches = ax.legend(
        handles=branch_handles,
        title="MAFN branch count",
        loc="lower right",
        bbox_to_anchor=(0.99, 0.02),
        fontsize=7.4,
        title_fontsize=7.4,
        frameon=True,
        framealpha=0.94,
        edgecolor="#D1D5DB",
    )
    ax.add_artist(legend_branches)

    marker_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="none",
            markerfacecolor="#9CA3AF",
            markeredgecolor="white",
            markersize=6,
            label=backbone,
        )
        for backbone, marker in BACKBONE_MARKERS.items()
    ]
    marker_handles.extend(
        [
            Line2D(
                [0], [0], marker="o", color="none", markerfacecolor="white",
                markeredgecolor="#6B7280", markersize=6, label="baseline models",
            ),
            Line2D(
                [0], [0], marker="*", color="none", markerfacecolor="#D62728",
                markeredgecolor="#8B0000", markersize=9, label="MAFN",
            ),
        ]
    )
    legend_markers = ax.legend(
        handles=marker_handles,
        title="Marker / reference",
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        fontsize=7.4,
        title_fontsize=7.4,
        frameon=True,
        framealpha=0.94,
        edgecolor="#D1D5DB",
    )

    fig.tight_layout(pad=0.8)

    label_requests = [
        (
            "UPerNet / 1B-T" if name == "UPerNet" else name,
            params,
            miou,
            "#4B5563",
            "normal",
        )
        for name, params, miou in BASELINES
    ]
    label_requests.extend(
        (short, params, miou, "#263238", "normal")
        for short, _, _, params, miou in MAFN
        if short != "1B-T"
    )
    label_requests.append(
        (FULL_MAFN[0], FULL_MAFN[1], FULL_MAFN[2], "#D62728", "bold")
    )
    point_obstacles = [
        (params, miou, 54) for _, params, miou in BASELINES
    ]
    point_obstacles.extend(
        (params, miou, 62) for _, _, _, params, miou in MAFN
    )
    point_obstacles.append((FULL_MAFN[1], FULL_MAFN[2], 175))
    place_auto_labels(
        ax,
        fig,
        label_requests,
        point_obstacles,
        [legend_branches, legend_markers],
    )

    pdf_path = output_dir / "params_miou_tradeoff.pdf"
    png_path = output_dir / "params_miou_tradeoff.png"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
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
