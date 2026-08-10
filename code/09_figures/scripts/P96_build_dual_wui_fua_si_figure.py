from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PNAS = ROOT / "outputs" / "pnas_submission_package"
NATURE = (
    ROOT
    / "outputs"
    / "multidimensional_formal_wui_context_pop1m"
    / "wui_context_fire_extent_summary.csv"
)
DUAL = (
    ROOT
    / "outputs"
    / "multidimensional_dual_wui_context_pop1m"
    / "dual_wui_threshold_sensitivity.csv"
)
FUA = (
    ROOT
    / "outputs"
    / "multidimensional_fua_context_pop1m"
    / "fua_threshold_fire_extent_summary.csv"
)
PNG = PNAS / "03_figures" / "si" / "png"
PDF = PNAS / "03_figures" / "si" / "pdf"
SVG = PNAS / "03_figures" / "si" / "svg"
TIFF = PNAS / "03_figures" / "si" / "tiff"
PANEL_PNG = PNG / "panels"
PANEL_PDF = PDF / "panels"
PANEL_SVG = SVG / "panels"
STEM = "FigS5_dual_wui_fua_context_sensitivity_v2"


def ensure_dirs() -> None:
    for path in [PNG, PDF, SVG, TIFF, PANEL_PNG, PANEL_PDF, PANEL_SVG]:
        path.mkdir(parents=True, exist_ok=True)


def frame(ax) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)


def panel_label(ax, label: str) -> None:
    ax.text(
        -0.14,
        1.08,
        label.upper(),
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        ha="left",
        clip_on=False,
    )


def save_panel(fig, ax, label: str) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = ax.get_tightbbox(renderer).transformed(
        fig.dpi_scale_trans.inverted()
    )
    bbox = bbox.expanded(1.10, 1.16)
    fig.savefig(
        PANEL_PNG / f"FigS5{label}_dual_wui_fua_context_v2.png",
        dpi=400,
        transparent=True,
        bbox_inches=bbox,
    )
    fig.savefig(
        PANEL_PDF / f"FigS5{label}_dual_wui_fua_context_v2.pdf",
        transparent=True,
        bbox_inches=bbox,
    )
    fig.savefig(
        PANEL_SVG / f"FigS5{label}_dual_wui_fua_context_v2.svg",
        transparent=True,
        bbox_inches=bbox,
    )


def main() -> None:
    ensure_dirs()
    nature = pd.read_csv(NATURE)
    dual = pd.read_csv(DUAL)
    fua = pd.read_csv(FUA)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.titlesize": 7.8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.0,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#46515B",
            "axes.labelcolor": "#26323B",
            "text.color": "#26323B",
            "xtick.color": "#46515B",
            "ytick.color": "#46515B",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.transparent": True,
            "savefig.facecolor": "none",
        }
    )
    colors = {
        "blue": "#7893B3",
        "green": "#5F9483",
        "orange": "#DE8D5D",
        "gold": "#D7B467",
        "grey": "#B7B7B7",
        "dark_grey": "#777777",
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65))

    ax = axes[0]
    order = [
        "Formal WUI-dominant",
        "Mixed WUI-working context",
        "Non-WUI working-landscape dominant",
        "No raster data",
    ]
    labels = ["Formal\nWUI", "Mixed", "Non-WUI\nworking", "No data"]
    palette = [
        colors["orange"],
        colors["gold"],
        colors["green"],
        colors["grey"],
    ]
    values = (
        nature.set_index("wui_overlap_context")
        .reindex(order)["fire_extent_share"]
        .fillna(0)
        * 100
    )
    bars = ax.bar(labels, values, color=palette, width=0.68)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(value + 2, 102),
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_ylabel("Cumulative fire extent (%)")
    ax.set_ylim(0, 108)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_title("Nature WUI context", loc="left", fontweight="bold", pad=6)
    frame(ax)
    panel_label(ax, "a")

    ax = axes[1]
    for product, color, marker, short in [
        (
            "Nature WUI (Schug et al. 2023)",
            colors["green"],
            "o",
            "Nature WUI",
        ),
        (
            "Science Advances WUI (Guo et al. 2024)",
            colors["orange"],
            "s",
            "Science Advances WUI",
        ),
    ]:
        data = dual[dual["product"].eq(product)]
        ax.plot(
            data["threshold"] * 100,
            data["share_all_fire_extent_below_threshold"] * 100,
            color=color,
            marker=marker,
            linewidth=1.5,
            markersize=4,
            label=short,
        )
    ax.set_xticks([10, 25, 50, 75])
    ax.set_xlabel("WUI-area threshold (%)")
    ax.set_ylabel("Fire extent below threshold (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Dual-WUI threshold sensitivity", loc="left", fontweight="bold", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        ncol=1,
        frameon=False,
    )
    frame(ax)
    panel_label(ax, "b")

    ax = axes[2]
    for classification, color, marker in [
        ("FUA-connected", colors["blue"], "o"),
        ("FUA-external", colors["orange"], "s"),
        ("FUA-unmatched", colors["dark_grey"], "^"),
    ]:
        data = fua[fua["classification"].eq(classification)].sort_values(
            "threshold"
        )
        ax.plot(
            data["threshold"] * 100,
            data["share_of_all_fire_extent"] * 100,
            color=color,
            marker=marker,
            linewidth=1.5,
            markersize=4,
            label=classification,
        )
    ax.set_xticks([25, 50, 75])
    ax.set_xlabel("Own-FUA overlap threshold (%)")
    ax.set_ylabel("Cumulative fire extent (%)")
    ax.set_ylim(0, 105)
    ax.set_title("FUA overlap sensitivity", loc="left", fontweight="bold", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        ncol=1,
        frameon=False,
    )
    frame(ax)
    panel_label(ax, "c")

    fig.subplots_adjust(
        left=0.08,
        right=0.99,
        top=0.88,
        bottom=0.31,
        wspace=0.46,
    )
    fig.savefig(PNG / f"{STEM}.png", dpi=600, transparent=True)
    fig.savefig(PDF / f"{STEM}.pdf", transparent=True)
    fig.savefig(SVG / f"{STEM}.svg", transparent=True)
    fig.savefig(
        TIFF / f"{STEM}.tiff",
        dpi=600,
        transparent=True,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    for label, ax in zip(["a", "b", "c"], axes):
        save_panel(fig, ax, label)
    plt.close(fig)
    print(PNG / f"{STEM}.png")


if __name__ == "__main__":
    main()
