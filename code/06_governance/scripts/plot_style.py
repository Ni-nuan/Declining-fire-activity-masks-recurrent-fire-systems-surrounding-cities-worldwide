from __future__ import annotations

import matplotlib.pyplot as plt


SCI_COLORS = {
    "blue": "#4F7DB8",
    "orange": "#D99245",
    "green": "#7FB887",
    "red": "#C96A63",
    "purple": "#8E7DB8",
    "brown": "#A78663",
    "teal": "#58AFA5",
    "gray": "#8B939C",
    "yellow": "#D8C456",
}

LANDCOVER_COLORS = {
    "Croplands": "#D99245",
    "Grasslands": "#7FB887",
    "Savannas": "#D8C456",
    "Woody savannas": "#A78663",
    "Forest": "#5F9F73",
    "Shrublands": "#8E7DB8",
    "Urban and built-up": "#8B939C",
    "Other": "#C8CED4",
}

ZONE_COLORS = {
    "near_edge_0_4p8km": "#D99245",
    "periurban_4p8_25km": "#58AFA5",
    "extended_25_50km": "#8E7DB8",
}


def apply_sci_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "savefig.transparent": True,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "legend.frameon": False,
        }
    )


def clean_axes(ax, grid_axis: str | None = "y") -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_edgecolor("#333333")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#D9D9D9", linewidth=0.55, alpha=0.65)
        ax.set_axisbelow(True)


def boxed_no_ticks(ax) -> None:
    clean_axes(ax, grid_axis=None)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(length=0)


def unboxed_no_ticks(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_manuscript_figure(fig, fig_root, figure_prefix: str, stem: str, dpi: int = 600) -> None:
    for ext in ["png", "pdf", "svg", "tiff"]:
        out_dir = fig_root / ext
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{figure_prefix}_{stem}.{ext}", dpi=dpi, transparent=True)
