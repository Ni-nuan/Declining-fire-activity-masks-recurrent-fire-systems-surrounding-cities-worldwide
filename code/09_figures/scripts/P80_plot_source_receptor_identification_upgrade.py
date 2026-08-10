from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from shapely.geometry import box


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "outputs" / "pnas_submission_package"
RESULTS = PACKAGE / "05_analysis_results" / "05_source_receptor_upgrade"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"

MAIN_DIR = PACKAGE / "03_figures" / "main"
SI_DIR = PACKAGE / "03_figures" / "si"
MAIN_STEM = "Fig5_event_day_source_receptor_boundary_v1"
SI_STEM = "FigS13_event_day_source_receptor_diagnostics_v3"

DIMENSIONS = ["fire_size", "cumulative_duration", "event_count"]
LABELS = {
    "fire_size": "Fire-event area",
    "cumulative_duration": "Cumulative event-days",
    "event_count": "Fire-event count",
}
COLORS = {
    "fire_size": "#D98973",
    "cumulative_duration": "#78A99E",
    "event_count": "#7299BD",
    "cropland": "#D8A15D",
    "open": "#6FA88D",
    "ink": "#34434D",
    "muted": "#8A969E",
    "land": "#E8ECE9",
    "edge": "#AAB3B1",
    "null": "#C8D0D2",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.3,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.transparent": True,
            "savefig.facecolor": "none",
        }
    )


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cases = pd.read_csv(RESULTS / "source_receptor_case_selection_audit.csv")
    summary = pd.read_csv(RESULTS / "source_receptor_upgrade_summary.csv")
    leave = pd.read_csv(RESULTS / "source_receptor_upgrade_leave_one_city.csv")
    nulls = pd.read_csv(
        RESULTS / "source_receptor_date_permutation_null.csv.gz"
    )
    summary["strength"] = pd.Categorical(
        summary["strength"], DIMENSIONS, ordered=True
    )
    summary = summary.sort_values("strength").reset_index(drop=True)
    return cases, summary, leave, nulls


def panel_label(ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        ha="left",
        color=COLORS["ink"],
        clip_on=False,
    )


def draw_world_map(ax: plt.Axes, cases: pd.DataFrame) -> None:
    land = gpd.read_file(LAND)
    map_extent = (-180, -58, 180, 78)
    land = gpd.clip(land, box(*map_extent), keep_geom_type=True)
    land.plot(
        ax=ax,
        color=COLORS["land"],
        edgecolor=COLORS["edge"],
        linewidth=0.25,
        zorder=0,
    )

    pathway_color = {
        "Cropland-managed": COLORS["cropland"],
        "Open vegetation": COLORS["open"],
    }
    for _, row in cases.iterrows():
        marker = "o" if bool(row["current_recurrent_any"]) else "s"
        ax.scatter(
            row["city_lon"],
            row["city_lat"],
            s=29 if marker == "o" else 25,
            marker=marker,
            facecolor=pathway_color[row["primary_source_pathway"]],
            edgecolor="white",
            linewidth=0.65,
            zorder=3,
        )

    offsets = {
        "Maiduguri": (3, 4),
        "Can Tho": (3, -7),
        "Harbin": (3, 4),
        "Bhopal": (3, 4),
        "Ahwaz": (3, 4),
        "Yangon": (3, 4),
        "Bangui": (3, -7),
        "Kaduna": (-25, 4),
        "Perth": (3, -7),
        "Mesa": (3, 4),
        "Athens": (3, 4),
        "Cochabamba": (3, -7),
    }
    for _, row in cases.iterrows():
        dx, dy = offsets[row["city_name"]]
        ax.annotate(
            row["city_name"],
            (row["city_lon"], row["city_lat"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.3,
            color=COLORS["ink"],
            va="center",
            zorder=4,
        )

    ax.set_xlim(map_extent[0], map_extent[2])
    ax.set_ylim(map_extent[1], map_extent[3])
    ax.set_xticks(np.arange(-180, 181, 60))
    ax.set_yticks(np.arange(-60, 61, 30))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Outcome-blind mechanism sample", loc="left", pad=4)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COLORS["edge"])
        spine.set_linewidth(0.6)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=COLORS["cropland"],
            markeredgecolor="white",
            markersize=5.5,
            label="Cropland pathway",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=COLORS["open"],
            markeredgecolor="white",
            markersize=5.5,
            label="Open-vegetation pathway",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor=COLORS["ink"],
            markersize=5.5,
            label="Current recurrent case",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor=COLORS["ink"],
            markersize=5.2,
            label="Non-recurrent contrast",
        ),
    ]
    ax.legend(
        handles=handles,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.35,
    )


def coefficient_plot(
    ax: plt.Axes,
    summary: pd.DataFrame,
    coefficient: str,
    low: str,
    high: str,
    title: str,
    xlabel: str,
) -> None:
    y = np.arange(len(summary))[::-1]
    for position, row in zip(y, summary.itertuples(), strict=True):
        value = float(getattr(row, coefficient))
        lower = float(getattr(row, low))
        upper = float(getattr(row, high))
        ax.errorbar(
            value,
            position,
            xerr=[[value - lower], [upper - value]],
            fmt="o",
            color=COLORS[row.strength],
            ecolor=COLORS[row.strength],
            markersize=5,
            elinewidth=1.25,
            capsize=2.5,
            zorder=3,
        )
    ax.axvline(0, color=COLORS["muted"], linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yticks(y, [LABELS[x] for x in summary["strength"].astype(str)])
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=4)
    ax.grid(axis="x", color="#DDE2E3", linewidth=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def permutation_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    nulls: pd.DataFrame,
) -> None:
    values = nulls[
        (nulls["strength"] == "fire_size")
        & (nulls["model_contract"] == "post_minus_pre_change")
    ]["coefficient"].to_numpy()
    observed = float(
        summary.loc[
            summary["strength"].astype(str) == "fire_size",
            "post_pre_change_coefficient",
        ].iloc[0]
    )
    ax.hist(
        values,
        bins=30,
        density=True,
        color=COLORS["null"],
        edgecolor="white",
        linewidth=0.35,
    )
    ax.axvline(observed, color=COLORS["fire_size"], linewidth=1.7)
    ax.text(
        0.92,
        0.90,
        f"Observed = {observed:.3f}\npermutation P = 0.001",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.3,
        color=COLORS["fire_size"],
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.88,
            "pad": 0.7,
        },
    )
    ax.set_xlabel("Permuted post-minus-pre coefficient")
    ax.set_ylabel("Density")
    ax.set_title("Within-city-year-month date falsification", loc="left", pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def paired_contract_panel(ax: plt.Axes, summary: pd.DataFrame) -> None:
    y = np.arange(len(summary))[::-1]
    offset = 0.13
    for position, row in zip(y, summary.itertuples(), strict=True):
        color = COLORS[row.strength]
        post = float(row.post_pre_change_coefficient)
        post_low = float(row.post_pre_change_ci_low)
        post_high = float(row.post_pre_change_ci_high)
        placebo = float(row.placebo_pre_event_coefficient)
        placebo_low = float(row.placebo_ci_low)
        placebo_high = float(row.placebo_ci_high)
        ax.errorbar(
            post,
            position + offset,
            xerr=[[post - post_low], [post_high - post]],
            fmt="o",
            color=color,
            markersize=4.7,
            elinewidth=1.15,
            capsize=2,
            label="Post-minus-pre" if position == y[0] else None,
        )
        ax.errorbar(
            placebo,
            position - offset,
            xerr=[[placebo - placebo_low], [placebo_high - placebo]],
            fmt="s",
            markerfacecolor="white",
            markeredgecolor=color,
            ecolor=color,
            markersize=4.4,
            elinewidth=1.0,
            capsize=2,
            label="Pre-event placebo" if position == y[0] else None,
        )
    ax.axvline(0, color=COLORS["muted"], linewidth=0.8, linestyle="--")
    ax.set_yticks(y, [LABELS[x] for x in summary["strength"].astype(str)])
    ax.set_xlabel("Standardized coefficient (95% city-bootstrap CI)")
    ax.set_title("Supported signal and residual pre-event structure", loc="left", pad=4)
    ax.grid(axis="x", color="#DDE2E3", linewidth=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.35,
    )


def save_figure(fig: plt.Figure, root: Path, stem: str) -> None:
    for extension in ("png", "pdf", "svg", "tiff"):
        directory = root / extension
        directory.mkdir(parents=True, exist_ok=True)
        kwargs = {"transparent": True, "bbox_inches": "tight", "pad_inches": 0.04}
        if extension in {"png", "tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(directory / f"{stem}.{extension}", **kwargs)


def build_main(cases: pd.DataFrame, summary: pd.DataFrame, nulls: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(7.2, 5.75))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1, 1],
        hspace=0.55,
        wspace=0.43,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    draw_world_map(ax_a, cases)
    coefficient_plot(
        ax_b,
        summary,
        "post_pre_change_coefficient",
        "post_pre_change_ci_low",
        "post_pre_change_ci_high",
        "Event-time PM2.5 change",
        "Post-minus-pre coefficient (95% city-bootstrap CI)",
    )
    permutation_panel(ax_c, summary, nulls)
    paired_contract_panel(ax_d, summary)

    for ax, label in zip((ax_a, ax_b, ax_c, ax_d), "ABCD", strict=True):
        ax.set_aspect("auto")
        ax.set_box_aspect(0.55)
        panel_label(ax, label)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.96, bottom=0.12)
    save_figure(fig, MAIN_DIR, MAIN_STEM)
    plt.close(fig)


def build_si(
    cases: pd.DataFrame,
    summary: pd.DataFrame,
    leave: pd.DataFrame,
    nulls: pd.DataFrame,
) -> None:
    del cases
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.7))
    coefficient_plot(
        axes[0, 0],
        summary,
        "coefficient_lag_adjusted",
        "bootstrap_ci_low",
        "bootstrap_ci_high",
        "Lag-adjusted level model",
        "Standardized coefficient (95% city-bootstrap CI)",
    )
    coefficient_plot(
        axes[0, 1],
        summary,
        "post_pre_change_iqr_ug_m3",
        "post_pre_change_iqr_ci_low_ug_m3",
        "post_pre_change_iqr_ci_high_ug_m3",
        "Positive-day interquartile contrast",
        "PM2.5 change (ug m-3; 95% city-bootstrap CI)",
    )

    ax = axes[1, 0]
    for index, strength in enumerate(DIMENSIONS):
        subset = nulls[
            (nulls["strength"] == strength)
            & (nulls["model_contract"] == "post_minus_pre_change")
        ]["coefficient"]
        row = summary[summary["strength"].astype(str) == strength].iloc[0]
        quantile = float(subset.quantile(0.975))
        observed = float(row["post_pre_change_coefficient"])
        ax.plot(
            [0, quantile],
            [index, index],
            color=COLORS["null"],
            linewidth=4.5,
            solid_capstyle="round",
        )
        ax.scatter(
            quantile,
            index,
            marker="|",
            s=55,
            color=COLORS["muted"],
            linewidths=1.1,
            zorder=3,
        )
        ax.scatter(
            observed,
            index,
            s=28,
            color=COLORS[strength],
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )
    ax.set_yticks(np.arange(3), [LABELS[x] for x in DIMENSIONS])
    ax.set_xlabel("Post-minus-pre coefficient")
    ax.set_title("Observed estimates versus 97.5% date-null limits", loc="left", pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#DDE2E3", linewidth=0.45)

    ax = axes[1, 1]
    y_positions = np.arange(len(DIMENSIONS))[::-1]
    for y_position, strength in zip(y_positions, DIMENSIONS, strict=True):
        values = leave.loc[leave["strength"] == strength, "coefficient"].to_numpy()
        ax.scatter(
            values,
            np.full(values.size, y_position),
            s=14,
            alpha=0.75,
            color=COLORS[strength],
            edgecolor="white",
            linewidth=0.3,
        )
        ax.plot(
            [values.min(), values.max()],
            [y_position, y_position],
            color=COLORS[strength],
            linewidth=1.1,
            zorder=0,
        )
    ax.axvline(0, color=COLORS["muted"], linewidth=0.8, linestyle="--")
    ax.set_yticks(y_positions, [LABELS[x] for x in DIMENSIONS])
    ax.set_xlabel("Lag-adjusted coefficient")
    ax.set_title("Leave-one-city-out influence check", loc="left", pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#DDE2E3", linewidth=0.45)

    for ax, label in zip(axes.ravel(), "ABCD", strict=True):
        panel_label(ax, label)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.95, bottom=0.11, hspace=0.43, wspace=0.52)
    save_figure(fig, SI_DIR, SI_STEM)
    plt.close(fig)


def main() -> None:
    configure_style()
    cases, summary, leave, nulls = load_inputs()
    build_main(cases, summary, nulls)
    build_si(cases, summary, leave, nulls)
    print(MAIN_DIR / "png" / f"{MAIN_STEM}.png")
    print(SI_DIR / "png" / f"{SI_STEM}.png")


if __name__ == "__main__":
    main()
