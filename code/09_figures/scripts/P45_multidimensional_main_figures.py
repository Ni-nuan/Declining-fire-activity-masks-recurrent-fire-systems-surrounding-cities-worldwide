from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.patheffects as path_effects
from matplotlib.colors import ListedColormap
from shapely.geometry import box


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
FIG = PKG / "03_figures"
CAPTION = PKG / "04_captions"
INDEPENDENT = FIG / "independent_panels_multidimensional"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"

METRIC = ROOT / "outputs" / "multidimensional_fire_activity_validation_pop1m"
DOWNSTREAM = ROOT / "outputs" / "multidimensional_downstream_integration_pop1m"
CLUSTER = ROOT / "outputs" / "multidimensional_spatial_clustering_pop1m"
MOBILITY = ROOT / "outputs" / "multidimensional_spatial_mobility_pop1m"
WUI = ROOT / "outputs" / "multidimensional_formal_wui_context_pop1m"
FUA = ROOT / "outputs" / "multidimensional_fua_context_pop1m"
ADMIN = ROOT / "outputs" / "multidimensional_administrative_coordination_pop1m"
POLICY = ROOT / "outputs" / "multidimensional_policy_synthetic_controls_pop1m"
FWI = (
    ROOT
    / "outputs"
    / "multidimensional_fwi_robustness_pop1m"
    / "completion"
)
POPULATION = (
    ROOT / "outputs" / "multidimensional_population_threshold_sensitivity"
)

COLORS = {
    "blue": "#79A7C5",
    "blue_dark": "#557F9E",
    "green": "#78A99B",
    "green_dark": "#4F8578",
    "coral": "#D98C78",
    "gold": "#D6B36C",
    "purple": "#9B93B8",
    "grey": "#C9CFD5",
    "grey_dark": "#7C8791",
    "grid": "#E9EDF0",
    "axis": "#46515B",
    "land": "#F3F5F3",
    "land_edge": "#BFC6C8",
    "text": "#26323B",
}


def ensure_dirs() -> None:
    CAPTION.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "pdf", "svg", "tiff"]:
        (FIG / extension).mkdir(parents=True, exist_ok=True)
        (INDEPENDENT / extension).mkdir(parents=True, exist_ok=True)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.titlesize": 7.8,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "axes.linewidth": 0.55,
            "axes.edgecolor": COLORS["axis"],
            "axes.labelcolor": COLORS["text"],
            "text.color": COLORS["text"],
            "xtick.color": COLORS["axis"],
            "ytick.color": COLORS["axis"],
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.transparent": True,
            "savefig.facecolor": "none",
        }
    )


def frame(ax: plt.Axes, grid: str | None = "y") -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.55)
        spine.set_color(COLORS["axis"])
    if grid:
        ax.grid(axis=grid, color=COLORS["grid"], linewidth=0.45)
        ax.set_axisbelow(True)


def panel_label(
    ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.06
) -> None:
    ax.text(
        x,
        y,
        label.upper(),
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        ha="left",
        color=COLORS["text"],
        zorder=20,
        clip_on=False,
    )


def title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", fontweight="bold", pad=6)


def save_figure(
    fig: plt.Figure, stem: str, independent: bool = False
) -> None:
    root = INDEPENDENT if independent else FIG
    for extension in ["png", "pdf", "svg", "tiff"]:
        kwargs = {
            "bbox_inches": "tight",
            "pad_inches": 0.04,
            "transparent": True,
        }
        if extension in {"png", "tiff"}:
            kwargs["dpi"] = 600
        if extension == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(root / extension / f"{stem}.{extension}", **kwargs)
    plt.close(fig)


def export_panel(
    function,
    stem: str,
    width: float = 3.55,
    height: float = 2.65,
) -> None:
    fig, ax = plt.subplots(figsize=(width, height))
    function(ax, False)
    fig.subplots_adjust(left=0.18, right=0.96, top=0.88, bottom=0.24)
    save_figure(fig, stem, independent=True)


def load_land() -> gpd.GeoDataFrame:
    return gpd.read_file(LAND).to_crs("EPSG:4326")


def fig1a(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(DOWNSTREAM / "annual_fire_attributes.csv")
    palette = {
        "extent_index": (COLORS["coral"], "Mapped fire extent"),
        "persistence_index": (COLORS["blue"], "Cumulative duration"),
        "activity_index": (COLORS["green"], "5 km x 7-day activity"),
    }
    for column, (color, label) in palette.items():
        ax.plot(
            data["year"],
            data[column],
            color=color,
            linewidth=1.55,
            marker="o",
            markersize=2.2,
            label=label,
        )
    ax.axhline(100, color=COLORS["grey_dark"], linestyle=":", linewidth=0.7)
    ax.set_xlim(2001.5, 2023.5)
    ax.set_xticks([2002, 2006, 2010, 2014, 2018, 2023])
    ax.set_ylabel("Index (2002 = 100)")
    ax.set_xlabel("Year")
    title(ax, "All three annual fire attributes declined")
    frame(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=3,
        fontsize=5.5,
        columnspacing=1.0,
        handlelength=1.7,
    )
    if labelled:
        panel_label(ax, "a")


def fig1b(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(DOWNSTREAM / "fire_extent_wui_concordance.csv")
    x = np.arange(len(data))
    width = 0.34
    left = data["formal_wui_fire_extent_captured"] * 100
    right = data["scope_fire_extent_in_formal_wui"] * 100
    ax.bar(
        x - width / 2,
        left,
        width,
        color=COLORS["blue"],
        label="Formal-WUI extent captured",
    )
    ax.bar(
        x + width / 2,
        right,
        width,
        color=COLORS["green"],
        label="Band extent inside formal WUI",
    )
    for positions, values in [(x - width / 2, left), (x + width / 2, right)]:
        for position, value in zip(positions, values):
            ax.text(
                position,
                value + 2.0,
                f"{value:.0f}%",
                ha="center",
                va="bottom",
                fontsize=5.7,
            )
    ax.set_xticks(x, data["scope"])
    ax.set_ylim(0, max(left.max(), right.max()) + 18)
    ax.set_ylabel("Mapped fire extent (%)")
    title(ax, "Near-edge distance is not formal WUI")
    frame(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=5.6,
    )
    if labelled:
        panel_label(ax, "b")


def fig1c(ax: plt.Axes, labelled: bool = True) -> None:
    land = gpd.clip(load_land(), box(-180, -58, 180, 82))
    data = pd.read_csv(CLUSTER / "local_moran_city_results.csv")
    land.plot(
        ax=ax,
        color=COLORS["land"],
        edgecolor=COLORS["land_edge"],
        linewidth=0.22,
        zorder=0,
    )
    background = data[~data["is_recurrent_system"].astype(bool)]
    recurrent = data[data["is_recurrent_system"].astype(bool)]
    ax.scatter(
        background["lon"],
        background["lat"],
        s=5,
        color=COLORS["grey"],
        alpha=0.60,
        linewidth=0,
        label="Other sampled cities",
        zorder=2,
    )
    scale = max(recurrent["cumulative_mfad"].quantile(0.98), 1e-9)
    sizes = 10 + 52 * np.sqrt(
        (recurrent["cumulative_mfad"] / scale).clip(0, 1)
    )
    ax.scatter(
        recurrent["lon"],
        recurrent["lat"],
        s=sizes,
        c=recurrent["cumulative_mfad"],
        cmap=ListedColormap(
            ["#C9DDD7", "#9BC1B6", "#70A696", "#457F70"]
        ),
        alpha=0.88,
        edgecolor="white",
        linewidth=0.35,
        label="Recurrent system",
        zorder=3,
    )
    selected_labels = {
        "Ludhiana": (8, 10),
        "Rostov-on-Don": (-10, 11),
        "Bangkok": (8, -12),
        "Harare": (8, -12),
        "Havana": (-10, 10),
    }
    key = data[
        data["city_name"].isin(selected_labels)
        & data["is_high_high_fdr05"].astype(bool)
    ]
    for _, row in key.iterrows():
        dx, dy = selected_labels[str(row["city_name"])]
        annotation = ax.annotate(
            str(row["city_name"]),
            (row["lon"], row["lat"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.1,
            ha="left" if dx > 0 else "right",
            va="bottom" if dy > 0 else "top",
            arrowprops={
                "arrowstyle": "-",
                "linewidth": 0.35,
                "color": COLORS["grey_dark"],
            },
            zorder=7,
        )
        annotation.set_path_effects(
            [path_effects.withStroke(linewidth=1.3, foreground="white")]
        )
    ax.set_xlim(-180, 180)
    ax.set_ylim(-58, 82)
    ax.set_xticks([-120, -60, 0, 60, 120])
    ax.set_yticks([-40, 0, 40, 80])
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    title(ax, "Recurrent systems occur around 198 cities")
    frame(ax, None)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.34),
        ncol=2,
        fontsize=5.6,
        borderaxespad=0,
    )
    if labelled:
        panel_label(ax, "c")


def fig1d(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(DOWNSTREAM / "city_control_physical_effects.csv")
    order = [
        "All landscapes: activity frequency",
        "All landscapes: fire extent",
        "Cropland: activity frequency",
        "Cropland: fire extent",
        "Open vegetation: activity frequency",
        "Open vegetation: fire extent",
    ]
    data = data.set_index("label").reindex(order).reset_index()
    labels = [
        "All: activity",
        "All: extent",
        "Cropland: activity",
        "Cropland: extent",
        "Open veg.: activity",
        "Open veg.: extent",
    ]
    y = np.arange(len(data))
    colors = [
        COLORS["blue"],
        COLORS["blue"],
        COLORS["gold"],
        COLORS["gold"],
        COLORS["green"],
        COLORS["green"],
    ]
    ax.errorbar(
        data["percent_difference"],
        y,
        xerr=[
            data["percent_difference"] - data["percent_ci_low"],
            data["percent_ci_high"] - data["percent_difference"],
        ],
        fmt="none",
        ecolor=COLORS["grey_dark"],
        capsize=2.2,
        linewidth=0.8,
    )
    ax.scatter(
        data["percent_difference"],
        y,
        c=colors,
        s=28,
        edgecolor="white",
        linewidth=0.4,
        zorder=3,
    )
    ax.axvline(0, color=COLORS["grey_dark"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("City-side minus matched control (%)")
    title(ax, "City association is strongest in cropland")
    frame(ax, "x")
    if labelled:
        panel_label(ax, "d")


def build_fig1() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.75))
    functions = [fig1a, fig1b, fig1c, fig1d]
    for function, ax in zip(functions, axes.ravel()):
        function(ax)
    fig.subplots_adjust(
        left=0.09,
        right=0.98,
        top=0.91,
        bottom=0.12,
        wspace=0.36,
        hspace=0.70,
    )
    fig.suptitle(
        "A wider city-region lens reveals recurrent fire activity beyond formal WUI",
        fontsize=9.4,
        fontweight="bold",
        y=0.985,
    )
    save_figure(fig, "Fig1_multidimensional_scope_discovery_v1")


def fig2a(ax: plt.Axes, labelled: bool = True) -> None:
    null = pd.read_csv(METRIC / "multidimensional_matched_null.csv.gz")
    summary = pd.read_csv(
        METRIC / "multidimensional_matched_null_summary.csv"
    ).iloc[0]
    ax.hist(
        null["recurrent_units"],
        bins=28,
        color=COLORS["grey"],
        edgecolor="white",
        linewidth=0.4,
    )
    ax.axvline(
        summary["observed_recurrent_units"],
        color=COLORS["coral"],
        linewidth=1.7,
        label=f"Observed: {int(summary['observed_recurrent_units'])}",
    )
    ax.axvline(
        summary["null_units_q975"],
        color=COLORS["grey_dark"],
        linestyle=":",
        linewidth=0.9,
        label="Null 97.5th percentile",
    )
    ax.set_xlabel("Recurrent units under matched randomization")
    ax.set_ylabel("Permutations")
    title(ax, "Observed recurrence exceeds matched expectation")
    frame(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=5.6,
    )
    if labelled:
        panel_label(ax, "a")


def fig2b(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(
        METRIC / "multidimensional_temporal_validation_units.csv"
    )
    plot = ax.hexbin(
        data["early_years"],
        data["late_years"],
        gridsize=12,
        mincnt=1,
        cmap=ListedColormap(
            ["#E8F0F4", "#C5DCE8", "#97BDD0", "#699CB8"]
        ),
    )
    ax.plot([0, 11], [0, 11], color=COLORS["grey_dark"], linestyle=":", linewidth=0.8)
    ax.axvline(5.5, color=COLORS["coral"], linestyle="--", linewidth=0.65)
    ax.axhline(5.5, color=COLORS["coral"], linestyle="--", linewidth=0.65)
    ax.set_xlim(-0.4, 11.4)
    ax.set_ylim(-0.4, 11.4)
    ax.set_xticks(range(0, 12, 2))
    ax.set_yticks(range(0, 12, 2))
    ax.set_xlabel("Elevated years, 2002-2012")
    ax.set_ylabel("Elevated years, 2013-2023")
    title(ax, "Early recurrence predicts later recurrence")
    frame(ax)
    if labelled:
        panel_label(ax, "b")


def fig2c(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(CLUSTER / "global_moran_sensitivity.csv")
    labels = {
        "log_cumulative_mfad": ("Cumulative MFAD", COLORS["coral"]),
        "is_recurrent_system": ("Recurrent-system indicator", COLORS["green"]),
    }
    for metric, (label, color) in labels.items():
        subset = data[data["metric"].eq(metric)]
        ax.plot(
            subset["k_neighbors"],
            subset["moran_i"],
            marker="o",
            markersize=3.2,
            linewidth=1.4,
            color=color,
            label=label,
        )
    ax.axhline(0, color=COLORS["grey_dark"], linestyle=":", linewidth=0.7)
    ax.set_xticks([4, 8, 12, 16])
    ax.set_xlabel("Nearest neighbours (k)")
    ax.set_ylabel("Global Moran's I")
    ax.set_ylim(0, 0.46)
    title(ax, "Clustering is robust to neighbourhood choice")
    frame(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=5.6,
    )
    if labelled:
        panel_label(ax, "c")


def fig2d(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(POPULATION / "population_threshold_summary.csv")
    x = np.arange(len(data))
    bars = ax.bar(
        x,
        data["recurrent_outer_unit_share"] * 100,
        width=0.55,
        color=COLORS["green"],
        alpha=0.85,
        label="Recurrent units",
    )
    ax.set_xticks(
        x,
        [f"{value/1e6:.1f}M" for value in data["population_threshold_2025"]],
    )
    ax.set_ylim(0, 40)
    ax.set_ylabel("Recurrent units (%)")
    ax.set_xlabel("2025 population threshold")
    twin = ax.twinx()
    twin.errorbar(
        x,
        data["early_late_auc"],
        yerr=[
            data["early_late_auc"] - data["early_late_auc_ci_low"],
            data["early_late_auc_ci_high"] - data["early_late_auc"],
        ],
        color=COLORS["coral"],
        marker="o",
        linewidth=1.5,
        capsize=2.2,
        label="Early-late AUC",
    )
    twin.set_ylim(0.80, 1.0)
    twin.set_ylabel("Early-late AUC")
    title(ax, "The result is stable across city-size thresholds")
    frame(ax)
    for spine in twin.spines.values():
        spine.set_visible(False)
    handles = [bars, twin.lines[0]]
    ax.legend(
        handles,
        ["Recurrent units", "Early-late AUC"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=5.6,
    )
    if labelled:
        panel_label(ax, "d")


def build_fig2() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.7))
    for function, ax in zip(
        [fig2a, fig2b, fig2c, fig2d], axes.ravel()
    ):
        function(ax)
    fig.subplots_adjust(
        left=0.09,
        right=0.92,
        top=0.91,
        bottom=0.12,
        wspace=0.42,
        hspace=0.70,
    )
    fig.suptitle(
        "Recurrent fire activity is non-random, spatially clustered and temporally portable",
        fontsize=9.4,
        fontweight="bold",
        y=0.985,
    )
    save_figure(fig, "Fig2_multidimensional_recurrence_validation_v1")


def fig3a(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(
        DOWNSTREAM / "viirs_annual_by_early_recurrence.csv"
    )
    labels = {
        False: ("Other units", COLORS["grey_dark"]),
        True: ("Early-recurrent units", COLORS["blue_dark"]),
    }
    for status, (label, color) in labels.items():
        subset = data[data["early_recurrent"].eq(status)]
        ax.plot(
            subset["year"],
            subset["density_per_1000_km2"],
            marker="o",
            markersize=2.5,
            linewidth=1.45,
            color=color,
            label=label,
        )
    ax.set_yscale("log")
    ax.set_xticks([2012, 2014, 2016, 2018, 2020, 2023])
    ax.set_xlabel("VIIRS year")
    ax.set_ylabel("High-confidence detections per 1,000 km2")
    title(ax, "Independent VIIRS data retain the separation")
    frame(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=5.6,
    )
    if labelled:
        panel_label(ax, "a")


def fig3b(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(DOWNSTREAM / "viirs_validation_contracts.csv")
    label_map = {
        "High confidence, 2012-2023": "High confidence\n2012-2023",
        "High confidence, 2013-2023": "High confidence\n2013-2023",
        "Nominal + high, 2012-2023": "Nominal + high\n2012-2023",
        "High confidence, night": "High confidence\nnight",
        "High-confidence FRP": "High-confidence\nFRP",
    }
    labels = [label_map[value] for value in data["contract"]]
    y = np.arange(len(data))
    ax.errorbar(
        data["density_ratio"],
        y,
        xerr=[
            data["density_ratio"] - data["ci_low"],
            data["ci_high"] - data["density_ratio"],
        ],
        fmt="o",
        color=COLORS["blue_dark"],
        ecolor=COLORS["blue"],
        capsize=2.5,
        markersize=4.2,
    )
    ax.axvline(1, color=COLORS["grey_dark"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Later VIIRS density ratio")
    title(ax, "VIIRS validation survives detection contracts")
    frame(ax, "x")
    if labelled:
        panel_label(ax, "b")


def fig3c(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(
        DOWNSTREAM / "gfed_annual_by_early_recurrence.csv"
    )
    pivot = data.pivot(
        index="year", columns="early_recurrent", values="carbon_gC"
    )
    share = pivot[True] / pivot.sum(axis=1) * 100
    ax.plot(
        share.index,
        share,
        marker="o",
        markersize=3,
        linewidth=1.5,
        color=COLORS["coral"],
    )
    ax.axhline(
        share.mean(),
        color=COLORS["grey_dark"],
        linestyle=":",
        linewidth=0.8,
        label=f"Mean: {share.mean():.1f}%",
    )
    ax.set_ylim(max(0, share.min() - 8), min(100, share.max() + 8))
    ax.set_xticks([2013, 2015, 2017, 2019, 2022])
    ax.set_xlabel("GFED year")
    ax.set_ylabel("Carbon in early-recurrent units (%)")
    title(ax, "Recurrent units carry most later GFED carbon")
    frame(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=1,
        fontsize=5.7,
    )
    if labelled:
        panel_label(ax, "c")


def fig3d(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(
        DOWNSTREAM / "gfed_allocation_sensitivity.csv"
    )
    label_map = {
        "fractional_with_overlap": "Fractional overlap",
        "fractional_overlap_normalized": "Normalized overlap",
        "largest_overlap_unique": "Largest overlap",
        "centroid_unique": "Centroid assignment",
    }
    data["label"] = data["allocation_method"].map(label_map).fillna(
        data["allocation_method"]
    )
    y = np.arange(len(data))
    ax.errorbar(
        data["late_carbon_density_ratio"],
        y,
        xerr=[
            data["late_carbon_density_ratio"]
            - data["density_ratio_ci_low"],
            data["density_ratio_ci_high"]
            - data["late_carbon_density_ratio"],
        ],
        fmt="o",
        color=COLORS["coral"],
        ecolor="#E3B3A7",
        capsize=2.5,
        markersize=4.2,
    )
    ax.axvline(1, color=COLORS["grey_dark"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y, data["label"])
    ax.invert_yaxis()
    ax.set_xlabel("Later GFED carbon-density ratio")
    title(ax, "Carbon validation is allocation-robust")
    frame(ax, "x")
    if labelled:
        panel_label(ax, "d")


def build_fig3() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.6))
    for function, ax in zip(
        [fig3a, fig3b, fig3c, fig3d], axes.ravel()
    ):
        function(ax)
    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.91,
        bottom=0.12,
        wspace=0.43,
        hspace=0.72,
    )
    fig.suptitle(
        "Independent active-fire and carbon products validate later concentration",
        fontsize=9.4,
        fontweight="bold",
        y=0.985,
    )
    save_figure(fig, "Fig3_multidimensional_external_validation_v1")


def fig4a(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(DOWNSTREAM / "recurrent_pathway_summary.csv")
    order = ["Cropland-managed", "Open vegetation", "Forest", "Other"]
    data = data.set_index("pathway").reindex(order).reset_index()
    colors = [COLORS["gold"], COLORS["green"], COLORS["blue"], COLORS["grey"]]
    bars = ax.bar(
        np.arange(len(data)),
        data["mfad_share"] * 100,
        color=colors,
        width=0.62,
    )
    labels = ["Cropland", "Open\nvegetation", "Forest", "Other"]
    ax.set_xticks(np.arange(len(data)), labels)
    ax.set_ylabel("Share of recurrent MFAD (%)")
    ax.set_ylim(0, 60)
    for bar, share, count in zip(
        bars, data["mfad_share"], data["recurrent_units"]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            share * 100 + 1.6,
            f"{share:.1%}\n(n={int(count)})",
            ha="center",
            va="bottom",
            fontsize=5.6,
        )
    title(ax, "Cropland and open vegetation are co-dominant")
    frame(ax)
    if labelled:
        panel_label(ax, "a")


def fig4b(ax: plt.Axes, labelled: bool = True) -> None:
    plot = pd.read_csv(FWI / "fwi_pathway_interaction_slopes.csv")
    order = ["Cropland-managed", "Open vegetation", "Forest", "Other"]
    plot = plot.set_index("pathway").reindex(order).reset_index()
    plot[["coefficient", "ci_low", "ci_high"]] *= 100
    y = np.arange(len(plot))
    colors = [
        COLORS["gold"],
        COLORS["green"],
        COLORS["blue"],
        COLORS["grey_dark"],
    ]
    ax.errorbar(
        plot["coefficient"],
        y,
        xerr=[
            plot["coefficient"] - plot["ci_low"],
            plot["ci_high"] - plot["coefficient"],
        ],
        fmt="none",
        ecolor=COLORS["grey_dark"],
        capsize=2.2,
        linewidth=0.8,
    )
    ax.scatter(
        plot["coefficient"],
        y,
        color=colors,
        s=25,
        edgecolor="white",
        linewidth=0.35,
        zorder=3,
    )
    ax.axvline(0, color=COLORS["grey_dark"], linewidth=0.8)
    ax.set_yticks(
        y,
        ["Cropland", "Open vegetation", "Forest", "Other"],
    )
    ax.invert_yaxis()
    ax.set_xlabel(
        "Annual-elevation probability change\n"
        "per robust SD of local FWI98 days (percentage points)"
    )
    title(ax, "Fire-weather sensitivity differs by pathway")
    frame(ax, "x")
    if labelled:
        panel_label(ax, "b")


def fig4c(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(
        MOBILITY / "multiscale_spatial_mobility_summary.csv"
    )
    x = data["scale_m"] / 1000
    ax.plot(
        x,
        data["extent_weighted_repeated_cell_share"] * 100,
        marker="o",
        color=COLORS["coral"],
        linewidth=1.5,
        label="Extent in cells active >=2 years",
    )
    ax.plot(
        x,
        data["median_early_late_jaccard"] * 100,
        marker="s",
        color=COLORS["blue"],
        linewidth=1.5,
        label="Early-late cell Jaccard",
    )
    ax.set_xticks([2.5, 5, 10])
    ax.set_ylim(35, 104)
    ax.set_xlabel("Equal-area grid size (km)")
    ax.set_ylabel("Spatial recurrence metric (%)")
    title(ax, "Regional recurrence contains shifting source mosaics")
    frame(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=5.4,
    )
    if labelled:
        panel_label(ax, "c")


def fig4d(ax: plt.Axes, labelled: bool = True) -> None:
    wui = pd.read_csv(WUI / "wui_context_fire_extent_summary.csv")
    fua = pd.read_csv(FUA / "fua_threshold_fire_extent_summary.csv")
    wui_map = {
        "Non-WUI working-landscape dominant": "Non-WUI working",
        "Mixed WUI-working context": "Mixed",
        "Formal WUI-dominant": "Formal WUI",
        "Urban/non-vegetated non-WUI dominant": "Other non-WUI",
        "No raster data": "Unmatched",
    }
    wui["label"] = wui["wui_overlap_context"].map(wui_map)
    wui_order = [
        "Non-WUI working",
        "Mixed",
        "Formal WUI",
        "Other non-WUI",
        "Unmatched",
    ]
    wui_values = (
        wui.set_index("label")["fire_extent_share"]
        .reindex(wui_order)
        .fillna(0)
    )
    fua50 = fua[fua["threshold"].eq(0.50)].set_index(
        "classification"
    )["share_of_all_fire_extent"]
    categories = [
        ("Non-WUI working / FUA external", COLORS["green"]),
        ("Mixed or other", COLORS["blue"]),
        ("Formal WUI / FUA connected", COLORS["gold"]),
        ("Unmatched", COLORS["grey"]),
    ]
    rows = [
        (
            "Formal-WUI context",
            [
                wui_values["Non-WUI working"],
                wui_values["Mixed"] + wui_values["Other non-WUI"],
                wui_values["Formal WUI"],
                wui_values["Unmatched"],
            ],
        ),
        (
            "Own-FUA context",
            [
                fua50.get("FUA-external", 0),
                0,
                fua50.get("FUA-connected", 0),
                fua50.get("FUA-unmatched", 0),
            ],
        ),
    ]
    for y, (row_label, values) in enumerate(rows):
        left = 0.0
        for (category, color), value in zip(categories, values):
            ax.barh(
                y,
                value * 100,
                left=left,
                color=color,
                height=0.48,
                label=category if y == 0 else None,
            )
            if value >= 0.04:
                ax.text(
                    left + value * 50,
                    y,
                    f"{value:.1%}",
                    ha="center",
                    va="center",
                    fontsize=5.7,
                )
            left += value * 100
    ax.set_yticks([0, 1], [row[0] for row in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Cumulative mapped fire extent (%)")
    title(ax, "Most recurrent extent lies beyond formal urban boundaries")
    frame(ax, "x")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=4,
        fontsize=5.2,
    )
    if labelled:
        panel_label(ax, "d")


def build_fig4() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.65))
    for function, ax in zip(
        [fig4a, fig4b, fig4c, fig4d], axes.ravel()
    ):
        function(ax)
    fig.subplots_adjust(
        left=0.11,
        right=0.98,
        top=0.91,
        bottom=0.12,
        wspace=0.47,
        hspace=0.74,
    )
    fig.suptitle(
        "Working-landscape pathways combine regional persistence with mobile local sources",
        fontsize=9.4,
        fontweight="bold",
        y=0.985,
    )
    save_figure(fig, "Fig4_multidimensional_pathway_context_v1")


def fig5a(ax: plt.Axes, labelled: bool = True) -> None:
    land = load_land()
    map_bounds = (-180.0, -58.0, 180.0, 82.0)
    land = land.clip(box(*map_bounds), keep_geom_type=False)
    city = pd.read_csv(ADMIN / "city_fire_extent_coordination_metrics.csv")
    coords = pd.read_csv(CLUSTER / "local_moran_city_results.csv")[
        ["city_id", "lon", "lat"]
    ]
    city = city.merge(coords, on="city_id", validate="one_to_one")
    land.plot(
        ax=ax,
        color=COLORS["land"],
        edgecolor=COLORS["land_edge"],
        linewidth=0.22,
    )
    max_extent = max(city["assigned_fire_extent"].quantile(0.98), 1e-9)
    sizes = 10 + 58 * np.sqrt(
        (city["assigned_fire_extent"] / max_extent).clip(0, 1)
    )
    scatter = ax.scatter(
        city["lon"],
        city["lat"],
        c=city["n_adm2_to_cover_80pct"],
        s=sizes,
        cmap=ListedColormap(
            ["#DDEAE6", "#B6D4CB", "#88B8AA", "#5F998A", "#3F7469"]
        ),
        alpha=0.90,
        edgecolor="white",
        linewidth=0.35,
        clip_on=True,
    )
    ax.set_xlim(map_bounds[0], map_bounds[2])
    ax.set_ylim(map_bounds[1], map_bounds[3])
    ax.set_xticks([-120, -60, 0, 60, 120])
    ax.set_yticks([-40, 0, 40, 80])
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    title(ax, "Coordination span varies among recurrent systems")
    frame(ax, None)
    colorbar = plt.colorbar(
        scatter, ax=ax, orientation="horizontal", fraction=0.052, pad=0.22
    )
    colorbar.set_label("ADM2 units covering 80% of mapped extent")
    if labelled:
        panel_label(ax, "a")


def fig5b(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(
        ADMIN / "pathway_adm2_fire_extent_coverage_curves.csv"
    )
    palette = {
        "Cropland-managed": (COLORS["gold"], "Cropland"),
        "Open vegetation": (COLORS["green"], "Open vegetation"),
    }
    for pathway, (color, label) in palette.items():
        subset = data[data["pathway"].eq(pathway)]
        ax.plot(
            subset["k_adm2"],
            subset["extent_weighted_mean_coverage"] * 100,
            color=color,
            marker="o",
            linewidth=1.6,
            label=label,
        )
    ax.set_xticks([1, 2, 3, 5, 10])
    ax.set_ylim(25, 102)
    ax.set_xlabel("Highest-contributing ADM2 units included")
    ax.set_ylabel("Mapped fire extent covered (%)")
    title(ax, "A finite jurisdiction set captures most sources")
    frame(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=5.7,
    )
    if labelled:
        panel_label(ax, "b")


def fig5c(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(
        ADMIN / "city_pathway_fire_extent_coordination_metrics.csv"
    )
    rows = []
    for pathway, group in data.groupby("pathway"):
        weights = group["assigned_fire_extent"]
        rows.append(
            {
                "pathway": pathway,
                "outside_adm1": np.average(
                    group["outside_core_adm1_fire_extent_share"],
                    weights=weights,
                ),
                "outside_adm2": np.average(
                    group["outside_core_adm2_fire_extent_share"],
                    weights=weights,
                ),
            }
        )
    summary = pd.DataFrame(rows)
    order = ["Cropland-managed", "Open vegetation", "Forest", "Other"]
    summary = summary.set_index("pathway").reindex(order).dropna().reset_index()
    x = np.arange(len(summary))
    width = 0.34
    ax.bar(
        x - width / 2,
        summary["outside_adm1"] * 100,
        width,
        color=COLORS["blue"],
        label="Outside focal ADM1",
    )
    ax.bar(
        x + width / 2,
        summary["outside_adm2"] * 100,
        width,
        color=COLORS["coral"],
        label="Outside focal ADM2",
    )
    labels = {
        "Cropland-managed": "Cropland",
        "Open vegetation": "Open veg.",
        "Forest": "Forest",
        "Other": "Other",
    }
    ax.set_xticks(x, [labels[value] for value in summary["pathway"]])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Mapped fire extent outside focal unit (%)")
    title(ax, "Sources frequently cross the city core's jurisdiction")
    frame(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=5.5,
    )
    if labelled:
        panel_label(ax, "c")


def fig5d(ax: plt.Axes, labelled: bool = True) -> None:
    data = pd.read_csv(POLICY / "policy_case_outcome_summary.csv")
    cases = [
        "Nigeria 2011",
        "North India 2018",
        "NE China 2018",
        "Punjab, Pakistan 2020",
    ]
    outcomes = ["MFAD", "Fire extent", "Activity units"]
    pivot = data.pivot(
        index="case_label",
        columns="outcome_name",
        values="mean_post_gap_log1p_arle_density",
    ).reindex(cases)[outcomes]
    status = data.pivot(
        index="case_label",
        columns="outcome_name",
        values="interpretation_status",
    ).reindex(cases)[outcomes]
    image = ax.imshow(
        pivot.to_numpy(),
        cmap="RdBu_r",
        vmin=-max(abs(pivot.to_numpy()).max(), 0.2),
        vmax=max(abs(pivot.to_numpy()).max(), 0.2),
        aspect="auto",
    )
    for row in range(len(cases)):
        for column in range(len(outcomes)):
            supported = status.iloc[row, column] == "interpretable"
            value = pivot.iloc[row, column]
            text_color = (
                "white"
                if abs(value) / max(abs(pivot.to_numpy()).max(), 0.2) >= 0.60
                else COLORS["text"]
            )
            ax.text(
                column,
                row,
                f"{value:+.2f}" if supported else f"{value:+.2f}\nlow support",
                ha="center",
                va="center",
                fontsize=5.4,
                color=text_color,
                fontweight="bold" if supported else "normal",
            )
    ax.set_xticks(np.arange(len(outcomes)), outcomes)
    ax.set_yticks(
        np.arange(len(cases)),
        ["Nigeria\n2011", "North India\n2018", "NE China\n2018", "Punjab, Pakistan\n2020"],
    )
    ax.set_xlabel("Observed minus synthetic post-anchor gap")
    title(ax, "Policy-date responses are case- and outcome-specific")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    if labelled:
        panel_label(ax, "d")


def build_fig5() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.75))
    for function, ax in zip(
        [fig5a, fig5b, fig5c, fig5d], axes.ravel()
    ):
        function(ax)
    fig.subplots_adjust(
        left=0.12,
        right=0.98,
        top=0.91,
        bottom=0.12,
        wspace=0.44,
        hspace=0.72,
    )
    fig.suptitle(
        "Recurrent source systems define finite coordination needs, not uniform policy effects",
        fontsize=9.4,
        fontweight="bold",
        y=0.985,
    )
    save_figure(fig, "Fig5_multidimensional_governance_policy_v1")


def write_captions() -> None:
    captions = {
        "Fig1_multidimensional_scope_discovery_v1_caption.md": (
            "**Fig. 1 | Study scope and discovery under the multidimensional "
            "fire-activity framework.** a, Annual GFA mapped fire extent, "
            "cumulative duration and unique 5 km by 7-day activity units in "
            "the 4.8-50 km domain, indexed to 2002. Mann-Kendall tests and "
            "Sen slopes are reported in source data. b, Formal-WUI mapped "
            "fire extent captured by nested near-edge bands and the share of "
            "each band's extent originating at formal-WUI ignition pixels. "
            "c, All 524 population-threshold cities; symbol size for recurrent "
            "systems is proportional to cumulative MFAD, and labels identify "
            "selected FDR-retained high-high cities. d, Matched city-side minus "
            "translated non-city-control differences for observed event "
            "frequency and mapped fire extent. Error bars are 95% cluster "
            "bootstrap intervals."
        ),
        "Fig2_multidimensional_recurrence_validation_v1_caption.md": (
            "**Fig. 2 | Non-random, spatially clustered and temporally "
            "portable recurrence.** a, Distribution of recurrent-unit counts "
            "under 999 within-year, region, pathway and distance-zone matched "
            "randomizations. b, Years with concordantly elevated activity in "
            "2002-2012 and 2013-2023. c, Global Moran's I across 4-16 nearest "
            "neighbours for log cumulative MFAD and the binary recurrent-system "
            "indicator. d, Recurrent prevalence and early-late AUC after "
            "rebuilding all three annual references within complete 0.5, 1, 2 "
            "and 5 million population-threshold samples."
        ),
        "Fig3_multidimensional_external_validation_v1_caption.md": (
            "**Fig. 3 | Independent active-fire and carbon validation.** "
            "a, Annual standard-quality S-NPP/VIIRS active-fire density in "
            "units classified from 2002-2011 GFA data and other units. b, "
            "Whole-city bootstrap density ratios under three VIIRS detection "
            "contracts. c, Annual share of GFED5 carbon allocated to units "
            "classified as recurrent from 2002-2012 GFA data. d, Later GFED "
            "carbon-density ratios across four spatial-allocation contracts. "
            "Error bars are 95% whole-city or city-cluster intervals."
        ),
        "Fig4_multidimensional_pathway_context_v1_caption.md": (
            "**Fig. 4 | Landscape, fire-weather, spatial-mobility and urban-boundary "
            "context.** a, Cumulative MFAD contribution and recurrent-unit "
            "counts by dominant landscape pathway. b, Pathway-specific slopes "
            "from the two-way fixed-effects interaction model relating annual "
            "concordant elevation to robust-standardized locally extreme FWI-day "
            "frequency; error bars are 95% city-zone and year-clustered intervals. "
            "c, Fire-extent recurrence and early-late footprint "
            "overlap across 2.5, 5 and 10 km grids. d, Cumulative mapped fire "
            "extent by formal-WUI context and by own-FUA context at the 50% "
            "overlap rule. Boundary overlays are contextual diagnostics, not "
            "smoke-exposure models."
        ),
        "Fig5_multidimensional_governance_policy_v1_caption.md": (
            "**Fig. 5 | Administrative coordination span and policy-evidence "
            "boundary.** a, Number of ADM2 source units required to cover 80% "
            "of each represented recurrent city's cumulative GFA mapped fire "
            "extent; symbol size represents assigned extent. b, Extent covered "
            "as the highest-contributing ADM2 units are added. c, Extent "
            "originating outside the ADM1 and ADM2 containing the city core. "
            "d, Post-anchor observed-minus-synthetic gaps for four registered "
            "policy contexts and three outcomes. 'Low support' denotes failure "
            "of the prespecified pre-fit/effective-donor rule. Policy dates are "
            "time anchors and do not identify enforcement or causal effects."
        ),
    }
    for name, text in captions.items():
        (CAPTION / name).write_text(text + "\n", encoding="utf-8")


def export_independent_panels() -> None:
    panel_functions = {
        "Fig1a_multidimensional_annual_attributes_v1": fig1a,
        "Fig1b_formal_wui_concordance_v1": fig1b,
        "Fig1c_recurrent_city_map_v1": fig1c,
        "Fig1d_city_control_physical_effects_v1": fig1d,
        "Fig2a_matched_recurrence_null_v1": fig2a,
        "Fig2b_temporal_portability_v1": fig2b,
        "Fig2c_spatial_clustering_sensitivity_v1": fig2c,
        "Fig2d_population_threshold_sensitivity_v1": fig2d,
        "Fig3a_viirs_annual_validation_v1": fig3a,
        "Fig3b_viirs_contracts_v1": fig3b,
        "Fig3c_gfed_annual_carbon_share_v1": fig3c,
        "Fig3d_gfed_allocation_sensitivity_v1": fig3d,
        "Fig4a_pathway_mfad_share_v1": fig4a,
        "Fig4b_fwi_pathway_slopes_v1": fig4b,
        "Fig4c_spatial_mobility_v1": fig4c,
        "Fig4d_wui_fua_context_v1": fig4d,
        "Fig5a_administrative_span_map_v1": fig5a,
        "Fig5b_adm2_coverage_curves_v1": fig5b,
        "Fig5c_cross_boundary_extent_v1": fig5c,
        "Fig5d_policy_outcome_support_v1": fig5d,
    }
    manifest = []
    for stem, function in panel_functions.items():
        export_panel(function, stem)
        manifest.append(
            {
                "panel": stem.split("_")[0],
                "stem": stem,
                "png": str(INDEPENDENT / "png" / f"{stem}.png"),
                "pdf": str(INDEPENDENT / "pdf" / f"{stem}.pdf"),
                "svg": str(INDEPENDENT / "svg" / f"{stem}.svg"),
                "tiff": str(INDEPENDENT / "tiff" / f"{stem}.tiff"),
            }
        )
    pd.DataFrame(manifest).to_csv(
        INDEPENDENT / "independent_panel_manifest.csv", index=False
    )


def main() -> None:
    ensure_dirs()
    style()
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    export_independent_panels()
    write_captions()
    print("Generated five composite figures and 20 independent panels.")


if __name__ == "__main__":
    main()
