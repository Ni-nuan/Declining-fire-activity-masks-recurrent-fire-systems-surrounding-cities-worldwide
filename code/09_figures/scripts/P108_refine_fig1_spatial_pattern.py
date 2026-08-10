from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PNAS = ROOT / "outputs" / "pnas_submission_package"
BASE_SCRIPT = (
    ROOT
    / "code"
    / "09_figures"
    / "scripts"
    / "P45_multidimensional_main_figures.py"
)
WORK = PNAS / "03_figures" / "fig1_spatial_refinement_working"
SOURCE_SVG = (
    PNAS
    / "03_figures"
    / "source_composites_pre_layout"
    / "main"
    / "Fig1_multidimensional_scope_discovery_v1.svg"
)
SUMMARY_CSV = (
    PNAS
    / "05_analysis_results"
    / "fig1c_recurrent_system_world_region_summary.csv"
)
SUMMARY_MD = (
    PNAS
    / "05_analysis_results"
    / "fig1c_spatial_pattern_summary.md"
)
CITY_RESULTS = (
    ROOT
    / "outputs"
    / "multidimensional_spatial_clustering_pop1m"
    / "local_moran_city_results.csv"
)
ANNUAL_PANEL = (
    ROOT
    / "outputs"
    / "full_sample_reference_redesign_pop1m"
    / "full_sample_annual_panel_active_fire_median.csv.gz"
)


def load_module():
    specification = importlib.util.spec_from_file_location(
        "p45_fig1_spatial_refinement", BASE_SCRIPT
    )
    if specification is None or specification.loader is None:
        raise ImportError(BASE_SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def summarize_spatial_pattern() -> pd.DataFrame:
    cities = pd.read_csv(CITY_RESULTS)
    regions = (
        pd.read_csv(ANNUAL_PANEL, usecols=["city_id", "region"])
        .drop_duplicates("city_id")
        .assign(region=lambda frame: frame["region"].str.replace("\ufeff", "", regex=False))
    )
    recurrent = cities.merge(regions, on="city_id", how="left", validate="one_to_one")
    recurrent = recurrent.loc[recurrent["is_recurrent_system"].astype(bool)].copy()
    summary = (
        recurrent.groupby("region", as_index=False)
        .agg(
            recurrent_cities=("city_id", "nunique"),
            recurrent_zones=("recurrent_outer_zones", "sum"),
            cumulative_mfad=("cumulative_mfad", "sum"),
        )
        .sort_values("cumulative_mfad", ascending=False)
    )
    summary["recurrent_city_share_pct"] = (
        100 * summary["recurrent_cities"] / recurrent["city_id"].nunique()
    )
    summary["cumulative_mfad_share_pct"] = (
        100 * summary["cumulative_mfad"] / recurrent["cumulative_mfad"].sum()
    )
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_CSV, index=False, float_format="%.6f")

    high_high = recurrent.loc[
        recurrent["is_high_high_fdr05"].astype(bool),
        ["city_name", "country", "region", "cumulative_mfad"],
    ].sort_values("cumulative_mfad", ascending=False)
    asia = summary.loc[
        summary["region"].isin(
            ["Central and Southern Asia", "Eastern and South-Eastern Asia"]
        )
    ]
    latin_africa = summary.loc[
        summary["region"].isin(
            ["Latin America and the Caribbean", "Sub-Saharan Africa"]
        )
    ]
    north_oceania = summary.loc[
        summary["region"].isin(
            ["Northern America", "Australia and New Zealand"]
        )
    ]
    lines = [
        "# Fig. 1C Spatial Pattern Summary",
        "",
        "## Global distribution",
        "",
        f"- Recurrent-system cities: {recurrent['city_id'].nunique()} across "
        f"{summary['region'].nunique()} world regions.",
        f"- Central and Southern Asia plus Eastern and South-Eastern Asia: "
        f"{int(asia['recurrent_cities'].sum())} cities and "
        f"{asia['cumulative_mfad_share_pct'].sum():.1f}% of cumulative MFAD.",
        f"- Latin America and the Caribbean plus Sub-Saharan Africa: "
        f"{int(latin_africa['recurrent_cities'].sum())} cities and "
        f"{latin_africa['cumulative_mfad_share_pct'].sum():.1f}% of cumulative MFAD.",
        f"- Northern America plus Australia and New Zealand: "
        f"{int(north_oceania['recurrent_cities'].sum())} cities and "
        f"{north_oceania['cumulative_mfad_share_pct'].sum():.1f}% of cumulative MFAD.",
        "",
        "## FDR-retained high-high cities",
        "",
    ]
    for row in high_high.itertuples(index=False):
        lines.append(
            f"- {row.city_name}, {row.country} ({row.region}): "
            f"cumulative MFAD {row.cumulative_mfad:.2f}."
        )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def draw_refined_fig1() -> None:
    module = load_module()
    module.FIG = WORK
    module.CAPTION = WORK / "captions"
    module.INDEPENDENT = WORK / "independent_panels"
    module.ensure_dirs()
    module.style()

    def refined_fig1c(ax, labelled: bool = True) -> None:
        land = module.gpd.clip(
            module.load_land(), module.box(-180, -58, 180, 82)
        )
        data = pd.read_csv(module.CLUSTER / "local_moran_city_results.csv")
        land.plot(
            ax=ax,
            color=module.COLORS["land"],
            edgecolor=module.COLORS["land_edge"],
            linewidth=0.22,
            zorder=0,
        )
        background = data.loc[~data["is_recurrent_system"].astype(bool)]
        recurrent = data.loc[data["is_recurrent_system"].astype(bool)]
        ax.scatter(
            background["lon"],
            background["lat"],
            s=3.2,
            color=module.COLORS["grey"],
            alpha=0.52,
            linewidth=0,
            label="Other sampled cities",
            zorder=2,
        )
        scale = max(recurrent["cumulative_mfad"].quantile(0.98), 1e-9)
        sizes = 6 + 30 * module.np.sqrt(
            (recurrent["cumulative_mfad"] / scale).clip(0, 1)
        )
        ax.scatter(
            recurrent["lon"],
            recurrent["lat"],
            s=sizes,
            c=recurrent["cumulative_mfad"],
            cmap=module.ListedColormap(
                ["#C9DDD7", "#9BC1B6", "#70A696", "#457F70"]
            ),
            alpha=0.86,
            edgecolor="white",
            linewidth=0.25,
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
        key = data.loc[
            data["city_name"].isin(selected_labels)
            & data["is_high_high_fdr05"].astype(bool)
        ]
        for row in key.itertuples(index=False):
            dx, dy = selected_labels[str(row.city_name)]
            annotation = ax.annotate(
                str(row.city_name),
                (row.lon, row.lat),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=5.1,
                ha="left" if dx > 0 else "right",
                va="bottom" if dy > 0 else "top",
                arrowprops={
                    "arrowstyle": "-",
                    "linewidth": 0.35,
                    "color": module.COLORS["grey_dark"],
                },
                zorder=7,
            )
            annotation.set_path_effects(
                [
                    module.path_effects.withStroke(
                        linewidth=1.3, foreground="white"
                    )
                ]
            )
        ax.set_xlim(-180, 180)
        ax.set_ylim(-58, 82)
        ax.set_xticks([-120, -60, 0, 60, 120])
        ax.set_yticks([-40, 0, 40, 80])
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        module.title(ax, "Recurrent systems are widespread but uneven")
        module.frame(ax, None)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.34),
            ncol=2,
            fontsize=5.6,
            borderaxespad=0,
        )
        if labelled:
            module.panel_label(ax, "c")

    module.fig1c = refined_fig1c
    module.build_fig1()
    generated = (
        WORK / "svg" / "Fig1_multidimensional_scope_discovery_v1.svg"
    )
    if not generated.exists():
        raise FileNotFoundError(generated)
    SOURCE_SVG.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(generated, SOURCE_SVG)


def main() -> None:
    summary = summarize_spatial_pattern()
    draw_refined_fig1()
    print(SUMMARY_CSV)
    print(SUMMARY_MD)
    print(SOURCE_SVG)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
