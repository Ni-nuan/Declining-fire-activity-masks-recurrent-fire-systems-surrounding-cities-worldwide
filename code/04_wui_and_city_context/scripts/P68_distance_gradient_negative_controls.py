from __future__ import annotations

import importlib.util
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[3]
P31_PATH = (
    ROOT
    / "code"
    / "03_external_validation"
    / "scripts"
    / "P31_independent_viirs_validation.py"
)
EXISTING = (
    ROOT
    / "outputs"
    / "robustness_unique_assignment_pop1m_annual"
    / "fire_city_band_matches_pop1m.csv.gz"
)
DISTANT = (
    ROOT
    / "outputs"
    / "city_proximity_distance_control_pop1m"
    / "distant_50_100km_multi_matches.csv.gz"
)
MATCHED_EFFECTS = (
    ROOT
    / "outputs"
    / "city_association_activity_signature_pop1m"
    / "pathway_effects.csv"
)
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "07_upgrade_experiments"
    / "03_distance_gradient_controls"
)
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

YEARS = list(range(2002, 2024))
SEED = 20260727
N_BOOT = 5_000
BAND_SPECS = {
    "near_edge_0_4p8km": (0, 4_800),
    "periurban_4p8_10km": (4_800, 10_000),
    "periurban_10_25km": (10_000, 25_000),
    "extended_25_50km": (25_000, 50_000),
    "distant_50_100km": (50_000, 100_000),
}
BAND_ORDER = list(BAND_SPECS)
BAND_LABELS = {
    "near_edge_0_4p8km": "0-4.8 km",
    "periurban_4p8_10km": "4.8-10 km",
    "periurban_10_25km": "10-25 km",
    "periurban_4p8_25km": "4.8-25 km",
    "extended_25_50km": "25-50 km",
    "distant_50_100km": "50-100 km",
}
METRICS = {
    "fire_size": "Fire-event area",
    "cumulative_duration": "Cumulative event-days",
    "event_count": "Fire-event count",
}
COLORS = {
    "area": "#D9856A",
    "duration": "#6FA79B",
    "events": "#6595BF",
    "teal": "#6FA79B",
    "gold": "#D5A94F",
    "gray": "#7D8791",
}


def load_p31():
    spec = importlib.util.spec_from_file_location("p31_viirs", P31_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {P31_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg", "tiff"):
        (FIGURES / extension).mkdir(parents=True, exist_ok=True)


def pathway(landcover: str) -> str:
    if landcover == "Croplands":
        return "Cropland"
    if landcover in {
        "Savannas",
        "Grasslands",
        "Woody savannas",
        "Closed shrublands",
        "Open shrublands",
        "Shrublands",
    }:
        return "Open vegetation"
    if "forest" in str(landcover).lower():
        return "Forest"
    return "Other"


def build_band_areas() -> pd.DataFrame:
    cache = TABLES / "city_distance_band_areas.csv"
    if cache.exists():
        return pd.read_csv(cache)
    cities = load_p31().ghsl_cities()
    rows: list[dict[str, float | int | str]] = []
    for city in cities.itertuples(index=False):
        for band, (inner, outer) in BAND_SPECS.items():
            outer_geometry = city.geometry.buffer(outer)
            inner_geometry = city.geometry if inner == 0 else city.geometry.buffer(inner)
            geometry = outer_geometry.difference(inner_geometry)
            rows.append(
                {
                    "city_id": int(city.city_id),
                    "city_name": city.city_name,
                    "country": city.country,
                    "region": city.region,
                    "band": band,
                    "band_area_km2": geometry.area / 1_000_000,
                }
            )
    area = pd.DataFrame(rows)
    if len(area) != 524 * len(BAND_SPECS):
        raise ValueError("Unexpected city-band area count")
    area.to_csv(cache, index=False, encoding="utf-8-sig")
    return area


def nearest_event_assignment() -> pd.DataFrame:
    cache = TABLES / "nearest_city_event_assignments_0_100km.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)

    existing = pd.read_csv(
        EXISTING,
        usecols=[
            "year",
            "year_fire_id",
            "fire_ID",
            "size",
            "duration",
            "landcover",
            "city_id",
            "city_name",
            "country",
            "rank_pop",
            "pop_2025",
            "band",
            "distance_to_core_m",
        ],
    )
    existing["band"] = existing["band"].replace(
        {
            "wui_0_2p4km": "near_edge_0_4p8km",
            "wui_2p4_4p8km": "near_edge_0_4p8km",
        }
    )
    existing = existing[existing["band"].isin(BAND_ORDER)]

    distant = pd.read_csv(
        DISTANT,
        usecols=[
            "year",
            "year_fire_id",
            "fire_ID",
            "size",
            "duration",
            "landcover",
            "city_id",
            "city_name",
            "country",
            "rank_pop",
            "pop_2025",
            "band",
            "distance_to_core_m",
        ],
    )
    candidates = pd.concat([existing, distant], ignore_index=True)
    nearest = (
        candidates.sort_values(["year_fire_id", "distance_to_core_m", "rank_pop"])
        .drop_duplicates("year_fire_id")
        .copy()
    )
    nearest["pathway"] = nearest["landcover"].map(pathway)
    nearest.to_csv(cache, index=False, compression="gzip", encoding="utf-8-sig")
    return nearest


def complete_annual_panel(events: pd.DataFrame, areas: pd.DataFrame) -> pd.DataFrame:
    cache = TABLES / "distance_pathway_annual_panel.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    pathways = ["Cropland", "Open vegetation", "Forest", "Other"]
    base = (
        areas.merge(pd.DataFrame({"year": YEARS}), how="cross")
        .merge(pd.DataFrame({"pathway": pathways}), how="cross")
    )
    observed = (
        events.groupby(["year", "city_id", "band", "pathway"], as_index=False)
        .agg(
            fire_size=("size", "sum"),
            cumulative_duration=("duration", "sum"),
            event_count=("year_fire_id", "nunique"),
        )
    )
    panel = base.merge(
        observed,
        on=["year", "city_id", "band", "pathway"],
        how="left",
        validate="one_to_one",
    )
    for metric in METRICS:
        panel[metric] = panel[metric].fillna(0)
        panel[f"{metric}_density"] = panel[metric] / panel["band_area_km2"] * 1_000
    panel.to_csv(cache, index=False, compression="gzip", encoding="utf-8-sig")
    return panel


def pooled_periurban(panel: pd.DataFrame) -> pd.DataFrame:
    peri = panel[panel["band"].isin(["periurban_4p8_10km", "periurban_10_25km"])].copy()
    grouping = ["year", "city_id", "city_name", "country", "region", "pathway"]
    aggregations: dict[str, tuple[str, str]] = {
        "band_area_km2": ("band_area_km2", "sum"),
    }
    for metric in METRICS:
        aggregations[metric] = (metric, "sum")
    pooled = peri.groupby(grouping, as_index=False).agg(**aggregations)
    pooled["band"] = "periurban_4p8_25km"
    for metric in METRICS:
        pooled[f"{metric}_density"] = pooled[metric] / pooled["band_area_km2"] * 1_000
    return pooled


def paired_log_contrasts(panel: pd.DataFrame) -> pd.DataFrame:
    augmented = pd.concat([panel, pooled_periurban(panel)], ignore_index=True, sort=False)
    comparisons = [
        "near_edge_0_4p8km",
        "periurban_4p8_10km",
        "periurban_10_25km",
        "periurban_4p8_25km",
        "extended_25_50km",
    ]
    rows: list[dict[str, float | int | str]] = []
    for pathway_name in ["Cropland", "Open vegetation", "Forest", "Other"]:
        pathway_panel = augmented[augmented["pathway"].eq(pathway_name)]
        for metric in METRICS:
            column = f"{metric}_density"
            wide = pathway_panel.pivot(
                index=["city_id", "year"],
                columns="band",
                values=column,
            )
            for comparison in comparisons:
                paired = wide[[comparison, "distant_50_100km"]].dropna()
                delta = np.log1p(paired[comparison]) - np.log1p(paired["distant_50_100km"])
                design = np.ones((len(delta), 1))
                model = sm.OLS(delta.to_numpy(), design).fit(
                    cov_type="cluster",
                    cov_kwds={"groups": paired.index.get_level_values("city_id").to_numpy()},
                )
                coefficient = float(model.params[0])
                standard_error = float(model.bse[0])
                rows.append(
                    {
                        "pathway": pathway_name,
                        "metric": metric,
                        "comparison_band": comparison,
                        "reference_band": "distant_50_100km",
                        "n_city_years": len(delta),
                        "n_cities": paired.index.get_level_values("city_id").nunique(),
                        "coefficient_log1p_density": coefficient,
                        "cluster_se": standard_error,
                        "ci_low": coefficient - 1.96 * standard_error,
                        "ci_high": coefficient + 1.96 * standard_error,
                        "p_value": float(model.pvalues[0]),
                        "approx_percent_difference": 100 * np.expm1(coefficient),
                    }
                )
    return pd.DataFrame(rows)


def global_density_ratios(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    augmented = pd.concat([panel, pooled_periurban(panel)], ignore_index=True, sort=False)
    groups = ["near_edge_0_4p8km", "periurban_4p8_25km", "extended_25_50km"]
    rows: list[dict[str, float | str]] = []
    boot_rows: list[pd.DataFrame] = []
    rng = np.random.default_rng(SEED)

    for pathway_name in ["Cropland", "Open vegetation"]:
        pathway_panel = augmented[augmented["pathway"].eq(pathway_name)]
        for metric in METRICS:
            city = (
                pathway_panel.groupby(["city_id", "band"], as_index=False)
                .agg(total=(metric, "sum"), area=("band_area_km2", "sum"))
            )
            cities = city["city_id"].drop_duplicates().to_numpy()
            total = (
                city.pivot(index="city_id", columns="band", values="total")
                .reindex(index=cities)
                .fillna(0)
            )
            area = (
                city.pivot(index="city_id", columns="band", values="area")
                .reindex(index=cities)
                .fillna(0)
            )
            frequencies = rng.multinomial(
                len(cities),
                np.full(len(cities), 1 / len(cities)),
                size=N_BOOT,
            )
            distant_density = (
                frequencies @ total["distant_50_100km"].to_numpy()
            ) / (frequencies @ area["distant_50_100km"].to_numpy())
            for band in groups:
                observed_ratio = (
                    total[band].sum() / area[band].sum()
                ) / (
                    total["distant_50_100km"].sum()
                    / area["distant_50_100km"].sum()
                )
                sampled_density = (frequencies @ total[band].to_numpy()) / (
                    frequencies @ area[band].to_numpy()
                )
                ratio = sampled_density / distant_density
                ratio = ratio[np.isfinite(ratio)]
                rows.append(
                    {
                        "pathway": pathway_name,
                        "metric": metric,
                        "comparison_band": band,
                        "density_ratio": observed_ratio,
                        "ci_low": np.quantile(ratio, 0.025),
                        "ci_high": np.quantile(ratio, 0.975),
                    }
                )
                boot_rows.append(
                    pd.DataFrame(
                        {
                            "pathway": pathway_name,
                            "metric": metric,
                            "comparison_band": band,
                            "density_ratio": ratio,
                        }
                    )
                )
    return pd.DataFrame(rows), pd.concat(boot_rows, ignore_index=True)


def matched_control_evidence() -> pd.DataFrame:
    effects = pd.read_csv(MATCHED_EFFECTS)
    effects = effects[
        effects["analysis_subset"].eq("primary_common_support")
        & effects["pathway"].isin(["Cropland", "Open vegetation"])
        & effects["metric"].isin(["n_fires_density", "fire_size_density"])
    ].copy()
    effects["metric"] = effects["metric"].map(
        {"n_fires_density": "event_count", "fire_size_density": "fire_size"}
    )
    effects["comparison"] = "4.8-50 km city-side vs translated noncity control"
    return effects


def save_figure(fig: plt.Figure, stem: str) -> None:
    for extension in ("png", "pdf", "svg", "tiff"):
        kwargs = {"transparent": True, "bbox_inches": "tight"}
        if extension in {"png", "tiff"}:
            kwargs["dpi"] = 400
        fig.savefig(FIGURES / extension / f"{stem}.{extension}", **kwargs)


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
        color="#34434D",
        clip_on=False,
    )


def draw_figures(
    contrasts: pd.DataFrame,
    ratios: pd.DataFrame,
    matched: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "axes.labelweight": "normal",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8), constrained_layout=True)
    metric_colors = {
        "fire_size": COLORS["area"],
        "cumulative_duration": COLORS["duration"],
        "event_count": COLORS["events"],
    }
    display_bands = [
        "near_edge_0_4p8km",
        "periurban_4p8_10km",
        "periurban_10_25km",
        "extended_25_50km",
    ]
    compact_band_labels = ["0-4.8\nkm", "4.8-10\nkm", "10-25\nkm", "25-50\nkm"]
    x = np.arange(len(display_bands))

    for axis, pathway_name, panel_title in (
        (axes[0, 0], "Cropland", "Cropland distance contrasts"),
        (axes[0, 1], "Open vegetation", "Open-vegetation distance contrasts"),
    ):
        subset = contrasts[
            contrasts["pathway"].eq(pathway_name)
            & contrasts["comparison_band"].isin(display_bands)
        ]
        for offset, (metric, label) in zip((-0.18, 0, 0.18), METRICS.items()):
            data = subset.set_index(["comparison_band", "metric"]).loc[
                [(band, metric) for band in display_bands]
            ].reset_index()
            axis.errorbar(
                x + offset,
                data["coefficient_log1p_density"],
                yerr=[
                    data["coefficient_log1p_density"] - data["ci_low"],
                    data["ci_high"] - data["coefficient_log1p_density"],
                ],
                fmt="o",
                color=metric_colors[metric],
                ecolor=metric_colors[metric],
                capsize=2,
                label=label,
            )
        axis.axhline(0, color="#8A8A8A", linestyle="--", linewidth=0.9)
        axis.set_xticks(x, compact_band_labels)
        axis.set_ylabel("Paired log-density contrast vs 50-100 km")
        axis.set_title(panel_title, loc="left", fontweight="bold")
        axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

    ratio_subset = ratios[ratios["comparison_band"].eq("periurban_4p8_25km")].copy()
    ratio_subset["label"] = ratio_subset["pathway"] + " | " + ratio_subset["metric"].map(METRICS)
    positions = np.arange(len(ratio_subset))[::-1]
    axes[1, 0].errorbar(
        ratio_subset["density_ratio"],
        positions,
        xerr=[
            ratio_subset["density_ratio"] - ratio_subset["ci_low"],
            ratio_subset["ci_high"] - ratio_subset["density_ratio"],
        ],
        fmt="o",
        color=COLORS["teal"],
        ecolor=COLORS["teal"],
        capsize=3,
    )
    axes[1, 0].axvline(1, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[1, 0].set_yticks(positions, ratio_subset["label"])
    axes[1, 0].set_xlabel("4.8-25 km / 50-100 km density ratio")
    axes[1, 0].set_title("Global distance-control ratios", loc="left", fontweight="bold")

    matched = matched.sort_values(["pathway", "metric"]).copy()
    matched["label"] = matched["pathway"] + " | " + matched["metric"].map(METRICS)
    positions = np.arange(len(matched))[::-1]
    axes[1, 1].errorbar(
        matched["percent_difference"],
        positions,
        xerr=[
            matched["percent_difference"] - matched["percent_ci_low"],
            matched["percent_ci_high"] - matched["percent_difference"],
        ],
        fmt="o",
        color=COLORS["gold"],
        ecolor=COLORS["gold"],
        capsize=3,
    )
    axes[1, 1].axvline(0, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[1, 1].set_yticks(positions, matched["label"])
    axes[1, 1].set_xlabel("City-side difference from translated control (%)")
    axes[1, 1].set_title("Matched noncity controls", loc="left", fontweight="bold")

    for axis, letter in zip(axes.flat, "abcd"):
        panel_label(axis, letter)
        axis.spines[["top", "right"]].set_visible(True)
        axis.grid(False)
    save_figure(fig, "FigS11_distance_gradient_negative_controls_v1")
    plt.close(fig)


def write_report(
    contrasts: pd.DataFrame,
    ratios: pd.DataFrame,
    matched: pd.DataFrame,
) -> pd.DataFrame:
    pooled = contrasts[
        contrasts["pathway"].eq("Cropland")
        & contrasts["comparison_band"].eq("periurban_4p8_25km")
    ]
    distance_positive = int((pooled["ci_low"] > 0).sum())
    matched_crop = matched[matched["pathway"].eq("Cropland")]
    matched_full = bool((matched_crop["percent_ci_low"] > 0).all())
    distance_full = distance_positive >= 2
    directional = bool(
        (pooled["coefficient_log1p_density"] > 0).sum() >= 2
        or (matched_crop["percent_difference"] > 0).all()
    )
    status = "full" if distance_full or matched_full else "directional" if directional else "fail"
    support_route = (
        "distance gradient and translated controls"
        if distance_full and matched_full
        else "distance gradient"
        if distance_full
        else "translated controls"
        if matched_full
        else "directional evidence only"
    )
    gate = pd.DataFrame(
        [
            {
                "gate": "A3_city_association_negative_controls",
                "status": status,
                "support_route": support_route,
                "cropland_distance_metrics_ci_above_zero": distance_positive,
                "cropland_matched_metrics_ci_above_zero": int(
                    (matched_crop["percent_ci_low"] > 0).sum()
                ),
                "decision_rule": (
                    "Full when at least two of three cropland 4.8-25 versus 50-100 km "
                    "paired contrasts have lower CIs above zero and/or both prespecified "
                    "translated-control cropland metrics have lower CIs above zero."
                ),
            }
        ]
    )
    gate.to_csv(TABLES / "A3_gate_decision.csv", index=False)

    def contrast_line(metric: str) -> pd.Series:
        return pooled.set_index("metric").loc[metric]

    area = contrast_line("fire_size")
    duration = contrast_line("cumulative_duration")
    events = contrast_line("event_count")
    ratio_crop = ratios[
        ratios["pathway"].eq("Cropland")
        & ratios["comparison_band"].eq("periurban_4p8_25km")
    ].set_index("metric")
    matched_area = matched_crop.set_index("metric").loc["fire_size"]
    matched_events = matched_crop.set_index("metric").loc["event_count"]

    text = f"""# A3 distance-gradient and negative-control results

## Frozen design

Every GFA event within 100 km of the 524 population-threshold cities was assigned once to its nearest city and to one non-overlapping distance band. Three original fire dimensions were retained without a composite weight: event area, cumulative event-days and event count. The primary city-associated comparison was 4.8-25 km versus a 50-100 km distance control within the same city-year. Log-density contrasts were estimated after pairing on city and year, with confidence intervals clustered by city.

The distance control does not guarantee land-cover comparability. Therefore, a second prespecified negative control used previously constructed translated noncity polygons matched on observable landscape covariates. Cropland and open vegetation were evaluated separately, and no legacy weighted index entered this analysis.

## Results

- Cropland 4.8-25 km versus 50-100 km paired log-density contrasts were {area.coefficient_log1p_density:.3f} for event area (95% city-clustered CI {area.ci_low:.3f} to {area.ci_high:.3f}), {duration.coefficient_log1p_density:.3f} for cumulative event-days ({duration.ci_low:.3f} to {duration.ci_high:.3f}), and {events.coefficient_log1p_density:.3f} for event count ({events.ci_low:.3f} to {events.ci_high:.3f}).
- The corresponding globally pooled 4.8-25/50-100 km density ratios were {ratio_crop.loc['fire_size', 'density_ratio']:.3f} for area, {ratio_crop.loc['cumulative_duration', 'density_ratio']:.3f} for cumulative event-days, and {ratio_crop.loc['event_count', 'density_ratio']:.3f} for event count.
- Against translated noncity controls, cropland event area was {matched_area.percent_difference:.1f}% higher (95% CI {matched_area.percent_ci_low:.1f}% to {matched_area.percent_ci_high:.1f}%) and event count was {matched_events.percent_difference:.1f}% higher ({matched_events.percent_ci_low:.1f}% to {matched_events.percent_ci_high:.1f}%).

## Gate

**A3 status: {status.upper()} via {support_route}.**

The 50-100 km ring tests whether fire activity simply rises with distance into rural landscapes; the translated control tests whether the cropland signal remains after matching observable landscape context. A positive matched cropland result supports a city-associated working-landscape signal, but it does not prove that urbanization caused the fires or that every event affected an urban receptor.
"""
    (OUT / "A3_distance_gradient_negative_control_results.md").write_text(
        text,
        encoding="utf-8",
    )
    return gate


def main() -> None:
    ensure_dirs()
    areas = build_band_areas()
    events = nearest_event_assignment()
    panel = complete_annual_panel(events, areas)
    contrasts = paired_log_contrasts(panel)
    ratios, bootstrap = global_density_ratios(panel)
    matched = matched_control_evidence()

    contrasts.to_csv(TABLES / "paired_distance_log_contrasts.csv", index=False)
    ratios.to_csv(TABLES / "global_distance_density_ratios.csv", index=False)
    bootstrap.to_csv(
        TABLES / "global_distance_density_ratio_bootstrap.csv.gz",
        index=False,
        compression="gzip",
    )
    matched.to_csv(TABLES / "translated_noncity_control_evidence.csv", index=False)
    draw_figures(contrasts, ratios, matched)
    gate = write_report(contrasts, ratios, matched)

    print(gate.to_string(index=False), flush=True)
    print(
        contrasts[
            contrasts["pathway"].eq("Cropland")
            & contrasts["comparison_band"].eq("periurban_4p8_25km")
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
