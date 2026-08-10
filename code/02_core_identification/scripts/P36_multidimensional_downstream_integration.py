from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy.stats import kendalltau, theilslopes


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
SCRIPTS = Path(__file__).resolve().parent
PRIMARY_SCRIPT = SCRIPTS / "P33_multidimensional_fire_activity_validation.py"
GFED_SCRIPT = ROOT / "code" / "03_external_validation" / "scripts" / "P16_gfed_allocation_cluster_sensitivity.py"
CLIMATE_SCRIPT = SCRIPTS / "FigS28_recurrent_outer_climate_panel.py"

METRIC = ROOT / "outputs" / "multidimensional_fire_activity_validation_pop1m"
OUT = ROOT / "outputs" / "multidimensional_downstream_integration_pop1m"
SOURCE = PKG / "05_source_data" / "Multidimensional_downstream_integration"
REPORT = PKG / "01_manuscript_text" / "175_multidimensional_downstream_results_v1.md"

WUI_EVENTS = (
    ROOT
    / "outputs"
    / "wui_near_edge_concordance_pop1m"
    / "near_edge_event_wui_classification.csv.gz"
)
CITY_COORDS = (
    PKG
    / "05_source_data"
    / "Fig2_v18_spatial_wui_boundary"
    / "fig2_city_spatial_results.csv"
)
MATCHED = (
    ROOT
    / "outputs"
    / "city_association_matched_controls_v3_pop1m"
    / "paired_city_control_summary.csv"
)
LANDCOVER_EFFECTS = (
    ROOT
    / "outputs"
    / "landcover_availability_normalization_pop1m"
    / "tables"
    / "pathway_area_normalized_fixed_effects.csv"
)
OLD_CLIMATE = (
    ROOT
    / "outputs"
    / "recurrent_outer_climate_panel_pop1m"
    / "recurrent_outer_fire_event_climate.csv.gz"
)
VIIRS_ANNUAL = (
    ROOT
    / "outputs"
    / "independent_viirs_validation_pop1m"
    / "viirs_city_zone_annual_analysis_panel.parquet"
)
GFED_MONTHLY = (
    ROOT
    / "outputs"
    / "gfed5_recurrent_carbon_accounting_pop1m"
    / "outer_zone_gfed5_monthly_2002_2022.parquet"
)

SEED = 20260723


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def ensure_dirs():
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)


def aggregate_trends(components: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    annual = (
        components.groupby("year", as_index=False)
        .agg(
            extent=("fire_size", "sum"),
            persistence=("cumulative_duration", "sum"),
            activity=("activity_units_5km_7d", "sum"),
        )
        .sort_values("year")
    )
    rows = []
    for metric in ["extent", "persistence", "activity"]:
        annual[f"{metric}_index"] = (
            annual[metric] / annual.loc[annual["year"].eq(2002), metric].iloc[0] * 100
        )
        slope, intercept, low, high = theilslopes(
            annual[metric], annual["year"], alpha=0.95
        )
        tau = kendalltau(annual["year"], annual[metric])
        rows.append(
            {
                "metric": metric,
                "sen_slope": slope,
                "sen_ci_low": low,
                "sen_ci_high": high,
                "kendall_tau": tau.statistic,
                "mk_p_value": tau.pvalue,
                "change_2002_2023_percent": (
                    annual.loc[annual["year"].eq(2023), metric].iloc[0]
                    / annual.loc[annual["year"].eq(2002), metric].iloc[0]
                    - 1
                )
                * 100,
            }
        )
    return annual, pd.DataFrame(rows)


def fire_extent_wui_concordance() -> pd.DataFrame:
    events = pd.read_csv(
        WUI_EVENTS,
        usecols=[
            "year",
            "fire_ID",
            "size",
            "city_id",
            "distance_to_core_m",
            "formal_wui",
        ],
    )
    events = events.drop_duplicates(["year", "fire_ID", "city_id"])
    events["formal_wui"] = events["formal_wui"].astype(bool)
    within10 = events[events["distance_to_core_m"].le(10_000)].copy()
    total_formal = within10.loc[within10["formal_wui"], "size"].sum()
    rows = []
    for label, distance in [
        ("0-2.4 km", 2_400),
        ("0-4.8 km", 4_800),
        ("0-10 km", 10_000),
    ]:
        subset = within10[within10["distance_to_core_m"].le(distance)]
        formal_size = subset.loc[subset["formal_wui"], "size"].sum()
        rows.append(
            {
                "scope": label,
                "formal_wui_fire_extent_captured": formal_size / total_formal,
                "scope_fire_extent_in_formal_wui": formal_size
                / subset["size"].sum(),
                "n_unique_fires": subset[["year", "fire_ID"]]
                .drop_duplicates()
                .shape[0],
            }
        )
    return pd.DataFrame(rows)


def recurrent_city_map(units: pd.DataFrame) -> pd.DataFrame:
    coords = pd.read_csv(CITY_COORDS)[
        ["city_id", "city_name", "country", "lon", "lat"]
    ].drop_duplicates("city_id")
    recurrent = units[units["recurrent_multi"]].copy()
    summary = (
        recurrent.groupby(["city_id"], as_index=False)
        .agg(
            recurrent_zones=("zone", "size"),
            cumulative_mfad=("cumulative_mfad", "sum"),
            maximum_recurrence_years=("years_multi", "max"),
        )
        .merge(coords, on="city_id", how="left", validate="one_to_one")
    )
    all_cities = coords.merge(summary, on=["city_id", "city_name", "country", "lon", "lat"], how="left")
    all_cities[["recurrent_zones", "cumulative_mfad", "maximum_recurrence_years"]] = (
        all_cities[
            ["recurrent_zones", "cumulative_mfad", "maximum_recurrence_years"]
        ].fillna(0)
    )
    return all_cities


def city_control_physical_effects() -> pd.DataFrame:
    matched = pd.read_csv(MATCHED)
    matched = matched[
        matched["analysis_subset"].eq("primary_common_support")
        & matched["metric"].isin(["n_fires_density", "fire_size_density"])
    ].copy()
    matched["label"] = matched["metric"].map(
        {
            "n_fires_density": "All landscapes: activity frequency",
            "fire_size_density": "All landscapes: fire extent",
        }
    )
    matched["percent_difference"] = (
        np.exp(matched["paired_mean_log_difference"]) - 1
    ) * 100
    matched["percent_ci_low"] = (
        np.exp(matched["log_bootstrap_ci_low"]) - 1
    ) * 100
    matched["percent_ci_high"] = (
        np.exp(matched["log_bootstrap_ci_high"]) - 1
    ) * 100
    matched = matched[
        ["label", "percent_difference", "percent_ci_low", "percent_ci_high", "n_pairs"]
    ]

    effects = pd.read_csv(LANDCOVER_EFFECTS)
    effects = effects[
        effects["area_scenario"].eq("nearest_snapshot")
        & effects["minimum_pathway_area_km2"].eq(25)
        & effects["pathway"].isin(["Cropland", "Open vegetation"])
        & effects["metric"].isin(["n_fires", "fire_size"])
    ].copy()
    effects["label"] = (
        effects["pathway"]
        + ": "
        + effects["metric"].map(
            {"n_fires": "activity frequency", "fire_size": "fire extent"}
        )
    )
    effects = effects[
        ["label", "percent_difference", "percent_ci_low", "percent_ci_high", "n_pairs"]
    ]
    return pd.concat([matched, effects], ignore_index=True)


def viirs_tables(classification: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    contracts = pd.read_csv(
        METRIC / "multidimensional_viirs_contracts.csv"
    )
    annual = pd.read_parquet(VIIRS_ANNUAL)
    drop = [column for column in ["early_recurrent", "early_years"] if column in annual]
    annual = annual.drop(columns=drop).merge(
        classification,
        on=["city_id", "zone"],
        how="left",
        validate="many_to_one",
    )
    annual["high_density"] = (
        annual["detections_high_annualized"] / annual["zone_area_km2"] * 1000
    )
    grouped = (
        annual.groupby(["year", "early_recurrent"], as_index=False)
        .agg(
            detections=("detections_high_annualized", "sum"),
            area_km2=("zone_area_km2", "sum"),
        )
    )
    grouped["density_per_1000_km2"] = (
        grouped["detections"] / grouped["area_km2"] * 1000
    )
    return contracts, grouped


def multidimensional_gfed_allocation(primary) -> tuple[pd.DataFrame, pd.DataFrame]:
    allocation = load_module("gfed_allocation", GFED_SCRIPT)
    early_units = pd.read_csv(METRIC / "multidimensional_gfed_units.csv")[
        ["city_id", "zone", "early_years", "early_recurrent"]
    ]
    base = primary.load_base()
    metadata = (
        base[
            [
                "city_id",
                "city_name",
                "country",
                "region",
                "zone",
                "pathway",
                "zone_area_km2",
            ]
        ]
        .drop_duplicates(["city_id", "zone"])
        .merge(early_units, on=["city_id", "zone"], validate="one_to_one")
    )
    metadata["early_mfad"] = np.nan
    weights = pd.read_parquet(
        ROOT
        / "outputs"
        / "gfed_allocation_cluster_sensitivity_pop1m"
        / "gfed_cell_zone_weights_with_centroid_flags.parquet"
    )
    carbon = pd.read_parquet(
        ROOT
        / "outputs"
        / "gfed_allocation_cluster_sensitivity_pop1m"
        / "gfed_cell_carbon_2013_2022.parquet"
    )
    summaries = []
    units = []
    for method, contract in allocation.allocation_contracts(weights).items():
        unit = allocation.unit_table(contract, carbon, metadata, method)
        boot, _ = allocation.cluster_uncertainty(unit, iterations=3000)
        row = allocation.metrics(unit)
        row.update(
            carbon_share_ci_low=boot["carbon_share"].quantile(0.025),
            carbon_share_ci_high=boot["carbon_share"].quantile(0.975),
            density_ratio_ci_low=boot["density_ratio"].quantile(0.025),
            density_ratio_ci_high=boot["density_ratio"].quantile(0.975),
        )
        summaries.append(row)
        units.append(unit)
    return pd.DataFrame(summaries), pd.concat(units, ignore_index=True)


def gfed_annual(classification: pd.DataFrame) -> pd.DataFrame:
    annual = (
        pd.read_parquet(GFED_MONTHLY)
        .query("2013 <= year <= 2022")
        .groupby(["year", "city_id", "zone"], as_index=False)
        .agg(carbon_gC=("carbon_gC", "sum"))
        .merge(
            classification[["city_id", "zone", "early_recurrent"]],
            on=["city_id", "zone"],
            validate="many_to_one",
        )
        .groupby(["year", "early_recurrent"], as_index=False)
        .agg(carbon_gC=("carbon_gC", "sum"))
    )
    return annual


def add_climate_to_new_events(primary, events: pd.DataFrame) -> pd.DataFrame:
    old = pd.read_csv(
        OLD_CLIMATE,
        usecols=[
            "year",
            "fire_ID",
            "city_id",
            "zone",
            "hot_anomaly_z",
            "dry_anomaly_z",
        ],
    ).drop_duplicates(["year", "fire_ID", "city_id", "zone"])
    events = events.copy()
    events["fire_ID"] = (
        events["year_fire_id"].astype(str).str.rsplit("_", n=1).str[-1].astype(int)
    )
    events = events.merge(
        old,
        on=["year", "fire_ID", "city_id", "zone"],
        how="left",
        validate="one_to_one",
    )
    missing = events["hot_anomaly_z"].isna()
    if missing.any():
        climate = load_module("climate_base", CLIMATE_SCRIPT)
        query = events.loc[missing, ["lat", "lon"]].copy()
        query["grid_lat"] = (query["lat"] * 4).round() / 4
        query["grid_lon"] = ((np.mod(query["lon"], 360) * 4).round() / 4) % 360
        query = query[["grid_lat", "grid_lon"]].drop_duplicates()
        lookup_seed = query.rename(columns={"grid_lat": "fire_lat", "grid_lon": "fire_lon"})
        lookup_seed["grid_lat"] = query["grid_lat"].to_numpy()
        lookup_seed["grid_lon"] = query["grid_lon"].to_numpy()
        lookup = climate.fast_climate_grid_lookup(lookup_seed)
        events.loc[missing, "grid_lat"] = (
            events.loc[missing, "lat"] * 4
        ).round() / 4
        events.loc[missing, "grid_lon"] = (
            (np.mod(events.loc[missing, "lon"], 360) * 4).round() / 4
        ) % 360
        missing_values = events.loc[missing].merge(
            lookup[
                [
                    "grid_lat",
                    "grid_lon",
                    "calendar_year",
                    "calendar_month",
                    "hot_anomaly_z",
                    "dry_anomaly_z",
                ]
            ],
            left_on=["grid_lat", "grid_lon", "year", "month"],
            right_on=[
                "grid_lat",
                "grid_lon",
                "calendar_year",
                "calendar_month",
            ],
            how="left",
            validate="many_to_one",
            suffixes=("", "_new"),
        )
        events.loc[missing, "hot_anomaly_z"] = missing_values[
            "hot_anomaly_z_new"
        ].to_numpy()
        events.loc[missing, "dry_anomaly_z"] = missing_values[
            "dry_anomaly_z_new"
        ].to_numpy()
    return events


def weighted_mean(group: pd.DataFrame, value: str, weight: str) -> float:
    valid = group[value].notna() & group[weight].gt(0)
    if not valid.any():
        return np.nan
    return float(
        np.average(group.loc[valid, value], weights=group.loc[valid, weight])
    )


def climate_panel(primary, units: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    recurrent = units.loc[units["recurrent_multi"], ["city_id", "zone", "pathway"]]
    events = primary.load_events().merge(
        recurrent, on=["city_id", "zone"], how="inner", suffixes=("", "_unit")
    )
    events["date"] = pd.to_datetime(events["start_date"])
    events["month"] = events["date"].dt.month
    events = add_climate_to_new_events(primary, events)

    activity = (
        events.groupby(
            [
                "year",
                "city_id",
                "zone",
                "pathway",
                "cell_x_5km",
                "cell_y_5km",
                "week_bin_7d",
            ],
            as_index=False,
        )
        .agg(
            hot_anomaly_z=("hot_anomaly_z", "mean"),
            dry_anomaly_z=("dry_anomaly_z", "mean"),
            fire_size=("size", "sum"),
        )
    )
    rows = []
    for keys, group in activity.groupby(
        ["year", "city_id", "zone", "pathway"], sort=True
    ):
        rows.append(
            {
                "year": keys[0],
                "city_id": keys[1],
                "zone": keys[2],
                "pathway": keys[3],
                "hot_activity_unit_mean": group["hot_anomaly_z"].mean(),
                "dry_activity_unit_mean": group["dry_anomaly_z"].mean(),
                "hot_fire_size_weighted": weighted_mean(
                    group, "hot_anomaly_z", "fire_size"
                ),
                "dry_fire_size_weighted": weighted_mean(
                    group, "dry_anomaly_z", "fire_size"
                ),
                "n_activity_units": len(group),
            }
        )
    climate = pd.DataFrame(rows)
    panel = pd.read_csv(METRIC / "multidimensional_full_annual_panel.csv.gz")
    panel = panel.merge(
        recurrent,
        on=["city_id", "zone"],
        how="inner",
        suffixes=("", "_recurrent"),
    )
    panel["pathway"] = panel["pathway_recurrent"]
    panel = panel.merge(
        climate,
        on=["year", "city_id", "zone", "pathway"],
        how="left",
        validate="one_to_one",
    )
    panel["unit_id"] = panel["city_id"].astype(str) + "__" + panel["zone"]
    panel["log1p_mfad"] = np.log1p(panel["mfad"])

    estimates = []
    for aggregation, prefix in [
        ("Activity-unit mean", "activity_unit_mean"),
        ("Fire-size weighted", "fire_size_weighted"),
    ]:
        hot = f"hot_{prefix}"
        dry = f"dry_{prefix}"
        panel[f"interaction_{prefix}"] = panel[hot] * panel[dry]
        predictors = [hot, dry, f"interaction_{prefix}"]
        for predictor in predictors:
            panel[f"std_{predictor}"] = (
                panel[predictor] - panel[predictor].mean()
            ) / panel[predictor].std(ddof=1)
        standardized = [f"std_{predictor}" for predictor in predictors]
        for sample in ["All", "Cropland-managed", "Open vegetation"]:
            frame = panel.copy()
            if sample != "All":
                frame = frame[frame["pathway"].eq(sample)]
            frame = frame.dropna(subset=["log1p_mfad"] + standardized)
            frame = frame.set_index(["unit_id", "year"]).sort_index()
            result = PanelOLS(
                frame["log1p_mfad"],
                frame[standardized],
                entity_effects=True,
                time_effects=True,
                drop_absorbed=True,
            ).fit(cov_type="clustered", cluster_entity=True)
            for predictor in result.params.index:
                estimates.append(
                    {
                        "sample": sample,
                        "aggregation": aggregation,
                        "predictor": predictor,
                        "coefficient": result.params[predictor],
                        "standard_error": result.std_errors[predictor],
                        "ci_low": result.params[predictor]
                        - 1.96 * result.std_errors[predictor],
                        "ci_high": result.params[predictor]
                        + 1.96 * result.std_errors[predictor],
                        "p_value": result.pvalues[predictor],
                        "n_observations": result.nobs,
                        "n_units": frame.index.get_level_values(
                            "unit_id"
                        ).nunique(),
                    }
                )
    return panel, pd.DataFrame(estimates)


def main():
    ensure_dirs()
    primary = load_module("primary_metric", PRIMARY_SCRIPT)
    components = pd.read_csv(
        METRIC / "multidimensional_component_annual_panel.csv.gz"
    )
    units = pd.read_csv(METRIC / "multidimensional_full_recurrence_units.csv")
    annual, trends = aggregate_trends(components)
    wui = fire_extent_wui_concordance()
    cities = recurrent_city_map(units)
    controls = city_control_physical_effects()

    viirs_classification = pd.read_csv(
        METRIC / "multidimensional_viirs_classification.csv"
    )
    viirs_contracts, viirs = viirs_tables(viirs_classification)
    gfed_summary, gfed_units = multidimensional_gfed_allocation(primary)
    gfed = gfed_annual(
        pd.read_csv(METRIC / "multidimensional_gfed_units.csv")
    )
    climate, climate_estimates = climate_panel(primary, units)

    tables = {
        "annual_fire_attributes.csv": annual,
        "annual_fire_attribute_trends.csv": trends,
        "fire_extent_wui_concordance.csv": wui,
        "recurrent_city_map.csv": cities,
        "city_control_physical_effects.csv": controls,
        "viirs_validation_contracts.csv": viirs_contracts,
        "viirs_annual_by_early_recurrence.csv": viirs,
        "gfed_allocation_sensitivity.csv": gfed_summary,
        "gfed_allocation_units.csv.gz": gfed_units,
        "gfed_annual_by_early_recurrence.csv": gfed,
        "mfad_climate_panel.csv.gz": climate,
        "mfad_climate_estimates.csv": climate_estimates,
    }
    for name, frame in tables.items():
        path = OUT / name
        source = SOURCE / name
        if name.endswith(".gz"):
            frame.to_csv(path, index=False, compression="gzip")
            if name != "mfad_climate_panel.csv.gz":
                frame.to_csv(source, index=False, compression="gzip")
        else:
            frame.to_csv(path, index=False)
            frame.to_csv(source, index=False)

    recurrent = units[units["recurrent_multi"]]
    pathway = (
        recurrent.groupby("pathway", as_index=False)
        .agg(
            recurrent_units=("city_id", "size"),
            cumulative_mfad=("cumulative_mfad", "sum"),
        )
    )
    pathway["mfad_share"] = (
        pathway["cumulative_mfad"] / pathway["cumulative_mfad"].sum()
    )
    pathway.to_csv(OUT / "recurrent_pathway_summary.csv", index=False)
    pathway.to_csv(SOURCE / "recurrent_pathway_summary.csv", index=False)

    report = [
        "# Downstream integration after the multidimensional metric redesign",
        "",
        "## Aggregate attributes",
        "",
    ]
    for row in trends.itertuples():
        report.append(
            f"- {row.metric}: 2002-2023 change {row.change_2002_2023_percent:.1f}%, "
            f"Sen slope {row.sen_slope:.3f} yr-1, MK p={row.mk_p_value:.4g}."
        )
    report.extend(
        [
            "",
            "## WUI and city-control context",
            "",
            f"- The 0-4.8 km band captured {wui.loc[wui.scope.eq('0-4.8 km'), 'formal_wui_fire_extent_captured'].iloc[0]:.1%} "
            f"of formal-WUI mapped fire extent within 10 km; "
            f"{wui.loc[wui.scope.eq('0-4.8 km'), 'scope_fire_extent_in_formal_wui'].iloc[0]:.1%} "
            "of its own mapped extent originated at formal-WUI ignition pixels.",
            "- Matched city-control effects are reported only for event frequency and mapped fire extent.",
            "",
            "## External validation",
            "",
        ]
    )
    primary_viirs = viirs_contracts.iloc[0]
    primary_gfed = gfed_summary[
        gfed_summary["allocation_method"].eq("fractional_with_overlap")
    ].iloc[0]
    report.extend(
        [
            f"- Later VIIRS density ratio: {primary_viirs.density_ratio:.3f} "
            f"(95% CI {primary_viirs.ci_low:.3f}-{primary_viirs.ci_high:.3f}).",
            f"- Later GFED carbon share: {primary_gfed.early_recurrent_late_carbon_share:.1%}; "
            f"density ratio {primary_gfed.late_carbon_density_ratio:.3f} "
            f"(95% CI {primary_gfed.density_ratio_ci_low:.3f}-{primary_gfed.density_ratio_ci_high:.3f}).",
            "",
            "## Interpretation",
            "",
            "REPI and ARLE are no longer used as primary outcomes. Physical fire extent, "
            "independent active-fire detections, GFED carbon and MFAD-based concordance "
            "are reported under separate measurement boundaries.",
        ]
    )
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
