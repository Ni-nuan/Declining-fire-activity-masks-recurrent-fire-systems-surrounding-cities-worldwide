from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[3]
EVENTS = (
    ROOT
    / "outputs"
    / "terrain_slope_fire_pop1m"
    / "fire_city_band_slope_matches.csv.gz"
)
BASE_PANEL = (
    ROOT
    / "outputs"
    / "full_sample_reference_redesign_pop1m"
    / "full_sample_annual_panel_active_fire_median.csv.gz"
)
VIIRS = (
    ROOT
    / "outputs"
    / "independent_viirs_validation_pop1m"
    / "viirs_city_zone_annual_analysis_panel.parquet"
)
GFED = (
    ROOT
    / "outputs"
    / "gfed5_recurrent_carbon_accounting_pop1m"
    / "outer_zone_gfed5_monthly_2002_2022.parquet"
)
OUT = ROOT / "outputs" / "multidimensional_fire_activity_validation_pop1m"
SOURCE = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "Multidimensional_fire_activity_validation"
)
REPORT = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "01_manuscript_text"
    / "170_multidimensional_fire_activity_metric_results_v1.md"
)

OUTER_ZONES = ["periurban_4p8_25km", "extended_25_50km"]
MIN_REFERENCE_UNITS = 10
N_PERM = 999
N_BOOT = 3000
SEED = 20260723


def pathway(landcover):
    if landcover == "Croplands":
        return "Cropland-managed"
    if landcover in {
        "Savannas",
        "Grasslands",
        "Woody savannas",
        "Open shrublands",
        "Closed shrublands",
        "Shrublands",
    }:
        return "Open vegetation"
    if "forest" in str(landcover).lower():
        return "Forest"
    return "Other"


def load_events():
    use = [
        "year",
        "year_fire_id",
        "size",
        "duration",
        "speed",
        "start_date",
        "landcover",
        "city_id",
        "city_name",
        "country",
        "band",
        "lon",
        "lat",
    ]
    events = pd.read_csv(EVENTS, usecols=use)
    events["zone"] = events["band"].map(
        {
            "periurban_4p8_10km": "periurban_4p8_25km",
            "periurban_10_25km": "periurban_4p8_25km",
            "extended_25_50km": "extended_25_50km",
        }
    )
    events = events[events["zone"].isin(OUTER_ZONES)].copy()
    events = events.drop_duplicates(["city_id", "zone", "year", "year_fire_id"])
    for column in ["size", "duration", "speed", "lon", "lat"]:
        events[column] = pd.to_numeric(events[column], errors="coerce")
    if events[["size", "duration", "speed", "lon", "lat"]].isna().any().any():
        raise ValueError("Missing GFA component values after numeric conversion")
    events["start_date"] = pd.to_datetime(events["start_date"], errors="coerce")
    if events["start_date"].isna().any():
        raise ValueError("Missing GFA start dates")
    events["event_pathway"] = events["landcover"].map(pathway)

    transformer = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
    x, y = transformer.transform(events["lon"].to_numpy(), events["lat"].to_numpy())
    events["cell_x_5km"] = np.floor(np.asarray(x) / 5000).astype(np.int64)
    events["cell_y_5km"] = np.floor(np.asarray(y) / 5000).astype(np.int64)
    events["cell_x_10km"] = np.floor(np.asarray(x) / 10000).astype(np.int64)
    events["cell_y_10km"] = np.floor(np.asarray(y) / 10000).astype(np.int64)
    origin = pd.Timestamp("2000-01-01")
    events["week_bin_7d"] = ((events["start_date"] - origin).dt.days // 7).astype(int)
    events["week_bin_14d"] = ((events["start_date"] - origin).dt.days // 14).astype(int)
    return events


def load_base():
    base = pd.read_csv(BASE_PANEL)
    base = base[base["zone"].isin(OUTER_ZONES)].copy()
    keep = [
        "year",
        "city_id",
        "city_name",
        "country",
        "zone",
        "zone_area_km2",
        "region",
        "pathway",
        "above_reference",
        "arle",
    ]
    base = base[keep]
    if len(base) != 1048 * 22:
        raise ValueError(f"Unexpected base outer panel length: {len(base)}")
    return base


def aggregate_components(events, base):
    grouped = (
        events.groupby(["year", "city_id", "zone"], as_index=False)
        .agg(
            fire_size=("size", "sum"),
            cumulative_duration=("duration", "sum"),
            median_duration=("duration", "median"),
            raw_event_count=("year_fire_id", "nunique"),
            median_speed=("speed", "median"),
        )
    )
    speed = events.copy()
    speed["speed_size_product"] = speed["speed"] * speed["size"].clip(lower=0)
    speed_annual = (
        speed.groupby(["year", "city_id", "zone"], as_index=False)
        .agg(
            speed_size_product=("speed_size_product", "sum"),
            speed_size_denominator=("size", "sum"),
        )
    )
    speed_annual["size_weighted_speed"] = (
        speed_annual["speed_size_product"] / speed_annual["speed_size_denominator"]
    )
    activity = (
        events[
            ["year", "city_id", "zone", "cell_x_5km", "cell_y_5km", "week_bin_7d"]
        ]
        .drop_duplicates()
        .groupby(["year", "city_id", "zone"], as_index=False)
        .size()
        .rename(columns={"size": "activity_units_5km_7d"})
    )
    activity_coarse = (
        events[
            ["year", "city_id", "zone", "cell_x_10km", "cell_y_10km", "week_bin_14d"]
        ]
        .drop_duplicates()
        .groupby(["year", "city_id", "zone"], as_index=False)
        .size()
        .rename(columns={"size": "activity_units_10km_14d"})
    )
    grouped = grouped.merge(
        speed_annual[["year", "city_id", "zone", "size_weighted_speed"]],
        on=["year", "city_id", "zone"],
        how="left",
        validate="one_to_one",
    ).merge(
        activity,
        on=["year", "city_id", "zone"],
        how="left",
        validate="one_to_one",
    ).merge(
        activity_coarse,
        on=["year", "city_id", "zone"],
        how="left",
        validate="one_to_one",
    )
    panel = base.merge(
        grouped,
        on=["year", "city_id", "zone"],
        how="left",
        validate="one_to_one",
    )
    zero_columns = [
        "fire_size",
        "cumulative_duration",
        "median_duration",
        "raw_event_count",
        "activity_units_5km_7d",
        "activity_units_10km_14d",
    ]
    panel[zero_columns] = panel[zero_columns].fillna(0)
    for source, target in [
        ("fire_size", "extent_density"),
        ("cumulative_duration", "persistence_density"),
        ("activity_units_5km_7d", "activity_density"),
        ("activity_units_10km_14d", "activity_density_10km_14d"),
        ("raw_event_count", "raw_event_density"),
    ]:
        panel[target] = panel[source] / panel["zone_area_km2"] * 1000
    return panel


def period_pathways(events, base, years):
    contributions = (
        events[events["year"].isin(years)]
        .groupby(["city_id", "zone", "event_pathway"], as_index=False)
        .agg(contribution=("size", "sum"))
        .sort_values(
            ["city_id", "zone", "contribution", "event_pathway"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates(["city_id", "zone"])
        [["city_id", "zone", "event_pathway"]]
        .rename(columns={"event_pathway": "period_pathway"})
    )
    fallback = (
        base[["city_id", "zone", "pathway"]]
        .drop_duplicates()
        .rename(columns={"pathway": "fallback_pathway"})
    )
    output = fallback.merge(
        contributions, on=["city_id", "zone"], how="left", validate="one_to_one"
    )
    output["period_pathway"] = output["period_pathway"].fillna(
        output["fallback_pathway"]
    )
    return output[["city_id", "zone", "period_pathway"]]


def loo_reference(panel, metric, group_columns):
    reference = pd.Series(np.nan, index=panel.index, dtype=float)
    counts = pd.Series(0, index=panel.index, dtype=int)
    for _, group in panel.groupby(group_columns, sort=False, dropna=False):
        values = group[metric].to_numpy(dtype=float)
        active = group["extent_density"].to_numpy(dtype=float) > 0
        indices = group.index.to_numpy()
        for position, index in enumerate(indices):
            mask = active.copy()
            mask[position] = False
            pool = values[mask]
            if len(pool) >= MIN_REFERENCE_UNITS:
                reference.at[index] = float(np.median(pool))
                counts.at[index] = len(pool)
    return reference, counts


def add_multidimensional_references(panel, events, years, label):
    data = panel[panel["year"].isin(years)].copy().reset_index(drop=True)
    period = period_pathways(events, panel, years)
    data = data.drop(columns=["pathway"]).merge(
        period, on=["city_id", "zone"], how="left", validate="many_to_one"
    )
    data = data.rename(columns={"period_pathway": "pathway"})
    hierarchy = [
        (["year", "region", "zone", "pathway"], "region_zone_pathway"),
        (["year", "region", "zone"], "region_zone"),
        (["year", "zone", "pathway"], "global_zone_pathway"),
        (["year", "zone"], "global_zone"),
    ]
    metrics = ["extent_density", "persistence_density", "activity_density"]
    for metric in metrics:
        reference = pd.Series(np.nan, index=data.index, dtype=float)
        n_reference = pd.Series(0, index=data.index, dtype=int)
        scope = pd.Series("", index=data.index, dtype=object)
        for columns, scope_name in hierarchy:
            candidate, counts = loo_reference(data, metric, columns)
            fill = reference.isna() & candidate.notna()
            reference.loc[fill] = candidate.loc[fill]
            n_reference.loc[fill] = counts.loc[fill]
            scope.loc[fill] = scope_name
        if reference.isna().any():
            raise ValueError(f"Unresolved {metric} references: {reference.isna().sum()}")
        short = metric.replace("_density", "")
        data[f"{short}_reference"] = reference
        data[f"{short}_reference_n"] = n_reference
        data[f"{short}_reference_scope"] = scope
        data[f"{short}_flag"] = data[metric] > reference
        ratio = np.divide(
            data[metric],
            reference,
            out=np.zeros(len(data), dtype=float),
            where=(data[metric] > 0) & (reference > 0),
        )
        deviation = np.zeros(len(data), dtype=float)
        positive = ratio > 1
        deviation[positive] = np.log(ratio[positive])
        data[f"{short}_deviation"] = deviation
    flag_columns = ["extent_flag", "persistence_flag", "activity_flag"]
    deviation_columns = [
        "extent_deviation",
        "persistence_deviation",
        "activity_deviation",
    ]
    data["dimension_count"] = data[flag_columns].sum(axis=1)
    data["multi_exceed"] = data["dimension_count"] >= 2
    data["mfad_unconditional"] = data[deviation_columns].mean(axis=1)
    data["mfad"] = data["mfad_unconditional"] * data["multi_exceed"].astype(int)
    data["classification_period"] = label
    return data


def recurrence_units(panel, threshold):
    units = (
        panel.groupby(
            ["city_id", "city_name", "country", "region", "zone", "pathway"],
            as_index=False,
        )
        .agg(
            years_multi=("multi_exceed", "sum"),
            cumulative_mfad=("mfad", "sum"),
            extent_years=("extent_flag", "sum"),
            persistence_years=("persistence_flag", "sum"),
            activity_years=("activity_flag", "sum"),
        )
    )
    units["recurrent_multi"] = units["years_multi"] >= threshold
    return units


def matched_null(panel, units):
    unit_key = units[["city_id", "zone"]].copy()
    unit_key["uid"] = np.arange(len(unit_key))
    data = panel.merge(unit_key, on=["city_id", "zone"], how="left")
    groups = [
        group.index.to_numpy()
        for _, group in data.groupby(
            ["year", "region", "pathway", "zone"], sort=False
        )
    ]
    uid = data["uid"].to_numpy()
    flag = data["multi_exceed"].to_numpy(dtype=int)
    mfad = data["mfad"].to_numpy(dtype=float)
    observed_recurrent = units["recurrent_multi"].to_numpy()
    observed_count = int(observed_recurrent.sum())
    observed_share = (
        units.loc[observed_recurrent, "cumulative_mfad"].sum()
        / units["cumulative_mfad"].sum()
    )
    rng = np.random.default_rng(SEED)
    rows = []
    for permutation in range(N_PERM):
        simulated_flag = flag.copy()
        simulated_mfad = mfad.copy()
        for indices in groups:
            order = rng.permutation(len(indices))
            simulated_flag[indices] = flag[indices][order]
            simulated_mfad[indices] = mfad[indices][order]
        years = np.bincount(uid, weights=simulated_flag, minlength=len(units))
        cumulative = np.bincount(uid, weights=simulated_mfad, minlength=len(units))
        recurrent = years >= 11
        rows.append(
            {
                "permutation": permutation,
                "recurrent_units": int(recurrent.sum()),
                "recurrent_mfad_share": cumulative[recurrent].sum()
                / cumulative.sum(),
            }
        )
    null = pd.DataFrame(rows)
    summary = pd.DataFrame(
        [
            {
                "observed_recurrent_units": observed_count,
                "observed_recurrent_mfad_share": observed_share,
                "null_units_mean": null["recurrent_units"].mean(),
                "null_units_q975": null["recurrent_units"].quantile(0.975),
                "p_units_upper": (
                    1 + (null["recurrent_units"] >= observed_count).sum()
                )
                / (N_PERM + 1),
                "null_share_mean": null["recurrent_mfad_share"].mean(),
                "null_share_q975": null["recurrent_mfad_share"].quantile(0.975),
                "p_share_upper": (
                    1
                    + (
                        null["recurrent_mfad_share"] >= observed_share
                    ).sum()
                )
                / (N_PERM + 1),
            }
        ]
    )
    return null, summary


def auc_bootstrap(units, draws=N_BOOT):
    rng = np.random.default_rng(SEED + 1)
    cities = units["city_id"].drop_duplicates().to_numpy()
    groups = {
        city_id: group.index.to_numpy()
        for city_id, group in units.groupby("city_id")
    }
    values = []
    for _ in range(draws):
        sample = rng.choice(cities, size=len(cities), replace=True)
        indices = np.concatenate([groups[city] for city in sample])
        y = units.loc[indices, "late_recurrent"].astype(int).to_numpy()
        score = units.loc[indices, "early_years"].to_numpy()
        if np.unique(y).size == 2:
            values.append(roc_auc_score(y, score))
    return np.asarray(values)


def temporal_validation(early_panel, late_panel):
    early = recurrence_units(early_panel, 6).rename(
        columns={
            "years_multi": "early_years",
            "cumulative_mfad": "early_mfad",
            "recurrent_multi": "early_recurrent",
            "pathway": "early_pathway",
        }
    )
    late = recurrence_units(late_panel, 6)[
        ["city_id", "zone", "years_multi", "cumulative_mfad", "recurrent_multi"]
    ].rename(
        columns={
            "years_multi": "late_years",
            "cumulative_mfad": "late_mfad",
            "recurrent_multi": "late_recurrent",
        }
    )
    units = early.merge(late, on=["city_id", "zone"], validate="one_to_one")
    auc = roc_auc_score(units["late_recurrent"], units["early_years"])
    rho = spearmanr(units["early_years"], units["late_years"]).statistic
    rate_recurrent = units.loc[units["early_recurrent"], "late_years"].sum() / (
        units["early_recurrent"].sum() * 11
    )
    rate_other = units.loc[~units["early_recurrent"], "late_years"].sum() / (
        (~units["early_recurrent"]).sum() * 11
    )
    bootstrap = auc_bootstrap(units)
    region_rows = []
    for region in sorted(units["region"].unique()):
        sample = units[~units["region"].eq(region)]
        region_rows.append(
            {
                "left_out_region": region,
                "auc": roc_auc_score(
                    sample["late_recurrent"], sample["early_years"]
                ),
                "n_units": len(sample),
            }
        )
    summary = pd.DataFrame(
        [
            {
                "n_units": len(units),
                "early_late_spearman": rho,
                "auc": auc,
                "auc_ci_low": np.quantile(bootstrap, 0.025),
                "auc_ci_high": np.quantile(bootstrap, 0.975),
                "late_occurrence_rate_early_recurrent": rate_recurrent,
                "late_occurrence_rate_other": rate_other,
                "late_occurrence_rate_ratio": rate_recurrent / rate_other,
                "late_mfad_share_early_recurrent": units.loc[
                    units["early_recurrent"], "late_mfad"
                ].sum()
                / units["late_mfad"].sum(),
            }
        ]
    )
    return units, summary, pd.DataFrame(region_rows)


def density_ratio(unit, metric):
    group = unit.groupby("early_recurrent").agg(
        total=(metric, "sum"), area=("zone_area_km2", "sum")
    )
    if set(group.index) != {False, True}:
        return np.nan
    return float(
        (group.loc[True, "total"] / group.loc[True, "area"])
        / (group.loc[False, "total"] / group.loc[False, "area"])
    )


def density_ratio_bootstrap(unit, metric, draws=N_BOOT):
    rng = np.random.default_rng(SEED + 2)
    grouped = (
        unit.groupby(["city_id", "early_recurrent"], as_index=False)
        .agg(total=(metric, "sum"), area=("zone_area_km2", "sum"))
    )
    cities = grouped["city_id"].drop_duplicates().to_numpy()
    totals = (
        grouped.pivot(index="city_id", columns="early_recurrent", values="total")
        .reindex(index=cities, columns=[False, True], fill_value=0)
        .fillna(0)
        .to_numpy()
    )
    areas = (
        grouped.pivot(index="city_id", columns="early_recurrent", values="area")
        .reindex(index=cities, columns=[False, True], fill_value=0)
        .fillna(0)
        .to_numpy()
    )
    frequencies = rng.multinomial(
        len(cities), np.full(len(cities), 1 / len(cities)), size=draws
    )
    sampled_total = frequencies @ totals
    sampled_area = frequencies @ areas
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (sampled_total[:, 1] / sampled_area[:, 1]) / (
            sampled_total[:, 0] / sampled_area[:, 0]
        )
    return result[np.isfinite(result)]


def viirs_validation(early10_units):
    classification = early10_units[
        ["city_id", "zone", "years_multi", "recurrent_multi"]
    ].rename(
        columns={
            "years_multi": "early_years",
            "recurrent_multi": "early_recurrent",
        }
    )
    annual = pd.read_parquet(VIIRS)
    drop = [
        column
        for column in [
            "early_years_above",
            "early_cumulative_arle",
            "early_cumulative_repi",
            "early_recurrent",
            "pathway",
        ]
        if column in annual.columns
    ]
    annual = annual.drop(columns=drop).merge(
        classification, on=["city_id", "zone"], how="left", validate="many_to_one"
    )
    contracts = [
        ("High confidence, 2012-2023", "detections_high_annualized", 2012),
        ("High confidence, 2013-2023", "detections_high", 2013),
        (
            "Nominal + high, 2012-2023",
            "detections_nominal_high_annualized",
            2012,
        ),
        ("High confidence, night", "detections_high_night_annualized", 2012),
        ("High-confidence FRP", "frp_high_mw_annualized", 2012),
    ]
    rows = []
    for label, metric, start in contracts:
        unit = (
            annual[annual["year"].between(start, 2023)]
            .groupby(
                [
                    "city_id",
                    "zone",
                    "region",
                    "early_recurrent",
                    "early_years",
                    "zone_area_km2",
                ],
                as_index=False,
            )[metric]
            .sum()
        )
        bootstrap = density_ratio_bootstrap(unit, metric)
        rows.append(
            {
                "contract": label,
                "metric": metric,
                "density_ratio": density_ratio(unit, metric),
                "ci_low": np.quantile(bootstrap, 0.025),
                "ci_high": np.quantile(bootstrap, 0.975),
                "n_early_recurrent": int(classification["early_recurrent"].sum()),
            }
        )
    complete = annual[annual["year"].between(2013, 2023)]
    stability = []
    for region in sorted(complete["region"].unique()):
        unit = (
            complete[~complete["region"].eq(region)]
            .groupby(
                [
                    "city_id",
                    "zone",
                    "early_recurrent",
                    "zone_area_km2",
                ],
                as_index=False,
            )
            .agg(detections_high=("detections_high", "sum"))
        )
        stability.append(
            {
                "left_out_region": region,
                "density_ratio": density_ratio(unit, "detections_high"),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(stability), classification


def gfed_validation(early11_units, base):
    classification = early11_units[
        ["city_id", "zone", "years_multi", "recurrent_multi"]
    ].rename(
        columns={
            "years_multi": "early_years",
            "recurrent_multi": "early_recurrent",
        }
    )
    area = base[
        ["city_id", "zone", "zone_area_km2", "region"]
    ].drop_duplicates()
    carbon = (
        pd.read_parquet(GFED)
        .query("2013 <= year <= 2022")
        .groupby(["city_id", "zone"], as_index=False)
        .agg(carbon_gC=("carbon_gC", "sum"))
        .merge(area, on=["city_id", "zone"], how="left", validate="one_to_one")
        .merge(
            classification,
            on=["city_id", "zone"],
            how="left",
            validate="one_to_one",
        )
    )
    recurrent = carbon["early_recurrent"]
    area_share = (
        carbon.loc[recurrent, "zone_area_km2"].sum()
        / carbon["zone_area_km2"].sum()
    )
    carbon_share = (
        carbon.loc[recurrent, "carbon_gC"].sum() / carbon["carbon_gC"].sum()
    )
    ratio = density_ratio(carbon, "carbon_gC")
    bootstrap = density_ratio_bootstrap(carbon, "carbon_gC")
    summary = pd.DataFrame(
        [
            {
                "n_early_recurrent": int(recurrent.sum()),
                "area_share": area_share,
                "carbon_share": carbon_share,
                "carbon_density_ratio": ratio,
                "ci_low": np.quantile(bootstrap, 0.025),
                "ci_high": np.quantile(bootstrap, 0.975),
            }
        ]
    )
    stability = []
    for region in sorted(carbon["region"].unique()):
        sample = carbon[~carbon["region"].eq(region)]
        stability.append(
            {
                "left_out_region": region,
                "carbon_share": sample.loc[
                    sample["early_recurrent"], "carbon_gC"
                ].sum()
                / sample["carbon_gC"].sum(),
                "density_ratio": density_ratio(sample, "carbon_gC"),
            }
        )
    return summary, pd.DataFrame(stability), carbon


def comparison_with_repi(full_units, full_panel, base):
    old = (
        base.groupby(["city_id", "zone"], as_index=False)
        .agg(old_years=("above_reference", "sum"), old_arle=("arle", "sum"))
    )
    old["old_recurrent"] = old["old_years"] >= 11
    comparison = full_units.merge(old, on=["city_id", "zone"], validate="one_to_one")
    new_set = set(
        map(
            tuple,
            comparison.loc[
                comparison["recurrent_multi"], ["city_id", "zone"]
            ].to_numpy(),
        )
    )
    old_set = set(
        map(
            tuple,
            comparison.loc[
                comparison["old_recurrent"], ["city_id", "zone"]
            ].to_numpy(),
        )
    )
    jaccard = len(new_set & old_set) / len(new_set | old_set)
    summary = pd.DataFrame(
        [
            {
                "new_recurrent_units": len(new_set),
                "old_recurrent_units": len(old_set),
                "intersection_units": len(new_set & old_set),
                "membership_jaccard": jaccard,
                "old_recurrent_captured_by_new": len(new_set & old_set)
                / len(old_set),
                "new_recurrent_captured_by_old": len(new_set & old_set)
                / len(new_set),
                "new_recurrent_share_of_old_arle": comparison.loc[
                    comparison["recurrent_multi"], "old_arle"
                ].sum()
                / comparison["old_arle"].sum(),
                "old_recurrent_share_of_new_mfad": comparison.loc[
                    comparison["old_recurrent"], "cumulative_mfad"
                ].sum()
                / comparison["cumulative_mfad"].sum(),
            }
        ]
    )
    return comparison, summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    events = load_events()
    base = load_base()
    components = aggregate_components(events, base)

    full = add_multidimensional_references(
        components, events, list(range(2002, 2024)), "2002-2023"
    )
    early11 = add_multidimensional_references(
        components, events, list(range(2002, 2013)), "2002-2012"
    )
    late11 = add_multidimensional_references(
        components, events, list(range(2013, 2024)), "2013-2023"
    )
    early10 = add_multidimensional_references(
        components, events, list(range(2002, 2012)), "2002-2011"
    )

    full_units = recurrence_units(full, 11)
    early11_units = recurrence_units(early11, 6)
    early10_units = recurrence_units(early10, 5)
    null, null_summary = matched_null(full, full_units)
    temporal_units, temporal_summary, temporal_regions = temporal_validation(
        early11, late11
    )
    viirs, viirs_regions, viirs_classification = viirs_validation(early10_units)
    gfed, gfed_regions, gfed_units = gfed_validation(early11_units, base)
    comparison, comparison_summary = comparison_with_repi(
        full_units, full, base
    )

    outputs = {
        "multidimensional_component_annual_panel.csv.gz": components,
        "multidimensional_full_annual_panel.csv.gz": full,
        "multidimensional_full_recurrence_units.csv": full_units,
        "multidimensional_matched_null.csv.gz": null,
        "multidimensional_matched_null_summary.csv": null_summary,
        "multidimensional_temporal_validation_units.csv": temporal_units,
        "multidimensional_temporal_validation_summary.csv": temporal_summary,
        "multidimensional_temporal_leave_region_out.csv": temporal_regions,
        "multidimensional_viirs_contracts.csv": viirs,
        "multidimensional_viirs_leave_region_out.csv": viirs_regions,
        "multidimensional_viirs_classification.csv": viirs_classification,
        "multidimensional_gfed_summary.csv": gfed,
        "multidimensional_gfed_leave_region_out.csv": gfed_regions,
        "multidimensional_gfed_units.csv": gfed_units,
        "multidimensional_vs_repi_units.csv": comparison,
        "multidimensional_vs_repi_summary.csv": comparison_summary,
    }
    for filename, frame in outputs.items():
        path = OUT / filename
        if filename.endswith(".gz"):
            frame.to_csv(path, index=False, compression="gzip")
        else:
            frame.to_csv(path, index=False)
        if not filename.endswith(".gz") or "summary" in filename or "contracts" in filename:
            target = SOURCE / filename
            if filename.endswith(".gz"):
                frame.to_csv(target, index=False, compression="gzip")
            else:
                frame.to_csv(target, index=False)

    n = null_summary.iloc[0]
    t = temporal_summary.iloc[0]
    v = viirs.iloc[0]
    g = gfed.iloc[0]
    c = comparison_summary.iloc[0]
    admitted = (
        n["p_units_upper"] <= 0.025
        and n["p_share_upper"] <= 0.025
        and t["auc"] > 0.75
        and temporal_regions["auc"].min() > 0.70
        and v["ci_low"] > 1
        and g["ci_low"] > 1
    )
    pathway_summary = (
        full_units[full_units["recurrent_multi"]]
        .groupby("pathway", as_index=False)
        .agg(
            recurrent_units=("city_id", "size"),
            cumulative_mfad=("cumulative_mfad", "sum"),
        )
    )
    pathway_summary["mfad_share"] = (
        pathway_summary["cumulative_mfad"]
        / pathway_summary["cumulative_mfad"].sum()
    )
    pathway_summary.to_csv(
        SOURCE / "multidimensional_recurrent_pathway_summary.csv", index=False
    )

    report = f"""# Multidimensional fire-activity metric validation

## Frozen primary definition

Annual fire activity was represented by three separately referenced dimensions: fire-size density (extent), cumulative-duration density (persistence), and unique 5 km x 7-day activity-unit density (frequency after deterministic coarsening). An annual multidimensional exceedance required at least two of the three dimensions to exceed their own leave-one-out same-type annual medians. A recurrent system required exceedance in at least 11 of 22 years. The dimensionless multidimensional fire-activity deviation (MFAD) is the equal-weight mean of positive log observed/reference ratios after the two-of-three flag; it is used for ranking, not as emissions or damage.

## Full-period recurrence and matched null

- Recurrent multidimensional units: {int(n.observed_recurrent_units)} of 1,048.
- Recurrent-unit cumulative MFAD share: {n.observed_recurrent_mfad_share:.1%}.
- Matched-null recurrent units: mean {n.null_units_mean:.1f}, 97.5th percentile {n.null_units_q975:.1f}, upper-tail p={n.p_units_upper:.4f}.
- Matched-null recurrent MFAD share: mean {n.null_share_mean:.1%}, 97.5th percentile {n.null_share_q975:.1%}, upper-tail p={n.p_share_upper:.4f}.

## Temporal portability

- Early-versus-later years Spearman rho: {t.early_late_spearman:.3f}.
- AUC: {t.auc:.3f} (whole-city bootstrap 95% CI {t.auc_ci_low:.3f}-{t.auc_ci_high:.3f}).
- Leave-one-region-out AUC range: {temporal_regions.auc.min():.3f}-{temporal_regions.auc.max():.3f}.
- Later annual occurrence-rate ratio for early recurrent versus other units: {t.late_occurrence_rate_ratio:.2f}.
- Share of later MFAD carried by early-recurrent units: {t.late_mfad_share_early_recurrent:.1%}.

## Independent VIIRS validation

- Early 2002-2011 recurrent units: {int(v.n_early_recurrent)}.
- Later 2012-2023 high-confidence VIIRS density ratio: {v.density_ratio:.3f} (whole-city bootstrap 95% CI {v.ci_low:.3f}-{v.ci_high:.3f}).
- Leave-one-region-out VIIRS ratio range: {viirs_regions.density_ratio.min():.3f}-{viirs_regions.density_ratio.max():.3f}.

## Later GFED carbon consequence

- Early 2002-2012 recurrent units: {int(g.n_early_recurrent)}.
- Area share: {g.area_share:.1%}.
- 2013-2022 GFED carbon share: {g.carbon_share:.1%}.
- Carbon-density ratio: {g.carbon_density_ratio:.3f} (whole-city bootstrap 95% CI {g.ci_low:.3f}-{g.ci_high:.3f}).
- Leave-one-region-out carbon-share range: {gfed_regions.carbon_share.min():.1%}-{gfed_regions.carbon_share.max():.1%}.

## Comparison with REPI recurrence

- New recurrent units: {int(c.new_recurrent_units)}; REPI recurrent units: {int(c.old_recurrent_units)}.
- Intersection: {int(c.intersection_units)}; membership Jaccard: {c.membership_jaccard:.3f}.
- Share of REPI recurrent units captured by the new definition: {c.old_recurrent_captured_by_new:.1%}.
- Share of new units captured by REPI recurrence: {c.new_recurrent_captured_by_old:.1%}.
- New recurrent units carry {c.new_recurrent_share_of_old_arle:.1%} of old cumulative ARLE.
- Old recurrent units carry {c.old_recurrent_share_of_new_mfad:.1%} of new cumulative MFAD.

## Admission decision

**{'PASS' if admitted else 'FAIL'}** under the frozen replacement criteria. A pass supports replacing REPI recurrence with the multidimensional annual classification as the primary discovery object and retaining land-cover-weighted extent as a sensitivity. It does not convert MFAD into emissions, damage, exposure or policy-caused excess.
"""
    REPORT.write_text(report, encoding="utf-8")
    (SOURCE / "multidimensional_metric_validation_report.md").write_text(
        report, encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
