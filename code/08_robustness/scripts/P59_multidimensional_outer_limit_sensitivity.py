from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[3]
PRIMARY_SCRIPT = (
    ROOT
    / "code"
    / "02_core_identification"
    / "scripts"
    / "P33_multidimensional_fire_activity_validation.py"
)
BOUNDARY_SCRIPT = Path(__file__).with_name("P21_outer_boundary_sensitivity.py")
PRIMARY_EVENTS = (
    ROOT
    / "outputs"
    / "terrain_slope_fire_pop1m"
    / "fire_city_band_slope_matches.csv.gz"
)
DISTANCES = (
    ROOT
    / "outputs"
    / "robustness_unique_assignment_pop1m_annual"
    / "fire_city_band_matches_pop1m.csv.gz"
)
DISTANT_EVENTS = (
    ROOT
    / "outputs"
    / "city_proximity_distance_control_pop1m"
    / "distant_50_100km_multi_matches.csv.gz"
)
IGNITIONS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_ignitions"
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "05_analysis_results"
    / "03_outer_limits"
)
SOURCE = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "PNAS_identification_robustness"
    / "03_outer_limits"
)
CACHE = OUT / "distant_gfa_activity_keys.parquet"

LIMITS_KM = [30, 40, 50, 60, 75]
YEARS = list(range(2002, 2024))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def add_activity_keys(frame: pd.DataFrame) -> pd.DataFrame:
    transformer = Transformer.from_crs(
        "EPSG:4326", "ESRI:54009", always_xy=True
    )
    x, y = transformer.transform(
        frame["lon"].to_numpy(), frame["lat"].to_numpy()
    )
    frame["cell_x_5km"] = np.floor(np.asarray(x) / 5000).astype(np.int64)
    frame["cell_y_5km"] = np.floor(np.asarray(y) / 5000).astype(np.int64)
    start = pd.to_datetime(frame["start_date"], errors="raise")
    frame["week_bin_7d"] = (
        (start - pd.Timestamp("2000-01-01")).dt.days // 7
    ).astype(int)
    return frame


def distant_activity_keys(distant: pd.DataFrame) -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    frames = []
    for year, subset in distant.groupby("year", sort=True):
        raw = pyogrio.read_dataframe(
            IGNITIONS / f"GFA_v20240409_ignitions_{int(year)}.shp",
            columns=["fire_ID", "lat", "lon", "start_date"],
            read_geometry=False,
        )
        raw = raw[raw["fire_ID"].isin(subset["fire_ID"].unique())].copy()
        raw = raw.drop_duplicates("fire_ID")
        raw["year"] = int(year)
        frames.append(raw)
    keys = add_activity_keys(pd.concat(frames, ignore_index=True))
    keys = keys[
        ["year", "fire_ID", "cell_x_5km", "cell_y_5km", "week_bin_7d"]
    ]
    keys.to_parquet(CACHE, index=False)
    return keys


def event_pool(primary) -> pd.DataFrame:
    primary_columns = [
        "year",
        "year_fire_id",
        "fire_ID",
        "size",
        "duration",
        "landcover",
        "city_id",
        "city_name",
        "country",
        "band",
        "lon",
        "lat",
        "start_date",
    ]
    near = pd.read_csv(PRIMARY_EVENTS, usecols=primary_columns)
    near = near[
        near["band"].isin(
            [
                "periurban_4p8_10km",
                "periurban_10_25km",
                "extended_25_50km",
            ]
        )
    ].copy()
    exact = pd.read_csv(
        DISTANCES,
        usecols=["year_fire_id", "city_id", "band", "distance_to_core_m"],
    ).drop_duplicates(["year_fire_id", "city_id", "band"])
    near = near.merge(
        exact,
        on=["year_fire_id", "city_id", "band"],
        how="left",
        validate="many_to_one",
    )
    if near["distance_to_core_m"].isna().any():
        raise ValueError("Primary events lack exact city-boundary distances")
    near = add_activity_keys(near)

    distant_columns = [
        "year",
        "year_fire_id",
        "fire_ID",
        "size",
        "duration",
        "landcover",
        "city_id",
        "city_name",
        "country",
        "distance_to_core_m",
    ]
    distant = pd.read_csv(DISTANT_EVENTS, usecols=distant_columns)
    keys = distant_activity_keys(distant)
    distant = distant.merge(
        keys, on=["year", "fire_ID"], how="left", validate="many_to_one"
    )
    required = ["cell_x_5km", "cell_y_5km", "week_bin_7d"]
    if distant[required].isna().any().any():
        raise ValueError("Distant events lack ignition activity keys")

    keep = [
        "year",
        "year_fire_id",
        "fire_ID",
        "size",
        "duration",
        "landcover",
        "city_id",
        "city_name",
        "country",
        "distance_to_core_m",
        "cell_x_5km",
        "cell_y_5km",
        "week_bin_7d",
    ]
    events = pd.concat([near[keep], distant[keep]], ignore_index=True)
    events = events.drop_duplicates(["year_fire_id", "city_id"])
    events["event_pathway"] = events["landcover"].map(primary.pathway)
    return events


def build_components(
    selected: pd.DataFrame,
    cities,
    regions: pd.DataFrame,
    boundary,
    limit_km: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = selected.copy()
    data["zone"] = np.where(
        data["distance_to_core_m"] <= 25_000,
        "periurban_4p8_25km",
        "extended_25_50km",
    )
    annual = (
        data.groupby(["year", "city_id", "zone"], as_index=False)
        .agg(
            fire_size=("size", "sum"),
            cumulative_duration=("duration", "sum"),
            raw_event_count=("year_fire_id", "nunique"),
        )
    )
    activity = (
        data[
            [
                "year",
                "city_id",
                "zone",
                "cell_x_5km",
                "cell_y_5km",
                "week_bin_7d",
            ]
        ]
        .drop_duplicates()
        .groupby(["year", "city_id", "zone"], as_index=False)
        .size()
        .rename(columns={"size": "activity_units_5km_7d"})
    )
    annual = annual.merge(
        activity,
        on=["year", "city_id", "zone"],
        how="left",
        validate="one_to_one",
    )

    areas = boundary.zone_areas(cities, limit_km)
    areas["zone"] = areas["zone"].map(
        {
            "inner_4p8_25km": "periurban_4p8_25km",
            "outer_25_limit": "extended_25_50km",
        }
    )
    full_pathway = (
        data.groupby(["city_id", "zone", "event_pathway"], as_index=False)[
            "size"
        ]
        .sum()
        .sort_values(
            ["city_id", "zone", "size", "event_pathway"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates(["city_id", "zone"])
        [["city_id", "zone", "event_pathway"]]
        .rename(columns={"event_pathway": "pathway"})
    )
    base = areas.merge(
        regions, on="city_id", how="left", validate="many_to_one"
    ).merge(
        full_pathway, on=["city_id", "zone"], how="left", validate="one_to_one"
    )
    base["pathway"] = base["pathway"].fillna("Other")
    year_frame = pd.DataFrame({"year": YEARS})
    base = base.merge(year_frame, how="cross")
    base = base[
        [
            "year",
            "city_id",
            "city_name",
            "country",
            "zone",
            "zone_area_km2",
            "region",
            "pathway",
        ]
    ]
    panel = base.merge(
        annual,
        on=["year", "city_id", "zone"],
        how="left",
        validate="one_to_one",
    )
    zero_columns = [
        "fire_size",
        "cumulative_duration",
        "raw_event_count",
        "activity_units_5km_7d",
    ]
    panel[zero_columns] = panel[zero_columns].fillna(0)
    panel["extent_density"] = (
        panel["fire_size"] / panel["zone_area_km2"] * 1000
    )
    panel["persistence_density"] = (
        panel["cumulative_duration"] / panel["zone_area_km2"] * 1000
    )
    panel["activity_density"] = (
        panel["activity_units_5km_7d"] / panel["zone_area_km2"] * 1000
    )
    if len(panel) != 1048 * 22:
        raise ValueError(f"Unexpected panel length at {limit_km} km: {len(panel)}")
    return panel, data


def membership_set(units: pd.DataFrame) -> set[tuple[int, str]]:
    return set(
        map(
            tuple,
            units.loc[
                units["recurrent_multi"], ["city_id", "zone"]
            ].to_numpy(),
        )
    )


def markdown(summary: pd.DataFrame) -> str:
    lines = [
        "| Outer limit | Recurrent units | MFAD share | AUC | Later rate ratio | Jaccard vs 50 km |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {int(row.outer_limit_km)} km | {int(row.recurrent_units)} | "
            f"{row.recurrent_mfad_share:.3f} | {row.early_late_auc:.3f} | "
            f"{row.late_occurrence_rate_ratio:.3f} | "
            f"{row.membership_jaccard_vs_50km:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    primary = load_module("p33_primary", PRIMARY_SCRIPT)
    boundary = load_module("p21_boundary", BOUNDARY_SCRIPT)
    cities = boundary.load_cities(1_000_000, None)
    regions = boundary.region_lookup()
    events = event_pool(primary)

    summaries = []
    units_by_limit = {}
    unit_frames = []
    for limit_km in LIMITS_KM:
        selected = events[
            (events["distance_to_core_m"] > 4_800)
            & (events["distance_to_core_m"] <= limit_km * 1000)
        ].copy()
        components, selected = build_components(
            selected, cities, regions, boundary, limit_km
        )
        full = primary.add_multidimensional_references(
            components, selected, YEARS, "2002-2023"
        )
        early = primary.add_multidimensional_references(
            components, selected, list(range(2002, 2013)), "2002-2012"
        )
        late = primary.add_multidimensional_references(
            components, selected, list(range(2013, 2024)), "2013-2023"
        )
        units = primary.recurrence_units(full, 11)
        _, null_summary = primary.matched_null(full, units)
        _, temporal, regions_out = primary.temporal_validation(early, late)
        recurrent = units["recurrent_multi"]
        n = null_summary.iloc[0]
        t = temporal.iloc[0]
        summaries.append(
            {
                "outer_limit_km": limit_km,
                "fire_city_links": len(selected),
                "recurrent_units": int(recurrent.sum()),
                "recurrent_prevalence": float(recurrent.mean()),
                "recurrent_mfad_share": float(
                    units.loc[recurrent, "cumulative_mfad"].sum()
                    / units["cumulative_mfad"].sum()
                ),
                "matched_null_p_units": float(n["p_units_upper"]),
                "matched_null_p_share": float(n["p_share_upper"]),
                "early_late_auc": float(t["auc"]),
                "auc_ci_low": float(t["auc_ci_low"]),
                "auc_ci_high": float(t["auc_ci_high"]),
                "late_occurrence_rate_ratio": float(
                    t["late_occurrence_rate_ratio"]
                ),
                "leave_region_out_auc_min": float(regions_out["auc"].min()),
            }
        )
        units["outer_limit_km"] = limit_km
        unit_frames.append(units)
        units_by_limit[limit_km] = membership_set(units)

    baseline = units_by_limit[50]
    summary = pd.DataFrame(summaries)
    summary["membership_jaccard_vs_50km"] = [
        len(units_by_limit[limit] & baseline)
        / len(units_by_limit[limit] | baseline)
        for limit in summary["outer_limit_km"]
    ]
    units = pd.concat(unit_frames, ignore_index=True)
    summary.to_csv(OUT / "outer_limit_summary.csv", index=False)
    summary.to_csv(SOURCE / "outer_limit_summary.csv", index=False)
    units.to_csv(
        OUT / "outer_limit_recurrence_units.csv.gz",
        index=False,
        compression="gzip",
    )

    row50 = summary.loc[summary["outer_limit_km"].eq(50)].iloc[0]
    report = f"""# PNAS robustness 3: multidimensional outer-limit sensitivity

## Purpose

The 50 km limit is a standardized source-screening frame rather than a physical plume boundary. This analysis rebuilds zone areas, dominant pathways, all three annual references, recurrence, matched randomization and temporal validation at 30, 40, 50, 60 and 75 km.

## Results

{markdown(summary)}

## Quality checks and interpretation

- The 50 km reconstruction identified {int(row50.recurrent_units)} recurrent units, matching the frozen primary result of 315.
- Every matched-null upper-tail P value for recurrent counts and MFAD shares was at most {max(summary.matched_null_p_units.max(), summary.matched_null_p_share.max()):.4f}.
- Early-later AUC ranged from {summary.early_late_auc.min():.3f} to {summary.early_late_auc.max():.3f}.
- Membership may change with scale because the outer zone and its peer references are redefined. The robust claim is the existence, nonrandomness and temporal portability of regional recurrence, not identical city membership at every radius.
- Areas in this experiment reproduce the current geometric-buffer denominator. Land-supported area is audited separately because the manuscript text currently overstates land clipping.
"""
    (OUT / "outer_limit_results.md").write_text(report, encoding="utf-8")
    (SOURCE / "outer_limit_results.md").write_text(report, encoding="utf-8")

    if int(row50["recurrent_units"]) != 315:
        raise RuntimeError("The 50 km reconstruction did not reproduce 315 units")
    if summary["early_late_auc"].min() <= 0.75:
        raise RuntimeError("An outer-limit temporal AUC fell below 0.75")
    print(report)


if __name__ == "__main__":
    main()
