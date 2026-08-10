from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio


ROOT = Path(__file__).resolve().parents[3]
MATCHES = ROOT / "outputs" / "robustness_unique_assignment_pop1m_annual" / "fire_city_band_matches_pop1m.csv.gz"
ANNUAL = (
    ROOT
    / "outputs"
    / "reference_mitigation_potential_pop1m"
    / "annual_city_zone_reference_mitigation_panel.csv"
)
IGNITIONS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_ignitions"
OUT = ROOT / "outputs" / "wind_connected_pressure_pop1m"


LANDCOVER_WEIGHTS = {
    "Evergreen Broadleaf forest": 1.60,
    "Deciduous Broadleaf forest": 1.40,
    "Mixed forest": 1.40,
    "Evergreen Needleleaf forest": 1.30,
    "Deciduous Needleleaf forest": 1.30,
    "Woody savannas": 1.15,
    "Savannas": 1.00,
    "Closed shrublands": 0.95,
    "Open shrublands": 0.85,
    "Grasslands": 0.75,
    "Croplands": 0.65,
    "Urban and built-up": 0.30,
    "Water": 0.00,
}


def wrapped_longitude_delta(lon_to: pd.Series, lon_from: pd.Series) -> np.ndarray:
    delta = lon_to.to_numpy(dtype=float) - lon_from.to_numpy(dtype=float)
    return (delta + 180.0) % 360.0 - 180.0


def add_source_to_city_geometry(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    fire_lat = np.deg2rad(out["fire_lat"].to_numpy(dtype=float))
    city_lat = np.deg2rad(out["city_lat"].to_numpy(dtype=float))
    delta_lat = city_lat - fire_lat
    delta_lon = np.deg2rad(wrapped_longitude_delta(out["city_lon"], out["fire_lon"]))
    mean_lat = (fire_lat + city_lat) / 2.0

    east = delta_lon * np.cos(mean_lat)
    north = delta_lat
    norm = np.hypot(east, north)
    out["source_to_city_east_unit"] = np.divide(east, norm, out=np.zeros_like(east), where=norm > 0)
    out["source_to_city_north_unit"] = np.divide(north, norm, out=np.zeros_like(north), where=norm > 0)

    hav = np.sin(delta_lat / 2.0) ** 2 + np.cos(fire_lat) * np.cos(city_lat) * np.sin(delta_lon / 2.0) ** 2
    out["source_to_city_distance_km"] = 2.0 * 6371.0088 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0)))
    return out


def load_candidate_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    annual = pd.read_csv(ANNUAL)
    annual = annual.rename(
        columns={
            "emission_proxy": "annual_repi",
            "reference_emission_proxy": "annual_sarl",
            "avoidable_emission_proxy": "annual_arle",
            "lon": "city_lon",
            "lat": "city_lat",
        }
    )
    annual_columns = [
        "year",
        "city_id",
        "city_name",
        "country",
        "region",
        "zone",
        "city_lon",
        "city_lat",
        "annual_repi",
        "annual_sarl",
        "annual_arle",
    ]
    annual = annual[annual_columns].copy()
    candidate_keys = annual[["city_id", "zone"]].drop_duplicates()

    match_columns = ["year", "fire_ID", "city_id", "zone", "size", "landcover", "distance_to_core_m"]
    matches = pd.read_csv(MATCHES, usecols=match_columns)
    events = matches.merge(candidate_keys, on=["city_id", "zone"], how="inner", validate="many_to_one")
    return events, annual


def add_ignition_attributes(events: pd.DataFrame) -> pd.DataFrame:
    years: list[pd.DataFrame] = []
    for year, subset in events.groupby("year", sort=True):
        path = IGNITIONS / f"GFA_v20240409_ignitions_{int(year)}.shp"
        fire_ids = subset["fire_ID"].drop_duplicates()
        attrs = pyogrio.read_dataframe(
            path,
            columns=["fire_ID", "lat", "lon", "start_date"],
            read_geometry=False,
        )
        attrs = attrs[attrs["fire_ID"].isin(fire_ids)].copy()
        duplicate_rows = int(attrs.duplicated(["fire_ID", "lat", "lon", "start_date"]).sum())
        attrs = attrs.drop_duplicates(["fire_ID", "lat", "lon", "start_date"])
        conflicting_ids = attrs.loc[attrs.duplicated("fire_ID", keep=False), "fire_ID"].nunique()
        if conflicting_ids:
            raise ValueError(f"{int(year)} contains {conflicting_ids} fire_ID values with conflicting attributes")
        attrs = attrs.rename(columns={"lat": "fire_lat", "lon": "fire_lon"})
        attrs["start_date"] = pd.to_datetime(attrs["start_date"], errors="coerce")
        attrs["wind_year"] = attrs["start_date"].dt.year
        attrs["month"] = attrs["start_date"].dt.month
        merged = subset.merge(
            attrs[["fire_ID", "fire_lat", "fire_lon", "start_date", "wind_year", "month"]],
            on="fire_ID",
            how="left",
            validate="many_to_one",
        )
        years.append(merged)
        print(
            f"{int(year)}: {len(subset):,} candidate event links, "
            f"{merged['month'].notna().sum():,} dated, {duplicate_rows:,} identical attribute duplicates removed"
        )
    return pd.concat(years, ignore_index=True)


def allocate_annual_arle(events: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    out = events.merge(
        annual,
        on=["year", "city_id", "zone"],
        how="left",
        validate="many_to_one",
    )
    out["landcover_relative_weight"] = out["landcover"].map(LANDCOVER_WEIGHTS).fillna(0.0)
    out["event_repi_weight"] = out["size"] * out["landcover_relative_weight"]
    group_keys = ["year", "city_id", "zone"]
    out["event_repi_weight_sum"] = out.groupby(group_keys)["event_repi_weight"].transform("sum")

    positive_weight = out["event_repi_weight_sum"] > 0
    out["event_arle_allocation"] = 0.0
    out.loc[positive_weight, "event_arle_allocation"] = (
        out.loc[positive_weight, "annual_arle"]
        * out.loc[positive_weight, "event_repi_weight"]
        / out.loc[positive_weight, "event_repi_weight_sum"]
    )

    zero_weight_positive_arle = (~positive_weight) & (out["annual_arle"] > 0)
    if zero_weight_positive_arle.any():
        fallback_sum = out.groupby(group_keys)["size"].transform("sum")
        fallback = zero_weight_positive_arle & (fallback_sum > 0)
        out.loc[fallback, "event_arle_allocation"] = (
            out.loc[fallback, "annual_arle"] * out.loc[fallback, "size"] / fallback_sum.loc[fallback]
        )
        print(f"size-weight fallback rows: {int(fallback.sum()):,}")

    return add_source_to_city_geometry(out)


def write_quality_checks(events: pd.DataFrame, annual: pd.DataFrame) -> None:
    group_keys = ["year", "city_id", "zone"]
    allocated = events.groupby(group_keys, as_index=False)["event_arle_allocation"].sum()
    check = annual[group_keys + ["annual_arle"]].merge(allocated, on=group_keys, how="left")
    check["event_arle_allocation"] = check["event_arle_allocation"].fillna(0.0)
    check["allocation_error"] = check["event_arle_allocation"] - check["annual_arle"]
    check.to_csv(OUT / "qa_annual_arle_allocation_closure.csv", index=False)

    missing = pd.DataFrame(
        [
            {"check": "candidate_event_links", "value": len(events)},
            {"check": "unique_year_fire_ids", "value": events[["year", "fire_ID"]].drop_duplicates().shape[0]},
            {"check": "missing_start_date", "value": int(events["start_date"].isna().sum())},
            {"check": "start_year_differs_from_panel_year", "value": int((events["wind_year"] != events["year"]).sum())},
            {"check": "minimum_wind_year", "value": int(events["wind_year"].min())},
            {"check": "maximum_wind_year", "value": int(events["wind_year"].max())},
            {"check": "missing_fire_coordinates", "value": int(events[["fire_lon", "fire_lat"]].isna().any(axis=1).sum())},
            {"check": "unmapped_landcover_rows", "value": int((~events["landcover"].isin(LANDCOVER_WEIGHTS)).sum())},
            {"check": "max_absolute_allocation_error", "value": float(check["allocation_error"].abs().max())},
            {
                "check": "positive_arle_city_years_without_event_links",
                "value": int(((check["annual_arle"] > 0) & (check["event_arle_allocation"] == 0)).sum()),
            },
        ]
    )
    missing.to_csv(OUT / "qa_fire_event_month_panel.csv", index=False)
    print(missing.to_string(index=False))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    events, annual = load_candidate_events()
    events = add_ignition_attributes(events)
    events = allocate_annual_arle(events, annual)
    events.to_csv(OUT / "candidate_fire_event_month_panel.csv.gz", index=False, compression="gzip")
    write_quality_checks(events, annual)


if __name__ == "__main__":
    main()
