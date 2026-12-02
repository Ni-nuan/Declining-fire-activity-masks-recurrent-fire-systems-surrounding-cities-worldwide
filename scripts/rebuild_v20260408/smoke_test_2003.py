"""Build and audit one development fire-season year; never open holdout files."""

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer

from audit_fig1a_readiness import ROOT, GHSL, LAYER, CODE, digest


YEAR = 2003
OUT = ROOT / "outputs/rebuild_v20260408/01_smoke_2003"
RAW = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
SOURCE = f"/vsizip/{RAW.as_posix()}/GFA_v20260408_ignitions_{YEAR}.shp"
ZONE_MAP = {
    "periurban_4p8_10km": "periurban_4p8_25km",
    "periurban_10_25km": "periurban_4p8_25km",
    "extended_25_50km": "extended_25_50km",
}
KEYS = ["city_id", "zone", "year", "fire_ID"]


def load_cities_and_bands():
    info = pyogrio.read_info(GHSL, layer=LAYER)
    field_map = {name.replace("\ufeff", ""): name for name in info["fields"]}
    clean = ["ID_UC_G0", "GC_UCN_MAI_2025", "GC_CNT_GAD_2025",
             "GC_POP_TOT_2025", "GC_UCA_KM2_2025"]
    cities = pyogrio.read_dataframe(
        GHSL, layer=LAYER, columns=[field_map[name] for name in clean],
        where=f'"{field_map["GC_POP_TOT_2025"]}" >= 1000000',
    )
    cities = cities.rename(columns={raw: name for name, raw in field_map.items()})
    cities = cities.rename(columns=dict(zip(
        clean, ["city_id", "city_name", "country", "pop_2025", "area_km2_2025"]
    )))
    for column in ("city_name", "country"):
        cities[column] = cities[column].str.replace("\ufeff", "", regex=False)
    cities = cities.sort_values("pop_2025", ascending=False).reset_index(drop=True)
    cities["rank_pop"] = np.arange(1, len(cities) + 1)
    cities["geometry"] = cities.geometry.buffer(0)
    if len(cities) != 524 or cities["city_id"].nunique() != 524:
        raise ValueError("Unexpected city cohort")
    if not cities.geometry.is_valid.all() or cities.geometry.is_empty.any():
        raise ValueError("City geometry invalid after the existing buffer(0) rule")
    if cities.crs != "ESRI:54009":
        raise ValueError("City buffering must use the original equal-area CRS")

    path = CODE / "scripts/main_distance_gradient_analysis.py"
    spec = importlib.util.spec_from_file_location("legacy_distance_geometry", path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    bands = legacy.make_city_bands(cities)
    bands = bands.loc[bands["band"].isin(ZONE_MAP)].copy()
    bands["zone"] = bands["band"].map(ZONE_MAP)
    if len(bands) != 524 * 3 or not bands.geometry.is_valid.all() or bands.geometry.is_empty.any():
        raise ValueError("Unexpected or invalid working distance bands")
    zones = bands.groupby(["city_id", "city_name", "country", "zone"], as_index=False).agg(
        zone_area_km2=("band_area_km2", "sum")
    )
    if len(zones) != 1048 or (zones["zone_area_km2"] <= 0).any():
        raise ValueError("Unexpected main city-zone panel")
    return cities, bands, zones


def check_event_ids(events):
    unique = events.drop_duplicates()
    if unique["fire_ID"].isna().any():
        raise ValueError("Missing fire_ID")
    if unique["fire_ID"].duplicated().any():
        raise ValueError("Same-year fire_ID has conflicting attributes or geometry")
    return unique, len(events) - len(unique)


def add_activity_keys(events):
    events = events.copy()
    transformer = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
    x, y = transformer.transform(events["lon"].to_numpy(), events["lat"].to_numpy())
    events["cell_x_5km"] = np.floor(np.asarray(x) / 5000).astype(np.int64)
    events["cell_y_5km"] = np.floor(np.asarray(y) / 5000).astype(np.int64)
    events["week_bin_7d"] = ((events["start_date"] - pd.Timestamp("2000-01-01")).dt.days // 7).astype(np.int64)
    return events


def aggregate_panel(matches, zones, year=YEAR):
    if not matches["year"].eq(year).all():
        raise ValueError("Annual aggregation received a different or mixed fire-season year")
    if matches.duplicated(KEYS).any():
        raise ValueError("Duplicate city-zone-year-event links must be resolved before aggregation")
    grouped = matches.groupby(["city_id", "zone"], as_index=False).agg(
        fire_size=("size", "sum"), cumulative_duration=("duration", "sum"),
        raw_event_count=("fire_ID", "nunique"),
    )
    activity = matches.drop_duplicates([
        "city_id", "zone", "cell_x_5km", "cell_y_5km", "week_bin_7d"
    ]).groupby(["city_id", "zone"]).size().rename("activity_units_5km_7d").reset_index()
    panel = zones.merge(grouped, on=["city_id", "zone"], how="left", validate="one_to_one")
    panel = panel.merge(activity, on=["city_id", "zone"], how="left", validate="one_to_one")
    panel["year"] = year
    panel["has_matched_events"] = panel["raw_event_count"].notna()
    columns = ["fire_size", "cumulative_duration", "raw_event_count", "activity_units_5km_7d"]
    panel[columns] = panel[columns].fillna(0)
    for column in columns[1:]:
        panel[column] = panel[column].astype(np.int64)
    for source, target in [("fire_size", "extent_density"),
                           ("cumulative_duration", "persistence_density"),
                           ("activity_units_5km_7d", "activity_density")]:
        panel[target] = panel[source] / panel["zone_area_km2"] * 1000
    panel["coverage_status"] = "file_present_local_completeness_not_certified"
    panel["zero_interpretation"] = np.where(
        panel["has_matched_events"], "positive_activity", "no_events_in_loaded_file_not_certified_true_zero"
    )
    return panel


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    contract_path = ROOT / "outputs/rebuild_v20260408/00_readiness/fig1a_contract_draft.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract["status"] != "FIG1A_CORE_RULES_CONFIRMED_SMOKE_TEST_AUTHORIZED":
        raise ValueError("Human confirmation of the smoke-test contract is required")
    previous = json.loads((contract_path.parent / "readiness_audit.json").read_text(encoding="utf-8"))
    if digest(GHSL) != previous["cohort"]["source_sha256"]:
        raise ValueError("GHSL source changed since readiness review")
    print("Building the original 524-city working distance bands", flush=True)
    cities, bands, zones = load_cities_and_bands()
    columns = ["fire_ID", "lat", "lon", "size", "duration", "start_date", "end_date", "landcover", "MODIS_tile"]
    print("Reading development fire-season 2003 only", flush=True)
    events = pyogrio.read_dataframe(SOURCE, columns=columns, use_arrow=True)
    qa = {"year": YEAR, "raw_event_rows": len(events), "holdout_records_read": False}
    for column in ("fire_ID", "lat", "lon", "size", "duration"):
        events[column] = pd.to_numeric(events[column], errors="coerce")
    events["start_date"] = pd.to_datetime(events["start_date"], errors="coerce")
    events["end_date"] = pd.to_datetime(events["end_date"], errors="coerce")
    checks = {
        "missing_required_numeric": events[["fire_ID", "lat", "lon", "size", "duration"]].isna().any(axis=1),
        "nonfinite_required_numeric": ~np.isfinite(events[["fire_ID", "lat", "lon", "size", "duration"]]).all(axis=1),
        "invalid_dates": events[["start_date", "end_date"]].isna().any(axis=1),
        "end_before_start": events["end_date"] < events["start_date"],
        "nonpositive_size_or_duration": (events["size"] <= 0) | (events["duration"] <= 0),
        "noninteger_duration_or_id": (events["duration"] % 1 != 0) | (events["fire_ID"] % 1 != 0),
        "out_of_range_coordinates": ~events["lat"].between(-90, 90) | ~events["lon"].between(-180, 180),
        "null_empty_or_invalid_points": events.geometry.isna() | events.geometry.is_empty | ~events.geometry.is_valid | (events.geom_type != "Point"),
    }
    qa["required_checks"] = {key: int(value.sum()) for key, value in checks.items()}
    (OUT / "event_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    if any(qa["required_checks"].values()):
        raise ValueError("Event field checks require review; see event_qa.json")
    if events.crs != "EPSG:4326":
        raise ValueError("Unexpected ignition CRS")
    duplicate_ids = events.loc[events["fire_ID"].duplicated(keep=False), "fire_ID"].astype(np.int64).unique()
    qa["duplicate_id_full_attribute_records_checked"] = 0
    if len(duplicate_ids):
        # A restricted initial field selection cannot establish full-record identity.
        where = "fire_ID IN (" + ",".join(str(value) for value in duplicate_ids) + ")"
        duplicate_records = pyogrio.read_dataframe(SOURCE, where=where, use_arrow=True)
        qa["duplicate_id_full_attribute_records_checked"] = len(duplicate_records)
        if duplicate_records.drop_duplicates()["fire_ID"].duplicated().any():
            raise ValueError("Repeated fire_ID differs in a full source attribute; review before deduplication")
    events, qa["exact_duplicate_global_rows_removed"] = check_event_ids(events)
    qa["unique_event_ids"] = int(events["fire_ID"].nunique())
    qa["start_calendar_year_counts"] = {str(key): int(value) for key, value in events["start_date"].dt.year.value_counts().sort_index().items()}
    qa["start_date_range"] = [str(events["start_date"].min().date()), str(events["start_date"].max().date())]
    qa["end_date_range"] = [str(events["end_date"].min().date()), str(events["end_date"].max().date())]
    qa["duration_not_inclusive_date_span"] = int((events["duration"] != (events["end_date"] - events["start_date"]).dt.days + 1).sum())
    qa["missing_landcover"] = int(events["landcover"].isna().sum())
    qa["coordinate_max_abs_difference_degrees"] = {
        "lon": float((events.geometry.x - events["lon"]).abs().max()),
        "lat": float((events.geometry.y - events["lat"]).abs().max()),
    }
    events["year"] = YEAR
    events["fire_ID"] = events["fire_ID"].astype(np.int64)
    events["duration"] = events["duration"].astype(np.int64)
    print("Matching ignition points to the original outer sub-bands", flush=True)
    joined = gpd.sjoin(events, bands[["city_id", "band", "zone", "geometry"]], how="inner", predicate="within")
    matches = joined.drop(columns=["index_right"]).copy()
    qa["raw_city_event_links"] = len(matches)
    matches = matches.drop_duplicates(subset=KEYS)
    qa["duplicate_city_zone_event_links_removed"] = qa["raw_city_event_links"] - len(matches)
    if matches.duplicated(["city_id", "year", "fire_ID"]).any():
        raise ValueError("An ignition matched more than one main zone of the same city")
    matches = add_activity_keys(matches)
    qa["matched_unique_events"] = int(matches["fire_ID"].nunique())
    qa["unique_events_linked_to_multiple_cities"] = int((matches.groupby("fire_ID")["city_id"].nunique() > 1).sum())
    qa["maximum_city_links_per_event"] = int(matches.groupby("fire_ID")["city_id"].nunique().max()) if len(matches) else 0
    qa["matched_start_calendar_year_counts"] = {str(key): int(value) for key, value in matches["start_date"].dt.year.value_counts().sort_index().items()}
    qa["matched_landcover_counts"] = {str(key): int(value) for key, value in matches["landcover"].value_counts(dropna=False).items()}
    qa["matched_size_quantiles_km2"] = {str(key): float(value) for key, value in matches["size"].quantile([0, .5, .9, .99, 1]).items()}
    transformer = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
    geom_x, geom_y = transformer.transform(matches.geometry.x.to_numpy(), matches.geometry.y.to_numpy())
    qa["activity_cell_changes_if_geometry_replaced_rounded_attributes"] = int((
        (np.floor(np.asarray(geom_x) / 5000) != matches["cell_x_5km"]) |
        (np.floor(np.asarray(geom_y) / 5000) != matches["cell_y_5km"])
    ).sum())
    panel = aggregate_panel(matches, zones)
    closure = {
        "expected_1048_rows": len(panel) == 1048,
        "unique_city_zone_keys": not panel.duplicated(["city_id", "zone", "year"]).any(),
        "size_sum_closes": bool(np.isclose(panel["fire_size"].sum(), matches["size"].sum(), rtol=1e-12)),
        "duration_sum_closes": int(panel["cumulative_duration"].sum()) == int(matches["duration"].sum()),
        "event_link_count_closes": int(panel["raw_event_count"].sum()) == len(matches),
        "activity_units_do_not_exceed_raw_links": bool((panel["activity_units_5km_7d"] <= panel["raw_event_count"]).all()),
    }
    qa["panel_closure_checks"] = closure
    if not all(closure.values()):
        raise ValueError(f"Annual panel closure failed: {closure}")
    qa["city_zones_without_matched_events"] = int((~panel["has_matched_events"]).sum())
    qa["status"] = "COMPUTATIONAL_SMOKE_TEST_COMPLETE_EVENT_VALIDITY_AND_COVERAGE_REVIEW_PENDING"
    annual = pd.DataFrame([{
        "year": YEAR, "city_indexed_extent_km2": panel["fire_size"].sum(),
        "city_indexed_event_days": int(panel["cumulative_duration"].sum()),
        "city_indexed_activity_units_5km_7d": int(panel["activity_units_5km_7d"].sum()),
        "city_event_links": len(matches), "unique_matched_events": qa["matched_unique_events"],
        "coverage_status": "not_yet_certified_for_scientific_inference",
    }])
    landcover = matches.groupby("landcover", dropna=False).agg(
        city_event_links=("fire_ID", "size"), unique_events=("fire_ID", "nunique"),
        city_indexed_extent_km2=("size", "sum"), city_indexed_event_days=("duration", "sum"),
    ).reset_index()
    landcover["city_indexed_extent_share_percent"] = landcover["city_indexed_extent_km2"] / panel["fire_size"].sum() * 100
    review_classes = ["Urban and built-up", "Water", "Unclassified"]
    flagged = matches.loc[matches["landcover"].isin(review_classes)].copy()
    city_links = flagged.groupby("fire_ID").agg(
        linked_city_ids=("city_id", lambda values: ",".join(str(value) for value in sorted(values.unique()))),
        linked_city_count=("city_id", "nunique"),
    ).reset_index()
    candidates = pd.DataFrame(flagged.drop(columns="geometry")[columns].drop_duplicates("fire_ID"))
    candidates = candidates.merge(city_links, on="fire_ID", how="left", validate="one_to_one")
    candidates["review_reason"] = "landcover_screen_only_not_a_false_fire_label"
    qa["landcover_review_candidate_unique_events"] = len(candidates)
    qa["landcover_review_candidate_city_links"] = len(flagged)
    qa["landcover_review_candidate_indexed_extent_share_percent"] = float(flagged["size"].sum() / panel["fire_size"].sum() * 100)
    print("Writing separate smoke-test outputs", flush=True)
    cities.drop(columns="geometry").to_csv(OUT / "selected_cities.csv", index=False)
    bands.to_parquet(OUT / "working_city_subbands.parquet", index=False)
    matches.to_parquet(OUT / "matched_events_2003.parquet", index=False)
    panel.to_csv(OUT / "annual_city_zone_components_2003.csv", index=False)
    annual.to_csv(OUT / "annual_physical_totals_2003.csv", index=False)
    landcover.to_csv(OUT / "landcover_quality_profile_2003.csv", index=False)
    candidates.sort_values("size", ascending=False).to_csv(OUT / "event_review_candidates_2003.csv", index=False)
    (OUT / "event_qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    provenance = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": digest(contract_path), "script_sha256": digest(Path(__file__)),
        "legacy_geometry_helper_sha256": digest(CODE / "scripts/main_distance_gradient_analysis.py"),
        "ghsl_sha256": previous["cohort"]["source_sha256"],
        "source": SOURCE, "source_features": qa["raw_event_rows"],
        "archive_bytes": RAW.stat().st_size, "archive_mtime_ns": RAW.stat().st_mtime_ns,
        "archive_md5_from_readiness": next(item["current_md5"] for item in previous["archives"] if item["name"] == RAW.name),
        "holdout_files_opened": [], "legacy_main_functions_executed": False,
        "agricultural_events_excluded": False, "field_validity_filters_applied": False,
        "geometry_matches_use": "Original WGS84 point geometry within original projected-buffer sub-bands transformed to WGS84",
        "activity_cells_use": "Original rounded GFA lon/lat attributes projected to ESRI:54009",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"qa": qa, "annual_totals": annual.to_dict(orient="records")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
