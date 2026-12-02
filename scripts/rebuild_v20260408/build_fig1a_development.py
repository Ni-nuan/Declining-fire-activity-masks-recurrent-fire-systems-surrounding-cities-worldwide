"""Rebuild Result 1 / Fig. 1A for 2003-2022 only, preserving the original metrics."""

from datetime import datetime, timezone
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from scipy.stats import kendalltau, theilslopes

from audit_fig1a_readiness import ROOT, digest
from smoke_test_2003 import add_activity_keys, aggregate_panel, check_event_ids, KEYS


OUT = ROOT / "outputs/rebuild_v20260408/02_fig1a_development"
SMOKE = ROOT / "outputs/rebuild_v20260408/01_smoke_2003"
ARCHIVE = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
YEARS = list(range(2003, 2023))
COLUMNS = ["fire_ID", "lat", "lon", "size", "duration", "start_date", "end_date", "landcover", "MODIS_tile"]
REVIEW_CLASSES = ["Urban and built-up", "Water", "Unclassified"]


def aggregate_trends(panel):
    annual = panel.groupby("year", as_index=False).agg(
        extent=("fire_size", "sum"), persistence=("cumulative_duration", "sum"),
        activity=("activity_units_5km_7d", "sum"),
    ).sort_values("year").reset_index(drop=True)
    if annual["year"].tolist() != YEARS:
        raise ValueError("Trend input must contain all agreed development years, and no holdout years")
    rows = []
    for metric in ("extent", "persistence", "activity"):
        baseline = float(annual.loc[0, metric])
        if baseline <= 0:
            raise ValueError("2003 display baseline must be positive")
        annual[f"{metric}_index"] = annual[metric] / baseline * 100
        slope, intercept, low, high = theilslopes(annual[metric], annual["year"], alpha=.95)
        tau = kendalltau(annual["year"], annual[metric])
        rows.append({
            "metric": metric, "n_years": len(annual), "period_start": 2003, "period_end": 2022,
            "sen_slope": float(slope), "sen_ci_low": float(low), "sen_ci_high": float(high),
            "kendall_tau": float(tau.statistic), "mk_p_value": float(tau.pvalue),
            "endpoint_change_percent": float((annual.loc[len(annual) - 1, metric] / baseline - 1) * 100),
            "inference_status": "original_unadjusted_test_provisional_input_quality_review_pending",
        })
    return annual, pd.DataFrame(rows)


def process_year(year, bands, zones):
    if year not in YEARS or year == 2003:
        raise ValueError("Only uncached development years 2004-2022 may be read here")
    source = f"/vsizip/{ARCHIVE.as_posix()}/GFA_v20260408_ignitions_{year}.shp"
    events = pyogrio.read_dataframe(source, columns=COLUMNS, use_arrow=True, fid_as_index=True)
    qa = {"year": year, "raw_event_rows": len(events), "source": source, "holdout_records_read": False}
    if events.crs != "EPSG:4326":
        raise ValueError(f"Unexpected ignition CRS in {year}")
    numeric = ["fire_ID", "lat", "lon", "size", "duration"]
    for column in numeric:
        events[column] = pd.to_numeric(events[column], errors="coerce")
    for column in ("start_date", "end_date"):
        events[column] = pd.to_datetime(events[column], errors="coerce")
    qa["invalid_required_numeric"] = int((~np.isfinite(events[numeric]).all(axis=1)).sum())
    qa["invalid_dates"] = int(events[["start_date", "end_date"]].isna().any(axis=1).sum())
    qa["end_before_start"] = int((events["end_date"] < events["start_date"]).sum())
    qa["nonpositive_size_or_duration"] = int(((events["size"] <= 0) | (events["duration"] <= 0)).sum())
    qa["noninteger_duration_or_id"] = int(((events["duration"] % 1 != 0) | (events["fire_ID"] % 1 != 0)).sum())
    qa["invalid_coordinates"] = int((~events["lat"].between(-90, 90) | ~events["lon"].between(-180, 180)).sum())
    qa["invalid_points"] = int((events.geometry.isna() | events.geometry.is_empty | ~events.geometry.is_valid | (events.geom_type != "Point")).sum())
    required = ["invalid_required_numeric", "invalid_dates", "end_before_start", "nonpositive_size_or_duration",
                "noninteger_duration_or_id", "invalid_coordinates", "invalid_points"]
    if any(qa[key] for key in required):
        (OUT / "years" / f"qa_{year}.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
        raise ValueError(f"Required field checks failed in {year}; no automatic exclusion applied")
    duplicate_mask = events["fire_ID"].duplicated(keep=False)
    qa["duplicate_id_full_records_checked"] = 0
    if duplicate_mask.any():
        full = pyogrio.read_dataframe(source, fids=events.index[duplicate_mask].to_numpy(), use_arrow=False)
        qa["duplicate_id_full_records_checked"] = len(full)
        if full.drop_duplicates()["fire_ID"].duplicated().any():
            raise ValueError(f"Conflicting full source records for repeated IDs in {year}")
    events, qa["exact_duplicates_removed"] = check_event_ids(events)
    qa["unique_event_ids"] = len(events)
    qa["start_calendar_year_counts"] = {str(key): int(value) for key, value in events["start_date"].dt.year.value_counts().sort_index().items()}
    qa["start_date_min"] = str(events["start_date"].min().date())
    qa["start_date_max"] = str(events["start_date"].max().date())
    qa["duration_date_span_mismatches"] = int((events["duration"] != (events["end_date"] - events["start_date"]).dt.days + 1).sum())
    qa["missing_landcover"] = int(events["landcover"].isna().sum())
    qa["maximum_coordinate_attribute_geometry_difference_degrees"] = float(max(
        (events.geometry.x - events["lon"]).abs().max(), (events.geometry.y - events["lat"]).abs().max()
    ))
    events["year"] = year
    events["fire_ID"] = events["fire_ID"].astype(np.int64)
    events["duration"] = events["duration"].astype(np.int64)
    joined = gpd.sjoin(events, bands[["city_id", "band", "zone", "geometry"]], how="inner", predicate="within")
    matches = joined.drop(columns="index_right").drop_duplicates(KEYS).copy()
    if matches.duplicated(["city_id", "year", "fire_ID"]).any():
        raise ValueError(f"Same-city main-zone overlap in {year}")
    matches = add_activity_keys(matches)
    panel = aggregate_panel(matches, zones, year=year)
    closure = (
        len(panel) == 1048 and
        np.isclose(panel["fire_size"].sum(), matches["size"].sum(), rtol=1e-12) and
        int(panel["cumulative_duration"].sum()) == int(matches["duration"].sum()) and
        int(panel["raw_event_count"].sum()) == len(matches) and
        (panel["activity_units_5km_7d"] <= panel["raw_event_count"]).all()
    )
    if not closure:
        raise ValueError(f"Aggregation closure failed in {year}")
    flagged = matches.loc[matches["landcover"].isin(REVIEW_CLASSES)]
    qa.update({
        "city_event_links": len(matches), "unique_matched_events": int(matches["fire_ID"].nunique()),
        "no_event_city_zones": int((~panel["has_matched_events"]).sum()),
        "closure_passed": True, "review_class_unique_events": int(flagged["fire_ID"].nunique()),
        "review_class_city_links": len(flagged), "review_class_extent_km2": float(flagged["size"].sum()),
        "review_class_extent_share_percent": float(flagged["size"].sum() / matches["size"].sum() * 100),
        "event_validity_filters_applied": False,
    })
    matches.to_parquet(OUT / "years" / f"matched_events_{year}.parquet", index=False)
    panel.to_csv(OUT / "years" / f"components_{year}.csv", index=False)
    (OUT / "years" / f"qa_{year}.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    return panel, qa


def main():
    (OUT / "years").mkdir(parents=True, exist_ok=True)
    original = json.loads((SMOKE / "provenance.json").read_text(encoding="utf-8"))
    if ARCHIVE.stat().st_size != original["archive_bytes"] or ARCHIVE.stat().st_mtime_ns != original["archive_mtime_ns"]:
        raise ValueError("Ignition archive changed since the verified 2003 run")
    contract = ROOT / "outputs/rebuild_v20260408/00_readiness/fig1a_contract_draft.json"
    if digest(contract) != original["contract_sha256"]:
        raise ValueError("Confirmed core contract changed since the single-year run")
    bands = gpd.read_parquet(SMOKE / "working_city_subbands.parquet")
    base = pd.read_csv(SMOKE / "annual_city_zone_components_2003.csv")
    zones = base[["city_id", "city_name", "country", "zone", "zone_area_km2"]].copy()
    old_qa = json.loads((SMOKE / "event_qa.json").read_text(encoding="utf-8"))
    qa_2003 = {
        "year": 2003, "raw_event_rows": old_qa["raw_event_rows"], "unique_event_ids": old_qa["unique_event_ids"],
        "exact_duplicates_removed": old_qa["exact_duplicate_global_rows_removed"],
        "city_event_links": old_qa["raw_city_event_links"], "unique_matched_events": old_qa["matched_unique_events"],
        "no_event_city_zones": old_qa["city_zones_without_matched_events"], "closure_passed": True,
        "review_class_extent_share_percent": old_qa["landcover_review_candidate_indexed_extent_share_percent"],
        "holdout_records_read": False, "reuse": "Verified single-year outputs; no raw 2003 reload",
    }
    panels, checks = [base], [qa_2003]
    print("2003: reusing verified single-year panel", flush=True)
    for year in YEARS[1:]:
        panel_path = OUT / "years" / f"components_{year}.csv"
        qa_path = OUT / "years" / f"qa_{year}.json"
        if panel_path.exists() and qa_path.exists():
            qa = json.loads(qa_path.read_text(encoding="utf-8"))
            if not qa.get("closure_passed"):
                raise ValueError(f"Incomplete prior checkpoint in {year}")
            panel = pd.read_csv(panel_path)
            print(f"{year}: reusing completed checkpoint", flush=True)
        else:
            print(f"{year}: reading and matching development events", flush=True)
            panel, qa = process_year(year, bands, zones)
            print(f"{year}: {qa['city_event_links']:,} city links; closure passed", flush=True)
        panels.append(panel)
        checks.append(qa)
    panel = pd.concat(panels, ignore_index=True)
    if len(panel) != 20960 or panel.duplicated(["city_id", "zone", "year"]).any():
        raise ValueError("Unexpected development panel size or duplicate key")
    annual, trends = aggregate_trends(panel)
    panel.to_csv(OUT / "development_city_zone_components.csv.gz", index=False)
    annual.to_csv(OUT / "annual_fire_attributes.csv", index=False)
    trends.to_csv(OUT / "aggregate_fire_trends.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "annual_quality_summary.csv", index=False)
    provenance = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "years": YEARS, "holdout_files_opened": [], "status": "DEVELOPMENT_FIG1A_COMPUTED_FOR_REVIEW",
        "script_sha256": digest(Path(__file__)),
        "shared_aggregation_script_sha256": digest(Path(__file__).with_name("smoke_test_2003.py")),
        "contract_sha256": digest(contract), "working_subbands_sha256": digest(SMOKE / "working_city_subbands.parquet"),
        "source_ignition_archive_md5_from_readiness": original["archive_md5_from_readiness"],
        "source_2003_provenance_sha256": digest(SMOKE / "provenance.json"),
        "agricultural_or_other_landcover_exclusions": False,
        "quality_status": "Basic field/geometry/aggregation checks; event authenticity and local completeness not certified",
        "narrative_scope": "Original Result 1 P019 / Fig.1A only; no WUI, recurrence or city-control conclusion",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(trends.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
