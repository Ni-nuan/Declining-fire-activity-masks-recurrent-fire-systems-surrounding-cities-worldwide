"""Bounded crop-calendar/source audit; no fire records or timing outcomes read."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "17_result3_crop_calendar_readiness"
WEATHER = BASE / "16_result3_weather_response/visual_v1_original_style"
CROP = ROOT / "data/raw/crop_calendar_sacks/All_data_with_climate.csv"
OLD = ROOT / "outputs/pnas_submission_package/07_upgrade_experiments/05_crop_calendar_fire_weather/tables"
ALIASES = {"viet nam": "vietnam", "iran islamic republic of": "iran",
           "united states of america": "united states", "usa": "united states",
           "russian federation": "russia"}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def normalize(value):
    value = str(value).replace("\ufeff", "").strip().lower()
    return ALIASES.get(value, value)


def seal_weather():
    path = WEATHER / "figure_freeze_manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    else:
        qa = json.loads((WEATHER / "independent_figure_verification.json").read_text(encoding="utf-8"))
        assert qa["status"] == "FIGURE_TABLE_EXPORT_CHECKS_PASS_AUTHOR_REVIEW_PENDING"
        for name, expected in qa["exports"].items():
            assert digest(WEATHER / name) == expected, name
        files = [p for p in WEATHER.iterdir() if p.is_file()]
        files.extend(ROOT / "scripts/rebuild_v20260408" / name for name in
                     ["draw_result3_weather_response.py", "verify_result3_weather_figures.py"])
        manifest = dict(status="TEMPORARILY_FROZEN_AUTHOR_APPROVED_WEATHER_GRAPHICS",
            accepted_at_utc=datetime.now(timezone.utc).isoformat(),
            authorization="Author 可以继续推进 after delivery of the two weather-response review figures",
            scope="Two weather source components and their existing provenance/QA; no final Fig3 allocation, manuscript or Methods freeze",
            prior_qa_note="Earlier pending-author records retained as historical records; this manifest records subsequent author acceptance",
            files={str(p.relative_to(ROOT)): digest(p) for p in files})
        write_json(path, manifest)
    for name, expected in manifest["files"].items():
        assert digest(ROOT / name) == expected, name
    return {str(path.relative_to(ROOT)): digest(path), **manifest["files"]}


def main():
    protected = seal_weather()
    sources = [CROP, OLD / "all_city_crop_calendar_month_support.csv",
               BASE / "04_fig1c_development/development_recurrent_city_map.csv",
               BASE / "04_fig1c_development/development_recurrence_units.csv"]
    fingerprints = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    OUT.mkdir(exist_ok=True)
    write_json(OUT / "audit_contract.json", dict(
        status="AUTHORIZED_METADATA_AND_STATIC_CALENDAR_READINESS_ONLY",
        purpose="Prepare C agriculture-timing specification, not estimate fire-calendar enrichment",
        allowed_reads="Static crop-calendar CSV, frozen city coordinates/group labels, historical static month support, development parquet footers only",
        disallowed_reads="No fire record payloads, raw fire archives, old event-date caches, holdout records, weather arrays, credentials or downloads",
        matching="Recompute only legacy outcome-blind calendar-record selection and geographic support for all524 cities; no change in matching algorithm or new exclusion",
        analytical_gate="Daily-vs-monthly specification, leap day, harvest interval, control zone/calendar identity and missing attributes require author confirmation before outcome computation",
        protected_weather_files=len(protected), source_sha256=fingerprints))
    crop = pd.read_csv(CROP)
    needed = ["lat.avg", "lon.avg", "harvested.area", "Harvest.start", "Harvest.end"]
    for field in needed:
        crop[field] = pd.to_numeric(crop[field], errors="coerce")
    valid = crop[needed].notna().all(axis=1) & crop["harvested.area"].gt(0)
    selected = crop.loc[valid].copy()
    assert selected["Data.ID"].is_unique
    assert selected["lat.avg"].between(-90, 90).all() and selected["lon.avg"].between(-180, 180).all()
    for field in ["Harvest.start", "Harvest.end"]:
        assert selected[field].between(1, 365).all() and selected[field].mod(1).eq(0).all()
    selected["country_norm"] = selected.Location.map(normalize)
    cities = pd.read_csv(sources[2])
    units = pd.read_csv(sources[3])
    assert len(cities) == 524 and cities.city_id.is_unique
    assert len(units) == 1048 and not units.duplicated(["city_id", "zone"]).any()
    crop_units = units.loc[units.pathway.eq("Cropland-managed")]
    city_info = crop_units.groupby("city_id").agg(
        cropland_units=("zone", "size"), recurrent_cropland_units=("recurrent_multi", "sum"))
    city_rows, record_rows = [], []
    for city in cities.itertuples(index=False):
        lon, lat = np.radians(city.lon), np.radians(city.lat)
        record_lon = np.radians(selected["lon.avg"].to_numpy(float))
        record_lat = np.radians(selected["lat.avg"].to_numpy(float))
        a = np.sin((record_lat-lat)/2)**2 + np.cos(lat)*np.cos(record_lat)*np.sin((record_lon-lon)/2)**2
        candidates = selected.assign(distance_km=6371.0088*2*np.arcsin(np.sqrt(np.clip(a, 0, 1))))
        home = candidates.loc[candidates.country_norm.eq(normalize(city.country))].nsmallest(8, "distance_km")
        nearest = candidates.nsmallest(24, "distance_km")
        records = pd.concat([home, nearest]).drop_duplicates("Data.ID").head(24).copy()
        records["weight"] = records["harvested.area"]/(1+records.distance_km/250)
        assert len(records) == 24 and records.weight.sum() > 0
        records["normalized_weight"] = records.weight/records.weight.sum()
        same = records.country_norm.eq(normalize(city.country))
        info = city_info.loc[city.city_id] if city.city_id in city_info.index else None
        city_rows.append(dict(city_id=city.city_id, city_name=city.city_name, country=city.country,
            cropland_units=int(info.cropland_units) if info is not None else 0,
            recurrent_cropland_units=int(info.recurrent_cropland_units) if info is not None else 0,
            records=len(records), same_country_record_share=float(same.mean()),
            same_country_weight_share=float(records.loc[same, "normalized_weight"].sum()),
            weighted_mean_distance_km=float(np.dot(records.distance_km, records.normalized_weight)),
            nearest_distance_km=float(records.distance_km.min()),
            weight_within250km=float(records.loc[records.distance_km.le(250), "normalized_weight"].sum()),
            weight_within500km=float(records.loc[records.distance_km.le(500), "normalized_weight"].sum())))
        for r in records.to_dict("records"):
            record_rows.append({"city_id": city.city_id, **{key:r[key] for key in
                ["Data.ID", "Location", "Crop", "Harvest.start", "Harvest.end", "distance_km", "normalized_weight"]}})
    match = pd.DataFrame(city_rows)
    match.to_csv(OUT / "calendar_match_quality_by_city.csv", index=False)
    pd.DataFrame(record_rows).to_csv(OUT / "calendar_selected_record_links.csv", index=False)
    historical = pd.read_csv(sources[1]).drop_duplicates("city_id")
    compare = match.merge(historical[["city_id", "weighted_mean_distance_km", "same_country_record_share"]],
                         on="city_id", suffixes=("_new", "_old"), validate="one_to_one")
    differences = {field: float(np.max(np.abs(compare[field+"_new"]-compare[field+"_old"])))
                   for field in ["weighted_mean_distance_km", "same_country_record_share"]}
    footer_rows = []
    for year in range(2003, 2023):
        paths = [BASE/("01_smoke_2003" if year == 2003 else "02_fig1a_development/years")/f"matched_events_{year}.parquet",
                 BASE/"05_fig1d_development/years"/f"control_matches_{year}.parquet",
                 BASE/"05_fig1d_development/c3s_origin_v2/years"/f"classified_events_{year}.parquet"]
        for path in paths:
            file = pq.ParquetFile(path)
            fields = file.schema.names
            footer_rows.append(dict(year=year, path=str(path.relative_to(ROOT)), rows=file.metadata.num_rows,
                has_start_date="start_date" in fields, has_duration="duration" in fields,
                has_zone="zone" in fields, columns="|".join(fields)))
    pd.DataFrame(footer_rows).to_csv(OUT/"development_cache_schema_inventory.csv", index=False)
    profiles = {}
    for label, group in [("all_cities", match), ("cropland_cities", match.loc[match.cropland_units.gt(0)]),
                         ("recurrent_cropland_cities", match.loc[match.recurrent_cropland_units.gt(0)])]:
        profiles[label] = dict(cities=len(group), weighted_distance_median_km=float(group.weighted_mean_distance_km.median()),
            weighted_distance_max_km=float(group.weighted_mean_distance_km.max()),
            same_country_weight_share_median=float(group.same_country_weight_share.median()),
            no_same_country_records=int(group.same_country_record_share.eq(0).sum()),
            weight_within500km_median=float(group.weight_within500km.median()))
    summary = dict(status="STATIC_CALENDAR_AND_CACHE_READINESS_AUDIT_COMPLETE_NOT_TIMING_RESULTS",
        crop_raw_rows=len(crop), valid_legacy_records=len(selected),
        cross_year_harvest_records=int(selected["Harvest.end"].lt(selected["Harvest.start"]).sum()),
        profiles=profiles, legacy_match_max_absolute_differences=differences,
        cropland_units=len(crop_units), recurrent_cropland_units=int(crop_units.recurrent_multi.sum()),
        footer_files_checked=len(footer_rows), fire_records_read=0,
        control_warning="control_distance_m is centroid distance, NOT distance to urban boundary; never use25000m to assign original two zones. Zone requires translated frozen annulus membership.",
        control_attributes="New control event caches lack ignition date and duration. Need bounded development-only attribute recovery plus pair-zone mapping before timing analysis; old release date caches forbidden.",
        decision="Submit precise daily-calendar design and source-support policy for author approval; do not compute enrichment yet")
    write_json(OUT/"summary.json", summary)
    for name, expected in {**protected, **fingerprints}.items():
        assert digest(ROOT/name) == expected, name
    write_json(OUT/"provenance.json", dict(script_sha256=digest(Path(__file__)),
        protected_files=protected, source_sha256=fingerprints,
        outputs={p.name:digest(p) for p in OUT.iterdir() if p.is_file() and p.name != "provenance.json"}))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
