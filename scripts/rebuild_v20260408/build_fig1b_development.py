"""Rebuild P020's ignition-classified, event-area-weighted WUI comparison."""

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

from audit_fig1a_readiness import ROOT, CODE, GHSL, digest
from smoke_test_2003 import load_cities_and_bands


OUT = ROOT / "outputs/rebuild_v20260408/03_fig1b_development"
SMOKE = ROOT / "outputs/rebuild_v20260408/01_smoke_2003"
FIG1A = ROOT / "outputs/rebuild_v20260408/02_fig1a_development"
ARCHIVE = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
WUI = ROOT / "data/raw/global_wui_zenodo"
YEARS = list(range(2003, 2023))
CONTINENTS = ["AF", "AS", "EU", "NA", "OC", "SA"]
SCOPES = [("0–2.4 km", 2400), ("0–4.8 km", 4800), ("0–10 km", 10000)]
NEAR_BANDS = ["wui_0_2p4km", "wui_2p4_4p8km", "periurban_4p8_10km"]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def build_bands():
    cities, _, _ = load_cities_and_bands()
    path = CODE / "scripts/main_distance_gradient_analysis.py"
    spec = importlib.util.spec_from_file_location("legacy_near_edge_geometry", path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    bands = legacy.make_city_bands(cities)
    bands = bands.loc[bands.band.isin(NEAR_BANDS)].copy()
    if len(bands) != 1572 or not bands.geometry.is_valid.all():
        raise ValueError("Invalid near-edge sub-bands")
    # Only static region metadata are reused; no historical fire outcomes enter.
    regions = pd.read_csv(
        ROOT / "outputs/full_sample_reference_redesign_pop1m/full_sample_annual_panel_active_fire_median.csv.gz",
        usecols=["city_id", "region"],
    ).drop_duplicates()
    if regions.city_id.duplicated().any():
        raise ValueError("Ambiguous static region metadata")
    bands = bands.merge(regions, on="city_id", how="left", validate="many_to_one")
    if bands.region.isna().any():
        raise ValueError("Missing static region metadata")
    return cities, bands


def match_year(year, bands, verified):
    if year not in YEARS:
        raise ValueError("Only development fire seasons may be opened")
    source = f"/vsizip/{ARCHIVE.as_posix()}/GFA_v20260408_ignitions_{year}.shp"
    events = pyogrio.read_dataframe(source, columns=["fire_ID", "lat", "lon", "size"], use_arrow=True)
    # Full-field duplicate identity was already checked in the unchanged archive.
    if len(events) != verified["raw_event_rows"]:
        raise ValueError(f"Source row count changed in {year}")
    events = events.drop_duplicates()
    if events.fire_ID.duplicated().any() or len(events) != verified["unique_event_ids"]:
        raise ValueError(f"Event identity differs from the verified development run in {year}")
    if events.crs != "EPSG:4326":
        raise ValueError("Unexpected ignition CRS")
    joined = gpd.sjoin(events, bands[["city_id", "band", "outer_m", "country", "region", "geometry"]],
                       how="inner", predicate="within").drop(columns="index_right")
    if joined.duplicated(["city_id", "fire_ID"]).any():
        raise ValueError("Same-city near-edge sub-bands overlap at an ignition")
    joined["year"] = year
    difference = max((joined.geometry.x - joined.lon).abs().max(),
                     (joined.geometry.y - joined.lat).abs().max())
    qa = {"year": year, "raw_event_rows": int(verified["raw_event_rows"]),
          "near_edge_city_links": len(joined), "unique_near_edge_events": int(joined.fire_ID.nunique()),
          "coordinate_max_difference_degrees": float(difference),
          "duplicate_identity_reused_from_verified_unchanged_source": True,
          "holdout_records_read": False}
    return pd.DataFrame(joined.drop(columns="geometry")), qa


def continent_order(country, region):
    if "Africa" in region: return ["AF"]
    if "Asia" in region: return ["AS"]
    if "Europe" in region: return ["EU"]
    if "Northern America" in region: return ["NA"]
    if "Australia" in region or "Oceania" in region: return ["OC"]
    if "Latin America" in region or "Caribbean" in region:
        if country in {"Mexico", "Honduras", "Guatemala", "Nicaragua", "Cuba", "Dominican Republic", "Haiti"}:
            return ["NA", "SA"]
        return ["SA", "NA"]
    return CONTINENTS


def sample_archive(points, continent):
    """Same nearest pixel as the VRT; batch reads by source tile, not by point."""
    archive = WUI / f"{continent}.zip"
    vrt_name = f"{continent}/mosaic/WUI.vrt"
    with ZipFile(archive) as zipped:
        xml = ET.fromstring(zipped.read(vrt_name))
    vrt_uri = f"/vsizip/{archive.as_posix()}/{vrt_name}"
    result = np.full(len(points), 255, dtype=np.int16)
    with rasterio.open(vrt_uri) as vrt:
        transformer = Transformer.from_crs("EPSG:4326", vrt.crs, always_xy=True)
        x, y = transformer.transform(points.lon.to_numpy(), points.lat.to_numpy())
        rows, cols = rasterio.transform.rowcol(vrt.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        checked, seen = [], set()
        for source in xml.findall("./VRTRasterBand/ComplexSource"):
            dst = source.find("DstRect").attrib
            r0, c0 = int(dst["yOff"]), int(dst["xOff"])
            height, width = int(dst["ySize"]), int(dst["xSize"])
            key = (r0, c0)
            if key in seen:
                raise ValueError("Overlapping VRT source tile origins require review")
            seen.add(key)
            indices = np.flatnonzero((rows >= r0) & (rows < r0 + height) & (cols >= c0) & (cols < c0 + width))
            if not len(indices):
                continue
            src = source.find("SrcRect").attrib
            if int(src["xSize"]) != width or int(src["ySize"]) != height:
                raise ValueError("Unexpected VRT resampling; batch pixel equivalence is not established")
            local_rows = rows[indices] - r0 + int(src["yOff"])
            local_cols = cols[indices] - c0 + int(src["xOff"])
            tile_name = source.find("SourceFilename").text.replace("../", f"{continent}/", 1)
            tile_uri = f"/vsizip/{archive.as_posix()}/{tile_name}"
            lo_r, hi_r, lo_c, hi_c = int(local_rows.min()), int(local_rows.max()), int(local_cols.min()), int(local_cols.max())
            with rasterio.open(tile_uri) as tile:
                pixels = tile.read(1, window=Window(lo_c, lo_r, hi_c - lo_c + 1, hi_r - lo_r + 1))
            result[indices] = pixels[local_rows - lo_r, local_cols - lo_c]
            if len(checked) < 24:
                checked.extend(indices[:min(3, 24 - len(checked))].tolist())
        if checked:
            direct = np.array([value[0] for value in vrt.sample([(x[i], y[i]) for i in checked])])
            if not np.array_equal(direct, result[checked]):
                raise ValueError("Batched raster lookup disagrees with original VRT sampling")
    print(f"{continent}: sampled {len(points):,} locations; {len(checked)} direct-VRT checks passed", flush=True)
    return result, len(checked)


def classify_locations(events):
    locations = events[["lon", "lat", "country", "region"]].drop_duplicates(["lon", "lat"]).reset_index(drop=True)
    orders = [continent_order(str(row.country), str(row.region)) for row in locations.itertuples()]
    for order in orders:
        order.extend(c for c in CONTINENTS if c not in order)
    locations["wui_class"] = 255
    locations["wui_archive"] = ""
    direct_checks = 0
    for attempt in range(6):
        pending = ~locations.wui_class.between(1, 8)
        if not pending.any():
            break
        for continent in CONTINENTS:
            idx = [i for i in locations.index[pending] if orders[i][attempt] == continent]
            if not idx:
                continue
            values, count = sample_archive(locations.loc[idx], continent)
            direct_checks += count
            valid = (values >= 1) & (values <= 8)
            hit = np.asarray(idx)[valid]
            locations.loc[hit, "wui_class"] = values[valid]
            locations.loc[hit, "wui_archive"] = continent
    return locations, direct_checks


def summarize(events):
    if not events.year.isin(YEARS).all() or events.duplicated(["year", "fire_ID", "city_id"]).any():
        raise ValueError("Invalid period or duplicate event-city key")
    if (not events.distance_to_core_m.between(0, 10000).all() or
            not (events["size"] > 0).all()):
        raise ValueError("Invalid distance band or event size")
    formal = events.wui_class.isin([1, 2, 3, 4])
    valid = events.wui_class.between(1, 8)
    total_formal = events.loc[formal, "size"].sum()
    total_unknown = events.loc[~valid, "size"].sum()
    if total_formal <= 0:
        raise ValueError("No classified formal-WUI extent in the 10-km domain")
    rows = []
    for label, distance in SCOPES:
        selected = events.distance_to_core_m <= distance
        numerator = events.loc[selected & formal, "size"].sum()
        total = events.loc[selected, "size"].sum()
        classified = events.loc[selected & valid, "size"].sum()
        if total <= 0:
            raise ValueError("Empty band denominator")
        rows.append({"scope": label, "outer_m": distance,
                     "formal_wui_extent_in_band_km2": numerator,
                     "formal_wui_extent_within10_km2": total_formal,
                     "all_extent_in_band_km2": total,
                     "classified_extent_in_band_km2": classified,
                     "unclassified_extent_in_band_km2": total - classified,
                     "formal_wui_extent_captured": numerator / total_formal,
                     "band_extent_from_formal_wui": numerator / total,
                     "valid_only_band_extent_from_formal_wui": numerator / classified,
                     "capture_unknown_lower_bound": numerator / (total_formal + total_unknown - (total - classified)),
                     "capture_unknown_upper_bound": (numerator + total - classified) / (total_formal + total - classified),
                     "band_unknown_upper_bound": (numerator + total - classified) / total,
                     "valid_wui_pixel_link_share": float(valid[selected].mean()),
                     "valid_wui_pixel_extent_share": classified / total,
                     "city_event_links": int(selected.sum()),
                     "unique_events": len(events.loc[selected, ["year", "fire_ID"]].drop_duplicates())})
    return pd.DataFrame(rows)


def exact_distance_domain(events, bands):
    """Preserve P7's actual-distance cutoffs, including buffer-edge candidates."""
    cities, _, _ = load_cities_and_bands()
    cores = cities.to_crs("EPSG:4326").to_crs("ESRI:54009").set_index("city_id").geometry
    metadata = bands[["city_id", "country", "region"]].drop_duplicates("city_id")
    frames = []
    # A few points in the approximate 10–25 km buffer ring are actually <=10 km.
    # The frozen A caches are read only as candidate geometry, never changed.
    for year in YEARS:
        path = (SMOKE / "matched_events_2003.parquet" if year == 2003 else
                FIG1A / "years" / f"matched_events_{year}.parquet")
        outer = gpd.read_parquet(path, columns=["year", "fire_ID", "size", "lat", "lon", "city_id", "band", "geometry"])
        outer = outer.loc[outer.band.eq("periurban_10_25km")].copy()
        projected = outer.to_crs("ESRI:54009").reset_index(drop=True)
        projected["distance_to_core_m"] = np.nan
        for city_id, indices in projected.groupby("city_id", sort=False).groups.items():
            projected.loc[indices, "distance_to_core_m"] = projected.loc[indices].geometry.distance(cores.loc[city_id])
        selected = pd.DataFrame(projected.loc[projected.distance_to_core_m.le(10000)].drop(columns="geometry"))
        selected["outer_m"] = 25000
        frames.append(selected.merge(metadata, on="city_id", validate="many_to_one"))
    projected = gpd.GeoDataFrame(events.copy(), geometry=gpd.points_from_xy(events.lon, events.lat), crs="EPSG:4326").to_crs("ESRI:54009")
    projected["distance_to_core_m"] = np.nan
    for city_id, indices in projected.groupby("city_id", sort=False).groups.items():
        projected.loc[indices, "distance_to_core_m"] = projected.loc[indices].geometry.distance(cores.loc[city_id])
    near = pd.DataFrame(projected.drop(columns="geometry"))
    excluded = int(near.distance_to_core_m.gt(10000).sum())
    near = near.loc[near.distance_to_core_m.le(10000)]
    added = pd.concat(frames, ignore_index=True)
    result = pd.concat([near, added], ignore_index=True)
    if result.duplicated(["year", "fire_ID", "city_id"]).any():
        raise ValueError("Duplicate key in exact-distance comparison domain")
    qa = {"buffer_band_links": len(events), "added_10_25km_band_links_with_distance_le10km": len(added),
          "excluded_inner_band_links_with_distance_gt10km": excluded,
          "within10_distance_checked_links": len(result),
          "near_edge_scope_reassignments": {label: int(((near.outer_m.le(limit)) != (near.distance_to_core_m.le(limit))).sum())
                                            for label, limit in SCOPES}}
    return result, qa


def main():
    if (OUT / "figure_freeze_manifest.json").exists():
        raise ValueError("Fig.1B is frozen; explicit authorization is required before recomputation")
    (OUT / "years").mkdir(parents=True, exist_ok=True)
    original = json.loads((SMOKE / "provenance.json").read_text(encoding="utf-8"))
    if digest(GHSL) != original["ghsl_sha256"]:
        raise ValueError("City source changed since the verified cohort run")
    if (ARCHIVE.stat().st_size != original["archive_bytes"] or
            ARCHIVE.stat().st_mtime_ns != original["archive_mtime_ns"]):
        raise ValueError("Ignition archive changed since the verified development run")
    manifest = pd.read_csv(WUI / "global_wui_zenodo_manifest.csv")
    for continent in CONTINENTS:
        expected = manifest.loc[manifest.file == f"{continent}.zip", "expected_size"].item()
        if (WUI / f"{continent}.zip").stat().st_size != expected:
            raise ValueError("WUI archive size differs from source manifest")
    freeze_path = FIG1A / "figure_freeze_manifest.json"
    freeze_hash = digest(freeze_path)
    if not (OUT / "working_near_edge_subbands.parquet").exists():
        print("Reusing original city geometry rules for three near-edge sub-bands", flush=True)
        _, bands = build_bands()
        bands.to_parquet(OUT / "working_near_edge_subbands.parquet", index=False)
    else:
        bands = gpd.read_parquet(OUT / "working_near_edge_subbands.parquet")
    verified = pd.read_csv(FIG1A / "annual_quality_summary.csv").set_index("year")
    frames, checks = [], []
    for year in YEARS:
        checkpoint = OUT / "years" / f"near_edge_events_{year}.parquet"
        qa_path = OUT / "years" / f"qa_{year}.json"
        if checkpoint.exists() and qa_path.exists():
            frame = pd.read_parquet(checkpoint)
            qa = json.loads(qa_path.read_text(encoding="utf-8"))
        else:
            frame, qa = match_year(year, bands, verified.loc[year])
            frame.to_parquet(checkpoint, index=False)
            write_json(qa_path, qa)
        frames.append(frame)
        checks.append(qa)
        print(f"{year}: {len(frame):,} near-edge links", flush=True)
    events = pd.concat(frames, ignore_index=True)
    if any(qa["coordinate_max_difference_degrees"] != 0 for qa in checks):
        raise ValueError("Rounded coordinates differ from geometry; preserve geometry before distance evaluation")
    distance_cache = OUT / "exact_distance_events.parquet"
    if distance_cache.exists():
        events = pd.read_parquet(distance_cache)
        distance_qa = json.loads((OUT / "distance_qa.json").read_text(encoding="utf-8"))
    else:
        print("Applying original actual-distance thresholds at buffer boundaries", flush=True)
        events, distance_qa = exact_distance_domain(events, bands)
        events.to_parquet(distance_cache, index=False)
        write_json(OUT / "distance_qa.json", distance_qa)
    location_path = OUT / "wui_location_classification.parquet"
    if location_path.exists():
        locations = pd.read_parquet(location_path)
        direct_checks = json.loads((OUT / "raster_qa.json").read_text())["direct_vrt_checks"]
        missing = events.merge(locations[["lon", "lat"]], on=["lon", "lat"], how="left", indicator=True)
        missing = missing.loc[missing._merge.eq("left_only")].drop(columns="_merge")
        if len(missing):
            extra, count = classify_locations(missing)
            direct_checks += count
            locations = pd.concat([locations, extra], ignore_index=True)
            locations.to_parquet(location_path, index=False)
            write_json(OUT / "raster_qa.json", {"direct_vrt_checks": direct_checks})
    else:
        locations, direct_checks = classify_locations(events)
        locations.to_parquet(location_path, index=False)
        write_json(OUT / "raster_qa.json", {"direct_vrt_checks": direct_checks})
    events = events.merge(locations[["lon", "lat", "wui_class", "wui_archive"]],
                          on=["lon", "lat"], how="left", validate="many_to_one")
    if events.wui_class.isna().any():
        raise ValueError("Raster cache lacks event locations")
    summary = summarize(events)
    events.to_parquet(OUT / "near_edge_event_wui_classification.parquet", index=False)
    summary.to_csv(OUT / "fire_extent_wui_concordance.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "annual_matching_qa.csv", index=False)
    class_qa = events.groupby("wui_class").agg(city_event_links=("fire_ID", "size"), extent_km2=("size", "sum"))
    class_qa.to_csv(OUT / "wui_class_coverage.csv")
    if digest(freeze_path) != freeze_hash:
        raise ValueError("Frozen Fig.1A manifest changed")
    provenance = {"completed_at_utc": datetime.now(timezone.utc).isoformat(),
                  "status": "DEVELOPMENT_FIG1B_COMPUTED_FOR_REVIEW", "years": YEARS,
                  "holdout_files_opened": [], "script_sha256": digest(Path(__file__)),
                  "legacy_geometry_sha256": digest(CODE / "scripts/main_distance_gradient_analysis.py"),
                  "bands_sha256": digest(OUT / "working_near_edge_subbands.parquet"),
                  "ghsl_sha256": original["ghsl_sha256"],
                  "summary_sha256": digest(OUT / "fire_extent_wui_concordance.csv"),
                  "event_table_sha256": digest(OUT / "near_edge_event_wui_classification.parquet"),
                  "location_table_sha256": digest(location_path),
                  "reused_development_identity_qa_sha256": digest(FIG1A / "annual_quality_summary.csv"),
                  "source_ignition_md5_from_readiness": original["archive_md5_from_readiness"],
                  "wui_dataset": "https://zenodo.org/records/7941460", "wui_reference_period": "ca. 2020",
                  "wui_manifest_sha256": digest(WUI / "global_wui_zenodo_manifest.csv"),
                  "wui_checksums": "Historical verified MD5; current sizes and accessed tile reads checked, not a fresh full-archive MD5",
                  "wui_archive_stats": {c: {"bytes": (WUI / f"{c}.zip").stat().st_size,
                                            "mtime_ns": (WUI / f"{c}.zip").stat().st_mtime_ns} for c in CONTINENTS},
                  "direct_vrt_checks": direct_checks,
                  "distance_rule": "Original WGS84 ignition geometry to ESRI:54009 city core distance, <=2400/4800/10000 m; buffer bands only select candidates",
                  "distance_qa": distance_qa,
                  "classification": "Nearest pixel at original rounded lon/lat attributes, formal classes 1-4; valid non-WUI 5-8; all other values unresolved",
                  "estimand": "Complete final event area attributed by ignition class and city link; not perimeter-WUI intersection area",
                  "unknown_handling": "Reported separately; original all-event denominator retained, plus valid-only sensitivity",
                  "city_links": len(events), "unique_events": len(events[["year", "fire_ID"]].drop_duplicates()),
                  "unique_locations": len(locations), "fig1a_freeze_manifest_sha256_unchanged": freeze_hash,
                  "landcover_exclusions": False, "quality_status": "Input authenticity/local completeness not yet certified"}
    write_json(OUT / "provenance.json", provenance)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
