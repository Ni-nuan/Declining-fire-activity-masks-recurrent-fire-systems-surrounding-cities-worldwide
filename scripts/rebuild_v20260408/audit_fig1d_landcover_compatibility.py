"""Bounded D diagnostic; never refit effects or rewrite approved figure assets."""

import json
import shutil
import zipfile
from pathlib import Path

import geopandas as gpd
import netCDF4
import numpy as np
import pandas as pd
import pyogrio
from affine import Affine
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds, transform as window_transform
from shapely import contains_xy
from shapely.geometry import mapping

from audit_fig1a_readiness import ROOT, digest
from build_fig1c_development import verify_frozen
from build_fig1d_development import PATHWAY_MAP, snapshot_year


D = ROOT / "outputs/rebuild_v20260408/05_fig1d_development"
OUT = D / "compatibility_audit"
A = ROOT / "outputs/rebuild_v20260408/02_fig1a_development"
SMOKE = ROOT / "outputs/rebuild_v20260408/01_smoke_2003"
RAW = ROOT / "data/raw/c3s_land_cover"
FIRE = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
AREA_CACHE = ROOT / "outputs/landcover_availability_normalization_pop1m/tables/landcover_area_by_pair_object_baseline.csv.gz"
CROP = {10, 11, 12, 20, 30}
OPEN = {120, 121, 122, 130, 140, 150, 151, 152, 153, 180}
PAIRS = [1876, 7426, 2880]
YEARS = [2003, 2012, 2022]
RADIUS = 6_371_007.181


def c3s_pathway(values):
    values = np.asarray(values)
    result = np.full(values.shape, "Other", dtype=object)
    result[np.isin(values, list(CROP))] = "Cropland"
    result[np.isin(values, list(OPEN))] = "Open vegetation"
    result[values == 0] = "Unknown"
    return result


def point_indices(transform, longitude, latitude):
    columns = np.floor((np.asarray(longitude) - transform.c) / transform.a).astype(int)
    rows = np.floor((np.asarray(latitude) - transform.f) / transform.e).astype(int)
    return rows, columns


def row_area(transform, start, count):
    north = transform.f + np.arange(start, start + count) * transform.e
    south = north + transform.e
    return RADIUS**2 * np.deg2rad(abs(transform.a)) * np.abs(
        np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(south))) / 1e6


def selected_events(year, polygons):
    if year not in YEARS:
        raise ValueError("This audit only permits its three fixed development seasons")
    city_file = (SMOKE if year == 2003 else A / "years") / f"matched_events_{year}.parquet"
    city = pd.read_parquet(city_file, columns=["city_id", "fire_ID", "lat", "lon", "size", "landcover"],
                           filters=[("city_id", "in", PAIRS)]).rename(columns={"city_id": "pair_id"})
    city["object_type"] = "city"
    cached = pd.read_parquet(D / "years" / f"control_matches_{year}.parquet",
                             filters=[("pair_id", "in", PAIRS)])
    controls = []
    checks = []
    for polygon in polygons.loc[polygons.object_type.eq("control")].itertuples():
        expected = cached.loc[cached.pair_id.eq(polygon.pair_id)]
        source = f"/vsizip/{FIRE.as_posix()}/GFA_v20260408_ignitions_{year}.shp"
        raw = pyogrio.read_dataframe(source, columns=["fire_ID", "lat", "lon", "size", "landcover"],
                                    bbox=polygon.geometry.bounds, use_arrow=True).drop_duplicates()
        if raw.fire_ID.duplicated().any():
            raise ValueError("Conflicting raw event identities in local control source")
        observed = raw.loc[raw.fire_ID.isin(expected.fire_ID)].copy()
        joined = expected.merge(observed.drop(columns="geometry"), on="fire_ID", validate="one_to_one",
                                how="left", suffixes=("_cache", "_source"))
        if joined.lat.isna().any() or not np.allclose(joined.size_cache, joined.size_source, rtol=0, atol=1e-9):
            raise ValueError("Raw control event identity/area does not reproduce the cache")
        if not joined.landcover_cache.eq(joined.landcover_source).all():
            raise ValueError("Raw control category differs from cache")
        observed = pd.DataFrame(observed.drop(columns="geometry"))
        observed["pair_id"], observed["object_type"] = polygon.pair_id, "control"
        controls.append(observed)
        checks.append({"year": year, "pair_id": int(polygon.pair_id), "cached_control_events": len(expected),
                       "raw_control_events_verified": len(observed), "raw_local_bbox_rows": len(raw)})
    events = pd.concat([city, *controls], ignore_index=True)
    if events.duplicated(["pair_id", "object_type", "fire_ID"]).any():
        raise ValueError("Duplicate event within an audited pair and side")
    for polygon in polygons.itertuples():
        selected = events.loc[events.pair_id.eq(polygon.pair_id) & events.object_type.eq(polygon.object_type)]
        if not contains_xy(polygon.geometry, selected.lon.to_numpy(), selected.lat.to_numpy()).all():
            raise ValueError("Audited event outside its matched annulus")
    events["year"] = year
    events["gfa_pathway"] = events.landcover.map(PATHWAY_MAP).fillna("Other")
    print(f"{year}: verified {len(events)} city/control event links", flush=True)
    return events, checks


def extract_snapshot(year):
    archive = RAW / f"c3s_land_cover_{year}_global.zip"
    directory = OUT / "local_nc_cache"
    directory.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        members = [entry for entry in bundle.infolist() if entry.filename.endswith(".nc")]
        if len(members) != 1:
            raise ValueError("Expected exactly one land-cover NetCDF member")
        member = members[0]
        target = directory / Path(member.filename).name
        # Retain explicit local read caches; never delete raw files or earlier results.
        if target.exists():
            raise FileExistsError(f"Review existing extraction before reuse: {target.name}")
        print(f"{year}: extracting local NetCDF ({member.file_size / 1e9:.2f} GB)", flush=True)
        with bundle.open(member) as source, target.open("xb") as destination:
            shutil.copyfileobj(source, destination, length=16 * 1024 * 1024)
        if target.stat().st_size != member.file_size:
            raise ValueError("Incomplete NetCDF extraction")
        return target, {"archive": str(archive.relative_to(ROOT)), "archive_bytes": archive.stat().st_size,
                        "member": member.filename, "member_bytes": member.file_size,
                        "member_crc32": member.CRC, "extraction_crc_checked": True}


def sample_and_measure(dataset, polygons, events, baseline):
    lon = np.asarray(dataset.variables["lon"][:], dtype=float)
    lat = np.asarray(dataset.variables["lat"][:], dtype=float)
    dx, dy = float(np.median(np.diff(lon))), float(np.median(np.diff(lat)))
    if dx <= 0 or dy >= 0:
        raise ValueError("Unexpected raster coordinate order")
    transform = Affine(dx, 0, lon[0] - dx / 2, 0, dy, lat[0] - dy / 2)
    variable = dataset.variables["lccs_class"]
    area_rows, point_frames = [], []
    for polygon in polygons.itertuples():
        window = from_bounds(*polygon.geometry.bounds, transform=transform).round_offsets().round_lengths()
        window = window.intersection(Window(0, 0, len(lon), len(lat)))
        r, c, h, w = int(window.row_off), int(window.col_off), int(window.height), int(window.width)
        values = np.ma.filled(variable[0, r:r+h, c:c+w], 0).astype(np.uint8)
        inside = geometry_mask([mapping(polygon.geometry)], out_shape=values.shape,
                               transform=window_transform(window, transform), invert=True, all_touched=False)
        groups = c3s_pathway(values)
        weights = row_area(transform, r, h)[:, None]
        for pathway in ["Cropland", "Open vegetation", "Other"]:
            area_rows.append({"baseline_year": baseline, "pair_id": int(polygon.pair_id),
                              "object_type": polygon.object_type, "pathway": pathway,
                              "recomputed_area_km2": float(np.sum((inside & (groups == pathway)) * weights))})
        selected = events.loc[events.pair_id.eq(polygon.pair_id) & events.object_type.eq(polygon.object_type)].copy()
        rows, columns = point_indices(transform, selected.lon, selected.lat)
        if len(rows):
            r0, c0, r1, c1 = int(rows.min()), int(columns.min()), int(rows.max()) + 1, int(columns.max()) + 1
            if r0 < 0 or c0 < 0 or r1 > len(lat) or c1 > len(lon):
                raise ValueError("Point outside land-cover grid")
            local = np.ma.filled(variable[0, r0:r1, c0:c1], 0).astype(np.uint8)
            codes = local[rows-r0, columns-c0]
            selected["c3s_code"] = codes
            selected["c3s_pathway"] = c3s_pathway(codes)
        else:
            selected["c3s_code"], selected["c3s_pathway"] = [], []
        selected["baseline_year"] = baseline
        point_frames.append(selected)
    return pd.DataFrame(area_rows), pd.concat(point_frames, ignore_index=True)


def main():
    contract = json.loads((OUT / "audit_contract.json").read_text(encoding="utf-8"))
    if contract["pair_ids"] != PAIRS or contract["fire_seasons"] != YEARS:
        raise ValueError("Script and prospective audit contract differ")
    for directory in [A, A.parent / "03_fig1b_development", A.parent / "04_fig1c_development"]:
        verify_frozen(directory)
    protected = [D / "original_scale_city_control_effects.csv", ROOT / "inputs/checkpoints/original_manuscript.docx",
                 ROOT / "inputs/checkpoints/original_reviewer_list.docx"]
    fingerprints = {str(path.relative_to(ROOT)): digest(path) for path in protected}
    polygons = gpd.read_parquet(D / "matched_annuli.parquet").to_crs("EPSG:4326")
    polygons = polygons.loc[polygons.pair_id.isin(PAIRS)].copy()
    if len(polygons) != 6 or polygons.duplicated(["pair_id", "object_type"]).any():
        raise ValueError("Expected the six fixed diagnostic polygons")
    all_areas, all_points, source_checks, provenance = [], [], [], []
    for year in YEARS:
        events, checks = selected_events(year, polygons)
        source_checks.extend(checks)
        baseline = snapshot_year(year)
        target, entry = extract_snapshot(baseline)
        with netCDF4.Dataset(target) as dataset:
            areas, points = sample_and_measure(dataset, polygons, events, baseline)
        all_areas.append(areas)
        all_points.append(points)
        provenance.append(entry)
        print(f"{baseline}: recomputed six polygon denominators and sampled ignition points", flush=True)
    areas = pd.concat(all_areas, ignore_index=True)
    cached = pd.read_csv(AREA_CACHE)
    areas = areas.merge(cached[["baseline_year", "pair_id", "object_type", "pathway", "pathway_area_km2"]],
                        on=["baseline_year", "pair_id", "object_type", "pathway"], validate="one_to_one")
    areas["difference_km2"] = areas.recomputed_area_km2 - areas.pathway_area_km2
    areas["matches_cache"] = np.isclose(areas.recomputed_area_km2, areas.pathway_area_km2, rtol=1e-8, atol=1e-5)
    areas.to_csv(OUT / "independent_polygon_area_check.csv", index=False)
    if len(areas) != 54 or not areas.matches_cache.all():
        raise ValueError("Local raster denominator does not reproduce the historical cache; review before proceeding")
    points = pd.concat(all_points, ignore_index=True)
    points.to_parquet(OUT / "audited_event_points.parquet", index=False)
    grouping = ["year", "baseline_year", "pair_id", "object_type", "gfa_pathway", "c3s_pathway", "c3s_code"]
    matrix = points.groupby(grouping, as_index=False).agg(n_events=("fire_ID", "size"), event_area_km2=("size", "sum"))
    keys = ["year", "pair_id", "object_type", "gfa_pathway"]
    matrix["count_share_within_gfa_pathway"] = matrix.n_events / matrix.groupby(keys).n_events.transform("sum")
    matrix["area_share_within_gfa_pathway"] = matrix.event_area_km2 / matrix.groupby(keys).event_area_km2.transform("sum")
    matrix.to_csv(OUT / "gfa_c3s_point_crosswalk.csv", index=False)
    pd.DataFrame(source_checks).to_csv(OUT / "raw_control_identity_checks.csv", index=False)
    for path in protected:
        if digest(path) != fingerprints[str(path.relative_to(ROOT))]:
            raise ValueError("Protected source or effects changed")
    for directory in [A, A.parent / "03_fig1b_development", A.parent / "04_fig1c_development"]:
        verify_frozen(directory)
    summary = {"status": "BOUNDED_DIAGNOSTIC_COMPLETE_NOT_D_FROZEN", "pair_ids": PAIRS, "years": YEARS,
               "audited_event_links": len(points), "control_event_links_raw_verified": int(sum(x["raw_control_events_verified"] for x in source_checks)),
               "polygon_pathway_area_checks": len(areas), "max_absolute_area_difference_km2": float(areas.difference_km2.abs().max()),
               "unknown_c3s_points": int(points.c3s_pathway.eq("Unknown").sum()),
               "primary_effects_and_manuscripts_unchanged": fingerprints, "frozen_ABC_verified": True,
               "script_sha256": digest(Path(__file__)), "contract_sha256": digest(OUT / "audit_contract.json"),
               "source_archives": provenance, "holdout_reads": False,
               "interpretation": "Point cross-product agreement only; not perimeter composition, false-fire adjudication or representative accuracy. No refit or sample exclusions."}
    (OUT / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["status", "audited_event_links", "polygon_pathway_area_checks", "max_absolute_area_difference_km2"]}), flush=True)


if __name__ == "__main__":
    main()
