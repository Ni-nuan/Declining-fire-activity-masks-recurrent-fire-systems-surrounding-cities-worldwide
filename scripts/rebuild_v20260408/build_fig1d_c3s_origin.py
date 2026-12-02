"""D v2: one C3S classification for ignition origins and landscape areas."""

import json
from pathlib import Path

import geopandas as gpd
import netCDF4
import numpy as np
import pandas as pd
import pyogrio
from affine import Affine
from shapely import contains_xy

from audit_fig1a_readiness import ROOT, digest
from audit_fig1d_landcover_compatibility import c3s_pathway, point_indices
from build_fig1c_development import verify_frozen
from build_fig1d_development import summarize, snapshot_year


OLD = ROOT / "outputs/rebuild_v20260408/05_fig1d_development"
OUT = OLD / "c3s_origin_v2"
A = OLD.parent / "02_fig1a_development"
SMOKE = OLD.parent / "01_smoke_2003"
FIRE = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
AREA = ROOT / "outputs/landcover_availability_normalization_pop1m/tables/landcover_area_by_pair_object_baseline.csv.gz"
YEARS = list(range(2003, 2023))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def classify_annual(year, city, control, geometry, areas, ids, assignment):
    # Keep the reviewed zero grid and density/eligibility rules. Only event
    # grouping changes; GFA categories in sources and in A/C remain untouched.
    if year not in YEARS:
        raise ValueError("Only development seasons permitted")
    frames = []
    for side, events in [("city", city), ("control", control)]:
        events = events.loc[events.pair_id.isin(ids)].copy()
        if side == "control" and assignment == "legacy_nearest_control":
            events = events.loc[events.legacy_nearest]
        if events.duplicated(["pair_id", "fire_ID"]).any():
            raise ValueError("Duplicate same-side event")
        tagged = pd.concat([events.assign(pathway="All landscapes"),
                            events.loc[events.c3s_pathway.isin(["Cropland", "Open vegetation"])].assign(
                                pathway=lambda x: x.c3s_pathway)], ignore_index=True)
        totals = tagged.groupby(["pair_id", "pathway"], as_index=False).agg(
            n_events=("fire_ID", "nunique"), event_area_km2=("size", "sum"))
        base = geometry.loc[geometry.object_type.eq(side) & geometry.pair_id.isin(ids),
                            ["pair_id", "polygon_area_km2"]].rename(columns={"polygon_area_km2": "denominator_km2"})
        base["pathway"] = "All landscapes"
        by_class = areas.loc[areas.baseline_year.eq(snapshot_year(year)) & areas.object_type.eq(side) &
                             areas.pathway.isin(["Cropland", "Open vegetation"]),
                             ["pair_id", "pathway", "pathway_area_km2"]].rename(columns={"pathway_area_km2": "denominator_km2"})
        panel = pd.concat([base, by_class], ignore_index=True).merge(totals, on=["pair_id", "pathway"],
                                                                 how="left", validate="one_to_one")
        panel[["n_events", "event_area_km2"]] = panel[["n_events", "event_area_km2"]].fillna(0)
        panel["object_type"], panel["year"], panel["assignment"] = side, year, assignment
        panel["eligible_side"] = panel.pathway.eq("All landscapes") | panel.denominator_km2.ge(25)
        for metric in ["n_events", "event_area_km2"]:
            panel[f"{metric}_density"] = panel[metric] / panel.denominator_km2.where(panel.denominator_km2.gt(0)) * 1000
        frames.append(panel)
    panel = pd.concat(frames, ignore_index=True)
    panel["common_eligible"] = panel.groupby(["pair_id", "year", "pathway"]).eligible_side.transform("all")
    return panel


def source_points(year, ids):
    if year not in YEARS:
        raise ValueError("Holdout reads prohibited")
    city_file = (SMOKE if year == 2003 else A / "years") / f"matched_events_{year}.parquet"
    control_file = OLD / "years" / f"control_matches_{year}.parquet"
    identity = {"city_cache_sha256": digest(city_file), "control_cache_sha256": digest(control_file)}
    checkpoint = OUT / "years" / f"source_points_{year}.parquet"
    receipt = checkpoint.with_suffix(".json")
    if checkpoint.exists() and receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if saved["inputs"] != identity or saved["sha256"] != digest(checkpoint):
            raise ValueError("Changed point checkpoint inputs")
        return pd.read_parquet(checkpoint)
    city = gpd.read_parquet(city_file, columns=["city_id", "fire_ID", "size", "landcover", "geometry"],
                            filters=[("city_id", "in", sorted(ids))]).rename(columns={"city_id": "pair_id"})
    if city.crs != "EPSG:4326":
        raise ValueError("City cache must contain WGS84 point geometries")
    city["sample_lon"], city["sample_lat"] = city.geometry.x, city.geometry.y
    city = pd.DataFrame(city.drop(columns="geometry"))
    city["object_type"], city["legacy_nearest"] = "city", True
    cached = pd.read_parquet(control_file, filters=[("pair_id", "in", sorted(ids))])
    source = f"/vsizip/{FIRE.as_posix()}/GFA_v20260408_ignitions_{year}.shp"
    # One minimal ID-to-FID read; only matched control FIDs then need geometries.
    registry = pyogrio.read_dataframe(source, columns=["fire_ID"], read_geometry=False,
                                     fid_as_index=True, use_arrow=True)
    selected = registry.loc[registry.fire_ID.isin(cached.fire_ID)].drop_duplicates("fire_ID")
    if set(selected.fire_ID) != set(cached.fire_ID):
        raise ValueError("Control event missing from unchanged raw source")
    raw = pyogrio.read_dataframe(source, columns=["fire_ID", "size", "landcover"],
                                fids=selected.index.to_numpy(), use_arrow=False)
    if raw.crs != "EPSG:4326" or raw.fire_ID.duplicated().any():
        raise ValueError("Invalid raw point identity/CRS")
    raw["sample_lon"], raw["sample_lat"] = raw.geometry.x, raw.geometry.y
    control = cached.merge(raw.drop(columns="geometry"), on="fire_ID", how="left", validate="many_to_one",
                            suffixes=("_cache", ""))
    if not np.allclose(control["size"], control.size_cache, rtol=0, atol=1e-9) or not control.landcover.eq(control.landcover_cache).all():
        raise ValueError("Raw control attributes differ from verified cache")
    control["object_type"] = "control"
    columns = ["pair_id", "fire_ID", "size", "landcover", "sample_lon", "sample_lat", "object_type", "legacy_nearest"]
    events = pd.concat([city[columns], control[columns]], ignore_index=True).rename(columns={"landcover": "gfa_landcover"})
    events["year"] = year
    if events.duplicated(["pair_id", "object_type", "fire_ID"]).any() or not np.isfinite(events[["sample_lon", "sample_lat", "size"]]).all().all():
        raise ValueError("Invalid point cache")
    events.to_parquet(checkpoint, index=False)
    write_json(receipt, {"year": year, "rows": len(events), "inputs": identity, "sha256": digest(checkpoint),
                         "actual_geometry_used": True, "raw_control_fids_read": len(raw)})
    print(f"{year}: recovered {len(raw):,} distinct control geometries; {len(events):,} paired event links", flush=True)
    return events


def sample_snapshot(events, polygons, snapshot):
    candidates = list((OLD / "compatibility_audit/local_nc_cache").glob(f"*{snapshot}*.nc"))
    if len(candidates) != 1:
        raise ValueError("Missing audited local C3S snapshot")
    with netCDF4.Dataset(candidates[0]) as dataset:
        lon, lat = np.asarray(dataset.variables["lon"][:]), np.asarray(dataset.variables["lat"][:])
        dx, dy = float(np.median(np.diff(lon))), float(np.median(np.diff(lat)))
        if dx <= 0 or dy >= 0:
            raise ValueError("Unexpected raster coordinate order")
        transform = Affine(dx, 0, lon[0]-dx/2, 0, dy, lat[0]-dy/2)
        variable = dataset.variables["lccs_class"]
        valid_codes = set(map(int, variable.flag_values))
        events = events.copy()
        events["c3s_code"] = 0
        for (pair, side), group in events.groupby(["pair_id", "object_type"]):
            polygon = polygons.loc[(pair, side), "geometry"]
            if not contains_xy(polygon, group.sample_lon.to_numpy(), group.sample_lat.to_numpy()).all():
                raise ValueError(f"Actual ignition geometry outside original membership: {pair}/{side}")
            rows, columns = point_indices(transform, group.sample_lon, group.sample_lat)
            r0, r1, c0, c1 = int(rows.min()), int(rows.max())+1, int(columns.min()), int(columns.max())+1
            if r0 < 0 or c0 < 0 or r1 > len(lat) or c1 > len(lon):
                raise ValueError("Point outside global C3S grid")
            local = np.ma.filled(variable[0, r0:r1, c0:c1], 0).astype(np.uint8)
            values = local[rows-r0, columns-c0]
            if not set(map(int, np.unique(values))) <= valid_codes:
                raise ValueError("Unrecognized C3S category; do not silently classify")
            events.loc[group.index, "c3s_code"] = values
        events["c3s_pathway"] = c3s_pathway(events.c3s_code)
    for year, group in events.groupby("year"):
        group.to_parquet(OUT / "years" / f"classified_events_{year}.parquet", index=False)
    print(f"C3S {snapshot}: classified {len(events):,} event links; unknown={events.c3s_pathway.eq('Unknown').sum():,}", flush=True)


def main():
    if (OUT / "provenance.json").exists():
        raise ValueError("Completed v2 exists; do not rerun without a new change")
    (OUT / "years").mkdir(exist_ok=True)
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    if contract["years"] != YEARS or contract["holdout_event_reads"]:
        raise ValueError("Invalid prospective contract")
    previous = json.loads((SMOKE / "provenance.json").read_text(encoding="utf-8"))
    if FIRE.stat().st_size != previous["archive_bytes"] or FIRE.stat().st_mtime_ns != previous["archive_mtime_ns"]:
        raise ValueError("Raw archive changed from verified input")
    frozen_dirs = [A, OLD.parent / "03_fig1b_development", OLD.parent / "04_fig1c_development"]
    for folder in frozen_dirs:
        verify_frozen(folder)
    protected = [ROOT / "inputs/checkpoints/original_manuscript.docx", ROOT / "inputs/checkpoints/original_reviewer_list.docx",
                 OLD / "original_scale_city_control_effects.csv", OLD / "development_city_control_annual_panel.parquet"]
    protected += [OLD / f"Fig1D_development_DRAFT.{ext}" for ext in ["png", "svg", "pdf", "tiff"]]
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in protected}
    controls = pd.read_csv(OLD / "reused_primary_control_locations.csv")
    ids = set(controls.city_id)
    if len(ids) != 302 or len(controls) != 302:
        raise ValueError("Fixed sample changed")
    geometry = gpd.read_parquet(OLD / "matched_annuli.parquet")
    geometry = geometry.loc[geometry.pair_id.isin(ids)].copy()
    polygons = geometry.to_crs("EPSG:4326").set_index(["pair_id", "object_type"])
    areas = pd.read_csv(AREA)
    for year in YEARS:
        source_points(year, ids)
    for snapshot in [2002, 2012, 2022]:
        selected_years = [year for year in YEARS if snapshot_year(year) == snapshot]
        points = pd.concat([pd.read_parquet(OUT / "years" / f"source_points_{year}.parquet") for year in selected_years], ignore_index=True)
        sample_snapshot(points, polygons, snapshot)
    panels, classification = [], []
    for year in YEARS:
        events = pd.read_parquet(OUT / "years" / f"classified_events_{year}.parquet")
        city, control = events.loc[events.object_type.eq("city")], events.loc[events.object_type.eq("control")]
        for assignment in ["pair_local_symmetric", "legacy_nearest_control"]:
            panels.append(classify_annual(year, city, control, geometry, areas, ids, assignment))
        counts = events.groupby(["year", "object_type", "c3s_pathway"], as_index=False).agg(
            n_events=("fire_ID", "size"), event_area_km2=("size", "sum"))
        if counts.n_events.sum() != len(events) or not np.isclose(counts.event_area_km2.sum(), events["size"].sum()):
            raise ValueError("Classification accounting does not close")
        classification.append(counts)
    panel = pd.concat(panels, ignore_index=True)
    old_panel = pd.read_parquet(OLD / "development_city_control_annual_panel.parquet")
    keys = ["year", "pair_id", "object_type", "pathway", "assignment"]
    for columns, selection in [(["denominator_km2", "eligible_side", "common_eligible"], None),
                               (["n_events", "event_area_km2", "n_events_density", "event_area_km2_density"], "All landscapes")]:
        old, new = old_panel, panel
        if selection:
            old, new = old.loc[old.pathway.eq(selection)], new.loc[new.pathway.eq(selection)]
        pd.testing.assert_frame_equal(old.set_index(keys)[columns].sort_index(), new.set_index(keys)[columns].sort_index(),
                                      check_dtype=False, rtol=1e-12, atol=1e-9)
    effects, pairs = summarize(panel)
    old_effects = pd.read_csv(OLD / "original_scale_city_control_effects.csv")
    index = ["assignment", "pathway", "metric"]
    pd.testing.assert_frame_equal(old_effects.loc[old_effects.pathway.eq("All landscapes")].set_index(index).sort_index(),
                                  effects.loc[effects.pathway.eq("All landscapes")].set_index(index).sort_index(),
                                  check_dtype=False, rtol=1e-11, atol=1e-10)
    panel.to_parquet(OUT / "development_city_control_annual_panel.parquet", index=False)
    pairs.to_csv(OUT / "original_scale_pair_means.csv", index=False)
    effects.to_csv(OUT / "original_scale_city_control_effects.csv", index=False)
    pd.concat(classification, ignore_index=True).to_csv(OUT / "classification_accounting.csv", index=False)
    for path in protected:
        if digest(path) != hashes[str(path.relative_to(ROOT))]:
            raise ValueError("Protected file changed")
    for folder in frozen_dirs:
        verify_frozen(folder)
    provenance = {"status": "D_V2_FOR_USER_REVIEW_NOT_FROZEN", "years": YEARS, "holdout_files_opened": [],
                  "script_sha256": digest(Path(__file__)), "contract_sha256": digest(OUT / "analysis_contract.json"),
                  "effects_sha256": digest(OUT / "original_scale_city_control_effects.csv"),
                  "geometry_sha256": digest(OLD / "matched_annuli.parquet"), "area_cache_sha256": digest(AREA),
                  "protected_files": hashes, "frozen_ABC_verified": True,
                  "annual_panel_rows": len(panel), "all_landscape_and_eligibility_closure": "PASS",
                  "classification": "Actual WGS84 ignition geometry, C3S origin class and same C3S class-area denominator",
                  "unchanged": "Sample, memberships, eligibility, zeros, ratio-of-arithmetic-means estimand, 5000 pair bootstrap, nearest-control sensitivity",
                  "changed": "Only the Cropland/Open vegetation event-grouping object/product, not A/C classifications",
                  "limits": contract["limits"]}
    write_json(OUT / "provenance.json", provenance)
    print(effects.loc[effects.assignment.eq("pair_local_symmetric"), ["pathway", "metric", "n_pairs", "percent_difference", "percent_ci_low", "percent_ci_high"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
