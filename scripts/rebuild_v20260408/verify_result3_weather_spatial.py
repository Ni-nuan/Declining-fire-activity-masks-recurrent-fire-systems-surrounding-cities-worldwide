"""Check weather weights against frozen annuli; retain static-missing coverage."""
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408/13_result3_weather_readiness"
OLD = ROOT / "outputs/multidimensional_fwi_robustness_pop1m"
KEYS = ["city_id","zone"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def main():
    target = BASE / "spatial_coverage_verification.json"
    assert not target.exists()
    contract = json.loads((BASE/"continuous_work_contract.json").read_text(encoding="utf-8"))
    assert any("Frozen geographic" in item for item in contract["current_verification_allowlist"])
    band_path = ROOT / "outputs/rebuild_v20260408/01_smoke_2003/working_city_subbands.parquet"
    weights_path = OLD / "cems025_city_zone_area_weights.parquet"
    bands = gpd.read_parquet(band_path,columns=[*KEYS,"geometry"])
    assert bands.geometry.is_valid.all()
    crs = pyogrio.read_info(ROOT/"data/interim/ghsl/GHS_UCDB_GLOBE_R2024A.gpkg",
        layer="GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A")["crs"]
    annuli = bands.to_crs(crs).dissolve(by=KEYS).reset_index()
    assert len(annuli) == 1048
    weights = pd.read_parquet(weights_path)
    points = weights[["lat_index","lon_index","latitude","longitude"]].drop_duplicates().sort_values(["lat_index","lon_index"]).reset_index(drop=True)
    points["point_id"] = points.index
    cells = gpd.GeoDataFrame(points,geometry=gpd.GeoSeries(shapely.box(
        points.longitude.to_numpy()-.125,points.latitude.to_numpy()-.125,
        points.longitude.to_numpy()+.125,points.latitude.to_numpy()+.125),crs="EPSG:4326")).to_crs(crs)
    joined = weights.merge(cells.drop(columns=["latitude","longitude"]),on=["lat_index","lon_index"],validate="many_to_one")
    joined = joined.merge(annuli.rename(columns={"geometry":"annulus_geometry"}),on=KEYS,validate="many_to_one")
    actual = shapely.area(shapely.intersection(joined.geometry.to_numpy(),joined.annulus_geometry.to_numpy()))/1e6
    difference = np.abs(actual-joined.intersection_km2.to_numpy())
    weight_tolerance = .001+1e-6*actual
    annuli["actual_annulus_km2"] = annuli.geometry.area/1e6
    totals = weights.groupby(KEYS,as_index=False).intersection_km2.sum()
    totals = totals.merge(annuli[[*KEYS,"actual_annulus_km2"]],on=KEYS,validate="one_to_one")
    closure = np.abs(totals.intersection_km2-totals.actual_annulus_km2)
    complete = np.ones(len(points),dtype=bool)
    missing = np.ones(len(points),dtype=bool)
    cached = np.load(OLD/"cems025_extracted_daily_fwi.npy",mmap_mode="r",allow_pickle=False)
    for start in range(0,len(cached),365):
        valid = np.isfinite(cached[start:start+365])
        complete &= valid.all(axis=0)
        missing &= (~valid).all(axis=0)
    points["all_days_valid"] = complete
    points["all_days_missing"] = missing
    points.loc[missing].to_csv(BASE/"all_days_missing_weather_points.csv",index=False)
    coverage = weights.merge(points[["lat_index","lon_index","all_days_valid","all_days_missing"]],on=["lat_index","lon_index"],validate="many_to_one")
    coverage["valid_area_km2"] = coverage.intersection_km2*coverage.all_days_valid
    coverage = coverage.groupby(KEYS,as_index=False).agg(total_grid_area_km2=("intersection_km2","sum"),valid_grid_area_km2=("valid_area_km2","sum"))
    coverage["valid_grid_area_fraction"] = coverage.valid_grid_area_km2/coverage.total_grid_area_km2
    coverage.to_csv(BASE/"unit_weather_static_coverage.csv",index=False)
    failures = dict(weight_differences=int((difference>weight_tolerance).sum()),
        area_closure_differences=int((closure>(.001+1e-6*totals.actual_annulus_km2)).sum()),
        intermittent_missing_points=int((~(complete|missing)).sum()))
    report = dict(status="SPATIAL_WEIGHTS_AND_STATIC_MASK_CHECKS_PASS" if not any(failures.values()) else "SPATIAL_OR_COVERAGE_REVIEW_REQUIRED",
        failures=failures,crs=crs,units=1048,weight_rows=len(weights),
        maximum_weight_difference_km2=float(difference.max()),maximum_total_area_difference_km2=float(closure.max()),
        area_tolerance="0.001km2 + 1e-6 * independently computed area",
        every_day_valid_points=int(complete.sum()),every_day_missing_points=int(missing.sum()),
        no_missing_values_replaced=True,
        valid_area_fraction=dict(minimum=float(coverage.valid_grid_area_fraction.min()),
            median=float(coverage.valid_grid_area_fraction.median()),
            below_90_percent=int((coverage.valid_grid_area_fraction<.9).sum()),
            no_valid_area=int(coverage.valid_grid_area_km2.eq(0).sum())),
        interpretation="Static missing points are consistent with a land-only weather product mask, not established as temporary observational gaps. No unit excluded; final coverage policy requires its own prespecified definition.",
        no_analysis="No fire outcomes, threshold fitting, annual weather aggregation or regression",
        fingerprints={str(p.relative_to(ROOT)):digest(p) for p in [band_path,weights_path]})
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
