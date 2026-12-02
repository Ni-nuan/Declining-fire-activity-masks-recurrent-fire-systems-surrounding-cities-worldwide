"""Adopt reviewed topology outputs into a traceable one-record-per-event library."""

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pyproj
import shapely

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
READY = BASE / "19_result3_spatial_readiness"
D1 = BASE / "21_result3_selected_perimeter_audit"
TRIAL = BASE / "23_result3_topology_trial"
OUT = BASE / "24_result3_event_geometry_library"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def main():
    assert not OUT.exists(), "Do not overwrite formal library"
    previous = json.loads((TRIAL / "analysis_contract.json").read_text(encoding="utf-8"))
    protected = {**previous["protected_files"], **json.loads((TRIAL / "delivery_addendum_manifest.json").read_text())}
    protected[str((TRIAL / "delivery_addendum_manifest.json").relative_to(ROOT))] = sha(TRIAL / "delivery_addendum_manifest.json")
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    keys = pd.read_parquet(READY / "required_development_event_keys.parquet")
    links = pd.read_parquet(READY / "required_development_event_links.parquet")
    assert len(keys) == 590916 and len(links) == 664122
    OUT.mkdir()
    (OUT / "years").mkdir()
    save_json(OUT / "analysis_contract.json", dict(status="AUTHOR_ACCEPTED_NORMALIZATION_FORMAL_EVENT_LIBRARY_BUILD",
        authorization="Direct author 继续 after accepting reviewed trial and proposal for formal event library then D2",
        input_policy="Adopt existing reviewed bytes only; no make_valid rerun, new repairs, raw archive or holdout reads",
        rules=["Valid originals unchanged", "Adopt reviewed linework bytes for invalid originals",
               "Reference lowest FID once for1528same-geometry duplicate groups; retain allFIDlineage",
               "Adopt reviewed full union for4fragmentevents; frozen source size once"],
        expected_events=590916, expected_frozen_unit_links=664122, expected_source_geometry_records=592448,
        crs_wgs84="EPSG:4326", crs_projected="ESRI:54009", protected_files=protected,
        script_sha256=sha(Path(__file__))))
    transformer = pyproj.Transformer.from_crs(4326, "ESRI:54009", always_xy=True)
    unions = pd.read_parquet(TRIAL / "fragment_combination_candidates.parquet").set_index(["year", "fire_ID"])
    all_registry, workload = [], []
    for year in range(2003, 2023):
        source = pd.read_parquet(D1 / "years" / f"selected_perimeters_{year}.parquet",
            columns=["fire_ID", "fid", "source_size", "wkb", "issues"]).sort_values(["fire_ID", "fid"])
        trial = pd.read_parquet(TRIAL / "years" / f"trial_{year}.parquet",
            columns=["fid", "candidate_wkb", "repair_applied"]).set_index("fid")
        normalized = {int(fid):row.candidate_wkb for fid, row in trial.iterrows()}
        rows = []
        for fire_id, group in source.groupby("fire_ID", sort=True):
            fids = group.fid.tolist()
            assert group.source_size.nunique() == 1
            if (year, fire_id) in unions.index:
                union = unions.loc[(year, fire_id)]
                assert union.union_valid and union.projected_union_valid
                assert fids == list(map(int, union.source_fids.split("|")))
                wkb, rule = union.candidate_wkb, "REVIEWED_FRAGMENT_UNION"
            else:
                choices = [normalized.get(row.fid, row.wkb) for row in group.itertuples(index=False)]
                assert all(value == choices[0] for value in choices), (year, fire_id)
                wkb = choices[0]
                rule = "REVIEWED_LINEWORK" if group.issues.ne("").any() else "UNCHANGED_VALID_ORIGINAL"
            rows.append(dict(year=year, fire_ID=int(fire_id), source_size=float(group.source_size.iloc[0]),
                source_fids="|".join(map(str, fids)), source_record_count=len(fids),
                effective_referenced_fids="|".join(map(str, fids)) if rule == "REVIEWED_FRAGMENT_UNION" else str(fids[0]),
                geometry_rule=rule, wgs84_wkb=bytes(wkb)))
        frame = pd.DataFrame(rows)
        geometries = shapely.from_wkb(frame.wgs84_wkb.to_numpy())
        assert shapely.is_valid(geometries).all() and not shapely.is_empty(geometries).any()
        projected = shapely.transform(geometries, transformer.transform, interleaved=False)
        assert shapely.is_valid(projected).all() and not shapely.is_empty(projected).any()
        assert np.isfinite(shapely.get_coordinates(projected)).all()
        area = shapely.area(projected)
        assert np.isfinite(area).all() and (area > 0).all()
        frame["projected_wkb"] = shapely.to_wkb(projected, byte_order=1)
        frame["projected_area_m2"] = area
        frame["geometry_type"] = [geometry.geom_type for geometry in geometries]
        bounds = shapely.bounds(projected)
        potential = (np.floor(bounds[:,2]/2500)-np.floor(bounds[:,0]/2500)+1) * (np.floor(bounds[:,3]/2500)-np.floor(bounds[:,1]/2500)+1)
        frame["base_grid_candidate_cells"] = potential.astype(np.int64)
        frame.to_parquet(OUT / "years" / f"event_geometries_{year}.parquet", index=False)
        all_registry.append(frame.drop(columns=["wgs84_wkb", "projected_wkb"]))
        workload.append(dict(year=year, events=len(frame), candidate_bbox_cells=int(potential.sum()), max_event_bbox_cells=int(potential.max())))
        print(json.dumps(workload[-1]), flush=True)
    registry = pd.concat(all_registry, ignore_index=True)
    assert not registry.duplicated(["year", "fire_ID"]).any()
    pd.testing.assert_frame_equal(registry[["year", "fire_ID"]].sort_values(["year", "fire_ID"]).reset_index(drop=True),
        keys.sort_values(["year", "fire_ID"]).reset_index(drop=True), check_dtype=False)
    assert registry.source_record_count.sum() == 592448
    joined = links.merge(registry[["year", "fire_ID", "source_size"]], on=["year", "fire_ID"], validate="many_to_one")
    assert len(joined) == 664122 and joined.source_size.eq(joined["size"]).all()
    registry.to_parquet(OUT / "event_registry.parquet", index=False)
    pd.DataFrame(workload).to_csv(OUT / "grid_workload.csv", index=False)
    shutil.copyfile(READY / "required_development_event_links.parquet", OUT / "frozen_event_unit_links.parquet")
    assert sha(OUT / "frozen_event_unit_links.parquet") == sha(READY / "required_development_event_links.parquet")
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    summary = dict(status="FORMAL_ACCEPTED_EVENT_LIBRARY_BUILT_PENDING_INDEPENDENT_VERIFICATION",
        event_keys=len(registry), frozen_unit_links=len(joined), units=len(joined[["city_id", "zone"]].drop_duplicates()),
        cities=int(joined.city_id.nunique()), source_geometry_records=int(registry.source_record_count.sum()),
        geometry_rules=registry.geometry_rule.value_counts().to_dict(), geometry_types=registry.geometry_type.value_counts().to_dict(),
        duplicate_reference_copies_not_recounted=1528, fragment_groups_combined=4,
        source_size_mismatches=0, projected_invalid=0, raw_source_changes=False,
        grid_bbox_candidates=int(registry.base_grid_candidate_cells.sum()), max_event_bbox_candidates=int(registry.base_grid_candidate_cells.max()),
        protected_paths_unchanged=len(protected), D2_started=False)
    save_json(OUT / "summary.json", summary)
    save_json(OUT / "delivery_manifest.json", {str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob("*") if p.is_file()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
