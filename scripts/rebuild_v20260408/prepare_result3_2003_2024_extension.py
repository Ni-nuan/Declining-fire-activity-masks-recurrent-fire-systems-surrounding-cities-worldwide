"""Register the authorized 22-season target and audit existing-cache readiness."""

import hashlib
import json
from pathlib import Path
import struct
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "26_result3_2003_2024_readiness"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def main():
    assert not OUT.exists(), "Do not overwrite extension readiness"
    old = BASE / "25_result3_spatial_grid"
    contract = json.loads((old / "analysis_contract.json").read_text(encoding="utf-8"))
    protected = {**contract["protected_files"], **json.loads((old / "delivery_addendum_manifest.json").read_text())}
    protected[str((old / "delivery_addendum_manifest.json").relative_to(ROOT))] = sha(old / "delivery_addendum_manifest.json")
    for path, expected in protected.items():
        assert sha(ROOT / path) == expected, path
    units_path = BASE / "04_fig1c_development/development_recurrence_units.csv"
    eligibility_path = BASE / "20_result2_recent_holdout/unit_year_eligibility.csv"
    units = pd.read_csv(units_path)
    fixed = units.loc[units.recurrent_multi, ["city_id", "zone", "pathway"]].copy()
    assert len(fixed) == 323 and not fixed.duplicated(["city_id", "zone"]).any()
    eligibility = pd.read_csv(eligibility_path)
    recent = eligibility.loc[eligibility.year.isin([2023, 2024])]
    qualified = recent.groupby(["city_id", "zone"]).agg(n_years=("year", "nunique"), both_eligible=("eligible", "all")).reset_index()
    fixed = fixed.merge(qualified, on=["city_id", "zone"], validate="one_to_one")
    fixed["included_in_22season_comparison"] = fixed.n_years.eq(2) & fixed.both_eligible
    included = fixed.loc[fixed.included_in_22season_comparison, ["city_id", "zone", "pathway"]]
    excluded = fixed.loc[~fixed.included_in_22season_comparison].copy()
    assert len(included) == 321 and len(excluded) == 2
    cache_paths = [BASE / "20_result2_recent_holdout" / f"matched_events_{year}.parquet" for year in [2023, 2024]]
    OUT.mkdir()
    save_json(OUT / "readiness_contract.json", dict(status="AUTHOR_CONFIRMED_2003_2024_TARGET_READINESS_ONLY",
        authorization="Author: 如果2025不完整至少我们要推进到2003-2024",
        frozen_identification="2003-2022 labels unchanged; no2023/24reselection or MFAD/risk redefinition",
        target_description_years=list(range(2003,2025)), target_validation_unchanged=[2023,2024],
        coverage_policy="Reuse all-candidate/all-positive-tile conservative endpoint eligibility; not pixel-completeness certification",
        allowed="Existing cohort/eligibility/verified recent matched caches; recent ZIP headers/PRJ only; no new fire outcome estimates",
        prohibited="No recent perimeter geometry/DBF attribute payloads,2025/2002payloads,downloads,old-module edits,threshold experiments orWord/Methods changes",
        protected_files=protected,
        source_files={str(path.relative_to(ROOT)):sha(path) for path in [units_path,eligibility_path,*cache_paths]},
        script_sha256=sha(Path(__file__))))
    fixed.to_csv(OUT / "full_identified_cohort_with_coverage.csv", index=False)
    included.to_csv(OUT / "common_22season_cohort.csv", index=False)
    excluded["reason"] = "Existing incompatible calendar encoding; excluded from extended common-cohort comparison only"
    excluded.to_csv(OUT / "excluded_from_extension_only.csv", index=False)
    development = pd.read_parquet(BASE / "24_result3_event_geometry_library/frozen_event_unit_links.parquet")
    common_links = development.merge(included, on=["city_id","zone","pathway"], validate="many_to_one")
    common_links.to_parquet(OUT / "same_cohort_development_links.parquet", index=False)
    recent_frames, workloads = [], []
    for year, path in zip([2023,2024], cache_paths):
        data = pd.read_parquet(path, columns=["year","fire_ID","city_id","zone","size","MODIS_tile"])
        selected = data.merge(included, on=["city_id","zone"], validate="many_to_one")
        assert selected.year.eq(year).all() and selected["size"].gt(0).all()
        assert not selected.duplicated(["year","fire_ID","city_id","zone"]).any()
        recent_frames.append(selected)
        workloads.append(dict(year=year, unit_event_links=len(selected), unique_event_keys=selected.fire_ID.nunique(),
                              active_units=len(selected[["city_id","zone"]].drop_duplicates())))
    links = pd.concat(recent_frames, ignore_index=True)
    links.to_parquet(OUT / "required_recent_event_links.parquet", index=False)
    links[["year","fire_ID"]].drop_duplicates().to_parquet(OUT / "required_recent_event_keys.parquet", index=False)
    pd.DataFrame(workloads).to_csv(OUT / "recent_workload.csv", index=False)
    headers = []
    archive_path = ROOT / "data/raw/gfa_v20260408_full/SHP_perimeters.zip"
    with zipfile.ZipFile(archive_path) as archive:
        for year in [2023,2024]:
            prefix = f"GFA_v20260408_perimeters_{year}"
            with archive.open(prefix+".dbf") as stream:
                head = stream.read(32)
                n = struct.unpack_from("<I",head,4)[0]
                hlen = struct.unpack_from("<H",head,8)[0]
                descriptors = stream.read(hlen-32)
                fields = [descriptors[i:i+11].split(b"\0")[0].decode("ascii") for i in range(0,len(descriptors)-1,32)]
            with archive.open(prefix+".shp") as stream:
                head = stream.read(100)
                shape_type = struct.unpack_from("<i",head,32)[0]
            with archive.open(prefix+".shx") as stream:
                index_header = stream.read(100)
            index_bytes = 2*struct.unpack_from(">i",index_header,24)[0]
            assert (index_bytes-100)//8 == n and "fire_ID" in fields and shape_type == 5
            prj = archive.read(prefix+".prj").decode("utf-8-sig")
            assert "WGS_1984" in prj or "WGS 84" in prj
            ignition_qa = json.loads((BASE / "20_result2_recent_holdout" / f"event_qa_{year}.json").read_text())
            assert n == ignition_qa["raw_records"]
            headers.append(dict(year=year, header_records=n, header_shape_type=shape_type,
                shx_count_matches=True, ignition_header_count_matches=True, fields=fields, prj=prj))
    save_json(OUT / "recent_perimeter_headers.json", headers)
    summary = dict(status="EXTENSION_COMMON_COHORT_AND_MATERIAL_HEADERS_READY_NO_NEW_SPATIAL_RESULTS",
        accepted_target_period=[2003,2024], fixed_identified_units=323, common_eligible_units=321,
        common_cities=int(included.city_id.nunique()), excluded_from_extension_only=2,
        common_development_links=len(common_links), common_development_event_keys=len(common_links[["year","fire_ID"]].drop_duplicates()),
        recent_workload=workloads, source_recent_geometry_records_read=0,
        threshold_experiments_run=False, original_discovery_or_validation_changed=False,
        weather_extension="Current weather supports2003-2022fireseasons only; new years need separate material/window readiness",
        scientific_next="Prospective balanced-window/frequency-spectrum specification, then selected recent perimeter identity/geometry audit; no blind reuse of new input repairs",
        protected_paths_unchanged=len(protected))
    for path, expected in protected.items():
        assert sha(ROOT / path) == expected, path
    save_json(OUT / "summary.json", summary)
    save_json(OUT / "delivery_manifest.json", {str(path.relative_to(ROOT)):sha(path) for path in OUT.iterdir() if path.is_file()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
