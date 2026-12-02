"""Author-approved all-record linework trial, never formal D2 input acceptance."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.geometry import GeometryCollection

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
D1 = BASE / "21_result3_selected_perimeter_audit"
IDENTITY = BASE / "22_result3_perimeter_identity_review"
OUT = BASE / "23_result3_topology_trial"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def leaves(geom):
    """Traverse every component, never select polygon-only content."""
    if hasattr(geom, "geoms"):
        for component in geom.geoms:
            yield from leaves(component)
    else:
        yield geom


def component_types(geom):
    types = Counter([geom.geom_type])
    if hasattr(geom, "geoms"):
        for component in geom.geoms:
            types.update(component_types(component))
    return types


def linework(geom):
    parts = [part.boundary if part.geom_type == "Polygon" else part for part in leaves(geom)]
    return GeometryCollection(parts)


def unique_vertices(geom):
    xy = np.asarray(shapely.get_coordinates(geom), dtype="<f8")
    return set(map(tuple, xy.tolist()))


def trial_record(wkb, transformer):
    original = shapely.from_wkb(wkb)
    applied = not original.is_valid
    candidate = shapely.make_valid(original, method="linework", keep_collapsed=True) if applied else original
    after_wkb = bytes(shapely.to_wkb(candidate, byte_order=1)) if applied else bytes(wkb)
    before_projected = shapely.transform(original, transformer.transform, interleaved=False)
    after_projected = shapely.transform(candidate, transformer.transform, interleaved=False)
    before_area, after_area = float(before_projected.area), float(after_projected.area)
    delta = after_area - before_area
    threshold = max(0.01, 1e-8 * abs(before_area))
    before_vertices, after_vertices = unique_vertices(original), unique_vertices(candidate)
    topology = component_types(candidate)
    parts = list(leaves(candidate))
    coords = shapely.get_coordinates(after_projected)
    bounds = list(candidate.bounds)
    bounds_change = float(np.max(np.abs(np.asarray(original.bounds) - np.asarray(bounds)))) if bounds else None
    distance = float(shapely.hausdorff_distance(linework(before_projected), linework(after_projected), densify=0.25))
    result = dict(repair_applied=applied, before_type=original.geom_type, after_type=candidate.geom_type,
        before_valid=bool(original.is_valid), after_valid=bool(candidate.is_valid),
        after_valid_reason=shapely.is_valid_reason(candidate),
        projected_valid=bool(after_projected.is_valid), projected_reason=shapely.is_valid_reason(after_projected),
        empty=bool(candidate.is_empty), finite_projected_coordinates=bool(np.isfinite(coords).all()),
        geometry_area_before_m2=before_area, geometry_area_after_m2=after_area,
        area_delta_m2=delta, absolute_area_delta_m2=abs(delta), area_numeric_flag=abs(delta) > threshold,
        relative_area_delta=delta / before_area if before_area else None,
        bbox_max_change_degrees=bounds_change,
        unique_vertices_before=len(before_vertices), unique_vertices_after=len(after_vertices),
        original_vertices_missing=len(before_vertices - after_vertices),
        added_vertices=len(after_vertices - before_vertices),
        linework_discrete_hausdorff_m=distance if np.isfinite(distance) else None,
        recursive_type_counts=json.dumps(dict(topology), sort_keys=True),
        polygon_components=sum(part.geom_type == "Polygon" for part in parts),
        line_components=sum(part.geom_type in ("LineString", "LinearRing") for part in parts),
        point_components=sum(part.geom_type == "Point" for part in parts),
        geometry_collection_nodes=topology["GeometryCollection"],
        before_wkb_sha256=hashlib.sha256(wkb).hexdigest(), after_wkb_sha256=hashlib.sha256(after_wkb).hexdigest(),
        before_wkb=bytes(wkb), candidate_wkb=after_wkb)
    return result


def main():
    if sys.argv[1:] == ["--finalize-existing"]:
        recover_summary()
        return
    assert not OUT.exists(), "Preserve previous trial outputs"
    assert shapely.__version__ == "2.1.2" and shapely.geos_version_string == "3.13.1"
    contract = json.loads((IDENTITY / "analysis_contract.json").read_text(encoding="utf-8"))
    protected = {**contract["protected_files"], **json.loads((IDENTITY / "delivery_addendum_manifest.json").read_text())}
    protected[str((IDENTITY / "delivery_addendum_manifest.json").relative_to(ROOT))] = sha(IDENTITY / "delivery_addendum_manifest.json")
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    inventory = pd.read_parquet(D1 / "geometry_audit.parquet", columns=["year", "fire_ID", "fid", "issues"])
    invalid = inventory.loc[inventory.issues.ne("")]
    assert len(invalid) == 96706
    duplicate = pd.read_csv(D1 / "duplicate_geometry_classes.csv")
    fragments = duplicate.loc[duplicate.distinct_decoded_wkb.gt(1)]
    fragment_keys = set(zip(fragments.year, fragments.fire_ID))
    OUT.mkdir()
    (OUT / "years").mkdir()
    save_json(OUT / "analysis_contract.json", dict(status="AUTHOR_AUTHORIZED_TOPOLOGY_TRIAL_AND_FRAGMENT_DIAGNOSTICS_ONLY",
        authorization="Direct author: 我同意你的修复方案，继续推进吧",
        approved_specification=str((IDENTITY / "proposed_topology_treatment.md").relative_to(ROOT)),
        specification_sha256=sha(IDENTITY / "proposed_topology_treatment.md"),
        method="make_valid(method=linework, keep_collapsed=True) once in WGS84; valid original bytes unchanged",
        scope="All96706invalid source records without prededuplication; all8records of4fragmentpairs; candidate duplicate-reference index only",
        projected_crs="ESRI:54009", boundary_diagnostic="Discrete Hausdorff of complete linework, densify0.25, not proof of full set equality",
        area_flag="abs(delta)>max(0.01m2,1e-8*abs(before_area)); diagnostic, not scientific acceptance",
        prohibited="No source archive reads, source modifications, lower-dimensional deletion, buffer/snap/simplify/second repair, formal analysis exclusions, grids/nulls/Word/Methods changes",
        protected_files=protected, script_sha256=sha(Path(__file__)),
        software=dict(shapely=shapely.__version__, geos=shapely.geos_version_string, pyproj=pyproj.__version__)))
    transformer = pyproj.Transformer.from_crs(4326, "ESRI:54009", always_xy=True)
    print("Trial contract saved before transformation", flush=True)
    tables, fragment_outputs = [], {}
    for year in range(2003, 2023):
        selected = inventory.loc[inventory.year.eq(year) & (inventory.issues.ne("") |
            inventory.fire_ID.isin(fragments.loc[fragments.year.eq(year), "fire_ID"]))]
        frame = pd.read_parquet(D1 / "years" / f"selected_perimeters_{year}.parquet",
            columns=["year", "fire_ID", "fid", "wkb", "source_size"], filters=[("fid", "in", selected.fid.tolist())])
        assert set(frame.fid) == set(selected.fid)
        rows = []
        for row in frame.itertuples(index=False):
            result = dict(year=year, fire_ID=int(row.fire_ID), fid=int(row.fid),
                          source_size=float(row.source_size), **trial_record(row.wkb, transformer))
            rows.append(result)
            if (year, int(row.fire_ID)) in fragment_keys:
                fragment_outputs.setdefault((year, int(row.fire_ID)), []).append(result)
        output = pd.DataFrame(rows)
        output.to_parquet(OUT / "years" / f"trial_{year}.parquet", index=False)
        tables.append(output.drop(columns=["before_wkb", "candidate_wkb"]))
        print(f"{year}: {len(output)} records; types={output.after_type.value_counts().to_dict()}", flush=True)
    audit = pd.concat(tables, ignore_index=True)
    audit.to_parquet(OUT / "trial_diagnostics.parquet", index=False)
    collection = audit.loc[audit.geometry_collection_nodes.gt(0) | audit.line_components.gt(0) | audit.point_components.gt(0)]
    collection.to_csv(OUT / "mixed_or_lower_dimension_outputs.csv", index=False)
    flags = audit.loc[audit.area_numeric_flag | audit.original_vertices_missing.gt(0) | audit.bbox_max_change_degrees.gt(0) |
                      ~audit.after_valid | ~audit.projected_valid | audit.empty | ~audit.finite_projected_coordinates]
    flags.to_csv(OUT / "diagnostic_flags.csv", index=False)
    fragment_rows = []
    for (year, fire_id), records in fragment_outputs.items():
        assert len(records) == 2 and len({record["source_size"] for record in records}) == 1
        source_fids = sorted(record["fid"] for record in records)
        geometries = [shapely.from_wkb(record["candidate_wkb"]) for record in records]
        fully_polygonal = all(record["after_valid"] and record["projected_valid"] and
            record["line_components"] == record["point_components"] == record["geometry_collection_nodes"] == 0 for record in records)
        if not fully_polygonal:
            fragment_rows.append(dict(year=year, fire_ID=fire_id, source_fids="|".join(map(str, source_fids)),
                status="NOT_COMBINED_COMPONENT_SEMANTICS_REQUIRE_REVIEW", source_size_once=records[0]["source_size"]))
            continue
        combined = shapely.union_all(geometries)
        projected_combined = shapely.transform(combined, transformer.transform, interleaved=False)
        area_sum = sum(record["geometry_area_after_m2"] for record in records)
        combined_area = float(projected_combined.area)
        row = dict(year=year, fire_ID=fire_id, source_fids="|".join(map(str, source_fids)),
            status="DIAGNOSTIC_UNION_CANDIDATE_NOT_FORMALLY_ACCEPTED", source_size_once=records[0]["source_size"],
            parts_area_sum_m2=area_sum, union_area_m2=combined_area, overlap_area_m2=area_sum-combined_area,
            union_type=combined.geom_type, union_valid=bool(combined.is_valid), projected_union_valid=bool(projected_combined.is_valid),
            recursive_type_counts=json.dumps(dict(component_types(combined)), sort_keys=True),
            candidate_wkb=bytes(shapely.to_wkb(combined, byte_order=1)))
        fragment_rows.append(row)
    fragment_frame = pd.DataFrame(fragment_rows)
    fragment_frame.to_parquet(OUT / "fragment_combination_candidates.parquet", index=False)
    fragment_frame.drop(columns="candidate_wkb", errors="ignore").to_csv(OUT / "fragment_combination_diagnostics.csv", index=False)
    references = []
    for group in duplicate.itertuples(index=False):
        fids = sorted(map(int, group.fids.split("|")))
        references.append(dict(year=int(group.year), fire_ID=int(group.fire_ID), all_source_fids=group.fids,
            proposed_referenced_fids=str(fids[0]) if group.distinct_decoded_wkb == 1 else group.fids,
            role="IDENTICAL_GEOMETRY_REFERENCE_ONCE_CANDIDATE" if group.distinct_decoded_wkb == 1 else "ALL_FRAGMENT_RECORDS_RETAINED",
            formal_D2_acceptance=False))
    pd.DataFrame(references).to_csv(OUT / "duplicate_reference_candidates.csv", index=False)
    finish_output(audit, fragment_frame, protected)


def finish_output(audit, fragment_frame, protected):
    collection = audit.loc[audit.geometry_collection_nodes.gt(0) | audit.line_components.gt(0) | audit.point_components.gt(0)]
    all_types = Counter()
    for text in audit.recursive_type_counts:
        all_types.update(json.loads(text))
    summary = dict(status="TOPOLOGY_TRIAL_COMPLETE_PENDING_INDEPENDENT_VERIFICATION_AND_AUTHOR_REVIEW",
        trial_records=len(audit), repaired_records=int(audit.repair_applied.sum()), valid_passthrough_records=int((~audit.repair_applied).sum()),
        output_top_types=audit.after_type.value_counts().to_dict(), output_recursive_type_counts=dict(all_types),
        after_invalid=int((~audit.after_valid).sum()), projected_invalid=int((~audit.projected_valid).sum()),
        empty=int(audit["empty"].sum()), nonfinite_projected=int((~audit.finite_projected_coordinates).sum()),
        nonpositive_area=int(audit.geometry_area_after_m2.le(0).sum()),
        mixed_or_lower_dim_records=len(collection), area_numeric_flags=int(audit.area_numeric_flag.sum()),
        original_vertex_loss_records=int(audit.original_vertices_missing.gt(0).sum()),
        bounds_change_records=int(audit.bbox_max_change_degrees.gt(0).sum()),
        max_abs_area_delta_m2=float(audit.absolute_area_delta_m2.max()),
        max_abs_relative_area_delta=float(audit.relative_area_delta.abs().max()),
        max_discrete_linework_hausdorff_m=float(audit.linework_discrete_hausdorff_m.max()),
        fragment_groups=len(fragment_frame), formal_geometry_acceptance=False, D2_started=False,
        source_records_removed=0, source_geometry_modified=False, lower_dim_components_removed=0)
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    summary["protected_paths_unchanged"] = len(protected)
    save_json(OUT / "summary.json", summary)
    save_json(OUT / "delivery_manifest.json", {str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob("*") if p.is_file()})
    print(json.dumps(summary, indent=2))


def recover_summary():
    """Resume only the failed summary phase; do not repeat any transformation."""
    assert not (OUT / "summary.json").exists() and not (OUT / "delivery_manifest.json").exists()
    snapshot = json.loads((OUT / "summary_failure_snapshot.json").read_text(encoding="utf-8"))
    for name, expected in snapshot["existing_outputs_before_summary_fix"].items():
        assert sha(Path(name)) == expected, name
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    assert sha(OUT / "execution_script_before_summary_fix.py") == contract["script_sha256"]
    audit = pd.read_parquet(OUT / "trial_diagnostics.parquet")
    fragments = pd.read_parquet(OUT / "fragment_combination_candidates.parquet")
    save_json(OUT / "completion_recovery.json", dict(status="SUMMARY_ONLY_RECOVERY_NO_GEOMETRY_RERUN",
        original_execution_script_sha256=contract["script_sha256"], completion_script_sha256=sha(Path(__file__)),
        only_code_fix="Use bracket column access for empty rather than DataFrame.empty property",
        original_output_snapshot_sha256=sha(OUT / "summary_failure_snapshot.json")))
    finish_output(audit, fragments, contract["protected_files"])


if __name__ == "__main__":
    main()
