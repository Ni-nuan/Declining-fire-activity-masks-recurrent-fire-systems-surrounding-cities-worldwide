"""Reconcile duplicate perimeter attributes with frozen ignition records; no repair."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from osgeo import ogr

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
PREVIOUS = BASE / "21_result3_selected_perimeter_audit"
OUT = BASE / "22_result3_perimeter_identity_review"
ARCHIVE = ROOT / "data/raw/gfa_v20260408_full/SHP_perimeters.zip"
FIELDS = ["fire_ID", "lat", "lon", "size", "start_date", "end_date", "duration", "MODIS_tile"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def canonical(field, value):
    if pd.isna(value):
        raise ValueError(f"Missing required identity field: {field}")
    if field in ("fire_ID", "duration"):
        numeric = float(value)
        assert numeric.is_integer(), (field, value)
        return int(numeric)
    if field in ("lat", "lon", "size"):
        return float(value)
    if field in ("start_date", "end_date"):
        return pd.Timestamp(str(value).strip()).isoformat()
    if field == "MODIS_tile":
        return str(value).strip()
    raise ValueError(field)


def classify(perimeters, cached, same_wkb):
    signatures = {tuple(row[field] for field in FIELDS) for row in perimeters}
    cache_signatures = {tuple(row[field] for field in FIELDS) for row in cached}
    match = len(cache_signatures) == 1 and signatures == cache_signatures
    if len(cache_signatures) != 1:
        label = "CONFLICT_WITHIN_FROZEN_CACHE"
    elif not match:
        label = "SOURCE_ATTRIBUTES_DIFFER_FROM_FROZEN_CACHE"
    elif same_wkb:
        label = "SAME_GEOMETRY_AND_ALLOWED_ATTRIBUTES_DUPLICATE_CANDIDATE"
    else:
        label = "DIFFERENT_GEOMETRY_MATCHED_ATTRIBUTES_FRAGMENT_CANDIDATE"
    return label, len(signatures), len(cache_signatures), match


def main():
    assert not OUT.exists(), "Keep previous review outputs unchanged"
    old_contract = json.loads((PREVIOUS / "analysis_contract.json").read_text(encoding="utf-8"))
    manifest = json.loads((PREVIOUS / "delivery_addendum_manifest.json").read_text(encoding="utf-8"))
    protected = {**old_contract["protected_files"], **manifest}
    protected[str((PREVIOUS / "delivery_addendum_manifest.json").relative_to(ROOT))] = sha(PREVIOUS / "delivery_addendum_manifest.json")
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    assert sha(ARCHIVE) == old_contract["archive_sha256"]
    duplicate = pd.read_csv(PREVIOUS / "duplicate_geometry_classes.csv")
    assert len(duplicate) == 1532 and duplicate.record_count.eq(2).all()
    cache_paths = {int(year):BASE / ("01_smoke_2003" if year == 2003 else "02_fig1a_development/years") /
                   f"matched_events_{year}.parquet" for year in duplicate.year.unique()}
    cache_hashes = {str(path.relative_to(ROOT)):sha(path) for path in cache_paths.values()}
    OUT.mkdir()
    save_json(OUT / "analysis_contract.json", dict(status="AUTHOR_AUTHORIZED_ATTRIBUTE_RECONCILIATION_AND_PROPOSED_TREATMENT_ONLY",
        authorization="Direct user: 可以继续推进 following proposal for attribute checks and topology-treatment plan review",
        source_fields=FIELDS, required_duplicate_groups=1532, expected_source_attribute_records=3064,
        years=sorted(cache_paths), archive_sha256=old_contract["archive_sha256"],
        prohibited="No geometry reads from raw archives, repair, deduplication, union, clipping, grids, null analysis, holdout reads, frozen-result/Word/Methods modification",
        distinction="Group classification proposes an identity interpretation, not authorization to remove/merge geometries",
        protected_files=protected, cache_sha256=cache_hashes,
        script_sha256=sha(Path(__file__))))
    print("Attribute-only contract saved", flush=True)
    ogr.UseExceptions()
    raw_rows, cache_rows, comparisons, groups = [], [], [], []
    for year, needed in duplicate.groupby("year"):
        dataset = ogr.Open(f"/vsizip/{ARCHIVE.as_posix()}/GFA_v20260408_perimeters_{year}.dbf", 0)
        assert dataset is not None
        layer = dataset.GetLayer(0)
        definition = layer.GetLayerDefn()
        layer.SetIgnoredFields(["OGR_GEOMETRY"] + [definition.GetFieldDefn(i).GetName()
            for i in range(definition.GetFieldCount()) if definition.GetFieldDefn(i).GetName() not in FIELDS])
        selected = pd.read_parquet(cache_paths[year], columns=FIELDS + ["city_id", "zone"],
                                   filters=[("fire_ID", "in", needed.fire_ID.tolist())])
        normalized_cache = []
        for row in selected.to_dict("records"):
            normalized_cache.append(dict(year=int(year), city_id=int(row["city_id"]), zone=row["zone"],
                **{field:canonical(field, row[field]) for field in FIELDS}))
        cache_rows.extend(normalized_cache)
        by_id = {}
        for row in normalized_cache:
            by_id.setdefault(row["fire_ID"], []).append(row)
        for group in needed.itertuples(index=False):
            perimeters = []
            for fid in map(int, group.fids.split("|")):
                feature = layer.GetFeature(fid)
                assert feature is not None and feature.GetFID() == fid
                values = {field:canonical(field, feature.GetField(field)) for field in FIELDS}
                assert values["fire_ID"] == group.fire_ID
                row = dict(year=int(year), fid=fid, **values)
                raw_rows.append(row)
                perimeters.append(row)
            cached = by_id[int(group.fire_ID)]
            label, source_count, cache_count, match = classify(perimeters, cached, group.distinct_decoded_wkb == 1)
            groups.append(dict(year=int(year), fire_ID=int(group.fire_ID), distinct_allowed_source_attribute_sets=source_count,
                distinct_frozen_attribute_sets=cache_count, all_source_attributes_match_frozen=match,
                distinct_decoded_wkb=int(group.distinct_decoded_wkb), classification=label))
            for record in perimeters:
                for field in FIELDS:
                    expected = {str(row[field]) for row in cached}
                    comparisons.append(dict(year=int(year), fire_ID=int(group.fire_ID), fid=record["fid"],
                        field=field, source_value=str(record[field]), frozen_values="|".join(sorted(expected)),
                        match=len(expected) == 1 and str(record[field]) in expected))
        dataset = None
        print(f"{year}: {len(needed)} duplicate groups reconciled", flush=True)
    pd.DataFrame(raw_rows).to_csv(OUT / "selected_source_attributes.csv", index=False)
    pd.DataFrame(cache_rows).to_csv(OUT / "frozen_ignition_attributes.csv", index=False)
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(OUT / "attribute_comparisons.csv", index=False)
    comparison.loc[~comparison.match].to_csv(OUT / "attribute_mismatches.csv", index=False)
    grouped = pd.DataFrame(groups)
    grouped.to_csv(OUT / "duplicate_identity_classification.csv", index=False)
    summary = dict(status="ATTRIBUTE_RECONCILIATION_COMPLETE_PENDING_INDEPENDENT_CHECK_AND_AUTHOR_TREATMENT_APPROVAL",
        duplicate_groups=len(grouped), source_attribute_records=len(raw_rows), frozen_unit_event_links=len(cache_rows),
        compared_field_values=len(comparison), mismatched_field_values=int((~comparison.match).sum()),
        classification_counts=grouped.classification.value_counts().to_dict(),
        frozen_attribute_conflict_groups=int(grouped.distinct_frozen_attribute_sets.ne(1).sum()),
        no_geometry_repairs=True, no_record_removal=True, no_D2=True,
        identity_classification_not_geometry_combination_proof=True)
    for name, expected in {**protected, **cache_hashes}.items():
        assert sha(ROOT / name) == expected, name
    summary["protected_paths_unchanged"] = len(protected)
    save_json(OUT / "summary.json", summary)
    save_json(OUT / "delivery_manifest.json", {str(p.relative_to(ROOT)):sha(p) for p in OUT.iterdir() if p.is_file()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
