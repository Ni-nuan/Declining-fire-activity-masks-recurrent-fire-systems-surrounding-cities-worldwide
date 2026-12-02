"""D1 only: source-ID reconciliation and selected raw-perimeter geometry QA."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import zipfile

import numpy as np
import pandas as pd
import pyproj
import shapely
from osgeo import gdal, ogr

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
READY = BASE / "19_result3_spatial_readiness"
OUT = BASE / "21_result3_selected_perimeter_audit"
ARCHIVE = ROOT / "data/raw/gfa_v20260408_full/SHP_perimeters.zip"
YEARS = range(2003, 2023)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def scan_ids(stream):
    """Read DBF record status and fire_ID only; other field bytes are not parsed."""
    head = stream.read(32)
    count = struct.unpack_from("<I", head, 4)[0]
    header_bytes, record_bytes = struct.unpack_from("<HH", head, 8)
    desc = stream.read(header_bytes - 32)
    offset = 1
    id_offset = width = None
    for start in range(0, len(desc) - 1, 32):
        field = desc[start:start + 32]
        name = field[:11].split(b"\0", 1)[0].decode("ascii")
        if name == "fire_ID":
            assert chr(field[11]) == "N" and field[17] == 0
            id_offset, width = offset, int(field[16])
        offset += int(field[16])
    assert offset == record_bytes and id_offset is not None
    ids = np.empty(count, dtype=np.int64)
    deleted = np.empty(count, dtype=bool)
    for start in range(0, count, 65536):
        n = min(65536, count - start)
        raw = stream.read(n * record_bytes)
        assert len(raw) == n * record_bytes
        values = np.ndarray((n,), dtype=f"S{width}", buffer=raw,
                            offset=id_offset, strides=(record_bytes,))
        ids[start:start + n] = values.astype(np.int64)
        flags = np.ndarray((n,), dtype="S1", buffer=raw, strides=(record_bytes,))
        assert np.isin(flags, [b" ", b"*"]).all()
        deleted[start:start + n] = flags == b"*"
    return ids, deleted


def coordinate_digest(coords):
    coords = np.asarray(coords, dtype="<f8")
    order = np.lexsort((coords[:, 1], coords[:, 0]))
    return hashlib.sha256(coords[order].tobytes()).hexdigest()


def geometry_checks(geometry, transformer):
    """No repair, filtering, simplification or coordinate normalization."""
    coords = shapely.get_coordinates(geometry)
    finite = bool(np.isfinite(coords).all())
    bounds_ok = bool(finite and (np.abs(coords[:, 0]) <= 180).all()
                     and (np.abs(coords[:, 1]) <= 90).all())
    projected = shapely.transform(geometry, transformer.transform, interleaved=False)
    projected_coords = shapely.get_coordinates(projected)
    projected_finite = bool(np.isfinite(projected_coords).all())
    area = float(projected.area)
    checks = dict(geometry_type=geometry.geom_type, empty=bool(geometry.is_empty),
        finite_coordinates=finite, lonlat_bounds_ok=bounds_ok,
        valid_wgs84=bool(geometry.is_valid), wgs84_reason=shapely.is_valid_reason(geometry),
        projected_geometry_type=projected.geom_type, projected_empty=bool(projected.is_empty),
        projected_finite=projected_finite, valid_projected=bool(projected.is_valid),
        projected_reason=shapely.is_valid_reason(projected),
        geometry_area_m2=area if np.isfinite(area) else None,
        points=len(coords), coordinate_sha256=coordinate_digest(coords),
        min_x=float(geometry.bounds[0]) if len(coords) else None,
        min_y=float(geometry.bounds[1]) if len(coords) else None,
        max_x=float(geometry.bounds[2]) if len(coords) else None,
        max_y=float(geometry.bounds[3]) if len(coords) else None)
    reasons = []
    for failed, reason in [(geometry.geom_type not in ("Polygon", "MultiPolygon"), "unknown_type"),
        (geometry.is_empty, "empty"), (not finite, "nonfinite"), (not bounds_ok, "coordinate_range"),
        (not geometry.is_valid, "invalid_wgs84"), (projected.is_empty, "empty_projected"),
        (not projected_finite, "nonfinite_projected"), (not projected.is_valid, "invalid_projected"),
        (not np.isfinite(area) or area <= 0, "nonpositive_projected_area")]:
        if failed:
            reasons.append(reason)
    checks["issues"] = "|".join(reasons)
    return checks


def protected_paths():
    files = {}
    previous = json.loads((READY / "provenance.json").read_text(encoding="utf-8"))
    files.update(previous["protected_files"])
    files.update(previous["source_sha256"])
    for name, value in previous["outputs"].items():
        files[str((READY / name).relative_to(ROOT))] = value
    for path in [BASE / "18_result3_crop_timing/analysis_freeze_manifest.json",
                 ROOT / "outputs/manuscript_assets/result2/result2_recent_freeze_20261019.json"]:
        seal = json.loads(path.read_text(encoding="utf-8"))
        files.update(seal["files"])
        files[str(path.relative_to(ROOT))] = sha(path)
    for name, value in files.items():
        assert sha(ROOT / name) == value, name
    return files


def main():
    assert not OUT.exists(), "Preserve previous D1 run; do not overwrite"
    protected = protected_paths()
    keys = pd.read_parquet(READY / "required_development_event_keys.parquet")
    links = pd.read_parquet(READY / "required_development_event_links.parquet")
    assert len(keys) == 590916 and len(links) == 664122
    assert not keys.duplicated(["year", "fire_ID"]).any()
    assert links.groupby(["year", "fire_ID"])["size"].nunique().eq(1).all()
    assert set(keys.year) == set(YEARS)
    archive_hash = sha(ARCHIVE)
    expected = json.loads((READY / "summary.json").read_text())["archive_fingerprints"]["sha256"]
    assert archive_hash == expected
    OUT.mkdir()
    (OUT / "years").mkdir()
    save_json(OUT / "analysis_contract.json", dict(status="AUTHOR_AUTHORIZED_D1_GEOMETRY_AUDIT_ONLY",
        authorized_at="2026-10-19", authorization="Author: 就按这三项推进",
        agreed_scope=["whole attributed footprints plus 5km strict-zone clipping check",
                      "consecutive file-year main comparison using WGS84 geodesic distances",
                      "conditional annual value rearrangement within historical active support"],
        gate="D1 must pass before D2 grid contract/calculation; geometry defects require explicit prospective treatment",
        years=list(YEARS), required_keys=len(keys), required_links=len(links),
        source_fields="DBF fire_ID/deletion flag; selected geometry/FID; fixed cached source size",
        prohibited="No repair, dropping, grids, null models, figures, holdout payloads, old footprint cache, formal Word/Methods edits",
        archive_sha256=archive_hash, script_sha256=sha(Path(__file__)),
        source_sha256={str((READY / n).relative_to(ROOT)):sha(READY / n) for n in
            ["required_development_event_keys.parquet", "required_development_event_links.parquet", "proposed_spatial_specification.md"]},
        protected_files=protected))
    print("D1 contract saved; reading development-only ID and selected geometry records", flush=True)
    gdal.UseExceptions()
    ogr.UseExceptions()
    transformer = pyproj.Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
    all_rows, identity_rows, year_rows = [], [], []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for year in YEARS:
            prefix = f"GFA_v20260408_perimeters_{year}"
            requested = keys.loc[keys.year.eq(year), "fire_ID"].to_numpy()
            with archive.open(prefix + ".dbf") as stream:
                ids, deleted = scan_ids(stream)
            selected = np.flatnonzero(np.isin(ids, requested))
            counts = Counter(map(int, ids[selected]))
            for fire_id in requested:
                if counts[int(fire_id)] != 1:
                    identity_rows.append(dict(year=year, fire_ID=int(fire_id), fid=-1,
                        issue="missing_id" if counts[int(fire_id)] == 0 else "duplicate_required_id",
                        record_count=counts[int(fire_id)]))
            sizes = links.loc[links.year.eq(year)].drop_duplicates("fire_ID").set_index("fire_ID")["size"]
            dataset = ogr.Open(f"/vsizip/{ARCHIVE.as_posix()}/{prefix}.shp", 0)
            assert dataset is not None
            layer = dataset.GetLayer(0)
            fields = layer.GetLayerDefn()
            layer.SetIgnoredFields([fields.GetFieldDefn(i).GetName() for i in range(fields.GetFieldCount())
                                    if fields.GetFieldDefn(i).GetName() != "fire_ID"])
            year_data = []
            for j, fid in enumerate(selected):
                fire_id = int(ids[fid])
                if deleted[fid]:
                    identity_rows.append(dict(year=year, fire_ID=fire_id, fid=int(fid), issue="deleted_required_record", record_count=1))
                    continue
                feature = layer.GetFeature(int(fid))
                assert feature is not None and feature.GetFID() == fid and feature.GetField("fire_ID") == fire_id
                source = feature.GetGeometryRef()
                if source is None:
                    identity_rows.append(dict(year=year, fire_ID=fire_id, fid=int(fid), issue="null_geometry", record_count=1))
                    continue
                wkb = bytes(source.ExportToWkb(ogr.wkbNDR))
                geom = shapely.from_wkb(wkb)
                row = dict(year=year, fire_ID=fire_id, fid=int(fid), source_size=float(sizes.loc[fire_id]),
                           required_id_multiplicity=counts[fire_id], **geometry_checks(geom, transformer), wkb=wkb)
                year_data.append(row)
                if (j + 1) % 10000 == 0:
                    print(f"{year}: selected geometry {j + 1}/{len(selected)}", flush=True)
            dataset = None
            frame = pd.DataFrame(year_data)
            frame.to_parquet(OUT / "years" / f"selected_perimeters_{year}.parquet", index=False)
            all_rows.append(frame.drop(columns="wkb"))
            year_rows.append(dict(year=year, source_records=len(ids), required_keys=len(requested),
                matched_records=len(selected), audited_geometries=len(frame),
                issue_geometries=int(frame.issues.ne("").sum()),
                polygon=int(frame.geometry_type.eq("Polygon").sum()), multipolygon=int(frame.geometry_type.eq("MultiPolygon").sum())))
            pd.DataFrame(year_rows).to_csv(OUT / "year_progress.csv", index=False)
            print(json.dumps(year_rows[-1]), flush=True)
    qa = pd.concat(all_rows, ignore_index=True)
    qa.to_parquet(OUT / "geometry_audit.parquet", index=False)
    identity = pd.DataFrame(identity_rows, columns=["year", "fire_ID", "fid", "issue", "record_count"])
    identity.to_csv(OUT / "identity_issues.csv", index=False)
    bad = qa.loc[qa.issues.ne("")].copy()
    bad.to_csv(OUT / "geometry_issues.csv", index=False)
    affected_keys = pd.concat([bad[["year", "fire_ID"]], identity[["year", "fire_ID"]]]).drop_duplicates()
    affected = links.merge(affected_keys, on=["year", "fire_ID"], how="inner", validate="many_to_one")
    affected.to_csv(OUT / "affected_unit_links.csv", index=False)
    by_unit = affected.groupby(["city_id", "zone", "pathway"], as_index=False).agg(
        affected_event_links=("fire_ID", "size"), affected_source_size=("size", "sum"))
    by_unit.to_csv(OUT / "affected_units.csv", index=False)
    ready = not len(identity) and not len(bad) and len(qa) == len(keys)
    summary = dict(status="D1_PASS_PENDING_INDEPENDENT_VERIFICATION" if ready else "D1_STOP_GEOMETRY_OR_IDENTITY_TREATMENT_REQUIRED",
        years=list(YEARS), requested_unique_event_keys=len(keys), audited_geometry_records=len(qa),
        identity_issues=len(identity), geometry_issue_records=len(bad), affected_unique_event_keys=len(affected_keys),
        affected_unit_count=len(by_unit), affected_city_count=int(affected.city_id.nunique()),
        geometry_types=qa.geometry_type.value_counts().to_dict(),
        issue_counts=dict(Counter(x for text in bad.issues for x in text.split("|") if x)),
        invalidity_reasons=bad.wgs84_reason.value_counts().head(20).to_dict(),
        holdout_payloads_read=False, geometry_repairs=0, dropped_study_units=0, grid_metrics_computed=False,
        audit_records_are_not_final_analysis_exclusions=True,
        software=dict(shapely=shapely.__version__, pyproj=pyproj.__version__, gdal=gdal.VersionInfo()),
        completed_at_utc=datetime.now(timezone.utc).isoformat())
    for name, value in protected.items():
        assert sha(ROOT / name) == value, name
    summary["protected_files_verified_unchanged"] = len(protected)
    save_json(OUT / "summary.json", summary)
    save_json(OUT / "delivery_manifest.json", {str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob("*") if p.is_file()})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
