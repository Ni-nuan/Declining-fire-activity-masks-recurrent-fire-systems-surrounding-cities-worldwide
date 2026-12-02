"""Independent recent source identity, geometry lineage and topology checks."""

import hashlib
import json
from pathlib import Path
import struct
import zipfile

import numpy as np
import pandas as pd
import pyproj
import shapely
from osgeo import ogr

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "27_result3_recent_geometry"
ARCHIVE = ROOT / "data/raw/gfa_v20260408_full/SHP_perimeters.zip"
FIELDS = ["fire_ID", "lat", "lon", "size", "start_date", "end_date", "duration", "MODIS_tile"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def standardized(field, value):
    if field in ("start_date", "end_date"):
        return pd.Timestamp(str(value).strip()).isoformat()
    if field in ("fire_ID", "duration"):
        assert float(value).is_integer()
        return int(value)
    if field in ("lat", "lon", "size"):
        return float(value)
    return str(value).strip()


def main():
    assert not (OUT / "independent_verification.json").exists()
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT / "summary.json").read_text())
    assert summary["status"] == "RECENT_GEOMETRY_COMPUTED_INDEPENDENT_VERIFICATION_PENDING"
    for mapping in [contract["sources"], contract["protected_files"],
                    json.loads((OUT / "delivery_manifest.json").read_text())]:
        for name, digest in mapping.items():
            assert sha(ROOT / name) == digest, name
    transformer = pyproj.Transformer.from_crs(4326, "ESRI:54009", always_xy=True)
    checked, repaired = 0, 0
    with zipfile.ZipFile(ARCHIVE) as archive:
        for year in [2023, 2024]:
            source = pd.read_parquet(OUT / "years" / f"source_{year}.parquet").set_index("fid")
            events = pd.read_parquet(OUT / "years" / f"event_geometries_{year}.parquet").set_index("fire_ID")
            cache = pd.read_parquet(BASE / "20_result2_recent_holdout" / f"matched_events_{year}.parquet", columns=FIELDS)
            cache = cache.loc[cache.fire_ID.isin(events.index)].drop_duplicates("fire_ID").set_index("fire_ID")
            prefix = f"GFA_v20260408_perimeters_{year}"
            # Decode all DBF IDs independently, while checking selected complete attributes.
            seen_ids, selected_attrs = [], {}
            with archive.open(prefix + ".dbf") as stream:
                header = stream.read(32)
                n = struct.unpack_from("<I", header, 4)[0]
                h, width = struct.unpack_from("<HH", header, 8)
                descriptors = stream.read(h - 32)
                fields, offset = {}, 1
                for pos in range(0, len(descriptors) - 1, 32):
                    field = descriptors[pos:pos+32]
                    name = field[:11].split(b"\0")[0].decode("ascii")
                    fields[name] = (offset, int(field[16]))
                    offset += int(field[16])
                assert offset == width
                for start in range(0, n, 65536):
                    count = min(65536, n-start)
                    data = stream.read(count*width)
                    a, b = fields["fire_ID"]
                    ids = np.ndarray((count,), dtype=f"S{b}", buffer=data, offset=a, strides=(width,)).astype(np.int64)
                    seen_ids.extend(ids[np.isin(ids, events.index)].tolist())
                    for j in np.flatnonzero(np.isin(ids, events.index)):
                        fid = start+int(j)
                        record = data[j*width:(j+1)*width]
                        assert record[:1] == b" "
                        values = {f: standardized(f, record[fields[f][0]:sum(fields[f])].decode("ascii")) for f in FIELDS}
                        selected_attrs[fid] = values
            assert set(seen_ids) == set(events.index)
            assert set(selected_attrs) == set(source.index)
            dataset = ogr.Open(f"/vsizip/{ARCHIVE.as_posix()}/{prefix}.shp", 0)
            layer = dataset.GetLayer(0)
            for fid, row in source.iterrows():
                attrs = selected_attrs[fid]
                for field in FIELDS:
                    assert attrs[field] == standardized(field, cache.loc[row.fire_ID, field] if field != "fire_ID" else row.fire_ID)
                feature = layer.GetFeature(int(fid))
                assert bytes(feature.GetGeometryRef().ExportToWkb(ogr.wkbNDR)) == row.wkb
            dataset = None
            original = shapely.from_wkb(source.wkb.to_numpy())
            valid = shapely.is_valid(original)
            expected = original.copy()
            expected[~valid] = shapely.make_valid(original[~valid], method="linework", keep_collapsed=True)
            assert np.isin(shapely.get_type_id(expected), [3, 6]).all()
            assert shapely.is_valid(expected).all() and not shapely.is_empty(expected).any()
            assert shapely.equals(shapely.boundary(original), shapely.boundary(expected)).all()
            np.testing.assert_array_equal(shapely.bounds(original), shapely.bounds(expected))
            before_projected = shapely.transform(original, transformer.transform, interleaved=False)
            projected = shapely.transform(expected, transformer.transform, interleaved=False)
            assert shapely.is_valid(projected).all() and np.isfinite(shapely.get_coordinates(projected)).all()
            areas = shapely.area(projected)
            old_areas = shapely.area(before_projected)
            assert (areas > 0).all()
            assert (np.abs(areas-old_areas) <= np.maximum(.01, 1e-8*np.abs(old_areas))).all()
            for i, (fid, row) in enumerate(source.iterrows()):
                event = events.loc[row.fire_ID]
                assert event.source_record_count == 1 and str(event.source_fids) == str(fid)
                expected_wkb = row.wkb if valid[i] else bytes(shapely.to_wkb(expected[i], byte_order=1))
                assert event.wgs84_wkb == expected_wkb
                assert event.projected_wkb == bytes(shapely.to_wkb(projected[i], byte_order=1))
                assert event.source_size == row.source_size
                np.testing.assert_allclose(event.projected_area_m2, areas[i], rtol=0, atol=0)
                if not valid[i]:
                    old_vertices = set(map(tuple, shapely.get_coordinates(original[i])))
                    new_vertices = set(map(tuple, shapely.get_coordinates(expected[i])))
                    assert old_vertices <= new_vertices
            checked += len(source)
            repaired += int((~valid).sum())
            print(f"Independent raw identity/topology/lineage {year}: {len(source)} records", flush=True)
    assert checked == 52952 and repaired == 7912
    for name, digest in contract["protected_files"].items():
        assert sha(ROOT / name) == digest, name
    result = dict(status="RECENT_GEOMETRY_INDEPENDENT_VERIFICATION_PASS", source_records=checked,
        field_comparisons=checked*8, repairs_reproduced=repaired, boundary_vertex_area_lineage_checks="PASS",
        protected_paths_unchanged=len(contract["protected_files"]), limitations="Same GEOS implementation, not independent physical fire truth")
    (OUT / "independent_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
