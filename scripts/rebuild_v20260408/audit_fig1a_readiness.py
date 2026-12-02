"""Audit Fig. 1A inputs without reading fire-event records or holdout outcomes."""

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import csv
import hashlib
import json
import re
import struct
import sys
import zipfile

import pyogrio


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/gfa_v20260408_full"
OUT = ROOT / "outputs/rebuild_v20260408/00_readiness"
GHSL = ROOT / "data/interim/ghsl/GHS_UCDB_GLOBE_R2024A.gpkg"
LAYER = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
CODE = ROOT


def dbf_fields(stream):
    header = stream.read(32)
    if len(header) != 32:
        raise ValueError("Truncated DBF header")
    header_length = struct.unpack_from("<H", header, 8)[0]
    if header_length < 33 or (header_length - 33) % 32:
        raise ValueError("Invalid DBF field-header length")
    descriptors = stream.read(header_length - 32)
    if len(descriptors) != header_length - 32 or descriptors[-1] != 13:
        raise ValueError("Invalid DBF field-header terminator")
    fields = []
    for offset in range(0, len(descriptors) - 1, 32):
        item = descriptors[offset:offset + 32]
        fields.append({
            "name": item[:11].split(b"\x00", 1)[0].decode("ascii"),
            "type": chr(item[11]),
            "width": item[16],
            "decimals": item[17],
        })
    return fields


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def main():
    manifest_path = RAW / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    expected_periods = {
        "development": [2003, 2022],
        "temporal_holdout": [2023, 2025],
        "excluded": [2026],
    }
    if manifest["release"] != "v20260408" or manifest["frozen_periods"] != expected_periods:
        raise ValueError("Release or temporal split differs from the agreed design")

    archives, entries = [], []
    vector_pattern = re.compile(r"GFA_v20260408_(ignitions|perimeters)_(\d{4})\.(shp|shx|dbf|prj)$")
    schema = None
    for item in manifest["files"]:
        path = RAW / item["name"]
        size_ok = path.stat().st_size == item["actual_bytes"]
        if not size_ok:
            raise ValueError(f"Archive size mismatch: {path.name}")
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            if len({info.filename for info in infos}) != len(infos):
                raise ValueError(f"Duplicate ZIP member names: {path.name}")
            for info in infos:
                entries.append({
                    "archive": path.name,
                    "member": info.filename,
                    "uncompressed_bytes": info.file_size,
                    "compressed_bytes": info.compress_size,
                    "crc_from_directory": f"{info.CRC:08x}",
                })
            vector_years = []
            if path.name in {"SHP_ignitions.zip", "SHP_perimeters.zip"}:
                parsed = [vector_pattern.fullmatch(Path(info.filename).name) for info in infos if not info.is_dir()]
                if not all(parsed):
                    raise ValueError(f"Unexpected vector archive member: {path.name}")
                expected_kind = "ignitions" if path.name == "SHP_ignitions.zip" else "perimeters"
                actual = {(m[1], int(m[2]), m[3]) for m in parsed}
                expected = {(expected_kind, year, suffix) for year in range(2002, 2027)
                            for suffix in ("shp", "shx", "dbf", "prj")}
                if actual != expected:
                    raise ValueError(f"Vector years or companion files differ: {path.name}")
                vector_years = sorted({year for _, year, _ in actual})
            if path.name == "SHP_ignitions.zip":
                member = next(info.filename for info in infos
                              if Path(info.filename).name == "GFA_v20260408_ignitions_2003.dbf")
                with archive.open(member) as stream:
                    schema = dbf_fields(stream)
                required = {"fire_ID", "lat", "lon", "size", "duration", "start_date", "landcover"}
                if not required.issubset({field["name"] for field in schema}):
                    raise ValueError("Required ignition fields are missing")
        record = {"name": path.name, "size_matches": size_ok, "members": len(infos),
                  "vector_years": vector_years,
                  "historical_md5_verification": manifest["checksums_verified_at"],
                  "current_md5_verified": False}
        if path.name == "SHP_ignitions.zip":
            print("Verifying ignition archive MD5", flush=True)
            record["current_md5"] = digest(path, "md5")
            record["current_md5_verified"] = record["current_md5"] == item["md5"]
            if not record["current_md5_verified"]:
                raise ValueError("Ignition archive MD5 mismatch")
        archives.append(record)

    info = pyogrio.read_info(GHSL, layer=LAYER)
    field_map = {name.replace("\ufeff", ""): name for name in info["fields"]}
    if len(field_map) != len(info["fields"]):
        raise ValueError("GHSL field-name normalization creates collisions")
    needed = ["ID_UC_G0", "GC_UCN_MAI_2025", "GC_POP_TOT_2025"]
    raw_columns = [field_map[name] for name in needed]
    population_field = field_map["GC_POP_TOT_2025"]
    cities = pyogrio.read_dataframe(
        GHSL, layer=LAYER, columns=raw_columns,
        where=f'"{population_field}" >= 1000000',
    ).rename(columns={raw: clean for clean, raw in field_map.items()})
    cohort = {
        "selected_cities": len(cities),
        "unique_city_ids": int(cities["ID_UC_G0"].nunique()),
        "missing_city_ids": int(cities["ID_UC_G0"].isna().sum()),
        "empty_geometries": int(cities.geometry.is_empty.sum()),
        "null_geometries": int(cities.geometry.isna().sum()),
        "invalid_geometries": int((~cities.geometry.is_valid).sum()),
        "crs": cities.crs.to_string(),
        "bom_prefixed_fields": sum(name.startswith("\ufeff") for name in info["fields"]),
        "source_sha256": digest(GHSL),
    }
    if cohort["selected_cities"] != 524 or cohort["unique_city_ids"] != 524:
        raise ValueError("City cohort differs from the designated 524-city cohort")
    if any(cohort[key] for key in ("missing_city_ids", "empty_geometries", "null_geometries")):
        raise ValueError(f"City ID or empty-geometry checks failed: {cohort}")
    repaired_preview = cities.geometry.buffer(0)
    area_before = cities.geometry.area
    relative_area_change = (repaired_preview.area - area_before).abs() / area_before.where(area_before > 0)
    cohort["existing_buffer0_rule_preview"] = {
        "invalid_after": int((~repaired_preview.is_valid).sum()),
        "empty_after": int(repaired_preview.is_empty.sum()),
        "maximum_absolute_area_change_km2": float((repaired_preview.area - area_before).abs().max() / 1_000_000),
        "maximum_relative_area_change": float(relative_area_change.max()),
        "invalid_input_city_ids": cities.loc[~cities.geometry.is_valid, "ID_UC_G0"].tolist(),
        "saved_back_to_source": False,
    }

    sources = {
        "city_geometry_and_original_matching": CODE / "scripts/main_distance_gradient_analysis.py",
        "component_aggregation": CODE / "code/02_core_identification/scripts/P33_multidimensional_fire_activity_validation.py",
        "annual_trend_aggregation": CODE / "code/02_core_identification/scripts/P36_multidimensional_downstream_integration.py",
        "original_fig1a": CODE / "code/09_figures/scripts/P45_multidimensional_main_figures.py",
        "manuscript_0811": ROOT / "inputs/checkpoints/original_manuscript.docx",
    }
    audit = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "METADATA_AUDIT_COMPLETE_REVIEW_REQUIRED",
        "python": {"executable": sys.executable, "version": sys.version.split()[0],
                   "packages": {name: version(name) for name in
                                ("numpy", "pandas", "geopandas", "pyogrio", "pyproj", "shapely", "scipy", "pyarrow")}},
        "release_manifest_sha256": digest(manifest_path),
        "periods": expected_periods,
        "archives": archives,
        "development_2003_dbf_schema": schema,
        "cohort": cohort,
        "source_files": {label: {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
                         for label, path in sources.items()},
        "read_boundary": {
            "fire_event_records_read": False,
            "holdout_event_records_read": False,
            "fire_payload_opened": ["SHP_ignitions.zip::GFA_v20260408_ignitions_2003.dbf header only"],
            "zip_directory_metadata_read": "all seven archives, including filename years and member sizes",
            "full_archive_bytes_hashed": ["SHP_ignitions.zip; checksum only, no event-value parsing"],
            "crc_payload_validation": "not performed; directory CRC values are not CRC test results",
        },
        "pending": [
            "Development event-level quality, date alignment, units and spatial matching QA",
            "Local fire-season coverage eligibility, including 2025; filenames are insufficient",
            "Pre-holdout freeze of classification/pathway/baseline rules",
            "Human review of the Fig. 1A contract before numerical reconstruction",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "zip_structure.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    (OUT / "readiness_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": audit["status"], "cohort": cohort,
                      "ignition_md5_verified": True, "holdout_event_records_read": False},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
