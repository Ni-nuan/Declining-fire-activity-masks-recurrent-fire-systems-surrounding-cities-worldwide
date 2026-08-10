from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OGR_GEOJSON_MAX_OBJ_SIZE", "0")

import geopandas as gpd
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "raw" / "geoboundaries" / "gbOpen_current"
MANIFEST = OUT / "download_manifest.csv"

ISO_CODES = [
    "AGO",
    "AUS",
    "BOL",
    "BRA",
    "CAF",
    "CHN",
    "CMR",
    "COD",
    "COG",
    "EGY",
    "GMB",
    "GRC",
    "GTM",
    "HND",
    "IDN",
    "IND",
    "IRN",
    "IRQ",
    "KAZ",
    "MLI",
    "MEX",
    "MMR",
    "MOZ",
    "NGA",
    "NIC",
    "PAK",
    "PHL",
    "PRY",
    "RUS",
    "ROU",
    "SDN",
    "SYR",
    "THA",
    "TGO",
    "URY",
    "UKR",
    "USA",
    "VNM",
    "VEN",
    "ZAF",
    "ZMB",
    "ZWE",
]
LEVELS = ["ADM0", "ADM1", "ADM2"]


def download(session: requests.Session, url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    with session.get(url, timeout=180, stream=True) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    temporary.replace(target)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "city-fire-governance-research/1.0"})
    rows = []

    for iso in ISO_CODES:
        for level in LEVELS:
            api_url = f"https://www.geoboundaries.org/api/current/gbOpen/{iso}/{level}/"
            status = "downloaded"
            error = ""
            metadata = None
            try:
                response = session.get(api_url, timeout=60)
                response.raise_for_status()
                metadata = response.json()
                if isinstance(metadata, list):
                    if len(metadata) != 1:
                        raise ValueError(f"Unexpected metadata list length: {len(metadata)}")
                    metadata = metadata[0]
                country_dir = OUT / iso
                metadata_path = country_dir / f"geoBoundaries-{iso}-{level}-metadata.json"
                geojson_path = country_dir / f"geoBoundaries-{iso}-{level}.geojson"
                country_dir.mkdir(parents=True, exist_ok=True)
                metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
                download(session, metadata["gjDownloadURL"], geojson_path)
                layer = gpd.read_file(geojson_path, rows=1)
                if layer.empty or layer.crs is None:
                    raise ValueError("Downloaded layer is empty or lacks a CRS")
                status = "validated"
                print(f"{iso} {level}: {geojson_path.stat().st_size / 1024**2:.1f} MB")
            except Exception as exc:
                status = "unavailable_or_failed"
                error = f"{type(exc).__name__}: {exc}"
                country_dir = OUT / iso
                metadata_path = country_dir / f"geoBoundaries-{iso}-{level}-metadata.json"
                geojson_path = country_dir / f"geoBoundaries-{iso}-{level}.geojson"
                if metadata_path.exists() and geojson_path.exists():
                    try:
                        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                        layer = gpd.read_file(geojson_path, rows=1)
                        if layer.empty or layer.crs is None:
                            raise ValueError("Cached layer is empty or lacks a CRS")
                        status = "validated_cached"
                        print(f"{iso} {level}: validated cached file after API error")
                    except Exception as cache_exc:
                        error += f"; cache validation: {type(cache_exc).__name__}: {cache_exc}"
                        print(f"{iso} {level}: {error}")
                else:
                    print(f"{iso} {level}: {error}")

            rows.append(
                {
                    "iso3": iso,
                    "administrative_level": level,
                    "status": status,
                    "boundary_id": metadata.get("boundaryID", "") if isinstance(metadata, dict) else "",
                    "boundary_year_represented": metadata.get("boundaryYearRepresented", "") if isinstance(metadata, dict) else "",
                    "boundary_source": metadata.get("boundarySource", "") if isinstance(metadata, dict) else "",
                    "boundary_license": metadata.get("boundaryLicense", "") if isinstance(metadata, dict) else "",
                    "api_url": api_url,
                    "download_url": metadata.get("gjDownloadURL", "") if isinstance(metadata, dict) else "",
                    "error": error,
                }
            )
            time.sleep(0.05)

    manifest = pd.DataFrame(rows)
    manifest.to_csv(MANIFEST, index=False, encoding="utf-8-sig")
    failed = manifest[~manifest["status"].str.startswith("validated")]
    print(f"Validated {len(manifest) - len(failed)}/{len(manifest)} layers")
    if not failed.empty:
        print(failed[["iso3", "administrative_level", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
