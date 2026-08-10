from __future__ import annotations

import csv
import gzip
import hashlib
import shutil
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

import certifi


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "raw" / "gosif_gpp_annual"
BASE_URL = "https://data.globalecology.unh.edu/data/GOSIF-GPP_v2/Annual/Mean"
YEARS = range(2001, 2025)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_year(year: int) -> Path:
    target = OUT / f"GOSIF_GPP_{year}_Mean.tif"
    if target.exists() and target.stat().st_size > 0:
        return target

    url = f"{BASE_URL}/GOSIF_GPP_{year}_Mean.tif.gz"
    part = target.with_suffix(".tif.part")
    context = ssl.create_default_context(cafile=certifi.where())
    for attempt in range(1, 6):
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(request, timeout=180, context=context) as response:
                with gzip.GzipFile(fileobj=response) as compressed:
                    with part.open("wb") as destination:
                        shutil.copyfileobj(compressed, destination, length=1024 * 1024)
            part.replace(target)
            break
        except (EOFError, OSError, TimeoutError, urllib.error.URLError):
            part.unlink(missing_ok=True)
            if attempt == 5:
                raise
            time.sleep(3 * attempt)
    return target


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for year in YEARS:
        path = download_year(year)
        rows.append(
            {
                "year": year,
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "source_url": f"{BASE_URL}/{path.name}.gz",
            }
        )
        print(f"{year}: {path.name} ({path.stat().st_size / 1024**2:.1f} MiB)")

    with (OUT / "download_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
