from __future__ import annotations

import argparse
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cdsapi


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "cems_fwi_era5_025"
DATASET = "cems-fire-historical-v1"
EWDS_URL = "https://ewds.climate.copernicus.eu/api"
VARIABLES = ["fire_weather_index", "fire_daily_severity_rating"]
MONTHS = [f"{month:02d}" for month in range(1, 13)]
DAYS = [f"{day:02d}" for day in range(1, 32)]


def request_for_year(year: int, area: list[float] | None = None) -> dict:
    request = {
        "product_type": "reanalysis",
        "variable": VARIABLES,
        "dataset_type": "consolidated_dataset",
        "system_version": ["4_1"],
        "year": [str(year)],
        "month": MONTHS,
        "day": DAYS,
        "grid": "0.25/0.25",
        "data_format": "netcdf",
    }
    if area is not None:
        request["area"] = area
    return request


def completed(year_dir: Path) -> bool:
    files = list(year_dir.glob("*.nc")) + list(year_dir.glob("*.nc4"))
    return bool(files) and all(path.stat().st_size > 1024 for path in files)


def extract_download(download: Path, year_dir: Path) -> list[Path]:
    year_dir.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(download):
        archive = year_dir / download.with_suffix(".zip").name
        download.replace(archive)
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                destination = (year_dir / member.filename).resolve()
                if year_dir.resolve() not in destination.parents:
                    raise ValueError(f"Unsafe archive member: {member.filename}")
            bundle.extractall(year_dir)
        return sorted(year_dir.glob("*.nc")) + sorted(year_dir.glob("*.nc4"))

    target = year_dir / f"cems_fwi_dsr_{year_dir.name}.nc"
    download.replace(target)
    return [target]


def download_year(client: cdsapi.Client, year: int, force: bool = False) -> list[Path]:
    year_dir = RAW / str(year)
    if completed(year_dir) and not force:
        print(f"{year}: existing NetCDF files retained")
        return sorted(year_dir.glob("*.nc")) + sorted(year_dir.glob("*.nc4"))

    year_dir.mkdir(parents=True, exist_ok=True)
    request = request_for_year(year)
    (year_dir / "request.json").write_text(
        json.dumps(request, indent=2), encoding="utf-8"
    )
    target = RAW / f"cems_fwi_dsr_{year}.download"
    print(f"{year}: requesting global daily FWI and DSR")
    client.retrieve(DATASET, request, str(target))
    files = extract_download(target, year_dir)
    if not files:
        raise RuntimeError(f"{year}: no NetCDF files found after download")
    print(
        f"{year}: {len(files)} NetCDF file(s), "
        f"{sum(path.stat().st_size for path in files) / 1024**2:.1f} MiB extracted"
    )
    return files


def download_one(year: int, force: bool = False) -> list[Path]:
    client = cdsapi.Client(url=EWDS_URL, quiet=False, timeout=900)
    return download_year(client, year, force=force)


def run_probe(client: cdsapi.Client) -> None:
    probe_dir = RAW / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    request = request_for_year(2002, area=[51.0, -1.0, 50.0, 1.0])
    request["month"] = ["01"]
    request["day"] = ["01"]
    target = RAW / "cems_fwi_probe.download"
    print("Probe: requesting one day over a 1 x 2 degree area")
    client.retrieve(DATASET, request, str(target))
    files = extract_download(target, probe_dir)
    print("Probe files:")
    for path in files:
        print(f"  {path} ({path.stat().st_size} bytes)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download CEMS ERA5-driven daily FWI and DSR at 0.25 degrees."
    )
    parser.add_argument("--start-year", type=int, default=2002)
    parser.add_argument("--end-year", type=int, default=2023)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(url=EWDS_URL, quiet=False, timeout=900)
    if args.probe:
        run_probe(client)
        return
    if args.start_year > args.end_year:
        raise ValueError("start-year must not exceed end-year")
    if args.workers < 1:
        raise ValueError("workers must be at least 1")
    years = range(args.start_year, args.end_year + 1)
    if args.workers == 1:
        for year in years:
            download_year(client, year, force=args.force)
        return

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_one, year, args.force): year for year in years
        }
        for future in as_completed(futures):
            year = futures[future]
            future.result()
            print(f"{year}: completed", flush=True)


if __name__ == "__main__":
    main()
