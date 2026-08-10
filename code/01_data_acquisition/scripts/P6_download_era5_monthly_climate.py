from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import zipfile

import cdsapi
import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "raw" / "era5_monthly_climate"
DATASET = "reanalysis-era5-single-levels-monthly-means"
YEARS = list(range(2001, 2025))


def valid_year_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 1_000_000:
        return False
    try:
        with xr.open_dataset(path) as dataset:
            return bool(
                dataset.sizes.get("valid_time") == 12
                and {"t2m", "tp"}.issubset(dataset.data_vars)
            )
    except Exception:
        return False


def normalize_download(download: Path, target: Path) -> None:
    if not zipfile.is_zipfile(download):
        download.replace(target)
        return
    extract_dir = OUT / f"_{target.stem}_extract"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True)
    with zipfile.ZipFile(download) as archive:
        archive.extractall(extract_dir)
    paths = sorted(extract_dir.glob("*.nc"))
    if not paths:
        raise ValueError(f"No netCDF members in {download}")
    datasets = [xr.open_dataset(path) for path in paths]
    completed = False
    try:
        for dataset in datasets:
            normalized_time = pd.DatetimeIndex(dataset["valid_time"].to_numpy()).to_period("M").to_timestamp()
            dataset.coords["valid_time"] = normalized_time
        merged = xr.merge(datasets, compat="override", join="exact")
        encoding = {
            name: {"zlib": True, "complevel": 4, "shuffle": True}
            for name in ["t2m", "tp"]
            if name in merged.data_vars
        }
        merged.to_netcdf(target, engine="netcdf4", encoding=encoding)
        completed = True
    finally:
        for dataset in datasets:
            dataset.close()
        shutil.rmtree(extract_dir)
        if completed:
            download.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=YEARS[0])
    parser.add_argument("--end-year", type=int, default=YEARS[-1])
    args = parser.parse_args()
    selected_years = [year for year in YEARS if args.start_year <= year <= args.end_year]
    if not selected_years:
        raise ValueError("No years selected")
    OUT.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(quiet=False, timeout=1200)
    request_base = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["2m_temperature", "total_precipitation"],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    for year in selected_years:
        target = OUT / f"era5_monthly_temperature_precipitation_{year}.nc"
        if valid_year_file(target):
            print(f"skip {target.name}: {target.stat().st_size:,} bytes")
            continue
        partial = target.with_suffix(".nc.part")
        partial.unlink(missing_ok=True)
        request = {**request_base, "year": [str(year)]}
        if target.exists() and zipfile.is_zipfile(target):
            print(f"normalize cached archive for {year}")
            normalize_download(target, target.with_suffix(".nc.converted"))
            target.with_suffix(".nc.converted").replace(target)
        else:
            target.unlink(missing_ok=True)
            print(f"request {year}")
            client.retrieve(DATASET, request, str(partial))
            normalize_download(partial, target)
        if not valid_year_file(target):
            raise ValueError(f"Invalid ERA5 climate file: {target}")
        print(f"validated {target.name}: {target.stat().st_size:,} bytes")
    print("all ERA5 monthly climate files validated")


if __name__ == "__main__":
    main()
