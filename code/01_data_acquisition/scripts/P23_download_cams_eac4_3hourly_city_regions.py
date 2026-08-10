from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import shutil
import time
import zipfile
from pathlib import Path

import cdsapi
import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parents[3]
CITIES = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "Source_receptor_smoke_validation"
    / "preregistered_city_regions.csv"
)
OUT = ROOT / "data" / "raw" / "cams_eac4_3hourly_city_regions"
DATASET = "cams-global-reanalysis-eac4"
ADS_URL = "https://ads.atmosphere.copernicus.eu/api"
TIMES = [f"{hour:02d}:00" for hour in range(0, 24, 3)]


def expected_steps(start_year: int, end_year: int) -> int:
    return len(pd.date_range(f"{start_year}-01-01", f"{end_year + 1}-01-01", freq="3h", inclusive="left"))


def validate(path: Path, start_year: int, end_year: int, minimum_variables: int) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty CAMS file: {path}")
    with xr.open_dataset(path) as dataset:
        time_name = "valid_time" if "valid_time" in dataset.coords else "time"
        if time_name not in dataset.coords:
            raise ValueError(f"No time coordinate in {path}")
        if dataset.sizes[time_name] != expected_steps(start_year, end_year):
            raise ValueError(
                f"Unexpected CAMS time count in {path}: {dataset.sizes[time_name]}"
            )
        if len(dataset.data_vars) < minimum_variables:
            raise ValueError(f"Expected {minimum_variables} receptor variables in {path}: {list(dataset.data_vars)}")


def normalize_download(download: Path, target: Path) -> None:
    if not zipfile.is_zipfile(download):
        download.replace(target)
        return
    extract = target.parent / f"_{target.stem}_extract"
    if extract.exists():
        shutil.rmtree(extract)
    extract.mkdir(parents=True)
    with zipfile.ZipFile(download) as archive:
        archive.extractall(extract)
    members = sorted(extract.rglob("*.nc"))
    if not members:
        raise ValueError(f"No NetCDF member in {download}")
    datasets = [xr.open_dataset(member) for member in members]
    complete = False
    try:
        merged = xr.merge(datasets, compat="override", join="outer")
        encoding = {
            name: {"zlib": True, "complevel": 3, "shuffle": True}
            for name in merged.data_vars
        }
        merged.to_netcdf(target, engine="netcdf4", encoding=encoding)
        complete = True
    finally:
        for dataset in datasets:
            dataset.close()
        shutil.rmtree(extract)
        if complete:
            download.unlink(missing_ok=True)


def download_block(
    client: cdsapi.Client,
    city: pd.Series,
    start_year: int,
    end_year: int,
    overwrite: bool,
    variables: list[str],
    tag: str,
) -> Path:
    city_dir = OUT / f"{int(city.city_id)}_{str(city.city_name).replace(' ', '_')}"
    city_dir.mkdir(parents=True, exist_ok=True)
    target = city_dir / f"cams_eac4_3hourly_{tag}_{start_year}_{end_year}.nc"
    if target.exists() and not overwrite:
        validate(target, start_year, end_year, len(variables))
        print(f"cached {target}", flush=True)
        return target
    target.unlink(missing_ok=True)
    partial = target.with_suffix(".download")
    partial.unlink(missing_ok=True)
    lat = float(city.city_lat)
    lon = float(city.city_lon)
    request = {
        "variable": variables,
        "date": [f"{start_year}-01-01/{end_year}-12-31"],
        "time": TIMES,
        "area": [
            min(90.0, lat + 1.5),
            max(-180.0, lon - 1.5),
            max(-90.0, lat - 1.5),
            min(180.0, lon + 1.5),
        ],
        "data_format": "netcdf_zip",
    }
    print(f"request CAMS {int(city.city_id)} {start_year}-{end_year}", flush=True)
    client.retrieve(DATASET, request, str(partial))
    normalize_download(partial, target)
    validate(target, start_year, end_year, len(variables))
    print(f"validated {target}: {target.stat().st_size:,} bytes", flush=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city-id", type=int)
    parser.add_argument("--start-year", type=int, default=2003)
    parser.add_argument("--end-year", type=int, default=2023)
    parser.add_argument("--block-years", type=int, default=7)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--variables",
        nargs="+",
        choices=["pm2p5", "omaod550", "duaod550"],
        default=["pm2p5", "omaod550", "duaod550"],
    )
    args = parser.parse_args()
    cities = pd.read_csv(CITIES)
    if args.city_id is not None:
        cities = cities[cities["city_id"].eq(args.city_id)]
        if cities.empty:
            raise ValueError(f"City {args.city_id} is not in the locked list")
    OUT.mkdir(parents=True, exist_ok=True)
    variable_lookup = {
        "pm2p5": "particulate_matter_2.5um",
        "omaod550": "organic_matter_aerosol_optical_depth_550nm",
        "duaod550": "dust_aerosol_optical_depth_550nm",
    }
    selected_variables = [variable_lookup[name] for name in args.variables]
    tag = "_".join(args.variables)
    tasks: list[tuple[pd.Series, int, int]] = []
    for _, city in cities.sort_values("selection_order").iterrows():
        for start in range(args.start_year, args.end_year + 1, args.block_years):
            end = min(start + args.block_years - 1, args.end_year)
            tasks.append((city.copy(), start, end))

    def run_task(task: tuple[pd.Series, int, int]) -> dict[str, object]:
        city, start, end = task
        error: Exception | None = None
        for attempt in range(1, args.retries + 1):
            try:
                client = cdsapi.Client(url=ADS_URL, quiet=False, timeout=1800)
                path = download_block(
                    client,
                    city,
                    start,
                    end,
                    args.overwrite,
                    selected_variables,
                    tag,
                )
                return {
                    "city_id": int(city.city_id),
                    "city_name": city.city_name,
                    "start_year": start,
                    "end_year": end,
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "status": "validated",
                }
            except Exception as exception:
                error = exception
                print(f"attempt {attempt} failed for {city.city_name} {start}-{end}: {exception}", flush=True)
                if attempt < args.retries:
                    time.sleep(15 * attempt)
        raise RuntimeError(f"CAMS download failed for {city.city_name} {start}-{end}") from error

    records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_task, task): task for task in tasks}
        for future in as_completed(futures):
            records.append(future.result())
    manifest = pd.DataFrame(records)
    manifest = manifest.sort_values(["city_id", "start_year"])
    manifest.to_csv(OUT / "download_manifest.csv", index=False, encoding="utf-8-sig")
    print(manifest.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
