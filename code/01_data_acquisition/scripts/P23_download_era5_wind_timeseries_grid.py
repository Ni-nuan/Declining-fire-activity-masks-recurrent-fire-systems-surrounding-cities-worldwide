from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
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
OUT = ROOT / "data" / "raw" / "era5_wind_timeseries_grid"
DATASET = "reanalysis-era5-single-levels-timeseries"
START = "2003-01-01"
END = "2023-12-31"


def expected_hours() -> int:
    return len(pd.date_range(START, f"{END} 23:00", freq="h"))


def point_registry(cities: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for city in cities.itertuples(index=False):
        latitude_step = 0.5
        longitude_step = min(1.5, 0.5 / max(math.cos(math.radians(float(city.city_lat))), 0.35))
        for row, latitude_offset in enumerate((-latitude_step, 0.0, latitude_step)):
            for column, longitude_offset in enumerate((-longitude_step, 0.0, longitude_step)):
                records.append(
                    {
                        "city_id": int(city.city_id),
                        "city_name": city.city_name,
                        "point_id": f"r{row}c{column}",
                        "latitude": max(-89.75, min(89.75, float(city.city_lat) + latitude_offset)),
                        "longitude": max(-179.75, min(179.75, float(city.city_lon) + longitude_offset)),
                    }
                )
    return pd.DataFrame(records)


def validate(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise ValueError(f"Missing ERA5 time-series file: {path}")
    with xr.open_dataset(path) as dataset:
        time_name = "valid_time" if "valid_time" in dataset.coords else "time"
        if dataset.sizes.get(time_name) != expected_hours():
            raise ValueError(f"Unexpected ERA5 time count in {path}: {dict(dataset.sizes)}")
        if not ({"u10", "v10"}.issubset(dataset.data_vars) or len(dataset.data_vars) >= 2):
            raise ValueError(f"Expected two wind variables in {path}: {list(dataset.data_vars)}")


def normalize(download: Path, target: Path) -> None:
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


def download_point(client: cdsapi.Client, point: pd.Series, overwrite: bool) -> Path:
    city_dir = OUT / f"{int(point.city_id)}_{str(point.city_name).replace(' ', '_')}"
    city_dir.mkdir(parents=True, exist_ok=True)
    target = city_dir / f"era5_hourly_wind_{point.point_id}_2003_2023.nc"
    if target.exists() and not overwrite:
        validate(target)
        print(f"cached {target}", flush=True)
        return target
    target.unlink(missing_ok=True)
    partial = target.with_suffix(".download")
    partial.unlink(missing_ok=True)
    request = {
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
        "location": {
            "longitude": float(point.longitude),
            "latitude": float(point.latitude),
        },
        "date": [f"{START}/{END}"],
        "data_format": "netcdf",
    }
    print(f"request ERA5 TS {int(point.city_id)} {point.point_id}", flush=True)
    client.retrieve(DATASET, request, str(partial))
    normalize(partial, target)
    validate(target)
    print(f"validated {target}: {target.stat().st_size:,} bytes", flush=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city-id", type=int)
    parser.add_argument("--point-id")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    cities = pd.read_csv(CITIES)
    registry = point_registry(cities)
    if args.city_id is not None:
        registry = registry[registry["city_id"].eq(args.city_id)]
    if args.point_id is not None:
        registry = registry[registry["point_id"].eq(args.point_id)]
    if registry.empty:
        raise ValueError("No locked ERA5 grid points selected")
    OUT.mkdir(parents=True, exist_ok=True)
    registry.to_csv(OUT / "point_registry.csv", index=False, encoding="utf-8-sig")

    def run(point: pd.Series) -> dict[str, object]:
        error: Exception | None = None
        for attempt in range(1, args.retries + 1):
            try:
                client = cdsapi.Client(quiet=False, timeout=1800)
                path = download_point(client, point, args.overwrite)
                return {
                    **point.to_dict(),
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "status": "validated",
                }
            except Exception as exception:
                error = exception
                print(
                    f"attempt {attempt} failed for {point.city_name} {point.point_id}: {exception}",
                    flush=True,
                )
                if attempt < args.retries:
                    time.sleep(10 * attempt)
        raise RuntimeError(f"ERA5 time-series failed for {point.city_name} {point.point_id}") from error

    records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run, point.copy()) for _, point in registry.iterrows()]
        for future in as_completed(futures):
            records.append(future.result())
    manifest = pd.DataFrame(records).sort_values(["city_id", "point_id"])
    manifest.to_csv(OUT / "download_manifest.csv", index=False, encoding="utf-8-sig")
    print(manifest.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
