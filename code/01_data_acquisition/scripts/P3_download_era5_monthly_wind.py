from __future__ import annotations

import argparse
from pathlib import Path

import cdsapi


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "raw" / "era5_monthly_wind"
DATASET = "reanalysis-era5-single-levels-monthly-means"


def download_year(client: cdsapi.Client, year: int) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"era5_monthly_10m_wind_{year}.nc"
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"skip {target.name}: {target.stat().st_size:,} bytes")
        return target
    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
        "year": [str(year)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    print(f"request {year}")
    client.retrieve(DATASET, request, str(target))
    print(f"wrote {target.name}: {target.stat().st_size:,} bytes")
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    # GFA fire-season files labelled 2002-2023 can contain ignition dates in adjacent calendar years.
    parser.add_argument("--start-year", type=int, default=2001)
    parser.add_argument("--end-year", type=int, default=2024)
    args = parser.parse_args()
    client = cdsapi.Client(quiet=False, timeout=600)
    for year in range(args.start_year, args.end_year + 1):
        download_year(client, year)


if __name__ == "__main__":
    main()
