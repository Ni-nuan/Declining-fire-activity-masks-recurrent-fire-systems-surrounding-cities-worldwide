from __future__ import annotations

from pathlib import Path

import cdsapi
import xarray as xr


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "raw" / "era5_monthly_wind"
DATASET = "reanalysis-era5-single-levels-monthly-means"
YEARS = list(range(2001, 2025))


def valid_year_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 1_000_000:
        return False
    try:
        dataset = xr.open_dataset(path)
        valid = dataset.sizes.get("valid_time") == 12 and {"u10", "v10"}.issubset(dataset.data_vars)
        dataset.close()
        return bool(valid)
    except Exception:
        return False


def valid_combined_file(path: Path, n_years: int) -> bool:
    if not path.exists() or path.stat().st_size <= 1_000_000:
        return False
    try:
        dataset = xr.open_dataset(path)
        valid = dataset.sizes.get("valid_time") == 12 * n_years and {"u10", "v10"}.issubset(dataset.data_vars)
        dataset.close()
        return bool(valid)
    except Exception:
        return False


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [year for year in YEARS if not valid_year_file(OUT / f"era5_monthly_10m_wind_{year}.nc")]
    if not missing:
        print("all ERA5 calendar-year files already exist")
        return

    combined = OUT / f"era5_monthly_10m_wind_batch_{missing[0]}_{missing[-1]}.nc"
    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
        "year": [str(year) for year in missing],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    if not valid_combined_file(combined, len(missing)):
        print(f"requesting {len(missing)} missing years: {missing}")
        cdsapi.Client(quiet=False, timeout=1800).retrieve(DATASET, request, str(combined))
        print(f"downloaded combined file: {combined.stat().st_size:,} bytes")
    else:
        print(f"using existing combined file: {combined.name}")

    dataset = xr.open_dataset(combined)
    encoding = {
        name: {"zlib": True, "complevel": 4, "shuffle": True}
        for name in ["u10", "v10"]
        if name in dataset.data_vars
    }
    for year in missing:
        target = OUT / f"era5_monthly_10m_wind_{year}.nc"
        subset = dataset.sel(valid_time=slice(f"{year}-01-01", f"{year}-12-31"))
        if subset.sizes.get("valid_time") != 12:
            raise ValueError(f"{year} has {subset.sizes.get('valid_time')} monthly records instead of 12")
        subset.to_netcdf(target, engine="netcdf4", encoding=encoding)
        print(f"wrote {target.name}: {target.stat().st_size:,} bytes")
    dataset.close()

    invalid = [year for year in YEARS if not valid_year_file(OUT / f"era5_monthly_10m_wind_{year}.nc")]
    if invalid:
        raise RuntimeError(f"year files missing after split: {invalid}")
    combined.unlink()
    print("all 24 calendar-year files verified; removed temporary combined file")


if __name__ == "__main__":
    main()
