"""Exact fixed-point extraction of downloaded missing-weather rectangles."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from audit_result3_selected_perimeters import sha, save_json

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "31_result3_weather_extension_inputs"
REQUIREMENTS = BASE / "29_result3_module_extension_readiness/weather_missing_point_date_requirements.csv"


def main():
    assert not (OUT / "point_extraction_verification.json").exists()
    report = json.loads((OUT / "download_progress.json").read_text())
    assert report["status"] == "INPUT_DOWNLOAD_HEADERS_PASS_POINT_VALUES_PENDING", "Complete the fixed requests before extracting; no partial model"
    required = pd.read_csv(REQUIREMENTS)
    required["first_missing"], required["last_missing"] = pd.to_datetime(required.first_missing), pd.to_datetime(required.last_missing)
    all_dates = pd.date_range(required.first_missing.min(), required.last_missing.max())
    # Retain the original immutable14037-column index, including NaN at unneeded dates/points.
    values = np.full((len(all_dates), 14037), np.nan, dtype=np.float32)
    checked, summaries = 0, []
    for item in report["files"]:
        path = ROOT / item["path"]
        assert sha(path) == item["sha256"]
        needed = required.loc[required.calendar_year.eq(item["calendar_year"])].sort_values("point_id")
        with xr.open_dataset(path, mask_and_scale=True) as data:
            points = xr.DataArray(needed.point_id.to_numpy(), dims="point")
            sampled = data.fwinx.sel(latitude=xr.DataArray(needed.latitude.to_numpy(), dims="point", coords={"point":points}),
                longitude=xr.DataArray(needed.longitude.to_numpy(), dims="point", coords={"point":points})).transpose("valid_time", "point")
            result = sampled.to_numpy().astype(np.float32)
            dates = pd.DatetimeIndex(data.valid_time.to_numpy())
            mask = (dates.to_numpy()[:, None] >= needed.first_missing.to_numpy()[None, :]) & (dates.to_numpy()[:, None] <= needed.last_missing.to_numpy()[None, :])
            assert np.isfinite(result[mask]).all() and (result[mask] >= 0).all(), "New required point-day missing/range conflict: do not change old spatial mask"
            result[~mask] = np.nan
            rows = all_dates.get_indexer(dates)
            assert (rows >= 0).all()
            values[np.ix_(rows, needed.point_id.to_numpy())] = result
            checked += int(mask.sum())
            summaries.append(dict(year=item["calendar_year"], points=len(needed), required_point_days=int(mask.sum()),
                minimum=float(result[mask].min()), maximum=float(result[mask].max()), raw_sha256=item["sha256"]))
    assert checked == 4573177
    np.save(OUT / "required_daily_fwi_extension.npy", values, allow_pickle=False)
    pd.DataFrame({"date":all_dates}).to_csv(OUT / "required_daily_dates.csv", index=False)
    save_json(OUT / "point_extraction_verification.json", dict(status="EXACT_POINT_DATE_EXTRACTION_PASS_ANNUAL_CALIBRATION_PENDING",
        required_point_days_checked=checked, years=summaries, original_point_index_columns=14037,
        no_interpolation=True, no_new_missing_mask=True, no_weather_models=True,
        requirement_sha256=sha(REQUIREMENTS), array_sha256=sha(OUT / "required_daily_fwi_extension.npy"), script_sha256=sha(Path(__file__))))
    print("Fixed-point missing-weather extraction and completeness PASS; annual model extension remains separate", flush=True)


if __name__ == "__main__":
    main()
