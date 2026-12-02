"""Input-only NetCDF value/schema QA for the locked three-task pilot."""
import json
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

from preflight_result4_daily_retrieval import OUT, ROOT, save, sha

UNITS = {
    "u10": {"m s**-1", "m s-1"}, "v10": {"m s**-1", "m s-1"},
    "tcc": {"(0 - 1)", "1", "0-1"}, "t2m": {"K"}, "d2m": {"K"},
    "tp": {"m"}, "blh": {"m"}, "pm2p5": {"kg m**-3", "kg m-3"},
}
BOUNDS = {"u10": (-200, 200), "v10": (-200, 200), "tcc": (-1e-6, 1+1e-6),
          "t2m": (150, 350), "d2m": (150, 350), "tp": (-1e-12, 1),
          "blh": (0, 20000), "pm2p5": (-1e-15, 1e-3)}


def validate_values(name, values, units):
    assert units in UNITS[name], f"Unexpected units for {name}"
    assert np.isfinite(values).all(), f"Nonfinite values for {name}"
    low, high = BOUNDS[name]
    assert values.min() >= low and values.max() <= high, f"Sanity bounds failed for {name}"
    return {"variable": name, "units": units, "values": int(values.size), "nonfinite": 0,
            "minimum": float(values.min()), "maximum": float(values.max())}


def validate_coordinates(data, request, step, hours):
    time_name = "valid_time" if "valid_time" in data.coords else "time"
    times = pd.DatetimeIndex(data[time_name].values)
    expected_times = pd.date_range("2024-01-01", periods=hours, freq="h" if hours == 24 else "3h")
    assert times.equals(expected_times), "Wrong/duplicate/missing pilot UTC timestamps"
    north, west, south, east = request["area"]
    for name, lo, hi in [("latitude", south, north), ("longitude", west, east)]:
        expected = np.arange(lo, hi + step/2, step)
        actual = np.sort(data[name].values)
        assert actual.shape == expected.shape and np.allclose(actual, expected, rtol=0, atol=1e-8), "Wrong grid/area"
    return time_name


def main():
    work = OUT / "copernicus_pilot"
    contract = json.loads((work / "execution_contract.json").read_text())
    reports = []
    for item in contract["requests"]:
        task = item["task"]
        receipt = json.loads((work / f"task_{task}.json").read_text())
        if receipt["status"] != "DOWNLOADED_VALUE_QA_PENDING":
            reports.append({"task": task, "status": "DOWNLOAD_PENDING"})
            continue
        raw = ROOT / receipt["path"]
        assert sha(raw) == receipt["sha256"]
        if zipfile.is_zipfile(raw):
            folder = work / f"task_{task}_members"
            folder.mkdir(exist_ok=True)
            paths = []
            with zipfile.ZipFile(raw) as bundle:
                assert bundle.testzip() is None
                for member in bundle.infolist():
                    if member.is_dir():
                        continue
                    target = (folder / member.filename).resolve()
                    assert target.is_relative_to(folder.resolve()) and target.suffix == ".nc"
                    if not target.exists():
                        bundle.extract(member, folder)
                    else:
                        assert target.stat().st_size == member.file_size
                    paths.append(target)
        else:
            paths = [raw]
        expected = ["u10", "v10", "tcc"] if task == 1 else (["t2m", "d2m", "tp", "blh"] if task == 2 else ["pm2p5"])
        fields = []
        datasets = []
        for path in paths:
            with xr.open_dataset(path, engine="netcdf4") as data:
                validate_coordinates(data, item["request"], 0.25 if task != 3 else 0.75, 24 if task != 3 else 8)
                actual = set(data.data_vars)
                assert actual <= set(expected), "Unexpected data field"
                for name in data.data_vars:
                    assert set(data[name].dims) <= {"valid_time", "time", "latitude", "longitude"}, "Unexpected dimension"
                    fields.append(validate_values(name, data[name].values, data[name].attrs.get("units")))
                datasets.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path), "dimensions": dict(data.sizes)})
        assert sorted(x["variable"] for x in fields) == sorted(expected), "Missing/duplicate fields"
        reports.append({"task": task, "status": "INPUT_VALUE_QA_PASS", "fields": fields, "files": datasets})
    status = "THREE_INPUT_PILOTS_VALUE_QA_PASS" if all(x["status"] == "INPUT_VALUE_QA_PASS" for x in reports) else "PILOTS_PARTIAL_DOWNLOAD_PENDING"
    save(work / "value_verification.json", {"status": status, "tasks": reports,
         "rules": "Finite values, exact units/time/grid and broad physical sanity bounds; no data correction, fit or association analysis",
         "tp_note": "Jan1 timestamps00..23 only; not a full UTC Jan1 accumulation, which needs Jan2 00. Final retrieval endpoint rule unchanged.",
         "pm_conversion": "kg m-3 times 1e9 gives microgram m-3; raw values retained"})
    print(status)


if __name__ == "__main__":
    main()
