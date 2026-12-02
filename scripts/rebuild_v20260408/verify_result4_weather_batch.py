"""Exact field/time/grid and input-value checks for one locked transport batch."""
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

from preflight_result4_daily_retrieval import ROOT, sha
from verify_result4_daily_pilot import validate_values


def verify_batch(raw, folder, batch):
    if zipfile.is_zipfile(raw):
        destination = folder / "members"
        destination.mkdir()
        paths = []
        with zipfile.ZipFile(raw) as bundle:
            entries = [m for m in bundle.infolist() if not m.is_dir()]
            assert 1 <= len(entries) <= len(batch["fields"])
            assert sum(m.file_size for m in entries) <= 10*batch["array_float32_bytes"]+20*1024**2
            assert bundle.testzip() is None
            for member in entries:
                target = (destination / member.filename).resolve()
                assert target.is_relative_to(destination.resolve()) and target.suffix == ".nc"
                assert not target.exists()
                bundle.extract(member, destination)
                paths.append(target)
    else:
        paths = [raw]
    expected_times = pd.date_range(batch["start"], batch["end_exclusive"], inclusive="left",
                                   freq="h" if batch["family"].startswith("ERA5") else "3h")
    assert len(expected_times) == batch["expected_timesteps"]
    north, west, south, east = batch["request"]["area"]
    step = batch["grid_degrees"]
    expected_lat = np.arange(south, north+step/2, step)
    expected_lon = np.arange(west, east+step/2, step)
    assert len(expected_lat)*len(expected_lon) == batch["expected_grid_nodes"]
    fields, files = [], []
    for path in paths:
        with xr.open_dataset(path, engine="netcdf4") as data:
            time_name = "valid_time" if "valid_time" in data.coords else "time"
            assert pd.DatetimeIndex(data[time_name].values).equals(expected_times), "Wrong/duplicate/missing UTC timestamps"
            for name, expected in [("latitude", expected_lat), ("longitude", expected_lon)]:
                actual = np.sort(data[name].values)
                assert actual.shape == expected.shape and np.allclose(actual, expected, rtol=0, atol=1e-8), "Wrong native grid/area"
            assert set(data.data_vars) <= set(batch["fields"]), "Unexpected data field"
            for name in data.data_vars:
                variable = data[name]
                assert set(variable.dims) == {time_name, "latitude", "longitude"}, "Unexpected or absent data dimension"
                assert variable.size == len(expected_times)*batch["expected_grid_nodes"]
                fields.append(validate_values(name, variable.values, variable.attrs.get("units")))
            files.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                          "sha256": sha(path), "dimensions": dict(data.sizes)})
    assert sorted(x["variable"] for x in fields) == sorted(batch["fields"]), "Missing/duplicate field"
    return {"status": "BATCH_INPUT_QA_PASS", "batch_id": batch["batch_id"], "fields": fields, "files": files,
            "expected_start": batch["start"], "expected_end_exclusive": batch["end_exclusive"],
            "scope": "Input quality only; no interpolation, daily aggregation, corrections, or models"}
