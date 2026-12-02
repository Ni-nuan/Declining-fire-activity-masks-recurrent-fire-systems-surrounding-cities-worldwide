"""Decode original ERA5 GRIB without interpolation or scientific transformations."""
from datetime import datetime
import sys

import numpy as np
import pandas as pd
import xarray as xr

from preflight_result4_daily_retrieval import ROOT, sha
from verify_result4_daily_pilot import validate_values

sys.path.insert(0, str(ROOT / ".runtime/grib_reader"))
import eccodes as ec

ALIASES = {"10u": "u10", "10v": "v10", "2t": "t2m", "2d": "d2m",
           "u10": "u10", "v10": "v10", "t2m": "t2m", "d2m": "d2m", "tcc": "tcc", "tp": "tp", "blh": "blh"}


def decode_grib(raw, batch):
    times = pd.date_range(batch["start"], batch["end_exclusive"], inclusive="left", freq="h")
    assert len(times) == batch["expected_timesteps"]
    north, west, south, east = batch["request"]["area"]
    step = batch["grid_degrees"]
    lat = np.arange(south, north+step/2, step)
    lon = np.arange(west, east+step/2, step)
    size = len(lat)*len(lon)
    assert size == batch["expected_grid_nodes"]
    arrays = {field: np.empty((len(times), len(lat), len(lon)), dtype=np.float32) for field in batch["fields"]}
    seen = {field: np.zeros(len(times), dtype=bool) for field in arrays}
    units = {}
    time_lookup = {value: index for index, value in enumerate(times)}
    messages = 0
    with raw.open("rb") as handle:
        while (message := ec.codes_grib_new_from_file(handle)) is not None:
            try:
                assert ec.codes_get(message, "gridType") == "regular_ll"
                field = ALIASES[ec.codes_get(message, "shortName")]
                assert field in arrays, "Unexpected GRIB field"
                valid = datetime.strptime(f"{int(ec.codes_get(message,'validityDate')):08d}{int(ec.codes_get(message,'validityTime')):04d}", "%Y%m%d%H%M")
                index = time_lookup[pd.Timestamp(valid)]
                assert not seen[field][index], "Duplicate GRIB variable/hour"
                assert ec.codes_get(message, "numberOfMissing") == 0
                actual_lat = ec.codes_get_array(message, "latitudes")
                actual_lon = (ec.codes_get_array(message, "longitudes")+180) % 360-180
                assert len(actual_lat) == size and len(actual_lon) == size
                assert np.allclose(np.unique(actual_lat), lat, rtol=0, atol=1e-8)
                assert np.allclose(np.unique(actual_lon), lon, rtol=0, atol=1e-8)
                iy, ix = np.searchsorted(lat, actual_lat), np.searchsorted(lon, actual_lon)
                positions = iy*len(lon)+ix
                assert len(np.unique(positions)) == size, "Duplicated/missing spatial cells"
                values = ec.codes_get_values(message)
                unit = ec.codes_get(message, "units")
                validate_values(field, values, unit)
                assert field not in units or units[field] == unit
                units[field] = unit
                arrays[field][index].flat[positions] = values.astype(np.float32)
                seen[field][index] = True
                messages += 1
            finally:
                ec.codes_release(message)
    assert all(flags.all() for flags in seen.values()), "Missing GRIB variable/hour"
    assert messages == len(times)*len(arrays)
    data = xr.Dataset(coords={"valid_time": times, "latitude": lat, "longitude": lon})
    for field, values in arrays.items():
        data[field] = (("valid_time", "latitude", "longitude"), values)
        data[field].attrs["units"] = units[field]
    return data, {"status": "GRIB_EXACT_INPUT_QA_PASS", "messages": messages, "raw_sha256": sha(raw),
                  "decoder_version": ec.codes_get_api_version(), "float32_cast": "Matches existing NetCDF storage precision; no interpolation or arithmetic correction",
                  "fields": [validate_values(field, values, units[field]) for field, values in arrays.items()]}


def compare_netcdf(data, baseline_files):
    compared = 0
    for path in baseline_files:
        with xr.open_dataset(path, engine="netcdf4") as old:
            time_name = "valid_time" if "valid_time" in old.coords else "time"
            old = old.rename({time_name: "valid_time"}) if time_name != "valid_time" else old
            old = old.sortby("latitude").sortby("longitude")
            for field in old.data_vars:
                actual = data[field].sel(valid_time=old.valid_time, latitude=old.latitude, longitude=old.longitude)
                expected = old[field].transpose("valid_time", "latitude", "longitude").values.astype(np.float32)
                assert np.array_equal(actual.values, expected), "GRIB/NetCDF values differ at float32 precision"
                compared += expected.size
    assert compared == sum(variable.size for variable in data.data_vars.values()), "Incomplete baseline comparison"
    return {"status": "ALL_VALUES_FLOAT32_EXACTLY_EQUAL", "compared_values": compared, "baseline_files": len(baseline_files)}
