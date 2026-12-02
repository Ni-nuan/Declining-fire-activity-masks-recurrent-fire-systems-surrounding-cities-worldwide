"""Bounded direct-Zarr samples and exact comparison to passed CDS inputs."""
import itertools
import json
import logging
import time

import numcodecs
import numpy as np
import pandas as pd
import xarray as xr

from preflight_result4_daily_retrieval import BASE, ROOT, failure, save, sha
from probe_result4_authorized_arco import URL, authorized_session
from run_result4_weather_production import now, retry_read

OUT = BASE / "54_result4_official_arco/value_probe"
META = BASE / "54_result4_official_arco/metadata/consolidated_metadata.json"


class Reader:
    def __init__(self, folder):
        self.folder = folder
        self.folder.mkdir(exist_ok=True)
        self.metadata = json.loads(META.read_text(encoding="utf-8"))["metadata"]
        self.session = authorized_session()
        self.receipts = {}

    def chunk(self, name, indices):
        spec = self.metadata[name + "/.zarray"]
        assert spec["zarr_format"] == 2 and spec["filters"] is None and spec["order"] == "C"
        assert spec.get("dimension_separator", ".") == "."
        key = name + "/" + ".".join(map(str, indices))
        path = self.folder / key
        if key not in self.receipts:
            assert not path.exists(), "Unexpected unverified cache file"
            events = []
            started = time.monotonic()
            def fetch(_):
                response = self.session.get(URL + "/" + key, timeout=60, verify=True, allow_redirects=False)
                response.raise_for_status()
                assert response.status_code == 200
                return response.content
            payload = retry_read(fetch, events)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(payload)
            self.receipts[key] = {"bytes": len(payload), "seconds": time.monotonic() - started,
                                  "sha256": sha(path), "read_retries": events}
            save(self.folder / "chunk_receipts.json", self.receipts)
        else:
            assert sha(path) == self.receipts[key]["sha256"]
            payload = path.read_bytes()
        decoded = numcodecs.get_codec(spec["compressor"]).decode(payload) if spec["compressor"] else payload
        array = np.frombuffer(decoded, dtype=np.dtype(spec["dtype"]))
        assert array.size == np.prod(spec["chunks"])
        return array.reshape(spec["chunks"])

    def read(self, name, selections):
        spec = self.metadata[name + "/.zarray"]
        bounds = [part.indices(size) for part, size in zip(selections, spec["shape"], strict=True)]
        assert all(step == 1 and stop > start for start, stop, step in bounds)
        output = np.empty([stop - start for start, stop, _ in bounds], dtype=spec["dtype"])
        ranges = [range(start // width, (stop - 1) // width + 1)
                  for (start, stop, _), width in zip(bounds, spec["chunks"], strict=True)]
        for indices in itertools.product(*ranges):
            block = self.chunk(name, indices)
            source, target = [], []
            for index, width, (start, stop, _) in zip(indices, spec["chunks"], bounds, strict=True):
                offset = index * width
                low, high = max(start, offset), min(stop, offset + width)
                source.append(slice(low - offset, high - offset))
                target.append(slice(low - start, high - start))
            output[tuple(target)] = block[tuple(source)]
        return output


def indices_for(actual, expected):
    indices = np.array([np.flatnonzero(actual == value).item() for value in expected])
    ordered = np.sort(indices)
    assert np.array_equal(ordered, np.arange(ordered[0], ordered[-1] + 1))
    return slice(ordered[0], ordered[-1] + 1), np.argsort(indices)


def main():
    logging.disable(logging.CRITICAL)
    OUT.mkdir()
    receiver = BASE / "47_result4_daily_retrieval_pilot/receiver_replacement_20261021/result_recovery_20261022/value_verification.json"
    source = BASE / "47_result4_daily_retrieval_pilot/copernicus_pilot/value_verification.json"
    references = [ROOT / json.loads(source.read_text())["tasks"][0]["files"][0]["path"]]
    references += [ROOT / row["path"] for row in json.loads(receiver.read_text())["files"]]
    benchmark = BASE / "51_result4_grib_acceleration/run/batch_900000/decoded.nc"
    references.append(benchmark)
    save(OUT / "prospective_contract.json", {
        "created_utc": now(), "authorization": "2026-10-26 explicit official-host CDS-key approval and prior acceleration trials",
        "scope": "Seven fields at common native point lat12 lon13 for 2024-01-01; then three source fields over full passed 2013 city grid",
        "fields": ["u10", "v10", "tcc", "t2m", "d2m", "blh", "tp"],
        "reference_hashes": {str(path.relative_to(ROOT)): sha(path) for path in references},
        "metadata_sha256": sha(META), "comparison": "All sampled values float32 exact, no tolerance or correction; dry pilot tp cannot establish nonzero-precipitation equivalence",
        "raw_policy": "Compressed chunks preserved and hashed; no credentials serialized; no redirects; TLS verified",
        "scope_boundary": "No production switch, aggregation, model or manuscript changes",
    })
    result = {"status": "RUNNING", "started_utc": now(), "comparisons": []}
    save(OUT / "verification.json", result)
    started = time.monotonic()
    reader = Reader(OUT / "chunks")
    try:
        lat = reader.read("latitude", [slice(None)])
        lon = reader.read("longitude", [slice(None)])
        times_raw = reader.read("time", [slice(None)])
        attrs = reader.metadata["time/.zattrs"]
        assert attrs["units"] == "seconds since 1970-01-01"
        times = pd.to_datetime(times_raw, unit="s")
        assert times.is_unique and np.all(np.diff(times_raw) == 3600)
        for path in references:
            with xr.open_dataset(path, engine="netcdf4") as baseline:
                time_name = "valid_time" if "valid_time" in baseline.coords else "time"
                if path != benchmark:
                    baseline = baseline.sel(latitude=[12.0], longitude=[13.0])
                selected_times = pd.DatetimeIndex(baseline[time_name].values)
                time_slice, _ = indices_for(times.values, selected_times.values)
                lat_slice, _ = indices_for(lat, baseline.latitude.values)
                lon_slice, _ = indices_for(lon, baseline.longitude.values)
                for name in baseline.data_vars:
                    if name not in {"u10", "v10", "tcc", "t2m", "d2m", "blh", "tp"}:
                        continue
                    values = reader.read(name, [time_slice, lat_slice, lon_slice])
                    actual = xr.DataArray(values, dims=[time_name, "latitude", "longitude"], coords={
                        time_name: times[time_slice], "latitude": lat[lat_slice], "longitude": lon[lon_slice]})
                    actual = actual.sel(latitude=baseline.latitude, longitude=baseline.longitude)
                    left = actual.values.astype("float32")
                    right = baseline[name].transpose(time_name, "latitude", "longitude").values.astype("float32")
                    record = {"reference": str(path.relative_to(ROOT)), "field": name, "values": int(left.size),
                        "float32_exact": bool(np.array_equal(left, right)),
                        "max_absolute_difference": float(np.max(np.abs(left - right))),
                        "baseline_nonzero": int(np.count_nonzero(right)), "nonfinite": int(np.count_nonzero(~np.isfinite(left)))}
                    result["comparisons"].append(record)
                    save(OUT / "verification.json", result)
                    print(json.dumps(record), flush=True)
        assert all(row["float32_exact"] and row["nonfinite"] == 0 for row in result["comparisons"])
        result["status"] = "SAMPLED_VALUES_FLOAT32_EXACT_PASS_NONZERO_TP_NOT_TESTED"
    except Exception as error:
        result.update(status="PROBE_REVIEW_REQUIRED", error=failure(error))
    finally:
        reader.session.close()
    result.update(completed_utc=now(), elapsed_seconds=time.monotonic() - started,
                  chunks=len(reader.receipts), downloaded_bytes=sum(row["bytes"] for row in reader.receipts.values()))
    save(OUT / "verification.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "comparisons"}), flush=True)


if __name__ == "__main__":
    main()
