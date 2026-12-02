"""Direct official-ARCO acquisition of only the three exact-verified source fields."""
from copy import deepcopy
import argparse
import json
import logging
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import xarray as xr

from preflight_result4_daily_retrieval import BASE, ROOT, failure, save, sha
from probe_result4_arco_values import META, Reader
from run_result4_grib_acceleration import atomic_save
from run_result4_weather_production import now
from verify_result4_weather_batch import verify_batch

OUT = BASE / "55_result4_arco_sources"
PRIOR = BASE / "53_result4_multiyear_grib"
PILOT = BASE / "54_result4_official_arco/value_probe"
FIELDS = {"u10", "v10", "tcc"}


def indices_for(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if np.issubdtype(actual.dtype, np.datetime64):
        actual, expected = actual.astype("datetime64[ns]"), expected.astype("datetime64[ns]")
    descending = actual[0] > actual[-1]
    axis = actual[::-1] if descending else actual
    positions = np.searchsorted(axis, expected)
    assert np.all(positions < len(axis)) and np.array_equal(axis[positions], expected), "Not exact native coordinates"
    indices = len(axis)-1-positions if descending else positions
    ordered = np.sort(indices)
    assert np.array_equal(ordered, np.arange(ordered[0], ordered[-1]+1)), "Missing or duplicate coordinates"
    return slice(ordered[0], ordered[-1]+1), np.argsort(indices)


def parent_ids(task):
    return task.get("parent_batch_ids", [task["parent_batch_id"]])


def prepare():
    assert not OUT.exists(), "Preserve prior execution and reconcile before any recovery"
    pilot = json.loads((PILOT / "verification.json").read_text())
    records = pilot["comparisons"]
    exact = [row for row in records if row["field"] in FIELDS]
    assert len(exact) == 6 and all(row["float32_exact"] and row["nonfinite"] == 0 for row in exact)
    assert sum(row["values"] for row in exact) == 1892232
    full_year = [row for row in exact if row["values"] == 630720]
    assert {row["field"] for row in full_year} == FIELDS
    prior = json.loads((PRIOR / "prospective_contract.json").read_text())
    ledger = json.loads((PRIOR / "run/ledger.json").read_text())
    original_path = BASE / "48_result4_daily_input_batches/weather_batches/prospective_batch_contract.json"
    parents = [row for row in json.loads(original_path.read_text())["requests"] if row["family"] == "ERA5_SOURCE_GRID"]
    tasks, reused, deferred, protected = [], [], [], {str(original_path.relative_to(ROOT)): sha(original_path),
        str(META.relative_to(ROOT)): sha(META), str((PILOT / "verification.json").relative_to(ROOT)): sha(PILOT / "verification.json")}
    for parent in parents:
        children = [row for row in prior["requests"] if parent["batch_id"] in parent_ids(row)]
        assert children
        statuses = {ledger[str(row["batch_id"])]["status"] for row in children}
        if statuses == {"INPUT_QA_PASS"}:
            receipts = []
            for child in children:
                record = ledger[str(child["batch_id"])]
                for key, digest in [("raw_path", "raw_sha256"), ("verification_path", "verification_sha256")]:
                    assert sha(ROOT / record[key]) == record[digest]
                    protected[record[key]] = record[digest]
                receipts.append(deepcopy(record))
            reused.append({"parent_batch_id": parent["batch_id"], "receipts": receipts})
        elif "SUBMITTED" in statuses:
            assert statuses == {"SUBMITTED"}, "Partial or ambiguous in-flight support needs separate reconciliation"
            deferred.append({"parent_batch_id": parent["batch_id"], "transport_ids": [row["batch_id"] for row in children]})
        else:
            assert statuses == {"PENDING"}, "Do not redownload passed fragments"
            task = deepcopy(parent)
            task.update(batch_id=300000 + parent["batch_id"], parent_batch_id=parent["batch_id"], format="arco")
            tasks.append(task)
    assert len(tasks) + len(reused) + len(deferred) == len(parents) == 168
    OUT.mkdir()
    sources = [Path(__file__), Path(__file__).with_name("probe_result4_arco_values.py"),
        Path(__file__).with_name("probe_result4_authorized_arco.py"), Path(__file__).with_name("verify_result4_weather_batch.py"),
        Path(__file__).with_name("verify_result4_daily_pilot.py"), Path(__file__).with_name("preflight_result4_daily_retrieval.py"),
        Path(__file__).with_name("run_result4_weather_production.py"), Path(__file__).with_name("run_result4_grib_acceleration.py")]
    contract = {"created_utc": now(), "authorization": "Prior full acceleration plus explicit 2026-10-26 official ARCO-host CDS-key approval",
        "scope": "Only original pending ERA5_SOURCE_GRID parents; no receiver acquisition or science changes",
        "gate": "Full2013 source grid and2024 common point all1892232 values float32 exact. Receiver differences NOT waived; original all-variable pilot stays REVIEW_REQUIRED.",
        "requests": tasks, "reused_parents": reused, "deferred_inflight_parents": deferred,
        "metadata_sha256": sha(META), "protected": protected,
        "source_hashes": {str(path.relative_to(ROOT)): sha(path) for path in sources},
        "retrieval": "Sequential fixed-host TLS GET; redirects disabled; compressed chunks retained/hashed; existing cache seeded without rerequest",
        "reference_queue": "53 continues unchanged; deferred original in-flight source is not fetched here",
        "receiver_gate": "Original CDS queue remains authoritative; no tolerance or nonzero-tp equivalence assumed",
    }
    save(OUT / "prospective_contract.json", contract)
    save(OUT / "prior_ledger_snapshot.json", ledger)
    save(OUT / "plan_verification.json", {"status": "EXACT_SOURCE_PARENT_PARTITION_PASS", "source_parents": len(parents),
        "new": len(tasks), "reused": len(reused), "deferred": len(deferred), "contract_sha256": sha(OUT / "prospective_contract.json")})
    # Copy only required coordinate/source chunks; preserve all historical pilot files.
    cache = OUT / "chunks"
    cache.mkdir()
    receipts = json.loads((PILOT / "chunks/chunk_receipts.json").read_text())
    seeded = {}
    for key, record in receipts.items():
        if key.split("/")[0] not in FIELDS | {"time", "latitude", "longitude"}:
            continue
        source = PILOT / "chunks" / key
        assert sha(source) == record["sha256"]
        target = cache / key
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
        seeded[key] = {**record, "reused_from": str(source.relative_to(ROOT))}
    save(cache / "chunk_receipts.json", seeded)
    return contract, seeded


def main(resume_snapshot=None):
    logging.disable(logging.CRITICAL)
    if resume_snapshot:
        snapshot = Path(resume_snapshot)
        assert json.loads((snapshot / "recovery_receipt.json").read_text())["worker_stopped"] is True
        assert sha(OUT / "prospective_contract.json") == sha(snapshot / "original_contract.json")
        for filename in ["progress.json", "ledger.json"]:
            assert sha(OUT / filename) == sha(snapshot / filename)
        contract = json.loads((OUT / "prospective_contract.json").read_text())
        for path, digest in contract["source_hashes"].items():
            old_source = snapshot / "original_runner.py" if Path(path).name == Path(__file__).name else ROOT / path
            assert sha(old_source) == digest
        ledger = json.loads((OUT / "ledger.json").read_text())
        for record in ledger.values():
            assert record["status"] == "INPUT_QA_PASS"
            assert sha(ROOT / record["raw_path"]) == record["raw_sha256"]
            assert sha(ROOT / record["verification_path"]) == record["verification_sha256"]
        seeded = json.loads((OUT / "chunks/chunk_receipts.json").read_text())
        assert sha(OUT / "chunks/chunk_receipts.json") == sha(snapshot / "chunk_receipts.json")
        assert all(sha(OUT / "chunks" / key) == record["sha256"] for key, record in seeded.items())
        contract["source_hashes"] = {path: sha(ROOT / path) for path in contract["source_hashes"]}
        save(snapshot / "resume_execution_contract.json", {"created_utc": now(), "source_hashes": contract["source_hashes"],
            "change": "Vectorized exact native-coordinate search only; no change in selected support, values or QA"})
        with (snapshot / "launch_claim.json").open("x") as handle:
            json.dump({"created_utc": now()}, handle)
    else:
        contract, seeded = prepare()
        ledger = {}
    assert all(sha(ROOT / path) == digest for path, digest in contract["protected"].items())
    reader = Reader(OUT / "chunks")
    reader.receipts = seeded
    progress = {"status": "RUNNING", "started_utc": now(), "new_source_parents": len(contract["requests"]),
        "reused_source_parents": len(contract["reused_parents"]), "deferred_source_parents": len(contract["deferred_inflight_parents"]),
        "completed_new_source_parents": len(ledger), "receiver_status": "ORIGINAL_CDS_QUEUE_UNCHANGED"}
    if resume_snapshot:
        progress["resumed_from"] = str(Path(resume_snapshot).relative_to(ROOT))
    atomic_save(OUT / "progress.json", progress)
    started = time.monotonic()
    try:
        lat = reader.read("latitude", [slice(None)])
        lon = reader.read("longitude", [slice(None)])
        assert reader.metadata["time/.zattrs"]["units"] == "seconds since 1970-01-01"
        raw_times = reader.read("time", [slice(None)])
        assert np.all(np.diff(raw_times) == 3600)
        times = pd.to_datetime(raw_times, unit="s")
        assert times.is_unique
        for task in contract["requests"]:
            if str(task["batch_id"]) in ledger:
                continue
            assert all(sha(ROOT / name) == digest for name, digest in contract["source_hashes"].items())
            assert sha(META) == contract["metadata_sha256"]
            progress.update(current_city=task["city_name"], current_batch=task["batch_id"], stage="READ_SOURCE_CHUNKS", updated_utc=now())
            atomic_save(OUT / "progress.json", progress)
            folder = OUT / f"batch_{task['batch_id']:06d}"
            if folder.exists():
                attempt = 1
                while folder.with_name(folder.name + f"_resume_{attempt}").exists():
                    attempt += 1
                folder = folder.with_name(folder.name + f"_resume_{attempt}")
            folder.mkdir()
            save(folder / "request.json", task)
            north, west, south, east = task["request"]["area"]
            expected_lat = np.arange(south, north + .125, .25)
            expected_lon = np.arange(west, east + .125, .25)
            expected_time = pd.date_range(task["start"], task["end_exclusive"], inclusive="left", freq="h")
            ts, _ = indices_for(times.values, expected_time.values)
            ys, _ = indices_for(lat, expected_lat)
            xs, _ = indices_for(lon, expected_lon)
            data = xr.Dataset(coords={"valid_time": times[ts], "latitude": lat[ys], "longitude": lon[xs]})
            for name in task["fields"]:
                assert name in FIELDS
                attrs = reader.metadata[name + "/.zattrs"]
                assert attrs["_ARRAY_DIMENSIONS"] == ["time", "latitude", "longitude"]
                data[name] = xr.DataArray(reader.read(name, [ts, ys, xs]), dims=["valid_time", "latitude", "longitude"],
                    attrs={"units": attrs["units"], "long_name": attrs["long_name"]})
            raw = folder / "source.nc"
            data.to_netcdf(raw, engine="netcdf4")
            data.close()
            qa = verify_batch(raw, folder, task)
            qa.update(transport="Official ARCO geo-chunked ERA5, exact native-hour/grid selection", metadata_sha256=sha(META),
                raw_chunks_receipt=str((OUT / "chunks/chunk_receipts.json").relative_to(ROOT)))
            qa_path = folder / "input_verification.json"
            save(qa_path, qa)
            ledger[str(task["batch_id"])] = {"batch_id": task["batch_id"], "status": "INPUT_QA_PASS", "completed_utc": now(),
                "raw_path": str(raw.relative_to(ROOT)), "raw_sha256": sha(raw),
                "verification_path": str(qa_path.relative_to(ROOT)), "verification_sha256": sha(qa_path), "read_retries": []}
            atomic_save(OUT / "ledger.json", ledger)
            progress.update(completed_new_source_parents=len(ledger), updated_utc=now(), elapsed_seconds=time.monotonic() - started,
                cached_chunks=len(reader.receipts), cached_bytes=sum(row["bytes"] for row in reader.receipts.values()))
            atomic_save(OUT / "progress.json", progress)
            print(json.dumps({"batch": task["batch_id"], "city": task["city_name"], "completed": len(ledger)}), flush=True)
        assert all(sha(ROOT / name) == digest for name, digest in contract["protected"].items())
        progress.update(status="SOURCE_PENDING_PARENTS_FETCHED_RECEIVER_GATE_UNCHANGED", completed_utc=now())
    except Exception as error:
        progress.update(status="SOURCE_ACQUISITION_REVIEW_REQUIRED", error=failure(error), stopped_utc=now())
    finally:
        reader.session.close()
    atomic_save(OUT / "progress.json", progress)
    print(json.dumps(progress), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-snapshot", type=Path)
    main(parser.parse_args().resume_snapshot)
