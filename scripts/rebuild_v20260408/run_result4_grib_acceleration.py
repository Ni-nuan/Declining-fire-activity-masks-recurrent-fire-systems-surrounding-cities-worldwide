"""Sequential provider jobs, larger native-format batches, parallel local QA."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import logging
import os
from pathlib import Path
import time
import traceback
import warnings

import requests

from preflight_result4_daily_retrieval import BASE, ROOT, failure, make_client, save, sha
from run_result4_weather_production import download_existing, now, reconcile_submission, retry_read, transient
from verify_result4_grib import compare_netcdf, decode_grib
from verify_result4_weather_batch import verify_batch
from recover_result4_missing_job import resolve_missing_job

BASELINE=BASE/"51_result4_grib_acceleration"
OUT=BASELINE/"run"


def atomic_save(path,value):
    temporary=path.with_suffix(path.suffix+".tmp")
    save(temporary,value)
    temporary.replace(path)


def retryable_transport(error):
    return transient(error) or isinstance(error, requests.exceptions.ChunkedEncodingError)


def local_verify(raw_path,folder_path,batch,baseline):
    raw,folder=Path(raw_path),Path(folder_path)
    if batch.get("format")=="grib":
        data,qa=decode_grib(raw,batch)
        try:
            if baseline:
                qa["netcdf_comparison"]=compare_netcdf(data,[ROOT/p for p in baseline])
            converted=folder/"decoded.nc"
            assert not converted.exists()
            data.to_netcdf(converted,engine="netcdf4",encoding={name:{"zlib":True,"complevel":1} for name in data.data_vars})
        finally:
            data.close()
        qa["existing_input_verifier"]=verify_batch(converted,folder,batch)
        qa["decoded_path"]=str(converted.relative_to(ROOT))
        qa["decoded_sha256"]=sha(converted)
    else:
        qa=verify_batch(raw,folder,batch)
    atomic_save(folder/"input_verification.json",qa)
    return {"verification_path":str((folder/"input_verification.json").relative_to(ROOT)),
            "verification_sha256":sha(folder/"input_verification.json")}


def select_pending(tasks,ledger,gate):
    if not gate:
        adopted=[t for t in tasks if not t.get("benchmark_only") and t["format"]=="netcdf" and ledger[str(t["batch_id"])]["status"]!="INPUT_QA_PASS"]
        if adopted:
            return None
        return next((t for t in tasks if t.get("benchmark_only") and ledger[str(t["batch_id"])]["status"]=="PENDING"),None)
    return next((t for t in tasks if ledger[str(t["batch_id"])]["status"]=="PENDING"),None)


def validate_request_cost(client,task,record):
    cost=retry_read(lambda _:client.client.estimate_costs(task["dataset"],task["request"]),record["read_retries"])
    record["cost_check"]={"checked_utc":now(),"cost":cost["cost"],"limit":cost["limit"]}
    assert 0<cost["cost"]<=cost["limit"], "Current server request cost exceeds allowance; no job submitted"
    assert cost["cost"]==task["expected_fields"], "Server field count differs from exact transport plan"


def load_checkpoint(snapshot,contract_path):
    receipt=json.loads((snapshot/"process_recovery.json").read_text())
    assert receipt["worker_absent"] is True and receipt["status"]=="PROCESS_ABSENT_CHECKPOINT_RECOVERY"
    for name in ["progress.json","ledger.json","execution_contract.json","benchmark_gate.json"]:
        assert sha(OUT/name)==sha(snapshot/name), "Checkpoint changed after snapshot"
    runtime_file=snapshot/"previous_runtime_contract.json"
    runtime=json.loads((runtime_file if runtime_file.exists() else snapshot/"execution_contract.json").read_text())
    assert runtime["plan_sha256"]==sha(contract_path)
    for path,digest in runtime["source_hashes"].items():
        source=snapshot/"original_runner.py" if Path(path).name==Path(__file__).name else ROOT/path
        assert sha(source)==digest, "Previous execution source changed"
    for path,digest in runtime["protected"].items():
        assert sha(ROOT/path)==digest
    progress=json.loads((snapshot/"progress.json").read_text())
    missing_stop = (progress["status"] == "STOP_REVIEW_REQUIRED" and progress.get("stage") == "GET_EXISTING_JOB"
                    and progress.get("error", {}).get("http_status") == 404)
    download_stop = (progress["status"] == "STOP_REVIEW_REQUIRED" and progress.get("stage") == "DOWNLOAD"
                     and progress.get("error", {}).get("error_type") == "ChunkedEncodingError")
    if download_stop:
        assert receipt.get("download_recovery") is True and receipt.get("remote_status") == "successful"
        assert receipt["ledger_sha256"] == sha(snapshot/"ledger.json") and receipt["progress_sha256"] == sha(snapshot/"progress.json")
    assert progress["status"] in {"RUNNING","WAITING_NETWORK","RUN_TIME_LIMIT_JOBS_PRESERVED"} or missing_stop or download_stop
    assert not progress.get("local_qa_batches"), "Interrupted local QA requires separate review"
    ledger=json.loads((snapshot/"ledger.json").read_text())
    if retry := receipt.get("failed_job_retry"):
        assert progress["status"] == "RUNNING" and progress["stage"] == "READ_STATUS"
        key = str(progress["current_batch"])
        assert str(retry["batch_id"]) == key and retry["remote_status"] == "failed" and retry["exact_request_match"] is True
        assert receipt["ledger_sha256"] == sha(snapshot/"ledger.json") and receipt["progress_sha256"] == sha(snapshot/"progress.json")
        record = ledger[key]
        assert record["status"] == "SUBMITTED" and record["request_id"] == retry["request_id"]
        assert not record.get("prior_failed_jobs"), "Only one retry of this failed request is authorized"
        record["prior_failed_jobs"] = [{**retry, "submitted_utc": record.pop("submitted_utc")}]
        for field in ("request_id", "remote_status", "checked_utc"):
            record.pop(field, None)
        record["status"] = "PENDING"
    if missing_stop:
        recovery = json.loads((snapshot/"missing_job_recovery.json").read_text())
        key = str(progress["current_batch"])
        assert recovery["status"] == "MISSING_JOB_RECONCILED" and str(recovery["batch_id"]) == key
        assert recovery["snapshot_ledger_sha256"] == sha(snapshot/"ledger.json")
        recovered = recovery["recovered_record"]
        check = recovered["missing_job_checks"][-1]
        assert check["old_request_id"] == ledger[key]["request_id"]
        if recovered["status"] == "PENDING":
            assert check["status"] == "AUTHENTICATED404_AND_TWO_COMPLETE_ABSENCE_SCANS"
            assert len(check["scans"]) == 2 and all(s["window_covered"] and not s["matching_ids"] for s in check["scans"])
            assert "request_id" not in recovered
        else:
            assert recovered["status"] == "SUBMITTED" and check["status"] in {"ORIGINAL_JOB_ACCESSIBLE", "MATCHING_EXISTING_JOB_ADOPTED"}
        ledger[key] = recovered
    for record in ledger.values():
        assert record["status"] in {"PENDING","SUBMITTED","SUBMISSION_STARTED","INPUT_QA_PASS"}, "Interrupted local QA requires separate review"
        if record["status"]=="INPUT_QA_PASS":
            assert sha(ROOT/record["raw_path"])==record["raw_sha256"]
            assert sha(ROOT/record["verification_path"])==record["verification_sha256"]
        elif record["status"]=="SUBMITTED":
            assert record.get("request_id")
    gate=json.loads((snapshot/"benchmark_gate.json").read_text())
    assert gate["status"]=="FULL_YEAR_GRIB_EXACT_COMPARISON_PASS"
    assert sha(ROOT/gate["verification_path"])==gate["verification_sha256"]
    return ledger,progress


def main(resume_snapshot=None,additional_sources=()):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore",category=UserWarning,module="ecmwf.datastores.client")
    contract_path=BASELINE/"prospective_contract.json"
    contract=json.loads(contract_path.read_text())
    assert json.loads((BASELINE/"plan_verification.json").read_text())["contract_sha256"]==sha(contract_path)
    assert all(sha(ROOT/p)==digest for p,digest in contract["protected"].items())
    tasks=[contract["benchmark"]]+contract["requests"]
    lookup={str(t["batch_id"]):t for t in tasks}
    assert len(lookup)==len(tasks)
    restored=load_checkpoint(resume_snapshot,contract_path) if resume_snapshot else None
    if restored:
        with (resume_snapshot/"launch_claim.json").open("x") as handle:
            json.dump({"created_utc":now()},handle)
    else:
        OUT.mkdir()
    ledger={key:{"batch_id":int(key),"status":"PENDING","read_retries":[]} for key in lookup}
    ledger.update(deepcopy(contract["seed_ledger"]))
    if restored:
        ledger=restored[0]
        assert set(ledger)==set(lookup)
    for key,record in ledger.items():
        if record["status"]=="INPUT_QA_PASS":
            assert sha(ROOT/record["raw_path"])==record["raw_sha256"]
            assert sha(ROOT/record["verification_path"])==record["verification_sha256"]
        elif record["status"]=="SUBMITTED":
            folder=OUT/f"batch_{int(key):06d}"
            if restored:
                assert json.loads((folder/"request.json").read_text())==lookup[key]
            else:
                folder.mkdir()
                save(folder/"request.json",lookup[key])
    source_files=[Path(__file__),Path(__file__).with_name("verify_result4_grib.py"),
                  Path(__file__).with_name("prepare_result4_grib_acceleration.py"),
                  Path(__file__).with_name("run_result4_weather_production.py"),
                  Path(__file__).with_name("verify_result4_weather_batch.py"),
                  Path(__file__).with_name("verify_result4_daily_pilot.py"),
                  Path(__file__).with_name("preflight_result4_daily_retrieval.py"),
                  Path(__file__).with_name("recover_result4_missing_job.py"),*additional_sources]
    source_hashes={str(p.relative_to(ROOT)):sha(p) for p in source_files}
    workers=min(os.cpu_count() or 1,8)
    runtime_target=resume_snapshot/"resume_contract.json" if restored else OUT/"execution_contract.json"
    save(runtime_target,{"created_utc":now(),"plan_sha256":sha(contract_path),"source_hashes":source_hashes,
        "provider_jobs":1,"local_qa_processes":workers,"max_run_hours":168,
        "benchmark_gate":"Complete2013 decoded float32 values exactly match12existingNetCDFmonths before new production GRIB",
        "policy":"Sequential provider submissions per ECMWF2026-10-22; process CPU decoding/QA concurrently with next server job",
        "credential_policy":"Existing local configuration only; no raw auth/error responses or signed URLs logged",
        "protected":contract["protected"]})
    progress={"status":"STARTING","started_utc":now(),"local_qa_processes":workers,"provider_jobs_limit":1}
    if restored:
        progress.update(started_utc=restored[1]["started_utc"],resumed_utc=now(),resume_contract=str(runtime_target.relative_to(ROOT)))
    futures={}
    gate=bool(restored)
    if not restored and "benchmark_gate_seed" in contract:
        seeded_gate=contract["benchmark_gate_seed"]
        assert seeded_gate["status"]=="FULL_YEAR_GRIB_EXACT_COMPARISON_PASS"
        assert sha(ROOT/seeded_gate["verification_path"])==seeded_gate["verification_sha256"]
        assert ledger[str(contract["benchmark"]["batch_id"])]["status"]=="INPUT_QA_PASS"
        save(OUT/"benchmark_gate.json",seeded_gate)
        gate=True

    def checkpoint():
        scientific=[t for t in tasks if not t.get("benchmark_only")]
        passed=[t for t in scientific if ledger[str(t["batch_id"])]["status"]=="INPUT_QA_PASS"]
        parents={parent for t in scientific for parent in t.get("parent_batch_ids",[t["parent_batch_id"]])}
        incomplete={parent for t in scientific if ledger[str(t["batch_id"])]["status"]!="INPUT_QA_PASS" for parent in t.get("parent_batch_ids",[t["parent_batch_id"]])}
        progress.update(updated_utc=now(),completed_coverage_units=len(passed),total_coverage_units=len(scientific),
            completed_original_parents=len(parents-incomplete),original_parent_batches=372,
            era5_verified_float32_bytes=sum(t["array_float32_bytes"] for t in passed if t["family"].startswith("ERA5")),
            era5_total_float32_bytes=sum(t["array_float32_bytes"] for t in scientific if t["family"].startswith("ERA5")),
            inflight_batches=[int(k) for k,r in ledger.items() if r["status"] in {"SUBMITTED","SUBMISSION_STARTED"}],
            local_qa_batches=list(futures),benchmark_pass=gate)
        atomic_save(OUT/"ledger.json",ledger)
        atomic_save(OUT/"progress.json",progress)

    checkpoint()
    deadline=time.monotonic()+168*3600
    try:
        client=make_client("https://cds.climate.copernicus.eu/api")
        assert client.verify is True
        # No account information is logged. Ordinary transient errors are handled below.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            while time.monotonic()<deadline:
                assert all(sha(ROOT/p)==digest for p,digest in source_hashes.items())
                for key,future in list(futures.items()):
                    if not future.done():
                        continue
                    result=future.result()
                    ledger[key].update(result,status="INPUT_QA_PASS",completed_utc=now())
                    del futures[key]
                    if lookup[key].get("benchmark_only"):
                        gate=True
                        save(OUT/"benchmark_gate.json",{"status":"FULL_YEAR_GRIB_EXACT_COMPARISON_PASS",**result,"completed_utc":now()})
                    checkpoint()
                active=[lookup[key] for key,r in ledger.items() if r["status"] in {"SUBMITTED","SUBMISSION_STARTED"}]
                assert len(active)<=1
                task=active[0] if active else select_pending(tasks,ledger,gate)
                if task is None:
                    if all(r["status"]=="INPUT_QA_PASS" for r in ledger.values()):
                        assert all(sha(ROOT/p)==digest for p,digest in contract["protected"].items())
                        progress["status"]="ALL_INPUT_QA_PASS"
                        save(OUT/"final_input_verification.json",{"status":"ALL_INPUT_QA_PASS","completed_utc":now(),"original_parent_count":372,"scientific_models_fitted":False})
                        checkpoint()
                        break
                    time.sleep(2)
                    continue
                key=str(task["batch_id"])
                record=ledger[key]
                folder=OUT/f"batch_{int(key):06d}"
                progress.update(status="RUNNING",current_batch=int(key))
                try:
                    if record["status"]=="SUBMISSION_STARTED":
                        progress["stage"]="RECONCILE_SUBMISSION"
                        reconcile_submission(client,task,record,ledger)
                        checkpoint()
                        time.sleep(10)
                        continue
                    if record["status"]=="PENDING":
                        if "multi_year_rule" in contract:
                            progress["stage"]="COST_PREFLIGHT"
                            validate_request_cost(client,task,record)
                            checkpoint()
                        progress["stage"]="SUBMIT_ONCE"
                        if not folder.exists():
                            folder.mkdir()
                            save(folder/"request.json",task)
                        else:
                            assert json.loads((folder/"request.json").read_text())==task
                        record.update(status="SUBMISSION_STARTED",submitted_utc=now())
                        checkpoint()
                        remote=client.client.submit(task["dataset"],task["request"])
                        record.update(status="SUBMITTED",request_id=remote.request_id)
                        checkpoint()
                    else:
                        progress["stage"]="GET_EXISTING_JOB"
                        try:
                            remote=retry_read(lambda _:client.client.get_remote(record["request_id"]),record["read_retries"])
                        except requests.HTTPError as error:
                            if error.response.status_code != 404:
                                raise
                            progress["stage"] = "RECONCILE_MISSING_JOB"
                            checkpoint()
                            resolve_missing_job(client,task,record,ledger)
                            checkpoint()
                            continue
                    progress["stage"]="READ_STATUS"
                    record["remote_status"]=retry_read(lambda _:remote.status,record["read_retries"])
                    record["checked_utc"]=now()
                    checkpoint()
                    assert record["remote_status"] in {"accepted","running","successful"}, "Remote task failed; no automatic replacement"
                    if record["remote_status"]=="successful":
                        progress["stage"]="DOWNLOAD"
                        raw=download_existing(remote,folder,record["read_retries"])
                        record.update(status="LOCAL_QA",raw_path=str(raw.relative_to(ROOT)),raw_sha256=sha(raw),raw_bytes=raw.stat().st_size)
                        futures[key]=pool.submit(local_verify,str(raw),str(folder),task,contract["baseline_files"] if task.get("benchmark_only") else [])
                        checkpoint()
                        # The provider job is finished. Local CPU QA may overlap the next provider job.
                        continue
                except (requests.ConnectionError,requests.Timeout,requests.HTTPError,requests.exceptions.ChunkedEncodingError) as error:
                    if not retryable_transport(error):
                        raise
                    record.setdefault("network_events",[]).append({"utc":now(),**failure(error)})
                    progress.update(status="WAITING_NETWORK",network_error=failure(error))
                    checkpoint()
                time.sleep(60)
            else:
                progress["status"]="RUN_TIME_LIMIT_JOBS_PRESERVED"
    except Exception as error:
        progress.update(status="STOP_REVIEW_REQUIRED",error=failure(error),
            diagnostic_frames=[{"file":Path(frame.filename).name,"line":frame.lineno,"function":frame.name} for frame in traceback.extract_tb(error.__traceback__)])
    finally:
        checkpoint()
        print(json.dumps(progress),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume-snapshot",type=Path)
    main(parser.parse_args().resume_snapshot)
