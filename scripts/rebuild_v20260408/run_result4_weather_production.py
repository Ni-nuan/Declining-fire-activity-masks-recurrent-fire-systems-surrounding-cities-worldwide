"""Bounded, checkpointed execution of the 372 approved meteorological input requests."""
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import shutil
import time
import warnings

import requests

from preflight_result4_daily_retrieval import BASE, ROOT, failure, make_client, save, sha
from verify_result4_weather_batch import verify_batch

PLAN = BASE / "48_result4_daily_input_batches/weather_batches/prospective_batch_contract.json"
PLAN_QA = PLAN.with_name("independent_verification.json")
PILOT = BASE / "47_result4_daily_retrieval_pilot/receiver_replacement_20261021/result_recovery_20261022/combined_pilot_verification.json"
OUT = BASE / "49_result4_weather_production"


def now():
    return datetime.now(timezone.utc).isoformat()


def transient(error):
    status = getattr(getattr(error, "response", None), "status_code", None)
    return isinstance(error, (requests.ConnectionError, requests.Timeout)) or status in {429, 500, 502, 503, 504}


def retry_read(operation, events):
    """Retry existing-resource operations only. Never wrap a job submission in this."""
    for attempt in range(1, 13):
        try:
            return operation(attempt)
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as error:
            retryable = transient(error)
            events.append({"attempt": attempt, **failure(error), "utc": now(), "retryable": retryable})
            if not retryable or attempt == 12:
                raise
            time.sleep(min(5 * 2**(attempt - 1), 60))


def next_pending(batches, ledger, portal):
    return next((b for b in batches if b["portal"] == portal and ledger[str(b["batch_id"])]["status"] == "PENDING"), None)


def download_existing(remote, folder, events):
    def fetch(attempt):
        target = folder / f"download_attempt_{attempt}.bin"
        while target.exists():
            attempt += 1
            target = folder / f"download_attempt_{attempt}.bin"
        remote.download(str(target))
        return target
    return retry_read(fetch, events)


def reconcile_submission(client, batch, record, ledger):
    """Find an unrecorded job, or verify absence twice before allowing another POST."""
    def stamp(value):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    cutoff = stamp(record["submitted_utc"]) - timedelta(minutes=5)
    known = {r["request_id"] for r in ledger.values() if "request_id" in r}
    receipt = {"started_utc": now(), "scans": []}
    record.setdefault("reconciliations", []).append(receipt)
    for scan in range(2):
        page = retry_read(lambda _: client.client.get_jobs(limit=50, sortby="-created"), record["read_retries"])
        candidates = []
        covered = False
        for _ in range(20):
            jobs = page.json["jobs"]
            times = [stamp(j["created"]) for j in jobs]
            assert times == sorted(times, reverse=True), "Unordered job listing"
            candidates.extend(j for j, created in zip(jobs, times) if created >= cutoff and j["jobID"] not in known)
            if times and times[-1] < cutoff:
                covered = True
                break
            page = retry_read(lambda _: page.next, record["read_retries"])
            if page is None:
                covered = True
                break
        assert covered, "Could not cover submission time window"
        matches = []
        for job in candidates:
            if job.get("processID") != batch["dataset"]:
                continue
            remote = retry_read(lambda _: client.client.get_remote(job["jobID"]), record["read_retries"])
            actual = retry_read(lambda _: remote.request, record["read_retries"])
            # Exact parameters are required; unfamiliar server normalization needs review.
            assert actual == batch["request"], "Unmatched recent job parameters; review before retry"
            matches.append(job["jobID"])
        receipt["scans"].append({"checked_utc": now(), "window_fully_covered": covered, "matching_ids": matches})
        if matches:
            receipt["status"] = "EXISTING_JOB_ADOPTED"
            record.update(status="SUBMITTED", request_id=matches[0])
            return
        if scan == 0:
            time.sleep(10)
    receipt["status"] = "NO_REMOTE_JOB_FOUND_TWO_SCANS"
    record.setdefault("prior_submission_attempts", []).append({"submitted_utc": record["submitted_utc"],
        "reconciliation_index": len(record["reconciliations"]) - 1})
    record.update(status="PENDING", reconciled_single_retry=True)


def load_resume(snapshot, auto_network_recovery=False):
    """Resume a verified stop; unresolved submissions or altered inputs are rejected."""
    contract = json.loads((snapshot / "execution_contract.json").read_text())
    progress = json.loads((snapshot / "progress.json").read_text())
    ledger = json.loads((snapshot / "ledger.json").read_text())
    missing_worker = auto_network_recovery and progress["status"] in {"RUNNING", "WAITING_NETWORK", "AUTHENTICATING"}
    if missing_worker:
        receipt = json.loads((snapshot / "process_recovery.json").read_text())
        assert receipt["status"] == "PROCESS_ABSENT_CHECKPOINT_RECOVERY" and receipt["worker_absent"] is True
    else:
        assert progress["status"] == "STOP_PRODUCTION_REVIEW_REQUIRED_NO_RESUBMISSION"
    read_stop = progress.get("failed_stage") == "GET_EXISTING_JOB" and progress.get("error_type") == "ReadTimeout"
    submit_stop = progress.get("failed_stage") == "SUBMIT_ONCE" and progress.get("error_type") == "SSLError"
    assert read_stop or submit_stop or missing_worker
    for name in ("execution_contract.json", "progress.json", "ledger.json"):
        assert sha(OUT / name) == sha(snapshot / name), "Live checkpoint changed since snapshot"
    for path, digest in contract["protected"].items():
        assert sha(ROOT / path) == digest
    previous_runtime = snapshot / "previous_runtime_contract.json"
    runtime = json.loads(previous_runtime.read_text()) if previous_runtime.exists() else contract
    for path, digest in runtime["source_hashes"].items():
        source = snapshot / "original_runner.py" if Path(path).name == Path(__file__).name else ROOT / path
        if Path(path).name != Path(__file__).name and (snapshot / Path(path).name).exists():
            source = snapshot / Path(path).name
        assert sha(source) == digest, "Original execution source changed"
    if submit_stop and not auto_network_recovery:
        receipt = json.loads((snapshot / "submission_reconciliation.json").read_text())
        key = str(progress["failed_batch"])
        assert str(receipt["batch_id"]) == key
        assert receipt["status"] == "NO_REMOTE_JOB_FOUND_TWO_SCANS" and len(receipt["scans"]) == 2
        assert receipt["snapshot_ledger_sha256"] == sha(snapshot / "ledger.json")
        assert receipt["request_sha256"] == sha(OUT / f"batch_{int(key):03d}" / "request.json")
        record = ledger[key]
        assert record["status"] == "SUBMISSION_STARTED" and "request_id" not in record
        record["prior_submission_attempts"] = [{"submitted_utc": record["submitted_utc"], "error_type": "SSLError",
            "reconciliation": str((snapshot / "submission_reconciliation.json").relative_to(ROOT))}]
        record["status"] = "PENDING"
        record["reconciled_single_retry"] = True
    for record in ledger.values():
        allowed = {"PENDING", "SUBMITTED", "INPUT_QA_PASS"}
        if auto_network_recovery:
            allowed.add("SUBMISSION_STARTED")
        assert record["status"] in allowed, "Ambiguous submission or QA state"
        if record["status"] == "INPUT_QA_PASS":
            folder = OUT / f"batch_{record['batch_id']:03d}"
            assert sha(ROOT / record["raw_path"]) == record["raw_sha256"]
            verification = ROOT / record["verification_path"] if "verification_path" in record else folder / "input_verification.json"
            assert sha(verification) == record["verification_sha256"]
        elif record["status"] == "SUBMITTED":
            assert record.get("request_id")
            folder = OUT / f"batch_{record['batch_id']:03d}"
            assert auto_network_recovery or not list(folder.glob("download_attempt_*")), "Partial download needs separate recovery"
        else:
            assert "request_id" not in record
    return contract, ledger, progress


def main(resume_snapshot=None, auto_network_recovery=False, initial_ledger=None, extra_sources=()):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore", category=UserWarning, module="ecmwf.datastores.client")
    plan = json.loads(PLAN.read_text())
    plan_qa = json.loads(PLAN_QA.read_text())
    assert plan_qa["batch_contract_sha256"] == sha(PLAN)
    assert json.loads(PILOT.read_text())["status"] == "THREE_INPUT_PILOTS_VALUE_QA_PASS_WITH_AUTHORIZED_REPLACEMENT"
    batches = plan["requests"]
    count = len(batches)
    assert count == plan_qa["requests"] and len({x["batch_id"] for x in batches}) == count
    assert shutil.disk_usage(ROOT).free >= 10*1024**3
    restored = load_resume(resume_snapshot, auto_network_recovery) if resume_snapshot else None
    if resume_snapshot:
        # Exclusive receipt prevents a second worker using the same recovery snapshot.
        with (resume_snapshot / "launch_claim.json").open("x") as handle:
            json.dump({"created_utc": now()}, handle)
    else:
        OUT.mkdir()  # Exclusive run directory: no second launch/implicit resubmission.
    protected_paths = [PLAN, PLAN_QA, PILOT, PILOT.with_name("value_verification.json"),
                       BASE / "48_result4_daily_input_batches/viirs_extension/progress.json"]
    protected = {str(p.relative_to(ROOT)): sha(p) for p in protected_paths}
    for path, digest in plan.get("protected", {}).items():
        assert sha(ROOT / path) == digest
        protected[path] = digest
    sources = [Path(__file__), Path(__file__).with_name("verify_result4_weather_batch.py"),
               Path(__file__).with_name("verify_result4_daily_pilot.py"),
               Path(__file__).with_name("preflight_result4_daily_retrieval.py"), *extra_sources]
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    contract_target = resume_snapshot / "resume_contract.json" if resume_snapshot else OUT / "execution_contract.json"
    save(contract_target, {
        "authorization": "2026-10-22 author explicitly continues to formal meteorological input batches after three pilots PASS",
        "created_utc": now(), "batch_plan_sha256": sha(PLAN), "batch_requests": count,
        "max_inflight": 2, "max_per_portal": 1, "new_request_rule": "One POST per attempt; automatic network recovery checks existing jobs before any replacement POST" if auto_network_recovery else "One POST per pending batch; no automatic POST retry",
        "read_retry": "Existing queries/downloads:12 attempts with5s to60s backoff; authorized network recovery waits60s then continues until run deadline; ambiguous POST reconciled before any retry; TLS retained",
        "stop_rule": "404/rejected/failed/data QA or unresolved request-matching ambiguity stops; network failures pause and retry with reconciliation when authorized; no automatic resplit or tolerance changes",
        "auto_network_recovery": auto_network_recovery,
        "network_recovery_authorization": "2026-10-22 author explicitly requests automatic retries/recovery without waiting for further instructions" if auto_network_recovery else None,
        "max_run_hours": 168, "poll_seconds": 60,
        "scientific_scope": "Same12cities/variables/date/area/nativegrids and12precip endpoints; raw files retained; no aggregation/interpolation/models/Word/Methods",
        "credentials": "Existing local configuration in memory only; no account metadata/raw diagnostics/signed URLs logged",
        "protected": protected, "source_hashes": source_hashes,
        "resume_authorization": "Author requests recovery from network interruption; preserve completed inputs and existing job IDs" if resume_snapshot else None,
        "resume_snapshot": str(resume_snapshot.relative_to(ROOT)) if resume_snapshot else None,
    })
    ledger = {str(b["batch_id"]): {"batch_id": b["batch_id"], "status": "PENDING", "read_retries": []} for b in batches}
    if initial_ledger:
        assert not restored and set(initial_ledger) <= set(ledger)
        for key, record in initial_ledger.items():
            assert record["status"] == "INPUT_QA_PASS" and str(record["batch_id"]) == key
            assert sha(ROOT / record["raw_path"]) == record["raw_sha256"]
            assert sha(ROOT / record["verification_path"]) == record["verification_sha256"]
            ledger[key] = record
    progress = {"status": "AUTHENTICATING", "started_utc": now(), "total_batches": count}
    if restored:
        _, ledger, prior_progress = restored
        progress["started_utc"] = prior_progress["started_utc"]
        progress["resumed_utc"] = now()
        progress["resume_contract"] = str(contract_target.relative_to(ROOT))
    stage, current_id = "AUTHENTICATION", None

    def checkpoint():
        progress.update(updated_utc=now(), completed_batches=sum(r["status"] == "INPUT_QA_PASS" for r in ledger.values()),
                        submitted_batches=sum("request_id" in r for r in ledger.values()),
                        inflight_batches=[r["batch_id"] for r in ledger.values() if r["status"] in {"SUBMITTED", "SUBMISSION_STARTED"}],
                        downloaded_bytes=sum(r.get("raw_bytes", 0) for r in ledger.values()))
        if "original_parent_batches" in plan:
            parents = {b["parent_batch_id"] for b in batches}
            completed_parents = {b["parent_batch_id"] for b in batches if ledger[str(b["batch_id"])]["status"] == "INPUT_QA_PASS"}
            incomplete_parents = {b["parent_batch_id"] for b in batches if ledger[str(b["batch_id"])]["status"] != "INPUT_QA_PASS"}
            progress.update(original_parent_batches=len(parents), completed_original_parents=len(completed_parents-incomplete_parents))
        save(OUT / "ledger.json", ledger)
        save(OUT / "progress.json", progress)

    def process_batch(batch, portal):
        nonlocal stage, current_id
        current_id = str(batch["batch_id"])
        record = ledger[current_id]
        folder = OUT / f"batch_{batch['batch_id']:03d}"
        if record["status"] == "SUBMISSION_STARTED":
            assert auto_network_recovery
            stage = "RECONCILE_SUBMISSION"
            reconcile_submission(clients[portal], batch, record, ledger)
            checkpoint()
            return
        if record["status"] == "PENDING":
            stage = "SUBMIT_ONCE"
            if record.get("reconciled_single_retry"):
                assert json.loads((folder / "request.json").read_text()) == batch
            else:
                folder.mkdir()
                save(folder / "request.json", batch)
            record.update(status="SUBMISSION_STARTED", submitted_utc=now())
            checkpoint()
            remote = clients[portal].client.submit(batch["dataset"], batch["request"])
            record.update(status="SUBMITTED", request_id=remote.request_id)
            checkpoint()
        else:
            stage = "GET_EXISTING_JOB"
            remote = retry_read(lambda _: clients[portal].client.get_remote(record["request_id"]), record["read_retries"])
        stage = "READ_JOB_STATUS"
        record["remote_status"] = retry_read(lambda _: remote.status, record["read_retries"])
        record["checked_utc"] = now()
        checkpoint()
        if record["remote_status"] in {"failed", "rejected", "dismissed"}:
            raise RuntimeError("Remote failure; no automatic replacement")
        if record["remote_status"] == "successful":
            stage = "DOWNLOAD_EXISTING_RESULT"
            raw = download_existing(remote, folder, record["read_retries"])
            record.update(raw_path=str(raw.relative_to(ROOT)), raw_bytes=raw.stat().st_size, raw_sha256=sha(raw))
            stage = "BATCH_INPUT_QA"
            qa = verify_batch(raw, folder, batch)
            save(folder / "input_verification.json", qa)
            record.update(status="INPUT_QA_PASS", verification_sha256=sha(folder / "input_verification.json"), completed_utc=now())
            checkpoint()

    checkpoint()
    deadline = time.monotonic()+168*3600
    try:
        portals = list(dict.fromkeys(b["portal"] for b in batches))
        assert set(portals) == {"https://cds.climate.copernicus.eu/api", "https://ads.atmosphere.copernicus.eu/api"}
        clients = {}
        for portal in portals:
            clients[portal] = make_client(portal)
            assert clients[portal].verify is True, "TLS verification must remain enabled"
            while True:
                try:
                    retry_read(lambda _: clients[portal].client.check_authentication(), progress.setdefault("access_retries", []))
                    break
                except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as error:
                    if not auto_network_recovery or not transient(error) or time.monotonic() >= deadline:
                        raise
                    progress.update(status="WAITING_NETWORK", network_error=failure(error))
                    checkpoint()
                    time.sleep(60)
        # Confirm every existing job before allowing any additional pending POST.
        if restored and not auto_network_recovery:
            for batch in batches:
                current_id = str(batch["batch_id"])
                record = ledger[current_id]
                if record["status"] != "SUBMITTED":
                    continue
                stage = "GET_EXISTING_JOB"
                remote = retry_read(lambda _: clients[batch["portal"]].client.get_remote(record["request_id"]), record["read_retries"])
                record["remote_status"] = retry_read(lambda _: remote.status, record["read_retries"])
                record["checked_utc"] = now()
                assert record["remote_status"] in {"accepted", "running", "successful"}, "Existing job unavailable"
            checkpoint()
        progress["status"] = "RUNNING"
        while time.monotonic() < deadline:
            assert all(sha(ROOT/p) == v for p, v in source_hashes.items()), "Production source changed during run"
            for portal in portals:
                active = [b for b in batches if b["portal"] == portal and ledger[str(b["batch_id"])]["status"] in {"SUBMITTED", "SUBMISSION_STARTED"}]
                assert len(active) <= 1
                batch = active[0] if active else next_pending(batches, ledger, portal)
                if batch is None:
                    continue
                try:
                    progress["status"] = "RUNNING"
                    process_batch(batch, portal)
                except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as error:
                    if not auto_network_recovery or not transient(error):
                        raise
                    progress.update(status="WAITING_NETWORK", network_error=failure(error), network_stage=stage, network_batch=current_id)
                    ledger[current_id].setdefault("network_events", []).append({"utc": now(), "stage": stage, **failure(error)})
                    checkpoint()
            if progress["completed_batches"] == count:
                assert all(sha(ROOT/p) == digest for p, digest in protected.items())
                save(OUT / "final_input_verification.json", {"status": f"ALL{count}_BATCH_INPUT_QA_PASS", "completed_utc": now(),
                    "batch_plan_sha256": sha(PLAN), "ledger_sha256": sha(OUT / "ledger.json"),
                    "protected_inputs_unchanged": True, "scientific_models_fitted": False})
                progress["status"] = f"ALL{count}_BATCH_INPUT_QA_PASS"
                break
            time.sleep(60)
        else:
            progress["status"] = "RUN_TIME_LIMIT_EXISTING_JOBS_PRESERVED_NO_RESUBMISSION"
    except Exception as error:
        progress.update(failure(error))
        progress.update(status="STOP_PRODUCTION_REVIEW_REQUIRED_NO_RESUBMISSION", failed_stage=stage, failed_batch=current_id)
    finally:
        progress["protected_inputs_unchanged"] = all(sha(ROOT/p) == v for p, v in protected.items())
        checkpoint()
        print(json.dumps({k: progress.get(k) for k in ["status", "completed_batches", "submitted_batches", "failed_stage", "failed_batch", "error_type", "http_status"]}), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-snapshot", type=Path)
    parser.add_argument("--auto-network-recovery", action="store_true")
    args = parser.parse_args()
    main(args.resume_snapshot, args.auto_network_recovery)
