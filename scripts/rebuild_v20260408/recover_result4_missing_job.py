"""Resolve a missing CDS job by authenticated reads before allowing replacement."""
from datetime import datetime, timedelta, timezone
import time

import requests

from run_result4_weather_production import now, retry_read


def resolve_missing_job(client, batch, record, ledger):
    old_id = record["request_id"]
    evidence = {"old_request_id": old_id, "started_utc": now(), "scans": []}
    record.setdefault("missing_job_checks", []).append(evidence)
    client.client.check_authentication()  # Account response must never be serialized.
    known = {row.get("request_id") for row in ledger.values()}
    cutoff = datetime.fromisoformat(record["submitted_utc"]) - timedelta(minutes=5)
    for scan in range(2):
        try:
            retry_read(lambda _: client.client.get_remote(old_id), record["read_retries"])
            evidence["status"] = "ORIGINAL_JOB_ACCESSIBLE"
            return
        except requests.HTTPError as error:
            assert error.response.status_code == 404, "Only confirmed missing-job404 may be reconciled"
        page = retry_read(lambda _: client.client.get_jobs(limit=50, sortby="-created"), record["read_retries"])
        covered, matches = False, []
        for _ in range(20):
            jobs = page.json["jobs"]
            times = [datetime.fromisoformat(row["created"].replace("Z", "+00:00")) for row in jobs]
            times = [value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc) for value in times]
            assert times == sorted(times, reverse=True)
            assert all(row["jobID"] != old_id for row in jobs), "Job listed but detail404; no replacement allowed"
            for row, created in zip(jobs, times):
                if created < cutoff or row["jobID"] in known or row.get("processID") != batch["dataset"]:
                    continue
                remote = retry_read(lambda _: client.client.get_remote(row["jobID"]), record["read_retries"])
                if retry_read(lambda _: remote.request, record["read_retries"]) == batch["request"]:
                    matches.append(row["jobID"])
            if times and times[-1] < cutoff:
                covered = True
                break
            page = retry_read(lambda _: page.next, record["read_retries"])
            if page is None:
                covered = True
                break
        assert covered, "Incomplete job history; no replacement allowed"
        evidence["scans"].append({"checked_utc": now(), "original_detail404": True, "window_covered": True, "matching_ids": matches})
        assert len(matches) <= 1, "Ambiguous duplicate jobs require review"
        if matches:
            record["request_id"] = matches[0]
            evidence["status"] = "MATCHING_EXISTING_JOB_ADOPTED"
            return
        if scan == 0:
            time.sleep(10)
    evidence["status"] = "AUTHENTICATED404_AND_TWO_COMPLETE_ABSENCE_SCANS"
    record.setdefault("prior_missing_jobs", []).append({"request_id": old_id, "submitted_utc": record["submitted_utc"], "checked_utc": now()})
    record.pop("request_id")
    record.pop("remote_status", None)
    record["status"] = "PENDING"
