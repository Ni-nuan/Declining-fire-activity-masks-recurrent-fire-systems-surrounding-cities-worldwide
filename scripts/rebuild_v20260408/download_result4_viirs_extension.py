"""Fetch only the thirteen locked missing VIIRS containers, with a pinned host key."""
from datetime import datetime, timezone
import base64
import csv
import gzip
import hashlib
import importlib.util
import json
import logging
from pathlib import Path

import pandas as pd
import paramiko

from preflight_result4_daily_retrieval import BASE, ROOT, failure, save, sha

OUT = BASE / "48_result4_daily_input_batches"
PREFLIGHT = BASE / "47_result4_daily_retrieval_pilot/viirs_authorized_session"
HEADER = "YYYYMMDD,HHMM,Line,Sample,Lat,Lon,T4,T5,MeanT4,MeanT5,MeanDT,MADT4,MADT5,MADDT,FRP,Rad13,Mean13,AdjC,AdjW,WinS,Confidence,DNFlag,SZA,SAA,VZA,VAA,Glint,Type,PixArea".split(",")


def now():
    return datetime.now(timezone.utc).isoformat()


class PinnedHost(paramiko.MissingHostKeyPolicy):
    def __init__(self, identity):
        self.identity = identity

    def missing_host_key(self, client, hostname, key):
        fingerprint = "SHA256:" + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
        assert hostname == self.identity["host"] and key.get_name() == self.identity["key_type"]
        assert fingerprint == self.identity["fingerprint"], "Server key changed: stop, never automatically accept"
        client.get_host_keys().add(hostname, key.get_name(), key)


def verify_container(path, month):
    # Complete traversal checks gzip CRC; input-date QA is not a fire/PM analysis.
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        assert next(csv.reader(handle)) == HEADER, "Unexpected monthly CSV schema"
        while handle.read(8*1024*1024):
            pass
    rows, minimum, maximum, days = 0, None, None, set()
    for chunk in pd.read_csv(path, compression="gzip", usecols=["YYYYMMDD", "HHMM"],
                             dtype={"YYYYMMDD": str, "HHMM": str}, chunksize=200000):
        assert chunk.notna().all().all()
        assert chunk.YYYYMMDD.str.fullmatch(r"\d{8}").all()
        assert chunk.YYYYMMDD.str.startswith(month).all(), "Out-of-month dates"
        dates = pd.to_datetime(chunk.YYYYMMDD, format="%Y%m%d", errors="raise")
        assert chunk.HHMM.str.fullmatch(r"\d{1,4}").all()
        times = chunk.HHMM.astype(int)
        assert ((times//100 < 24) & (times%100 < 60)).all(), "Invalid UTC HHMM"
        first, last = dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")
        minimum = first if minimum is None else min(minimum, first)
        maximum = last if maximum is None else max(maximum, last)
        days.update(dates.dt.strftime("%Y-%m-%d").unique())
        rows += len(chunk)
    assert rows > 0
    return {"status": "CONTAINER_CRC_SCHEMA_DATE_QA_PASS", "rows": rows,
            "first_date": minimum, "last_date": maximum, "dates_with_records": len(days),
            "note": "Record dates are not certified clear-view observation coverage; no FRP filtering or effect analysis"}


def main():
    logging.disable(logging.CRITICAL)
    receipt = json.loads((PREFLIGHT / "verification.json").read_text())
    assert receipt["status"] == "THIRTEEN_FIXED_C2_04_MONTHS_DIRECTORY_PASS"
    identity = json.loads((PREFLIGHT / "server_identity.json").read_text())
    assert identity["host"] == "fuoco.geog.umd.edu"
    work = OUT / "viirs_extension"
    work.mkdir(parents=True)  # No automatic duplicate launch/overwrite/resume after a stop.
    source = ROOT / "code/01_data_acquisition/scripts/P30_download_viirs_snpp_c2_monthly.py"
    save(work / "prospective_contract.json", {
        "authorization": "2026-10-21 author continue after first-trust/version verification; download only known missing 13 months from stage46 plan",
        "created_utc": now(), "source_receipt_sha256": sha(PREFLIGHT / "verification.json"),
        "server_identity_receipt_sha256": sha(PREFLIGHT / "server_identity.json"),
        "script_sha256": sha(__file__), "files": receipt["files"], "max_parallel_transfers": 1,
        "max_sftp_prefetch_requests": 8,
        "max_transfer_bytes": receipt["total_remote_bytes"], "no_automatic_retries": True,
        "scope": "202401–202501 exact S-NPP C2.04; Jan2025 whole physical container but future analysis capped at required Jan1–7",
        "output": str(work.relative_to(ROOT)), "existing_raw_cache": "READ_ONLY_NOT_OVERWRITTEN",
        "QA": "Full gzip CRC, exact29field schema, nonmissing valid dates and UTC HHMM/month identity; no modelling or quality-filter selection",
        "credential_policy": "Existing public provider credentials read in memory only; no serialized login or raw exceptions",
    })
    spec = importlib.util.spec_from_file_location("archived_viirs_route", source)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    assert legacy.HOST == identity["host"] and legacy.REMOTE_DIR == "/data/VIIRS/C2/VNP14IMGML"
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedHost(identity))
    progress = {"status": "CONNECTING", "started_utc": now(), "verified": [], "bytes_received": 0}
    save(work / "progress.json", progress)
    try:
        client.connect(legacy.HOST, port=22, username=legacy.USERNAME, password=legacy.PASSWORD,
                       timeout=30, banner_timeout=30, auth_timeout=30, look_for_keys=False, allow_agent=False)
        with client.open_sftp() as sftp:
            sftp.get_channel().settimeout(90)
            for item in receipt["files"]:
                name, size = item["filename"], item["remote_bytes"]
                assert name == "VNP14IMGML." + item["month"] + ".C2.04.csv.gz"
                remote = legacy.REMOTE_DIR + "/" + name
                before = sftp.stat(remote)
                assert before.st_size == size, "Remote size changed after directory verification"
                partial = work / (name + ".part")
                target = work / name
                assert not partial.exists() and not target.exists()
                progress.update(status="DOWNLOADING", current_file=name, current_bytes=0, updated_utc=now())
                save(work / "progress.json", progress)
                with sftp.open(remote, "rb") as src, partial.open("xb") as dst:
                    src.prefetch(file_size=size, max_concurrent_requests=8)
                    written = 0
                    last_checkpoint = 0
                    while True:
                        block = src.read(1024*1024)
                        if not block:
                            break
                        dst.write(block)
                        written += len(block)
                        if written-last_checkpoint >= 8*1024*1024:
                            progress.update(current_bytes=written, updated_utc=now())
                            save(work / "progress.json", progress)
                            last_checkpoint = written
                after = sftp.stat(remote)
                assert partial.stat().st_size == size and before.st_mtime == after.st_mtime and after.st_size == size
                partial.rename(target)  # Unique new target; no existing data can be overwritten.
                progress.update(status="VERIFYING_CONTAINER", current_bytes=size, updated_utc=now())
                save(work / "progress.json", progress)
                checked = dict(item, **verify_container(target, item["month"]),
                               local_bytes=target.stat().st_size, sha256=sha(target), checked_utc=now())
                save(work / (item["month"] + "_verified.json"), checked)
                progress["verified"].append({"month": item["month"], "bytes": size, "status": checked["status"]})
                progress["bytes_received"] += size
                save(work / "progress.json", progress)
            progress.update(status="THIRTEEN_CONTAINERS_DOWNLOADED_INPUT_QA_PASS", completed_utc=now())
    except Exception as error:
        progress.update(failure(error))
        progress["status"] = "STOP_DOWNLOAD_OR_INPUT_QA_REVIEW_REQUIRED"
    finally:
        client.close()
    progress["updated_utc"] = now()
    save(work / "progress.json", progress)
    print(progress["status"], flush=True)


if __name__ == "__main__":
    main()
