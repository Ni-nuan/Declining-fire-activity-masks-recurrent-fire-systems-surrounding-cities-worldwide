"""Bounded input-access pilot; no model fitting and no secret diagnostics."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import socket
import warnings
from datetime import datetime, timezone

import cdsapi
import paramiko

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "47_result4_daily_retrieval_pilot"
PLAN = BASE / "46_result4_daily_spatial_inventory/recommended_retrieval_plan.csv"
FIELDS = {
    "u10": "10m_u_component_of_wind", "v10": "10m_v_component_of_wind",
    "tcc": "total_cloud_cover", "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature", "tp": "total_precipitation",
    "blh": "boundary_layer_height", "pm2p5": "particulate_matter_2.5um",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def failure(error):
    result = {"status": "NOT_COMPLETED", "error_type": type(error).__name__,
              "http_status": getattr(getattr(error, "response", None), "status_code", None)}
    # Do not serialize exception text: it may contain tokens or signed URLs.
    codes = []
    cursor = error
    for _ in range(6):
        if isinstance(cursor, OSError):
            codes.append(getattr(cursor, "winerror", None) or cursor.errno)
        cursor = getattr(cursor, "__cause__", None) or getattr(cursor, "__context__", None)
        if cursor is None:
            break
    result["os_error_codes"] = [x for x in codes if isinstance(x, int)]
    return result


def requests_for_pilot():
    with PLAN.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))[:3]
    assert len(rows) == 3 and all(x["city_id"] == "8564" for x in rows)
    requests = []
    for row in rows:
        request = {"variable": [FIELDS[x] for x in row["fields"].split("|")],
                   "area": [float(row[x]) for x in ["north", "west", "south", "east"]]}
        if row["product"] == "reanalysis-era5-single-levels":
            request.update(product_type=["reanalysis"], year=["2024"], month=["01"], day=["01"],
                           time=[f"{h:02d}:00" for h in range(24)], data_format="netcdf",
                           download_format="unarchived", grid=[0.25, 0.25])
            portal = "https://cds.climate.copernicus.eu/api"
        else:
            request.update(date=["2024-01-01/2024-01-01"],
                           time=[f"{h:02d}:00" for h in range(0, 24, 3)], data_format="netcdf_zip")
            portal = "https://ads.atmosphere.copernicus.eu/api"
        requests.append(dict(task=int(row["logical_task"]), family=row["data_family"],
                             dataset=row["product"], portal=portal, request=request))
    return requests


def make_client(url):
    return cdsapi.Client(url=url, quiet=True, debug=False, progress=False, timeout=20,
                         retry_max=1, sleep_max=1, info_callback=lambda *a: None,
                         warning_callback=lambda *a: None, error_callback=lambda *a: None,
                         debug_callback=lambda *a: None)


def access_probe(run, requests):
    reports = []
    for item in (requests[0], requests[2]):
        record = {"dataset": item["dataset"], "portal": item["portal"]}
        try:
            client = make_client(item["portal"])
            client.client.check_authentication()  # Response contains account info; never save it.
            record["authentication"] = "PASS"
            process = client.client.get_process(item["dataset"])
            inputs = process.json["inputs"]
            save(run / f"{item['dataset']}_public_inputs.json", inputs)
            record.update(status="AUTH_AND_PROCESS_SCHEMA_PASS", inputs=list(inputs))
        except Exception as error:
            record.update(failure(error))
        reports.append(record)
        save(run / "copernicus_access.json", reports)
        print(json.dumps(record), flush=True)
    return reports


def viirs_probe(run):
    # Reuse the archived provider route/login in memory; do not copy credentials.
    source = ROOT / "code/01_data_acquisition/scripts/P30_download_viirs_snpp_c2_monthly.py"
    spec = importlib.util.spec_from_file_location("legacy_viirs_route", source)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    record = {"source_script_sha256": sha(source), "month_containers_requested": 0,
              "host_key_policy": "REJECT_UNKNOWN_NO_CONFIGURATION_CHANGE"}
    try:
        client.connect(legacy.HOST, port=22, username=legacy.USERNAME, password=legacy.PASSWORD,
                       timeout=15, banner_timeout=15, auth_timeout=15,
                       look_for_keys=False, allow_agent=False)
        with client.open_sftp() as sftp:
            months = [f"2024{m:02d}" for m in range(1, 13)] + ["202501"]
            selected = []
            directory = {x.filename: x for x in sftp.listdir_attr(legacy.REMOTE_DIR)}
            for month in months:
                name = f"VNP14IMGML.{month}.C2.04.csv.gz"
                if name not in directory:
                    raise ValueError("Required fixed version absent")
                selected.append({"filename": name, "bytes": directory[name].st_size})
            record.update(status="FIXED_C2_04_THIRTEEN_MONTHS_LISTED", files=selected)
    except Exception as error:
        record.update(failure(error))
        if isinstance(error, paramiko.SSHException) and "known_hosts" in str(error):
            record["reason"] = "SERVER_KEY_NOT_IN_LOCAL_TRUST_STORE_AUTHENTICATION_NOT_ATTEMPTED"
    finally:
        client.close()
    save(run / "viirs_access.json", record)
    print(json.dumps({k: v for k, v in record.items() if k != "files"}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, choices=["sandbox", "network", "viirs_identity"])
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore", category=UserWarning, module="ecmwf.datastores.client")
    socket.setdefaulttimeout(20)
    requests = requests_for_pilot()
    if not OUT.exists():
        OUT.mkdir()
        save(OUT / "prospective_contract.json", dict(
            authorization="2026-10-21 author continue after stage46 retrieval plan",
            created_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=sha(PLAN),
            source_script_sha256=sha(Path(__file__)), pilot_city_id=8564,
            pilot_selection="First original selection-order city, independent of outcomes",
            pilot_date="2024-01-01", max_copernicus_submissions=3,
            viirs="Directory/version check only; no monthly container download in this access probe",
            requests=requests, scope="Input authentication/schema and bounded pilot only; no model or outcome analysis",
            credentials="Existing local configuration read only, never serialized; no new consent",
            precipitation="One-day interface pilot only, not final daily aggregation or endpoint completeness",
            protected={str(p.relative_to(ROOT)): sha(p) for p in [PLAN,
                BASE / "46_result4_daily_spatial_inventory/review_seal.json",
                BASE / "35_result4_readiness/twelve_city_roles.csv"]} ))
    contract = json.loads((OUT / "prospective_contract.json").read_text(encoding="utf-8"))
    assert contract["requests"] == requests and contract["plan_sha256"] == sha(PLAN)
    run = OUT / f"access_{args.attempt}"
    run.mkdir()  # Never overwrite a prior access receipt.
    save(run / "execution.json", {"script_sha256": sha(Path(__file__)),
                                 "started_utc": datetime.now(timezone.utc).isoformat()})
    if args.attempt != "viirs_identity":
        access_probe(run, requests)
    viirs_probe(run)
    assert all(sha(ROOT / p) == v for p, v in contract["protected"].items())
    save(run / "protected_verification.json", {"status": "PASS", "files": len(contract["protected"])})


if __name__ == "__main__":
    main()
