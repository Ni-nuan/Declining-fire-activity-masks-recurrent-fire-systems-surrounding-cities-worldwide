"""Retrieve only missing-year FWI inputs; local credential configuration only."""

import calendar
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import warnings
import zipfile

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr

from audit_result3_selected_perimeters import sha, save_json

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "31_result3_weather_extension_inputs"
REQUIREMENTS = BASE / "29_result3_module_extension_readiness/weather_missing_point_date_requirements.csv"


def main():
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    retry = sys.argv[1:] == ["--retry-connection"]
    if retry:
        previous = json.loads((OUT / "download_progress.json").read_text())
        assert previous["status"] == "INPUT_DOWNLOAD_NOT_COMPLETED" and previous["error_type"] == "ConnectionError" and not previous["files"]
        assert not list(OUT.glob("*.download")) and not (OUT / "connection_attempt_1.json").exists()
        save_json(OUT / "connection_attempt_1.json", previous)
        save_json(OUT / "connection_retry_contract.json", dict(script_sha256=sha(Path(__file__)),
            reason="Retry same fixed public requests after sandbox connection error; no new scope or credential changes"))
    else:
        assert not OUT.exists(), "Preserve prior download/input receipts"
        OUT.mkdir()
    requirements = pd.read_csv(REQUIREMENTS)
    requests = []
    for year, group in requirements.groupby("calendar_year", sort=True):
        first, last = pd.Timestamp(group.first_missing.min()), pd.Timestamp(group.last_missing.max())
        assert first.day == 1 and last.day == calendar.monthrange(last.year, last.month)[1]
        request = dict(product_type="reanalysis", variable=["fire_weather_index"], dataset_type="consolidated_dataset",
            system_version=["4_1"], year=[str(year)], month=[f"{m:02d}" for m in range(first.month, last.month+1)],
            day=[f"{d:02d}" for d in range(1, 32)], grid="0.25/0.25", data_format="netcdf",
            area=[float(group.latitude.max()), float(group.longitude.min()), float(group.latitude.min()), float(group.longitude.max())])
        requests.append(dict(calendar_year=int(year), first=str(first.date()), last=str(last.date()), request=request))
    contract = dict(status="PROSPECTIVE_DEMONSTRATED_GAP_SUPPLEMENT_ONLY",
        authorization="2026-10-20 author requests all necessary prior-module increments; earlier continuous-work contract permits necessary demonstrated meteorological supplementation",
        source="https://ewds.climate.copernicus.eu/datasets/cems-fire-historical-v1", dataset="cems-fire-historical-v1",
        requirements_sha256=sha(REQUIREMENTS), requests=requests,
        credentials="Existing local configuration only; no credential content, fingerprints, account IDs or raw errors recorded",
        scope="Missing2024/25 calendar support only, FWI only, minimal common axis-aligned rectangle per year; no DSR or old-year redownload",
        raw_rectangle_note="Provider rectangular subsetting necessarily includes unneeded cells/days; retain exact needed point/date registry for extraction",
        scientific_gate="No models until dataset/version/coordinates/date coverage/point missingness and calibrated-threshold lineage are verified",
        script_sha256=sha(Path(__file__)))
    if retry:
        original = json.loads((OUT / "download_contract.json").read_text())
        assert original["requests"] == requests and original["requirements_sha256"] == sha(REQUIREMENTS)
    else:
        save_json(OUT / "download_contract.json", contract)
    report = dict(started_at_utc=datetime.now(timezone.utc).isoformat(), files=[], status="STARTED")
    save_json(OUT / "download_progress.json", report)
    try:
        client = cdsapi.Client(url="https://ewds.climate.copernicus.eu/api", quiet=True, debug=False, progress=False,
            timeout=60, retry_max=1, sleep_max=10, info_callback=lambda *a:None, warning_callback=lambda *a:None,
            error_callback=lambda *a:None, debug_callback=lambda *a:None)
        client.client.check_authentication()
        report["authentication"] = "PASS"
        process = client.client.get_process("cems-fire-historical-v1")
        assert "system_version" in process.json["inputs"]
        for item in requests:
            year = item["calendar_year"]
            target = OUT / f"fwi_{year}_required_rectangle.download"
            assert not target.exists()
            print(f"EWDS missing-input retrieval {year} ({item['first']}..{item['last']}), FWI only", flush=True)
            client.retrieve("cems-fire-historical-v1", item["request"], str(target))
            files = [target]
            if zipfile.is_zipfile(target):
                with zipfile.ZipFile(target) as bundle:
                    members = [m for m in bundle.infolist() if not m.is_dir()]
                    destination = OUT / str(year)
                    destination.mkdir()
                    for member in members:
                        resolved = (destination / member.filename).resolve()
                        assert destination.resolve() in resolved.parents and not resolved.exists()
                    bundle.extractall(destination)
                    files = [destination/m.filename for m in members if m.filename.endswith((".nc", ".nc4"))]
            assert files
            for path in files:
                with xr.open_dataset(path, mask_and_scale=True) as data:
                    assert "fwinx" in data
                    dates = pd.DatetimeIndex(data.valid_time.to_numpy())
                    assert dates.equals(pd.date_range(item["first"], item["last"]))
                    needed = requirements.loc[requirements.calendar_year.eq(year)]
                    assert np.isin(needed.latitude.unique(), data.latitude.values).all()
                    assert np.isin(needed.longitude.unique(), data.longitude.values).all()
                    report["files"].append(dict(calendar_year=year, path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                        sha256=sha(path), dimensions=dict(data.sizes), variables=list(data.data_vars), days=len(dates)))
            report["status"] = "INPUT_DOWNLOAD_PARTIAL" if year != requests[-1]["calendar_year"] else "INPUT_DOWNLOAD_HEADERS_PASS_POINT_VALUES_PENDING"
            save_json(OUT / "download_progress.json", report)
            print(f"EWDS {year}: downloaded and header/grid/date coverage checked", flush=True)
    except Exception as error:
        report["status"] = "INPUT_DOWNLOAD_NOT_COMPLETED"
        report["error_type"] = type(error).__name__
        report["http_status"] = getattr(getattr(error, "response", None), "status_code", None)
        report["details"] = "Raw diagnostic suppressed; no credential/endpoint configuration or licence changed"
        save_json(OUT / "download_progress.json", report)
        print(json.dumps({k:report[k] for k in ["status", "error_type", "http_status"]}), flush=True)


if __name__ == "__main__":
    main()
