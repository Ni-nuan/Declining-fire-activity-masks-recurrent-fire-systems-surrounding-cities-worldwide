"""Author-authorized official-host metadata probe; never serialize credentials."""
import json
import logging
import time
import warnings

import requests

from preflight_result4_daily_retrieval import BASE, failure, make_client, save, sha
from run_result4_weather_production import now, retry_read

OUT = BASE / "54_result4_official_arco/metadata"
URL = "https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/reanalysis_era5_single_levels/sfc/geoChunked.zarr"


def authorized_session():
    client = make_client("https://cds.climate.copernicus.eu/api")
    session = requests.Session()
    session.auth = lambda request: request
    session.headers["Authorization"] = "Bearer " + client.client.key
    return session


def main():
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore", category=UserWarning, module="ecmwf.datastores.client")
    OUT.mkdir(parents=True)
    save(OUT / "prospective_contract.json", {
        "created_utc": now(), "scope": "Official geo-Zarr consolidated metadata only; no values or jobs",
        "author_authorization": "2026-10-26 explicit approval of existing CDS key for arco.datastores.ecmwf.int",
        "official_documentation": "https://confluence.ecmwf.int/spaces/CKB/pages/505390919",
        "store": URL, "credential_policy": "In-memory Bearer header only; exact fixed host; TLS verification; no redirects, credential output or copying",
    })
    result = {"status": "METADATA_PENDING", "started_utc": now(), "read_retries": []}
    try:
        with authorized_session() as session:
            def fetch(_):
                started = time.monotonic()
                response = session.get(URL + "/.zmetadata", timeout=30, verify=True, allow_redirects=False)
                response.raise_for_status()
                data = response.json()
                assert data["zarr_consolidated_format"] == 1 and isinstance(data["metadata"], dict)
                return data, len(response.content), time.monotonic() - started
            data, size, elapsed = retry_read(fetch, result["read_retries"])
        save(OUT / "consolidated_metadata.json", data)
        metadata = data["metadata"]
        arrays = {key[:-8]: value for key, value in metadata.items() if key.endswith("/.zarray")}
        result.update(status="OFFICIAL_ARCO_METADATA_ACCESS_PASS", response_bytes=size, elapsed_seconds=elapsed,
            metadata_sha256=sha(OUT / "consolidated_metadata.json"), root_attributes=metadata.get(".zattrs", {}), arrays=arrays,
            variable_attributes={name: metadata.get(name + "/.zattrs", {}) for name in arrays})
    except Exception as error:
        result.update(status="METADATA_NOT_CONFIRMED", error=failure(error))
    save(OUT / "verification.json", result)
    print(json.dumps({key: value for key, value in result.items() if key not in {"arrays", "variable_attributes", "root_attributes", "read_retries"}}), flush=True)
    if "arrays" in result:
        print(json.dumps({name: spec for name, spec in result["arrays"].items() if name in {"u10", "v10", "tcc", "t2m", "d2m", "tp", "blh", "time", "valid_time", "latitude", "longitude"}}), flush=True)


if __name__ == "__main__":
    main()
