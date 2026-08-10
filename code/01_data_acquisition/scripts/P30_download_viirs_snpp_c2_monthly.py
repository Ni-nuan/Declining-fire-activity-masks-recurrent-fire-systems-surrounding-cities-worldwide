from __future__ import annotations

import csv
import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import paramiko


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "raw" / "viirs_snpp_c2_monthly"
MANIFEST = OUT / "viirs_snpp_c2_download_manifest.csv"

HOST = "fuoco.geog.umd.edu"
USERNAME = os.environ.get("VIIRS_SFTP_USERNAME")
PASSWORD = os.environ.get("VIIRS_SFTP_PASSWORD")
REMOTE_DIR = "/data/VIIRS/C2/VNP14IMGML"
FILE_RE = re.compile(r"VNP14IMGML\.(20(?:1[2-9]|2[0-3])\d{2})\.C2\.(\d+)\.csv\.gz$")
WORKERS = 8


def connection() -> tuple[paramiko.Transport, paramiko.SFTPClient]:
    if not USERNAME or not PASSWORD:
        raise RuntimeError(
            "Set VIIRS_SFTP_USERNAME and VIIRS_SFTP_PASSWORD using the public "
            "credentials documented by the VNP14IMGML Collection 2 provider."
        )
    transport = paramiko.Transport((HOST, 22))
    transport.connect(username=USERNAME, password=PASSWORD)
    return transport, paramiko.SFTPClient.from_transport(transport)


def remote_inventory() -> list[tuple[str, int, int]]:
    transport, sftp = connection()
    try:
        candidates: dict[str, tuple[str, int, int]] = {}
        for item in sftp.listdir_attr(REMOTE_DIR):
            match = FILE_RE.fullmatch(item.filename)
            if not match:
                continue
            year_month, version = match.groups()
            record = (item.filename, int(item.st_size), int(version))
            if year_month not in candidates or record[2] > candidates[year_month][2]:
                candidates[year_month] = record
        records = [candidates[key] for key in sorted(candidates)]
        if len(records) != 144:
            raise RuntimeError(f"Expected 144 monthly files for 2012-2023; found {len(records)}")
        return records
    finally:
        sftp.close()
        transport.close()


def download(record: tuple[str, int, int]) -> dict[str, str | int]:
    filename, remote_size, version = record
    target = OUT / filename
    partial = target.with_suffix(target.suffix + ".part")
    if target.exists() and target.stat().st_size == remote_size:
        return {"filename": filename, "remote_size": remote_size, "version": version, "status": "existing"}

    transport, sftp = connection()
    try:
        sftp.get(f"{REMOTE_DIR}/{filename}", str(partial))
    finally:
        sftp.close()
        transport.close()
    if partial.stat().st_size != remote_size:
        raise IOError(f"Size mismatch for {filename}: {partial.stat().st_size} != {remote_size}")
    partial.replace(target)
    return {"filename": filename, "remote_size": remote_size, "version": version, "status": "downloaded"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = remote_inventory()
    total_bytes = sum(record[1] for record in records)
    print(f"Remote inventory: {len(records)} files, {total_bytes / 1024**3:.2f} GiB")

    completed: list[dict[str, str | int]] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(download, record): record[0] for record in records}
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            completed.append(result)
            print(f"[{index:03d}/{len(records)}] {result['status']}: {result['filename']}", flush=True)

    timestamp = datetime.now(timezone.utc).isoformat()
    rows = []
    for result in sorted(completed, key=lambda item: str(item["filename"])):
        path = OUT / str(result["filename"])
        rows.append(
            {
                **result,
                "local_size": path.stat().st_size,
                "sha256": sha256(path),
                "verified_utc": timestamp,
                "source": f"sftp://{HOST}{REMOTE_DIR}/",
            }
        )
    with MANIFEST.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if any(row["local_size"] != row["remote_size"] for row in rows):
        raise RuntimeError("At least one downloaded file failed size verification")
    print(f"Verified {len(rows)} files; manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
