"""Download the complete Global WUI Zenodo dataset with resume and checksums."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


RECORD_ID = "7941460"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "data" / "raw" / "global_wui_zenodo"
MANIFEST_CSV = OUT_DIR / "global_wui_zenodo_manifest.csv"
MANIFEST_JSON = OUT_DIR / "zenodo_record_7941460.json"
CHUNK = 1024 * 1024 * 8
MAX_RETRIES = 6


def human_size(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    x = float(n)
    for unit in units:
        if x < 1024 or unit == units[-1]:
            return f"{x:.2f} {unit}"
        x /= 1024
    return f"{n} B"


def request_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_md5(file_meta: dict) -> str | None:
    checksum = file_meta.get("checksum") or ""
    if checksum.startswith("md5:"):
        return checksum.split(":", 1)[1].lower()
    return None


def download_file(file_meta: dict) -> dict:
    name = file_meta["key"]
    size = int(file_meta["size"])
    url = file_meta["links"]["self"]
    out_path = OUT_DIR / name
    part_path = OUT_DIR / f"{name}.part"
    expected = expected_md5(file_meta)

    if out_path.exists() and out_path.stat().st_size == size:
        actual = md5_file(out_path) if expected else ""
        status = "verified" if (not expected or actual == expected) else "checksum_mismatch"
        return {
            "file": name,
            "path": str(out_path),
            "expected_size": size,
            "actual_size": out_path.stat().st_size,
            "expected_md5": expected or "",
            "actual_md5": actual,
            "status": status,
        }

    downloaded = part_path.stat().st_size if part_path.exists() else 0
    if downloaded > size:
        part_path.unlink()
        downloaded = 0

    for attempt in range(1, MAX_RETRIES + 1):
        headers = {}
        if downloaded:
            headers["Range"] = f"bytes={downloaded}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as response, part_path.open("ab") as fh:
                start = time.time()
                last_report = start
                while True:
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if now - last_report >= 20:
                        pct = downloaded / size * 100 if size else 0
                        speed = (downloaded - (part_path.stat().st_size - len(chunk))) / max(now - start, 1)
                        print(
                            f"{name}: {human_size(downloaded)} / {human_size(size)} ({pct:.1f}%)",
                            flush=True,
                        )
                        last_report = now
            if downloaded >= size:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            print(f"{name}: attempt {attempt}/{MAX_RETRIES} failed: {exc}", flush=True)
            time.sleep(min(60, 5 * attempt))
            downloaded = part_path.stat().st_size if part_path.exists() else 0

    if not part_path.exists() or part_path.stat().st_size != size:
        return {
            "file": name,
            "path": str(part_path),
            "expected_size": size,
            "actual_size": part_path.stat().st_size if part_path.exists() else 0,
            "expected_md5": expected or "",
            "actual_md5": "",
            "status": "incomplete",
        }

    part_path.replace(out_path)
    actual = md5_file(out_path) if expected else ""
    status = "verified" if (not expected or actual == expected) else "checksum_mismatch"
    return {
        "file": name,
        "path": str(out_path),
        "expected_size": size,
        "actual_size": out_path.stat().st_size,
        "expected_md5": expected or "",
        "actual_md5": actual,
        "status": status,
    }


def write_manifest(rows: list[dict]) -> None:
    fields = [
        "file",
        "path",
        "expected_size",
        "actual_size",
        "expected_md5",
        "actual_md5",
        "status",
    ]
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    record = request_json(API_URL)
    MANIFEST_JSON.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    files = record["files"]
    total = sum(int(f["size"]) for f in files)
    print(f"Zenodo record {RECORD_ID}: {len(files)} files, {human_size(total)} compressed total.", flush=True)
    rows: list[dict] = []
    for file_meta in files:
        print(f"Downloading {file_meta['key']} ({human_size(int(file_meta['size']))})", flush=True)
        row = download_file(file_meta)
        rows.append(row)
        write_manifest(rows)
        print(f"{row['file']}: {row['status']} ({human_size(int(row['actual_size']))})", flush=True)
        if row["status"] != "verified":
            print("Stopping because a file did not verify. Re-run the script to resume.", flush=True)
            return 2
    write_manifest(rows)
    print(f"Done. Manifest: {MANIFEST_CSV}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
