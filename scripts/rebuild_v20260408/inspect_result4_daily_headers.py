"""Read one header per known VIIRS container; do not inspect detection values."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/rebuild_v20260408'
OUT = BASE / '45_result4_daily_method_design'
SPEC = ROOT / "inputs/checkpoints/result4_daily_method_support_20261021.md"
EXPECTED = 'YYYYMMDD,HHMM,Line,Sample,Lat,Lon,T4,T5,MeanT4,MeanT5,MeanDT,MADT4,MADT5,MADDT,FRP,Rad13,Mean13,AdjC,AdjW,WinS,Confidence,DNFlag,SZA,SAA,VZA,VAA,Glint,Type,PixArea'.split(',')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not OUT.exists(), 'Preserve prior metadata checks'
    protected = {str(p.relative_to(ROOT)): sha(p) for p in [SPEC, Path(__file__), BASE / '44_result4_daily_preflight/review_seal.json']}
    OUT.mkdir()
    rows = []
    files = sorted((ROOT / 'data/raw/viirs_snpp_c2_monthly').glob('VNP14IMGML.*.csv.gz'))
    assert len(files) == 144
    for path in files:
        before = path.stat()
        with gzip.open(path, 'rt', encoding='utf-8-sig') as stream:
            line = stream.readline()
        fields = next(csv.reader([line]))
        after = path.stat()
        assert before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
        rows.append(dict(file=path.name, month=path.name.split('.')[1], bytes=before.st_size,
            mtime_ns=before.st_mtime_ns, field_count=len(fields), exact_expected_schema=fields == EXPECTED,
            header_sha256=hashlib.sha256(line.encode('utf-8')).hexdigest(), field_names='|'.join(fields)))
        assert fields == EXPECTED, path.name
    with (OUT / 'viirs_header_audit.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    assert len({r['month'] for r in rows}) == 144
    for key, value in protected.items():
        assert sha(ROOT / key) == value, key
    result = dict(status='PASS_144_CONTAINER_HEADERS_NOT_VALUE_OR_OBSERVATION_COVERAGE_QA',
        containers=144, expected_fields=29, first_month=rows[0]['month'], last_month=rows[-1]['month'],
        distinct_header_hashes=len({r['header_sha256'] for r in rows}),
        all_expected_schema=True, detection_values_read=False, pm_values_read=False,
        model_fits=0, downloads=0, protected_files=protected)
    (OUT / 'header_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (OUT / 'delivery_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)): sha(p) for p in OUT.iterdir() if p.is_file()}, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k != 'protected_files'}), flush=True)


if __name__ == '__main__':
    main()
