"""Fetch the pinned Global Fire Atlas archives with verified provider MD5s."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='download the selected archives')
    parser.add_argument('--all', action='store_true', help='include the ancillary GeoTIFF archives')
    args = parser.parse_args()
    settings = json.loads((ROOT/'config/analysis.json').read_text(encoding='utf-8'))['atlas']
    with (ROOT/'config/gfa_assets.csv').open(encoding='utf-8', newline='') as table:
        assets = list(csv.DictReader(table))
    output = ROOT/settings['local_input']
    for asset in assets:
        name, size = asset['file'], int(asset['bytes'])
        if not args.all and not name.startswith('SHP_'):
            continue
        print(f'{name}\t{size:,} bytes\t{asset["url"]}')
        if not args.download:
            continue
        output.mkdir(parents=True, exist_ok=True)
        path = output/name
        work = path if path.exists() else path.with_suffix(path.suffix+'.part')
        if work != path:
            with urlopen(asset['url'], timeout=120) as upstream, work.open('wb') as local:
                shutil.copyfileobj(upstream, local, length=4*1024*1024)
        with work.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'md5').hexdigest()
        if checksum != asset['md5'] or work.stat().st_size != size:
            raise ValueError(f'Size or MD5 mismatch in {work.name}.')
        if work != path:
            work.replace(path)
    if args.download and args.all:
        manifest = {'release': settings['version'], 'record_id': settings['record'],
                    'doi': settings['doi'], 'frozen_periods': {'development': [2003, 2022], 'temporal_holdout': [2023, 2025], 'excluded': [2026]},
                    'files': [{'name': r['file'], 'actual_bytes': int(r['bytes']), 'md5': r['md5'], 'checksum_verified': True} for r in assets]}
        (output/'release_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
