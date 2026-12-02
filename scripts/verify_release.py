"""Check the distributed files and selected manuscript quantities without remote data."""

from collections import Counter
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'source_data'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def main():
    files = rows(DATA/'manifest.csv')
    counts = Counter(row['display'] for row in files)
    figures = {'Fig1A','Fig1B','Fig1C','Fig1D','Fig2A','Fig2B','Fig2C','Fig2DE',
               'Fig3A','Fig3B','Fig3C','Fig3D','Fig4A','Fig4B'}
    expected = figures | {f'FigS{i}' for i in range(1,7)} | {f'TableS{i}' for i in range(1,12)}
    require(set(counts) == expected, 'Display registry incomplete')
    for entry in files:
        file = ROOT/entry['file']
        require(file.is_file(), f'Missing {file}')
        require((ROOT/entry['generator']).is_file(), entry['generator'])
        require(sha256(file.read_bytes()).hexdigest()==entry['sha256'], f'SHA mismatch: {file}')
        length = len(rows(file)) if file.suffix=='.csv' else len(json.loads(file.read_text(encoding='utf-8')))
        require(length==int(entry['rows_or_objects']), f'Row-count mismatch: {file}')
    settings = json.loads((ROOT/'config/analysis.json').read_text(encoding='utf-8'))
    discovery = settings['discovery']
    cities = rows(DATA/'main_figures/Fig1C/development_recurrent_city_map.csv')
    require(len(cities)==discovery['cities'] and 2*len(cities)==discovery['units'], 'Cohort size')
    require(sum(int(row['recurrent_zones']) for row in cities)==323, 'Recurrent-unit count')
    trends = rows(DATA/'main_figures/Fig1A/aggregate_fire_trends.csv')
    require(all([int(r['period_start']),int(r['period_end'])]==discovery['fire_seasons'] and
                int(r['n_years'])==20 and float(r['sen_slope'])<0 for r in trends), 'Discovery trend period')
    wui = next(r for r in rows(DATA/'main_figures/Fig1B/fire_extent_wui_concordance.csv') if r['outer_m']=='4800')
    numerator = float(wui['formal_wui_extent_in_band_km2'])
    for denominator,column in [('formal_wui_extent_within10_km2','formal_wui_extent_captured'),
                               ('all_extent_in_band_km2','band_extent_from_formal_wui')]:
        require(isclose(numerator/float(wui[denominator]),float(wui[column])), f'WUI fraction: {column}')
    spatial = next(r for r in rows(DATA/'main_figures/Fig3D/fig3D_spatial_display_data.csv')
                   if r['period']=='extended' and r['scale_m']=='5000' and r['mode']=='full_source' and r['minimum_years']=='10')
    require(round(100*float(spatial['pooled_allocation_share']),1)==78.2 and
            round(100*float(spatial['pooled_cell_share']),1)==26.1, 'Spatial recurrence headline')
    admin = rows(DATA/'main_figures/Fig4B/coverage_quantiles.csv')
    require(all(int(r['city_count'])==settings['administrative']['cities'] for r in admin), 'Administrative sample')
    require([round(float(r['median']),1) for r in admin if r['jurisdictions'] in {'1','3','5'}]==[33.1,71.7,90.3], 'Jurisdiction coverage medians')
    pm = json.loads((DATA/'supplementary_tables/TableS10/contrasts.json').read_text(encoding='utf-8'))
    require(round(pm['main_7']['estimate'],3)==0.114,'PM primary contrast')
    print(f'PASS: {len(files)} files across {len(counts)} display groups and selected manuscript quantities')


if __name__ == '__main__':
    main()
