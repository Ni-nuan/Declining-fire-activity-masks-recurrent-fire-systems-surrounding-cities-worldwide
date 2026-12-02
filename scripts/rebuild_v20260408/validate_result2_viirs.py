"""Compare locked early GFA classes with later S-NPP active-fire detections."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import shapely

from build_result4_daily_receiver_inputs import read_json
from inspect_result4_daily_headers import EXPECTED
from preflight_result4_daily_retrieval import BASE, ROOT, save, sha

OUT = BASE / '66_result2_viirs_cross_sensor'
EARLY = BASE / '04_fig1c_development/temporal_increment/early_defined_units.csv'
PANEL = EARLY.with_name('temporal_classified_panel.csv.gz')
BANDS = BASE / '01_smoke_2003/working_city_subbands.parquet'
RECEIVER = BASE / '59_result4_daily_receiver_inputs'
OLD_MONTHS = BASE / '60_result4_daily_viirs_detections'
SPEC = ROOT / "inputs/checkpoints/result2_viirs_cross_sensor_20261126.md"
KEY = ['city_id', 'zone']
METRICS = ['detections_high', 'active_days_high', 'frp_high_mw', 'high_frp_days_100', 'detections_nominal_high']
PILOTS = {'201401', '202401'}


def lock_inputs():
    source = RECEIVER / 'viirs_month_file_index.csv'
    assert sha(source) == read_json(RECEIVER / 'verification.json')['outputs'][source.name]
    audited = read_json(BASE / '07_result2_history_baseline/provenance.json')['inputs']
    assert all(sha(p) == audited[p.name] for p in (EARLY, PANEL))
    assert sha(BANDS) == read_json(BASE / '02_fig1a_development/provenance.json')['working_subbands_sha256']
    inputs = pd.read_csv(source, dtype={'month': str})
    months = pd.period_range('2014-01', '2024-12', freq='M').strftime('%Y%m').tolist()
    inputs = inputs.loc[inputs.month.isin(months)].sort_values('month').copy()
    assert inputs.month.tolist() == months
    month_seals = read_json(OLD_MONTHS / 'verification.json')['month_receipts']
    digests = []
    for row in inputs.itertuples(index=False):
        prior = OLD_MONTHS / f'{row.month}_verification.json'
        assert sha(prior) == month_seals[row.month]
        assert (ROOT / row.path).stat().st_size == row.bytes
        digests.append(read_json(prior)['input_sha256'])
    inputs['input_sha256'] = digests
    protected = [source, EARLY, PANEL, BANDS, SPEC, Path(__file__)]
    contract = {'protected': {str(p.relative_to(ROOT)): sha(p) for p in protected},
                'month_files': inputs[['month','path','bytes','input_sha256']].to_dict('records'),
                'bootstrap_draws': 5000, 'bootstrap_seed': 20261126}
    lock = OUT / 'analysis_lock.json'
    if lock.exists():
        assert read_json(lock) == contract
    else:
        save(lock, contract)
    return inputs, contract, sha(lock)


def spatial_index(units):
    bands = gpd.read_parquet(BANDS, columns=KEY + ['geometry']).merge(
        units[KEY].reset_index(names='unit'), on=KEY, validate='many_to_one')
    geometries = bands.geometry.to_numpy()
    assert len(bands) == 1572 and bands.crs.to_epsg() == 4326 and bands.geometry.is_valid.all()
    coarse = np.zeros((361, 181), dtype=bool)
    for west, south, east, north in np.floor(bands.bounds).to_numpy(int):
        coarse[west + 180:east + 181, south + 90:north + 91] = True
    shapely.prepare(geometries)
    return coarse, shapely.STRtree(geometries), geometries, bands.unit.to_numpy()


def scan_month(row, index, contract_hash):
    coarse, tree, geometries, units = index
    path = ROOT / row.path
    target = OUT / 'months' / f'{row.month}.parquet'
    receipt = target.with_suffix('.json')
    if receipt.exists():
        record = read_json(receipt)
        assert record['contract_sha256'] == contract_hash and sha(target) == record['output_sha256']
        return record
    initial = path.stat()
    assert initial.st_size == row.bytes and sha(path) == row.input_sha256
    period = pd.Period(f'{row.month[:4]}-{row.month[4:]}', freq='M')
    valid_dates = pd.date_range(period.start_time, periods=period.days_in_month).strftime('%Y%m%d').astype(int)
    frames, raw_count, matched_count = [], 0, 0
    types = {name: pa.float64() for name in EXPECTED}
    types.update({'YYYYMMDD': pa.int32(), 'HHMM': pa.int16(), 'Line': pa.int32(), 'Sample': pa.int32(),
                  'Type': pa.int8(), 'Confidence': pa.string(), 'DNFlag': pa.string()})
    with pa.input_stream(str(path)) as stream:
        batches = csv.open_csv(stream, read_options=csv.ReadOptions(block_size=12 * 1024**2),
                               convert_options=csv.ConvertOptions(column_types=types))
        assert batches.schema.names == EXPECTED
        for counter, chunk in enumerate(batches):
            raw_count += len(chunk)
            assert np.isin(chunk['YYYYMMDD'].unique().to_numpy(), valid_dates).all()
            hhmm = chunk['HHMM'].to_numpy()
            assert ((hhmm >= 0) & (hhmm // 100 < 24) & (hhmm % 100 < 60)).all()
            v = pc.and_(pc.equal(chunk['Type'], 0), pc.is_in(chunk['Confidence'], value_set=pa.array(['H','N'])))
            chosen = chunk.filter(v)
            x = chosen['Lon'].to_numpy()
            y = chosen['Lat'].to_numpy()
            assert ((x >= -180) & (x <= 180) & (y >= -90) & (y <= 90)).all()
            hits = np.flatnonzero(coarse[np.floor(x).astype(int) + 180, np.floor(y).astype(int) + 90])
            points = shapely.points(x[hits], y[hits])
            pi, gi = tree.query(points)
            keep = shapely.contains(geometries[gi], points[pi])
            if row.month in PILOTS and counter == 0:
                ref = tree.query(shapely.points(x, y), predicate='within')
                np.testing.assert_array_equal(np.sort(hits[pi[keep]] * len(geometries) + gi[keep]),
                                              np.sort(ref[0] * len(geometries) + ref[1]))
            if keep.any():
                matched = chosen.take(pa.array(hits[pi[keep]])).to_pandas()
                matched['unit'] = units[gi[keep]]
                frames.append(matched)
                matched_count += len(matched)
    assert frames and raw_count > 0
    after = path.stat()
    assert (initial.st_size, initial.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    records = pd.concat(frames, ignore_index=True).drop_duplicates(['unit', *EXPECTED])
    high = records.Confidence.eq('H')
    valid_frp = np.isfinite(records.FRP) & records.FRP.ge(0)
    records['high'] = high
    records['high_frp'] = records.FRP.where(high & valid_frp, 0.)
    records['high_100'] = high & valid_frp & records.FRP.ge(100)
    daily = records.groupby(['unit','YYYYMMDD'], as_index=False).agg(
        detections_high=('high','sum'), active_days_high=('high','max'), frp_high_mw=('high_frp','sum'),
        high_frp_days_100=('high_100','max'), detections_nominal_high=('high','size'))
    assert daily.detections_nominal_high.sum() == len(records) and daily.detections_high.sum() == high.sum()
    assert (daily.high_frp_days_100 <= daily.active_days_high).all()
    daily.to_parquet(target, index=False)
    record = dict(month=row.month, contract_sha256=contract_hash, input_sha256=row.input_sha256,
                  output_sha256=sha(target), raw_rows=raw_count, retained=len(records),
                  exact_duplicates=matched_count-len(records), retained_high=int(high.sum()),
                  invalid_high_frp=int((high & ~valid_frp).sum()), independent_pilot=row.month in PILOTS)
    save(receipt, record)
    return record


def summarize(units, inputs, contract):
    days = pd.concat([pd.read_parquet(OUT / 'months' / f'{m}.parquet') for m in inputs.month], ignore_index=True)
    assert not days.duplicated(['unit','YYYYMMDD']).any()
    assert set(days.unit) <= set(units.index)
    rng = np.random.default_rng(contract['bootstrap_seed'])
    comparison = []
    for period, start, stop in [('2014–2024', 2014, 2024), ('2014–2022', 2014, 2022), ('2023–2024', 2023, 2024)]:
        panel = units.join(days.loc[(days.YYYYMMDD//10000).between(start,stop)].groupby('unit')[METRICS].sum())
        panel[METRICS] = panel[METRICS].fillna(0)
        panel.to_csv(OUT / f'unit_outcomes_{start}_{stop}.csv', index=False)
        mixed = panel.groupby('city_id').early_recurrent.nunique()
        for subset, sample in [('all', panel), ('mixed_label_cities', panel.loc[panel.city_id.isin(mixed.index[mixed.eq(2)])])]:
            fields = ['area_km2', *METRICS]
            cities = np.sort(sample.city_id.unique())
            pivot = sample.groupby(['city_id','early_recurrent'])[fields].sum().unstack(fill_value=0).reindex(cities)
            a, b = (pivot.xs(side, level=1, axis=1)[fields].to_numpy() for side in [True, False])
            draws = rng.multinomial(len(cities), np.full(len(cities), 1/len(cities)), size=contract['bootstrap_draws'])
            left, right = (np.vstack([v.sum(axis=0), draws @ v]) for v in [a, b])
            ld, rd = left[:,1:] / left[:,:1] * 1000, right[:,1:] / right[:,:1] * 1000
            ratio = ld / rd
            assert np.isfinite(ratio).all()
            lo, hi = np.quantile(ratio[1:], [.025, .975], axis=0)
            groups = sample.early_recurrent.value_counts()
            for i, name in enumerate(METRICS):
                comparison.append(dict(period=period, subset=subset, metric=name, cities=len(cities),
                   early_units=int(groups[True]), other_units=int(groups[False]),
                   early_density=ld[0,i], other_density=rd[0,i], ratio=ratio[0,i], ci95_low=lo[i], ci95_high=hi[i]))
    pd.DataFrame(comparison).to_csv(OUT / 'density_ratios.csv', index=False)


def main():
    (OUT / 'months').mkdir(parents=True, exist_ok=True)
    inputs, contract, contract_hash = lock_inputs()
    units = pd.read_csv(EARLY)[KEY + ['pathway','region','early_recurrent']]
    area = pd.read_csv(PANEL, usecols=KEY + ['zone_area_km2']).drop_duplicates().rename(columns={'zone_area_km2':'area_km2'})
    units = units.merge(area,on=KEY,validate='one_to_one').sort_values(KEY).reset_index(drop=True)
    assert len(units) == 1048 and units.city_id.nunique() == 524 and units.early_recurrent.sum() == 340
    assert units.area_km2.gt(0).all() and units.groupby('city_id').size().eq(2).all()
    index = spatial_index(units)
    rows = list(inputs.itertuples(index=False))
    for row in rows:
        if row.month in PILOTS:
            print('Pilot verified', scan_month(row,index,contract_hash)['month'], flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        work = [pool.submit(scan_month,row,index,contract_hash) for row in rows]
        counts = []
        for task in as_completed(work):
            counts.append(task.result())
            if len(counts) % 11 == 0:
                print(f'{len(counts)}/{len(work)} monthly extracts verified',flush=True)
    summarize(units, inputs, contract)
    assert all(sha(ROOT/p)==digest for p,digest in contract['protected'].items())
    save(OUT/'verification.json', dict(status='EXTRACTION_AND_MODEL_PASS', months=len(counts),
         raw_rows=sum(x['raw_rows'] for x in counts), retained=sum(x['retained'] for x in counts),
         exact_duplicates=sum(x['exact_duplicates'] for x in counts), invalid_high_frp=sum(x['invalid_high_frp'] for x in counts),
         counts_sha256=sha(OUT/'density_ratios.csv'), contract_sha256=contract_hash))


if __name__ == '__main__':
    main()
