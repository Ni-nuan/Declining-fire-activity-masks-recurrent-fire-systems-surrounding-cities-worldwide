"""Assemble separate Result4-C daily receiver inputs and index the source files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from preflight_result4_daily_retrieval import BASE, ROOT, save, sha
from verify_result4_daily_pilot import validate_values

OUT = BASE / '59_result4_daily_receiver_inputs'
HYBRID = BASE / '56_result4_arco_hybrid'
RUN = HYBRID / 'run'
PREFLIGHT = BASE / '44_result4_daily_preflight'
EXTENSION = BASE / '48_result4_daily_input_batches/viirs_extension'
SPEC = ROOT / "inputs/checkpoints/result4_daily_receiver_assembly_20261125.md"
START = pd.Timestamp('2012-12-25')
END = pd.Timestamp('2025-01-08')
DAYS = pd.date_range(START, END, inclusive='left')
FIELDS = ('t2m', 'd2m', 'blh', 'tp')
SAMPLE_DAYS = pd.to_datetime(['2012-12-25', '2013-01-01', '2016-02-29', '2023-12-31',
                              '2024-01-01', '2024-02-29', '2024-12-31', '2025-01-07'])


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def expected_times(start, end, freq):
    return pd.date_range(start, end, inclusive='left', freq=freq)


def transport_index(roles):
    plan = read_json(HYBRID / 'prospective_contract.json')
    ledger = read_json(RUN / 'ledger.json')
    final = read_json(RUN / 'final_input_verification.json')
    assert final['status'] == 'ALL_INPUT_QA_PASS' and final['original_parent_count'] == 372
    assert len(plan['requests']) == 297 and len(ledger) == 298
    assert all(record['status'] == 'INPUT_QA_PASS' for record in ledger.values())
    rows = []
    for task in plan['requests']:
        record = ledger[str(task['batch_id'])]
        receipt_path = ROOT / record['verification_path']
        assert sha(receipt_path) == record['verification_sha256']
        receipt = read_json(receipt_path)
        if task['format'] == 'grib':
            assert receipt['status'] == 'GRIB_EXACT_INPUT_QA_PASS'
            assert receipt['raw_sha256'] == record['raw_sha256']
            files = receipt['existing_input_verifier']['files']
            assert len(files) == 1 and files[0]['path'] == receipt['decoded_path']
            assert files[0]['sha256'] == receipt['decoded_sha256']
        else:
            assert receipt['status'] == 'BATCH_INPUT_QA_PASS'
            files = receipt['files']
        assert all((ROOT / f['path']).stat().st_size == f['bytes'] for f in files)
        rows.append((task, files))
    for city_id in roles.city_id:
        for family, end in [('ERA5_SOURCE_GRID', END), ('ERA5_RECEIVER_CONTROLS', END+pd.Timedelta(hours=1))]:
            intervals = sorted((pd.Timestamp(t['start']), pd.Timestamp(t['end_exclusive']))
                               for t, _ in rows if t['city_id'] == city_id and t['family'] == family)
            assert intervals[0][0] == START and intervals[-1][1] == end
            assert all(a[1] == b[0] for a,b in zip(intervals, intervals[1:]))
    return rows


def viirs_inventory():
    old = pd.read_csv(PREFLIGHT / 'current_viirs_month_inventory.csv', dtype={'month': str}).set_index('month')
    rows = []
    for date in pd.date_range(START.replace(day=1), END.replace(day=1), freq='MS'):
        month = date.strftime('%Y%m')
        if month in old.index:
            row = old.loc[month]
            path, size, digest = ROOT / row.path, int(row.bytes), None
        else:
            receipt = read_json(EXTENSION / f'{month}_verified.json')
            assert receipt['status'] == 'CONTAINER_CRC_SCHEMA_DATE_QA_PASS' and str(receipt['month']) == month
            path, size, digest = EXTENSION / receipt['filename'], receipt['local_bytes'], receipt['sha256']
        assert path.name == f'VNP14IMGML.{month}.C2.04.csv.gz' and path.stat().st_size == size > 0
        rows.append({'month': month, 'path': str(path.relative_to(ROOT)), 'bytes': size,
                     'verified_sha256': digest, 'domain_observation_coverage_verified': False})
    assert len(rows) == 146
    return pd.DataFrame(rows)


def grid(series):
    return tuple(np.sort(series[axis].values) for axis in ('latitude', 'longitude'))


def nearest_node(lat, lon, y, x):
    latr, lonr, yr, xr_ = map(np.deg2rad, (lat, lon, y, x))
    distances = np.sin((latr[:, None]-yr)/2)**2 + np.cos(latr[:, None])*np.cos(yr)*np.sin((lonr-xr_)/2)**2
    i, j = np.unravel_index(np.argmin(distances), distances.shape)
    return float(lat[i]), float(lon[j])


def bracketing(values, point):
    i = min(max(np.searchsorted(values, point, side='right')-1, 0), len(values)-2)
    a, b = values[i:i+2]
    assert a <= point <= b, 'Receiver outside original grid'
    w = (point-a)/(b-a)
    return [float(a), float(b)], [float(1-w), float(w)]


def read_points(path, names, start, end, freq, site, previous_grid=None, mode='nearest'):
    with xr.open_dataset(path, engine='netcdf4') as ds:
        if 'valid_time' not in ds.coords:
            ds = ds.rename({'time': 'valid_time'})
        ds = ds.sel(valid_time=slice(start, end-pd.Timedelta(nanoseconds=1)))
        times = pd.DatetimeIndex(ds.valid_time.values)
        assert times.equals(expected_times(start,end,freq)), f'Inconsistent time axis in {path.name}'
        lat, lon = grid(ds)
        if previous_grid is not None:
            assert all(np.array_equal(a,b) for a,b in zip((lat,lon),previous_grid)), 'Grid changes across intervals'
        y, x = site.city_lat, site.city_lon
        assert lat[0] <= y <= lat[-1] and lon[0] <= x <= lon[-1]
        assert set(ds.data_vars) == set(names)
        if mode == 'nearest':
            iy, ix = nearest_node(lat,lon,y,x)
            coordinates = {'cams_lat': iy, 'cams_lon': ix}
            selected = ds.sel(latitude=iy,longitude=ix)
        else:
            ys, wy = bracketing(lat,y)
            xs, wx = bracketing(lon,x)
            coordinates = {'era_lat': ys, 'era_lon': xs, 'era_lat_weights': wy, 'era_lon_weights': wx}
            selected = ds.sel(latitude=ys,longitude=xs)
        output = {}
        sample_mask = times.normalize().isin(SAMPLE_DAYS) | (times-pd.Timedelta(hours=1)).normalize().isin(SAMPLE_DAYS)
        for name in names:
            if mode == 'nearest':
                values = selected[name].transpose('valid_time').values.astype(np.float64)
            else:
                corners = selected[name].transpose('valid_time','latitude','longitude').values.astype(np.float64)
                validate_values(name,corners,ds[name].attrs.get('units'))
                values = np.einsum('tij,i,j->t',corners,wy,wx)
                if sample_mask.any():
                    reference = selected[name].isel(valid_time=sample_mask).astype(np.float64).interp(latitude=y,longitude=x)
                    np.testing.assert_allclose(values[sample_mask],reference.values,atol=1e-10,rtol=1e-13)
            validate_values(name,values,ds[name].attrs.get('units'))
            output[name] = pd.Series(values,index=times)
    return output,(lat,lon),coordinates


def daily(parts, freq, scale, shift_hours=0, total=False):
    full = pd.concat(parts).sort_index().loc[START+pd.Timedelta(hours=shift_hours):END+pd.Timedelta(hours=shift_hours)-pd.Timedelta(nanoseconds=1)]
    step = pd.Timedelta(freq)
    shifted = full.copy(deep=False)
    shifted.index = shifted.index - pd.Timedelta(hours=shift_hours)
    assert shifted.index.equals(expected_times(START,END,freq))
    count = int(pd.Timedelta(days=1)/step)
    hourly = shifted.to_numpy().reshape(-1,count)
    result = (hourly.sum(axis=1) if total else hourly.mean(axis=1))*scale
    for day in SAMPLE_DAYS:
        reference = full.loc[day+pd.Timedelta(hours=shift_hours):day+pd.Timedelta(days=1,hours=shift_hours)-step]
        assert len(reference) == count
        np.testing.assert_allclose(result[DAYS.get_loc(day)], (reference.sum() if total else reference.mean())*scale,
                                   rtol=1e-12,atol=1e-10)
    return result,count


def main():
    OUT.mkdir()
    fixed_paths = [SPEC, Path(__file__), PREFLIGHT/'fixed_twelve_city_roles.csv',
                   PREFLIGHT/'cached_coordinate_source_file_checks.csv', PREFLIGHT/'current_viirs_month_inventory.csv',
                   HYBRID/'prospective_contract.json',RUN/'ledger.json',RUN/'final_input_verification.json']
    protected = {str(path.resolve().relative_to(ROOT)):sha(path) for path in fixed_paths}
    save(OUT/'execution_contract.json', {'scope':'Daily receiver inputs and source path inventory only', 'protected':protected})
    roles = pd.read_csv(PREFLIGHT/'fixed_twelve_city_roles.csv').sort_values('selection_order')
    assert len(roles) == 12 and roles.city_id.is_unique
    inputs = transport_index(roles)
    source = pd.DataFrame([{'batch_id':t['batch_id'],'city_id':t['city_id'],'format':t['format'],
                            'start':t['start'],'end_exclusive':t['end_exclusive'], **f}
                           for t,files in inputs if t['family']=='ERA5_SOURCE_GRID' for f in files])
    assert source.batch_id.nunique() == 189
    source.drop(columns='dimensions').to_csv(OUT/'source_weather_file_index.csv',index=False)
    viirs = viirs_inventory()
    viirs.to_csv(OUT/'viirs_month_file_index.csv',index=False)
    cache = pd.read_csv(PREFLIGHT/'cached_coordinate_source_file_checks.csv').query("dataset == 'CAMS_PM25'")
    assert len(cache) == 12
    receivers, coordinates, provenance = [], [], []
    for site in roles.itertuples(index=False):
        matched = [r for r in cache.itertuples() if Path(r.path).parent.name.startswith(f'{site.city_id}_')]
        assert len(matched) == 1
        old = ROOT / matched[0].path
        assert old.stat().st_size == matched[0].cached_bytes
        provenance.append({'city_id':site.city_id,'family':'CAMS_2003_2023','path':matched[0].path,'sha256':sha(old)})
        historical, cams_grid, cams_coords = read_points(old,['pm2p5'],START,pd.Timestamp('2024-01-01'),'3h',site)
        series = {name: [] for name in FIELDS}
        series['pm2p5'] = [historical['pm2p5']]
        era_grid = None
        for task, files in sorted(inputs, key=lambda pair: pair[0]['start']):
            if task['city_id'] != site.city_id or task['family'] == 'ERA5_SOURCE_GRID':
                continue
            assert len(files) == 1
            f = files[0]
            path = ROOT / f['path']
            assert sha(path) == f['sha256']
            provenance.append({'city_id':site.city_id,'family':task['family'],'path':f['path'],'sha256':f['sha256']})
            start,end = map(pd.Timestamp,(task['start'],task['end_exclusive']))
            if task['family'] == 'CAMS_RECEIVER_EXTENSION':
                values, _, extension_coords = read_points(path,['pm2p5'],start,end,'3h',site,cams_grid)
                assert extension_coords == cams_coords
            else:
                values, era_grid, era_coords = read_points(path,task['fields'],start,end,'1h',site,era_grid,'bilinear')
            for name,value in values.items():
                series[name].append(value)
        coordinates.append({'city_id':site.city_id,'city_lat':site.city_lat,'city_lon':site.city_lon,**cams_coords,**era_coords})
        frame = pd.DataFrame({'city_id':site.city_id,'utc_date':DAYS,'core_period':DAYS.year.isin(range(2013,2025))})
        for name,column in [('pm2p5','cams_pm25_ug_m3'),('t2m','era5_t2m_K'),('d2m','era5_d2m_K'),
                            ('blh','era5_blh_m'),('tp','era5_tp_mm')]:
            step, scale = ('3h',1e9) if name == 'pm2p5' else ('1h',1000 if name == 'tp' else 1)
            frame[column],frame[column+'_n'] = daily(series[name],step,scale,shift_hours=int(name=='tp'),total=name=='tp')
        receivers.append(frame)
        print(f'{site.city_id}: {len(frame)} UTC receiver days verified',flush=True)
    table = pd.concat(receivers,ignore_index=True)
    assert len(table)==52764 and int(table.core_period.sum())==52596
    assert not table.duplicated(['city_id','utc_date']).any() and np.isfinite(table.select_dtypes('number')).all().all()
    assert all(sha(ROOT/p)==h for p,h in protected.items())
    table.to_parquet(OUT/'receiver_daily_utc.parquet',index=False)
    save(OUT/'receiver_grid_support.json',coordinates)
    pd.DataFrame(provenance).to_csv(OUT/'receiver_source_provenance.csv',index=False)
    names = ['receiver_daily_utc.parquet','receiver_grid_support.json','receiver_source_provenance.csv',
             'source_weather_file_index.csv','viirs_month_file_index.csv','execution_contract.json']
    save(OUT/'verification.json',{'status':'DAILY_RECEIVER_INPUTS_PASS','cities':12,'days_per_city':len(DAYS),
         'receiver_rows':len(table),'main_period_rows':int(table.core_period.sum()),'source_weather_batches':189,
         'viirs_months':len(viirs),'reference_city_days':12*len(SAMPLE_DAYS),'reference_aggregates':12*len(SAMPLE_DAYS)*5,
         'outputs':{name:sha(OUT/name) for name in names},'models_fitted':False})


if __name__ == '__main__':
    main()
