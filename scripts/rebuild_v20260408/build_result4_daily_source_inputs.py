"""Build Result4-C daily observed fire and source cloud inputs without using PM outcomes."""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod, Transformer
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import box
from shapely.ops import transform
import xarray as xr

from build_result4_daily_receiver_inputs import DAYS, END, PREFLIGHT, START, OUT as RECEIVER, read_json
from extract_result4_daily_viirs import DOMAINS, OUT as DETECTIONS
from materialize_result4_wind_endpoint import OUT as ENDPOINT
from preflight_result4_daily_retrieval import BASE, ROOT, save, sha

OUT = BASE/'62_result4_daily_source_inputs'
SPEC = ROOT/"inputs/checkpoints/result4_daily_source_assembly_20261126.md"
HOURS = pd.date_range(START,END,inclusive='left',freq='h')
FIELDS = ('u10','v10','tcc')
GEOD = Geod(ellps='WGS84')
EQUAL_AREA = Transformer.from_crs(4326,6933,always_xy=True).transform
COLUMNS = ('city_id','container_row','utc_timestamp','Lat','Lon','FRP','DNFlag','Confidence',
           'main_confidence','valid_positive_frp')


def load_records():
    final = read_json(DETECTIONS/'verification.json')
    assert final['status']=='SOURCE_EXTRACTION_PASS' and final['months']==146
    frames = []
    for month,digest in sorted(final['month_receipts'].items()):
        receipt = DETECTIONS/f'{month}_verification.json'
        raw = DETECTIONS/f'{month}.parquet'
        assert sha(receipt)==digest and sha(raw)==read_json(receipt)['output_sha256']
        frames.append(pd.read_parquet(raw,columns=list(COLUMNS)).assign(month=month))
    data = pd.concat(frames,ignore_index=True)
    assert len(data)==final['retained'] and int(data.main_confidence.sum())==final['nominal_high']
    assert not data.duplicated(['city_id','month','container_row']).any()
    assert data.main_confidence.equals(data.Confidence.isin(['N','H']))
    assert data.valid_positive_frp.equals(np.isfinite(data.FRP)&data.FRP.gt(0))
    data['timestamp'] = data.utc_timestamp.dt.tz_convert(None)
    assert data.timestamp.ge(START).all() and data.timestamp.lt(END).all()
    return data


def load_weather(batches):
    pieces = {name: [] for name in FIELDS}
    cursor = START
    axes = None
    for row in batches.sort_values('start').itertuples(index=False):
        path = ROOT/row.path
        assert sha(path)==row.sha256
        with xr.open_dataset(path,engine='netcdf4') as ds:
            if 'valid_time' not in ds.coords:
                ds = ds.rename({'time':'valid_time'})
            ds = ds.sortby(['latitude','longitude'])
            assert set(ds.data_vars)==set(FIELDS)
            start,end = map(pd.Timestamp,(row.start,row.end_exclusive))
            assert start==cursor
            assert pd.DatetimeIndex(ds.valid_time.values).equals(pd.date_range(start,end,inclusive='left',freq='h'))
            cursor = end
            coords = ds.latitude.values,ds.longitude.values
            if axes is not None:
                assert all(np.array_equal(a,b) for a,b in zip(axes,coords))
            axes = coords
            for name in FIELDS:
                arr = ds[name].transpose('valid_time','latitude','longitude').values
                assert np.isfinite(arr).all()
                pieces[name].append(arr)
    assert cursor==END
    arrays = {name:np.concatenate(pieces[name],axis=0) for name in FIELDS}
    assert all(arr.shape==(len(HOURS),len(axes[0]),len(axes[1])) for arr in arrays.values())
    assert all(np.allclose(np.diff(axis),.25,rtol=0,atol=1e-8) for axis in axes)
    return axes,arrays


def source_cloud(domain,lat,lon,tcc):
    assert box(lon[0],lat[0],lon[-1],lat[-1]).covers(domain)
    equal_area = transform(EQUAL_AREA,domain)
    weights = np.array([[equal_area.intersection(transform(EQUAL_AREA,box(x-.125,y-.125,x+.125,y+.125))).area
                         for x in lon] for y in lat])
    np.testing.assert_allclose(weights.sum(),equal_area.area,rtol=1e-10,atol=1e-4)
    assert (weights>0).any()
    weights /= weights.sum()
    assert tcc.min()>=-1e-6 and tcc.max()<=1+1e-6
    hourly = np.einsum('tyx,yx->t',tcc,weights)
    daily = hourly.reshape(-1,24).mean(axis=1)
    assert len(daily)==len(DAYS) and np.isfinite(daily).all()
    for day in (0, len(DAYS)//2, len(DAYS)-1):
        reference = np.average(tcc[day*24:(day+1)*24].mean(axis=0,dtype=np.float64),weights=weights)
        np.testing.assert_allclose(daily[day],reference,rtol=0,atol=1e-12)
    return daily, int((weights>0).sum())


def use_endpoint(city,lat,lon,arrays):
    receipt = read_json(ENDPOINT/'verification.json')
    assert city==582 and receipt['status']=='LOCAL_WIND_ENDPOINT_PASS'
    path = ROOT/receipt['output_path']
    assert sha(path)==receipt['output_sha256']
    with xr.open_dataset(path,engine='netcdf4') as ds:
        ds = ds.sel(latitude=lat,longitude=lon)
        assert pd.DatetimeIndex(ds.valid_time.values).equals(pd.DatetimeIndex([END]))
        for name in ('u10','v10'):
            arrays[name] = np.concatenate([arrays[name],ds[name].transpose('valid_time','latitude','longitude').values],axis=0)


def reference_interp(axis,arr,points):
    """Check selected interpolations using explicit neighboring indices and weights."""
    totals = []
    for point in points:
        base, f = [],[]
        for ticks,value in zip(axis,point):
            i = min(np.searchsorted(ticks,value,side='right')-1,len(ticks)-2)
            base.append(i)
            f.append((value-ticks[i])/(ticks[i+1]-ticks[i]))
        t,y,x = base
        z,v,u = f
        slab = arr[t:t+2,y:y+2,x:x+2].astype(np.float64)
        space = (slab[:,0,0]*(1-u)+slab[:,0,1]*u)*(1-v)+(slab[:,1,0]*(1-u)+slab[:,1,1]*u)*v
        totals.append(space[0]*(1-z)+space[1]*z)
    return totals


def align_records(site,records,lat,lon,arrays):
    hour = ((records.timestamp-START)/pd.Timedelta(hours=1)).to_numpy()
    axis = (np.arange(len(arrays['u10'])),lat,lon)
    points = np.column_stack([hour,records.Lat,records.Lon])
    outside = ~records.Lat.between(lat[0],lat[-1]) | ~records.Lon.between(lon[0],lon[-1])
    missing_time = (hour<0) | (hour>axis[0][-1])
    winds = np.column_stack([RegularGridInterpolator(axis,arrays[name],bounds_error=False,fill_value=np.nan)(points)
                            for name in ('u10','v10')])
    observed = ~(outside.to_numpy()|missing_time)
    assert np.array_equal(np.isfinite(winds).all(axis=1),observed)
    sample = np.flatnonzero(observed)
    sample = sample[np.linspace(0,len(sample)-1,min(64,len(sample)),dtype=int)]
    for j,name in enumerate(('u10','v10')):
        np.testing.assert_allclose(winds[sample,j],reference_interp(axis,arrays[name],points[sample]),rtol=0,atol=1e-11)
    zeros = np.hypot(*winds.T)==0
    bearing,_,distance = GEOD.inv(records.Lon.to_numpy(),records.Lat.to_numpy(),
                                  np.full(len(records),site.city_lon),np.full(len(records),site.city_lat))
    assert np.all(np.isfinite(bearing) & (distance>0))
    angle = np.deg2rad(bearing)
    speed = np.hypot(*winds.T)
    aligned = np.divide(winds[:,0]*np.sin(angle)+winds[:,1]*np.cos(angle),speed,
                        out=np.full(len(records),np.nan),where=observed & ~zeros)
    assert np.all(np.abs(aligned[np.isfinite(aligned)])<=1+1e-12)
    quality = np.select([outside,missing_time,zeros],['outside_grid','missing_hour','calm'],default='supported')
    link = records.copy()
    link['utc_date'] = link.timestamp.dt.normalize()
    link['u10_m_s'],link['v10_m_s'] = winds.T
    link['speed_m_s'] = speed
    link['bearing_deg'] = bearing
    link['direction_status'] = quality
    link['direction_weight'] = np.clip(aligned,0,1)
    return link.drop(columns='timestamp'),len(sample)


def daily_source(link,cloud):
    main = link.loc[link.main_confidence].copy()
    main['positive_frp'] = main.FRP.where(main.valid_positive_frp,0)
    main['weighted_frp'] = main.positive_frp*main.direction_weight.fillna(0)
    main['missing_direction'] = main.valid_positive_frp & main.direction_weight.isna()
    main['frp_unavailable'] = ~main.valid_positive_frp
    main['daytime'] = main.DNFlag.eq('D')
    daily = (main.groupby('utc_date').agg(viirs_detections=('FRP','size'),viirs_day_detections=('daytime','sum'),
        viirs_detections_without_positive_frp=('frp_unavailable','sum'),viirs_positive_frp_without_direction=('missing_direction','sum'),
        observed_frp_mw=('positive_frp','sum'),wind_aligned_frp_mw=('weighted_frp','sum')).reindex(DAYS,fill_value=0))
    sums = daily[['observed_frp_mw','wind_aligned_frp_mw']].sum()
    np.testing.assert_allclose(sums.to_numpy(),main[['positive_frp','weighted_frp']].sum().to_numpy(),rtol=1e-12,atol=1e-10)
    assert int(daily.viirs_detections.sum())==len(main) and daily.viirs_day_detections.le(daily.viirs_detections).all()
    assert np.all(daily.wind_aligned_frp_mw<=daily.observed_frp_mw+1e-9)
    daily.loc[daily.viirs_positive_frp_without_direction.gt(0),'wind_aligned_frp_mw'] = np.nan
    daily['viirs_night_detections'] = daily.viirs_detections-daily.viirs_day_detections
    daily['domain_observation_coverage_verified'] = False
    daily['era5_source_cloud_fraction'] = cloud
    daily.index.name = 'utc_date'
    return daily.reset_index()


def main():
    roles_path = PREFLIGHT/'fixed_twelve_city_roles.csv'
    index = RECEIVER/'source_weather_file_index.csv'
    assert read_json(RECEIVER/'verification.json')['outputs'][index.name]==sha(index)
    paths = [Path(__file__),SPEC,roles_path,index,DOMAINS,DETECTIONS/'verification.json',ENDPOINT/'verification.json']
    fixed = {str(path.resolve().relative_to(ROOT)):sha(path) for path in paths}
    OUT.mkdir()
    save(OUT/'execution_contract.json',{'scope':'Source inputs only','input_hashes':fixed})
    sites = pd.read_csv(roles_path)
    weather = pd.read_csv(index)
    assert len(weather)==189 and weather.batch_id.is_unique
    domains = gpd.read_parquet(DOMAINS)
    data = load_records()
    assert len(sites)==12 and set(sites.city_id)==set(domains.index)==set(data.city_id)==set(weather.city_id)
    daily_frames,links,diagnostics = [],[],[]
    for site in sites.itertuples(index=False):
        city = site.city_id
        (lat,lon),arrays = load_weather(weather.loc[weather.city_id.eq(city)])
        cloud,nodes = source_cloud(domains.loc[city].geometry,lat,lon,arrays.pop('tcc'))
        if city==582:
            use_endpoint(city,lat,lon,arrays)
        link,sampled = align_records(site,data.loc[data.city_id.eq(city)],lat,lon,arrays)
        frame = daily_source(link,cloud).assign(city_id=city)
        links.append(link)
        daily_frames.append(frame)
        diagnostics.append({'city_id':city,'matched_records':len(link),'checked_interpolations':sampled,'cloud_cells':nodes,
                            **{name:int(link.direction_status.eq(name).sum()) for name in ['supported','outside_grid','missing_hour','calm']}})
        print(f'{city}: {len(link)} detections and {len(frame)} UTC dates checked',flush=True)
    link = pd.concat(links,ignore_index=True)
    frame = pd.concat(daily_frames,ignore_index=True)
    frame['core_period'] = frame.utc_date.dt.year.between(2013,2024)
    assert len(frame)==52764 and int(frame.core_period.sum())==52596
    assert not frame.duplicated(['city_id','utc_date']).any() and len(link)==len(data)
    assert frame.viirs_detections.sum()==int(link.main_confidence.sum())
    assert all(sha(ROOT/path)==h for path,h in fixed.items())
    frame.to_parquet(OUT/'source_daily_utc.parquet',index=False)
    link.to_parquet(OUT/'viirs_wind_matches.parquet',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'city_input_diagnostics.csv',index=False)
    names = ['source_daily_utc.parquet','viirs_wind_matches.parquet','city_input_diagnostics.csv','execution_contract.json']
    supported = link.main_confidence & link.valid_positive_frp
    save(OUT/'verification.json',{'status':'DAILY_SOURCE_INPUTS_PASS','source_rows':len(frame),
         'core_rows':int(frame.core_period.sum()),'detection_links':len(link),'nominal_high':int(link.main_confidence.sum()),
         'interpolation_crosschecks':sum(row['checked_interpolations'] for row in diagnostics),
         'positive_frp_direction_unsupported':int((supported & link.direction_weight.isna()).sum()),
         'daily_direction_missing':int(frame.wind_aligned_frp_mw.isna().sum()),
         'no_detected_fire_days':int(frame.viirs_detections.eq(0).sum()),
         'outputs':{name:sha(OUT/name) for name in names},'pm_values_read':False,'models_fitted':False})


if __name__ == '__main__':
    main()
