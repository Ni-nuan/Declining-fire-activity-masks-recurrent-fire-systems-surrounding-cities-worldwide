"""Recover the single required wind endpoint from already verified local chunks."""
import numpy as np
import pandas as pd
import xarray as xr

from build_result4_daily_receiver_inputs import OUT as RECEIVER, read_json
from extract_result4_daily_viirs import OUT as DETECTIONS
from preflight_result4_daily_retrieval import BASE, ROOT, save, sha
from probe_result4_arco_values import META, Reader
from run_result4_arco_sources import indices_for
from verify_result4_daily_pilot import validate_values

OUT = BASE/'61_result4_wind_endpoint'
CACHE = BASE/'55_result4_arco_sources/chunks'
SPEC = ROOT/"inputs/checkpoints/result4_wind_endpoint_20261125.md"
ANCHOR = pd.Timestamp('2025-01-07 23:00')
ENDPOINT = pd.Timestamp('2025-01-08 00:00')


class CacheOnlyReader(Reader):
    def __init__(self):
        self.folder = CACHE
        self.metadata = read_json(META)['metadata']
        self.receipts = read_json(CACHE/'chunk_receipts.json')
        self.used = {}

    def chunk(self, name, indices):
        key = name+'/'+'.'.join(map(str,indices))
        assert key in self.receipts, f'Required cache chunk is absent: {key}'
        result = super().chunk(name,indices)
        self.used[key] = self.receipts[key]['sha256']
        return result


def main():
    pilot = DETECTIONS/'202501.parquet'
    receipt = read_json(DETECTIONS/'202501_verification.json')
    assert receipt['output_sha256'] == sha(pilot)
    records = pd.read_parquet(pilot,columns=['city_id','utc_timestamp','main_confidence','valid_positive_frp'])
    needs = records[records.utc_timestamp.gt(ANCHOR.tz_localize('UTC')) & records.main_confidence & records.valid_positive_frp]
    assert len(needs)==5 and set(needs.city_id)=={582}
    index = pd.read_csv(RECEIVER/'source_weather_file_index.csv')
    row, = index[(index.city_id==582)&(index.end_exclusive=='2025-01-08T00:00:00')].itertuples(index=False)
    assert row.format == 'arco' and row.batch_id == 300200
    previous = ROOT/row.path
    assert sha(previous) == row.sha256
    before = read_json(previous.parent/'input_verification.json')
    assert before['metadata_sha256'] == sha(META)
    OUT.mkdir()
    inputs = [SPEC,META,previous,pilot,CACHE/'chunk_receipts.json']
    protected = {str(p.relative_to(ROOT)):sha(p) for p in inputs}
    save(OUT/'execution_contract.json',{'inputs':protected,'city_id':582,'endpoint_utc':ENDPOINT.isoformat(),
                                        'fields':['u10','v10'],'transport':'Existing local cache only'})
    reader = CacheOnlyReader()
    assert reader.metadata['time/.zattrs']['units'] == 'seconds since 1970-01-01'
    time = pd.to_datetime(reader.read('time',[slice(None)]),unit='s')
    lat = reader.read('latitude',[slice(None)])
    lon = reader.read('longitude',[slice(None)])
    with xr.open_dataset(previous,engine='netcdf4') as reference:
        ts,_ = indices_for(time.values,pd.DatetimeIndex([ANCHOR,ENDPOINT]).values)
        ys,_ = indices_for(lat,np.sort(reference.latitude.values))
        xs,_ = indices_for(lon,np.sort(reference.longitude.values))
        data = xr.Dataset(coords={'valid_time':time[ts],'latitude':lat[ys],'longitude':lon[xs]})
        for field in ('u10','v10'):
            attrs = reader.metadata[field+'/.zattrs']
            assert attrs['_ARRAY_DIMENSIONS'] == ['time','latitude','longitude']
            values = reader.read(field,[ts,ys,xs])
            validate_values(field,values,attrs['units'])
            data[field] = (('valid_time','latitude','longitude'),values,{'units':attrs['units']})
            np.testing.assert_array_equal(data[field].sel(valid_time=ANCHOR,latitude=reference.latitude,longitude=reference.longitude),
                                          reference[field].sel(valid_time=ANCHOR))
        endpoint = data.sel(valid_time=[ENDPOINT])
        assert all(sha(ROOT/p)==h for p,h in protected.items())
        target = OUT/'city_582_wind_20250108_00UTC.nc'
        endpoint.to_netcdf(target,engine='netcdf4')
    save(OUT/'verification.json',{'status':'LOCAL_WIND_ENDPOINT_PASS','records_supported':len(needs),
         'grid_nodes':int(endpoint.latitude.size*endpoint.longitude.size),'exact_overlap_fields':['u10','v10'],
         'used_cache_chunks':reader.used,'output_sha256':sha(target),'output_path':str(target.relative_to(ROOT))})


if __name__ == '__main__':
    main()
