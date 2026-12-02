"""Extract and verify monthly VIIRS detections in the fixed Result4 source domains."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from build_result4_daily_receiver_inputs import OUT as RECEIVER, read_json
from inspect_result4_daily_headers import EXPECTED
from preflight_result4_daily_retrieval import BASE, ROOT, save, sha

OUT = BASE / '60_result4_daily_viirs_detections'
SPEC = ROOT / "inputs/checkpoints/result4_daily_viirs_extraction_20261125.md"
DOMAINS = BASE / '46_result4_daily_spatial_inventory/fixed_twelve_source_domains.parquet'
INDEX = RECEIVER / 'viirs_month_file_index.csv'
PILOTS = ('201212', '201602', '202401', '202501')
LOW, HIGH = 20121225, 20250107


def clip_month(row, domains, tree, contract_hash):
    month = row.month
    raw = ROOT / row.path
    target = OUT / f'{month}.parquet'
    receipt = OUT / f'{month}_verification.json'
    if receipt.exists():
        result = read_json(receipt)
        assert result['contract_sha256'] == contract_hash and sha(target) == result['output_sha256']
        return result
    start_stat = raw.stat()
    assert start_stat.st_size == row.bytes
    digest = sha(raw)
    if pd.notna(row.verified_sha256):
        assert digest == row.verified_sha256
    with gzip.open(raw,'rt',encoding='utf-8-sig') as source:
        assert source.readline().rstrip('\r\n').split(',') == EXPECTED
    boxes = domains.bounds.to_numpy()
    all_rows, type0_candidates, frames = 0, 0, []
    first = pd.Timestamp(f'{month[:4]}-{month[4:]}-01')
    valid_days = set(pd.date_range(first,first+pd.offsets.MonthBegin(),inclusive='left').strftime('%Y%m%d').astype(int))
    for chunk in pd.read_csv(raw,chunksize=350_000,float_precision='round_trip',
                             dtype={'YYYYMMDD':'int32','HHMM':'int32','Line':'int32','Sample':'int32',
                                    'Type':'int16','Lat':'float64','Lon':'float64','Confidence':str,'DNFlag':str}):
        all_rows += len(chunk)
        assert set(chunk.YYYYMMDD.unique()) <= valid_days
        time = chunk.HHMM.to_numpy()
        assert ((time >= 0) & (time//100 < 24) & (time%100 < 60)).all()
        x,y = chunk.Lon.to_numpy(),chunk.Lat.to_numpy()
        assert ((x >= -180) & (x <= 180) & (y >= -90) & (y <= 90)).all()
        candidate = np.zeros(len(chunk),dtype=bool)
        for west,south,east,north in boxes:
            candidate |= (x >= west) & (x <= east) & (y >= south) & (y <= north)
        selected = chunk.loc[candidate & chunk.Type.eq(0) & chunk.YYYYMMDD.between(LOW,HIGH)]
        type0_candidates += len(selected)
        point, city = tree.query(shapely.points(selected.Lon,selected.Lat),predicate='within')
        if month in PILOTS:
            for i,domain in enumerate(domains.geometry):
                inside = np.flatnonzero(shapely.contains_xy(domain,selected.Lon,selected.Lat))
                np.testing.assert_array_equal(np.sort(point[city==i]),inside)
        if len(point):
            linked = selected.iloc[point].copy()
            linked['city_id'] = domains.index.to_numpy()[city]
            linked['container_row'] = linked.index.to_numpy()+1
            frames.append(linked)
    after_stat = raw.stat()
    assert all_rows > 0 and (after_stat.st_size,after_stat.st_mtime_ns) == (start_stat.st_size,start_stat.st_mtime_ns)
    assert frames, f'No source detections matched in {month}'
    data = pd.concat(frames).sort_values(['city_id','container_row'],kind='stable')
    before = len(data)
    data = data.drop_duplicates(['city_id',*EXPECTED]).reset_index(drop=True)
    assert data.DNFlag.isin(['D','N']).all() and data.Confidence.isin(['L','N','H']).all()
    data['main_confidence'] = data.Confidence.isin(['N','H'])
    data['valid_positive_frp'] = np.isfinite(data.FRP) & data.FRP.gt(0)
    data['utc_timestamp'] = pd.to_datetime(data.YYYYMMDD.astype(str),format='%Y%m%d',utc=True)+pd.to_timedelta(
        data.HHMM//100*60+data.HHMM%100,unit='min')
    temporary = target.with_suffix('.parquet.part')
    data.to_parquet(temporary,index=False)
    temporary.replace(target)
    result = {'status':'MONTH_SOURCE_EXTRACTION_PASS','month':month,'input_sha256':digest,
              'contract_sha256':contract_hash,'output_sha256':sha(target),'raw_rows':all_rows,
              'type0_bbox_candidates':type0_candidates,'matched_before_dedup':before,
              'exact_duplicates':before-len(data),'retained':len(data),'nominal_high':int(data.main_confidence.sum()),
              'zero_frp':int(data.FRP.eq(0).sum()),'invalid_frp':int((~np.isfinite(data.FRP) | data.FRP.lt(0)).sum()),
              'city_matches':data.groupby('city_id').size().to_dict(),'domain_observation_coverage_verified':False,
              'independent_spatial_check':month in PILOTS}
    save(receipt,result)
    return result


def main(pilot):
    previous = read_json(RECEIVER/'verification.json')
    assert previous['status'] == 'DAILY_RECEIVER_INPUTS_PASS' and previous['outputs'][INDEX.name] == sha(INDEX)
    index = pd.read_csv(INDEX,dtype={'month':str})
    assert len(index)==146 and index.month.is_unique
    domains = gpd.read_parquet(DOMAINS)
    assert len(domains)==12 and domains.index.is_unique and domains.crs.to_epsg()==4326
    assert domains.geometry.is_valid.all() and not domains.geometry.is_empty.any()
    tree = shapely.STRtree(domains.geometry.to_numpy())
    OUT.mkdir(exist_ok=True)
    contract = OUT/'execution_contract.json'
    fixed = {str(path.resolve().relative_to(ROOT)):sha(path) for path in [INDEX,DOMAINS,SPEC,Path(__file__)]}
    if not contract.exists():
        save(contract,{'protected':fixed,'date_range_utc':[LOW,HIGH],'scope':'Source records only'})
    assert read_json(contract)['protected'] == fixed
    contract_hash = sha(contract)
    if not pilot:
        assert all(read_json(OUT/f'{m}_verification.json')['independent_spatial_check'] for m in PILOTS)
    subset = index[index.month.isin(PILOTS)] if pilot else index
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = []
        for result in pool.map(lambda row:clip_month(row,domains,tree,contract_hash),subset.itertuples(index=False)):
            results.append(result)
            print(f"{result['month']}: {result['retained']} source detections verified",flush=True)
    assert all(sha(ROOT/path)==digest for path,digest in fixed.items())
    save(OUT/('pilot_verification.json' if pilot else 'verification.json'),{
        'status':'SOURCE_EXTRACTION_PILOT_PASS' if pilot else 'SOURCE_EXTRACTION_PASS',
        'months':len(results),'retained':sum(result['retained'] for result in results),
        'nominal_high':sum(result['nominal_high'] for result in results),
        'exact_duplicates':sum(result['exact_duplicates'] for result in results),
        'month_receipts':{result['month']:sha(OUT/f"{result['month']}_verification.json") for result in results}})


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
