"""Cross-map WUI ignition sensitivity on frozen Atlas event links."""

from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import rowcol
from rasterio.windows import Window
from rasterio.warp import transform_bounds
import shapely

from build_fig1b_development import summarize as summarize_near
from build_recurrent_ignition_wui import summarize as summarize_recurrent


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'outputs/rebuild_v20260408'
OUT = ROOT/'outputs/manuscript_assets/supplementary/_review_20261203/dual_wui'
ARCHIVE = ROOT/'data/raw/global_wui_science_advances/WUI_GlobeLand30_2020.zip'
MD5 = '838a4facc9a2c30bcbf76864a2d5123f'
POINT = ['lon','lat']


def digest(path, algorithm='sha256'):
    with path.open('rb') as stream:
        return file_digest(stream,algorithm).hexdigest()


def read_frozen(stage, name):
    folder=BASE/stage
    path=folder/name
    meta=json.loads((folder/'provenance.json').read_text(encoding='utf-8-sig'))
    assert digest(path)==meta['event_table_sha256'],path
    return pd.read_parquet(path),path,meta['event_table_sha256']


def tile_bounds(names):
    pairs=[]
    for tile in names:
        uri=f'/vsizip/{ARCHIVE.as_posix()}/{tile}'
        with rasterio.open(uri) as image:
            assert image.crs and image.nodata==0 and image.count==1 and image.dtypes in (('uint8',),('float32',)),tile
            l,b,r,t=transform_bounds(image.crs,'EPSG:4326',*image.bounds,densify_pts=41)
            if r<l:
                pairs.extend([(tile,shapely.box(l,b,180,t)),(tile,shapely.box(-180,b,r,t))])
            else:
                pairs.append((tile,shapely.box(l,b,r,t)))
    return pairs


def read_points(image,x,y):
    rows,columns = rowcol(image.transform,x,y)
    rows,columns=np.asarray(rows),np.asarray(columns)
    keep=(rows>=0)&(rows<image.height)&(columns>=0)&(columns<image.width)
    chosen=np.flatnonzero(keep)
    if not len(chosen):
        return chosen,np.empty(0,dtype=np.uint8)
    selected_rows=rows[keep]
    selected_columns=columns[keep]
    hits=np.empty(len(chosen),dtype=image.dtypes[0])
    # Group by the raster's horizontal strips to read each needed strip once.
    sort=np.argsort(selected_rows,kind='stable')
    breaks=np.r_[0,np.flatnonzero(np.diff(selected_rows[sort]))+1,len(sort)]
    for first,last in zip(breaks[:-1],breaks[1:],strict=True):
        indexes=sort[first:last]
        col=selected_columns[indexes]
        lo,hi=int(col.min()),int(col.max())
        row=int(selected_rows[indexes[0]])
        strip=image.read(1,window=Window(lo,row,hi-lo+1,1),masked=False)[0]
        hits[indexes]=strip[col-lo]
    assert np.isin(hits,[0,1]).all()
    if len(chosen):
        ix=np.unique(np.linspace(0,len(chosen)-1,num=min(4,len(chosen)),dtype=int))
        xy=zip(np.asarray(x)[chosen[ix]],np.asarray(y)[chosen[ix]],strict=True)
        direct=np.array([value[0] for value in image.sample(xy,masked=False)])
        np.testing.assert_array_equal(direct,hits[ix])
    return chosen,hits


def match(locations):
    x=locations.lon.to_numpy(); y=locations.lat.to_numpy()
    with ZipFile(ARCHIVE) as archive:
        names=[name for name in archive.namelist() if name.lower().endswith('.tif')]
        assert len(names)==862,len(names)
        candidates=tile_bounds(names)
        left,right=shapely.STRtree([bound for _,bound in candidates]).query(shapely.points(x,y),predicate='intersects')
        groups=(pd.DataFrame({'point_id':left,'tile':[candidates[i][0] for i in right]})
                .drop_duplicates().groupby('tile'))
        footprint=np.zeros(len(locations),int)
        ones=np.zeros(len(locations),int)
        zeroes=np.zeros(len(locations),int)
        for i,(name,group) in enumerate(groups,1):
            point_ind=group.point_id.to_numpy()
            with MemoryFile(archive.read(name)) as memory, memory.open() as image:
                xx,yy=Transformer.from_crs('EPSG:4326',image.crs,always_xy=True).transform(x[point_ind],y[point_ind])
                hit,values=read_points(image,xx,yy)
            found=point_ind[hit]
            footprint[found]+=1
            ones[found]+=(values==1)
            zeroes[found]+=(values==0)
            if i%60==0:
                print(f'Sampled {i}/{groups.ngroups} relevant WUI tiles',flush=True)
    result=locations.copy()
    result['raster_footprints']=footprint
    result['positive_tiles']=ones
    result['zero_tiles']=zeroes
    result['coverage_class']=np.select([ones>0,zeroes>0],['mapped_wui','zero_or_nodata'],default='outside_tile_footprint')
    assert np.array_equal(footprint,ones+zeroes)
    return result


def reports(near,recurrent,points):
    near=near.merge(points,on=POINT,validate='many_to_one')
    recurrent=recurrent.merge(points,on=POINT,validate='many_to_one')
    near_rows=[]; recurrent_rows=[]; support_rows=[]
    for domain,events in [('near_edge',near),('recurrent',recurrent)]:
        valid_primary = events.wui_class.between(1,8)
        known_secondary = events.coverage_class.eq('mapped_wui')
        hypothetical = events.coverage_class.eq('zero_or_nodata')
        footprint = known_secondary | hypothetical
        total = events['size'].sum()
        for condition,flag in [('primary_classified',valid_primary),('secondary_positive',known_secondary),
                               ('secondary_encoded_zero',hypothetical),('secondary_outside_footprint',~footprint),
                               ('shared_geometric_footprint',valid_primary&footprint)]:
            support_rows.append(dict(domain=domain,condition=condition,links=int(flag.sum()),extent_km2=events.loc[flag,'size'].sum(),
                                     share=float(events.loc[flag,'size'].sum()/total)))
        for scope,keep in [('all_links',pd.Series(True,index=events.index)),('common_footprint',valid_primary&footprint)]:
            for name in ['Schug 10 m','Guo 30 m, zero as unmapped','Guo 30 m, zero unknown']:
                selected=events.loc[keep].copy()
                if name.startswith('Guo'):
                    selected['wui_class']=np.select([known_secondary[keep],hypothetical[keep]&name.endswith('unmapped')],[1,5],default=255)
                if domain=='near_edge':
                    t=summarize_near(selected)
                    near_rows.append(t.assign(product=name,support=scope))
                else:
                    t=summarize_recurrent(selected)
                    recurrent_rows.append(t.assign(product=name,support=scope))
    pd.concat(near_rows,ignore_index=True).to_csv(OUT/'near_edge_comparison.csv',index=False)
    pd.concat(recurrent_rows,ignore_index=True).to_csv(OUT/'recurrent_comparison.csv',index=False)
    pd.DataFrame(support_rows).to_csv(OUT/'raster_support.csv',index=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'verification.json').exists(),'Completed WUI sensitivity already exists'
    assert digest(ARCHIVE,'md5')==MD5
    near,npth,nh=read_frozen('03_fig1b_development','near_edge_event_wui_classification.parquet')
    recurrent,rpth,rh=read_frozen('06_recurrent_ignition_wui','recurrent_event_ignition_wui.parquet')
    cohort=pd.concat([near[POINT],recurrent[POINT]],ignore_index=True).drop_duplicates(POINT).reset_index(drop=True)
    rule={'release':'Zenodo 13745109, 2020', 'archive_md5':MD5,'distinct_point_coordinates':len(cohort),
          'point_rule':'1 identifies mapped WUI. GeoTIFF marks 0 as NoData. Show zero as unknown and separately as no WUI mapped inside the raster footprint. Outside footprint stays unknown.',
          'comparison':'Keep input paths, event extents, near-edge scopes and city link attribution unchanged. Record common geometric support and classification coverage.',
          'edge_rule':'Sample native raster cells; record any overlapping-footprint disagreements and use positive evidence for presence.'}
    (OUT/'analysis_contract.json').write_text(json.dumps(rule,indent=2)+'\n',encoding='utf-8')
    points=match(cohort)
    reports(near,recurrent,points)
    assert digest(npth)==nh and digest(rpth)==rh
    receipt=dict(status='PASS_SAMPLING_AND_WEIGHT_CLOSURE',points=len(points),
                 overlapping_points=int(points.raster_footprints.gt(1).sum()),
                 mixed_binary_overlap=int((points.positive_tiles.gt(0)&points.zero_tiles.gt(0)).sum()),
                 classification={str(k):int(v) for k,v in points.coverage_class.value_counts().items()},
                 input_hashes={str(npth.relative_to(ROOT)):nh,str(rpth.relative_to(ROOT)):rh},
                 outputs={name:digest(OUT/name) for name in ['near_edge_comparison.csv','recurrent_comparison.csv','raster_support.csv']})
    (OUT/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':
    main()
