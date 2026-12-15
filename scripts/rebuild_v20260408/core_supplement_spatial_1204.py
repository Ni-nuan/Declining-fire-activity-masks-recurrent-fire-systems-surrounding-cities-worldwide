"""Perimeter and historical fire-core checks for the fixed 1204 city zones."""
import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyogrio
from pyproj import Transformer
import shapely

from core_supplement_1204 import (ROOT, BASE, OUT, KEY, UNIT_YEAR, YEARS, EARLY, DENSITIES, PHYSICAL,
    FROZEN, FROZEN_T, FROZEN_U, HIST, frozen, events_path, scenario, record_source, write_json)
from result3_spatial_grid_core import grid_fraction
from review_result3_perimeter_identity import FIELDS, canonical

LIB = BASE/'24_result3_event_geometry_library/years'
GRID = BASE/'25_result3_spatial_grid'
RECENT = BASE/'28_result3_extended_spatial'
BANDS = BASE/'01_smoke_2003/working_city_subbands.parquet'
HOLDOUT = BASE/'20_result2_recent_holdout'
PERIM = ROOT/'data/raw/gfa_v20260408_full/SHP_perimeters.zip'
LAND = ROOT/'data/external/world_map/ne_10m_land.shp'
CACHE = OUT/'inputs/perimeter_grid'
XFORM = Transformer.from_crs(4326,'ESRI:54009',always_xy=True)
BUDGETS = [.10,.20,.30,.50]
RANDOM_SEED = 20261205
REPLICATES = 1999
GRID_COLUMNS = KEY+['year','gx','gy','mapped_extent','mode','scale_m']


def read_zones():
    bands=gpd.read_parquet(BANDS).to_crs('ESRI:54009')
    return bands[KEY+['geometry']].dissolve(by=KEY).geometry


def missing_geometries(y, links, ids):
    if not len(ids):
        return {}
    source=f'/vsizip/{PERIM.as_posix()}/GFA_v20260408_perimeters_{y}.shp'
    batches=[]
    with pyogrio.open_arrow(source,columns=FIELDS,use_pyarrow=True,return_fids=True,batch_size=32768) as (meta,reader):
        assert meta['crs']=='EPSG:4326'
        for batch in reader:
            bid=batch.column(batch.schema.get_field_index('fire_ID'))
            take=pc.is_in(bid,value_set=pc.cast(ids.tolist(),bid.type))
            block=batch.filter(take)
            if block.num_rows:
                batches.append(block.to_pandas())
    frame=pd.concat(batches,ignore_index=True)
    assert set(frame.fire_ID)==set(ids) and frame.wkb_geometry.notna().all()
    ignition=links.drop_duplicates('fire_ID').set_index('fire_ID')
    assert np.array_equal(frame['size'],ignition.loc[frame.fire_ID,'size'])
    duplicates=frame.loc[frame.fire_ID.duplicated(keep=False)]
    overlaps=[]
    for fire_id, group in duplicates.groupby('fire_ID'):
        for field in FIELDS:
            expected=fire_id if field=='fire_ID' else ignition.at[fire_id,field]
            assert {canonical(field,value) for value in group[field]}=={canonical(field,expected)},(y,fire_id,field)
        overlaps.append(dict(year=y,fire_ID=fire_id,fids='|'.join(map(str,group.OGC_FID)),
            distinct_wkbs=group.wkb_geometry.nunique()))
    g=shapely.from_wkb(frame.wkb_geometry.to_numpy())
    invalid=~shapely.is_valid(g)
    g[invalid]=shapely.make_valid(g[invalid],method='linework',keep_collapsed=True)
    assert not shapely.is_empty(g).any() and shapely.is_valid(g).all()
    frame['g']=g
    rows=frame.drop_duplicates('fire_ID').set_index('fire_ID')
    for fire_id,group in duplicates.groupby('fire_ID'):
        if group.wkb_geometry.nunique()>1:
            rows.at[fire_id,'g']=shapely.union_all(g[group.index])
    projected=shapely.transform(rows.g.to_numpy(),XFORM.transform,interleaved=False)
    assert shapely.is_valid(projected).all() and (shapely.area(projected)>0).all()
    return dict(zip(rows.index,projected)), dict(raw_records=len(frame), repaired_records=int(invalid.sum()),
        duplicate_groups=len(overlaps), duplicate_records=overlaps)


def build():
    first=GRID/'cell_year'
    early=pd.read_csv(HIST,usecols=KEY+['R'])
    early=early.loc[early.R.ge(5),KEY]
    full=pd.read_csv(FROZEN_U,usecols=KEY+['recurrent_multi'])
    full=full.loc[full.recurrent_multi,KEY]
    added=early.merge(full,on=KEY,how='left',indicator=True).query("_merge == 'left_only'")[KEY]
    zones=read_zones()
    CACHE.mkdir(parents=True,exist_ok=True)
    for y in YEARS:
        clip_path=CACHE/f'clips_{y}.parquet'
        grid_path=CACHE/f'early_extra_cells_{y}.parquet'
        qa_path=CACHE/f'geometry_{y}.json'
        if all(x.exists() for x in (clip_path,grid_path,qa_path)):
            continue
        links=pd.read_parquet(events_path(y),columns=UNIT_YEAR+list(dict.fromkeys(FIELDS+['landcover'])))
        library=pd.read_parquet(LIB/f'event_geometries_{y}.parquet',columns=['fire_ID','projected_wkb'])
        full_geom=dict(zip(library.fire_ID,shapely.from_wkb(library.projected_wkb.to_numpy())))
        missing=np.setdiff1d(links.fire_ID.unique(),library.fire_ID)
        audit={}
        if len(missing):
            supplements,audit=missing_geometries(y,links,missing)
            full_geom.update(supplements)
        clips=pd.read_parquet(GRID/'clipping'/f'links_{y}.parquet')
        saved=clips.rename(columns={'mapped_extent':'intersection_size'}).assign(year=y)
        work=links.merge(clips[KEY+['fire_ID']],on=KEY+['fire_ID'],how='left',indicator=True).query("_merge == 'left_only'").copy()
        geom=np.array([full_geom[k] for k in work.fire_ID],dtype=object)
        zone=zones.loc[pd.MultiIndex.from_frame(work[KEY])].to_numpy()
        intersection=shapely.intersection(geom,zone)
        ga=shapely.area(geom)
        fraction=shapely.area(intersection)/ga
        assert np.isfinite(fraction).all() and (fraction>=0).all() and (fraction<=1+1e-8).all()
        work['fraction_kept']=fraction
        work['intersection_size']=work['size']*fraction
        rebuilt=pd.concat([saved,work],ignore_index=True)
        rebuilt=rebuilt[UNIT_YEAR+['fire_ID','fraction_kept','intersection_size']]
        assert not rebuilt.duplicated(UNIT_YEAR+['fire_ID']).any()
        assert len(rebuilt)==len(links)
        extra=links.merge(added,on=KEY,validate='many_to_one')
        work_positions=pd.Series(np.arange(len(work)),index=pd.MultiIndex.from_frame(work[KEY+['fire_ID']]))
        extra_index=work_positions.loc[pd.MultiIndex.from_frame(extra[KEY+['fire_ID']])].to_numpy()
        footprint={}
        full_rows,clipped_rows=[],[]
        for j,row in zip(extra_index,extra.itertuples(index=False),strict=True):
            if row.fire_ID not in footprint:
                gx,gy,weights=grid_fraction(geom[j],2500,ga[j])
                assert abs(weights.sum()-1)<1e-8,(y,row.fire_ID)
                footprint[row.fire_ID]=list(zip(gx,gy,weights,strict=True))
            full_rows.extend((row.city_id,row.zone,y,int(x),int(z),row.size*w)
                for x,z,w in footprint[row.fire_ID])
            gx,gy,weights=grid_fraction(intersection[j],5000,ga[j])
            assert abs(weights.sum()-fraction[j])<1e-8,(y,row.fire_ID)
            clipped_rows.extend((row.city_id,row.zone,y,int(x),int(z),row.size*w)
                for x,z,w in zip(gx,gy,weights,strict=True))
        columns=GRID_COLUMNS[:len(KEY)+4]
        grouping=KEY+['year','gx','gy']
        full_cells=pd.DataFrame(full_rows,columns=columns)
        cells=[]
        for scale in (2500,5000,10000):
            factor=scale//2500
            each=full_cells.assign(gx=full_cells.gx//factor,gy=full_cells.gy//factor)
            cells.append(each.groupby(grouping,as_index=False).mapped_extent.sum().assign(mode='full_source',scale_m=scale))
            assert np.isclose(cells[-1].mapped_extent.sum(),extra['size'].sum(),rtol=1e-8)
        clipcells=pd.DataFrame(clipped_rows,columns=columns).groupby(grouping,as_index=False).mapped_extent.sum()
        assert np.isclose(clipcells.mapped_extent.sum(),work.iloc[extra_index].intersection_size.sum(),rtol=1e-8)
        cells.append(clipcells.assign(mode='strict_zone',scale_m=5000))
        rebuilt.to_parquet(clip_path,index=False)
        pd.concat(cells,ignore_index=True).to_parquet(grid_path,index=False)
        write_json(qa_path,dict(year=y,existing_geometry=len(library),new_required_geometry=len(missing),links=len(links),
            reused_clipped_links=len(saved),new_clipped_links=len(work),early_group_extra_links=len(extra),**audit))
        print(f'E04/E12 geometry: {y}, {len(missing)} newly matched perimeters, {len(extra)} additional early links',flush=True)


def area_checks():
    from core_supplement_1204 import digest
    out=OUT/'E04';out.mkdir(parents=True,exist_ok=True)
    annual,_,original,events=frozen()
    targets=pd.read_csv(HIST,usecols=KEY+['Y_annual'])
    zones=read_zones()
    land=gpd.read_file(LAND).to_crs('ESRI:54009')
    land_geoms=shapely.make_valid(land.geometry.to_numpy())
    tree=shapely.STRtree(land_geoms)
    rows=[]
    baseline_area=annual.drop_duplicates(KEY).set_index(KEY).zone_area_km2
    for key,zone in zones.items():
        local=tree.query(zone,predicate='intersects')
        area=shapely.union_all(shapely.intersection(land_geoms[local],zone)).area/1e6
        assert area>0
        rows.append((*key,baseline_area.loc[key],area,zone.area/1e6))
    areas=pd.DataFrame(rows,columns=KEY+['zone_area_km2','land_km2','reprojected_geometry_km2'])
    areas['land_fraction']=areas.land_km2/areas.reprojected_geometry_km2
    assert areas.land_fraction.between(0,1+1e-9).all()
    clips=[]
    for y in YEARS:
        size=pd.read_parquet(events_path(y),columns=UNIT_YEAR+['fire_ID','size'])
        q=pd.read_parquet(CACHE/f'clips_{y}.parquet').merge(size,on=UNIT_YEAR+['fire_ID'],validate='one_to_one')
        assert len(q)==len(size)
        np.testing.assert_allclose(q.intersection_size,q['size']*q.fraction_kept,rtol=1e-12,atol=1e-12)
        clips.append(q)
    clips=pd.concat(clips,ignore_index=True)
    areas.to_csv(out/'zone_areas.csv',index=False)
    components=clips.groupby(UNIT_YEAR).intersection_size.sum().rename('intersection_size').reset_index()
    audit=dict(event_links=len(clips),full_area=clips['size'].sum(),intersection_area=clips.intersection_size.sum(),
        retained_area_share=clips.intersection_size.sum()/clips['size'].sum(),median_link_fraction=clips.fraction_kept.median(),
        links_below_95pct=clips.fraction_kept.lt(.95).mean(),links_zero_clipped=int(clips.fraction_kept.eq(0).sum()),
        land_fraction_quantiles={str(q):areas.land_fraction.quantile(q) for q in (0,.05,.25,.5,.75,.95,1)})
    write_json(out/'area_diagnostics.json',audit)
    annual=annual.merge(areas[KEY+['land_km2']],on=KEY,validate='many_to_one').merge(components,on=UNIT_YEAR,how='left')
    annual.intersection_size=annual.intersection_size.fillna(0)
    rows,units=[],[]
    for numerator in ('ignition_full','intersection'):
        for denominator in ('geometric','land'):
            field='zone_area_km2' if denominator=='geometric' else 'land_km2'
            b=annual.copy()
            if numerator=='intersection':
                b.fire_size=b.intersection_size
            for metric,total in zip(DENSITIES,PHYSICAL,strict=True):
                b[metric]=b[total]/b[field]*1000
            result,q,d,t=scenario(b,events,original,targets,active_from_links=numerator=='intersection')
            if numerator=='ignition_full' and denominator=='geometric':
                assert result['recurrent']==323 and np.isclose(result['recurrent_mfad_share'],.8682725074200733)
            rows.append(dict(numerator=numerator,denominator=denominator,**result))
            units.append(q.assign(numerator=numerator,denominator=denominator))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    pd.concat(units,ignore_index=True).to_csv(out/'units.csv.gz',index=False)
    record_source(out,[FROZEN,FROZEN_T,FROZEN_U,HIST,BANDS,PERIM,*LAND.parent.glob('ne_10m_land.*'),
        *[CACHE/f'clips_{y}.parquet' for y in YEARS],*[events_path(y) for y in YEARS]],
        '0811 P76 area sensitivity with identical v20260408 links. Fraction weighted by original source mapped area; unchanged ignition events, pathways and activity eligibility. Original geometric or Natural Earth land support is denominator for all three densities.')
    write_json(out/'spatial_code.json',{'script':str(Path(__file__).relative_to(ROOT)),'sha256':digest(Path(__file__))})


def read_cells(y, early):
    canonical=GRID if y<=2022 else RECENT
    b=pd.read_parquet(canonical/'cell_year'/f'cells_{y}.parquet',columns=GRID_COLUMNS)
    if early:
        added=pd.read_parquet(CACHE/f'early_extra_cells_{y}.parquet')
        b=pd.concat([b,added],ignore_index=True)
    return b


def selected_history(history, cohort, mode, scale):
    base=history.loc[history['mode'].eq(mode)&history.scale_m.eq(scale)].merge(cohort,on=KEY,validate='many_to_one')
    h=base.groupby(KEY+['gx','gy'],as_index=False).agg(
        seasons=('year','nunique'),historical_area=('mapped_extent','sum'))
    assert len(h[KEY].drop_duplicates())==len(cohort)
    by_freq=h.sort_values(KEY+['seasons','historical_area','gx','gy'],ascending=[True,True,False,False,True,True])
    by_area=h.sort_values(KEY+['historical_area','seasons','gx','gy'],ascending=[True,True,False,False,True,True])
    h=h.merge(by_freq.assign(freq_rank=by_freq.groupby(KEY).cumcount()+1)[KEY+['gx','gy','freq_rank']],on=KEY+['gx','gy'])
    return h.merge(by_area.assign(area_rank=by_area.groupby(KEY).cumcount()+1)[KEY+['gx','gy','area_rank']],on=KEY+['gx','gy'])


def core_results():
    from core_supplement_1204 import digest
    out=OUT/'E12';out.mkdir(parents=True,exist_ok=True)
    q=pd.read_csv(HOLDOUT/'unit_year_eligibility.csv')
    complete=q.loc[q.year.isin([2023,2024])].groupby(KEY).eligible.agg(['all','size'])
    eligible=complete.loc[complete['all']&complete['size'].eq(2)].reset_index()[KEY]
    u=pd.read_csv(FROZEN_U,usecols=KEY+['recurrent_multi'])
    main_group=u.loc[u.recurrent_multi,KEY].merge(eligible,on=KEY)
    early_group=pd.read_csv(HIST,usecols=KEY+['R']).loc[lambda b:b.R.ge(5),KEY]
    assert len(early_group)==340 and len(main_group)==321
    windows=[('2003–2012 → 2013–2022',range(2003,2013),range(2013,2023),early_group,True),
        ('2003–2022 → 2023–2024',range(2003,2023),range(2023,2025),main_group,False)]
    summaries,all_units=[],[]
    for index,(name,period,validation,cohort,early) in enumerate(windows):
        hist=pd.concat([read_cells(y,early) for y in period],ignore_index=True)
        inputs=[]
        for mode,scale in [('full_source',5000),('full_source',2500),('full_source',10000),('strict_zone',5000)]:
            h=selected_history(hist,cohort,mode,scale)
            h.to_parquet(out/f'historical_ranks_{index}_{mode}_{scale}.parquet',index=False)
            inputs.append((mode,scale,h))
        del hist
        # History rankings are written before validation input is read.
        test=pd.concat([read_cells(y,early) for y in validation],ignore_index=True)
        for mode,scale,h in inputs:
            later=test.loc[test['mode'].eq(mode)&test.scale_m.eq(scale)].merge(cohort,on=KEY,validate='many_to_one')
            v=later.groupby(KEY+['gx','gy']).mapped_extent.sum().rename('later_area').reset_index()
            totals=v.groupby(KEY).later_area.sum()
            joined=h.merge(v,on=KEY+['gx','gy'],how='left',validate='one_to_one').fillna({'later_area':0})
            rng=np.random.default_rng(np.random.SeedSequence([RANDOM_SEED,index,scale,int(mode=='strict_zone')]))
            simulated=np.zeros((REPLICATES,len(BUDGETS)))
            unit_rows=[]
            for key,b in joined.groupby(KEY,sort=True):
                b=b.sort_values(['gx','gy'])
                w=b.later_area.to_numpy()
                total=totals.get(key,0.0); common=w.sum(); n=len(b)
                assert common<=total+1e-8
                budgets=np.ceil(np.array(BUDGETS)*n).astype(int)
                ordered=np.cumsum(w[rng.permuted(np.broadcast_to(np.arange(n),(REPLICATES,n)),axis=1)],axis=1)
                simulated+=ordered[:,budgets-1]
                for share,k in zip(BUDGETS,budgets,strict=True):
                    unit_rows.append((*key,share,n,k,total,total-common,
                        b.loc[b.freq_rank.le(k),'later_area'].sum(),b.loc[b.area_rank.le(k),'later_area'].sum(),common*k/n))
            units=pd.DataFrame(unit_rows,columns=KEY+['budget','history_cells','selected_cells','later_area','new_cell_area',
                'frequency_covered_area','area_covered_area','random_expected_area'])
            all_units.append(units.assign(window=name,mode=mode,scale_m=scale))
            for k,(budget,block) in enumerate(units.groupby('budget',sort=True)):
                city=block.groupby('city_id')[['later_area','new_cell_area','frequency_covered_area',
                    'area_covered_area','random_expected_area']].sum().to_numpy()
                city_draw=np.random.default_rng(np.random.SeedSequence([RANDOM_SEED,index]))
                draws=city[city_draw.integers(0,len(city),size=(REPLICATES,len(city)))].sum(axis=1)
                total,new,freq,area,rand=city.sum(axis=0)
                assert total>0 and (draws[:,0]>0).all()
                lo,hi=np.quantile((draws[:,2]-draws[:,3])/draws[:,0],[.025,.975])
                flo,fhi=np.quantile(draws[:,2]/draws[:,0],[.025,.975])
                alo,ahi=np.quantile(draws[:,3]/draws[:,0],[.025,.975])
                nlo,nhi=np.quantile(draws[:,1]/draws[:,0],[.025,.975])
                rlo,rhi=np.quantile(simulated[:,k]/total,[.025,.975])
                summaries.append(dict(window=name,scale_m=scale,mode=mode,budget=budget,cities=len(city),units=len(block),
                    units_with_later_area=int(block.later_area.gt(0).sum()),later_area=total,frequency=freq/total,
                    frequency_lo=flo,frequency_hi=fhi,area=area/total,area_lo=alo,area_hi=ahi,difference=(freq-area)/total,
                    difference_lo=lo,difference_hi=hi,random_expected=rand/total,random_empirical_lo=rlo,random_empirical_hi=rhi,
                    new_cell_share=new/total,new_cell_lo=nlo,new_cell_hi=nhi))
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'summary.csv',index=False)
    pd.concat(all_units,ignore_index=True).to_csv(out/'units.csv.gz',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.15),sharey=True,layout='constrained')
    for ax,(label,b) in zip(axes,summary.loc[summary.scale_m.eq(5000)&summary['mode'].eq('full_source')].groupby('window',sort=False)):
        x=b.budget*100
        ax.plot(x,b.frequency*100,'o-',color='#31786e',label='Historical fire seasons')
        ax.plot(x,b.area*100,'s-',color='#bf694b',label='Historical mapped extent')
        ax.plot(x,b.random_expected*100,'--',color='#555555',label='Random historical cells')
        ax.fill_between(x,b.random_empirical_lo*100,b.random_empirical_hi*100,color='#777777',alpha=.2)
        ax.axhline(100*(1-b.new_cell_share.iloc[0]),color='#777777',lw=.8,ls=':')
        ax.set(title=label,xlabel='Historical active cells selected (%)',ylim=(0,100),xticks=[10,20,30,50])
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Later mapped fire extent covered (%)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=7,loc='outside lower center',ncols=3,frameon=False)
    fig.canvas.draw()
    bounds=np.array([axes_i.get_position().bounds for axes_i in axes])
    delta=np.ptp(bounds[:,1:],axis=0)*np.array([fig.get_figheight(),fig.get_figwidth(),fig.get_figheight()])*72
    assert max(delta)<=1.5
    write_json(out/'panel_alignment.json',dict(inches=fig.get_size_inches().tolist(),
        axes_bounds_figure_fraction=bounds.tolist(),differences_y_width_height_pt=delta.tolist(),tolerance_pt=1.5))
    for ext in ['png','pdf']:
        fig.savefig(out/f'core_coverage.{ext}',dpi=300)
    plt.close(fig)
    recent_links=HOLDOUT/'unit_year_eligibility.csv'
    write_json(out/'spatial_code.json',{'script':str(Path(__file__).relative_to(ROOT)),'sha256':digest(Path(__file__))})
    record_source(out,[HIST,FROZEN_U,recent_links,*[GRID/'cell_year'/f'cells_{y}.parquet' for y in YEARS],
        *[RECENT/'cell_year'/f'cells_{y}.parquet' for y in (2023,2024)],
        *[CACHE/f'early_extra_cells_{y}.parquet' for y in YEARS]],
        'Ranks solely from historical positive cells. Ceil of budget times candidate cells, then select that count. Ties broken by other historical metric then increasing gx and gy. Pooled later extent with all later cells counted. 1999 common paired-city bootstrap resamples; 1999 equal-count random draws with fixed seed 20261205 and analytical expectation. Dotted line shows total coverage possible using only historically active cells.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stages',nargs='+',choices=['geometry','E04','E12'])
    args=parser.parse_args()
    if 'geometry' in args.stages:
        build()
    if 'E04' in args.stages:
        area_checks()
    if 'E12' in args.stages:
        core_results()
