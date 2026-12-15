"""Additive 1204 supplementary checks. Run with the project's nx Python."""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from sklearn.metrics import roc_auc_score

from audit_fig1a_readiness import ROOT, CODE, GHSL, LAYER, digest
from build_fig1a_development import ARCHIVE, COLUMNS, aggregate_trends
from build_si_identification_sensitivity import (BASE, DEV, TEMP, KEY, UNIT_YEAR, DENSITIES,
    GROUP_COLUMNS, alternative_reference, verify_baseline)
from build_fig1c_development import legacy_module
from smoke_test_2003 import add_activity_keys, aggregate_panel, check_event_ids, load_cities_and_bands
from build_result2_matched_null import assignment, summarize, holm, SCHEMES, ZONES

OUT = BASE/'67_core_supplement_1204'
YEARS = range(2003, 2023)
EARLY = range(2003, 2013)
RADII = [30, 40, 50, 60, 75]
SPATIAL = OUT/'inputs'
METADATA = ['city_id','city_name','country','zone','region']
PHYSICAL = ['fire_size','cumulative_duration','activity_units_5km_7d']
FROZEN = DEV/'development_referenced_panel.csv.gz'
FROZEN_T = TEMP/'temporal_classified_panel.csv.gz'
FROZEN_U = DEV/'development_recurrence_units.csv'
HIST = BASE/'07_result2_history_baseline/unit_scores_outcomes.csv'


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')


def record_source(directory, inputs, rules):
    input_paths = sorted(set([*inputs]))
    write_json(directory/'provenance.json', dict(rules=rules,
        sources={str(p.relative_to(ROOT)):digest(p) for p in input_paths},
        code={str(p.relative_to(ROOT)):digest(p) for p in [
            Path(__file__), Path(__file__).with_name('build_si_identification_sensitivity.py'),
            Path(__file__).with_name('build_result2_matched_null.py'),
            Path(__file__).with_name('smoke_test_2003.py'),
            CODE/'code/02_core_identification/scripts/P33_multidimensional_fire_activity_validation.py']},
        outputs={p.name:digest(p) for p in sorted(directory.iterdir()) if p.is_file()
                 and p.name not in {'provenance.json','run.log'}}))


def events_path(y):
    return BASE/('01_smoke_2003' if y==2003 else '02_fig1a_development/years')/f'matched_events_{y}.parquet'


def frozen():
    annual = pd.read_csv(FROZEN,float_precision='round_trip')
    temporal = pd.read_csv(FROZEN_T,float_precision='round_trip')
    units = pd.read_csv(FROZEN_U,float_precision='round_trip')
    events = pd.concat([pd.read_parquet(events_path(y), columns=UNIT_YEAR+['size','landcover']) for y in YEARS],ignore_index=True)
    return annual, temporal, units, events


def with_pathways(panel, events, years):
    legacy = legacy_module()
    inputs = events.loc[events.year.isin(years), UNIT_YEAR+['size','landcover']].copy()
    inputs['event_pathway'] = inputs.landcover.map(legacy.pathway)
    pathways = legacy.period_pathways(inputs, panel[KEY].assign(pathway='Other'), list(years))
    return panel.drop(columns='pathway',errors='ignore').merge(pathways.rename(columns={'period_pathway':'pathway'}),
        on=KEY,validate='many_to_one')


def reference_panel(panel, method='active', active_from_links=False):
    legacy = legacy_module()
    panel = panel.reset_index(drop=True).copy()
    groups_list = GROUP_COLUMNS[:1] if method=='strict' else GROUP_COLUMNS
    flags, logs, valid = [], [], []
    for density in DENSITIES:
        ref = pd.Series(np.nan,index=panel.index)
        for groups in groups_list:
            if not ref.isna().any():
                break
            if method=='all' or active_from_links:
                candidate = pd.Series(np.nan,index=panel.index)
                for _, b in panel.groupby(groups,sort=False,dropna=False):
                    if active_from_links:
                        active=b.raw_event_count.gt(0).to_numpy()
                        values=b[density].to_numpy()
                        for i,index in enumerate(b.index):
                            use=active.copy()
                            use[i]=False
                            if use.sum()>=10:
                                candidate.at[index]=np.median(values[use])
                    elif len(b)>=11:
                        x=b[density].to_numpy()
                        order=np.argsort(x,kind='stable')
                        ranks=np.argsort(order,kind='stable')
                        lo,hi=(len(x)-2)//2,(len(x)-1)//2
                        ordered=x[order]
                        candidate.loc[b.index]=(ordered[lo+(ranks<=lo)] + ordered[hi+(ranks<=hi)])/2
            elif method in ('p60','geometric'):
                candidate = alternative_reference(panel,density,groups,method)
            else:
                candidate = legacy.loo_reference(panel,density,groups)[0]
            ref=ref.fillna(candidate)
        short=density.removesuffix('_density')
        obs=panel[density].to_numpy()
        r=ref.to_numpy()
        flag=obs>r
        dev=np.zeros(len(r))
        np.log(np.divide(obs,r,out=np.ones(len(r)),where=flag & (r>0)),out=dev)
        dev[flag & (r==0)]=np.nan
        panel[short+'_reference']=ref
        panel[short+'_flag']=flag
        flags.append(flag)
        logs.append(dev)
        valid.append(np.isfinite(r))
    panel['valid_reference']=np.all(valid,axis=0)
    panel['multi_exceed']=np.sum(flags,axis=0)>=2
    panel['mfad']=np.where(panel.multi_exceed,np.asarray(logs).mean(axis=0),0)
    panel.loc[~panel.valid_reference,'mfad']=np.nan
    return panel


def evaluate(discovery, temporal, original, targets):
    support_d=discovery.groupby(KEY).valid_reference.all().rename('discovery_supported')
    support_t=temporal.groupby(KEY).valid_reference.all().rename('temporal_supported')
    d=discovery.groupby(KEY).agg(pathway=('pathway','first'),years_multi=('multi_exceed','sum'),
        cumulative_mfad=('mfad',lambda v:v.sum(skipna=False)))
    d=d.join(support_d).join(support_t)
    for window,lo,hi in [('early',2003,2012),('later',2013,2022)]:
        d[window+'_years']=temporal.loc[temporal.year.between(lo,hi)].groupby(KEY).multi_exceed.sum()
        d[window+'_years']=d[window+'_years'].where(d.temporal_supported)
    d['years_multi']=d.years_multi.where(d.discovery_supported)
    d['recurrent']=d.years_multi.ge(10).astype('boolean').where(d.discovery_supported)
    d=d.join(original.set_index(KEY).recurrent_multi.rename('primary')).join(targets.set_index(KEY).Y_annual)
    valid=d.loc[d.discovery_supported]
    common=valid.loc[valid.primary.notna()]
    both=common.recurrent & common.primary.astype(bool)
    union=common.recurrent | common.primary.astype(bool)
    time=d.loc[d.temporal_supported]
    pair=time.loc[time.Y_annual.notna()]
    early=time.early_years.ge(5)
    late=time.later_years.ge(5)
    mfad=valid.cumulative_mfad.sum(skipna=False)
    rec_mfad=valid.loc[valid.recurrent,'cumulative_mfad'].sum(skipna=False)
    auc=lambda y,x: roc_auc_score(y.astype(int),x) if y.nunique()==2 else np.nan
    result=dict(cities=d.index.get_level_values('city_id').nunique(), units=len(d),
        valid_discovery=len(valid),valid_temporal=len(time),common_discovery=len(common),
        common_temporal=len(pair),recurrent=int(valid.recurrent.sum()),recurrent_share=valid.recurrent.mean(),
        recurrent_mfad_share=rec_mfad/mfad if mfad>0 else np.nan,
        jaccard=both.sum()/union.sum() if union.sum() else np.nan,
        retained=both.sum()/common.primary.sum() if common.primary.sum() else np.nan,
        auc_same=auc(late,time.early_years),auc_fixed=auc(pair.Y_annual,pair.early_years),
        early_recurrent=int(early.sum()),later_recurrent=int(late.sum()),
        later_prev_early=late[early].mean(),later_prev_other=late[~early].mean(),
        later_difference=late[early].mean()-late[~early].mean())
    for label,path in [('crop','Cropland-managed'),('open','Open vegetation')]:
        result[label+'_share_recurrent_mfad']=valid.loc[valid.recurrent & valid.pathway.eq(path),
            'cumulative_mfad'].sum(skipna=False)/rec_mfad if rec_mfad>0 else np.nan
    return result,d.reset_index()


def scenario(panel,events,original,targets,method='active',active_from_links=False):
    d=reference_panel(with_pathways(panel,events,YEARS),method,active_from_links)
    t=reference_panel(with_pathways(panel,events,EARLY),method,active_from_links)
    return (*evaluate(d,t,original,targets),d,t)


def ghsl_fields(layer, columns, **kwargs):
    fields={k.lstrip('\ufeff'):k for k in pyogrio.read_info(GHSL,layer=layer)['fields']}
    frame=pyogrio.read_dataframe(GHSL,layer=layer,columns=[fields[c] for c in columns],**kwargs)
    return frame.rename(columns={v:k for k,v in fields.items()})


def all_cities():
    columns=['ID_UC_G0','GC_UCN_MAI_2025','GC_CNT_GAD_2025','GC_POP_TOT_2025','GC_UCA_KM2_2025','GC_DEV_USR_2025']
    cities=ghsl_fields(LAYER,columns,where='"\ufeffGC_POP_TOT_2025" >= 500000')
    cities=cities.rename(columns=dict(zip(columns,['city_id','city_name','country','pop_2025','area_km2_2025','region'])))
    for c in ['city_name','country','region']:
        cities[c]=cities[c].str.replace('\ufeff','',regex=False)
    cities=cities.sort_values('pop_2025',ascending=False).reset_index(drop=True)
    cities.geometry=cities.geometry.buffer(0)
    cities['rank_pop']=np.arange(1,len(cities)+1)
    assert cities.crs=='ESRI:54009' and cities.geometry.is_valid.all()
    base=pd.read_csv(FROZEN,usecols=['city_id','region']).drop_duplicates()
    overlap=cities.merge(base,on='city_id',validate='one_to_one',suffixes=('','_main'))
    assert len(overlap)==524 and overlap.region.eq(overlap.region_main).all()
    assert cities.region.notna().all()
    return cities


def raw_ignitions(y):
    source=f'/vsizip/{ARCHIVE.as_posix()}/GFA_v20260408_ignitions_{y}.shp'
    events=pyogrio.read_dataframe(source,columns=COLUMNS,use_arrow=True,fid_as_index=True)
    assert events.crs=='EPSG:4326'
    for column in ['start_date','end_date']:
        events[column]=pd.to_datetime(events[column])
    assert events[['start_date','end_date']].notna().all().all() and events.end_date.ge(events.start_date).all()
    assert np.isfinite(events[['fire_ID','lat','lon','duration','size']]).all().all()
    assert events['size'].gt(0).all() and events.duration.gt(0).all()
    dup=events.fire_ID.duplicated(keep=False)
    if dup.any():
        full=pyogrio.read_dataframe(source,fids=events.index[dup].to_numpy())
        assert not full.drop_duplicates().fire_ID.duplicated().any()
    events,_=check_event_ids(events)
    return events.assign(year=y,fire_ID=events.fire_ID.astype('int64'),duration=events.duration.astype('int64'))


def match(events,bands):
    if bands.empty:
        return events.iloc[:0].assign(city_id=pd.Series(dtype=int),zone=pd.Series(dtype=str))
    j=gpd.sjoin(events,bands[['city_id','zone','geometry']],predicate='within')
    j=j.drop(columns='index_right').drop_duplicates(UNIT_YEAR+['fire_ID'])
    assert not j.duplicated(['city_id','year','fire_ID']).any()
    return add_activity_keys(j)


def build_spatial_panels():
    import importlib.util
    path=CODE/'scripts/main_distance_gradient_analysis.py'
    spec=importlib.util.spec_from_file_location('distance_geometry',path)
    geometry=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)
    cities=all_cities()
    main,canonical,_=load_cities_and_bands()
    major=cities.loc[cities.pop_2025.ge(1e6)]
    extra=cities.loc[cities.pop_2025.lt(1e6)]
    assert set(major.city_id)==set(main.city_id)
    meta=cities[['city_id','region']]
    geometry.BANDS=[('inner1',4800,10000),('inner2',10000,25000),('outer',25000,50000)]
    b=geometry.make_city_bands(extra)
    b['zone']=b.band.map({'inner1':ZONES[0],'inner2':ZONES[0],'outer':ZONES[1]})
    bands={'pop500k':b}
    for radius in RADII:
        if radius==50:
            continue
        geometry.BANDS=[('outer',25000,radius*1000)]
        bands[str(radius)]=geometry.make_city_bands(major).assign(zone=ZONES[1])
    zones={n:b.groupby(['city_id','city_name','country','zone'],as_index=False)
        .band_area_km2.sum().rename(columns={'band_area_km2':'zone_area_km2'}) for n,b in bands.items()}
    SPATIAL.mkdir(parents=True,exist_ok=True)
    for y in YEARS:
        path=SPATIAL/f'spatial_{y}.parquet'
        ep=SPATIAL/f'events_{y}.parquet'
        if path.exists() and ep.exists():
            continue
        raw=raw_ignitions(y)
        panels,event_parts=[],[]
        canonical_matches=pd.read_parquet(events_path(y),columns=UNIT_YEAR+['fire_ID','size','landcover'])
        rebuilt=match(raw,canonical)
        pd.testing.assert_frame_equal(rebuilt[UNIT_YEAR+['fire_ID','size']].sort_values(UNIT_YEAR+['fire_ID']).reset_index(drop=True),
            canonical_matches[UNIT_YEAR+['fire_ID','size']].sort_values(UNIT_YEAR+['fire_ID']).reset_index(drop=True),check_dtype=False)
        for n,b in bands.items():
            links=match(raw,b)
            a=aggregate_panel(links,zones[n],y).merge(meta,on='city_id',validate='many_to_one')
            panels.append(a.assign(scenario=n))
            event_parts.append(links[UNIT_YEAR+['size','landcover']].assign(scenario=n))
        pd.concat(event_parts,ignore_index=True).to_parquet(ep,index=False)
        pd.concat(panels,ignore_index=True).to_parquet(path,index=False)
        print(f'Expanded ignition matching: {y}',flush=True)


def null_results(d,units):
    index=pd.MultiIndex.from_product([np.sort(units.city_id.unique()),ZONES],names=KEY)
    ordered=units.set_index(KEY).loc[index].reset_index()
    q=d.set_index(['year']+KEY).reindex(pd.MultiIndex.from_product(
        [YEARS,index.levels[0],ZONES],names=['year']+KEY))
    assert not q[['multi_exceed','mfad']].isna().any().any()
    flag=q.multi_exceed.to_numpy().reshape(20,-1)
    mfad=q.mfad.to_numpy().reshape(20,-1)
    p=ordered.pivot(index=['city_id','region'],columns='zone',values='pathway').reset_index().sort_values('city_id').reset_index(drop=True)
    groups=[list(p.groupby(['region',*ZONES],sort=True).indices.values()),
        list(ordered.groupby(['region','zone','pathway'],sort=True).indices.values())]
    obs=summarize(flag,mfad)
    rows=[]
    for (label,seed),group in zip(SCHEMES,groups,strict=True):
        rng=np.random.default_rng(np.random.SeedSequence([20261018,seed]))
        values=np.array([summarize(np.take_along_axis(flag,m,axis=1),np.take_along_axis(mfad,m,axis=1))
            for m in (assignment(rng,group,seed==1,n_units=len(index)) for _ in range(9999))])
        for j,name in enumerate(['recurrent_units','recurrent_mfad_share']):
            x=values[:,j]
            tail=(x>=obs[j]).sum()
            rows.append(dict(scheme=label,metric=name,observed=obs[j],null_mean=x.mean(),null_median=np.median(x),
                null_q025=np.quantile(x,.025),null_q975=np.quantile(x,.975),upper_tail_count=tail,
                replicates=9999,p_upper=(1+tail)/10000))
    result=pd.DataFrame(rows)
    result['p_holm_four_tests']=holm(result.p_upper)
    return result


def annual_checks(request):
    annual, temporal, original, events=frozen()
    targets=pd.read_csv(HIST,usecols=KEY+['Y_annual'])
    base_d=reference_panel(annual)
    base_t=reference_panel(temporal)
    verify_baseline(base_d,annual)
    verify_baseline(base_t,temporal)
    main_result,_=evaluate(base_d,base_t,original,targets)
    assert main_result['recurrent']==323 and main_result['early_recurrent']==340
    frozen_inputs=[FROZEN,FROZEN_T,FROZEN_U,HIST]
    if 'E06' in request:
        out=OUT/'E06'
        out.mkdir(parents=True,exist_ok=True)
        old=ROOT/'outputs/manuscript_assets/supplementary/_review_20261203/identification_sensitivity'
        prior_names={'active':'Primary','p60':'Fire-active 60th percentile','geometric':'Fire-active geometric mean'}
        pri=pd.read_csv(old/'sensitivity_summary.csv').set_index('specification')
        units_prior=pd.read_csv(old/'unit_results.csv.gz')
        rows,records,annual_audit=[],[],[]
        for method in ('active','p60','geometric','all','strict'):
            if method in prior_names:
                name=prior_names[method]
                b=units_prior.loc[units_prior.specification.eq(name)].copy()
                assert len(b)==1048 and not b.duplicated(KEY).any()
                rec=b.recurrent_multi.to_numpy(bool); match=b.merge(original[KEY+['recurrent_multi']],on=KEY,suffixes=('','_primary'))
                row=pri.loc[name]
                assert rec.sum()==row.recurrent_units
                assert np.isclose(roc_auc_score(b.primary_later,b.early_years),row.fixed_outcome_auc)
                assert np.isclose(roc_auc_score(b.later_years.ge(5),b.early_years),row.scenario_outcome_auc)
                assert np.isclose((match.recurrent_multi & match.recurrent_multi_primary).sum()/
                    (match.recurrent_multi | match.recurrent_multi_primary).sum(),row.membership_jaccard)
                assert np.isclose(b.loc[b.recurrent_multi,'cumulative_mfad'].sum()/b.cumulative_mfad.sum(),row.recurrent_mfad_share)
                result=dict(cities=524,units=1048,valid_discovery=1048,valid_temporal=1048,common_discovery=1048,
                    common_temporal=1048,recurrent=row.recurrent_units,recurrent_share=row.recurrent_share,
                    recurrent_mfad_share=row.recurrent_mfad_share,jaccard=row.membership_jaccard,retained=row.primary_retained,
                    auc_same=row.scenario_outcome_auc,auc_fixed=row.fixed_outcome_auc)
                audit=dict(missing_ref_discovery_rows=0,missing_ref_temporal_rows=0,zero_refs_discovery=0,
                    zero_refs_temporal=0,mfad_undefined_discovery_rows=0,replayed_frozen_summary=True)
            else:
                d,t=reference_panel(annual,method),reference_panel(temporal,method)
                result,b=evaluate(d,t,original,targets)
                cols=[x.removesuffix('_density')+'_reference' for x in DENSITIES]
                audit=dict(missing_ref_discovery_rows=int((~d.valid_reference).sum()),
                    missing_ref_temporal_rows=int((~t.valid_reference).sum()),zero_refs_discovery=int(d[cols].eq(0).sum().sum()),
                    zero_refs_temporal=int(t[cols].eq(0).sum().sum()),
                    mfad_undefined_discovery_rows=int((d.valid_reference & d.mfad.isna()).sum()),
                    replayed_frozen_summary=False)
                for name,frame in [('discovery',d),('temporal',t)]:
                    annual_audit.append(frame[UNIT_YEAR+cols+['valid_reference','multi_exceed','mfad']].assign(method=method,analysis=name))
            rows.append(dict(method=method,**result,**audit))
            records.append(b.assign(method=method))
        pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
        pd.concat(records,ignore_index=True).to_csv(out/'units.csv.gz',index=False)
        pd.concat(annual_audit,ignore_index=True).to_csv(out/'annual_reference_audit.csv.gz',index=False)
        record_source(out,[*frozen_inputs,old/'sensitivity_summary.csv',old/'unit_results.csv.gz',old/'verification.json'],
            '1204 fire-active primary and two alternatives verified from existing results. All-peer zeros retained for strict > comparisons; positive/0 MFAD undefined, no epsilon. Strict matching uses fire-active first tier only, complete support across the applicable fixed seasons.')
    if 'E03' in request:
        out=OUT/'E03'; out.mkdir(parents=True,exist_ok=True)
        years=[2000,2005,2010,2015,2020,2025]
        cols=[f'GH_POP_TOT_{year}' for year in years]
        p=ghsl_fields('GHS_UCDB_THEME_GHSL_GLOBE_R2024A',['ID_UC_G0',*cols],read_geometry=False)
        p=p.rename(columns={'ID_UC_G0':'city_id'}).loc[lambda a:a.city_id.isin(annual.city_id)]
        assert len(p)==524 and p[cols].notna().all().all()
        p.to_csv(out/'historical_population.csv',index=False)
        rows,units=[],[]
        for year,col in zip(years,cols,strict=True):
            ids=p.loc[p[col].ge(1e6),'city_id']
            result,b,_,_=scenario(annual.loc[annual.city_id.isin(ids)],events.loc[events.city_id.isin(ids)],original,targets)
            rows.append(dict(eligibility_year=year,**result))
            units.append(b.assign(eligibility_year=year))
        pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
        pd.concat(units).to_csv(out/'units.csv.gz',index=False)
        record_source(out,[*frozen_inputs,GHSL,*[events_path(y) for y in YEARS]],
            'GHSL historical population at each observation epoch >=1 million; 2025 cohort and geometries fixed. AUC and later labels rebuilt within each cohort; early pathways fixed across evaluation.')
    if 'E02' in request:
        out=OUT/'E02'; out.mkdir(parents=True,exist_ok=True)
        cities,_,_=load_cities_and_bands()
        count_rows=[]
        units=[]
        for n in (1000000,2000000,5000000,500000):
            ids=cities.loc[cities.pop_2025.ge(n),'city_id']
            p=annual.loc[annual.city_id.isin(ids)]
            e=events.loc[events.city_id.isin(ids)]
            if n==500000:
                panel_files=[SPATIAL/f'spatial_{y}.parquet' for y in YEARS]
                event_files=[SPATIAL/f'events_{y}.parquet' for y in YEARS]
                if not all(x.exists() for x in [*panel_files,*event_files]):
                    count_rows.append(dict(population_minimum=n,status='PENDING_EXPANDED_EVENT_MATCHING'))
                    continue
                p=pd.concat([p,*[pd.read_parquet(x,filters=[('scenario','=','pop500k')]).drop(columns='scenario') for x in panel_files]],ignore_index=True)
                e=pd.concat([e,*[pd.read_parquet(x,filters=[('scenario','=','pop500k')]).drop(columns='scenario') for x in event_files]],ignore_index=True)
            result,b,_,_=scenario(p,e,original,targets)
            count_rows.append(dict(population_minimum=n,status='COMPUTED',**result))
            units.append(b.assign(population_minimum=n))
        summary=pd.DataFrame(count_rows).sort_values('population_minimum')
        assert summary.loc[summary.population_minimum.eq(1e6),'recurrent'].iloc[0]==323
        summary.to_csv(out/'summary.csv',index=False)
        pd.concat(units).to_csv(out/'units.csv.gz',index=False)
        inputs=[*frozen_inputs,GHSL,*[events_path(y) for y in YEARS]]
        if summary.status.eq('COMPUTED').all():
            inputs+=panel_files+event_files+[ARCHIVE]
        record_source(out,inputs,'GHSL 2025 thresholds and GHSL city regions at fixed bands. Added city links generated from v20260408, common cities use frozen v20260408 inputs.')
    if 'E01' in request:
        out=OUT/'E01'; out.mkdir(parents=True,exist_ok=True)
        panel_files=[SPATIAL/f'spatial_{y}.parquet' for y in YEARS]
        event_files=[SPATIAL/f'events_{y}.parquet' for y in YEARS]
        rows,units,ann,trends,null=[],[],[],[],[]
        frozen_null=BASE/'09_result2_null_propensity/N1_matched_randomization/null_summary.csv'
        for radius in RADII:
            if radius==50:
                result,b=evaluate(base_d,base_t,original,targets)
                p,d=annual,base_d
                n=pd.read_csv(frozen_null)
                original_trends=pd.read_csv(BASE/'02_fig1a_development/aggregate_fire_trends.csv')
            else:
                p=pd.concat([annual.loc[annual.zone.eq(ZONES[0])],*[pd.read_parquet(x,filters=[('scenario','=',str(radius))]).drop(columns='scenario') for x in panel_files]],ignore_index=True)
                e=pd.concat([events.loc[events.zone.eq(ZONES[0])],*[pd.read_parquet(x,filters=[('scenario','=',str(radius))]).drop(columns='scenario') for x in event_files]],ignore_index=True)
                result,b,d,_=scenario(p,e,original,targets)
                n=null_results(d,b.merge(d[KEY+['region']].drop_duplicates(),on=KEY,validate='one_to_one'))
            a,tt=aggregate_trends(p)
            if radius==50:
                np.testing.assert_allclose(tt.sen_slope,original_trends.sen_slope)
                np.testing.assert_allclose(tt.mk_p_value,original_trends.mk_p_value)
                assert n.iloc[0].observed==result['recurrent']
            rows.append(dict(outer_km=radius,**result))
            for collection,item in [(units,b),(ann,a),(trends,tt),(null,n)]:
                collection.append(item.assign(outer_km=radius))
            print(f'E01: {radius} km finished',flush=True)
        pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
        for name,rows in [('units.csv.gz',units),('annual_totals.csv',ann),('trends.csv',trends),('matched_randomization.csv',null)]:
            pd.concat(rows).to_csv(out/name,index=False)
        record_source(out,[*frozen_inputs,frozen_null,GHSL,ARCHIVE,*panel_files,*event_files],
            'Exact 50 km replay against frozen flags, slopes and matched-null observations. For other radii, fixed 4.8–25 km band with rescreened 25 km–radius events, recalculated pathways and annual references, both 1204 N1 schemes with 9999 permutations each and Holm adjustment within radius.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiments',nargs='+',choices=['build_spatial','E01','E02','E03','E06'])
    args=parser.parse_args()
    if 'build_spatial' in args.experiments:
        build_spatial_panels()
    if any(x.startswith('E') for x in args.experiments):
        annual_checks(args.experiments)
