"""One-factor identification checks on the sealed v20260408 discovery caches."""

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
import shapely
from sklearn.metrics import roc_auc_score

from build_fig1c_development import legacy_module
from smoke_test_2003 import load_cities_and_bands


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'outputs/rebuild_v20260408'
OUT = ROOT/'outputs/manuscript_assets/supplementary/_review_20261203/identification_sensitivity'
DEV = BASE/'04_fig1c_development'
TEMP = DEV/'temporal_increment'
KEY = ['city_id','zone']
UNIT_YEAR = KEY+['year']
DENSITIES = ['extent_density','persistence_density','activity_density']
GROUP_COLUMNS = [['year','region','zone','pathway'], ['year','region','zone'],
                 ['year','zone','pathway'], ['year','zone']]
CONTRACT = {
    'discovery_fire_seasons':[2003,2022], 'early':[2003,2012], 'later':[2013,2022],
    'minimum_peers':10, 'annual_minimum_attributes':2, 'discovery_minimum_seasons':10,
    'comparisons':['Primary','Raw event count','10 km × 14 days','Median event duration',
                   'Fire-active 60th percentile','Fire-active geometric mean','Unique city among eligible links'],
    'validation_target':'Frozen primary later labels (same 1,048 units for all AUCs). Also report rule-specific AUC separately.',
    'membership':'Full-development recurrence; Jaccard and retained share relative to the 323 primary units.',
    'geometry':'Unique among cached 4.8–50 km city links; minimum original equal-area distance to the GHSL urban core polygon, then city ID.',
    'duration':'Median days per event in each unit-season, zero if no event, consistent with the historical sensitivity.',
    'p60':'Linearly interpolated 60th percentile over active peers after excluding the focal unit.',
    'geometric':'expm1(mean(log1p(peers))), matching the legacy sensitivity.',
    'inference':'Descriptive one-factor sensitivity. No significance threshold determines inclusion.',
}


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def load_inputs():
    primary = json.loads((DEV/'provenance.json').read_text(encoding='utf-8'))
    temporal = json.loads((TEMP/'provenance.json').read_text(encoding='utf-8'))
    holdout = json.loads((BASE/'20_result2_recent_holdout/analysis_contract.json').read_text(encoding='utf-8'))
    sources = {DEV/'development_recurrence_units.csv':primary['units_sha256'],
               TEMP/'temporal_classified_panel.csv.gz':temporal['outputs']['temporal_classified_panel.csv.gz'],
               DEV/'development_referenced_panel.csv.gz':holdout['inputs']['development_classification']['sha256']}
    frames=[]
    for year in range(2003,2023):
        stage = BASE/'01_smoke_2003' if year==2003 else BASE/'02_fig1a_development/years'
        path = stage/f'matched_events_{year}.parquet'
        sources[path] = primary['event_cache_sha256'][str(year)]
        events = pd.read_parquet(path,columns=UNIT_YEAR+['fire_ID','size','duration','lat','lon','landcover','cell_x_5km','cell_y_5km','week_bin_7d'])
        assert events.year.eq(year).all() and not events.duplicated(UNIT_YEAR+['fire_ID']).any()
        frames.append(events)
    for path,expected in sources.items():
        assert sha(path)==expected,path
    annual = pd.read_csv(DEV/'development_referenced_panel.csv.gz',float_precision='round_trip')
    early = pd.read_csv(TEMP/'temporal_classified_panel.csv.gz',float_precision='round_trip')
    units = pd.read_csv(DEV/'development_recurrence_units.csv',float_precision='round_trip')
    assert len(annual)==len(early)==20960 and len(units)==1048
    assert not annual.duplicated(UNIT_YEAR).any() and not early.duplicated(UNIT_YEAR).any()
    return annual,early,units,pd.concat(frames,ignore_index=True),sources


def alternative_reference(panel, metric, groups, method):
    answer = pd.Series(np.nan,index=panel.index,dtype=float)
    for _,block in panel.groupby(groups,sort=False,dropna=False):
        active = block.extent_density.to_numpy()>0
        values = block[metric].to_numpy()
        active_values = values[active]
        if len(active_values)<10:
            continue
        if method=='p60':
            base = np.quantile(active_values,.60)
            if len(active_values)>10:
                ordered = np.argsort(active_values,kind='stable')
                ranks = np.argsort(ordered,kind='stable')
                values_sorted = active_values[ordered]
                h = (len(active_values)-2)*.60
                low, high = int(np.floor(h)),int(np.ceil(h))
                lo = values_sorted[low+(ranks<=low)]
                hi = values_sorted[high+(ranks<=high)]
                without = lo+(h-low)*(hi-lo)
        else:
            logged = np.log1p(active_values)
            base = np.expm1(logged.mean())
            if len(active_values)>10:
                without = np.expm1((logged.sum()-logged)/(len(active_values)-1))
        answer.loc[block.index[~active]] = base
        if len(active_values)>10:
            answer.loc[block.index[active]] = without
    return answer


def classify(panel, legacy, method='median'):
    panel = panel.reset_index(drop=True).copy()
    scores=[]
    flags=[]
    for density in DENSITIES:
        ref=pd.Series(np.nan,index=panel.index,dtype=float)
        for groups in GROUP_COLUMNS:
            candidate = (legacy.loo_reference(panel,density,groups)[0] if method=='median' else
                         alternative_reference(panel,density,groups,method))
            ref=ref.fillna(candidate)
        assert ref.gt(0).all(),(density,method)
        column=density.removesuffix('_density')
        panel[column+'_reference']=ref
        obs=panel[density].to_numpy()
        ratio=obs/ref.to_numpy()
        hit=obs>ref.to_numpy()
        positive=np.zeros(len(panel))
        positive[hit]=np.log(ratio[hit])
        panel[column+'_flag']=hit
        flags.append(hit)
        scores.append(positive)
    panel['multi_exceed']=np.sum(flags,axis=0)>=2
    panel['mfad']=np.mean(scores,axis=0)*panel.multi_exceed
    return panel


def verify_baseline(new, original):
    keys=UNIT_YEAR
    a=new.set_index(keys).sort_index()
    b=original.set_index(keys).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_array_equal(a.multi_exceed,b.multi_exceed)
    for metric in DENSITIES:
        n=metric.removesuffix('_density')
        np.testing.assert_array_equal(a[n+'_flag'],b[n+'_flag'])
        np.testing.assert_allclose(a[n+'_reference'],b[n+'_reference'],rtol=5e-13,atol=1e-12)
    np.testing.assert_allclose(a.mfad,b.mfad,rtol=5e-13,atol=1e-12)


def group_events(events, coarse=False):
    parts = events.copy()
    keys = ['cell_x_5km','cell_y_5km','week_bin_7d']
    if coarse:
        parts[keys]=parts[keys]//2
    return (parts.drop_duplicates(UNIT_YEAR+keys).groupby(UNIT_YEAR).size().rename('count'))


def change_metric(panel, values, name, density):
    output=panel.merge(values.rename(name),left_on=UNIT_YEAR,right_index=True,how='left',validate='one_to_one')
    vals=output.pop(name).fillna(0)
    output[density]=vals/output.zone_area_km2*1000 if name!='median_days' else vals
    return output


def reduced_links(events):
    duplicated=events.duplicated(['year','fire_ID'],keep=False)
    multi=events.loc[duplicated].copy()
    assert multi.groupby(['year','fire_ID'])[['lat','lon']].nunique().le(1).all().all()
    cores,_,_=load_cities_and_bands()
    polygons = cores.set_index('city_id').geometry
    t=Transformer.from_crs('EPSG:4326',cores.crs,always_xy=True)
    x,y=t.transform(multi.lon.to_numpy(),multi.lat.to_numpy())
    multi['distance_m']=shapely.distance(shapely.points(x,y),polygons.loc[multi.city_id].to_numpy())
    assert np.isfinite(multi.distance_m).all()
    unique=multi.sort_values(['year','fire_ID','distance_m','city_id']).drop_duplicates(['year','fire_ID'])
    out=pd.concat([events.loc[~duplicated],unique.drop(columns='distance_m')],ignore_index=True)
    assert len(out)==len(events[['year','fire_ID']].drop_duplicates())
    return out,{'original_links':len(events),'unique_links':len(out),'removed_links':len(events)-len(out),'multiple_city_events':len(unique)}


def new_attribution(panel, events, legacy, early_only):
    result = panel.copy()
    keyed = events.groupby(UNIT_YEAR).agg(fire_size=('size','sum'),cumulative_duration=('duration','sum')).join(group_events(events))
    metrics = ['fire_size','cumulative_duration','count']
    for density,name in zip(DENSITIES,metrics,strict=True):
        result=change_metric(result,keyed[name],name+'_new',density)
    result['pathway']='Other'
    if early_only:
        events = events.loc[events.year.le(2012)].copy()
    pathways=legacy.period_pathways(events,result,list(range(2003,2013 if early_only else 2023)))
    return result.drop(columns='pathway').merge(pathways.rename(columns={'period_pathway':'pathway'}),on=KEY,validate='many_to_one')


def summarize(name, discovery, temporal, primary, baseline_targets, legacy):
    units=legacy.recurrence_units(discovery,10)
    temporal=temporal.assign(early=temporal.year.le(2012))
    history=temporal.groupby(KEY+['early']).multi_exceed.sum().unstack()
    history=history.rename(columns={True:'early_years',False:'later_years'})
    joined=units.merge(history,on=KEY,validate='one_to_one').merge(baseline_targets,on=KEY,validate='one_to_one')
    labels=joined.recurrent_multi.to_numpy(bool)
    original=joined.merge(primary,on=KEY,validate='one_to_one').primary.to_numpy(bool)
    jaccard=np.sum(labels&original)/np.sum(labels|original)
    share=joined.loc[labels,'cumulative_mfad'].sum()/joined.cumulative_mfad.sum()
    row=dict(specification=name,units=len(joined),recurrent_units=int(labels.sum()),recurrent_share=float(labels.mean()),
             membership_jaccard=float(jaccard),primary_retained=float(np.sum(labels&original)/np.sum(original)),
             recurrent_mfad_share=float(share),fixed_outcome_auc=roc_auc_score(joined.primary_later,joined.early_years),
             scenario_outcome_auc=roc_auc_score(joined.later_years.ge(5),joined.early_years),early_recurrent=int(joined.early_years.ge(5).sum()),
             later_recurrent=int(joined.later_years.ge(5).sum()))
    return row,joined.assign(specification=name)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'verification.json').exists(), 'Completed sensitivity run exists'
    (OUT/'analysis_contract.json').write_text(json.dumps(CONTRACT,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    annual,early,units,events,sources=load_inputs()
    legacy=legacy_module()
    baseline_d=classify(annual,legacy)
    baseline_t=classify(early,legacy)
    verify_baseline(baseline_d,annual); verify_baseline(baseline_t,early)
    reconstituted=legacy.recurrence_units(baseline_d,10).merge(units,on=KEY,validate='one_to_one',suffixes=('_new','_frozen'))
    assert len(reconstituted)==1048
    np.testing.assert_array_equal(reconstituted.recurrent_multi_new,reconstituted.recurrent_multi_frozen)
    np.testing.assert_allclose(reconstituted.cumulative_mfad_new,reconstituted.cumulative_mfad_frozen,rtol=1e-12,atol=1e-11)
    targets=(early.loc[early.year.ge(2013)].groupby(KEY).multi_exceed.sum().ge(5).rename('primary_later').reset_index())
    primary=units[KEY+['recurrent_multi']].rename(columns={'recurrent_multi':'primary'})
    summaries,records=[],[]

    def assemble(name, discovery, temporal):
        summary,replay=summarize(name,discovery,temporal,primary,targets,legacy)
        summaries.append(summary); records.append(replay)
        print(name,summary['recurrent_units'],round(summary['fixed_outcome_auc'],4),flush=True)

    assemble('Primary',baseline_d,baseline_t)
    assert summaries[0]['recurrent_units']==323 and summaries[0]['early_recurrent']==340
    evt=events.groupby(UNIT_YEAR).duration
    for name,values,column,metric in [('Raw event count',evt.size(),'raw_count','activity_density'),
                                      ('10 km × 14 days',group_events(events,coarse=True),'coarse_count','activity_density'),
                                      ('Median event duration',evt.median(),'median_days','persistence_density')]:
        assemble(name,classify(change_metric(annual,values,column,metric),legacy),classify(change_metric(early,values,column,metric),legacy))
    for name,method in [('Fire-active 60th percentile','p60'),('Fire-active geometric mean','geometric')]:
        assemble(name,classify(annual,legacy,method),classify(early,legacy,method))
    exclusive,nearest_qa=reduced_links(events)
    exclusive['event_pathway']=exclusive.landcover.map(legacy.pathway)
    assemble('Unique city among eligible links',classify(new_attribution(annual,exclusive,legacy,False),legacy),
             classify(new_attribution(early,exclusive,legacy,True),legacy))
    pd.DataFrame(summaries).to_csv(OUT/'sensitivity_summary.csv',index=False)
    pd.concat(records,ignore_index=True).to_csv(OUT/'unit_results.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    assert all(sha(path)==expected for path,expected in sources.items())
    verification={'status':'PASS','source_sha256':{str(p.relative_to(ROOT)):h for p,h in sources.items()},
                  'nearest_city':nearest_qa,'baseline_every_flag_matched':True,'baseline_mfad_and_reference_atol':1e-12,
                  'output_sha256':{name:sha(OUT/name) for name in ['sensitivity_summary.csv','unit_results.csv.gz','analysis_contract.json']}}
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
