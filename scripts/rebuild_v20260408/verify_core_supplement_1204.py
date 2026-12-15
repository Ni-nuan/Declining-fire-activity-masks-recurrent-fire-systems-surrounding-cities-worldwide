"""Verify delivered 1204 checks independently of the experiment drivers."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, roc_auc_score

from core_supplement_1204 import (ROOT, BASE, OUT, FROZEN, FROZEN_U, HIST, KEY, YEARS,
    events_path, digest, write_json)
from core_supplement_spatial_1204 import GRID, RECENT, HOLDOUT, CACHE, GRID_COLUMNS

EXPERIMENTS = ['E01','E02','E03','E04','E06','E09','E10','E12']
def load(e, name='summary.csv'):
    return pd.read_csv(OUT/e/name)


def temporal_closure():
    annual=pd.read_csv(FROZEN,usecols=KEY+['year','fire_size'])
    scores=pd.read_csv(HIST).set_index(KEY)
    discovery=pd.read_csv(FROZEN_U).set_index(KEY)
    early=scores.loc[scores.R.ge(5)].index
    q=pd.read_csv(HOLDOUT/'unit_year_eligibility.csv').query('year in [2023, 2024]')
    eligible=q.loc[q.eligible].groupby(KEY).year.nunique()
    recent=discovery.loc[discovery.recurrent_multi].index.intersection(eligible.loc[eligible.eq(2)].index)
    assert len(early)==340 and len(recent)==321
    windows=[]
    for i,(cohort,history,validation) in enumerate([(early,range(2003,2013),range(2013,2023)),
        (recent,range(2003,2023),range(2023,2025))]):
        stop=[]
        for use,ys in [('history',history),('validation',validation)]:
            cells=[]
            for y in ys:
                stage=GRID if y<=2022 else RECENT
                p=stage/'cell_year'/f'cells_{y}.parquet'
                b=pd.read_parquet(p,columns=GRID_COLUMNS)
                if i==0:
                    b=pd.concat([b,pd.read_parquet(CACHE/f'early_extra_cells_{y}.parquet')],ignore_index=True)
                b=b.loc[b['mode'].eq('full_source') & b.scale_m.eq(5000)].set_index(KEY)
                assert b.year.eq(y).all()
                b=b.loc[b.index.isin(cohort)].reset_index()
                expected=(annual.loc[annual.year.eq(y)] if y<=2022 else pd.read_csv(HOLDOUT/f'components_{y}.csv')).set_index(KEY)
                actual=b.groupby(KEY).mapped_extent.sum().reindex(cohort,fill_value=0)
                np.testing.assert_allclose(actual,expected.loc[cohort,'fire_size'],rtol=1e-8,atol=1e-8)
                cells.append(b)
            stop.append(pd.concat(cells,ignore_index=True))
        hist,test=stop
        rank_path=OUT/'E12'/f'historical_ranks_{i}_full_source_5000.parquet'
        ranking=pd.read_parquet(rank_path).set_index(KEY+['gx','gy']).sort_index()
        h=hist.groupby(KEY+['gx','gy']).agg(seasons=('year','nunique'),historical_area=('mapped_extent','sum'))
        pd.testing.assert_frame_equal(ranking[['seasons','historical_area']],h,rtol=1e-12)
        later=test.groupby(KEY+['gx','gy']).mapped_extent.sum()
        a=ranking.join(later).fillna({'mapped_extent':0})
        stat=load('E12').query('mode == "full_source" and scale_m == 5000')
        window=stat.window.drop_duplicates().iloc[i]
        stat=stat.loc[stat.window.eq(window)]
        for row in stat.itertuples():
            budget=np.ceil(a.groupby(KEY).freq_rank.transform('size')*row.budget)
            np.testing.assert_allclose([
                a.loc[a.freq_rank.le(budget),'mapped_extent'].sum()/later.sum(),
                a.loc[a.area_rank.le(budget),'mapped_extent'].sum()/later.sum(),
                later.loc[~later.index.isin(a.index)].sum()/later.sum()],
                [row.frequency,row.area,row.new_cell_share],rtol=1e-11)
        windows.append(dict(window=window,units=len(cohort),history=list(history),later=list(validation),
            recurrence_codes_before_validation=True,annual_extents_closed=True,validation_uses_all_cells=True))
    season_rows=[]
    for y in [*YEARS,2023,2024]:
        source=events_path(y) if y<=2022 else HOLDOUT/f'matched_events_{y}.parquet'
        b=pd.read_parquet(source,columns=['year','fire_ID','start_date','end_date'])
        assert b.year.eq(y).all()
        start=pd.to_datetime(b.start_date)
        end=pd.to_datetime(b.end_date)
        assert start.notna().all() and end.notna().all() and end.ge(start).all()
        season_rows.append(dict(fire_season_file=y,links=len(b),start_min=start.min(),
            start_max=start.max(),end_min=end.min(),end_max=end.max(),
            start_calendar_year_differs=int(start.dt.year.ne(y).sum()),
            spans_calendar_years=int(start.dt.year.ne(end.dt.year).sum())))
    pd.DataFrame(season_rows).to_csv(OUT/'fire_season_boundary_audit.csv',index=False)
    return windows


def main():
    checks=set()
    inputs={}
    for e in EXPERIMENTS:
        p=OUT/e/'provenance.json'
        d=json.loads(p.read_text(encoding='utf-8'))
        for name,h in {**d['sources'],**d['code']}.items():
            assert inputs.get(name,h)==h, name
            inputs[name]=h
        for name,h in d['outputs'].items():
            assert digest(p.parent/name)==h, (e,name)
    for name,h in inputs.items():
        assert digest(ROOT/name)==h, name
    checks.add('all experiment source, code and output fingerprints')
    expected=pd.read_csv(HIST)
    primary=roc_auc_score(expected.Y_annual,expected.R)
    for experiment,col,value in [('E01','outer_km',50),('E02','population_minimum',1000000),
        ('E03','eligibility_year',2025),('E04','numerator','ignition_full'),('E06','method','active')]:
        q=load(experiment)
        q=q.loc[q[col].eq(value)]
        if experiment=='E04':
            q=q.loc[q.denominator.eq('geometric')]
        assert len(q)==1 and q.recurrent.iloc[0]==323
        np.testing.assert_allclose([q.recurrent_mfad_share.iloc[0],q.auc_same.iloc[0]],
            [.8682725074200733,primary],rtol=1e-12)
    for experiment,col,expected_rows in [('E01','outer_km',5),('E02','population_minimum',4),('E03','eligibility_year',6),('E06','method',5)]:
        q=load(experiment)
        assert q[col].nunique()==expected_rows
    null=load('E01','matched_randomization.csv')
    assert len(null)==20 and null.replicates.eq(9999).all()
    np.testing.assert_allclose(null.p_upper,(null.upper_tail_count+1)/10000)
    q=load('E02')
    assert q.status.eq('COMPUTED').all()
    assert sorted(q.cities)==[87,254,524,1114]
    q=load('E06')
    strict=q.loc[q.method.eq('strict')].iloc[0]
    u=load('E06','units.csv.gz').query('method == "strict"')
    assert u.loc[~u.discovery_supported.astype(bool),'recurrent'].isna().all()
    assert u.loc[~u.temporal_supported.astype(bool),'early_years'].isna().all()
    assert strict.common_discovery==674 and strict.common_temporal==649 and strict.jaccard==1
    q=q.loc[q.method.eq('all')].iloc[0]
    assert q.zero_refs_discovery>0 and q.mfad_undefined_discovery_rows>0 and pd.isna(q.recurrent_mfad_share)
    checks.add('primary replay, test family completeness, strict support and all-peer zero behavior')
    q=load('E09','stratum_membership.csv')
    for c in ('A','D','H'):
        assert q[c+'_group'].isin(range(6)).all() and q[c+'_group'].eq(0).eq(q[c].eq(0)).all()
    pd.testing.assert_frame_equal(q,load('E10','stratum_membership.csv'))
    folds=pd.read_csv(BASE/'08_result2_joint_history/fold_membership.csv')
    p=load('E10','out_of_fold_predictions.csv.gz')
    assert len(p)==2*3*1048
    assert p.merge(folds,on=KEY,suffixes=('','_orig')).eval('city_fold==city_fold_orig').all()
    assert p.groupby('city_id').city_fold.nunique().eq(1).all()
    t=load('E10','out_of_fold_metrics.csv').set_index(['family','outcome','metric'])
    for (family,end),b in p.groupby(['family','outcome']):
        for field in ('M0','M1'):
            y=b.observed
            x=b[field]
            estimates=[spearmanr(x,y).statistic,mean_absolute_error(y,x),root_mean_squared_error(y,x)]
            for m,estimate in zip(('spearman','MAE','RMSE'),estimates,strict=True):
                np.testing.assert_allclose(t.loc[(family,end,m),field],estimate,rtol=1e-12)
    checks.add('strata identity, grouped out-of-fold membership and independent continuous metrics')
    windows=temporal_closure()
    checks.add('E12 independently reconciled area to ignition components for all study window-years and replayed 5 km ranking coverage')
    geom=[json.loads((CACHE/f'geometry_{y}.json').read_text(encoding='utf-8')) for y in YEARS]
    code=Path(__file__).with_name('core_supplement_spatial_1204.py')
    e4=OUT/'E04'
    write_json(e4/'spatial_code.json',{'script':str(code.relative_to(ROOT)),'sha256':digest(code)})
    extra=sum(g['new_required_geometry'] for g in geom)
    write_json(OUT/'verification.json',dict(status='PASS',experiments=EXPERIMENTS,checks=sorted(checks),
        source_hashes_verified=len(inputs),
        newly_matched_perimeter_events=extra,repaired_source_records=sum(g['repaired_records'] for g in geom),
        additional_duplicate_groups=sum(g['duplicate_groups'] for g in geom),
        different_geometry_duplicates=sum(d['distinct_wkbs']>1 for g in geom for d in g['duplicate_records']),
        spatial_windows=windows))
    print('PASS: eight experiment packages verified')


if __name__=='__main__':
    main()
