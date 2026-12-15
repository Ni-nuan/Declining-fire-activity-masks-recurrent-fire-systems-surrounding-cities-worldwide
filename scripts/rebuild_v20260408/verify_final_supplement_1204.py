"""Independent calculations and immutable source checks for the final five experiments."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import statsmodels.formula.api as smf

from final_supplement_information_1204 import OUT, P0, BASE, ROOT, FROZEN, FROZEN_T, FROZEN_U, HIST, VIIRS, KEY
from audit_fig1a_readiness import digest
from core_supplement_1204 import write_json

ALL=['E18','E19','E13-Lite','E07-Lite','E14-Lite']
CORE=['E18','E19','E07-Lite']
MODEL=BASE/'08_result2_joint_history'
NULL=BASE/'28_result3_extended_spatial'
def take(exp, name='summary.csv'):
    return pd.read_csv(OUT/exp/name)


def score_folds(b, p):
    pairs, aucs=[],[]
    for _,f in b.groupby('city_fold'):
        n1=f.viirs_persistent.sum()
        pairs.append(n1*(len(f)-n1))
        aucs.append(roc_auc_score(f.viirs_persistent,f[p]))
    return np.average(aucs,weights=pairs)


def e18():
    yearly=take('E18','annual_references.csv.gz')
    s=take('E18').set_index('metric')
    preds=take('E18','out_of_fold_predictions.csv.gz')
    folds=pd.read_csv(MODEL/'fold_membership.csv',usecols=KEY+['city_fold'])
    assert len(yearly)==2*11*1048 and len(preds)==2*1048
    assert yearly.peers.ge(10).all() and yearly.reference.gt(0).all()
    stages=[['region','zone','pathway'],['region','zone'],['zone','pathway'],['zone']]
    checked=0
    for metric,b in yearly.groupby('metric'):
        for _,block in b.groupby('year'):
            for r in block.itertuples():
                for cols in stages:
                    ix=np.logical_and.reduce([block[c].eq(getattr(r,c)).to_numpy() for c in cols])
                    pool=block.loc[ix & block.unit.ne(r.unit) & block.density.gt(0),'density']
                    if len(pool)>=10:
                        np.testing.assert_allclose(r.reference,pool.median(),rtol=1e-11,atol=1e-12)
                        assert r.peers==len(pool) and r.scope=='year_'+'_'.join(cols)
                        assert bool(r.above_reference)==(r.density>r.reference)
                        checked+=1
                        break
                else:
                    raise AssertionError('No eligible VIIRS peers')
        p=preds.loc[preds.metric.eq(metric)].merge(folds,on=KEY,suffixes=('','_frozen'),validate='one_to_one')
        assert p.city_fold.eq(p.city_fold_frozen).all()
        valid=b.groupby(KEY).above_reference.sum().rename('exceed_count').reset_index()
        p=p.merge(valid,on=KEY,validate='one_to_one')
        assert p.viirs_persistent.eq(p.exceed_count.ge(6)).all()
        check=p.merge(pd.read_csv(HIST,usecols=KEY+['A','D','H','F']),on=KEY,validate='one_to_one')
        held=check.city_fold.eq(0).to_numpy()
        assert not set(check.loc[held,'city_id']) & set(check.loc[~held,'city_id'])
        for columns,field in [(['A','D','H','F'],'p0'),(['A','D','H','F','R'],'p1')]:
            x=check[columns].to_numpy(float)
            x[:,:3]=np.log1p(x[:,:3])
            if 'R' in columns:
                x[:,-1]/=10
            scale=x[~held].std(axis=0)
            scale[scale==0]=1
            x=(x-x[~held].mean(axis=0))/scale
            model=LogisticRegression(C=1,l1_ratio=0.0,solver='lbfgs',max_iter=2000,tol=1e-6)
            model.fit(x[~held],check.loc[~held,'viirs_persistent'])
            np.testing.assert_allclose(model.predict_proba(x[held])[:,1],check.loc[held,field],atol=1e-8)
        first,second=[score_folds(p,c) for c in ('p0','p1')]
        np.testing.assert_allclose([first,second,second-first,spearmanr(p.R,p.exceed_count).statistic],
            s.loc[metric,['M0','M1','delta','recurrence_vs_viirs_pct_spearman']].to_numpy(float),rtol=1e-11)
        city_map=pd.read_csv(MODEL/'bootstrap_city_map.csv').sort_values('slot')
        city_draws=np.load(MODEL/'bootstrap_city_indices.npz')['draws']
        positions=p.reset_index().groupby('city_id')['index'].apply(list).loc[city_map.city_id].tolist()
        indices=np.asarray(positions)[city_draws].reshape(len(city_draws),-1)
        # Independently replay the two confidence endpoints from all frozen city draws.
        y,fold,p0,p1=[p[c].to_numpy() for c in ('viirs_persistent','city_fold','p0','p1')]
        values=[]
        for j in range(5):
            # Restrict by resampled fold, then score each model with scipy average ranks.
            i=indices[:,fold[indices[0]]==j]
            assert (fold[i]==j).all()
            yi=y[i].astype(float)
            n=yi.sum(axis=1)
            denominator=n*(i.shape[1]-n)
            from scipy.stats import rankdata
            differences=(yi*(rankdata(p1[i],axis=1)-rankdata(p0[i],axis=1))).sum(axis=1)
            values.append((denominator,differences))
        delta=np.sum([x[1] for x in values],axis=0)/np.sum([x[0] for x in values],axis=0)
        np.testing.assert_allclose(np.quantile(delta,[.025,.975]),s.loc[metric,['delta_lo','delta_hi']].to_numpy(float),atol=1e-12)
    return dict(reference_rows=checked,auc_and_bootstrap_replayed=True,independent_train_fold_scaling_refits=4)


def e19():
    member=take('E19','support_membership.csv')
    old=pd.read_csv(HIST,usecols=KEY+['Y_annual','later_annual_years'])
    b=member.merge(old,on=KEY,validate='one_to_one')
    b['later_recurrent']=b.Y_annual
    b['later_elevated_fraction']=b.later_annual_years/10
    b['historical_log']=np.log1p(b.A)
    b['early_integer']=b.early.astype(int)
    for (s,region,zone,pathway),q in b.groupby(['A_group','region','zone','pathway']):
        kept=q.loc[q.background_overlap]
        if kept.empty:
            continue
        assert kept.early.nunique()==2
        bounds=q.groupby('early').A.agg(['min','max'])
        expected=q.A.between(bounds['min'].max(),bounds['max'].min())
        np.testing.assert_array_equal(expected,q.background_overlap)
    table=take('E19')
    for row in table.itertuples():
        all_q=b.loc[b.A_group.eq(row.stratum)]
        q=all_q.loc[all_q.background_overlap]
        assert len(q)==row.common_background_units and len(all_q)==row.E09_support
        form=f'{row.outcome} ~ early_integer + historical_log'
        p0=smf.ols(form,data=q).fit().params['early_integer']
        p1=smf.ols(form+' + C(region) + C(zone) + C(pathway)',data=q).fit().params['early_integer']
        old_m0=smf.ols(form,data=all_q).fit().params['early_integer']
        np.testing.assert_allclose([old_m0,p0,p1,p1-p0],[row.E09_M0,row.M0,row.M1,row.change],rtol=1e-10,atol=1e-12)
    return dict(same_support_models_verified=len(table),support_groups_checked=int(b.groupby(['A_group','region','zone','pathway']).ngroups))


def e07():
    hist=pd.read_csv(HIST).set_index(KEY).sort_index()
    anchor=pd.read_csv(FROZEN_U).set_index(KEY).sort_index()
    a=pd.read_csv(FROZEN).set_index(KEY)
    t=pd.read_csv(FROZEN_T).set_index(KEY)
    v=pd.read_csv(VIIRS).set_index(KEY).sort_index()
    flags={'primary':'multi_exceed','area_only':'extent_flag','duration_only':'persistence_flag','activity_only':'activity_flag'}
    values=take('E07-Lite').set_index('method')
    for spec,f in flags.items():
        flags_discovery=a.groupby(level=KEY)[f].sum().ge(10)
        early=t.loc[t.year.le(2012)].groupby(level=KEY)[f].sum()
        later=t.loc[t.year.ge(2013)].groupby(level=KEY)[f].sum().ge(5)
        early_binary=early.ge(5)
        density=v.groupby(early_binary).detections_high.sum()/v.groupby(early_binary).area_km2.sum()
        record=values.loc[spec]
        np.testing.assert_allclose([flags_discovery.sum(),early_binary.sum(),later.sum(),roc_auc_score(hist.Y_annual,early),
            roc_auc_score(later,early),density.loc[True]/density.loc[False],
            anchor.loc[flags_discovery,'cumulative_mfad'].sum()/anchor.cumulative_mfad.sum()],
            record[['discovery_recurrent_n','early_recurrent_n','later_recurrent_n','fixed_auc',
            'same_spec_auc','viirs_density_ratio','shared_MFAD_share']].to_numpy(float),rtol=1e-11)
    return dict(labels_and_aucs_verified=4,viirs_density_ratios_verified=4)


def frozen_and_null():
    w=pd.read_csv(FROZEN_U)
    assert w.recurrent_multi.sum()==323 and len(w)==1048 and w.city_id.nunique()==524
    mfad=w.loc[w.recurrent_multi,'cumulative_mfad'].sum()/w.cumulative_mfad.sum()
    np.testing.assert_allclose(mfad,.8682725074200733,rtol=1e-12)
    h=pd.read_csv(HIST)
    auc=roc_auc_score(h.Y_annual,h.R)
    np.testing.assert_allclose(auc,.9119003448996654,rtol=1e-12)
    p0=json.loads((P0/'verification.json').read_text(encoding='utf-8'))
    assert p0['status']=='PASS'
    path=NULL/'conditional_null_5km.csv'
    b=pd.read_csv(path)
    c=json.loads((NULL/'analysis_contract.json').read_text(encoding='utf-8'))
    v=json.loads((NULL/'independent_verification.json').read_text(encoding='utf-8'))
    assert v['full_null_summary_and_BH']=='PASS' and '999' in c['conditional_null']
    write_json(OUT/'method8_fixed_location_check.json',dict(source=str(path.relative_to(ROOT)),sha256=digest(path),
        units=len(b),informative=int(b.test_eligible.sum()),uninformative=int((~b.test_eligible).sum()),
        above_null_after_BH=int(b.higher_than_conditional_null_BH05.sum()),permutations=999,
        descriptive_mean_observed_informative=float(b.loc[b.test_eligible,'observed_share'].mean()),
        descriptive_mean_null_informative=float(b.loc[b.test_eligible,'null_mean'].mean()),
        definition=c['conditional_null'],new_analysis_executed=False))
    return dict(cities=524,units=1048,recurrent=323,MFAD_share=mfad,temporal_AUC=auc)


def verify_provenance(experiments):
    checks={}
    for e in experiments:
        p=OUT/e/'provenance.json'
        d=json.loads(p.read_text(encoding='utf-8'))
        if all(isinstance(d.get(k),dict) for k in ('inputs','scripts','outputs')):
            for name,h in {**d['inputs'],**d['scripts']}.items():
                assert digest(ROOT/name)==h,(e,name)
            for name,h in d['outputs'].items():
                assert digest(p.parent/name)==h,(e,name)
        if e=='E13-Lite':
            for name,h in {**d['sha256'],**d['code']}.items():
                assert digest(ROOT/name)==h,(e,name)
            qa=json.loads((p.parent/'verification.json').read_text(encoding='utf-8'))
            assert qa['status']=='PASS'
            for name,h in qa['output_sha256'].items():
                assert digest(p.parent/name)==h,(e,name)
        if e=='E14-Lite':
            for record in [*d['inputs'].values(), *d['code'], *d['outputs']]:
                assert digest(ROOT/record['path'])==record['sha256'],(e,record['path'])
        checks[e]=dict(path=str(p.relative_to(ROOT)),sha256=digest(p))
    return checks


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--information-only',action='store_true')
    args=parser.parse_args()
    experiments=CORE if args.information_only else ALL
    frozen=frozen_and_null()
    checks={e:check() for e,check in [('E18',e18),('E19',e19),('E07-Lite',e07)]}
    if not args.information_only:
        q=take('E13-Lite','city_coverage.csv')
        s=take('E13-Lite','coverage_summary.csv')
        for row in s.itertuples():
            b=q.loc[q.scheme.eq(row.scheme)&q.period.eq(row.period)]
            assert len(b)==166
            active=b.known_km2.gt(0)
            assert b.loc[~active,'delta_pp'].isna().all()
            diff=(100*(b.loc[active,'history_selected_km2']-b.loc[active,'geometry_selected_km2'])
                /b.loc[active,'known_km2'])
            np.testing.assert_allclose([diff.median(),100*(b.history_selected_km2.sum()-b.geometry_selected_km2.sum())/b.known_km2.sum()],
                [row.median_city_delta_pp,row.pooled_delta_pp],atol=1e-10)
            assert row.cities_with_known_area==int(active.sum())
        checks['E13-Lite']=dict(period_budget_summaries_recomputed=len(s),cities=166)
        e14=take('E14-Lite','common_support_estimates.csv')
        e14v=json.loads((OUT/'E14-Lite/verification.json').read_text(encoding='utf-8'))
        assert e14v['passed'] and len(e14)==24 and e14v['full_design_FE_checks']==18
        a=e14.loc[e14.specification.eq('A_original_scale')]
        b=e14.loc[e14.specification.eq('B_log1p_pair_year_FE')]
        np.testing.assert_allclose(a.percent,100*(a.city_mean_density/a.control_mean_density-1),atol=1e-9)
        np.testing.assert_allclose(b.percent,100*np.expm1(b.estimate),atol=1e-9)
        checks['E14-Lite']=dict(two_by_two_rows=len(e14),full_design_FE_checks=e14v['full_design_FE_checks'],
            published_values_replayed_0811_and_1204=True)
    provenance=verify_provenance(experiments)
    write_json(OUT/('information_verification.json' if args.information_only else 'verification.json'),
        dict(status='PASS',frozen=frozen,scientific_checks=checks,packages=provenance))
    print(f'PASS: {len(experiments)} packages and the existing Method 8 output')
