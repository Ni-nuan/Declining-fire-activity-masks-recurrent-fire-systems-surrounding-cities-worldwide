"""Relative VIIRS persistence, reference-background adjustment and ablation."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from audit_fig1a_readiness import ROOT, digest
from core_supplement_1204 import BASE, FROZEN, FROZEN_U, FROZEN_T, HIST, KEY, write_json
from build_result2_joint_history import aggregate, bootstrap_draws, estimator, features
from core_supplement_information_1204 import FOLDS, VIIRS

OUT = BASE/'68_final_supplement_1204'
P0 = BASE/'67_core_supplement_1204'
VBASE = VIIRS.parent
GROUPS = [['year','region','zone','pathway'], ['year','region','zone'],
          ['year','zone','pathway'], ['year','zone']]
SEED = 20261205
DRAWS = 1999
ENDPOINTS = ['detections_high','active_days_high']
PERIODS = [(2003,2022),(2003,2012),(2013,2022)]


def metadata(out, rules, files, scripts):
    input_files=sorted(set([*files]))
    write_json(out/'provenance.json',dict(rules=rules,
        inputs={str(p.relative_to(ROOT)):digest(p) for p in input_files},
        scripts={str(p.relative_to(ROOT)):digest(p) for p in scripts},
        outputs={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='provenance.json'}))


def history():
    source=pd.read_csv(HIST).sort_values(KEY).reset_index(drop=True)
    assert len(source)==1048 and source.city_id.nunique()==524 and not source.duplicated(KEY).any()
    assert source.R.ge(5).sum()==340
    return source


def annual_viirs(units, out):
    contract_path=VBASE/'analysis_lock.json'
    lock=json.loads(contract_path.read_text(encoding='utf-8'))
    lock_hash=digest(contract_path)
    locked={row['month']:row['input_sha256'] for row in lock['month_files']}
    all_months=list(pd.period_range('2014-01','2024-12',freq='M').strftime('%Y%m'))
    assert set(locked)==set(all_months) and len(locked)==132
    rows,paths,coverage=[],[contract_path,VBASE/'verification.json'],[]
    for month in all_months:
        path=VBASE/'months'/f'{month}.parquet'
        receipt=path.with_suffix('.json')
        paths += [path,receipt]
        qa=json.loads(receipt.read_text(encoding='utf-8'))
        assert str(qa['month'])==month and qa['contract_sha256']==lock_hash and qa['input_sha256']==locked[month]
        assert qa['raw_rows']>0 and digest(path)==qa['output_sha256']
        v=pd.read_parquet(path,columns=['unit','YYYYMMDD',*ENDPOINTS])
        assert v.unit.between(0,len(units)-1).all() and (v.YYYYMMDD//100).eq(int(month)).all()
        assert not v.duplicated(['unit','YYYYMMDD']).any()
        assert int(v.detections_high.sum())==qa['retained_high']
        grouped=v.groupby('unit')[ENDPOINTS].sum()
        rows.append(grouped.assign(year=int(month[:4])))
        coverage.append(dict(month=month,source_rows=qa['raw_rows'],units_with_any_cached_daily_row=len(grouped),
            sparse_archive_zero_fill_eligible=True))
    pd.DataFrame(coverage).to_csv(out/'month_coverage.csv',index=False)
    annual=pd.concat(rows).reset_index().groupby(['unit','year'])[ENDPOINTS].sum()
    grid=pd.MultiIndex.from_product([units.index,range(2014,2025)],names=['unit','year'])
    annual=annual.reindex(grid,fill_value=0).reset_index().merge(units.reset_index(names='unit'),
        on='unit',validate='many_to_one')
    viirs=pd.read_csv(VIIRS).set_index(KEY)
    assert annual.groupby(KEY).year.nunique().eq(11).all()
    totals=annual.groupby(KEY)[ENDPOINTS].sum()
    np.testing.assert_array_equal(totals,viirs.loc[totals.index,ENDPOINTS])
    return annual,paths


def annual_reference(panel, metric):
    density=panel[metric]/panel.area_km2*1000
    refs=pd.Series(np.nan,index=panel.index,dtype=float)
    counts=pd.Series(0,index=panel.index,dtype=int)
    scopes=pd.Series('',index=panel.index,dtype=str)
    for groups in GROUPS:
        for _, b in panel.groupby(groups,sort=False):
            values=density.loc[b.index].to_numpy()
            active=values>0
            pool=np.sort(values[active])
            n=len(pool)
            for i,j in enumerate(b.index):
                if pd.notna(refs.at[j]) or n-int(active[i])<10:
                    continue
                nearest=pool
                if active[i]:
                    position=np.searchsorted(pool,values[i])
                    nearest=np.concatenate((pool[:position],pool[position+1:]))
                refs.at[j]=np.median(nearest)
                counts.at[j]=len(nearest)
                scopes.at[j]='_'.join(groups)
        if refs.notna().all():
            break
    return pd.DataFrame(dict(density=density,reference=refs,peers=counts,scope=scopes,
        above_reference=density.gt(refs).astype('boolean').where(refs.notna())))


def auc_comparison(units, metric):
    sample=units.loc[units.viirs_persistent.notna()].copy().reset_index(drop=True)
    folds=sample.city_fold.to_numpy()
    y=sample.viirs_persistent.to_numpy(int)
    predictions=np.full((len(sample),2),np.nan)
    for fold in np.unique(folds):
        held=folds==fold
        assert not set(sample.loc[held,'city_id']) & set(sample.loc[~held,'city_id'])
        assert np.unique(y[held]).size==np.unique(y[~held]).size==2
        for j in range(2):
            x=features(sample,bool(j),'logistic')
            fit=estimator('logistic').fit(x[~held],y[~held])
            predictions[held,j]=fit.predict_proba(x[held])[:,1]
    assert np.isfinite(predictions).all()
    result=aggregate(y,*predictions.T,folds)[0]
    if sample.groupby('city_id').size().eq(2).all() and sample.city_id.nunique()==524:
        _,b,unit_rows=bootstrap_draws(sample,sample)
        draws=unit_rows[b].reshape(len(b),-1)
    else:
        rng=np.random.default_rng(SEED)
        city_fold=sample[['city_id','city_fold']].drop_duplicates()
        choices=[g.city_id.to_numpy() for _,g in city_fold.groupby('city_fold')]
        rows={k:g.index.to_numpy() for k,g in sample.groupby('city_id')}
        draws=[np.concatenate([rows[k] for options in choices for k in rng.choice(options,len(options))]) for _ in range(DRAWS)]
    b=np.array([aggregate(y[b],*predictions[b].T,folds[b])[0,:3] for b in draws])
    ok=np.isfinite(b).all(axis=1)
    lo,hi=np.quantile(b[ok],[.025,.975],axis=0)
    groups=sample.groupby('early_recurrent').viirs_persistent.agg(['sum','size','mean'])
    summary=dict(metric=metric,units=len(sample),cities=sample.city_id.nunique(),persistent=int(y.sum()),
        persistent_share=y.mean(),early_units=int(groups.loc[True,'size']),early_positive=int(groups.loc[True,'sum']),
        early_share=float(groups.loc[True,'mean']),other_units=int(groups.loc[False,'size']),
        other_positive=int(groups.loc[False,'sum']),other_share=float(groups.loc[False,'mean']),
        M0=result[0],M1=result[1],delta=result[2],M0_lo=lo[0],M0_hi=hi[0],M1_lo=lo[1],M1_hi=hi[1],
        delta_lo=lo[2],delta_hi=hi[2],bootstrap_valid=int(ok.sum()),
        recurrence_vs_viirs_pct_spearman=spearmanr(sample.R,sample.viirs_exceed_years/11).statistic)
    sample=sample.assign(p0=predictions[:,0],p1=predictions[:,1],metric=metric)
    return summary,sample


def e18(out):
    old_strata=P0/'E09/stratum_membership.csv'
    h=history().drop(columns=['Y_annual','Y_fixed'])
    archived=pd.read_csv(VIIRS)
    areas=archived[KEY+['area_km2','pathway','region','early_recurrent']]
    comparison=h.merge(areas,on=KEY,validate='one_to_one')
    for c in ['pathway','region']:
        assert comparison[c+'_x'].eq(comparison[c+'_y']).all()
    assert comparison.R.ge(5).eq(comparison.early_recurrent).all()
    units=h.merge(areas.drop(columns=['pathway','region']),on=KEY).merge(pd.read_csv(FOLDS,usecols=KEY+['city_fold']),on=KEY)
    units=units.sort_values(KEY).reset_index(drop=True)
    annual,sources=annual_viirs(units,out)
    strata=pd.read_csv(old_strata,usecols=KEY+['A_group'])
    summaries,predictions,references,contrasts=[],[],[],[]
    for metric in ENDPOINTS:
        q=pd.concat([annual[['unit','year',*KEY,'pathway','region',metric]],annual_reference(annual,metric)],axis=1)
        q['metric']=metric
        c=q.groupby('unit').agg(valid_years=('reference','count'),viirs_exceed_years=('above_reference','sum'))
        c['viirs_exceed_years']=c.viirs_exceed_years.where(c.valid_years.eq(11))
        c['viirs_persistent']=c.viirs_exceed_years.ge(6).astype('boolean').where(c.valid_years.eq(11))
        summary,p=auc_comparison(units.join(c),metric)
        summaries.append(summary)
        references.append(q)
        predictions.append(p[KEY+['metric','city_fold','R','viirs_persistent','viirs_exceed_years','p0','p1']])
        sample=p.merge(strata,on=KEY)
        for stratum,b in sample.loc[sample.A_group.ge(3)].groupby('A_group'):
            rates=b.groupby('early_recurrent').viirs_persistent.agg(['size','mean'])
            contrasts.append(dict(metric=metric,stratum=stratum,early_n=rates.loc[True,'size'],other_n=rates.loc[False,'size'],
                early_share=rates.loc[True,'mean'],other_share=rates.loc[False,'mean'],
                difference=rates.loc[True,'mean']-rates.loc[False,'mean']))
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/'out_of_fold_predictions.csv.gz',index=False)
    q=pd.concat(references,ignore_index=True)
    q.to_csv(out/'annual_references.csv.gz',index=False)
    q.groupby(['metric','year','scope'],dropna=False).agg(units=('unit','size'),zero_density=('density',lambda x:x.eq(0).sum()),
        valid_reference=('reference','count')).reset_index().to_csv(out/'reference_coverage.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'stratum_prevalence.csv',index=False)
    return [*sources,HIST,FOLDS,VIIRS,old_strata,VBASE/'independent_verification.json']


def fit_bootstrap(sample, outcome, adjust, draws, ids):
    X=np.column_stack([np.ones(len(sample)),sample.early,np.log1p(sample.A)])
    if adjust:
        levels=pd.get_dummies(sample[['region','zone','pathway']],drop_first=True,dtype=float)
        X=np.column_stack([X,levels])
    Y=sample[outcome].to_numpy(float)
    k=X.shape[1]
    cid=np.searchsorted(ids,sample.city_id)
    xx=np.zeros((len(ids),k,k))
    xy=np.zeros((len(ids),k))
    np.add.at(xx,cid,X[:,:,None]*X[:,None,:])
    np.add.at(xy,cid,X*Y[:,None])
    bxx=(draws@xx.reshape(len(ids),-1)).reshape(-1,k,k)
    bxy=draws@xy
    inv=np.linalg.pinv(bxx,hermitian=True,rcond=1e-10)
    estimable=np.isclose(np.sum(inv[:,1,:]*bxx[:,:,1],axis=1),1,atol=1e-7)
    candidate=np.sum(inv[:,1,:]*bxy,axis=1)
    candidate[~estimable]=np.nan
    rank=np.linalg.matrix_rank(X)
    projection=np.linalg.pinv(X)@X
    assert np.isclose(projection[1,1],1,atol=1e-8), 'Recurrence contrast is not estimable'
    point=np.linalg.lstsq(X,Y,rcond=None)[0][1]
    return point,candidate,k,rank


def e19(out):
    prior=P0/'E09/overlap_adjusted_contrasts.csv'
    membership=P0/'E09/stratum_membership.csv'
    h=history()
    b=h.merge(pd.read_csv(membership,usecols=KEY+['A_group','early']),on=KEY,validate='one_to_one')
    b['later_recurrent']=b.Y_annual
    b['later_elevated_fraction']=b.later_annual_years/10
    assert b.early.eq(b.R.ge(5)).all()
    ids=np.sort(b.city_id.unique())
    rng=np.random.default_rng(SEED)
    draws=rng.integers(0,len(ids),size=(DRAWS,len(ids)))
    draws=np.stack([np.bincount(row,minlength=len(ids)) for row in draws])
    rows,support,registry=[],[],[]
    old=pd.read_csv(prior).set_index(['stratum','outcome'])
    # Use the exact E09 amount overlap first, then require overlap within the joint reference cell.
    for stratum,q in b.loc[b.A_group.ge(3)].groupby('A_group',sort=True):
        bounds=q.groupby('early').A.agg(['min','max'])
        lo,hi=bounds['min'].max(),bounds['max'].min()
        original=q.loc[q.A.between(lo,hi)].copy()
        included=[]
        for keys,block in original.groupby(['region','zone','pathway'],sort=True):
            g=block.groupby('early').A.agg(['size','min','max']).reindex([False,True])
            lo,hi=g['min'].max(),g['max'].min()
            common=g['size'].notna().all() and lo<=hi
            keep=block.loc[block.A.between(lo,hi)] if common else block.iloc[:0]
            if keep.early.nunique()<2:
                keep=keep.iloc[:0]
            included.append(keep)
            support.append(dict(stratum=stratum,region=keys[0],zone=keys[1],pathway=keys[2],input_n=len(block),
                early_n=int(block.early.sum()),other_n=int((~block.early).sum()),overlap_min=lo if common else np.nan,
                overlap_max=hi if common else np.nan,retained_n=len(keep),early_retained=int(keep.early.sum()),
                other_retained=int((~keep.early).sum())))
        common=pd.concat(included).copy()
        registry.append(original[KEY+['A_group','A','early','region','pathway']]
            .assign(background_overlap=original.index.isin(common.index)))
        for end in ['later_recurrent','later_elevated_fraction']:
            original_fit,_,_,_=fit_bootstrap(original,end,False,draws,ids)
            base=old.loc[(stratum,end)]
            assert len(original)==base.n_common
            np.testing.assert_allclose(original_fit,base.adjusted_difference,rtol=1e-10)
            p0,b0,k0,r0=fit_bootstrap(common,end,False,draws,ids)
            p1,b1,k1,r1=fit_bootstrap(common,end,True,draws,ids)
            valid=np.isfinite(b0)&np.isfinite(b1)
            low,high=np.quantile(np.column_stack([b0[valid],b1[valid],(b1-b0)[valid]]),[.025,.975],axis=0)
            rows.append(dict(stratum=stratum,outcome=end,E09_support=len(original),common_background_units=len(common),
                common_background_cities=common.city_id.nunique(),early_n=int(common.early.sum()),
                other_n=int((~common.early).sum()),E09_M0=original_fit,E09_M0_lo=base.ci_low,E09_M0_hi=base.ci_high,
                M0=p0,M0_lo=low[0],M0_hi=high[0],M1=p1,M1_lo=low[1],M1_hi=high[1],change=p1-p0,
                change_lo=low[2],change_hi=high[2],model0_parameters=k0,model1_parameters=k1,model0_rank=r0,model1_rank=r1,
                usable_joint_cells=sum(len(z)>0 for z in included),valid_bootstraps=int(valid.sum())))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(support).to_csv(out/'joint_support.csv',index=False)
    pd.concat(registry,ignore_index=True).to_csv(out/'support_membership.csv',index=False)
    return [prior,membership,HIST]


def ratio_viirs(ids,y,a,flags,weights):
    def totals(group):
        b=pd.DataFrame({'city_id':ids,'counts':y*group,'area':a*group})
        return b.groupby('city_id')[['counts','area']].sum().to_numpy()
    left,right=totals(flags),totals(~flags)
    def ratio(l,r):
        return (l[...,0]/l[...,1])/(r[...,0]/r[...,1])
    point=ratio(left.sum(axis=0),right.sum(axis=0))
    simulated=ratio(weights@left,weights@right)
    lo,hi=np.quantile(simulated,[.025,.975])
    return point,lo,hi


def e07(out):
    full=pd.read_csv(FROZEN,usecols=KEY+['year','mfad','multi_exceed','extent_flag','persistence_flag','activity_flag'])
    temporal=pd.read_csv(FROZEN_T,usecols=KEY+['year','multi_exceed','extent_flag','persistence_flag','activity_flag'])
    frozen_units=pd.read_csv(FROZEN_U,usecols=KEY+['recurrent_multi','cumulative_mfad']).set_index(KEY).sort_index()
    target=history().set_index(KEY).sort_index()
    viirs=pd.read_csv(VIIRS).set_index(KEY).sort_index()
    assert target.index.equals(viirs.index) and target.index.equals(frozen_units.index)
    ids=target.index.get_level_values('city_id').to_numpy()
    cities=np.unique(ids)
    weights=np.random.default_rng(20261126).multinomial(len(cities),np.full(len(cities),1/len(cities)),size=5000)
    rules={'primary':'multi_exceed','area_only':'extent_flag','duration_only':'persistence_flag','activity_only':'activity_flag'}
    columns=['discovery_recurrent','early_recurrent','later_recurrent']
    primary={}
    table,details=[],[]
    for name,flag in rules.items():
        counts=[]
        for i,(lo,hi) in enumerate(PERIODS):
            f=full if i==0 else temporal
            q=f.loc[f.year.between(lo,hi)].groupby(KEY)[flag].sum().reindex(target.index)
            assert q.notna().all()
            counts.append(q)
        data=pd.concat(counts,axis=1,keys=['discovery_years','early_years','later_years'])
        data[columns]=data.ge([10,5,5]).to_numpy()
        if name=='primary':
            primary=data[columns]
            np.testing.assert_array_equal(primary.discovery_recurrent,frozen_units.recurrent_multi)
            np.testing.assert_array_equal(primary.later_recurrent,target.Y_annual)
            np.testing.assert_array_equal(data.early_years,target.R)
        row=dict(method=name,units=len(data),fixed_auc=roc_auc_score(target.Y_annual,data.early_years),
            same_spec_auc=roc_auc_score(data.later_recurrent,data.early_years),
            shared_MFAD_share=frozen_units.loc[data.discovery_recurrent,'cumulative_mfad'].sum()/frozen_units.cumulative_mfad.sum())
        for prefix in columns:
            a,b=data[prefix],primary[prefix]
            row.update({prefix+'_n':int(a.sum()),prefix+'_share':a.mean(),
                prefix+'_Jaccard':(a&b).sum()/(a|b).sum(),prefix+'_primary_retained':(a&b).sum()/b.sum()})
        rr,lo,hi=ratio_viirs(ids,viirs.detections_high.to_numpy(),viirs.area_km2.to_numpy(),
            data.early_recurrent.to_numpy(),weights)
        row.update(viirs_density_ratio=rr,viirs_ratio_lo=lo,viirs_ratio_hi=hi)
        table.append(row)
        details.append(data.reset_index().assign(method=name))
    result=pd.DataFrame(table)
    baseline=pd.read_csv(VBASE/'density_ratios.csv').query('subset == "all" and period == "2014–2024" and metric == "detections_high"').iloc[0]
    np.testing.assert_allclose(result.iloc[0][['viirs_density_ratio','viirs_ratio_lo','viirs_ratio_hi']].to_numpy(float),
        baseline[['ratio','ci95_low','ci95_high']].to_numpy(float),rtol=1e-12)
    result.to_csv(out/'summary.csv',index=False)
    pd.concat(details,ignore_index=True).to_csv(out/'unit_ablations.csv.gz',index=False)
    return [FROZEN,FROZEN_T,FROZEN_U,HIST,VIIRS,VBASE/'density_ratios.csv']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment',nargs='+',choices=['E18','E19','E07-Lite'])
    args=parser.parse_args()
    tasks={'E18':(e18,'2014–2024 complete UTC monthly extracts, annual positive VIIRS peer medians, 6/11 strict exceedance, five frozen city folds and train-fold-only scaling; AUC weighted by same-fold case/control pairs.'),
        'E19':(e19,'Frozen E09 Q3–Q5 and E09 amount overlap; matched within joint region × zone × early landscape amount overlap, OLS conditional mean differences with paired whole-city bootstrap. E09 full-support M0 shown separately.'),
        'E07-Lite':(e07,'Existing references, remainder fixed. Single attribute or concordant annual flag; half-season recurrence, frozen early pathway for temporal labels. VIIRS pooled group densities and 5000 paired-city draws. MFAD is a common frozen evaluation quantity.')}
    from pathlib import Path
    with threadpool_limits(limits=2):
        for name in args.experiment:
            func,rules=tasks[name]
            dest=OUT/name
            dest.mkdir(parents=True,exist_ok=True)
            files=func(dest)
            metadata(dest,rules,files,[Path(__file__),Path(__file__).with_name('build_result2_joint_history.py'),
                Path(__file__).with_name('core_supplement_information_1204.py')])
            print(name,'complete',flush=True)
