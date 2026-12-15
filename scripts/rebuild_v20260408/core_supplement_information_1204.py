"""Stratified historical comparison and VIIRS out-of-city prediction."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from core_supplement_1204 import BASE, OUT, KEY, HIST, FROZEN, ROOT, digest, record_source, write_json
from build_result2_joint_history import features, SEED

VIIRS = BASE/'66_result2_viirs_cross_sensor/unit_outcomes_2014_2024.csv'
FOLDS = BASE/'08_result2_joint_history/fold_membership.csv'
REPLICATES = 1999
SEED_CI = 20261205
INITIAL = ['A','D','H']
MAIN_OUTCOMES = ['later_recurrent','later_elevated_fraction','later_extent_density',
    'later_persistence_density','later_activity_density','later_mapped_extent','later_event_days','later_activity_units']
VIIRS_OUTCOMES = ['detection_density','fire_day_density','frp_density']
COLORS = ['#287a73','#b7664c']


def inputs():
    df=pd.read_csv(HIST)
    assert len(df)==1048 and df.city_id.nunique()==524 and not df.duplicated(KEY).any()
    df['early']=df.R.ge(5)
    assert df.early.sum()==340
    geo=pd.read_csv(FROZEN,usecols=KEY+['zone_area_km2']).drop_duplicates()
    df=df.merge(geo,on=KEY,validate='one_to_one')
    df['later_recurrent']=df.Y_annual.astype(float)
    df['later_elevated_fraction']=df.later_annual_years/10
    for metric,end in zip(MAIN_OUTCOMES[2:5],MAIN_OUTCOMES[5:],strict=True):
        df[end]=df[metric]*df.zone_area_km2/1000
    return df.sort_values(KEY).reset_index(drop=True)


def strata(df):
    b=df.copy()
    contracts=[]
    for amount in INITIAL:
        pos=b[amount].gt(0)
        cut=np.quantile(b.loc[pos,amount],[.2,.4,.6,.8])
        assert len(np.unique(cut))==4
        b[amount+'_group']=0
        b.loc[pos,amount+'_group']=np.searchsorted(cut,b.loc[pos,amount],side='left')+1
        assert b.loc[~pos,amount+'_group'].eq(0).all()
        for j in range(6):
            lo=[0,0,*cut][j]
            hi=[0,*cut,np.inf][j]
            g=b.loc[b[amount+'_group'].eq(j)]
            contracts.append(dict(history=amount,stratum=j,lower_exclusive=lo,upper_inclusive=hi,
                units=len(g),early_units=int(g.early.sum()),other_units=int((~g.early).sum())))
    return b,pd.DataFrame(contracts)


def stratified(df,endpoints,continuous=False):
    ids=np.sort(df.city_id.unique())
    rng=np.random.default_rng(SEED_CI)
    draws=rng.integers(0,len(ids),size=(REPLICATES,len(ids)))
    weights=np.stack([np.bincount(row,minlength=len(ids)) for row in draws])
    rows,coefs=[],[]
    for history in INITIAL:
        for stratum,b in df.groupby(history+'_group',sort=True):
            early,other=b.loc[b.early],b.loc[~b.early]
            mixed=bool(len(early) and len(other))
            lo=max(early[history].min(),other[history].min()) if mixed else np.nan
            hi=min(early[history].max(),other[history].max()) if mixed else np.nan
            common=mixed and lo<=hi
            n_common=int(b[history].between(lo,hi).sum()) if common else 0
            denom=np.sqrt((early[history].var(ddof=0)+other[history].var(ddof=0))/2)
            imbalance=(early[history].mean()-other[history].mean())/denom if denom>0 else np.nan
            for end in endpoints:
                agg=[]
                for group in (early,other):
                    table=group.groupby('city_id')[end].agg(['sum','count']).reindex(ids,fill_value=0).to_numpy()
                    agg.append(weights@table)
                good=np.logical_and(agg[0][:,1]>0,agg[1][:,1]>0)
                difference=agg[0][good,0]/agg[0][good,1]-agg[1][good,0]/agg[1][good,1]
                low,high=np.quantile(difference,[.025,.975]) if good.any() else [np.nan,np.nan]
                rows.append(dict(history=history,stratum=stratum,outcome=end,units=len(b),cities=b.city_id.nunique(),
                    early_units=len(early),other_units=len(other),early_mean_history=early[history].mean(),
                    other_mean_history=other[history].mean(),early_median_history=early[history].median(),
                    other_median_history=other[history].median(),history_sd_difference=imbalance,
                    common_min_history=lo if common else np.nan,common_max_history=hi if common else np.nan,
                    common_units=n_common,mean_early=early[end].mean(),mean_other=other[end].mean(),
                    difference=early[end].mean()-other[end].mean(),ci_low=low,ci_high=high,valid_bootstraps=int(good.sum())))
                # Companion conditional mean difference. Both groups retained, bootstrap uses the same city weights.
                if continuous and history=='A' and common and n_common>2 and end in MAIN_OUTCOMES[:2]:
                    use=b.loc[b[history].between(lo,hi)]
                    cid=np.searchsorted(ids,use.city_id)
                    X=np.column_stack([np.ones(len(use)),use.early,np.log1p(use[history])])
                    y=use[end].to_numpy()
                    xtx=np.zeros((len(ids),3,3));xty=np.zeros((len(ids),3))
                    np.add.at(xtx,cid,X[:,:,None]*X[:,None,:])
                    np.add.at(xty,cid,X*y[:,None])
                    bx=(weights@xtx.reshape(len(ids),9)).reshape(-1,3,3)
                    by=weights@xty
                    valid=np.linalg.matrix_rank(bx)==3
                    c=np.linalg.lstsq(X,y,rcond=None)[0][1]
                    bt=np.linalg.solve(bx[valid],by[valid,:,None])[:,1,0]
                    ci=np.quantile(bt,[.025,.975])
                    coefs.append(dict(history=history,stratum=stratum,outcome=end,n_common=len(use),
                        adjusted_difference=c,ci_low=ci[0],ci_high=ci[1],valid_bootstraps=int(valid.sum())))
    return pd.DataFrame(rows),pd.DataFrame(coefs)


def effect_plot(table,end,label,output,percentage=False):
    q=table.loc[table.outcome.eq(end)&table.history.eq('A')].copy()
    scaler=100 if percentage else 1
    fig,ax=plt.subplots(figsize=(5.5,3.05),layout='constrained')
    ax.axvline(0,color='.55',lw=.9)
    for row in q.itertuples():
        if not np.isfinite(row.difference):
            continue
        if row.early_units>1:
            ax.plot([row.ci_low*scaler,row.ci_high*scaler],[row.stratum]*2,color=COLORS[0],lw=1.3)
        ax.scatter(row.difference*scaler,row.stratum,facecolors='white' if row.early_units==1 else COLORS[0],
            edgecolors=COLORS[0],s=23,zorder=3)
    labels=[f'{"Zero" if r.stratum==0 else f"Q{r.stratum}"}  ({r.early_units} / {r.other_units})' for r in q.itertuples()]
    ax.set(yticks=q.stratum,yticklabels=labels,
        xlabel=label,ylabel='Historical extent quintile\n(early recurrent / other)',ylim=(-.35,5.35))
    ax.spines[['top','right']].set_visible(False)
    for ext in ('png','pdf'):
        fig.savefig(output.with_suffix('.'+ext),dpi=300)
    plt.close(fig)


def regression(name):
    if name=='logistic_regression_continuous_counterpart':
        return make_pipeline(StandardScaler(),Ridge(alpha=1.0,solver='svd'))
    return HistGradientBoostingRegressor(loss='squared_error',learning_rate=.05,max_iter=100,
        max_leaf_nodes=7,max_depth=3,min_samples_leaf=20,l2_regularization=1.0,
        max_bins=255,max_features=1.0,early_stopping=False,random_state=SEED)


def metric(y,p):
    err=y-p
    return np.array([spearmanr(y,p).statistic,np.mean(np.abs(err)),np.sqrt(np.mean(err**2))])


def predict(df):
    families=['logistic_regression_continuous_counterpart','shallow_hgb_continuous']
    all_oof,all_folds=[],[]
    for family in families:
        x0=features(df,False,'logistic' if family==families[0] else 'shallow_hgb')
        x1=features(df,True,'logistic' if family==families[0] else 'shallow_hgb')
        for endpoint in VIIRS_OUTCOMES:
            y=df[endpoint].to_numpy()
            pred=np.full((len(df),2),np.nan)
            for fold in sorted(df.city_fold.unique()):
                test=df.city_fold.eq(fold).to_numpy()
                assert not set(df.loc[test,'city_id']) & set(df.loc[~test,'city_id'])
                for j,x in enumerate((x0,x1)):
                    fit=regression(family).fit(x[~test],np.log1p(y[~test]))
                    pred[test,j]=np.expm1(fit.predict(x[test])).clip(0)
                values=[metric(y[test],pred[test,j]) for j in (0,1)]
                for i,m in enumerate(['spearman','MAE','RMSE']):
                    all_folds.append(dict(family=family,outcome=endpoint,fold=fold,metric=m,M0=values[0][i],M1=values[1][i]))
            assert np.isfinite(pred).all()
            all_oof.append(df[KEY+['city_fold']].assign(family=family,outcome=endpoint,observed=y,M0=pred[:,0],M1=pred[:,1]))
    return pd.concat(all_oof,ignore_index=True),pd.DataFrame(all_folds)


def model_metrics(rows):
    rng=np.random.default_rng(SEED_CI)
    cities=np.sort(rows.city_id.unique())
    draws=rng.integers(0,len(cities),size=(REPLICATES,len(cities)))
    out=[]
    for (model,end),b in rows.groupby(['family','outcome'],sort=False):
        b=b.sort_values(KEY)
        assert b.groupby('city_id').size().eq(2).all()
        indexes=(2*draws[:,:,None]+np.arange(2)).reshape(REPLICATES,-1)
        y,p0,p1=b[['observed','M0','M1']].to_numpy().T
        first,second=metric(y,p0),metric(y,p1)
        estimates=np.array([metric(y[i],p1[i])-metric(y[i],p0[i]) for i in indexes])
        for i,name in enumerate(['spearman','MAE','RMSE']):
            low,high=np.quantile(estimates[:,i],[.025,.975])
            out.append(dict(family=model,outcome=end,metric=name,M0=first[i],M1=second[i],
                change=second[i]-first[i],ci_low=low,ci_high=high,bootstrap=REPLICATES))
    return pd.DataFrame(out)


def run(stages):
    base,cut=strata(inputs())
    for name in stages:
        dest=OUT/name
        dest.mkdir(parents=True,exist_ok=True)
        cut.to_csv(dest/'strata.csv',index=False)
        base[KEY+INITIAL+['early',*[c+'_group' for c in INITIAL]]].to_csv(dest/'stratum_membership.csv',index=False)
        common_sources=[HIST,FROZEN]
        if name=='E09':
            table,diag=stratified(base,MAIN_OUTCOMES,continuous=True)
            table.to_csv(dest/'stratum_contrasts.csv',index=False)
            diag.to_csv(dest/'overlap_adjusted_contrasts.csv',index=False)
            effect_plot(table,'later_recurrent','Later recurrence difference (percentage points)',dest/'stratified_recurrence',True)
            rules='2003–2012 history and frozen early pathways; 2013–2022 contemporaneous later labels. Quintiles among positive densities; boundary ties intact; zero separate. Difference early recurring minus other. Paired-city percentile intervals. Companion amount-adjusted overlap-only linear diagnostic for the two recurrence outcomes.'
        else:
            viirs=pd.read_csv(VIIRS)
            d=base.merge(viirs[KEY+['area_km2','detections_high','active_days_high','frp_high_mw','early_recurrent']],
                on=KEY,validate='one_to_one')
            assert len(d)==1048 and d.early.eq(d.early_recurrent).all()
            np.testing.assert_allclose(d.area_km2,d.zone_area_km2,rtol=1e-10)
            for source,end in zip(['detections_high','active_days_high','frp_high_mw'],VIIRS_OUTCOMES,strict=True):
                d[end]=d[source]/d.area_km2*1000
            table,_=stratified(d,VIIRS_OUTCOMES)
            table.to_csv(dest/'stratum_contrasts.csv',index=False)
            d=d.merge(pd.read_csv(FOLDS,usecols=KEY+['city_fold']),on=KEY,validate='one_to_one')
            assert len(d)==1048 and d.groupby('city_id').city_fold.nunique().eq(1).all()
            predictions,fold=predict(d)
            predictions.to_csv(dest/'out_of_fold_predictions.csv.gz',index=False)
            fold.to_csv(dest/'fold_metrics.csv',index=False)
            summary=model_metrics(predictions)
            summary.to_csv(dest/'out_of_fold_metrics.csv',index=False)
            effect_plot(table,'detection_density','Detection density difference (per 1,000 km²)',dest/'stratified_viirs')
            q=summary.loc[summary.outcome.eq('detection_density')&summary.metric.eq('spearman')]
            fig,ax=plt.subplots(figsize=(4.6,2.1),layout='constrained')
            for i,r in enumerate(q.itertuples()):
                ax.plot([r.ci_low,r.ci_high],[i,i],c=COLORS[i]); ax.scatter(r.change,i,c=COLORS[i],s=24)
            ax.axvline(0,color='.5',lw=.8)
            ax.set(yticks=[0,1],yticklabels=['Ridge regression','Shallow boosted trees'],
                xlabel='Change in held-out Spearman correlation',ylim=(-.25,1.25))
            ax.spines[['top','right']].set_visible(False)
            for ext in ['png','pdf']:
                fig.savefig(dest/f'viirs_increment.{ext}',dpi=300)
            plt.close(fig)
            common_sources.extend([VIIRS,FOLDS,VIIRS.parent/'verification.json'])
            rules='Frozen 2014–2024 UTC VIIRS outcomes, per 1000 km², pooled across the period. Frozen five city-grouped folds and Stage 08 feature sets. Continuous analogues: ridge alpha 1 on standardized history features and HGB with original depth, leaf, learning rate, shrinkage and iteration settings. Fit log1p outcome within each training fold, inverse transform and constrain to physically nonnegative; all metrics evaluated in original units. 1999 paired-city resamples of fixed out-of-fold predictions, no model refit. Positive Spearman difference and negative errors favor M1.'
        write_json(dest/'information_code.json',{'script':str(Path(__file__).relative_to(ROOT)),
            'sha256':digest(Path(__file__)),'inference_seed':SEED_CI,'bootstrap_replicates':REPLICATES})
        record_source(dest,common_sources,rules)
        print(f'{name} completed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiments',choices=['E09','E10'],nargs='+')
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.experiments)
