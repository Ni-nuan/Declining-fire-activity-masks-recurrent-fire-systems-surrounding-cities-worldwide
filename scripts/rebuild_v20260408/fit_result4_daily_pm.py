"""Fit the prospectively locked Result4-C daily PM associations."""
from pathlib import Path

import numpy as np
import pandas as pd

from check_result4_daily_fit_design import (
    KEYS, LONG, MAIN, SHORT, OUT as DESIGN, PREFLIGHT, RECEIVER, RESPONSE, columns,
)
from build_result4_daily_receiver_inputs import read_json
from preflight_result4_daily_retrieval import BASE, ROOT, save, sha

OUT = BASE/'64_result4_daily_pm_fit'
WEBB = np.array([-np.sqrt(1.5),-1,-np.sqrt(.5),np.sqrt(.5),1,np.sqrt(1.5)])


def centered(rows,names):
    group = [rows.city_id,rows.utc_date.dt.to_period('M')]
    raw = rows[[*names,RESPONSE]]
    fit = (raw-raw.groupby(group).transform('mean')).to_numpy(dtype=np.float64)
    assert np.isfinite(fit).all()
    return fit[:,:-1],fit[:,-1],rows.groupby(group).ngroups


def cluster_fit(x,y,group,fixed_count):
    groups, index = np.unique(group,return_inverse=True)
    x_parts = [x[index==i] for i in range(len(groups))]
    gram_g = np.stack([p.T@p for p in x_parts])
    beta,_,rank,_ = np.linalg.lstsq(x,y,rcond=None)
    assert rank==x.shape[1]
    inv = np.linalg.inv(gram_g.sum(axis=0))
    residual = y-x@beta
    scores = np.stack([p.T@residual[index==i] for i,p in enumerate(x_parts)])
    g,n,k = len(groups),len(y),x.shape[1]+fixed_count
    crv1 = g/(g-1)*(n-1)/(n-k)
    return beta,inv,gram_g,scores,residual,index,crv1


def restricted_law(inv,grams,scores,c,weights):
    link = inv@c
    direction = link/(c@link)
    slope_scores = grams@direction
    delta_beta = (weights@scores)@inv
    slope_beta = (weights@slope_scores)@inv
    projected_gram = grams@link
    num = delta_beta@c
    num_slope = slope_beta@c
    residual_scores = weights*(scores@link) - delta_beta@projected_gram.T
    residual_slopes = weights*(slope_scores@link) - slope_beta@projected_gram.T
    return num,num_slope,residual_scores,residual_slopes,direction


def studentized(delta,law,crv1):
    num,slope,score,score_slope,_ = law
    denominators = np.sqrt(crv1*np.square(score-delta*score_slope).sum(axis=1))
    return np.divide(num-delta*slope,denominators,out=np.full_like(num,np.nan),where=denominators>0)


def invert_test(p_value,center,se):
    # Locate all acceptance components within an expanded search, then refine each transition.
    radius = 8*se
    while radius<=128*se:
        grid = center + np.linspace(-radius,radius,321)
        accepted = np.array([p_value(value)[0] >= .05 for value in grid])
        if not accepted[0] and not accepted[-1]:
            break
        radius *= 2
    else:
        return [],False,radius
    crossings = []
    for i in np.flatnonzero(accepted[1:]!=accepted[:-1]):
        left,right = grid[i:i+2]
        for _ in range(35):
            middle = (left+right)/2
            if (p_value(middle)[0]>=.05)==accepted[i]:
                left = middle
            else:
                right = middle
        crossings.append(float((left+right)/2))
    assert len(crossings)%2==0 and accepted[160]
    return [list(pair) for pair in zip(crossings[::2],crossings[1::2])],True,float(radius)


def scalar_check(x,y,fit,c,weights,law,se):
    beta,_,_,_,_,index,crv1 = fit
    estimate = float(c@beta)
    delta = .37*se
    restricted = beta+delta*law[-1]
    u = y-x@restricted
    assert np.isclose(c@restricted,estimate+delta)
    expected = []
    for w in weights[:5]:
        y_star = x@restricted + w[index]*u
        beta_star = np.linalg.lstsq(x,y_star,rcond=None)[0]
        error_star = y_star-x@beta_star
        influence = x@np.linalg.solve(x.T@x,c)
        scores_star = np.bincount(index,weights=error_star*influence)
        expected.append((c@beta_star-c@restricted)/np.sqrt(crv1*np.square(scores_star).sum()))
    np.testing.assert_allclose(studentized(delta,law,crv1)[:5],expected,rtol=0,atol=2e-9)


def inference(x,y,group,fixed_count,c,report_columns,draws,seed):
    model = cluster_fit(x,y,group,fixed_count)
    beta,inv,grams,scores,_,index,crv1 = model
    groups = len(grams)
    assert groups==12
    weights = np.random.default_rng(seed).choice(WEBB,size=(draws,groups))
    estimate = float(c@beta)
    se = float(np.sqrt(crv1*np.square(scores@(inv@c)).sum()))
    assert se>0
    law = restricted_law(inv,grams,scores,c,weights)
    scalar_check(x,y,model,c,weights,law,se)

    def p_value(null):
        values = studentized(null-estimate,law,crv1)
        valid = np.isfinite(values)
        tail = np.abs(values[valid])>=abs((estimate-null)/se)
        return (1+int(tail.sum()))/(1+int(valid.sum())),int(valid.sum())

    p,valid = p_value(0)
    intervals,closed,search_radius = invert_test(p_value,estimate,se)
    result = {'estimate':estimate,'cluster_se':se,'p_bootstrap_two_sided':p,'valid_null_draws':valid,
              'ci95_components':intervals,'inversion_closed':closed,'inversion_search_radius':search_radius,
              'inversion_grid_points':321,'clusters':groups}
    bands = None
    if report_columns:
        deviations = (weights@scores)@inv
        boot_score = weights[:,:,None]*scores[None,:,:]-np.einsum('gkl,bl->bgk',grams,deviations)
        proj = inv[:,report_columns]
        scale = np.sqrt(crv1*np.square(boot_score@proj).sum(axis=1))
        with np.errstate(divide='ignore',invalid='ignore'):
            t = deviations[:,report_columns]/scale
        valid_bands = np.isfinite(t).all(axis=1)
        critical = np.quantile(np.abs(t[valid_bands]).max(axis=1),.95,method='higher')
        coefficient_se = np.sqrt(crv1*np.square(scores@proj).sum(axis=0))
        bands = {col:(float(beta[col]-critical*err),float(beta[col]+critical*err))
                 for col,err in zip(report_columns,coefficient_se)}
        result['valid_simultaneous_draws'] = int(valid_bands.sum())
        result['max_t_critical'] = float(critical)
    return beta,bands,result


def main():
    lock = read_json(DESIGN/'fit_lock.json')
    assert lock['status']=='FIT_DESIGN_LOCKED_BEFORE_OUTCOMES' and lock['response_column']==RESPONSE
    inputs = {str(DESIGN.relative_to(ROOT)/'fit_lock.json'):sha(DESIGN/'fit_lock.json'),
              str(Path(__file__).resolve().relative_to(ROOT)):sha(__file__), **lock['input_hashes'],
              **{str(DESIGN.relative_to(ROOT)/name):value for name,value in lock['output_hashes'].items()}}
    assert all(sha(ROOT/path)==digest for path,digest in inputs.items())
    assert lock['ordered_main_columns']==columns(MAIN)
    assert lock['outcome_day_minus_source_day']=={name:list(lags) for name,lags in LONG.items()}
    OUT.mkdir()
    save(OUT/'execution_contract.json',{'scope':'Exact locked fit and prespecified diagnostics','input_sha256':inputs})
    response = pd.read_parquet(RECEIVER/'receiver_daily_utc.parquet',columns=[*KEYS,RESPONSE]).query('core_period')
    assert len(response)==52596 and response.notna().all().all()
    models = {'main_7':(MAIN,'main_predictors.parquet','city_id'),
              'main_7_year_clusters':(MAIN,'main_predictors.parquet','year'),
              'short_3':(SHORT,'main_predictors.parquet','city_id'),
              'main_7_common_interior':(MAIN,'interior_long_window_predictors.parquet','city_id'),
              'long_14_common_interior':(LONG,'interior_long_window_predictors.parquet','city_id')}
    cities = pd.read_csv(PREFLIGHT/'fixed_twelve_city_roles.csv').set_index('city_id').city_name.to_dict()
    coeffs,contrasts,leaveouts = [],{},[]
    for name,(windows,predictor,clustering) in models.items():
        rows = pd.read_parquet(DESIGN/predictor).merge(response,on=KEYS,validate='one_to_one',how='left')
        assert len(rows)==(52596 if predictor=='main_predictors.parquet' else 52428) and rows[RESPONSE].notna().all()
        names = columns(windows)
        x,y,fixed = centered(rows,names)
        contrast = lock['short_contrast' if name=='short_3' else 'main_contrast']
        c = np.array([contrast.get(col,0.) for col in names])
        assert np.isclose(c[c>0].sum(),1) and np.isclose(c[c<0].sum(),-1)
        aligned = [names.index('aligned_'+period) for period in windows] if name=='main_7' else []
        group = rows.utc_date.dt.year if clustering=='year' else rows.city_id
        beta,bands,result = inference(x,y,group,fixed,c,aligned,lock['bootstrap_draws'],lock['seed'])
        result.update(rows=len(rows),clustering=clustering,pre_mean=float(np.maximum(-c,0)@beta),
                      post_mean=float(np.maximum(c,0)@beta),fixed_effect_rank=fixed)
        contrasts[name] = result
        for i,col in enumerate(names):
            lo,hi = bands.get(i,(None,None)) if bands else (None,None)
            coeffs.append({'model':name,'term':col,'estimate':beta[i],'simultaneous_95_low':lo,'simultaneous_95_high':hi})
        if name=='main_7':
            for city in sorted(cities):
                keep = rows.city_id.to_numpy()!=city
                reduced,_,rank,_ = np.linalg.lstsq(x[keep],y[keep],rcond=None)
                assert rank==len(names)
                leaveouts.append({'omitted_city_id':city,'omitted_city':cities[city],'estimate':float(c@reduced),
                                   'pre_mean':float(np.maximum(-c,0)@reduced),'post_mean':float(np.maximum(c,0)@reduced)})
        print(name,result,flush=True)
    np.testing.assert_allclose([contrasts['main_7'][key] for key in ['estimate','pre_mean','post_mean']],
                               [contrasts['main_7_year_clusters'][key] for key in ['estimate','pre_mean','post_mean']],rtol=0,atol=1e-12)
    assert all(sha(ROOT/path)==digest for path,digest in inputs.items())
    pd.DataFrame(coeffs).to_csv(OUT/'coefficients.csv',index=False)
    pd.DataFrame(leaveouts).to_csv(OUT/'leave_one_city_out.csv',index=False)
    save(OUT/'contrasts.json',contrasts)
    files = ['execution_contract.json','coefficients.csv','leave_one_city_out.csv','contrasts.json']
    save(OUT/'verification.json',{'status':'LOCKED_DAILY_PM_FIT_PASS','specifications':len(contrasts),
                                  'direct_bootstrap_refit_checks':5*len(contrasts),'leave_one_city':len(leaveouts),
                                  'output_sha256':{name:sha(OUT/name) for name in files}})


if __name__=='__main__':
    main()
