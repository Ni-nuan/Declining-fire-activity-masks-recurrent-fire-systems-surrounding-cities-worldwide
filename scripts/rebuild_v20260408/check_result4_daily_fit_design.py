"""Bind the prospective daily fit to predictor-only support and rank checks."""
from pathlib import Path

import numpy as np
import pandas as pd

from build_result4_daily_receiver_inputs import OUT as RECEIVER, DAYS, PREFLIGHT, read_json
from build_result4_daily_source_inputs import OUT as SOURCE
from preflight_result4_daily_retrieval import BASE, ROOT, save, sha

OUT = BASE/'63_result4_daily_fit_design'
SPEC = ROOT/"inputs/checkpoints/result4_daily_fit_contract_20261126.md"
RESPONSE = 'cams_pm25_ug_m3'
KEYS = ['city_id','utc_date','core_period']
RECEIVER_WEATHER = ['era5_t2m_K','era5_d2m_K','era5_tp_mm','era5_blh_m']
WEATHER = [*RECEIVER_WEATHER,'era5_source_cloud_fraction']
SOURCE_FIELDS = {'total':'observed_frp_mw','aligned':'wind_aligned_frp_mw'}
MAIN = {'pre_far':range(-7,-3),'pre_near':range(-3,0),'day0':range(0,1),
        'post_near':range(1,4),'post_far':range(4,8)}
SHORT = {key:MAIN[key] for key in ('pre_near','day0','post_near')}
LONG = {'pre_outer':range(-14,-7),**MAIN,'post_outer':range(8,15)}
WEEKDAY = [f'weekday_{day}' for day in range(1,7)]
MAIN_WEIGHTS = {'aligned_pre_far':-4/7,'aligned_pre_near':-3/7,
                'aligned_post_near':3/7,'aligned_post_far':4/7}
SHORT_WEIGHTS = {'aligned_pre_near':-1,'aligned_post_near':1}


def bind_input(folder,filename,status):
    file = folder/filename
    receipt = read_json(folder/'verification.json')
    assert receipt['status']==status and receipt['outputs'][filename]==sha(file)
    return file


def build_windows(panel):
    assert len(panel)==52764 and not panel.duplicated(['city_id','utc_date']).any()
    assert not panel.isna().any().any()
    assert panel.observed_frp_mw.ge(0).all() and panel.wind_aligned_frp_mw.ge(0).all()
    assert (panel.wind_aligned_frp_mw<=panel.observed_frp_mw+1e-9).all()
    assert panel.domain_observation_coverage_verified.eq(False).all()
    assert np.isfinite(panel[[*WEATHER,*SOURCE_FIELDS.values()]]).all().all()
    city = panel.groupby('city_id',sort=False)
    names = {}
    checks = 0
    for key,series in SOURCE_FIELDS.items():
        shifts = {lag:city[series].shift(lag) for lag in range(-14,15)}
        reference = panel.set_index(['city_id','utc_date'])[series]
        base = panel[panel.utc_date.isin(pd.to_datetime(['2013-01-01','2013-01-08','2020-02-29',
                                                         '2024-12-24','2024-12-31']))]
        for lag,shift in shifts.items():
            lookup = pd.MultiIndex.from_arrays([base.city_id,base.utc_date-pd.to_timedelta(lag,unit='D')])
            np.testing.assert_allclose(shift.loc[base.index],reference.reindex(lookup),rtol=0,atol=0,equal_nan=True)
            checks += len(base)
        for period,lags in LONG.items():
            group = pd.concat([shifts[lag] for lag in lags],axis=1)
            names[f'{key}_{period}'] = group.sum(axis=1,min_count=len(lags))/100
    for day,name in enumerate(WEEKDAY,1):
        names[name] = panel.utc_date.dt.weekday.eq(day).astype(np.int8)
    panel = pd.concat([panel,pd.DataFrame(names,index=panel.index)],axis=1)
    return panel,checks


def columns(windows):
    return [f'{key}_{period}' for key in SOURCE_FIELDS for period in windows]+WEATHER+WEEKDAY


def diagnose(df,windows,weights,city_names,check_leave_city=False):
    names = columns(windows)
    fixed_group = [df.city_id,df.utc_date.dt.to_period('M')]
    raw = df[names]
    design = (raw-raw.groupby(fixed_group).transform('mean')).to_numpy(dtype=np.float64)
    assert np.isfinite(design).all()
    col_norm = np.linalg.norm(design,axis=0)
    assert (col_norm>0).all()
    scaled = design/col_norm
    singular = np.linalg.svd(scaled,compute_uv=False)
    rank = int((singular>singular[0]*max(scaled.shape)*np.finfo(float).eps).sum())
    assert rank==len(names)
    fixed_counts = df.groupby(fixed_group).size()
    result = {'rows':len(df),'cities':df.city_id.nunique(),'year_clusters':df.utc_date.dt.year.nunique(),
              'start_date':str(df.utc_date.min().date()),'end_date':str(df.utc_date.max().date()),
              'absorbed_fixed_effect_rank':len(fixed_counts),'remaining_column_count':len(names),
              'remaining_rank':rank,'scaled_condition_number':float(singular[0]/singular[-1]),
              'smallest_fixed_effect_cell_days':int(fixed_counts.min())}
    if check_leave_city:
        gram = scaled.T@scaled
        c = np.array([weights.get(name,0) for name in names])/col_norm
        contrast_index = scaled @ np.linalg.solve(gram,c)
        city_ids = df.city_id.to_numpy()
        city_ranks, shares = {},{}
        diagnostics = []
        for city in sorted(set(city_ids)):
            mask = city_ids==city
            city_ranks[city_names[city]] = int(np.linalg.matrix_rank(scaled[~mask]))
            shares[city_names[city]] = float(np.square(contrast_index[mask]).sum()/np.square(contrast_index).sum())
            days = df.loc[mask]
            diagnostics.append({'city_id':int(city),'city':city_names[city], 'main_period_days':len(days),
                                'observed_frp_positive_days':int(days.observed_frp_mw.gt(0).sum()),
                                'aligned_frp_positive_days':int(days.wind_aligned_frp_mw.gt(0).sum()),
                                'contrast_design_share':shares[city_names[city]],'rank_if_city_removed':city_ranks[city_names[city]]})
        assert all(value==rank for value in city_ranks.values())
        np.testing.assert_allclose(sum(shares.values()),1,rtol=0,atol=1e-12)
        result['same_window_total_aligned_correlations'] = {key:float(gram[names.index('total_'+key),names.index('aligned_'+key)])
                                                              for key in windows}
        result['largest_city_design_share'] = {'city':max(shares,key=shares.get),'share':max(shares.values())}
        result['effective_city_count_from_design_shares'] = 1/sum(value**2 for value in shares.values())
        pd.DataFrame(diagnostics).to_csv(OUT/'city_design_support.csv',index=False)
    return result


def main():
    receiver = bind_input(RECEIVER,'receiver_daily_utc.parquet','DAILY_RECEIVER_INPUTS_PASS')
    source = bind_input(SOURCE,'source_daily_utc.parquet','DAILY_SOURCE_INPUTS_PASS')
    roles = PREFLIGHT/'fixed_twelve_city_roles.csv'
    paths = [Path(__file__),SPEC,receiver,source,roles,RECEIVER/'verification.json',SOURCE/'verification.json']
    bound = {str(path.resolve().relative_to(ROOT)):sha(path) for path in paths}
    cities = pd.read_csv(roles).set_index('city_id').city_name.to_dict()
    assert len(cities)==12
    source_cols = [*KEYS,*SOURCE_FIELDS.values(),'era5_source_cloud_fraction','domain_observation_coverage_verified']
    inputs = pd.read_parquet(source,columns=source_cols)
    controls = pd.read_parquet(receiver,columns=[*KEYS,*RECEIVER_WEATHER])
    assert RESPONSE not in controls.columns
    panel = (inputs.merge(controls,on=KEYS,how='outer',validate='one_to_one',indicator=True)
             .sort_values(['city_id','utc_date'],ignore_index=True))
    assert panel.pop('_merge').eq('both').all() and set(panel.city_id)==set(cities)
    for _,rows in panel.groupby('city_id'):
        assert pd.DatetimeIndex(rows.utc_date).equals(DAYS)
        assert rows.core_period.eq(rows.utc_date.dt.year.between(2013,2024)).all()
    panel,checks = build_windows(panel)
    primary = panel.loc[panel.core_period]
    interior = primary.loc[primary.utc_date.between('2013-01-08','2024-12-24')]
    assert len(primary)==52596 and len(interior)==52428
    assert primary.utc_date.dt.to_period('M').nunique()==144
    OUT.mkdir()
    results = {'main_7':diagnose(primary,MAIN,MAIN_WEIGHTS,cities,check_leave_city=True),
               'short_3':diagnose(primary,SHORT,SHORT_WEIGHTS,cities),
               'main_7_common_interior':diagnose(interior,MAIN,MAIN_WEIGHTS,cities),
               'long_14_common_interior':diagnose(interior,LONG,MAIN_WEIGHTS,cities)}
    assert results['main_7']['absorbed_fixed_effect_rank']==1728
    assert all(sha(ROOT/path)==digest for path,digest in bound.items())
    primary[[*KEYS,*columns(MAIN)]].to_parquet(OUT/'main_predictors.parquet',index=False)
    interior[[*KEYS,*columns(LONG)]].to_parquet(OUT/'interior_long_window_predictors.parquet',index=False)
    save(OUT/'verification.json',{'status':'PREDICTOR_ONLY_DESIGN_PASS','calendar_window_reference_comparisons':checks,
                                  'response_values_read':False,'models_fitted':False,'designs':results})
    outputs = ['main_predictors.parquet','interior_long_window_predictors.parquet','city_design_support.csv','verification.json']
    save(OUT/'fit_lock.json',{'status':'FIT_DESIGN_LOCKED_BEFORE_OUTCOMES','input_hashes':bound,
         'output_hashes':{name:sha(OUT/name) for name in outputs},'response_column':RESPONSE,
         'source_increment_mw':100,'ordered_main_columns':columns(MAIN),
         'outcome_day_minus_source_day':{name:list(lags) for name,lags in LONG.items()},
         'main_contrast':MAIN_WEIGHTS,'short_contrast':SHORT_WEIGHTS,'bootstrap_draws':9999,'seed':20261126,
         'restricted_wild_weight_distribution':'Webb six-point','calendar_comparison_cluster':'UTC calendar year',
         'models_fitted':False})


if __name__ == '__main__':
    main()
