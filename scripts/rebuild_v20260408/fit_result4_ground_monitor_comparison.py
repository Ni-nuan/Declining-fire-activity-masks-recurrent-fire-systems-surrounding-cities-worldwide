"""Compare ground and CAMS PM responses on each site's screened UTC days."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from build_result4_daily_receiver_inputs import read_json
from check_result4_daily_fit_design import MAIN, OUT as DESIGN, RECEIVER, RESPONSE, columns
from preflight_result4_daily_retrieval import sha, ROOT

OUT = ROOT / 'outputs/rebuild_v20260408/65_result4_ground_monitor_preflight'
HAC_DAYS = 14


def fit_site(rows, names):
    month = rows.utc_date.dt.to_period('M')
    responses = ['ground_pm25_ug_m3', RESPONSE, 'ground_minus_cams']
    terms = rows[[*names, *responses]]
    demeaned = (terms - terms.groupby(month).transform('mean')).to_numpy(dtype='float64')
    x, y = np.split(demeaned, [len(names)], axis=1)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != len(names):
        raise ValueError(f'Rank {rank} for {len(names)} predictors at {rows.site.iloc[0]}')
    inv = np.linalg.inv(x.T @ x)
    error = y - x @ beta
    days = (rows.utc_date - rows.utc_date.min()).dt.days.to_numpy()
    correction = len(rows) / (len(rows) - rank - month.nunique())
    return beta, inv, x, error, days, correction


def intervals(c, beta, inv, x, error, days, correction):
    contribution = np.zeros((days[-1] + 1, error.shape[1]))
    contribution[days] = (x @ (inv @ c))[:, None] * error
    long_variance = (contribution ** 2).sum(axis=0)
    for lag in range(1, HAC_DAYS + 1):
        weight = 1 - lag / (HAC_DAYS + 1)
        long_variance += 2 * weight * (contribution[lag:] * contribution[:-lag]).sum(axis=0)
    estimates = c @ beta
    se = np.sqrt(correction * long_variance)
    return estimates, estimates - norm.ppf(.975) * se, estimates + norm.ppf(.975) * se


def summarize(rows, names, contrasts):
    results = []
    for site, group in rows.groupby('site'):
        group = group.sort_values('utc_date')
        fit = fit_site(group, names)
        for name, c in contrasts:
            estimate, lower, upper = intervals(c, *fit)
            assert np.isclose(estimate[0] - estimate[1], estimate[2])
            for i, response in enumerate(['ground', 'cams', 'ground_minus_cams']):
                results.append({'city_id': group.city_id.iloc[0], 'site': site, 'response': response,
                                'contrast': name, 'estimate': estimate[i], '95_low': lower[i],
                                '95_high': upper[i], 'common_utc_days': len(group),
                                'years': '/'.join(map(str, sorted(group.year.unique())))})
    return pd.DataFrame(results)


def main():
    lock = read_json(DESIGN / 'fit_lock.json')
    predictor_path = DESIGN / 'main_predictors.parquet'
    assert sha(predictor_path) == lock['output_hashes'][predictor_path.name]
    names = columns(MAIN)
    assert names == lock['ordered_main_columns']
    c_main = np.array([lock['main_contrast'].get(n, 0.) for n in names])
    c_day = np.array([float(n == 'aligned_day0') for n in names])
    assert c_day.sum() == 1
    keys = ['city_id', 'utc_date']
    predictors = pd.read_parquet(predictor_path, columns=[*keys, *names])
    receiver_path = RECEIVER / 'receiver_daily_utc.parquet'
    assert sha(receiver_path) == lock['input_hashes'][str(receiver_path.relative_to(ROOT))]
    cams = pd.read_parquet(receiver_path, columns=[*keys, RESPONSE])
    sites = pd.read_parquet(OUT / 'screened_monitor_days_utc.parquet')
    for records in (predictors, cams, sites):
        records['utc_date'] = pd.to_datetime(records['utc_date'], utc=True).dt.tz_localize(None)
    rows = sites.merge(predictors, on=keys, how='left', validate='many_to_one').merge(
        cams, on=keys, how='left', validate='many_to_one')
    assert len(rows) == len(sites) and rows[[*names, RESPONSE]].notna().all().all()
    rows['ground_minus_cams'] = rows['ground_pm25_ug_m3'] - rows[RESPONSE]
    contrasts = [('post_minus_pre_1_to_7', c_main), ('same_day', c_day)]
    summarize(rows, names, contrasts).to_csv(OUT / 'paired_station_contrasts.csv', index=False)

    # Diagnose the Athens CAMS estimates on dates shared by both background stations.
    athens = rows.loc[rows['city_id'].eq(854)]
    overlap = athens.groupby('utc_date')['site'].nunique().eq(2)
    common = athens.loc[athens['utc_date'].isin(overlap[overlap].index)]
    summarize(common, names, contrasts).to_csv(OUT / 'athens_common_dates_diagnostic.csv', index=False)


if __name__ == '__main__':
    main()
