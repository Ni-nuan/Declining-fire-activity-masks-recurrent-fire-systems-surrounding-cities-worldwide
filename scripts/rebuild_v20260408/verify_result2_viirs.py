"""Reconcile the cross-sensor summary and independently reproduce its intervals."""

import numpy as np
import pandas as pd

from validate_result2_viirs import BASE, EARLY, KEY, METRICS, OLD_MONTHS, OUT, read_json, save, sha


def check_overlap(month, daily, cohort, cities):
    x = daily.assign(city_id=daily.unit.map(cohort.city_id))
    rules = {name: ('max' if 'days' in name else 'sum') for name in METRICS}
    x = x[x.city_id.isin(cities)].groupby(['city_id', 'YYYYMMDD'])[METRICS].agg(rules)
    y = pd.read_parquet(OLD_MONTHS / f'{month}.parquet', columns=['city_id', 'YYYYMMDD', 'Confidence', 'FRP'])
    y = y[y.Confidence.isin(['H', 'N'])].copy()
    y['h'] = y.Confidence.eq('H')
    valid = np.isfinite(y.FRP) & y.FRP.ge(0)
    y['f'] = y.FRP.where(valid & y.h, 0)
    y['above'] = y.h & valid & y.FRP.ge(100)
    y = y.groupby(['city_id', 'YYYYMMDD']).agg(
        detections_high=('h', 'sum'), active_days_high=('h', 'max'), frp_high_mw=('f', 'sum'),
        high_frp_days_100=('above', 'max'), detections_nominal_high=('h', 'size'))
    x, y = x.align(y, join='outer', axis=0, fill_value=0)
    error = np.abs(x.to_numpy(float) - y.to_numpy(float))
    return dict(month=month, city_days=len(x), different_cells=int((error > 1e-7).sum()),
                max_error=float(error.max(initial=0)))


def check_ratios(units, results, rng):
    checked = 0
    for subset in ('all', 'mixed_label_cities'):
        sample = units if subset == 'all' else units[units.groupby('city_id').early_recurrent.transform('nunique').eq(2)]
        ids = sorted(sample.city_id.unique())
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=5000)
        for metric in METRICS:
            row = results.query('subset == @subset and metric == @metric').iloc[0]
            sides = []
            for group, expected in [(True, row.early_density), (False, row.other_density)]:
                zones = sample.loc[sample.early_recurrent.eq(group)]
                by_city = zones.groupby('city_id')[[metric, 'area_km2']].sum().reindex(ids, fill_value=0)
                point = 1000 * zones[metric].sum() / zones.area_km2.sum()
                np.testing.assert_allclose(point, expected, rtol=1e-12)
                counts = np.einsum('ij,jk->ik', draws, by_city.to_numpy())
                sides.append((point, counts[:, 0] / counts[:, 1]))
            np.testing.assert_allclose(sides[0][0] / sides[1][0], row.ratio, rtol=1e-12)
            np.testing.assert_allclose(np.quantile(sides[0][1] / sides[1][1], [.025, .975]),
                                       [row.ci95_low, row.ci95_high], rtol=1e-12)
            checked += 1
    return checked


def main():
    contract = read_json(OUT / 'analysis_lock.json')
    cohort = pd.read_csv(EARLY).sort_values(KEY).reset_index(drop=True)
    cities = set(pd.read_csv(BASE / '44_result4_daily_preflight/fixed_twelve_city_roles.csv').city_id)
    totals, parity = {}, []
    for row in contract['month_files']:
        month = row['month']
        path = OUT / 'months' / f'{month}.parquet'
        receipt = read_json(path.with_suffix('.json'))
        assert sha(path) == receipt['output_sha256'] and receipt['input_sha256'] == row['input_sha256']
        daily = pd.read_parquet(path)
        totals[month] = daily.groupby('unit')[METRICS].sum()
        parity.append(check_overlap(month, daily, cohort, cities))

    fit = pd.read_csv(OUT / 'density_ratios.csv')
    rng = np.random.default_rng(contract['bootstrap_seed'])
    checks = 0
    for start, end in [(2014, 2024), (2014, 2022), (2023, 2024)]:
        available = [d for m, d in totals.items() if start <= int(m[:4]) <= end]
        expected = pd.concat(available).groupby(level=0).sum().reindex(cohort.index, fill_value=0)
        units = pd.read_csv(OUT / f'unit_outcomes_{start}_{end}.csv')
        assert units[KEY].equals(cohort[KEY]) and units.early_recurrent.equals(cohort.early_recurrent)
        np.testing.assert_allclose(units[METRICS], expected[METRICS], rtol=1e-12, atol=1e-7)
        checks += check_ratios(units, fit[fit.period.eq(f'{start}–{end}')], rng)

    spatial = pd.read_csv(BASE / '28_result3_extended_spatial/cohort.csv')
    admin = pd.read_csv(BASE / '41_result4_recent_administrative/focal_registry.csv')
    portfolio = pd.read_csv(BASE / '35_result4_readiness/country_portfolio.csv')
    assert len(spatial) == 321 and len(admin) == 274 and admin.city_id.nunique() == 166
    assert set(admin[KEY].itertuples(index=False, name=None)) <= set(spatial[KEY].itertuples(index=False, name=None))
    selected = set(portfolio.loc[portfolio.selected_90pct, 'country'])
    assert len(selected) == 34 and len(set(admin.country)) == 33
    parity = pd.DataFrame(parity)
    parity.to_csv(OUT / 'independent_twelve_city_overlap_check.csv', index=False)
    print(parity.loc[parity.different_cells.gt(0)].to_string(index=False), flush=True)
    assert parity.different_cells.sum() == 0
    save(OUT / 'independent_verification.json', dict(
        status='INDEPENDENT_CHECK_PASS', months_reconciled_with_other_pipeline=len(parity),
        overlap_city_days_verified=int(parity.city_days.sum()),
        maximum_overlap_absolute_error=float(parity.max_error.max()), ratios_and_bootstrap_intervals_recomputed=checks,
        results_sha256=sha(OUT / 'density_ratios.csv'), result3_units=321, result4_units=274, result4_cities=166,
        result4_focal_countries=int(admin.country.nunique()), boundary_portfolio_countries=len(selected)))


if __name__ == '__main__':
    main()
