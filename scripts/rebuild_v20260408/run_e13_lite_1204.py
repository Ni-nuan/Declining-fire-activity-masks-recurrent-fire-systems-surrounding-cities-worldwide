"""Replay fixed administrative portfolios and estimate paired city-level coverage uncertainty."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from math import fsum
from pathlib import Path
from statistics import median, quantiles

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/rebuild_v20260408'
DEV = BASE / '40_result4_development_sources'
RECENT = BASE / '41_result4_recent_administrative'
OUT = BASE / '68_final_supplement_1204/E13-Lite'
INPUTS_DEV = ('focal_registry.csv', 'historical_adm2_rank.csv', 'geometric_adm2_rank.csv',
              'historical_portfolio_members.csv', 'historical_portfolio_coverage.csv')
INPUTS_RECENT = ('focal_registry.csv', 'recent_locked_portfolio_coverage.csv',
                 'recent_annual_balance.csv', 'recent_named_sources.parquet',
                 'recent_portfolio_summary.csv', 'recent_paired_descriptive_comparison.csv',
                 'independent_verification.json', 'years/assignments_2023.parquet',
                 'years/assignments_2024.parquet')
SCHEMES = ('q70', 'q80', 'q90')
PERIODS = {'2023': (2023,), '2024': (2024,), '2023-2024': (2023, 2024)}
TIES = 1e-12
SEED = 20261204
N_DRAWS = 10000
SI = {'2023': [83.04, 72.08, 10.97], '2024': [81.23, 74.49, 6.74],
      '2023-2024': [82.13, 73.30, 8.83]}


def checksum(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def verified_inputs():
    lock_path = DEV / 'historical_portfolio_lock.json'
    seal_path = RECENT / 'verified_output_seal.json'
    lock, seal = [json.loads(p.read_text(encoding='utf-8')) for p in (lock_path, seal_path)]
    assert lock['status'] == 'VERIFIED_DEVELOPMENT_LISTS_LOCKED_BEFORE_RECENT_ADMINISTRATIVE_OUTCOMES'
    assert lock['primary'] == 'q80' and lock['years'] == list(range(2003, 2023))
    assert lock['future_administrative_outcomes_read'] is False and seal['historical_lists_unchanged'] is True
    assert json.loads((RECENT / 'independent_verification.json').read_text(encoding='utf-8'))['status'] == 'PASS'
    checks = {lock_path: checksum(lock_path), seal_path: checksum(seal_path)}
    for base, filenames, receipt in ((DEV, INPUTS_DEV, lock), (RECENT, INPUTS_RECENT, seal)):
        hashes = {path.replace('\\', '/'): digest for path, digest in receipt['files'].items()}
        for filename in filenames:
            path = base / filename
            expected = hashes[path.relative_to(ROOT).as_posix()]
            assert checksum(path) == expected, path
            checks[path] = expected
    return checks


def load_portfolios(cities):
    historical = pd.read_csv(DEV / 'historical_adm2_rank.csv')
    geometry = pd.read_csv(DEV / 'geometric_adm2_rank.csv')
    members = pd.read_csv(DEV / 'historical_portfolio_members.csv')
    coverage = pd.read_csv(DEV / 'historical_portfolio_coverage.csv')
    lock = members.loc[members.scheme.isin(SCHEMES)].sort_values('selection_order')
    lists = {(city, scheme, method): frame.admin_id.tolist()
             for (city, scheme, method), frame in lock.groupby(['city_id', 'scheme', 'method'])}
    assert not lock.duplicated(['city_id', 'scheme', 'method', 'admin_id']).any()
    history_groups = dict(tuple(historical.groupby('city_id')))
    geometry_groups = dict(tuple(geometry.groupby('city_id')))
    for city in cities:
        h = history_groups[city].sort_values('rank')
        g = geometry_groups[city].sort_values('rank')
        assert h['rank'].tolist() == list(range(1, len(h) + 1))
        assert g['rank'].tolist() == list(range(1, len(g) + 1))
        total = fsum(h.mapped_extent_km2)
        for scheme in SCHEMES:
            # Frozen prefix ranks break ties by ISO3 and stable ADM2 ID.
            cutoff = int(scheme[1:]) * total / 100
            running, n = 0.0, 0
            for area in h.mapped_extent_km2:
                running += area
                n += 1
                if running + 1e-10 >= cutoff:
                    break
            assert total > 0 and n <= len(g)
            assert lists[(city, scheme, 'history')] == h.admin_id.iloc[:n].tolist()
            assert lists[(city, scheme, 'geometry')] == g.admin_id.iloc[:n].tolist()
    counters = coverage.loc[coverage.scheme.isin(SCHEMES)]
    assert counters.portfolio_defined.all() and counters.equal_budget.all()
    for r in counters.itertuples(index=False):
        assert len(lists[(r.city_id, r.scheme, r.method)]) == r.actual_n == r.historical_budget
    return lists


def independent_recent_amounts():
    """Reaggregate already attributed event rows to audit the stage-41 named-area tables."""
    names, totals, residuals = {}, {}, {}
    for year in (2023, 2024):
        path = RECENT / f'years/assignments_{year}.parquet'
        cols = ['year', 'city_id', 'fire_ID', 'level', 'raw_admin_id', 'effective_known', 'size']
        x = pd.read_parquet(path, columns=cols, filters=[('level', '=', 'ADM2')])
        assert x.year.eq(year).all() and not x.duplicated(['city_id', 'fire_ID']).any()
        assert x.effective_known.notna().all() and x['size'].gt(0).all() and np.isfinite(x['size']).all()
        for city, group in x.groupby('city_id'):
            known = group.loc[group.effective_known]
            assert known.raw_admin_id.notna().all() and known.raw_admin_id.ne('').all()
            totals[year, city] = fsum(known['size'])
            residuals[year, city] = fsum(group.loc[~group.effective_known, 'size'])
            for admin, rows in known.groupby('raw_admin_id'):
                names[year, city, admin] = fsum(rows['size'])
    named = pd.read_parquet(RECENT / 'recent_named_sources.parquet', filters=[('level', '=', 'ADM2')])
    assert len(named) == len(names) and not named.duplicated(['year', 'city_id', 'admin_id']).any()
    frozen_names = [names[r.year, r.city_id, r.admin_id] for r in named.itertuples(index=False)]
    np.testing.assert_allclose(frozen_names, named.mapped_extent_km2, rtol=0, atol=1e-9)
    balance = pd.read_csv(RECENT / 'recent_annual_balance.csv').query("level == 'ADM2'")
    errors = {'named_area_km2': float(np.max(np.abs(frozen_names - named.mapped_extent_km2)))}
    for new, col in ((totals, 'known_km2'), (residuals, 'unresolved_km2')):
        actual = [new.get((r.year, r.city_id), 0.0) for r in balance.itertuples(index=False)]
        np.testing.assert_allclose(actual, balance[col], rtol=0, atol=1e-9)
        errors[col] = float(np.max(np.abs(actual - balance[col])))
    return names, totals, residuals, errors


def city_cov(cities, lists, names, totals, residuals):
    rows = []
    for period, years in PERIODS.items():
        for city in cities:
            known = fsum(totals.get((year, city), 0.0) for year in years)
            unresolved = fsum(residuals.get((year, city), 0.0) for year in years)
            for scheme in SCHEMES:
                h, g = [lists[city, scheme, method] for method in ('history', 'geometry')]
                a, b = [fsum(names.get((year, city, admin), 0.0)
                             for year in years for admin in ids) for ids in (h, g)]
                assert len(h) == len(g) > 0 and 0 <= max(a, b) <= known + 1e-9
                rows.append(dict(period=period, scheme=scheme, city_id=city,
                    jurisdictions=len(h), known_km2=known, unresolved_km2=unresolved,
                    history_selected_km2=a, geometry_selected_km2=b,
                    history_pct=100 * a / known if known else np.nan,
                    geometry_pct=100 * b / known if known else np.nan,
                    delta_pp=100 * (a - b) / known if known else np.nan,
                    activity_status='known' if known else ('unresolved_only' if unresolved else 'no_mapped_fire')))
    return pd.DataFrame(rows)


def bootstrap_pair(x, draws):
    den = x.known_km2.to_numpy()
    num = (x.history_selected_km2 - x.geometry_selected_km2).to_numpy()
    delta = x.delta_pp.to_numpy()
    denominators = den[draws].sum(axis=1)
    pooled = np.divide(100 * num[draws].sum(axis=1), denominators,
        out=np.full(len(draws), np.nan), where=denominators > 0)
    assert np.isfinite(pooled).all(), 'No-known-area bootstrap draw'
    typical = np.nanmedian(delta[draws], axis=1)
    for i in (0, 1, 11, 232, 999, 4000, 9999):
        sample = draws[i]
        np.testing.assert_allclose(pooled[i], 100 * fsum(num[sample]) / fsum(den[sample]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(typical[i], median(delta[j] for j in sample if den[j] > 0), rtol=0, atol=1e-12)
    result = np.quantile([pooled, typical], [.025, .975], axis=1).T
    for limits, series in zip(result, (pooled, typical)):
        cuts = quantiles(series, n=200, method='inclusive')
        np.testing.assert_allclose(limits, [cuts[4], cuts[194]], rtol=0, atol=1e-12)
    return result


def summarize(x, draws):
    results = []
    for (period, scheme), group in x.groupby(['period', 'scheme'], sort=False):
        valid = group.delta_pp.dropna()
        total = fsum(group.known_km2)
        a, b = [100 * fsum(group[c]) / total for c in ('history_selected_km2', 'geometry_selected_km2')]
        (p_lo, p_hi), (m_lo, m_hi) = bootstrap_pair(group, draws)
        counts = {'history_higher': int((valid > 100*TIES).sum()),
                  'tied': int((valid.abs() <= 100*TIES).sum()),
                  'geometry_higher': int((valid < -100*TIES).sum())}
        assert sum(counts.values()) == len(valid)
        results.append(dict(period=period, scheme=scheme, focal_cities=len(group),
            cities_with_known_area=len(valid), zero_known_cities=len(group)-len(valid),
            pooled_known_km2=total, pooled_history_pct=a, pooled_geometry_pct=b,
            pooled_delta_pp=a-b, pooled_ci_low_pp=p_lo, pooled_ci_high_pp=p_hi,
            median_city_delta_pp=valid.median(), city_iqr_low_pp=valid.quantile(.25),
            city_iqr_high_pp=valid.quantile(.75), median_ci_low_pp=m_lo, median_ci_high_pp=m_hi,
            **counts, **{f'{k}_pct': 100 * n / len(valid) for k, n in counts.items()}))
    return pd.DataFrame(results)


def verify_replay(cities, summary):
    original = pd.read_csv(RECENT / 'recent_locked_portfolio_coverage.csv')
    keys = ['period', 'scheme', 'city_id']
    x = cities.set_index(keys)
    max_diff = {}
    for method in ('history', 'geometry'):
        a = original.loc[original.scheme.isin(SCHEMES) & original.method.eq(method)].set_index(keys).reindex(x.index)
        for new, old, scale in ((f'{method}_selected_km2', 'known_selected_km2', 1),
                                ('known_km2', 'known_total_km2', 1),
                                (f'{method}_pct', 'conditional_coverage', 100)):
            np.testing.assert_allclose(x[new], scale*a[old], rtol=0, atol=1e-9, equal_nan=True)
            max_diff[f'{method}_{old}'] = float((x[new] - scale*a[old]).abs().max())
        assert x.jurisdictions.eq(a.actual_n).all()
    s = summary.set_index(['period', 'scheme'])
    expected = pd.read_csv(RECENT / 'recent_paired_descriptive_comparison.csv').set_index(['period', 'scheme']).reindex(s.index)
    for col, old in (('cities_with_known_area', 'defined_pairs'), ('history_higher', 'positive_cities'),
                     ('tied', 'tied_cities'), ('geometry_higher', 'negative_cities')):
        assert s[col].eq(expected[old]).all()
    np.testing.assert_allclose(s.median_city_delta_pp, 100*expected.median_city_difference, rtol=0, atol=1e-9)
    old_pooled = pd.read_csv(RECENT / 'recent_portfolio_summary.csv')
    for method in ('history', 'geometry'):
        a = old_pooled.loc[old_pooled.method.eq(method)].set_index(['period', 'scheme']).reindex(s.index)
        errs = s[f'pooled_{method}_pct'] - 100*a.pooled_conditional
        np.testing.assert_allclose(errs, 0, rtol=0, atol=1e-9)
        max_diff[f'{method}_pooled_percentage_points'] = float(errs.abs().max())
    for period, values in SI.items():
        a = s.loc[(period, 'q80'), ['pooled_history_pct', 'pooled_geometry_pct', 'pooled_delta_pp']]
        assert a.round(2).tolist() == values, period
    return max_diff


def draw(cities, out):
    frame = cities.loc[cities.period.eq('2023-2024') & cities.scheme.eq('q80')].dropna(subset=['delta_pp'])
    values = frame.sort_values(['delta_pp', 'city_id']).delta_pp.to_numpy()
    x = np.arange(1, len(values)+1)
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 8,
                        'axes.spines.right': False, 'axes.spines.top': False}):
        fig, ax = plt.subplots(figsize=(90/25.4, 74/25.4))
        fig.subplots_adjust(left=.20, right=.965, bottom=.19, top=.95)
        ax.axhline(0, color='#818B93', lw=.7)
        for mask, marker, color in ((values < -100*TIES, 'v', '#B6602C'),
                                    (np.abs(values) <= 100*TIES, 's', '#818B93'),
                                    (values > 100*TIES, 'o', '#20758A')):
            ax.scatter(x[mask], values[mask], marker=marker, s=10, color=color, linewidths=0)
        ax.set(xlim=(0, len(values)+4), ylim=(-105, 105),
               xticks=[1, 40, 80, 120, len(values)], yticks=[-100, -50, 0, 50, 100],
               xlabel='Cities ordered by paired difference',
               ylabel='Historical − overlap-ranked coverage (pp)')
        ax.grid(axis='y', alpha=.20, linewidth=.6)
        ax.set_axisbelow(True)
        fig.canvas.draw()
        for suffix in ('pdf', 'svg', 'png'):
            fig.savefig(out / f'city_paired_coverage.{suffix}', dpi=300)
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT, help='new output directory')
    out = parser.parse_args().output.resolve()
    assert not out.exists(), 'Select a new output directory'
    checks = verified_inputs()
    cohort = pd.read_csv(DEV / 'focal_registry.csv')
    recent = pd.read_csv(RECENT / 'focal_registry.csv')
    pd.testing.assert_frame_equal(cohort, recent)
    assert len(cohort) == 274 and not cohort.duplicated(['city_id', 'zone']).any()
    assert cohort.eligible.all() and cohort.recurrent_multi.all()
    cities = sorted(cohort.city_id.unique())
    assert len(cities) == 166
    lists = load_portfolios(cities)
    names, totals, residuals, input_error = independent_recent_amounts()
    city_results = city_cov(cities, lists, names, totals, residuals)
    draws = np.random.default_rng(SEED).integers(0, len(cities), size=(N_DRAWS, len(cities)))
    summary = summarize(city_results, draws)
    row_error = verify_replay(city_results, summary)
    assert all(checksum(path) == digest for path, digest in checks.items())
    out.mkdir(parents=True)
    city_names = cohort[['city_id', 'city_name', 'country', 'region']].drop_duplicates()
    city_results.merge(city_names, on='city_id', validate='many_to_one').to_csv(out/'city_coverage.csv', index=False)
    summary.to_csv(out/'coverage_summary.csv', index=False)
    cohort.to_csv(out/'cohort.csv', index=False)
    draw(city_results, out)
    provenance = dict(experiment='E13-Lite', dataset='Global Fire Atlas v20260408', historical=[2003, 2022],
        recent=[2023, 2024], level='ADM2', scheme_primary='q80', sensitivity=['q70', 'q90'],
        cogen='Frozen portfolio members and development-only ranks; recent ignition-point ADM2 labels retained',
        denominator='Known ADM2 mapped extent grouped by city and validation period; undefined if zero',
        pooled='Sum selected known area over cities divided by sum of all known area over the same cities',
        ties_fractional_tolerance=TIES, bootstrap=dict(draws=N_DRAWS, seed=SEED, rng='NumPy default_rng PCG64',
             method='Paired percentile city resampling of 166 fixed city records with replacement; shared draws across periods and schemes; ignore undefined city rates within each median'),
        code={Path(__file__).relative_to(ROOT).as_posix(): checksum(Path(__file__))},
        sha256={path.relative_to(ROOT).as_posix(): digest for path, digest in checks.items()},
        outputs=list(sorted(p.name for p in out.iterdir()))+['provenance.json', 'verification.json'])
    verification = dict(status='PASS', docx_expected_percent_rounded=SI, original_list_pairs=len(lists)//2,
        city_period_scheme_pairs=len(city_results), known_aggregation_errors_km2=input_error,
        original_coverage_max_abs_error=row_error, allowed_abs_coverage_and_km2_error=1e-9,
        bootstrap_direct_sum_draws_per_period_scheme=7, bootstrap_manual_quantile_checks=18,
        inputs_sha256_unchanged=len(checks), output_sha256={p.name: checksum(p) for p in sorted(out.iterdir())})
    for name, payload in [('provenance.json', provenance), ('verification.json', verification)]:
        (out/name).write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(summary.to_string(index=False, float_format=lambda n: f'{n:.4f}'))


if __name__ == '__main__':
    main()
