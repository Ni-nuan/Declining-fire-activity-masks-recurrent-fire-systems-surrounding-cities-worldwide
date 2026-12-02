"""Replay the published annual and fixed-portfolio statistics from bundled analysis inputs."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / 'source_data/analysis_inputs'
sys.path.insert(0, str(ROOT / 'scripts/rebuild_v20260408'))
from build_fig1c_development import THRESHOLD, YEARS, legacy_module
from build_result2_stable_propensity import GROUPS, PRIORS, predict
from build_result4_recent_administrative import evaluate_portfolios, summary_tables
from prepare_result2_recent_holdout import eligibility as calendar_eligibility


ATOL = 1e-10
KEY = ['city_id', 'zone']
METRICS = ['extent', 'persistence', 'activity']


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def validate_manifest():
    with (INPUTS / 'manifest.csv').open(encoding='utf-8', newline='') as stream:
        entries = list(csv.DictReader(stream))
    assert entries and len({row['file'] for row in entries}) == len(entries)
    for row in entries:
        path = ROOT / row['file']
        assert path.is_relative_to(INPUTS) and '..' not in path.parts
        with path.open('rb') as stream:
            assert file_digest(stream, 'sha256').hexdigest() == row['sha256'], path
        assert path.stat().st_size == int(row['bytes']), path
        data = read(path)
        assert len(data) == int(row['rows']) and list(data.columns) == row['fields'].split(' | '), path
    actual = {p.relative_to(ROOT).as_posix() for p in INPUTS.rglob('*.csv*') if p.name != 'manifest.csv'}
    assert actual == {row['file'] for row in entries}
    return len(entries)


def comparison(actual, expected, keys, numeric, exact=()):
    assert not actual.duplicated(list(keys)).any() and not expected.duplicated(list(keys)).any()
    a = actual.set_index(list(keys)).sort_index()
    e = expected.set_index(list(keys)).sort_index()
    pd.testing.assert_index_equal(a.index, e.index)
    errors = {}
    for name in numeric:
        x, y = a[name].to_numpy(float), e[name].to_numpy(float)
        np.testing.assert_allclose(x, y, rtol=0, atol=ATOL, equal_nan=True, err_msg=name)
        finite = np.isfinite(x) & np.isfinite(y)
        errors[name] = float(np.abs(x[finite] - y[finite]).max()) if finite.any() else 0.0
    for name in exact:
        np.testing.assert_array_equal(a[name].to_numpy(), e[name].to_numpy(), err_msg=name)
    return max(errors.values(), default=0.0)


def replay_annual(out):
    source = INPUTS / 'annual'
    panel = read(source / 'activity_2003_2022.csv.gz')
    units = read(source / 'unit_index.csv')
    assert len(units) == 1048 and units.city_id.nunique() == 524
    assert units.groupby('city_id').size().eq(2).all()
    assert len(panel) == len(units)*len(YEARS) and not panel.duplicated(KEY+['year']).any()
    assert sorted(panel.year.unique()) == YEARS and panel.groupby(KEY).size().eq(len(YEARS)).all()
    panel = panel.merge(units[KEY+['city_name','country']], on=KEY, validate='many_to_one')
    legacy = legacy_module()
    hierarchy = [['year','region','zone','pathway'], ['year','region','zone'],
                 ['year','zone','pathway'], ['year','zone']]
    flags, deviations = [], []
    for metric in METRICS:
        density = metric+'_density'
        reference = pd.Series(np.nan, index=panel.index, dtype=float)
        for strata in hierarchy:
            candidate, _ = legacy.loo_reference(panel, density, strata)
            reference = reference.fillna(candidate)
        assert reference.gt(0).all()
        flag, deviation = metric+'_flag', metric+'_deviation'
        panel[flag] = panel[density].gt(reference)
        ratio = panel[density].div(reference)
        panel[deviation] = 0.0
        hit = ratio.gt(1)
        panel.loc[hit, deviation] = np.log(ratio.loc[hit])
        flags.append(flag)
        deviations.append(deviation)
    panel['multi_exceed'] = panel[flags].sum(axis=1).ge(2)
    panel['mfad'] = panel[deviations].mean(axis=1)*panel.multi_exceed
    actual = legacy.recurrence_units(panel, THRESHOLD)
    error = comparison(actual, units, KEY, ['cumulative_mfad'],
                       ['years_multi','extent_years','persistence_years','activity_years','recurrent_multi'])
    recurrent = actual.loc[actual.recurrent_multi, KEY]
    share = actual.loc[actual.recurrent_multi, 'cumulative_mfad'].sum()/actual.cumulative_mfad.sum()
    assert len(recurrent) == 323
    city_targets = read(ROOT/'source_data/main_figures/Fig1C/development_recurrent_city_map.csv')
    city_actual = actual.groupby('city_id',as_index=False).agg(recurrent_zones=('recurrent_multi','sum'), all_zone_cumulative_mfad=('cumulative_mfad','sum'))
    map_error = comparison(city_actual, city_targets, ['city_id'], ['all_zone_cumulative_mfad'], ['recurrent_zones'])
    tiles, eligibility, both = calendar_eligibility(read(source/'calendar_candidates.csv.gz'),
                                                     read(source/'unit_tile_overlap.csv.gz'))
    area_error = comparison(eligibility, read(source/'recent_eligibility.csv'), KEY+['year'], ['area_fraction'], ['eligible','n_tiles'])
    comparison(tiles, read(source/'tile_eligibility.csv').fillna({'latest_candidate_end_exclusive':''}),
               ['tile','year'], [], ['eligible','n_candidates','latest_candidate_end_exclusive','reason'])
    assert eligibility.groupby('year').size().to_dict() == {2023:1048, 2024:1048, 2025:1048}
    accepted = both.loc[both.eligible, KEY]
    common_recurrent = recurrent.merge(accepted, on=KEY, validate='one_to_one')
    target_common = read(source/'extension_recurrent_units.csv')
    comparison(common_recurrent, target_common, KEY, [])
    excluded = recurrent.merge(both.loc[~both.eligible,KEY],on=KEY,validate='one_to_one')
    comparison(excluded, read(source/'recent_exclusions.csv'), KEY, [])
    assert len(accepted) == 1046 and len(common_recurrent) == 321
    actual.to_csv(out/'recomputed_recurrence.csv', index=False)
    return {'development_city_count':524, 'development_units':len(actual), 'development_recurrent':len(recurrent),
            'both_recent_seasons_eligible':len(accepted), 'recurrent_eligible':len(common_recurrent),
            'recurrent_mfad_share':float(share), 'maximum_mfad_abs_error':max(error,map_error),
            'maximum_calendar_area_fraction_abs_error':area_error}


def verify_frozen_indices():
    pair_dir = INPUTS/'matching'
    selected = read(pair_dir/'selected_pairs.csv')
    shared = read(pair_dir/'common_fire_seasons.csv.gz')
    all_landscapes = (shared.loc[shared.pathway.eq('All landscapes')]
                      .groupby('pair_id',as_index=False).agg(common_seasons=('year','size')))
    comparison(all_landscapes, selected, ['pair_id'], [], ['common_seasons'])
    assert len(selected) == 302 and selected.primary_eligible.all()
    weather = read(INPUTS/'weather/calendar_scenarios.csv.gz')
    assert weather.scenario.nunique() == 500 and not weather.duplicated(['scenario','tile']).any()
    air = INPUTS/'air_quality'
    receivers = read(air/'fixed_receivers.csv')
    grid = read(air/'receiver_grid_support.csv')
    comparison(receivers, grid, ['city_id'], [])
    assert len(grid) == 12
    for weights in ('era_lat_weights','era_lon_weights'):
        np.testing.assert_allclose(grid[weights].map(lambda text: sum(json.loads(text))), 1, rtol=0, atol=ATOL)
    return {'matched_pairs':len(selected),'weather_scenarios':int(weather.scenario.nunique()),'daily_receivers':len(grid)}


def replay_propensity(out):
    counts = read(INPUTS/'annual/early_later_counts.csv')
    assert len(counts) == 1048 and not counts.duplicated(KEY).any()
    np.testing.assert_array_equal(counts.group.eq('Early recurrent'), counts.R.ge(5))
    rows = []
    for prior, a, b in PRIORS:
        _, mean, probability = predict(counts.R, a, b)
        for group in GROUPS:
            take = np.ones(len(counts), dtype=bool) if group == 'All' else counts.group.eq(group).to_numpy()
            later = counts.later_annual_years.to_numpy()[take]
            observed = int((later >= 5).sum())
            expected = float(probability[take].sum())
            rows.append(dict(prior=prior, group=group, n_units=int(take.sum()), observed_later_recurrent_units=observed,
                             expected_later_recurrent_units=expected, observed_minus_expected_recurrent_units=observed-expected,
                             observed_mean_later_years=float(later.mean()), expected_mean_later_years=float(mean[take].mean())))
    result = pd.DataFrame(rows)
    frozen = read(ROOT/'source_data/supplementary_tables/TableS3/group_summary.csv')
    error = comparison(result, frozen, ['prior','group'], result.columns[4:], ['n_units','observed_later_recurrent_units'])
    result.to_csv(out/'recomputed_propensity.csv', index=False)
    return {'summary_rows':len(result), 'maximum_absolute_error':error}


def replay_administrative(out):
    source = INPUTS/'administrative'
    focal = read(source/'focal_units.csv')
    assert len(focal) == 274 and focal.city_id.nunique() == 166 and not focal.duplicated(KEY).any()
    members = read(source/'historical_members.csv.gz')
    budget = read(source/'historical_budgets.csv.gz')
    named = read(source/'recent_named_adm2.csv.gz')
    balances = read(source/'recent_adm2_balance.csv')
    results = []
    for period in ['2023','2024','2023-2024']:
        years = [int(year) for year in period.split('-')]
        results.append(evaluate_portfolios(named[named.year.isin(years)], balances[balances.year.isin(years)], members, budget, period))
    evaluated = pd.concat(results, ignore_index=True)
    summary, paired = summary_tables(evaluated)
    reference = ROOT/'source_data/supplementary_tables/TableS9'
    expected = read(reference/'recent_portfolio_summary.csv')
    expected_pair = read(reference/'recent_paired_descriptive_comparison.csv')
    summary_error = comparison(summary, expected, ['period','scheme','method'], summary.columns[7:], summary.columns[3:7])
    pair_error = comparison(paired, expected_pair, ['period','scheme'], ['mean_city_difference','median_city_difference'],
                            ['focal_cities','defined_pairs','positive_cities','tied_cities','negative_cities'])
    summary.to_csv(out/'recomputed_portfolio_summary.csv', index=False)
    paired.to_csv(out/'recomputed_portfolio_pairs.csv', index=False)
    return {'focal_units':len(focal), 'focal_cities':int(focal.city_id.nunique()), 'summary_rows':len(summary),
            'paired_rows':len(paired), 'maximum_absolute_error':max(summary_error,pair_error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/checkpoint_replay')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = {'status':'PASS', 'absolute_tolerance':ATOL, 'verified_input_files':validate_manifest(), 'index_checks':verify_frozen_indices(),
               'annual':replay_annual(args.output), 'stable_propensity':replay_propensity(args.output),
               'recent_administrative':replay_administrative(args.output)}
    report = json.dumps(results, indent=2, allow_nan=False)
    (args.output/'verification.json').write_text(report+'\n',encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
