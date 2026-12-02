"""Fixed-list recent administrative coverage; no recent ranking or inference."""
from datetime import datetime, timezone
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from build_result4_development_sources import sha
from result4_administrative_core import attribute_all, coverage

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/rebuild_v20260408'
DEV = BASE / '40_result4_development_sources'
RECENT = BASE / '20_result2_recent_holdout'
BOUND = BASE / '38_result4_boundary_adopted_pilot'
OUT = BASE / '41_result4_recent_administrative'
SPEC = ROOT / "inputs/checkpoints/result4_recent_administrative_spec_20261020.md"
LEVELS = ['ADM0', 'ADM1', 'ADM2']


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def named_and_balances(assigned, cities, year):
    named = assigned.loc[assigned.effective_known].groupby(['city_id', 'level', 'raw_iso3', 'raw_admin_id'])['size'].agg(['sum', 'count']).reset_index()
    named = named.rename(columns={'raw_iso3': 'iso3', 'raw_admin_id': 'admin_id', 'sum': 'mapped_extent_km2', 'count': 'source_links'})
    named['year'] = year
    rows = []
    for city in cities:
        for level in LEVELS:
            x = assigned.loc[assigned.city_id.eq(city) & assigned.level.eq(level)]
            k = x.loc[x.effective_known]
            rows.append(dict(year=year, city_id=int(city), level=level, total_km2=float(x['size'].sum()),
                known_km2=float(k['size'].sum()), unresolved_km2=float(x.loc[~x.effective_known, 'size'].sum()),
                source_links=len(x), known_links=len(k), unresolved_links=len(x)-len(k)))
    return named, pd.DataFrame(rows)


def evaluate_portfolios(named, balances, members, historical, period):
    adm = named.loc[named.level.eq('ADM2')].groupby(['city_id', 'admin_id']).mapped_extent_km2.sum()
    amounts = adm.to_dict()
    totals = balances.loc[balances.level.eq('ADM2')].groupby('city_id')[['known_km2', 'unresolved_km2']].sum()
    groups = {key: x.admin_id.tolist() for key, x in members.groupby(['city_id', 'scheme', 'method'])}
    rows = []
    for h in historical.itertuples():
        ids = groups.get((h.city_id, h.scheme, h.method), [])
        assert len(ids) == h.actual_n and len(ids) == len(set(ids))
        k, u = totals.loc[h.city_id, ['known_km2', 'unresolved_km2']]
        value = sum(amounts.get((h.city_id, admin), 0.) for admin in ids)
        cov = coverage(value, k, u) if h.portfolio_defined else {key: np.nan for key in coverage(0, 0, 0)}
        rows.append(dict(city_id=h.city_id, period=period, scheme=h.scheme, method=h.method,
            portfolio_defined=h.portfolio_defined, historical_budget=h.historical_budget, actual_n=h.actual_n,
            equal_budget=h.equal_budget, known_selected_km2=value, known_total_km2=k, unresolved_km2=u,
            total_km2=k+u, **cov))
    return pd.DataFrame(rows)


def summary_tables(evaluations):
    rows, paired = [], []
    for (period, scheme, method), x in evaluations.groupby(['period', 'scheme', 'method']):
        valid = x.portfolio_defined & x.total_km2.gt(0)
        usable = x.loc[valid]
        total, known = usable.total_km2.sum(), usable.known_total_km2.sum()
        selected, unknown = usable.known_selected_km2.sum(), usable.unresolved_km2.sum()
        rows.append(dict(period=period, scheme=scheme, method=method, focal_cities=len(x),
            cities_with_defined_portfolio=int(x.portfolio_defined.sum()), active_cities=int(x.total_km2.gt(0).sum()),
            conditional_defined_cities=int(x.conditional_coverage.notna().sum()),
            mean_city_conditional=x.conditional_coverage.mean(), median_city_conditional=x.conditional_coverage.median(),
            median_city_lower=x.all_source_lower.median(), median_city_upper=x.all_source_upper.median(),
            pooled_conditional=selected/known if known>0 else np.nan,
            pooled_all_source_lower=selected/total if total>0 else np.nan,
            pooled_all_source_upper=(selected+unknown)/total if total>0 else np.nan))
    for (period, scheme), x in evaluations.groupby(['period', 'scheme']):
        h = x.loc[x.method.eq('history')].set_index('city_id')
        g = x.loc[x.method.eq('geometry')].set_index('city_id').reindex(h.index)
        assert np.array_equal(h.actual_n, g.actual_n) and h.equal_budget.all() and g.equal_budget.all()
        np.testing.assert_allclose(h.known_total_km2, g.known_total_km2)
        np.testing.assert_allclose(h.unresolved_km2, g.unresolved_km2)
        delta = h.conditional_coverage-g.conditional_coverage
        paired.append(dict(period=period, scheme=scheme, focal_cities=len(h), defined_pairs=int(delta.notna().sum()),
            mean_city_difference=delta.mean(), median_city_difference=delta.median(),
            positive_cities=int(delta.gt(1e-12).sum()), tied_cities=int(delta.abs().le(1e-12).sum()), negative_cities=int(delta.lt(-1e-12).sum())))
    return pd.DataFrame(rows), pd.DataFrame(paired)


def core_tables(named, balances, core):
    rows = []
    for (city, level), b in balances.groupby(['city_id', 'level']):
        c = core.loc[(city, level)]
        k, u = float(b.known_km2.sum()), float(b.unresolved_km2.sum())
        defined = bool(c.core_comparison_defined)
        n = named.loc[named.city_id.eq(city) & named.level.eq(level)]
        inside = float(n.loc[n.admin_id.eq(c.admin_id), 'mapped_extent_km2'].sum()) if defined else np.nan
        outside = k-inside if defined else np.nan
        cov = coverage(outside, k, u) if defined else {key: np.nan for key in coverage(0, 0, 0)}
        rows.append(dict(city_id=city, level=level, core_comparison_defined=defined, known_total_km2=k,
            unresolved_km2=u, total_km2=k+u, known_inside_km2=inside, known_outside_km2=outside,
            outside_conditional=cov['conditional_coverage'], outside_all_source_lower=cov['all_source_lower'],
            outside_all_source_upper=cov['all_source_upper']))
    return pd.DataFrame(rows)


def main():
    assert not OUT.exists(), 'Never overwrite a completed or partial research run'
    lock = json.loads((DEV / 'historical_portfolio_lock.json').read_text(encoding='utf-8'))
    assert lock['status'] == 'VERIFIED_DEVELOPMENT_LISTS_LOCKED_BEFORE_RECENT_ADMINISTRATIVE_OUTCOMES'
    protected = json.loads((DEV / 'analysis_contract.json').read_text(encoding='utf-8'))['protected_files']
    protected.update(lock['files'])
    extra = [DEV / 'historical_portfolio_lock.json', DEV / 'verification_addendum_manifest.json', DEV / 'review_package.md',
        SPEC, Path(__file__), Path(__file__).with_name('test_result4_recent_administrative.py'), RECENT / 'delivery_manifest.json', RECENT / 'evaluation_registry.csv']
    protected.update({str(p.relative_to(ROOT)): sha(p) for p in extra})
    recent_manifest = json.loads((RECENT / 'delivery_manifest.json').read_text(encoding='utf-8'))['files']
    for year in [2023, 2024]:
        name = str((RECENT / f'matched_events_{year}.parquet').relative_to(ROOT))
        protected[name] = recent_manifest[name]
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    OUT.mkdir()
    (OUT / 'years').mkdir()
    save('analysis_contract.json', dict(status='RECENT_ADMINISTRATIVE_RULES_LOCKED_BEFORE_OUTCOME_READ',
        created_at_utc=datetime.now(timezone.utc).isoformat(), historical_lock_utc=lock['created_at_utc'],
        specification=str(SPEC.relative_to(ROOT)), protected_files=protected,
        placement='Supplementary evidence; main text at most one or two sentences; Result2 integration undecided',
        periods=['2023', '2024', '2023-2024'], re_ranking=False, new_inference=False,
        descriptive_period='2003-2024', administrative_outcome_previously_read=False))
    target = pd.read_csv(DEV / 'focal_registry.csv')
    recent_eligible = pd.read_csv(RECENT / 'evaluation_registry.csv')
    assert target.merge(recent_eligible[['city_id', 'zone']], on=['city_id', 'zone'], validate='one_to_one').shape[0] == 274
    cities = sorted(target.city_id.unique())
    assert len(cities) == 166 and len(target) == 274
    target.to_csv(OUT / 'focal_registry.csv', index=False)
    boundaries = {level: gpd.read_parquet(BOUND / f'candidate_boundaries_{level}.parquet').reset_index(drop=True) for level in LEVELS}
    members = pd.read_csv(DEV / 'historical_portfolio_members.csv')
    historical = pd.read_csv(DEV / 'historical_portfolio_coverage.csv')
    core = pd.read_csv(BASE / '39_result4_source_pilot/core_comparison_eligibility.csv').set_index(['city_id', 'level'])
    named_parts, balance_parts, reasons, evaluations, year_counts = [], [], [], [], []
    for year in [2023, 2024]:
        raw = gpd.read_parquet(RECENT / f'matched_events_{year}.parquet')
        selected = raw.merge(target[['city_id', 'zone']], on=['city_id', 'zone'], validate='many_to_one')
        assert selected.year.eq(year).all() and selected['size'].gt(0).all() and selected.fire_ID.notna().all()
        assert np.isfinite(selected[['size', 'lon', 'lat']]).all().all()
        assert selected.crs.to_epsg() == 4326 and selected.geometry.geom_type.eq('Point').all()
        assert np.allclose(selected.geometry.x, selected.lon, atol=1e-10, rtol=0) and np.allclose(selected.geometry.y, selected.lat, atol=1e-10, rtol=0)
        selected['_wkb'] = shapely.to_wkb(selected.geometry.to_numpy())
        assert selected.groupby(['city_id', 'fire_ID'])[['size', 'lon', 'lat', '_wkb']].nunique().eq(1).all().all()
        points = selected.drop_duplicates(['city_id', 'fire_ID']).sort_values(['city_id', 'fire_ID']).reset_index(drop=True)
        points = points[['year', 'city_id', 'fire_ID', 'lon', 'lat', 'size', 'geometry']]
        points.to_parquet(OUT / f'years/points_{year}.parquet', index=False)
        assigned = attribute_all(points, boundaries)
        for col in ['city_id', 'fire_ID', 'size']:
            assigned[col] = points[col].to_numpy()[assigned.point_index]
        assigned['year'] = year
        assigned.to_parquet(OUT / f'years/assignments_{year}.parquet', index=False)
        named, balance = named_and_balances(assigned, cities, year)
        named_parts.append(named)
        balance_parts.append(balance)
        reason = assigned.groupby(['city_id', 'level', 'effective_reason'])['size'].agg(['sum', 'count']).reset_index().rename(columns={'sum': 'mapped_extent_km2', 'count': 'source_links'})
        reason['year'] = year
        reasons.append(reason)
        evaluations.append(evaluate_portfolios(named, balance, members, historical, str(year)))
        year_counts.append(dict(year=year, zone_links=len(selected), city_event_links=len(points),
            removed_same_city_duplicates=len(selected)-len(points), iso_conflict_points=int(assigned.loc[assigned.cross_level_iso_conflict, 'point_index'].nunique())))
        print(f'{year}: {len(points)} city-event links attributed; fixed-list evaluation complete', flush=True)
    named, balance = pd.concat(named_parts, ignore_index=True), pd.concat(balance_parts, ignore_index=True)
    evaluations.append(evaluate_portfolios(named, balance, members, historical, '2023-2024'))
    evaluated = pd.concat(evaluations, ignore_index=True)
    summary, paired = summary_tables(evaluated)
    named.to_parquet(OUT / 'recent_named_sources.parquet', index=False)
    balance.to_csv(OUT / 'recent_annual_balance.csv', index=False)
    pd.concat(reasons, ignore_index=True).to_csv(OUT / 'recent_reason_balance.csv', index=False)
    pd.DataFrame(year_counts).to_csv(OUT / 'recent_source_accounting.csv', index=False)
    evaluated.to_csv(OUT / 'recent_locked_portfolio_coverage.csv', index=False)
    summary.to_csv(OUT / 'recent_portfolio_summary.csv', index=False)
    paired.to_csv(OUT / 'recent_paired_descriptive_comparison.csv', index=False)
    full_balance = pd.concat([pd.read_csv(DEV / 'annual_balance.csv'), balance], ignore_index=True)
    full_named = pd.concat([pd.read_parquet(DEV / 'annual_named_sources.parquet'), named], ignore_index=True)
    full_balance.to_csv(OUT / 'full_2003_2024_annual_balance.csv', index=False)
    full_named.to_parquet(OUT / 'full_2003_2024_annual_named_sources.parquet', index=False)
    core_tables(full_named, full_balance, core).to_csv(OUT / 'full_2003_2024_core_sources.csv', index=False)
    full_rank = full_named.loc[full_named.level.eq('ADM2')].groupby(['city_id', 'iso3', 'admin_id'], as_index=False).mapped_extent_km2.sum()
    full_rank = full_rank.sort_values(['city_id', 'mapped_extent_km2', 'iso3', 'admin_id'], ascending=[True, False, True, True])
    full_rank['rank'] = full_rank.groupby('city_id').cumcount()+1
    full_rank['cumulative_known_fraction'] = full_rank.groupby('city_id').mapped_extent_km2.cumsum()/full_rank.groupby('city_id').mapped_extent_km2.transform('sum')
    full_rank.to_csv(OUT / 'full_2003_2024_adm2_rank_DESCRIPTIVE_ONLY.csv', index=False)
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    save('summary.json', dict(status='COMPUTED_INDEPENDENT_VERIFICATION_PENDING',
        completed_at_utc=datetime.now(timezone.utc).isoformat(), focal_cities=166, focal_units=274,
        recent_city_year_events=int(sum(r['city_event_links'] for r in year_counts)), recent_evaluation_rows=len(evaluated),
        full_city_year_level_rows=len(full_balance), protected_files_unchanged=len(protected),
        frozen_lists_changed=False, placement='SUPPLEMENTARY_NOT_MAIN_CLAIM',
        inference_added=False, full_footprints_or_pm_read=False))
    save('delivery_manifest.json', {str(p.relative_to(ROOT)): sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print((OUT / 'summary.json').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
