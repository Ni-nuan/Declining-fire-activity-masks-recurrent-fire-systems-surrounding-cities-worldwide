"""Author-adopted full-period 1mm allocation, with immediate independent checks."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import traceback

import geopandas as gpd
import numpy as np
import pandas as pd

from calibrate_result4_precision import sha, event_path, point_path
from result4_precision_production_core import prepare, allocate_events, LEVELS, REASONS, GRID, BUDGET
from verify_result4_precision_production import prepare_verification, verify_year, compare_frames

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/rebuild_v20260408'
SCOPE = BASE / '42_result4_footprint_scope'
CAL = BASE / '43_result4_areal_allocation/precision_calibration_20261021'
OUT = BASE / '43_result4_areal_allocation/run_v6_global_1mm'
SPEC = ROOT / "inputs/checkpoints/result4_precision_production_contract_20261021.md"
AMOUNTS = ['total_km2', 'known_km2', 'unresolved_km2', 'unknown_km2', 'ambiguous_km2', 'conflict_km2']


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def all_cities(table, cities, year):
    grid = pd.MultiIndex.from_product([cities, LEVELS], names=['city_id', 'level']).to_frame(index=False)
    result = grid.merge(table.drop(columns=['year']), on=['city_id', 'level'], how='left', validate='one_to_one').fillna(0)
    result['year'] = year
    return result


def produce_aggregates(ledger, categories, links, cities, year):
    merged = links[['city_id', 'fire_ID']].merge(ledger, on='fire_ID', validate='many_to_many')
    assert len(merged) == 3 * len(links)
    totals = merged.groupby(['city_id', 'level'])[['source_size'] + AMOUNTS[1:]].sum().reset_index().rename(columns={'source_size': 'total_km2'})
    totals['year'] = year
    annual = all_cities(totals, cities, year)
    positive = categories[~categories.key.isin(REASONS) & categories.allocated_km2.gt(0)].merge(
        links[['city_id', 'fire_ID']], on='fire_ID', validate='many_to_many')
    named = positive.groupby(['city_id', 'level', 'iso3', 'key']).allocated_km2.sum().reset_index().rename(
        columns={'key': 'admin_id', 'allocated_km2': 'mapped_extent_km2'})
    named['year'] = year
    return annual, named


def core_summary(annual, named, core):
    totals = annual.groupby(['city_id', 'level'])[AMOUNTS].sum()
    inside_lookup = named.groupby(['city_id', 'level', 'admin_id']).mapped_extent_km2.sum().to_dict()
    rows = []
    for (city, level), a in totals.iterrows():
        c = core.loc[city, level]
        known, unknown, total = a.known_km2, a.unresolved_km2, a.total_km2
        defined = bool(c.core_comparison_defined)
        inside = float(inside_lookup.get((city, level, c.admin_id), 0)) if defined else np.nan
        outside = known - inside if defined else np.nan
        rows.append(dict(city_id=city, level=level, core_comparison_defined=defined,
            known_total_km2=float(known), unresolved_km2=float(unknown), total_km2=float(total),
            known_inside_km2=inside, known_outside_km2=outside,
            outside_conditional=outside / known if defined and known > 0 else np.nan,
            outside_all_source_lower=outside / total if defined and total > 0 else np.nan,
            outside_all_source_upper=(outside + unknown) / total if defined and total > 0 else np.nan,
            numerical_residual_km2=float(known + unknown - total)))
    return pd.DataFrame(rows)


def independently_check_core(actual, annual, named, core):
    named_lookup = named.groupby(['city_id', 'level', 'admin_id']).mapped_extent_km2.agg(math.fsum).to_dict()
    for row in actual.itertuples():
        a = annual[annual.city_id.eq(row.city_id) & annual.level.eq(row.level)]
        total = math.fsum(a.total_km2)
        known = math.fsum(a.known_km2)
        unresolved = math.fsum(a.unresolved_km2)
        c = core.loc[row.city_id, row.level]
        assert row.core_comparison_defined == bool(c.core_comparison_defined)
        expected = [total, known, unresolved, known + unresolved - total]
        found = [row.total_km2, row.known_total_km2, row.unresolved_km2, row.numerical_residual_km2]
        np.testing.assert_allclose(found, expected, rtol=1e-11, atol=1e-8)
        assert abs(known + unresolved - total) <= BUDGET * total + 1e-8
        if row.core_comparison_defined:
            inside = named_lookup.get((row.city_id, row.level, c.admin_id), 0.)
            outside = known - inside
            np.testing.assert_allclose([row.known_inside_km2, row.known_outside_km2, row.outside_conditional,
                row.outside_all_source_lower, row.outside_all_source_upper],
                [inside, outside, outside / known if known > 0 else np.nan,
                 outside / total if total > 0 else np.nan, (outside + unresolved) / total if total > 0 else np.nan],
                rtol=1e-11, atol=1e-8, equal_nan=True)
        else:
            assert all(pd.isna(v) for v in [row.known_inside_km2, row.known_outside_km2, row.outside_conditional,
                                           row.outside_all_source_lower, row.outside_all_source_upper])


def trial_parity(overlay):
    sample = pd.read_csv(CAL / 'areal_operator_addendum/locked_sample.csv')
    events = pd.read_parquet(event_path(2003), filters=[('fire_ID', 'in', sample.fire_ID.tolist())],
        columns=['year', 'fire_ID', 'source_size', 'projected_wkb', 'projected_area_m2']).sort_values('fire_ID').reset_index(drop=True)
    ledger, actual, trace = allocate_events(events, overlay)
    wanted = pd.read_parquet(CAL / 'areal_operator_addendum/sample_allocations.parquet')
    wanted = wanted[wanted.grid_m.eq(GRID) & wanted.scheme.eq('per_polygon')]
    assert set(events.fire_ID) == set(sample.fire_ID) and len(events) == 41
    a = actual.set_index(['fire_ID', 'level', 'key']).area_m2
    b = wanted.set_index(['fire_ID', 'level', 'key']).area_m2
    assert set(a.index) == set(b.index)
    delta = (a - b).abs()
    area = events.set_index('fire_ID').projected_area_m2
    share = delta / delta.index.get_level_values('fire_ID').map(area)
    assert share.max() <= BUDGET and share.groupby(level=['fire_ID', 'level']).sum().max() <= BUDGET
    save(OUT / 'trial_parity.json', dict(status='PASS_PRODUCTION_ADAPTER_VS_FROZEN_CALIBRATION',
        events=41, grid_m=GRID, max_category_share=float(share.max()),
        max_l1_share=float(share.groupby(level=['fire_ID', 'level']).sum().max())))


def main():
    assert not OUT.exists(), 'Preserve every prior scientific run'
    contract = json.loads((CAL / 'areal_operator_addendum/analysis_contract.json').read_text())
    protected = dict(contract['protected_files'])
    for seal in [CAL / 'areal_operator_addendum/verification_seal.json', CAL / 'review_seal.json']:
        protected.update(json.loads(seal.read_text())['files'])
        protected[str(seal.relative_to(ROOT))] = sha(seal)
    sources = [Path(__file__), Path(__file__).with_name('result4_precision_production_core.py'),
               Path(__file__).with_name('verify_result4_precision_production.py'),
               Path(__file__).with_name('test_result4_precision_production.py'), SPEC]
    for path in sources:
        protected[str(path.relative_to(ROOT))] = sha(path)
    for key, value in protected.items():
        assert sha(ROOT / key) == value, key
    assert json.loads((CAL / 'areal_operator_addendum/independent_verification.json').read_text())['proposed_grid_m'] == GRID
    OUT.mkdir()
    (OUT / 'years').mkdir()
    (OUT / 'verification').mkdir()
    save(OUT / 'analysis_contract.json', dict(status='AUTHOR_ADOPTED_1MM_FULL_PRODUCTION',
        created_at_utc=datetime.now(timezone.utc).isoformat(), protected_files=protected,
        specification=str(SPEC.relative_to(ROOT)), grid_m=GRID, share_budget=BUDGET,
        source_denominator='Original full projected event area; city total original source size sum',
        no_renormalization=True, full_period=[2003, 2024], discovery_identity=[2003, 2022]))
    year = None
    try:
        boundary = {l: gpd.read_parquet(SCOPE / f'candidate_boundaries_{l}_projected.parquet').reset_index(drop=True) for l in LEVELS}
        overlay = prepare(boundary)
        trial_parity(overlay)
        print('41case production parity PASS; prepare independent working boundaries', flush=True)
        independent_boundaries = prepare_verification(SCOPE)
        registry = pd.read_csv(BASE / '40_result4_development_sources/focal_registry.csv')
        cities = sorted(registry.city_id.unique())
        assert len(cities) == 166 and len(registry) == 274
        registry.to_csv(OUT / 'focal_registry.csv', index=False)
        annuals, names, verified_annuals, verified_names, reports = [], [], [], [], []
        for year in range(2003, 2025):
            save(OUT / 'progress.json', dict(status='RUNNING', year=year, phase='ALLOCATION',
                completed_verified_years=[r['year'] for r in reports], updated_at_utc=datetime.now(timezone.utc).isoformat()))
            links = pd.read_parquet(point_path(year), columns=['year', 'city_id', 'fire_ID', 'size'])
            events = pd.read_parquet(event_path(year), filters=[('fire_ID', 'in', links.fire_ID.unique().tolist())],
                columns=['year', 'fire_ID', 'source_size', 'projected_wkb', 'projected_area_m2']).sort_values('fire_ID').reset_index(drop=True)
            assert events.fire_ID.is_unique and events.year.eq(year).all() and links.year.eq(year).all()
            assert not links.duplicated(['city_id', 'fire_ID']).any()
            check = links.merge(events[['fire_ID', 'source_size']], on='fire_ID', validate='many_to_one')
            assert len(check) == len(links) and check['size'].eq(check.source_size).all()
            ledger, categories, trace = allocate_events(events, overlay)
            paths = []
            for prefix, table in [('event_balance', ledger), ('event_categories', categories), ('lower_dimensional_trace', trace)]:
                path = OUT / f'years/{prefix}_{year}.parquet'
                table.to_parquet(path, index=False)
                paths.append(path)
            annual, named = produce_aggregates(ledger, categories, links, cities, year)
            annual.to_parquet(OUT / f'years/city_balance_{year}.parquet', index=False)
            named.to_parquet(OUT / f'years/named_sources_{year}.parquet', index=False)
            paths.extend([OUT / f'years/city_balance_{year}.parquet', OUT / f'years/named_sources_{year}.parquet'])
            before = {str(p.relative_to(ROOT)): sha(p) for p in paths}
            save(OUT / 'progress.json', dict(status='RUNNING', year=year, phase='INDEPENDENT_SPATIAL_VERIFICATION',
                completed_verified_years=[r['year'] for r in reports], updated_at_utc=datetime.now(timezone.utc).isoformat()))
            independent, independent_named, report = verify_year(year, events, links, independent_boundaries, OUT)
            independent = all_cities(independent, cities, year)
            compare_frames(pd.read_parquet(paths[-2]), independent, ['city_id', 'level', 'year'], AMOUNTS)
            compare_frames(pd.read_parquet(paths[-1]), independent_named,
                           ['city_id', 'level', 'iso3', 'admin_id', 'year'], ['mapped_extent_km2'])
            for key, value in before.items():
                assert sha(ROOT / key) == value, key
            report['files'] = before
            report['max_original_conservation_share'] = float((ledger.area_residual_m2.abs() / ledger.full_area_m2).max())
            save(OUT / f'verification/verified_{year}.json', report)
            annuals.append(annual); names.append(named)
            verified_annuals.append(independent); verified_names.append(independent_named); reports.append(report)
            print(f'{year}: {len(events)} events / {len(links)} links, allocation AND independent verification PASS', flush=True)
        assert sum(r['events'] for r in reports) == 563899
        assert sum(r['city_event_links'] for r in reports) == 631767
        annual, named = pd.concat(annuals, ignore_index=True), pd.concat(names, ignore_index=True)
        annual.to_csv(OUT / 'annual_areal_sources.csv', index=False)
        named.to_parquet(OUT / 'annual_named_areal_sources.parquet', index=False)
        pd.DataFrame([{k: v for k, v in r.items() if k != 'files'} for r in reports]).to_csv(OUT / 'annual_allocation_qa.csv', index=False)
        core = pd.read_csv(BASE / '39_result4_source_pilot/core_comparison_eligibility.csv').set_index(['city_id', 'level'])
        full = core_summary(annual, named, core)
        assert len(full) == 498
        full.to_csv(OUT / 'full_2003_2024_areal_core_sources.csv', index=False)
        independently_check_core(pd.read_csv(OUT / 'full_2003_2024_areal_core_sources.csv'),
                                 pd.concat(verified_annuals, ignore_index=True), pd.concat(verified_names, ignore_index=True), core)
        point = pd.read_csv(BASE / '41_result4_recent_administrative/full_2003_2024_core_sources.csv')
        comparison = point.merge(full, on=['city_id', 'level', 'core_comparison_defined'], suffixes=('_point', '_areal'), validate='one_to_one')
        np.testing.assert_allclose(comparison.total_km2_point, comparison.total_km2_areal, rtol=1e-12, atol=1e-8)
        comparison['outside_conditional_difference'] = comparison.outside_conditional_areal - comparison.outside_conditional_point
        comparison.to_csv(OUT / 'point_vs_areal_core_sources.csv', index=False)
        rows = []
        for method, table in [('point', point), ('areal', full)]:
            for level, r in table[table.core_comparison_defined].groupby('level'):
                known, outside, unresolved, total = map(math.fsum, [r.known_total_km2, r.known_outside_km2, r.unresolved_km2, r.total_km2])
                rows.append(dict(method=method, level=level, core_defined_cities=len(r),
                    conditional_defined_cities=int(r.outside_conditional.notna().sum()), pooled_outside_conditional=outside / known,
                    pooled_all_source_lower=outside / total, pooled_all_source_upper=(outside + unresolved) / total,
                    mean_city_outside=float(r.outside_conditional.mean()), median_city_outside=float(r.outside_conditional.median())))
        pd.DataFrame(rows).to_csv(OUT / 'point_vs_areal_summary.csv', index=False)
        for r in reports:
            for key, value in r['files'].items():
                assert sha(ROOT / key) == value, key
        for key, value in protected.items():
            assert sha(ROOT / key) == value, key
        save(OUT / 'independent_verification.json', dict(status='PASS_FULL_PERIOD_SPATIAL_ACCOUNTING_AND_CORE_SUMMARIES',
            events=563899, city_event_links=631767, verified_years=22, core_comparisons=498,
            protected_files_unchanged=len(protected), same_GEOS=True,
            point_results_changed=False, full_period_numeric_budget_pass=True))
        save(OUT / 'summary.json', dict(status='FULL_PERIOD_COMPUTED_AND_VERIFIED_AUTHOR_REVIEW_PENDING',
            completed_at_utc=datetime.now(timezone.utc).isoformat(), grid_m=GRID, share_budget=BUDGET,
            unique_year_events=563899, city_year_event_links=631767, focal_cities=166, focal_units=274,
            manuscript_edited=False, new_models=False))
        save(OUT / 'progress.json', dict(status='COMPLETE_VERIFIED_AUTHOR_REVIEW_PENDING', completed_verified_years=list(range(2003, 2025))))
        save(OUT / 'delivery_manifest.json', {str(p.relative_to(ROOT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
        print((OUT / 'summary.json').read_text(), flush=True)
    except Exception as exc:
        save(OUT / 'failure.json', dict(status='STOP_NO_AUTOMATIC_REPAIR_OR_RERUN', year=year,
            error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
