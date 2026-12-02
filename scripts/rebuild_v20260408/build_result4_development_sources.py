"""Development-only source attribution and prespecified historical portfolios."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from result4_administrative_core import attribute_all, coverage, history_prefixes

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/rebuild_v20260408'
PRIOR = BASE / '39_result4_source_pilot'
BOUND = BASE / '38_result4_boundary_adopted_pilot'
OUT = BASE / '40_result4_development_sources'
SPEC = ROOT / "inputs/checkpoints/result4_development_source_contract_20261020.md"
LEVELS = ['ADM0', 'ADM1', 'ADM2']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def source_path(year):
    return BASE / ('01_smoke_2003/matched_events_2003.parquet' if year == 2003 else
                   f'02_fig1a_development/years/matched_events_{year}.parquet')


def selected_points(year, target):
    raw = gpd.read_parquet(source_path(year))
    links = raw.merge(target[['city_id', 'zone']], on=['city_id', 'zone'], validate='many_to_one')
    assert links.year.eq(year).all() and links['size'].gt(0).all()
    assert np.isfinite(links[['size', 'lon', 'lat']].to_numpy()).all()
    assert links.crs.to_epsg() == 4326 and links.geometry.geom_type.eq('Point').all()
    assert np.allclose(links.geometry.x, links.lon, rtol=0, atol=1e-10)
    assert np.allclose(links.geometry.y, links.lat, rtol=0, atol=1e-10)
    links['_wkb'] = shapely.to_wkb(links.geometry.to_numpy())
    assert links.groupby(['city_id', 'fire_ID'])[['size', 'lon', 'lat', '_wkb']].nunique().eq(1).all().all()
    unique = links.drop_duplicates(['city_id', 'fire_ID']).sort_values(['city_id', 'fire_ID']).reset_index(drop=True)
    return unique[['year', 'city_id', 'fire_ID', 'lon', 'lat', 'size', 'geometry']], len(links)


def geometry_rank(target, boundaries):
    zones = pd.read_parquet(BASE / '25_result3_spatial_grid/analysis_zones.parquet')
    zones = zones.merge(target[['city_id', 'zone']], on=['city_id', 'zone'], validate='one_to_one')
    assert len(zones) == 274
    zones['geom'] = list(shapely.from_wkb(zones.projected_wkb.to_numpy()))
    domains = gpd.GeoDataFrame({'city_id': sorted(target.city_id.unique())}, geometry=[
        shapely.union_all(zones.loc[zones.city_id.eq(c), 'geom'].tolist()) for c in sorted(target.city_id.unique())], crs='ESRI:54009')
    polys = boundaries.to_crs('ESRI:54009').reset_index(drop=True)
    assert domains.geometry.is_valid.all() and polys.geometry.is_valid.all()
    pair = polys.sindex.query(domains.geometry, predicate='intersects')
    areas = shapely.area(shapely.intersection(domains.geometry.to_numpy()[pair[0]], polys.geometry.to_numpy()[pair[1]])) / 1e6
    keep = areas > 0
    result = pd.DataFrame(dict(city_id=domains.city_id.to_numpy()[pair[0][keep]],
        iso3=polys.iso3.to_numpy()[pair[1][keep]], admin_id=polys.admin_id.to_numpy()[pair[1][keep]],
        intersection_km2=areas[keep]))
    result = result.sort_values(['city_id', 'intersection_km2', 'iso3', 'admin_id'], ascending=[True, False, True, True])
    result['rank'] = result.groupby('city_id').cumcount() + 1
    return result


def main():
    assert not OUT.exists(), 'Preserve historical runs; do not overwrite'
    protected = json.loads((PRIOR / 'analysis_contract.json').read_text(encoding='utf-8'))['protected_files']
    for manifest in ['delivery_manifest.json', 'verification_addendum_manifest.json']:
        protected.update(json.loads((PRIOR / manifest).read_text(encoding='utf-8')))
    extras = [SPEC, Path(__file__), Path(__file__).with_name('result4_administrative_core.py'),
              Path(__file__).with_name('test_result4_administrative_core.py'),
              BASE / '04_fig1c_development/provenance.json']
    extras += [p for p in PRIOR.iterdir() if p.is_file()]
    extras += [BOUND / f'candidate_boundaries_{level}.parquet' for level in LEVELS]
    protected.update({str(p.relative_to(ROOT)): sha(p) for p in extras})
    old_hashes = json.loads((BASE / '04_fig1c_development/provenance.json').read_text(encoding='utf-8'))['event_cache_sha256']
    for year in range(2003, 2023):
        protected[str(source_path(year).relative_to(ROOT))] = old_hashes[str(year)]
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    OUT.mkdir()
    (OUT / 'years').mkdir()
    save('analysis_contract.json', dict(status='AUTHOR_ACCEPTED_LAYERWISE_POLICY_BEFORE_FULL_DEVELOPMENT_ATTRIBUTION',
        created_at_utc=datetime.now(timezone.utc).isoformat(), specification=str(SPEC.relative_to(ROOT)),
        protected_files=protected, years=list(range(2003, 2023)), future_administrative_outcomes_read=False,
        source_metric='ignition-attributed complete mapped event size, km2; deduplicated within city/year/event',
        undefined_policy='per-layer unresolved full amount; unique known ISO conflict unresolved at all levels',
        geometry_comparator='positive zone intersection area ranked ADM2; matched actual historical budget',
        next_gate='Independent development verification and historical named-list lock before recent administrative outcomes'))
    target = pd.read_csv(BOUND / 'focal_registry.csv')
    assert len(target) == 274 and target.city_id.nunique() == 166 and not target.duplicated(['city_id', 'zone']).any()
    target.to_csv(OUT / 'focal_registry.csv', index=False)
    cities = sorted(target.city_id.unique())
    boundaries = {level: gpd.read_parquet(BOUND / f'candidate_boundaries_{level}.parquet').reset_index(drop=True) for level in LEVELS}
    for level, polygons in boundaries.items():
        assert polygons.crs.to_epsg() == 4326 and polygons.admin_id.is_unique
        assert polygons.geometry.is_valid.all() and polygons.iso3.notna().all()
    pilot = gpd.read_parquet(PRIOR / 'source_point_pilot_2003.parquet').reset_index(drop=True)
    old = pd.read_csv(PRIOR / 'pilot_assignments.csv').fillna('')
    new = attribute_all(pilot, boundaries).fillna('')
    check = new.merge(old, on=['point_index', 'level'], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(check) == 4356
    assert check.raw_status.eq(check.status).all() and check.candidates_new.eq(check.candidates_old).all()
    assert check.raw_iso3.eq(check.iso3).all() and check.raw_admin_id.eq(check.admin_id).all()
    assert all(set(a.split('|')) == set(b.split('|')) for a, b in zip(check.candidate_ids_new, check.candidate_ids_old))
    save('pilot_parity.json', dict(status='PASS', point_layer_records=len(check), candidate_order='sets compared'))
    balances, named, reasons, year_stats, outside = [], [], [], [], []
    core = pd.read_csv(PRIOR / 'core_comparison_eligibility.csv').set_index(['city_id', 'level'])
    for year in range(2003, 2023):
        points, original_n = selected_points(year, target)
        points.to_parquet(OUT / f'years/points_{year}.parquet', index=False)
        assigned = attribute_all(points, boundaries)
        for col in ['city_id', 'fire_ID', 'size']:
            assigned[col] = points[col].to_numpy()[assigned.point_index]
        assigned['year'] = year
        assigned.to_parquet(OUT / f'years/assignments_{year}.parquet', index=False)
        for level in LEVELS:
            layer = assigned.loc[assigned.level.eq(level)]
            known = layer.loc[layer.effective_known]
            group = known.groupby(['city_id', 'raw_iso3', 'raw_admin_id'])['size'].agg(['sum', 'count']).reset_index()
            group = group.rename(columns={'raw_iso3': 'iso3', 'raw_admin_id': 'admin_id', 'sum': 'mapped_extent_km2', 'count': 'source_links'})
            group['year'], group['level'] = year, level
            named.append(group)
            reason = layer.groupby(['city_id', 'effective_reason'])['size'].agg(['sum', 'count']).reset_index()
            reason['year'], reason['level'] = year, level
            reasons.append(reason.rename(columns={'sum': 'mapped_extent_km2', 'count': 'source_links'}))
            for city in cities:
                rows = layer.loc[layer.city_id.eq(city)]
                known_rows = rows.loc[rows.effective_known]
                k = float(known_rows['size'].sum())
                u = float(rows.loc[~rows.effective_known, 'size'].sum())
                balances.append(dict(year=year, city_id=int(city), level=level, total_km2=float(rows['size'].sum()),
                    known_km2=k, unresolved_km2=u, source_links=len(rows), known_links=len(known_rows), unresolved_links=len(rows)-len(known_rows)))
                core_row = core.loc[(city, level)]
                defined = bool(core_row.core_comparison_defined)
                inside = float(known_rows.loc[known_rows.raw_admin_id.eq(core_row.admin_id), 'size'].sum()) if defined else np.nan
                outside.append(dict(year=year, city_id=int(city), level=level, core_comparison_defined=defined,
                    known_inside_km2=inside, known_outside_km2=k-inside if defined else np.nan,
                    unresolved_km2=u, total_km2=k+u))
        year_stats.append(dict(year=year, zone_links=original_n, city_event_links=len(points), removed_same_city_duplicates=original_n-len(points),
            cross_level_conflict_points=int(assigned.loc[assigned.cross_level_iso_conflict, 'point_index'].nunique())))
        print(f'{year}: {len(points)} city-event links; attribution complete', flush=True)
    balance = pd.DataFrame(balances)
    named = pd.concat(named, ignore_index=True)
    balance.to_csv(OUT / 'annual_balance.csv', index=False)
    named.to_parquet(OUT / 'annual_named_sources.parquet', index=False)
    pd.concat(reasons, ignore_index=True).to_csv(OUT / 'annual_reason_balance.csv', index=False)
    pd.DataFrame(outside).to_csv(OUT / 'annual_core_inside_outside.csv', index=False)
    pd.DataFrame(year_stats).to_csv(OUT / 'year_source_accounting.csv', index=False)
    history = named.loc[named.level.eq('ADM2')].groupby(['city_id', 'iso3', 'admin_id'], as_index=False).mapped_extent_km2.sum()
    history = history.sort_values(['city_id', 'mapped_extent_km2', 'iso3', 'admin_id'], ascending=[True, False, True, True])
    history['rank'] = history.groupby('city_id').cumcount()+1
    history.to_csv(OUT / 'historical_adm2_rank.csv', index=False)
    geometry = geometry_rank(target, boundaries['ADM2'])
    geometry.to_csv(OUT / 'geometric_adm2_rank.csv', index=False)
    members, portfolios = [], []
    for city in cities:
        h = history.loc[history.city_id.eq(city)]
        g = geometry.loc[geometry.city_id.eq(city)]
        b = balance.loc[balance.city_id.eq(city) & balance.level.eq('ADM2')]
        k, u = float(b.known_km2.sum()), float(b.unresolved_km2.sum())
        amounts = h.set_index('admin_id').mapped_extent_km2
        for scheme, selection in history_prefixes(h).items():
            n = len(selection)
            geo = g.iloc[:n]
            for method, selected in [('history', selection), ('geometry', geo)]:
                value = float(amounts.reindex(selected.admin_id).fillna(0).sum())
                defined = k > 0
                cov = coverage(value, k, u) if defined else {key: np.nan for key in coverage(0, 0, 0)}
                portfolios.append(dict(city_id=int(city), scheme=scheme, method=method, portfolio_defined=defined,
                    requested_k=int(scheme[1:]) if scheme.startswith('k') else np.nan,
                    historical_budget=n, actual_n=len(selected), equal_budget=len(geo)==n,
                    known_selected_km2=value, known_total_km2=k, unresolved_km2=u, **cov))
                for order, row in enumerate(selected.itertuples(), 1):
                    members.append(dict(city_id=int(city), scheme=scheme, method=method, selection_order=order,
                        iso3=row.iso3, admin_id=row.admin_id))
    pd.DataFrame(members).to_csv(OUT / 'historical_portfolio_members.csv', index=False)
    portfolio = pd.DataFrame(portfolios)
    portfolio.to_csv(OUT / 'historical_portfolio_coverage.csv', index=False)
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    totals = balance.groupby('level')[['total_km2', 'known_km2', 'unresolved_km2', 'source_links', 'unresolved_links']].sum()
    totals['unresolved_fraction'] = totals.unresolved_km2 / totals.total_km2
    save('summary.json', dict(status='DEVELOPMENT_COMPUTED_VERIFICATION_PENDING_NOT_LOCKED',
        completed_at_utc=datetime.now(timezone.utc).isoformat(), cities=166, units=274,
        unique_city_year_event_links=int(sum(r['city_event_links'] for r in year_stats)),
        known_iso_conflict_city_year_events=int(sum(r['cross_level_conflict_points'] for r in year_stats)),
        totals_by_level=totals.reset_index().to_dict('records'),
        q80_actual_n=portfolio.loc[portfolio.scheme.eq('q80') & portfolio.method.eq('history'), 'actual_n'].describe().to_dict(),
        unequal_budget_city_schemes=int(portfolio.loc[portfolio.method.eq('geometry'), 'equal_budget'].eq(False).sum()),
        protected_files_unchanged=len(protected), historical_results_are_in_sample=True,
        future_administrative_outcomes_read=False, full_event_footprint_companion_run=False))
    save('delivery_manifest.json', {str(p.relative_to(ROOT)): sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print((OUT / 'summary.json').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
