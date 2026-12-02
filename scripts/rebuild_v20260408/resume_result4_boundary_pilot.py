"""Adopt only reviewed exceptions/workcopy; resume core and 2003 point QA."""
from datetime import datetime, timezone
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from audit_result4_boundary_pilot import ROOT, BASE, BOUND, sha, classify_points

PRIOR = BASE / '36_result4_boundary_pilot/run_v2_large_feature'
TRIAL = BASE / '37_result4_boundary_resolution_trial'
OUT = BASE / '38_result4_boundary_adopted_pilot'
SPEC = ROOT / "inputs/checkpoints/result4_boundary_adoption_amendment_20261020.md"
KEY = ['city_id', 'zone']


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                      allow_nan=False), encoding='utf-8')


def known_country_conflicts(frame):
    known = frame.loc[frame.status.str.startswith('UNIQUE_')]
    return known.groupby('point_index').iso3.nunique().loc[lambda x: x > 1].index.tolist()


def initialize():
    assert not OUT.exists(), 'Preserve each adopted-pilot run'
    verification = json.loads((TRIAL / 'metadata_case_addendum/independent_verification.json').read_text(encoding='utf-8'))
    assert verification['exact_local_matches'] == 6 and verification['geometry_trial']['methods_topologically_equal']
    previous = json.loads((TRIAL / 'analysis_contract.json').read_text(encoding='utf-8'))
    protected = dict(previous['protected_files'])
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    for manifest in [TRIAL / 'delivery_manifest.json', TRIAL / 'metadata_case_addendum/delivery_manifest.json']:
        for name, expected in json.loads(manifest.read_text(encoding='utf-8')).items():
            assert sha(ROOT / name) == expected, name
    extra = [SPEC, Path(__file__)] + [p for p in TRIAL.rglob('*') if p.is_file()]
    protected.update({str(p.relative_to(ROOT)): sha(p) for p in extra})
    OUT.mkdir()
    save('analysis_contract.json', dict(status='AUTHOR_ACCEPTED_LIMITED_ADOPTION_BEFORE_ASSIGNMENT',
        created_at_utc=datetime.now(timezone.utc).isoformat(), protected_files=protected,
        authorization='可以继续推进 after the explicit local-workcopy adoption proposal',
        specification=str(SPEC.relative_to(ROOT)), scope='166 core points, then at most ten 2003 events per city',
        forbidden=['2023/24 admin outcomes', 'historical portfolio selection', 'new repairs',
                   'new downloads', 'PM values', 'models', 'formal Word/Methods changes']))
    verified = pd.read_csv(TRIAL / 'metadata_case_addendum/verified_official_local_comparison.csv')
    old_audit = pd.read_csv(PRIOR / 'boundary_geometry_audit.csv')
    exceptions = []
    for row in verified.itertuples(index=False):
        path = BOUND / row.iso3 / f'geoBoundaries-{row.iso3}-{row.level}.geojson'
        metadata = path.with_name(f'geoBoundaries-{row.iso3}-{row.level}-metadata.json')
        meta = json.loads(metadata.read_text(encoding='utf-8'))
        assert sha(path) == row.local_sha256 == row.official_lfs_sha256
        assert meta['boundaryID'] == row.boundary_id and int(meta['admUnitCount']) == row.official_metadata_features
        check = old_audit.loc[old_audit.iso3.eq(row.iso3) & old_audit.level.eq(row.level)].iloc[0]
        assert check['rows'] == row.raw_json_features and not check.metadata_rows_match
        assert check.blank_ids == check.duplicate_ids == check.group_mismatch == check.type_mismatch == 0
        exceptions.append(dict(iso3=row.iso3, level=row.level, boundary_id=row.boundary_id,
            original_sha256=sha(path), metadata_sha256=sha(metadata), actual_count=int(check['rows']),
            metadata_count=int(meta['admUnitCount']), resolution='PUBLISHED_COUNT_DISCREPANCY_VERIFIED'))
    assert len(exceptions) == 6
    pd.DataFrame(exceptions).to_csv(OUT / 'adopted_count_exception_receipt.csv', index=False)
    trial_objects = pd.read_parquet(TRIAL / 'hcm_trial_geometries.parquet')
    working = trial_objects.loc[trial_objects.variant.eq('linework')].copy()
    assert len(working) == 1
    geometry = shapely.from_wkb(working.wkb.iloc[0])
    assert geometry.is_valid and geometry.geom_type == 'MultiPolygon' and len(geometry.geoms) == 2
    working['iso3'], working['level'], working['shape_id'] = 'VNM', 'ADM1', '63759600B80663352659785'
    working['use'] = 'Projected area operations only; original WGS84 point assignment unchanged'
    working.to_parquet(OUT / 'hcm_projected_workcopy.parquet', index=False)
    save('adoption_receipt.json', dict(author_accepted=True, count_exceptions=exceptions,
        projected_workcopy=dict(iso3='VNM', level='ADM1', shape_id='63759600B80663352659785',
            source=str((TRIAL / 'hcm_trial_geometries.parquet').relative_to(ROOT)),
            source_sha256=sha(TRIAL / 'hcm_trial_geometries.parquet'), variant='linework',
            all_components_retained=True, use='AREA_OPERATIONS_ONLY', actually_used_for_area_calculations=False),
        point_assignment='UNCHANGED_ORIGINAL_WGS84', old_STOP_records_unchanged=True))
    return protected


def load_working_boundaries():
    catalog = pd.read_csv(PRIOR / 'candidate_feature_catalog.csv')
    layers = {level: [] for level in ['ADM0', 'ADM1', 'ADM2']}
    for (iso, level), group in catalog.groupby(['iso3', 'shapeType'], sort=True):
        path = BOUND / iso / f'geoBoundaries-{iso}-{level}.geojson'
        frame = gpd.read_file(path, columns=['shapeID', 'shapeName', 'shapeGroup', 'shapeType'])
        chosen = frame.iloc[group.source_row.astype(int)].copy()
        assert chosen.shapeID.tolist() == group.shapeID.tolist(), (iso, level)
        assert chosen.crs.to_epsg() == 4326 and chosen.is_valid.all() and not chosen.is_empty.any()
        chosen['source_row'] = group.source_row.to_numpy()
        chosen['iso3'] = iso
        chosen['admin_id'] = iso + ':' + level + ':' + chosen.shapeID.astype(str)
        layers[level].append(chosen)
        print(json.dumps(dict(iso3=iso, level=level, reused_rows=len(chosen))), flush=True)
    output = {}
    for level, frames in layers.items():
        output[level] = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=4326)
        assert not output[level].admin_id.duplicated().any()
        output[level].to_parquet(OUT / f'candidate_boundaries_{level}.parquet', index=False)
    return output


def assignments(points, polygons):
    tables = []
    for level, frame in polygons.items():
        table = classify_points(points, frame)
        table['city_id'] = points.city_id.to_numpy()
        if 'fire_ID' in points:
            table['fire_ID'] = points.fire_ID.to_numpy()
        table['level'] = level
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def main():
    protected = initialize()
    target = pd.read_csv(PRIOR / 'focal_registry.csv')
    core = gpd.read_parquet(PRIOR / 'city_core_points.parquet')
    assert len(target) == 274 and core.city_id.nunique() == len(core) == 166
    target.to_csv(OUT / 'focal_registry.csv', index=False)
    polygons = load_working_boundaries()
    assigned = assignments(core, polygons)
    assigned.to_csv(OUT / 'core_assignments.csv', index=False)
    blockers = []
    failures = assigned.loc[~assigned.status.str.startswith('UNIQUE_')]
    if len(failures):
        blockers.append(dict(reason='CORE_UNKNOWN_OR_AMBIGUOUS', rows=len(failures)))
    conflicts = known_country_conflicts(assigned)
    if conflicts:
        blockers.append(dict(reason='CORE_CROSS_LEVEL_ISO_CONFLICT', points=conflicts))
    country = pd.read_csv(BASE / '35_result4_readiness/country_iso_crosswalk_resolved.csv')
    expected = target[['city_id', 'country']].drop_duplicates().merge(country[['country', 'iso3']], on='country', validate='many_to_one')
    primary = assigned.loc[assigned.level.eq('ADM0') & assigned.status.str.startswith('UNIQUE_')]
    check = primary.merge(expected, on='city_id', validate='one_to_one', suffixes=('_assigned', '_expected'))
    check.to_csv(OUT / 'core_country_check.csv', index=False)
    mismatches = check.loc[check.iso3_assigned.ne(check.iso3_expected)]
    if len(mismatches):
        blockers.append(dict(reason='CORE_COUNTRY_DIFFERS_FROM_FIXED_COUNTRY', city_ids=mismatches.city_id.astype(int).tolist()))
    core_details = failures.merge(target[['city_id', 'city_name', 'country']].drop_duplicates(), on='city_id', validate='many_to_one')
    core_details.to_csv(OUT / 'core_unresolved.csv', index=False)
    pilot_read = not blockers
    pilot = None
    if pilot_read:
        raw = gpd.read_parquet(BASE / '01_smoke_2003/matched_events_2003.parquet')
        links = raw.merge(target[KEY], on=KEY, validate='many_to_one')
        assert links.year.eq(2003).all() and links['size'].gt(0).all()
        consistent = links.groupby(['year', 'city_id', 'fire_ID'])[['size', 'lat', 'lon']].nunique()
        assert consistent.eq(1).all().all()
        unique = links.drop_duplicates(['year', 'city_id', 'fire_ID']).sort_values(['city_id', 'fire_ID'])
        points = unique.groupby('city_id', sort=True).head(10).reset_index(drop=True)
        assert points.crs.to_epsg() == 4326 and points.geometry.geom_type.eq('Point').all()
        assert np.allclose(points.geometry.x, points.lon, atol=1e-10, rtol=0)
        assert np.allclose(points.geometry.y, points.lat, atol=1e-10, rtol=0)
        points.to_parquet(OUT / 'source_point_pilot_2003.parquet', index=False)
        counts = target[['city_id', 'city_name', 'country']].drop_duplicates().copy()
        counts['available_2003_events'] = counts.city_id.map(unique.groupby('city_id').size()).fillna(0).astype(int)
        counts['sampled_2003_events'] = counts.city_id.map(points.groupby('city_id').size()).fillna(0).astype(int)
        counts.to_csv(OUT / 'pilot_city_coverage.csv', index=False)
        pilot = assignments(points, polygons)
        pilot.to_csv(OUT / 'pilot_assignments.csv', index=False)
        unknown = pilot.loc[~pilot.status.str.startswith('UNIQUE_')]
        unknown.merge(points[['city_id', 'fire_ID', 'lon', 'lat', 'size']], on=['city_id', 'fire_ID'],
                      validate='many_to_one').to_csv(OUT / 'pilot_unresolved.csv', index=False)
        if pilot.status.eq('AMBIGUOUS').any():
            blockers.append(dict(reason='PILOT_AMBIGUOUS', rows=int(pilot.status.eq('AMBIGUOUS').sum())))
        conflicts = known_country_conflicts(pilot)
        if conflicts:
            blockers.append(dict(reason='PILOT_CROSS_LEVEL_ISO_CONFLICT', points=conflicts))
    for name, expected_sha in protected.items():
        assert sha(ROOT / name) == expected_sha, name
    summary = dict(status='ADOPTED_B1_STOP_NEW_ASSIGNMENT_ISSUE' if blockers else 'ADOPTED_B1_PILOT_PASS_COVERAGE_NOT_CERTIFIED',
        completed_at_utc=datetime.now(timezone.utc).isoformat(), count_exceptions_adopted=6,
        projected_workcopies_adopted=1, source_originals_modified=0,
        point_geometry_repairs=0, focal_units=274, focal_cities=166,
        core_status_by_level=assigned.groupby(['level', 'status']).size().reset_index(name='rows').to_dict('records'),
        blockers=blockers, source_point_pilot_read=pilot_read,
        pilot_status_by_level=pilot.groupby(['level', 'status']).size().reset_index(name='rows').to_dict('records') if pilot is not None else [],
        protected_files_unchanged=len(protected), holdout_administrative_outcomes_read=False,
        portfolio_selected=False, pm_values_read=False, downloads=0)
    save('summary.json', summary)
    save('delivery_manifest.json', {str(p.relative_to(ROOT)): sha(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
