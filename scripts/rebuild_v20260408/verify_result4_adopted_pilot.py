"""Independently enumerate covers candidates; rebuild the frozen 2003 sample."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/rebuild_v20260408'
OUT = BASE / '38_result4_boundary_adopted_pilot'
PRIOR = BASE / '36_result4_boundary_pilot/run_v2_large_feature'
KEY = ['city_id', 'zone']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def independently_check(points, saved, boundaries):
    checked = 0
    for level, polygons in boundaries.items():
        bounds = polygons.geometry.bounds.to_numpy()
        table = saved.loc[saved.level.eq(level)].set_index('point_index')
        assert len(table) == len(points) and table.index.is_unique
        for i, point in enumerate(points.geometry):
            possible = np.flatnonzero((bounds[:, 0] <= point.x) & (bounds[:, 2] >= point.x) &
                                      (bounds[:, 1] <= point.y) & (bounds[:, 3] >= point.y))
            hits = [int(j) for j in possible if polygons.geometry.iloc[j].covers(point)]
            ids = sorted(polygons.iloc[j].admin_id for j in hits)
            expected_status = ('UNKNOWN' if not hits else 'AMBIGUOUS' if len(hits) > 1
                               else 'UNIQUE_INTERIOR' if polygons.geometry.iloc[hits[0]].contains(point)
                               else 'UNIQUE_BOUNDARY')
            row = table.loc[i]
            actual_ids = sorted(str(row.candidate_ids).split('|')) if pd.notna(row.candidate_ids) and row.candidate_ids else []
            assert ids == actual_ids and row.status == expected_status and row.candidates == len(hits), (level, i)
            assert int(row.city_id) == int(points.city_id.iloc[i])
            if 'fire_ID' in points:
                assert int(row.fire_ID) == int(points.fire_ID.iloc[i])
            if len(hits) == 1:
                assert row.admin_id == ids[0] and row.iso3 == polygons.iso3.iloc[hits[0]]
            else:
                assert pd.isna(row.admin_id) and pd.isna(row.iso3)
            checked += 1
    return checked


def main():
    assert not (OUT / 'independent_verification.json').exists()
    summary = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    contract = json.loads((OUT / 'analysis_contract.json').read_text(encoding='utf-8'))
    for name, expected in contract['protected_files'].items():
        assert digest(ROOT / name) == expected, name
    manifest = json.loads((OUT / 'delivery_manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        assert digest(ROOT / name) == expected, name
    exceptions = pd.read_csv(OUT / 'adopted_count_exception_receipt.csv')
    official = pd.read_csv(BASE / '37_result4_boundary_resolution_trial/metadata_case_addendum/verified_official_local_comparison.csv')
    compare = exceptions.merge(official, on=['iso3', 'level'], validate='one_to_one')
    assert len(compare) == 6 and compare.original_sha256.eq(compare.official_lfs_sha256).all()
    assert compare.actual_count.eq(compare.raw_json_features).all()
    assert compare.metadata_count.eq(compare.official_metadata_features).all()
    work = pd.read_parquet(OUT / 'hcm_projected_workcopy.parquet')
    source = pd.read_parquet(BASE / '37_result4_boundary_resolution_trial/hcm_trial_geometries.parquet')
    assert len(work) == 1 and work.wkb.iloc[0] == source.loc[source.variant.eq('linework'), 'wkb'].iloc[0]
    geometry = shapely.from_wkb(work.wkb.iloc[0])
    assert geometry.is_valid and len(geometry.geoms) == 2
    target = pd.read_csv(OUT / 'focal_registry.csv')
    assert set(map(tuple, target[KEY].to_numpy())) == set(map(tuple, pd.read_csv(PRIOR / 'focal_registry.csv')[KEY].to_numpy()))
    catalog = pd.read_csv(PRIOR / 'candidate_feature_catalog.csv')
    boundaries = {level: gpd.read_parquet(OUT / f'candidate_boundaries_{level}.parquet') for level in ['ADM0', 'ADM1', 'ADM2']}
    for level, frame in boundaries.items():
        expected = catalog.loc[catalog.shapeType.eq(level)]
        assert set(frame.admin_id) == set(expected.admin_id) and not frame.admin_id.duplicated().any()
        assert frame.crs.to_epsg() == 4326 and frame.geometry.is_valid.all()
    core = gpd.read_parquet(PRIOR / 'city_core_points.parquet')
    core_assignments = pd.read_csv(OUT / 'core_assignments.csv')
    core_checks = independently_check(core, core_assignments, boundaries)
    assert core_checks == 498
    pilot_checks = 0
    sample_points = 0
    if summary['source_point_pilot_read']:
        raw = gpd.read_parquet(BASE / '01_smoke_2003/matched_events_2003.parquet')
        keys = set(map(tuple, target[KEY].to_numpy()))
        select = np.array([(cid, zone) in keys for cid, zone in raw[KEY].itertuples(index=False, name=None)])
        links = raw.loc[select].copy()
        unique = links.sort_values(['city_id', 'fire_ID']).drop_duplicates(['year', 'city_id', 'fire_ID'])
        position = unique.groupby('city_id').cumcount()
        expected = unique.loc[position < 10].reset_index(drop=True)
        points = gpd.read_parquet(OUT / 'source_point_pilot_2003.parquet')
        fields = ['year', 'city_id', 'fire_ID', 'size', 'lon', 'lat']
        pd.testing.assert_frame_equal(points[fields], expected[fields], check_dtype=False)
        assert shapely.equals_exact(points.geometry.to_numpy(), expected.geometry.to_numpy(), tolerance=0).all()
        assert not points.duplicated(['year', 'city_id', 'fire_ID']).any()
        coverage = pd.read_csv(OUT / 'pilot_city_coverage.csv').set_index('city_id')
        assert len(coverage) == 166 and set(coverage.index) == set(target.city_id)
        assert coverage.available_2003_events.equals(unique.groupby('city_id').size().reindex(coverage.index, fill_value=0).rename('available_2003_events'))
        assert np.array_equal(coverage.sampled_2003_events.to_numpy(), points.groupby('city_id').size().reindex(coverage.index, fill_value=0).to_numpy())
        pilot_checks = independently_check(points, pd.read_csv(OUT / 'pilot_assignments.csv'), boundaries)
        sample_points = len(points)
    result = dict(status='ADOPTED_PILOT_INDEPENDENT_VERIFICATION_PASS_NOT_GLOBAL_COVERAGE_CERTIFICATION',
        completed_at_utc=datetime.now(timezone.utc).isoformat(), production_status=summary['status'],
        core_point_level_checks=core_checks, pilot_point_level_checks=pilot_checks, source_sample_points=sample_points,
        count_exceptions_verified=6, projected_workcopy_verified=True,
        saved_candidate_geometry_count=sum(map(len, boundaries.values())),
        protected_files_unchanged=len(contract['protected_files']), delivery_files_verified=len(manifest),
        holdout_admin_outcomes_read=False, pm_values_read=False,
        unresolved_production_blockers=summary['blockers'])
    (OUT / 'independent_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'verification_addendum_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)): digest(p) for p in
        [OUT / 'independent_verification.json', Path(__file__)]}, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
