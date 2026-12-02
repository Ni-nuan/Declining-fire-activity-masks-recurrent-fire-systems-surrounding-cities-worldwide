"""B1: existing administrative geometry and development-only attribution pilot."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('OGR_GEOJSON_MAX_OBJ_SIZE', '0')

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/rebuild_v20260408'
READY = BASE / '35_result4_readiness'
OUT = BASE / '36_result4_boundary_pilot/run_v2_large_feature'
BOUND = ROOT / 'data/raw/geoboundaries/gbOpen_current'
SPEC = ROOT / "inputs/checkpoints/result4_boundary_pilot_spec_20261020.md"
GHSL = ROOT / 'data/interim/ghsl/GHS_UCDB_GLOBE_R2024A.gpkg'
LAYER = 'GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A'
KEY = ['city_id', 'zone']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                      allow_nan=False), encoding='utf-8')


def classify_points(points, polygons):
    """Multiple covering polygons always remain ambiguous, including edge ties."""
    pairs = polygons.sindex.query(points.geometry, predicate='intersects')
    hits = {i: [] for i in range(len(points))}
    for i, j in pairs.T:
        hits[int(i)].append(int(j))
    rows = []
    for i, point in enumerate(points.geometry):
        candidates = sorted(hits[i])
        within = [j for j in candidates if polygons.geometry.iloc[j].contains(point)]
        status = ('UNKNOWN' if not candidates else 'AMBIGUOUS' if len(candidates) > 1
                  else 'UNIQUE_INTERIOR' if within else 'UNIQUE_BOUNDARY')
        row = dict(point_index=i, status=status, candidates=len(candidates),
                   candidate_ids='|'.join(polygons.iloc[j].admin_id for j in candidates))
        if len(candidates) == 1:
            item = polygons.iloc[candidates[0]]
            row.update(iso3=item.iso3, shape_id=item.shapeID, admin_id=item.admin_id)
        rows.append(row)
    return pd.DataFrame(rows)


def profile(frame, meta, iso, level):
    required = ['shapeID', 'shapeGroup', 'shapeType', 'shapeName']
    assert set(required).issubset(frame.columns), (iso, level, frame.columns)
    geometry = frame.geometry.to_numpy()
    coordinates = shapely.get_coordinates(geometry)
    valid = shapely.is_valid(geometry)
    empty = shapely.is_empty(geometry) | shapely.is_missing(geometry)
    types = np.array([g.geom_type if g is not None else 'MISSING' for g in geometry])
    polygonal = np.isin(types, ['Polygon', 'MultiPolygon'])
    ids = frame.shapeID.fillna('').astype(str).str.strip()
    record = dict(iso3=iso, level=level, rows=len(frame), crs=str(frame.crs),
        invalid=int((~valid).sum()), empty=int(empty.sum()), nonpolygon=int((~polygonal).sum()),
        finite_coordinates=bool(np.isfinite(coordinates).all()),
        blank_ids=int(ids.eq('').sum()), duplicate_ids=int(ids.duplicated(keep=False).sum()),
        group_mismatch=int(frame.shapeGroup.ne(iso).sum()),
        type_mismatch=int(frame.shapeType.ne(level).sum()),
        metadata_rows=int(meta['admUnitCount']),
        metadata_rows_match=len(frame) == int(meta['admUnitCount']),
        metadata_identity_match=meta['boundaryISO'] == iso and meta['boundaryType'] == level)
    record['identity_pass'] = bool(record['blank_ids'] == record['duplicate_ids'] ==
        record['group_mismatch'] == record['type_mismatch'] == 0 and
        record['metadata_rows_match'] and record['metadata_identity_match'] and frame.crs.to_epsg() == 4326)
    issues = []
    for i in np.flatnonzero(~valid | empty | ~polygonal):
        issues.append(dict(iso3=iso, level=level, source_row=int(i), shape_id=str(frame.shapeID.iloc[i]),
                           geometry_type=types[i], reason=shapely.is_valid_reason(geometry[i])))
    return record, pd.DataFrame(issues), valid & ~empty & polygonal


def read_boundary(iso, level):
    stem = BOUND / iso / f'geoBoundaries-{iso}-{level}'
    frame = gpd.read_file(str(stem) + '.geojson')
    meta = json.loads(Path(str(stem) + '-metadata.json').read_text(encoding='utf-8'))
    record, issues, good = profile(frame, meta, iso, level)
    frame['source_row'] = np.arange(len(frame))
    frame['iso3'] = iso
    frame['admin_id'] = iso + ':' + level + ':' + frame.shapeID.astype(str)
    return frame, record, issues, good


def main():
    assert not OUT.exists(), 'Preserve earlier run; never overwrite B1'
    country = pd.read_csv(READY / 'country_iso_crosswalk_resolved.csv')
    fixed = pd.read_csv(READY / 'fixed_system_registry.csv')
    target = fixed.loc[fixed.eligible & fixed.country.isin(country.loc[country.selected_90pct, 'country'])].copy()
    assert len(target) == 274 and target.city_id.nunique() == 166 and not target.duplicated(KEY).any()
    paths = [SPEC, Path(__file__), GHSL, READY / 'fixed_system_registry.csv',
             READY / 'country_iso_crosswalk_resolved.csv',
             BASE / '25_result3_spatial_grid/analysis_zones.parquet',
             BASE / '01_smoke_2003/matched_events_2003.parquet',
             ROOT / "inputs/checkpoints/result4_administrative_spec_20261020.md",
             ROOT / "inputs/checkpoints/result4_method_literature_support_20261020.md",
             ROOT / 'Research_Reference_Workflow/Reference_Memory.xlsx',
             ROOT / 'inputs/checkpoints/original_manuscript.docx', ROOT / 'inputs/checkpoints/original_reviewer_list.docx']
    paths += sorted(BOUND.glob('*/*.geojson')) + sorted(BOUND.glob('*/*-metadata.json'))
    paths += sorted(p for p in READY.iterdir() if p.is_file())
    protected = {str(p.relative_to(ROOT)): sha(p) for p in dict.fromkeys(paths)}
    OUT.mkdir()
    save('analysis_contract.json', dict(status='PROSPECTIVE_B1_BEFORE_FORMAL_GEOMETRY_READ',
        created_at_utc=datetime.now(timezone.utc).isoformat(), protected_files=protected,
        scope='Existing boundary QA, focal core points, at most ten 2003 events per focal city',
        forbidden=['2023/2024 administrative outcomes', 'historical portfolio selection',
                   'PM values', 'models', 'downloads', 'geometry repair', 'formal Word edits'],
        schema_preflight='IND-ADM2 and PAK-ADM0 each one feature read before this contract; no assignments',
        software=dict(geopandas=gpd.__version__, shapely=shapely.__version__, pyogrio=pyogrio.__version__)))
    target.to_csv(OUT / 'focal_registry.csv', index=False)
    frozen = pd.read_parquet(BASE / '25_result3_spatial_grid/analysis_zones.parquet')
    selected = target[KEY].merge(frozen, on=KEY, validate='one_to_one')
    zones = gpd.GeoDataFrame(selected[KEY], geometry=shapely.from_wkb(selected.projected_wkb.to_numpy()), crs='ESRI:54009').to_crs(4326)
    city_ids = sorted(map(int, target.city_id.unique()))
    raw_id = next(f for f in pyogrio.read_info(GHSL, layer=LAYER)['fields'] if f.replace('\ufeff', '') == 'ID_UC_G0')
    core = gpd.read_file(GHSL, layer=LAYER, columns=[raw_id],
                         where=f'"{raw_id}" IN ({",".join(map(str, city_ids))})')
    core = core.rename(columns={raw_id: 'city_id'})
    core.city_id = pd.to_numeric(core.city_id).astype(int)
    assert set(core.city_id) == set(city_ids) and len(core) == len(city_ids)
    core = core.to_crs('ESRI:54009')
    core.geometry = core.geometry.centroid
    core = core.to_crs(4326).sort_values('city_id').reset_index(drop=True)
    core.to_parquet(OUT / 'city_core_points.parquet', index=False)
    search_geometries = np.concatenate([zones.geometry.to_numpy(), core.geometry.to_numpy()])
    records, issue_frames, blockers, layers = [], [], [], {f'ADM{k}': [] for k in range(3)}
    candidates = []
    focal_iso = set(country.loc[country.selected_90pct, 'iso3'])

    def audit_file(iso, level, national=False):
        frame, record, issues, good = read_boundary(iso, level)
        # Bounding-box selection deliberately includes suspect geometries before exact operations.
        positions = np.unique(frame.sindex.query(search_geometries)[1])
        bad_relevant = positions[~good[positions]]
        valid_positions = positions[good[positions]]
        relevant = frame.iloc[valid_positions].copy()
        record['bbox_relevant_rows'] = len(positions)
        record['invalid_or_nonpolygon_relevant_rows'] = len(bad_relevant)
        record['projected_invalid_relevant_rows'] = 0
        if len(relevant):
            projected = relevant.to_crs('ESRI:54009')
            projected_bad = ~projected.is_valid | projected.is_empty
            record['projected_invalid_relevant_rows'] = int(projected_bad.sum())
            assert np.isfinite(shapely.get_coordinates(projected.geometry.to_numpy())).all()
        if not record['identity_pass'] or len(bad_relevant) or record['projected_invalid_relevant_rows'] or not record['finite_coordinates']:
            blockers.append(dict(iso3=iso, level=level, reason='IDENTITY_OR_RELEVANT_GEOMETRY',
                                 bad_relevant_rows=len(bad_relevant), identity_pass=record['identity_pass']))
        records.append(record)
        if len(issues):
            issues['bbox_relevant'] = issues.source_row.isin(positions)
            issue_frames.append(issues)
        relevant = relevant.reset_index(drop=True)
        layers[level].append(relevant)
        if national:
            intersects = bool(len(relevant) and len(relevant.sindex.query(search_geometries, predicate='intersects')[1]))
            candidates.append(dict(iso3=iso, intersects_focal_zone_or_core=intersects,
                                   focal_country=iso in focal_iso, needed=intersects or iso in focal_iso))
        print(json.dumps({k: record[k] for k in ['iso3', 'level', 'rows', 'invalid', 'bbox_relevant_rows',
                                                'invalid_or_nonpolygon_relevant_rows']}), flush=True)

    for folder in sorted(BOUND.iterdir()):
        if folder.is_dir():
            audit_file(folder.name, 'ADM0', national=True)
    candidate_frame = pd.DataFrame(candidates)
    candidate_frame.to_csv(OUT / 'candidate_country_inventory.csv', index=False)
    for iso in candidate_frame.loc[candidate_frame.needed, 'iso3']:
        for level in ['ADM1', 'ADM2']:
            audit_file(iso, level)
    pd.DataFrame(records).to_csv(OUT / 'boundary_geometry_audit.csv', index=False)
    issue_table = pd.concat(issue_frames, ignore_index=True) if issue_frames else pd.DataFrame(
        columns=['iso3', 'level', 'source_row', 'shape_id', 'geometry_type', 'reason', 'bbox_relevant'])
    issue_table.to_csv(OUT / 'geometry_issues.csv', index=False)
    polygons = {level: gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=4326)
                for level, frames in layers.items()}
    catalog = pd.concat([f.drop(columns='geometry') for f in polygons.values()], ignore_index=True)
    catalog.to_csv(OUT / 'candidate_feature_catalog.csv', index=False)
    core_rows, pilot_rows = [], []
    if not blockers:
        for level, frame in polygons.items():
            assigned = classify_points(core, frame)
            assigned['city_id'] = core.city_id.to_numpy()
            assigned['level'] = level
            core_rows.append(assigned)
        core_result = pd.concat(core_rows, ignore_index=True)
        core_result.to_csv(OUT / 'core_assignments.csv', index=False)
        failures = core_result.loc[~core_result.status.str.startswith('UNIQUE_')]
        if len(failures):
            blockers.append(dict(reason='CORE_UNKNOWN_OR_AMBIGUOUS', rows=len(failures)))
    pilot_read = not blockers
    if pilot_read:
        points = gpd.read_parquet(BASE / '01_smoke_2003/matched_events_2003.parquet')
        points = points.merge(target[KEY], on=KEY, validate='many_to_one')
        assert points.year.eq(2003).all() and points['size'].gt(0).all()
        per_key = points.groupby(['year', 'city_id', 'fire_ID'])[['size', 'lat', 'lon']].nunique()
        assert per_key.eq(1).all().all(), 'Inconsistent city-event values before de-duplication'
        points = points.drop_duplicates(['year', 'city_id', 'fire_ID']).sort_values(['city_id', 'fire_ID'])
        points = points.groupby('city_id', sort=True).head(10).reset_index(drop=True)
        assert points.crs.to_epsg() == 4326 and points.geometry.geom_type.eq('Point').all()
        assert np.allclose(points.geometry.x, points.lon, atol=1e-10, rtol=0)
        assert np.allclose(points.geometry.y, points.lat, atol=1e-10, rtol=0)
        points.to_parquet(OUT / 'source_point_pilot_2003.parquet', index=False)
        for level, frame in polygons.items():
            assigned = classify_points(points, frame)
            assigned[['city_id', 'fire_ID']] = points[['city_id', 'fire_ID']].to_numpy()
            assigned['level'] = level
            pilot_rows.append(assigned)
        pilot = pd.concat(pilot_rows, ignore_index=True)
        pilot.to_csv(OUT / 'pilot_assignments.csv', index=False)
        if pilot.status.eq('AMBIGUOUS').any():
            blockers.append(dict(reason='PILOT_AMBIGUOUS', rows=int(pilot.status.eq('AMBIGUOUS').sum())))
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    summary = dict(status='B1_STOP_REQUIRES_RESOLUTION' if blockers else 'B1_LOCAL_QA_PASS_COVERAGE_NOT_CERTIFIED',
        completed_at_utc=datetime.now(timezone.utc).isoformat(), focal_units=len(target), focal_cities=len(city_ids),
        local_adm0_files=len(candidates), needed_local_countries=int(candidate_frame.needed.sum()),
        audited_files=len(records), geometry_issue_rows=len(issue_table), blockers=blockers,
        source_point_pilot_read=pilot_read, holdout_administrative_outcomes_read=False,
        unknown_is_foreign=False, geometry_repairs=0, downloads=0, pm_values_read=False,
        core_status_counts=pd.concat(core_rows).status.value_counts().to_dict() if core_rows else {},
        pilot_status_counts=pd.concat(pilot_rows).status.value_counts().to_dict() if pilot_rows else {},
        full_cross_border_coverage='NOT_CERTIFIED_BY_LOCAL_FILES_OR_PILOT',
        protected_files_unchanged=len(protected))
    save('summary.json', summary)
    save('delivery_manifest.json', {str(p.relative_to(ROOT)): sha(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
