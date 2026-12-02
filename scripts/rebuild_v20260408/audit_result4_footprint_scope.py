"""Conservative complete-footprint candidate audit; no fire-area allocation."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from build_result4_development_sources import sha
from audit_result4_boundary_pilot import profile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/rebuild_v20260408'
OUT = BASE / '42_result4_footprint_scope'
PRIOR = BASE / '41_result4_recent_administrative'
BOUND = ROOT / 'data/raw/geoboundaries/gbOpen_current'
ADOPTED = BASE / '38_result4_boundary_adopted_pilot'
SPEC = ROOT / "inputs/checkpoints/result4_footprint_scope_spec_20261020.md"
LEVELS = ['ADM0', 'ADM1', 'ADM2']


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def candidate_positions(frame, envelopes):
    return np.unique(frame.sindex.query(envelopes.geometry)[1])


def point_path(year):
    parent = BASE / ('40_result4_development_sources' if year <= 2022 else '41_result4_recent_administrative')
    return parent / f'years/points_{year}.parquet'


def event_path(year):
    parent = BASE / ('24_result3_event_geometry_library' if year <= 2022 else '27_result3_recent_geometry')
    return parent / f'years/event_geometries_{year}.parquet'


def main():
    assert not OUT.exists(), 'Preserve each scope audit'
    protected = json.loads((PRIOR / 'analysis_contract.json').read_text(encoding='utf-8'))['protected_files']
    protected.update(json.loads((PRIOR / 'verified_output_seal.json').read_text(encoding='utf-8'))['files'])
    protected[str((PRIOR / 'verified_output_seal.json').relative_to(ROOT))] = sha(PRIOR / 'verified_output_seal.json')
    manifests = [BASE / '24_result3_event_geometry_library/analysis_freeze_manifest.json',
        BASE / '27_result3_recent_geometry/delivery_manifest.json', BASE / '27_result3_recent_geometry/delivery_addendum_manifest.json']
    for path in manifests:
        data = json.loads(path.read_text(encoding='utf-8'))
        protected.update(data.get('files', data))
        protected[str(path.relative_to(ROOT))] = sha(path)
    extras = [SPEC, Path(__file__), Path(__file__).with_name('test_result4_footprint_scope.py'), PRIOR / 'review_package.md']
    for path in extras:
        key = str(path.relative_to(ROOT))
        expected = protected.get(key, sha(path))
        assert sha(path) == expected, key
        protected[key] = expected
    for key, expected in protected.items():
        assert sha(ROOT / key) == expected, key
    assert 'PASS' in json.loads((BASE / '24_result3_event_geometry_library/independent_verification.json').read_text())['status']
    assert 'PASS' in json.loads((BASE / '27_result3_recent_geometry/independent_verification.json').read_text())['status']
    OUT.mkdir()
    (OUT / 'years').mkdir()
    save('analysis_contract.json', dict(status='PROSPECTIVE_COMPLETE_FOOTPRINT_CANDIDATE_SCOPE_AUDIT',
        created_at_utc=datetime.now(timezone.utc).isoformat(), protected_files=protected,
        specification=str(SPEC.relative_to(ROOT)), scope='Existing local42country files, full selected source footprints, no allocation',
        footprint_area_allocation=False, downloads=False, new_repairs=False))
    os.environ['OGR_GEOJSON_MAX_OBJ_SIZE'] = '0'
    boxes, year_stats = [], []
    for year in range(2003, 2025):
        links = pd.read_parquet(point_path(year), columns=['year', 'city_id', 'fire_ID', 'size'])
        needed = links.fire_ID.unique().tolist()
        events = pd.read_parquet(event_path(year), filters=[('fire_ID', 'in', needed)],
            columns=['year', 'fire_ID', 'source_size', 'wgs84_wkb', 'projected_wkb', 'projected_area_m2'])
        assert not events.duplicated(['year', 'fire_ID']).any() and set(events.fire_ID) == set(needed)
        assert events.year.eq(year).all() and links.year.eq(year).all()
        matched = links.merge(events[['year', 'fire_ID', 'source_size']], on=['year', 'fire_ID'], validate='many_to_one')
        assert len(matched) == len(links) and matched['size'].eq(matched.source_size).all()
        geo = shapely.from_wkb(events.wgs84_wkb.to_numpy())
        projected = shapely.from_wkb(events.projected_wkb.to_numpy())
        assert shapely.is_valid(geo).all() and shapely.is_valid(projected).all()
        bounds = shapely.bounds(geo)
        assert np.isfinite(bounds).all()
        np.testing.assert_allclose(shapely.area(projected), events.projected_area_m2, rtol=1e-12, atol=1e-6)
        event_boxes = events[['year', 'fire_ID', 'source_size', 'projected_area_m2']].copy()
        event_boxes[['xmin', 'ymin', 'xmax', 'ymax']] = bounds
        event_boxes.to_parquet(OUT / f'years/required_event_bounds_{year}.parquet', index=False)
        linked = links[['year', 'city_id', 'fire_ID']].merge(event_boxes, on=['year', 'fire_ID'], validate='many_to_one')
        boxes.append(linked.groupby('city_id').agg(xmin=('xmin', 'min'), ymin=('ymin', 'min'), xmax=('xmax', 'max'), ymax=('ymax', 'max')).reset_index())
        year_stats.append(dict(year=year, city_event_links=len(links), unique_events=len(events)))
        print(f'{year}: {len(events)} frozen full footprints matched to {len(links)} city links', flush=True)
    combined = pd.concat(boxes, ignore_index=True).groupby('city_id').agg(xmin=('xmin', 'min'), ymin=('ymin', 'min'), xmax=('xmax', 'max'), ymax=('ymax', 'max')).reset_index()
    assert len(combined) == 166
    envelopes = gpd.GeoDataFrame(combined, geometry=shapely.box(combined.xmin, combined.ymin, combined.xmax, combined.ymax), crs=4326)
    envelopes.to_parquet(OUT / 'full_source_city_envelopes.parquet', index=False)
    pd.DataFrame(year_stats).to_csv(OUT / 'source_geometry_accounting.csv', index=False)
    previous = {level: gpd.read_parquet(ADOPTED / f'candidate_boundaries_{level}.parquet') for level in LEVELS}
    exceptions = pd.read_csv(ADOPTED / 'adopted_count_exception_receipt.csv').set_index(['iso3', 'level'])
    hcm = pd.read_parquet(ADOPTED / 'hcm_projected_workcopy.parquet')
    inventories, audits, catalogs, problems, originals, projected_parts = [], [], [], [], {l: [] for l in LEVELS}, {l: [] for l in LEVELS}
    folders = sorted(p for p in BOUND.iterdir() if p.is_dir())
    assert len(folders) == 42
    for folder in folders:
        iso = folder.name
        for level in LEVELS:
            path = folder / f'geoBoundaries-{iso}-{level}.geojson'
            meta_path = folder / f'geoBoundaries-{iso}-{level}-metadata.json'
            assert str(path.relative_to(ROOT)) in protected and str(meta_path.relative_to(ROOT)) in protected
            info = pyogrio.read_info(path)
            fullbox = shapely.box(*info['total_bounds'])
            relevant_file = bool(shapely.intersects(fullbox, envelopes.geometry.to_numpy()).any())
            old_ids = set(previous[level].loc[previous[level].iso3.eq(iso), 'admin_id'])
            inventories.append(dict(iso3=iso, level=level, path=str(path.relative_to(ROOT)), rows=info['features'],
                xmin=info['total_bounds'][0], ymin=info['total_bounds'][1], xmax=info['total_bounds'][2], ymax=info['total_bounds'][3],
                intersects_full_footprint_envelope=relevant_file, contains_prior_candidates=bool(old_ids), inspected=relevant_file or bool(old_ids)))
            if not relevant_file and not old_ids:
                continue
            frame = gpd.read_file(path, columns=['shapeID', 'shapeName', 'shapeGroup', 'shapeType'])
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            record, issues, good = profile(frame, meta, iso, level)
            exception = False
            if not record['metadata_rows_match'] and (iso, level) in exceptions.index:
                receipt = exceptions.loc[(iso, level)]
                exception = sha(path) == receipt.original_sha256 and meta['boundaryID'] == receipt.boundary_id and len(frame) == receipt.actual_count and int(meta['admUnitCount']) == receipt.metadata_count
            identity_ok = record['identity_pass'] or (exception and record['metadata_identity_match'] and
                record['blank_ids'] == record['duplicate_ids'] == record['group_mismatch'] == record['type_mismatch'] == 0 and frame.crs.to_epsg() == 4326)
            frame['source_row'] = np.arange(len(frame))
            frame['iso3'] = iso
            frame['admin_id'] = iso + ':' + level + ':' + frame.shapeID.astype(str)
            positions = np.union1d(candidate_positions(frame, envelopes), np.flatnonzero(frame.admin_id.isin(old_ids)))
            chosen = frame.iloc[positions].copy()
            record.update(accepted_exact_count_exception=bool(exception), effective_identity_pass=bool(identity_ok),
                full_footprint_candidate_rows=len(chosen), additional_to_point_cache=int((~chosen.admin_id.isin(old_ids)).sum()))
            if not identity_ok or not record['finite_coordinates'] or not good[positions].all():
                problems.append(dict(iso3=iso, level=level, reason='IDENTITY_OR_RAW_CANDIDATE_GEOMETRY', rows=len(chosen)))
                audits.append(record)
                continue
            projected = chosen.to_crs('ESRI:54009')
            projected['projection_policy'] = 'UNCHANGED_DIRECT_PROJECTION'
            hcm_mask = projected.admin_id.eq('VNM:ADM1:63759600B80663352659785')
            if hcm_mask.any():
                projected.loc[hcm_mask, 'geometry'] = shapely.from_wkb(hcm.wkb.iloc[0])
                projected.loc[hcm_mask, 'projection_policy'] = 'EXACT_PREVIOUSLY_ADOPTED_HCM_WORKCOPY'
            bad_projected = ~projected.geometry.is_valid | projected.geometry.is_empty | ~projected.geom_type.isin(['Polygon', 'MultiPolygon'])
            record['projected_candidate_invalid'] = int(bad_projected.sum())
            record['projected_coordinates_finite'] = bool(np.isfinite(shapely.get_coordinates(projected.geometry.to_numpy())).all())
            if bad_projected.any() or not record['projected_coordinates_finite']:
                problems.append(dict(iso3=iso, level=level, reason='NEW_PROJECTED_CANDIDATE_GEOMETRY', rows=int(bad_projected.sum())))
            catalogs.append(chosen.drop(columns='geometry'))
            originals[level].append(chosen)
            projected_parts[level].append(projected)
            audits.append(record)
            print(f'{iso} {level}: {len(chosen)} candidates, +{record["additional_to_point_cache"]} vs point cache', flush=True)
    pd.DataFrame(inventories).to_csv(OUT / 'local_file_scope_inventory.csv', index=False)
    pd.DataFrame(audits).to_csv(OUT / 'candidate_geometry_audit.csv', index=False)
    catalog = pd.concat(catalogs, ignore_index=True)
    catalog.to_csv(OUT / 'candidate_feature_catalog.csv', index=False)
    old_all = set(pd.concat([x.admin_id for x in previous.values()]))
    catalog.loc[~catalog.admin_id.isin(old_all)].to_csv(OUT / 'additional_candidate_features.csv', index=False)
    overlaps, counts = [], []
    for level in LEVELS:
        wgs = gpd.GeoDataFrame(pd.concat(originals[level], ignore_index=True), crs=4326)
        prj = gpd.GeoDataFrame(pd.concat(projected_parts[level], ignore_index=True), crs='ESRI:54009')
        assert wgs.admin_id.is_unique and set(previous[level].admin_id) <= set(wgs.admin_id)
        wgs.to_parquet(OUT / f'candidate_boundaries_{level}_wgs84.parquet', index=False)
        prj.to_parquet(OUT / f'candidate_boundaries_{level}_projected.parquet', index=False)
        counts.append(dict(level=level, original=len(previous[level]), complete_footprint_candidates=len(wgs), added=len(wgs)-len(previous[level])))
        if problems:
            continue
        pairs = prj.sindex.query(prj.geometry, predicate='intersects')
        i, j = pairs[:, pairs[0] < pairs[1]]
        intersections = shapely.intersection(prj.geometry.to_numpy()[i], prj.geometry.to_numpy()[j])
        areas = shapely.area(intersections)
        for a, b, geom, area in zip(i[areas>0], j[areas>0], intersections[areas>0], areas[areas>0]):
            geographic_box = gpd.GeoSeries([geom], crs='ESRI:54009').to_crs(4326).iloc[0].envelope
            overlaps.append(dict(level=level, admin_id_a=prj.admin_id.iloc[a], admin_id_b=prj.admin_id.iloc[b],
                iso3_a=prj.iso3.iloc[a], iso3_b=prj.iso3.iloc[b], overlap_area_m2=float(area),
                bbox_intersects_source_envelope=bool(shapely.intersects(geographic_box, envelopes.geometry.to_numpy()).any())))
    pd.DataFrame(overlaps, columns=['level', 'admin_id_a', 'admin_id_b', 'iso3_a', 'iso3_b', 'overlap_area_m2', 'bbox_intersects_source_envelope']).to_csv(OUT / 'positive_boundary_overlap_pairs.csv', index=False)
    pd.DataFrame(problems, columns=['iso3', 'level', 'reason', 'rows']).to_csv(OUT / 'geometry_stop_issues.csv', index=False)
    for key, expected in protected.items():
        assert sha(ROOT / key) == expected, key
    save('summary.json', dict(status='SCOPE_COMPUTED_GEOMETRY_STOP' if problems else 'LOCAL_SCOPE_COMPUTED_VERIFICATION_PENDING',
        cities=166, city_year_event_links=int(sum(x['city_event_links'] for x in year_stats)),
        unique_year_event_keys=int(sum(x['unique_events'] for x in year_stats)),
        candidate_counts=counts, local_country_folders=len(folders), local_files=len(inventories),
        loaded_files=len(audits), positive_boundary_overlap_pairs=len(overlaps),
        positive_pairs_bbox_near_source=sum(x['bbox_intersects_source_envelope'] for x in overlaps),
        geometry_blockers=problems, footprint_allocation_run=False, protected_files_unchanged=len(protected),
        coverage_claim='Conservative candidate closure within current local files, not global administrative completeness or areal source allocation'))
    save('delivery_manifest.json', {str(p.relative_to(ROOT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    print((OUT / 'summary.json').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
