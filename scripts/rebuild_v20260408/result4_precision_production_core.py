"""Production adapter for the frozen, calibrated 1mm areal operators."""
from itertools import combinations

import numpy as np
import pandas as pd
import shapely

from result4_precision_areal_core import allocate, LEVELS

GRID = .001
BUDGET = 1e-5
REASONS = ['UNCOVERED', 'MULTIPLE', 'CROSS_ISO']


def prepare(boundaries):
    layers = {}
    for level, frame in boundaries.items():
        assert frame.admin_id.is_unique
        original = frame.geometry.to_numpy()
        working = shapely.set_precision(original, GRID)
        assert shapely.is_valid(working).all()
        assert np.array_equal(shapely.get_num_geometries(original), shapely.get_num_geometries(working))
        assert (shapely.area(working) > 0).all()
        layers[level] = dict(frame=frame, working=working, tree=shapely.STRtree(working))
        print(f'{level}: 1mm working boundaries ready ({len(frame)})', flush=True)
    return layers


def allocate_events(events, layers):
    original = shapely.from_wkb(events.projected_wkb.to_numpy())
    working = shapely.set_precision(original, GRID)
    n = len(events)
    original_area = events.projected_area_m2.to_numpy()
    working_area = shapely.area(working)
    assert shapely.is_valid(working).all() and (working_area > 0).all()
    assert np.array_equal(shapely.get_num_geometries(original), shapely.get_num_geometries(working))
    np.testing.assert_allclose(shapely.area(original), original_area, rtol=1e-14, atol=1e-8)
    assert (abs(working_area - original_area) / original_area <= BUDGET).all()
    pairs, counts, country, partial = {}, {}, {}, set()
    for level, layer in layers.items():
        i, j = layer['tree'].query(working, predicate='intersects')
        covers = shapely.covers(layer['working'][j], working[i])
        partial.update(i[~covers].tolist())
        pairs[level] = (i, j)
        counts[level] = np.bincount(i, minlength=n)
        country[level] = np.full(n, '', dtype=object)
        one = counts[level][i] == 1
        country[level][i[one]] = layer['frame'].iso3.to_numpy()[j[one]]
    simple = np.ones(n, dtype=bool)
    simple[list(partial)] = False
    indices = np.flatnonzero(simple)
    conflict = np.zeros(n, dtype=bool)
    for a, b in combinations(LEVELS, 2):
        conflict |= (country[a] != '') & (country[b] != '') & (country[a] != country[b])
    tables = []
    for level, layer in layers.items():
        i, j = pairs[level]
        keep = simple[i]
        i, j = i[keep], j[keep]
        areas = working_area[i] * ((counts[level][i] == 1) & ~conflict[i])
        tables.append(pd.DataFrame(dict(event_index=i, level=level,
            key=layer['frame'].admin_id.to_numpy()[j], iso3=layer['frame'].iso3.to_numpy()[j], area_m2=areas,
            is_full_event=areas > 0, wkb=None, work_origin_x=0., work_origin_y=0.)))
        flags = [(counts[level][indices] == 0) & ~conflict[indices],
                 (counts[level][indices] > 1) & ~conflict[indices], conflict[indices]]
        for key, flag in zip(REASONS, flags):
            areas = working_area[indices] * flag
            tables.append(pd.DataFrame(dict(event_index=indices, level=level, key=key, iso3='', area_m2=areas,
                is_full_event=flag, wkb=None, work_origin_x=0., work_origin_y=0.)))
    rows, traces = [], []
    for ordinal, index in enumerate(sorted(partial), 1):
        source = original[index]
        x0, y0, x1, y1 = source.bounds
        origin = np.rint([(x0 + x1) / 2, (y0 + y1) / 2])
        event = shapely.transform(working[index], lambda xy: xy - origin)
        assert event.is_valid and event.area > 0
        assert shapely.get_num_geometries(event) == shapely.get_num_geometries(working[index])
        local = {}
        for level, layer in layers.items():
            hits = layer['tree'].query(shapely.box(x0 - .15, y0 - .15, x1 + .15, y1 + .15))
            moved = shapely.transform(layer['working'][hits], lambda xy: xy - origin)
            assert shapely.is_valid(moved).all()
            assert np.array_equal(shapely.get_num_geometries(moved), shapely.get_num_geometries(layer['working'][hits]))
            local[level] = [(str(layer['frame'].admin_id.iloc[j]), str(layer['frame'].iso3.iloc[j]), g)
                            for j, g in zip(hits, moved)]
        try:
            areas, geometry, partitions, trace = allocate(event, local, GRID, alternate=False)
            assert max(abs(x - event.area) for x in partitions.values()) / original_area[index] <= BUDGET
            assert max(abs(x - original_area[index]) for x in partitions.values()) / original_area[index] <= BUDGET
        except (AssertionError, shapely.errors.GEOSException) as exc:
            raise RuntimeError(f'fire_ID={int(events.fire_ID.iloc[index])}: {exc}') from exc
        iso = {(level, key): code for level in LEVELS for key, code, geom in local[level]}
        for (level, key), area in areas.items():
            rows.append(dict(event_index=index, level=level, key=key, iso3=iso.get((level, key), ''), area_m2=area,
                is_full_event=False, wkb=geometry[level, key].wkb,
                work_origin_x=float(origin[0]), work_origin_y=float(origin[1])))
        traces.extend(dict(event_index=index, work_origin_x=float(origin[0]), work_origin_y=float(origin[1]), **t) for t in trace)
        if ordinal % 500 == 0:
            print(f'  partial overlays {ordinal}/{len(partial)}', flush=True)
    if rows:
        tables.append(pd.DataFrame(rows))
    categories = pd.concat(tables, ignore_index=True)
    e = categories.event_index.to_numpy(dtype=int)
    categories['fire_ID'] = events.fire_ID.to_numpy()[e]
    categories['allocated_km2'] = events.source_size.to_numpy()[e] * categories.area_m2 / original_area[e]
    categories['year'] = int(events.year.iloc[0])
    assert not categories.duplicated(['fire_ID', 'level', 'key']).any()
    assert categories.area_m2.ge(0).all()
    ledger = pd.MultiIndex.from_product([range(n), LEVELS], names=['event_index', 'level']).to_frame(index=False)
    e = ledger.event_index.to_numpy(dtype=int)
    ledger['fire_ID'] = events.fire_ID.to_numpy()[e]
    ledger['source_size'] = events.source_size.to_numpy()[e]
    ledger['full_area_m2'] = original_area[e]
    ledger['working_area_m2'] = working_area[e]
    ledger['partial_overlay'] = ~simple[e]
    ledger['year'] = int(events.year.iloc[0])
    named = categories[~categories.key.isin(REASONS)].groupby(['event_index', 'level']).area_m2.sum()
    lookup = pd.MultiIndex.from_frame(ledger[['event_index', 'level']])
    ledger['known_area_m2'] = named.reindex(lookup, fill_value=0).to_numpy()
    for key, col in zip(REASONS, ['unknown', 'ambiguous', 'conflict']):
        part = categories[categories.key.eq(key)].set_index(['event_index', 'level']).area_m2
        ledger[col + '_area_m2'] = part.reindex(lookup).to_numpy()
    ledger['unresolved_area_m2'] = ledger[['unknown_area_m2', 'ambiguous_area_m2', 'conflict_area_m2']].sum(axis=1)
    total = ledger.known_area_m2 + ledger.unresolved_area_m2
    ledger['area_residual_m2'] = total - ledger.full_area_m2
    ledger['working_residual_m2'] = total - ledger.working_area_m2
    for col in ['known', 'unknown', 'ambiguous', 'conflict', 'unresolved']:
        ledger[col + '_km2'] = ledger.source_size * ledger[col + '_area_m2'] / ledger.full_area_m2
    ledger['allocation_residual_km2'] = ledger.known_km2 + ledger.unresolved_km2 - ledger.source_size
    assert ledger.notna().all().all()
    assert (abs(ledger.area_residual_m2) / ledger.full_area_m2 <= BUDGET).all()
    assert (abs(ledger.working_residual_m2) / ledger.full_area_m2 <= BUDGET).all()
    trace = pd.DataFrame(traces, columns=['event_index', 'work_origin_x', 'work_origin_y', 'operation', 'stage', 'geom_type', 'area_m2', 'wkb'])
    trace['fire_ID'] = events.fire_ID.to_numpy()[trace.event_index.to_numpy(dtype=int)]
    trace['year'] = int(events.year.iloc[0])
    return ledger, categories, trace
