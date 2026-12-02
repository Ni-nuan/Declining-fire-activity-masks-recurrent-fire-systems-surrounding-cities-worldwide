"""Independent candidate selection, alternate masks and source accounting."""
from itertools import combinations
import math

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from result4_precision_areal_core import allocate, LEVELS

GRID = .001
BUDGET = 1e-5
REASONS = {'UNCOVERED', 'MULTIPLE', 'CROSS_ISO'}


def prepare_verification(scope):
    result = {}
    for level in LEVELS:
        frame = gpd.read_parquet(scope / f'candidate_boundaries_{level}_projected.parquet').reset_index(drop=True)
        reduced = shapely.set_precision(frame.geometry.to_numpy(), GRID)
        result[level] = (frame, reduced, shapely.STRtree(reduced), shapely.bounds(reduced))
    return result


def verify_year(year, events, links, boundaries, out):
    ledger = pd.read_parquet(out / f'years/event_balance_{year}.parquet')
    found = pd.read_parquet(out / f'years/event_categories_{year}.parquet')
    trace = pd.read_parquet(out / f'years/lower_dimensional_trace_{year}.parquet')
    assert len(ledger) == 3 * len(events)
    assert not ledger.duplicated(['event_index', 'level']).any()
    assert not found.duplicated(['event_index', 'level', 'key']).any()
    assert ledger.year.eq(year).all() and found.year.eq(year).all() and trace.year.eq(year).all()
    assert set(ledger.fire_ID) == set(events.fire_ID) == set(links.fire_ID)
    original = shapely.from_wkb(events.projected_wkb.to_numpy())
    work = shapely.set_precision(original, GRID)
    source_area = events.projected_area_m2.to_numpy()
    size = events.source_size.to_numpy()
    fi = found.event_index.to_numpy(dtype=int)
    li = ledger.event_index.to_numpy(dtype=int)
    assert np.array_equal(found.fire_ID, events.fire_ID.to_numpy()[fi])
    assert np.array_equal(ledger.fire_ID, events.fire_ID.to_numpy()[li])
    np.testing.assert_array_equal(ledger.source_size, size[li])
    np.testing.assert_array_equal(ledger.full_area_m2, source_area[li])
    np.testing.assert_allclose(ledger.working_area_m2, shapely.area(work)[li], rtol=1e-14)
    assert found.area_m2.ge(0).all()
    np.testing.assert_allclose(found.allocated_km2, size[fi] * found.area_m2 / source_area[fi], rtol=1e-13, atol=1e-14)
    # Re-select all actual contacts independently, without the producer's adapter.
    pairs, count, iso, partial = {}, {}, {}, set()
    for level, (frame, reduced, tree, bounds) in boundaries.items():
        i, j = tree.query(work, predicate='intersects')
        partial.update(i[~shapely.covered_by(work[i], reduced[j])].tolist())
        pairs[level] = (i, j)
        count[level] = np.bincount(i, minlength=len(events))
        iso[level] = np.full(len(events), '', dtype=object)
        one = count[level][i] == 1
        iso[level][i[one]] = frame.iso3.to_numpy()[j[one]]
    assert set(ledger.loc[ledger.partial_overlay, 'event_index']) == partial
    cross = np.zeros(len(events), dtype=bool)
    for a, b in combinations(LEVELS, 2):
        cross |= (iso[a] != '') & (iso[b] != '') & (iso[a] != iso[b])
    for level, (frame, reduced, tree, bounds) in boundaries.items():
        i, j = pairs[level]
        simple = ~np.isin(i, list(partial))
        wanted = pd.DataFrame(dict(event_index=i[simple], key=frame.admin_id.to_numpy()[j[simple]],
                                   iso3=frame.iso3.to_numpy()[j[simple]]))
        actual = found[found.level.eq(level) & ~found.event_index.isin(partial) & ~found.key.isin(REASONS)]
        sort = ['event_index', 'key']
        pd.testing.assert_frame_equal(actual[sort + ['iso3']].sort_values(sort).reset_index(drop=True),
                                      wanted.sort_values(sort).reset_index(drop=True), check_dtype=False)
        e = actual.event_index.to_numpy(dtype=int)
        amounts = shapely.area(work[e]) * ((count[level][e] == 1) & ~cross[e])
        np.testing.assert_allclose(actual.area_m2, amounts, rtol=1e-14, atol=1e-8)
        assert actual.wkb.isna().all() and np.array_equal(actual.is_full_event, amounts > 0)
        for key in REASONS:
            a = found[found.level.eq(level) & ~found.event_index.isin(partial) & found.key.eq(key)]
            e = a.event_index.to_numpy(dtype=int)
            assert len(a) == len(events) - len(partial)
            flags = {'UNCOVERED': (count[level][e] == 0) & ~cross[e],
                     'MULTIPLE': (count[level][e] > 1) & ~cross[e], 'CROSS_ISO': cross[e]}
            np.testing.assert_allclose(a.area_m2, shapely.area(work[e]) * flags[key], rtol=1e-14, atol=1e-8)
            assert a.wkb.isna().all() and np.array_equal(a.is_full_event, flags[key])
    by_event = {int(i): a for i, a in found[found.event_index.isin(partial)].groupby('event_index')}
    maxima = dict(category_share=0., l1_share=0., geometry_share=0.)
    for ordinal, index in enumerate(sorted(partial), 1):
        x0, y0, x1, y1 = original[index].bounds
        origin = np.rint([(x0 + x1) / 2, (y0 + y1) / 2])
        local = {}
        for level, (frame, reduced, tree, b) in boundaries.items():
            positions = np.flatnonzero((b[:, 0] <= x1 + .15) & (b[:, 2] >= x0 - .15) &
                                        (b[:, 1] <= y1 + .15) & (b[:, 3] >= y0 - .15))
            local[level] = [(str(frame.admin_id.iloc[j]), str(frame.iso3.iloc[j]),
                             shapely.transform(reduced[j], lambda xy: xy - origin)) for j in positions]
        event = shapely.transform(work[index], lambda xy: xy - origin)
        areas, geometry, totals, alternate_trace = allocate(event, local, GRID, alternate=True)
        actual = by_event[index].set_index(['level', 'key'])
        assert set(actual.index) == set(areas), (year, int(events.fire_ID.iloc[index]), 'category IDs')
        assert actual.work_origin_x.eq(origin[0]).all() and actual.work_origin_y.eq(origin[1]).all()
        assert not actual.is_full_event.any() and actual.wkb.notna().all()
        codes = {(lev, key): code for lev in LEVELS for key, code, g in local[lev]}
        changes = {level: [] for level in LEVELS}
        for key, expected in areas.items():
            row = actual.loc[key]
            assert row.iso3 == codes.get(key, '')
            delta = abs(row.area_m2 - expected) / source_area[index]
            changes[key[0]].append(delta)
            stored = shapely.from_wkb(row.wkb)
            assert stored.is_valid
            assert math.isclose(stored.area, row.area_m2, rel_tol=1e-13, abs_tol=1e-8)
            error = shapely.symmetric_difference(stored, geometry[key], grid_size=GRID).area / source_area[index]
            maxima['category_share'] = max(maxima['category_share'], delta)
            maxima['geometry_share'] = max(maxima['geometry_share'], error)
            assert delta <= BUDGET and error <= BUDGET, (year, int(events.fire_ID.iloc[index]), key, delta, error)
        l1 = max(math.fsum(v) for v in changes.values())
        maxima['l1_share'] = max(maxima['l1_share'], l1)
        assert l1 <= BUDGET, (year, int(events.fire_ID.iloc[index]), 'L1', l1)
        assert max(abs(x - event.area) for x in totals.values()) / source_area[index] <= BUDGET
        assert max(abs(x - source_area[index]) for x in totals.values()) / source_area[index] <= BUDGET
        if alternate_trace:
            g = shapely.from_wkb(np.array([t['wkb'] for t in alternate_trace], dtype=object))
            assert (shapely.area(g) == 0).all() and (shapely.get_dimensions(g) < 2).all()
        if ordinal % 500 == 0:
            print(f'  independent partial masks {ordinal}/{len(partial)}', flush=True)
    # Recompute ledger columns from saved final categories using compensated sums.
    keyed = found.assign(kind=np.where(found.key.isin(REASONS), found.key, 'KNOWN'))
    sums = keyed.groupby(['event_index', 'level', 'kind']).area_m2.agg(math.fsum).unstack(fill_value=0)
    idx = pd.MultiIndex.from_frame(ledger[['event_index', 'level']])
    for name, kind in [('known', 'KNOWN'), ('unknown', 'UNCOVERED'), ('ambiguous', 'MULTIPLE'), ('conflict', 'CROSS_ISO')]:
        value = sums.get(kind, pd.Series(0., index=sums.index)).reindex(idx, fill_value=0).to_numpy()
        np.testing.assert_allclose(ledger[name + '_area_m2'], value, rtol=1e-13, atol=1e-8)
        np.testing.assert_allclose(ledger[name + '_km2'], size[li] * value / source_area[li], rtol=1e-13, atol=1e-12)
    total = sums.sum(axis=1).reindex(idx).to_numpy()
    assert (abs(total - source_area[li]) / source_area[li] <= BUDGET).all()
    np.testing.assert_allclose(ledger.area_residual_m2, total - source_area[li], rtol=1e-6, atol=1e-6)
    if len(trace):
        g = shapely.from_wkb(trace.wkb.to_numpy())
        assert (shapely.area(g) == 0).all() and (shapely.get_dimensions(g) < 2).all()
        assert np.array_equal(trace.fire_ID, events.fire_ID.to_numpy()[trace.event_index.to_numpy(dtype=int)])
    # Independent city aggregates use the category table, not producer's balances.
    amount = keyed[['fire_ID', 'level', 'key', 'iso3', 'kind', 'allocated_km2']].merge(
        links[['city_id', 'fire_ID']], on='fire_ID', validate='many_to_many')
    city = amount.groupby(['city_id', 'level', 'kind']).allocated_km2.agg(math.fsum).unstack(fill_value=0)
    source = links.groupby('city_id')['size'].agg(math.fsum)
    rows = []
    for (city_id, level), a in city.iterrows():
        rows.append(dict(city_id=city_id, level=level, year=year, total_km2=float(source.loc[city_id]),
            known_km2=float(a.get('KNOWN', 0)), unknown_km2=float(a.get('UNCOVERED', 0)),
            ambiguous_km2=float(a.get('MULTIPLE', 0)), conflict_km2=float(a.get('CROSS_ISO', 0)),
            unresolved_km2=math.fsum(a.get(k, 0.) for k in REASONS)))
    named = amount[amount.kind.eq('KNOWN') & amount.allocated_km2.gt(0)].groupby(
        ['city_id', 'level', 'iso3', 'key']).allocated_km2.agg(math.fsum).reset_index().rename(
        columns={'key': 'admin_id', 'allocated_km2': 'mapped_extent_km2'})
    named['year'] = year
    qa = dict(year=year, events=len(events), city_event_links=len(links), partial_events=len(partial),
              status='PASS_ALL_EVENT_SPATIAL_AND_ACCOUNTING', **maxima)
    return pd.DataFrame(rows), named, qa


def compare_frames(actual, expected, keys, columns):
    a = actual.set_index(keys).sort_index()[columns]
    b = expected.set_index(keys).sort_index()[columns]
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), rtol=1e-11, atol=1e-8, equal_nan=True)
