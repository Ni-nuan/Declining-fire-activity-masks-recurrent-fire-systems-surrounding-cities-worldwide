"""Fixed layer-wise administrative attribution and historical prefix rules."""
import numpy as np
import pandas as pd
import shapely


def attribute_layer(points, polygons):
    count = len(points)
    pair = polygons.sindex.query(points.geometry, predicate='intersects')
    hits = np.bincount(pair[0], minlength=count)
    result = pd.DataFrame(dict(point_index=np.arange(count), raw_status=np.full(count, 'UNKNOWN', dtype=object),
        candidates=hits, candidate_ids=np.full(count, '', dtype=object),
        raw_iso3=np.full(count, None), raw_admin_id=np.full(count, None)))
    result.loc[hits > 1, 'raw_status'] = 'AMBIGUOUS'
    single = hits[pair[0]] == 1
    i, j = pair[:, single]
    if len(i):
        interior = shapely.contains(polygons.geometry.to_numpy()[j], points.geometry.to_numpy()[i])
        result.loc[i, 'raw_status'] = np.where(interior, 'UNIQUE_INTERIOR', 'UNIQUE_BOUNDARY')
        result.loc[i, 'raw_iso3'] = polygons.iso3.to_numpy()[j]
        result.loc[i, 'raw_admin_id'] = polygons.admin_id.to_numpy()[j]
        result.loc[i, 'candidate_ids'] = polygons.admin_id.to_numpy()[j]
    multi = pair[:, hits[pair[0]] > 1]
    if multi.shape[1]:
        candidates = pd.DataFrame(dict(point_index=multi[0], admin_id=polygons.admin_id.to_numpy()[multi[1]]))
        grouped = candidates.groupby('point_index').admin_id.agg(lambda x: '|'.join(sorted(x)))
        result.loc[grouped.index, 'candidate_ids'] = grouped.to_numpy()
    return result


def attribute_all(points, boundaries):
    tables = []
    for level, polygons in boundaries.items():
        table = attribute_layer(points, polygons)
        table['level'] = level
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    unique = table.raw_status.str.startswith('UNIQUE_')
    countries = table.loc[unique].groupby('point_index').raw_iso3.nunique()
    conflicts = countries.index[countries > 1]
    table['cross_level_iso_conflict'] = table.point_index.isin(conflicts)
    table['effective_known'] = unique & ~table.cross_level_iso_conflict
    table['effective_reason'] = np.where(table.cross_level_iso_conflict, 'CROSS_LEVEL_ISO_CONFLICT', table.raw_status)
    return table


def history_prefixes(ranked):
    """Return explicit empty/undefined selections if no historical named source."""
    ranked = ranked.sort_values(['mapped_extent_km2', 'iso3', 'admin_id'], ascending=[False, True, True])
    total = float(ranked.mapped_extent_km2.sum())
    result = {}
    for q in [0.7, 0.8, 0.9]:
        n = int(np.searchsorted(ranked.mapped_extent_km2.cumsum().to_numpy(), q*total, side='left')) + 1 if total > 0 else 0
        result[f'q{int(q*100)}'] = ranked.iloc[:n]
    for k in [1, 3, 5, 10]:
        result[f'k{k}'] = ranked.iloc[:k] if total > 0 else ranked.iloc[:0]
    return result


def coverage(known_selected, known_total, unresolved):
    total = known_total + unresolved
    return dict(conditional_coverage=known_selected/known_total if known_total > 0 else np.nan,
                all_source_lower=known_selected/total if total > 0 else np.nan,
                all_source_upper=(known_selected+unresolved)/total if total > 0 else np.nan)
