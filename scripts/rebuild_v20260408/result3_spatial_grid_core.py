"""Bounded D2 geometry allocation and the original four spatial metrics."""

import math

import numpy as np
import pandas as pd
import pyproj
import shapely


def grid_fraction(geometry, scale, full_event_area):
    """No area renormalization; pure boundary contacts have zero area."""
    if geometry.is_empty or geometry.area == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0)
    bounds = geometry.bounds
    x = np.arange(math.floor(bounds[0]/scale), math.floor(bounds[2]/scale)+1, dtype=np.int64)
    y = np.arange(math.floor(bounds[1]/scale), math.floor(bounds[3]/scale)+1, dtype=np.int64)
    gx, gy = np.meshgrid(x, y, indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    rectangles = shapely.box(gx*scale, gy*scale, (gx+1)*scale, (gy+1)*scale)
    areas = shapely.area(shapely.intersection(geometry, rectangles))
    assert np.isfinite(areas).all() and (areas >= 0).all()
    keep = areas > 0
    return gx[keep], gy[keep], areas[keep]/full_event_area


def longest_run(years):
    ordered = sorted(set(map(int, years)))
    best = run = 0
    previous = None
    for year in ordered:
        run = run + 1 if previous is not None and year == previous + 1 else 1
        best = max(best, run)
        previous = year
    return best


def metrics(group, scale):
    cell = group.groupby(["gx", "gy"], sort=True).agg(
        active_years=("year", "nunique"), cumulative=("mapped_extent", "sum"))
    total = float(cell.cumulative.sum())
    early = set(map(tuple, group.loc[group.year.le(2012), ["gx", "gy"]].to_numpy()))
    late = set(map(tuple, group.loc[group.year.ge(2013), ["gx", "gy"]].to_numpy()))
    longest = group.groupby(["gx", "gy"], sort=True).year.apply(longest_run)
    result = dict(n_cells=len(cell), cumulative_mapped_extent=total,
        repeated_cell_share=float(cell.loc[cell.active_years.ge(2), "cumulative"].sum()/total),
        early_late_jaccard=len(early & late)/len(early | late) if early | late else np.nan,
        extent_weighted_longest_run=float(np.average(longest, weights=cell.cumulative)))
    centroids = []
    for year, annual in group.groupby("year", sort=True):
        centroids.append((int(year), float(np.average((annual.gx+0.5)*scale, weights=annual.mapped_extent)),
                          float(np.average((annual.gy+0.5)*scale, weights=annual.mapped_extent))))
    inverse = pyproj.Transformer.from_crs("ESRI:54009", 4326, always_xy=True)
    geod = pyproj.Geod(ellps="WGS84")
    shifts = []
    for a, b in zip(centroids[:-1], centroids[1:]):
        lon0, lat0 = inverse.transform(a[1], a[2])
        lon1, lat1 = inverse.transform(b[1], b[2])
        shifts.append(dict(year0=a[0], year1=b[0], gap_years=b[0]-a[0],
            geodesic_km=float(geod.inv(lon0, lat0, lon1, lat1)[2]/1000),
            planar_km=float(np.hypot(b[1]-a[1], b[2]-a[2])/1000)))
    consecutive = [row["geodesic_km"] for row in shifts if row["gap_years"] == 1]
    gapped = [row["geodesic_km"] for row in shifts if row["gap_years"] > 1]
    result.update(consecutive_pairs=len(consecutive), gapped_pairs=len(gapped),
        median_consecutive_geodesic_km=float(np.median(consecutive)) if consecutive else np.nan,
        median_gapped_active_year_geodesic_km=float(np.median(gapped)) if gapped else np.nan)
    return result, shifts


def repeated_share(array):
    cumulative = array.sum(axis=-2)
    numerator = np.where((array > 0).sum(axis=-2) >= 2, cumulative, 0).sum(axis=-1)
    return numerator/cumulative.sum(axis=-1)


def bh_adjust(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    sorted_q = np.minimum.accumulate((values[order]*len(values)/np.arange(1, len(values)+1))[::-1])[::-1]
    output = np.empty_like(values)
    output[order] = np.minimum(sorted_q, 1)
    return output
