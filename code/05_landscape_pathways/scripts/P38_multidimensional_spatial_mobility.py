from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
from shapely.geometry import box


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
UNITS = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_recurrence_units.csv"
)
MATCHES = (
    ROOT
    / "outputs"
    / "robustness_unique_assignment_pop1m_annual"
    / "fire_city_band_matches_pop1m.csv.gz"
)
PERIMETERS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_perimeters"
OLD_FOOTPRINTS = (
    ROOT
    / "outputs"
    / "spatiotemporal_recurrence_validation_pop1m"
    / "gfa_perimeter_base_2p5km_grid_footprints.parquet"
)
OUT = ROOT / "outputs" / "multidimensional_spatial_mobility_pop1m"
SOURCE = (
    PKG / "05_source_data" / "Multidimensional_spatial_mobility"
)
REPORT = (
    PKG
    / "01_manuscript_text"
    / "177_multidimensional_spatial_mobility_results_v1.md"
)

BASE_M = 2500
SCALES = [2500, 5000, 10000]
N_PERM = 999
SEED = 20260723


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)


def load_links() -> pd.DataFrame:
    units = pd.read_csv(UNITS)
    units = units.loc[
        units["recurrent_multi"],
        [
            "city_id",
            "city_name",
            "country",
            "region",
            "zone",
            "pathway",
            "cumulative_mfad",
        ],
    ].drop_duplicates(["city_id", "zone"])
    usecols = ["year", "fire_ID", "city_id", "band", "size"]
    links = pd.read_csv(MATCHES, usecols=usecols)
    links["zone"] = links["band"].map(
        {
            "periurban_4p8_10km": "periurban_4p8_25km",
            "periurban_10_25km": "periurban_4p8_25km",
            "extended_25_50km": "extended_25_50km",
        }
    )
    links = links.merge(
        units,
        on=["city_id", "zone"],
        how="inner",
        validate="many_to_one",
    )
    links = links.drop_duplicates(["year", "fire_ID", "city_id", "zone"])
    if links[["size", "city_id", "year"]].isna().any().any():
        raise ValueError("Missing values in new recurrent event links")
    return links


def grid_fire_perimeters(
    fire_keys: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for year, subset in fire_keys.groupby("year", sort=True):
        ids = set(subset["fire_ID"].astype(int))
        if not ids:
            continue
        path = PERIMETERS / f"GFA_v20240409_perimeters_{int(year)}.shp"
        perimeters = pyogrio.read_dataframe(path, columns=["fire_ID"])
        perimeters = perimeters[
            perimeters["fire_ID"].isin(ids)
        ][["fire_ID", "geometry"]].to_crs("ESRI:54009")
        year_rows = []
        for fire_id, geometry in zip(
            perimeters["fire_ID"], perimeters.geometry
        ):
            if geometry is None or geometry.is_empty:
                continue
            if not geometry.is_valid:
                geometry = geometry.buffer(0)
            if geometry.is_empty or geometry.area <= 0:
                continue
            minx, miny, maxx, maxy = geometry.bounds
            gx0 = int(np.floor(minx / BASE_M))
            gx1 = int(np.floor(maxx / BASE_M))
            gy0 = int(np.floor(miny / BASE_M))
            gy1 = int(np.floor(maxy / BASE_M))
            local = []
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    intersection = geometry.intersection(
                        box(
                            gx * BASE_M,
                            gy * BASE_M,
                            (gx + 1) * BASE_M,
                            (gy + 1) * BASE_M,
                        )
                    ).area
                    if intersection > 0:
                        local.append((gx, gy, intersection))
            total = sum(item[2] for item in local)
            for gx, gy, intersection in local:
                year_rows.append(
                    (
                        int(year),
                        int(fire_id),
                        gx,
                        gy,
                        intersection / total,
                    )
                )
        rows.extend(year_rows)
        print(
            f"{int(year)}: {len(ids):,} missing fires -> "
            f"{len(year_rows):,} grid intersections",
            flush=True,
        )
    return pd.DataFrame(
        rows,
        columns=[
            "year",
            "fire_ID",
            "gx_2500",
            "gy_2500",
            "footprint_fraction",
        ],
    )


def fire_grid_footprints(links: pd.DataFrame) -> pd.DataFrame:
    cache = OUT / "new_recurrent_gfa_2p5km_footprints.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    required = links[["year", "fire_ID"]].drop_duplicates()
    old = pd.read_parquet(OLD_FOOTPRINTS)
    old = old.merge(required, on=["year", "fire_ID"], how="inner")
    covered = old[["year", "fire_ID"]].drop_duplicates()
    missing = required.merge(
        covered,
        on=["year", "fire_ID"],
        how="left",
        indicator=True,
    )
    missing = missing[missing["_merge"].eq("left_only")][
        ["year", "fire_ID"]
    ]
    print(
        f"Reused footprints for {len(covered):,} fires; "
        f"rebuilding {len(missing):,} newly selected fires",
        flush=True,
    )
    added = grid_fire_perimeters(missing)
    footprints = pd.concat([old, added], ignore_index=True)
    found = footprints[["year", "fire_ID"]].drop_duplicates()
    coverage = len(found) / len(required)
    if coverage < 0.995:
        raise ValueError(f"Perimeter coverage too low: {coverage:.3%}")
    footprints.to_parquet(cache, index=False)
    return footprints


def cell_year_panel(
    links: pd.DataFrame, footprints: pd.DataFrame
) -> pd.DataFrame:
    cache = OUT / "new_recurrent_cell_year_multiscale.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    data = links.merge(
        footprints,
        on=["year", "fire_ID"],
        how="inner",
        validate="many_to_many",
    )
    data["cell_fire_extent"] = (
        data["size"] * data["footprint_fraction"]
    )
    keys = [
        "year",
        "city_id",
        "city_name",
        "country",
        "region",
        "zone",
        "pathway",
    ]
    frames = []
    for scale in SCALES:
        factor = scale // BASE_M
        data["gx"] = (data["gx_2500"] // factor).astype(int)
        data["gy"] = (data["gy_2500"] // factor).astype(int)
        grouped = (
            data.groupby(keys + ["gx", "gy"], as_index=False)
            .agg(
                fire_extent=("cell_fire_extent", "sum"),
                n_fires=("fire_ID", "nunique"),
            )
        )
        grouped["scale_m"] = scale
        frames.append(grouped)
    panel = pd.concat(frames, ignore_index=True)
    panel.to_parquet(cache, index=False)
    return panel


def longest_run(years: np.ndarray) -> int:
    years = np.sort(np.unique(years))
    if not len(years):
        return 0
    best = run = 1
    for previous, current in zip(years[:-1], years[1:]):
        run = run + 1 if current == previous + 1 else 1
        best = max(best, run)
    return int(best)


def unit_metrics(cells: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "city_id",
        "city_name",
        "country",
        "region",
        "zone",
        "pathway",
        "scale_m",
    ]
    rows = []
    for key, group in cells.groupby(keys, sort=False):
        cell = (
            group.groupby(["gx", "gy"], as_index=False)
            .agg(
                n_active_years=("year", "nunique"),
                cumulative_fire_extent=("fire_extent", "sum"),
            )
        )
        early = set(
            map(
                tuple,
                group.loc[
                    group["year"].le(2012), ["gx", "gy"]
                ].drop_duplicates().to_numpy(),
            )
        )
        late = set(
            map(
                tuple,
                group.loc[
                    group["year"].ge(2013), ["gx", "gy"]
                ].drop_duplicates().to_numpy(),
            )
        )
        union = early | late
        total = cell["cumulative_fire_extent"].sum()
        repeated = cell["n_active_years"].ge(2)
        runs = []
        for _, cell_group in group.groupby(["gx", "gy"]):
            runs.append(
                (
                    longest_run(cell_group["year"].to_numpy()),
                    cell_group["fire_extent"].sum(),
                )
            )
        scale = int(key[-1])
        centroids = []
        for year, year_group in group.groupby("year"):
            weight = year_group["fire_extent"].to_numpy()
            centroids.append(
                (
                    year,
                    np.average(
                        (year_group["gx"] + 0.5) * scale, weights=weight
                    ),
                    np.average(
                        (year_group["gy"] + 0.5) * scale, weights=weight
                    ),
                )
            )
        centroids.sort()
        shifts = [
            np.hypot(b[1] - a[1], b[2] - a[2]) / 1000
            for a, b in zip(centroids[:-1], centroids[1:])
        ]
        row = dict(zip(keys, key))
        row.update(
            {
                "n_cells": len(cell),
                "n_repeated_cells": int(repeated.sum()),
                "repeated_cell_fire_extent_share": (
                    cell.loc[
                        repeated, "cumulative_fire_extent"
                    ].sum()
                    / total
                    if total > 0
                    else np.nan
                ),
                "early_late_cell_jaccard": (
                    len(early & late) / len(union) if union else np.nan
                ),
                "extent_weighted_longest_cell_run": (
                    np.average(
                        [item[0] for item in runs],
                        weights=[item[1] for item in runs],
                    )
                    if runs
                    else np.nan
                ),
                "median_annual_centroid_shift_km": (
                    np.median(shifts) if shifts else np.nan
                ),
                "cumulative_fire_extent": total,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def spatial_null(
    cells: pd.DataFrame, metrics: pd.DataFrame
) -> pd.DataFrame:
    cache = OUT / "within_zone_fire_extent_null_5km.csv"
    if cache.exists():
        return pd.read_csv(cache)
    rng = np.random.default_rng(SEED)
    cell_5km = cells[cells["scale_m"].eq(5000)]
    observed = metrics[metrics["scale_m"].eq(5000)].set_index(
        ["city_id", "zone"]
    )
    rows = []
    for key, group in cell_5km.groupby(
        ["city_id", "zone"], sort=False
    ):
        pivot = (
            group.pivot_table(
                index="year",
                columns=["gx", "gy"],
                values="fire_extent",
                aggfunc="sum",
                fill_value=0,
            )
            .reindex(range(2002, 2024), fill_value=0)
        )
        array = pivot.to_numpy()
        total = array.sum()
        if total <= 0 or array.shape[1] < 2:
            continue
        observed_share = float(
            observed.loc[key, "repeated_cell_fire_extent_share"]
        )
        null = np.empty(N_PERM)
        for iteration in range(N_PERM):
            simulated = np.zeros_like(array)
            for row_index, row in enumerate(array):
                simulated[row_index] = row[
                    rng.permutation(array.shape[1])
                ]
            active_years = (simulated > 0).sum(axis=0)
            cumulative = simulated.sum(axis=0)
            null[iteration] = cumulative[active_years >= 2].sum() / total
        rows.append(
            {
                "city_id": key[0],
                "zone": key[1],
                "observed_repeated_cell_fire_extent_share": observed_share,
                "null_mean": null.mean(),
                "null_q025": np.quantile(null, 0.025),
                "null_q975": np.quantile(null, 0.975),
                "permutation_p_upper": (
                    1 + (null >= observed_share).sum()
                )
                / (N_PERM + 1),
                "permutation_p_lower": (
                    1 + (null <= observed_share).sum()
                )
                / (N_PERM + 1),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(cache, index=False)
    return result


def summarize(
    metrics: pd.DataFrame, null: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for scale, group in metrics.groupby("scale_m"):
        weights = group["cumulative_fire_extent"]
        rows.append(
            {
                "scale_m": scale,
                "n_city_zones": len(group),
                "extent_weighted_repeated_cell_share": np.average(
                    group["repeated_cell_fire_extent_share"],
                    weights=weights,
                ),
                "median_early_late_jaccard": group[
                    "early_late_cell_jaccard"
                ].median(),
                "extent_weighted_longest_cell_run": np.average(
                    group["extent_weighted_longest_cell_run"],
                    weights=weights,
                ),
                "median_annual_centroid_shift_km": group[
                    "median_annual_centroid_shift_km"
                ].median(),
            }
        )
    summary = pd.DataFrame(rows)
    metrics_5km = metrics[metrics["scale_m"].eq(5000)][
        ["city_id", "zone", "cumulative_fire_extent"]
    ]
    merged = null.merge(
        metrics_5km,
        on=["city_id", "zone"],
        validate="one_to_one",
    )
    null_row = pd.DataFrame(
        [
            {
                "scale_m": 5000,
                "n_city_zones": len(merged),
                "extent_weighted_observed_repeated_share": np.average(
                    merged[
                        "observed_repeated_cell_fire_extent_share"
                    ],
                    weights=merged["cumulative_fire_extent"],
                ),
                "extent_weighted_null_repeated_share": np.average(
                    merged["null_mean"],
                    weights=merged["cumulative_fire_extent"],
                ),
                "share_units_significantly_lower_than_null": (
                    merged["permutation_p_lower"].le(0.05).mean()
                ),
                "share_units_significantly_higher_than_null": (
                    merged["permutation_p_upper"].le(0.05).mean()
                ),
            }
        ]
    )
    return summary, null_row


def write_report(
    summary: pd.DataFrame, null_summary: pd.DataFrame
) -> None:
    scale_5km = summary[summary["scale_m"].eq(5000)].iloc[0]
    null = null_summary.iloc[0]
    lines = [
        "# Fine-scale spatial mobility under multidimensional recurrence",
        "",
        "## Design",
        "",
        "GFA fire perimeters linked to the 315 multidimensionally recurrent "
        "city-zones were intersected with a fixed equal-area grid. The main "
        "spatial scale was 5 km, with 2.5 and 10 km sensitivity scales. "
        "All spatial quantities are weighted by observed mapped fire extent, "
        "not MFAD.",
        "",
        "The within-zone null independently permuted each year's cell-level "
        "fire-extent vector across the cells observed in that city-zone. It "
        "therefore preserved annual total extent, the number of candidate "
        "cells and the full annual weight distribution while removing stable "
        "cell identity.",
        "",
        "## Results",
        "",
        f"- At 5 km, cells active in at least two years carried "
        f"{scale_5km.extent_weighted_repeated_cell_share:.1%} of mapped fire "
        "extent.",
        f"- Median early-versus-late active-cell Jaccard overlap was "
        f"{scale_5km.median_early_late_jaccard:.3f}.",
        f"- The fire-extent-weighted mean longest consecutive active run was "
        f"{scale_5km.extent_weighted_longest_cell_run:.2f} years.",
        f"- Median annual fire-extent centroid shift was "
        f"{scale_5km.median_annual_centroid_shift_km:.2f} km.",
        f"- Observed repeated-cell extent share was "
        f"{null.extent_weighted_observed_repeated_share:.1%}, versus "
        f"{null.extent_weighted_null_repeated_share:.1%} under the null.",
        f"- Repetition was significantly lower than random mixing in "
        f"{null.share_units_significantly_lower_than_null:.1%} of city-zones "
        f"and significantly higher in "
        f"{null.share_units_significantly_higher_than_null:.1%}.",
        "",
        "## Interpretation",
        "",
        "The recurrence definition identifies persistent city-linked regional "
        "systems, but it does not imply that the identical 5 km pixels burn "
        "every year. Regional recurrence and fine-scale source mobility are "
        "therefore treated as separate properties.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    links = load_links()
    footprints = fire_grid_footprints(links)
    cells = cell_year_panel(links, footprints)
    metrics = unit_metrics(cells)
    null = spatial_null(cells, metrics)
    summary, null_summary = summarize(metrics, null)

    tables = {
        "multiscale_spatial_mobility_metrics.csv": metrics,
        "within_zone_fire_extent_null_5km.csv": null,
        "multiscale_spatial_mobility_summary.csv": summary,
        "within_zone_fire_extent_null_summary.csv": null_summary,
    }
    for name, frame in tables.items():
        frame.to_csv(OUT / name, index=False)
        frame.to_csv(SOURCE / name, index=False)
    write_report(summary, null_summary)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
