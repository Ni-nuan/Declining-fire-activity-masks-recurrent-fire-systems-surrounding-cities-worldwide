from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from shapely.geometry import Point
from shapely.ops import transform as shapely_transform


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "outputs" / "manuscript_ready_package"
PANEL = ROOT / "outputs" / "full_sample_reference_redesign_pop1m" / "full_sample_annual_panel_active_fire_median.csv.gz"
RECURRENCE = ROOT / "outputs" / "outer_arle_dynamics_pop1m" / "outer_arle_city_zone_recurrence.csv"
GHSL = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
GHSL_LAYER = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
GFED = ROOT / "data" / "raw" / "gfed5" / "GFED5.1_ecosystem.zip"
WEIGHTS = ROOT / "outputs" / "gfed5_recurrent_carbon_accounting_pop1m" / "outer_zone_gfed025_area_weights.parquet"
OUT = ROOT / "outputs" / "gfed_allocation_cluster_sensitivity_pop1m"
RADII = {"periurban_4p8_25km": (4_800, 25_000), "extended_25_50km": (25_000, 50_000)}
SEED = 20260717


def clean_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(column).replace("\ufeff", "") for column in frame.columns]
    return frame


def build_metadata_and_zones() -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    panel = pd.read_csv(PANEL)
    metadata = (
        panel.loc[panel["zone"].isin(RADII), ["city_id", "city_name", "country", "region", "zone", "pathway", "zone_area_km2"]]
        .drop_duplicates(["city_id", "zone"])
    )
    early = (
        panel.loc[(panel["year"] <= 2012) & panel["zone"].isin(RADII)]
        .groupby(["city_id", "zone"], as_index=False)
        .agg(early_years=("above_reference", "sum"), early_arle=("arle", "sum"))
    )
    metadata = metadata.merge(early, on=["city_id", "zone"], validate="one_to_one")
    metadata["early_recurrent"] = metadata["early_years"] >= 6

    cities = clean_columns(gpd.read_file(GHSL, layer=GHSL_LAYER)).rename(columns={"ID_UC_G0": "city_id"})
    cities["city_id"] = pd.to_numeric(cities["city_id"], errors="coerce")
    cities = cities.dropna(subset=["city_id"])
    cities["city_id"] = cities["city_id"].astype(int)
    cities = cities[cities["city_id"].isin(metadata["city_id"])][["city_id", "geometry"]]
    rows = []
    for row in metadata.itertuples():
        core = cities.loc[cities["city_id"].eq(row.city_id), "geometry"].iloc[0]
        inner, outer = RADII[row.zone]
        geometry = core.buffer(outer).difference(core.buffer(inner))
        rows.append({"city_id": row.city_id, "zone": row.zone, "geometry": geometry})
    zones = gpd.GeoDataFrame(rows, crs=cities.crs)
    return metadata, zones


def add_cell_geometry_flags(weights: pd.DataFrame, zones: gpd.GeoDataFrame) -> pd.DataFrame:
    cache = OUT / "gfed_cell_zone_weights_with_centroid_flags.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    to_equal_area = Transformer.from_crs("EPSG:4326", zones.crs, always_xy=True).transform
    lookup = zones.set_index(["city_id", "zone"])["geometry"].to_dict()
    result = weights.copy()
    result["cell_area_km2"] = result["intersection_km2"] / result["cell_fraction"]
    inside = []
    for row in result.itertuples(index=False):
        lon = -179.875 + row.lon_idx * 0.25
        lat = -89.875 + row.lat_idx * 0.25
        point = shapely_transform(to_equal_area, Point(lon, lat))
        inside.append(lookup[(row.city_id, row.zone)].covers(point))
    result["centroid_inside"] = inside
    result.to_parquet(cache, index=False)
    return result


def extract_late_cell_carbon(weights: pd.DataFrame) -> pd.DataFrame:
    cache = OUT / "gfed_cell_carbon_2013_2022.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    pairs = weights[["lat_idx", "lon_idx"]].drop_duplicates().sort_values(["lat_idx", "lon_idx"])
    yi = pairs["lat_idx"].to_numpy(dtype=int)
    xi = pairs["lon_idx"].to_numpy(dtype=int)
    total = np.zeros(len(pairs), dtype=float)
    with ZipFile(GFED) as archive, TemporaryDirectory() as temporary:
        for year in range(2013, 2023):
            name = f"GFED5.1_ecosystem_{year}.nc"
            path = Path(temporary) / name
            path.write_bytes(archive.read(name))
            dataset = xr.open_dataset(path)
            total += dataset["carbon_emissions"].values[:, yi, xi].sum(axis=0)
            dataset.close()
            path.unlink()
            print(f"Extracted GFED5.1 cell carbon for {year}", flush=True)
    pairs["late_carbon_gC"] = total
    pairs.to_parquet(cache, index=False)
    return pairs


def allocation_contracts(weights: pd.DataFrame) -> dict[str, pd.DataFrame]:
    group = ["lat_idx", "lon_idx"]
    totals = weights.groupby(group)["cell_fraction"].transform("sum")

    duplicate = weights.copy()
    duplicate["allocation_fraction"] = duplicate["cell_fraction"]
    duplicate["effective_area_km2"] = duplicate["intersection_km2"]

    normalized = weights.copy()
    normalized["overlap_normalizer"] = np.maximum(1.0, totals)
    normalized["allocation_fraction"] = normalized["cell_fraction"] / normalized["overlap_normalizer"]
    normalized["effective_area_km2"] = normalized["intersection_km2"] / normalized["overlap_normalizer"]

    ranked = weights.assign(total_fraction=totals).sort_values(
        group + ["cell_fraction", "city_id"], ascending=[True, True, False, True]
    )
    largest = ranked.drop_duplicates(group).copy()
    largest["allocation_fraction"] = largest["total_fraction"].clip(upper=1.0)
    largest["effective_area_km2"] = largest["cell_area_km2"] * largest["allocation_fraction"]

    centroid_candidates = weights[weights["centroid_inside"]].copy()
    centroid = (
        centroid_candidates.sort_values(group + ["cell_fraction", "city_id"], ascending=[True, True, False, True])
        .drop_duplicates(group)
        .copy()
    )
    centroid["allocation_fraction"] = 1.0
    centroid["effective_area_km2"] = centroid["cell_area_km2"]
    return {
        "fractional_with_overlap": duplicate,
        "fractional_overlap_normalized": normalized,
        "largest_overlap_unique": largest,
        "centroid_unique": centroid,
    }


def unit_table(
    allocation: pd.DataFrame, carbon: pd.DataFrame, metadata: pd.DataFrame, method: str
) -> pd.DataFrame:
    allocated = allocation.merge(carbon, on=["lat_idx", "lon_idx"], validate="many_to_one")
    allocated["allocated_carbon_gC"] = allocated["late_carbon_gC"] * allocated["allocation_fraction"]
    unit = (
        allocated.groupby(["city_id", "zone"], as_index=False)
        .agg(late_carbon_gC=("allocated_carbon_gC", "sum"), effective_area_km2=("effective_area_km2", "sum"))
    )
    unit = metadata.merge(unit, on=["city_id", "zone"], how="left", validate="one_to_one")
    unit[["late_carbon_gC", "effective_area_km2"]] = unit[["late_carbon_gC", "effective_area_km2"]].fillna(0)
    unit["allocation_method"] = method
    return unit


def metrics(unit: pd.DataFrame) -> dict[str, float | int | str]:
    recurrent = unit[unit["early_recurrent"]]
    other = unit[~unit["early_recurrent"]]
    carbon_total = unit["late_carbon_gC"].sum()
    area_total = unit["effective_area_km2"].sum()
    recurrent_density = recurrent["late_carbon_gC"].sum() / recurrent["effective_area_km2"].sum()
    other_density = other["late_carbon_gC"].sum() / other["effective_area_km2"].sum()
    return {
        "allocation_method": unit["allocation_method"].iloc[0],
        "n_units": len(unit),
        "allocated_carbon_gC": carbon_total,
        "allocated_area_km2": area_total,
        "early_recurrent_area_share": recurrent["effective_area_km2"].sum() / area_total,
        "early_recurrent_late_carbon_share": recurrent["late_carbon_gC"].sum() / carbon_total,
        "early_recurrent_late_carbon_density_gC_km2": recurrent_density,
        "other_late_carbon_density_gC_km2": other_density,
        "late_carbon_density_ratio": recurrent_density / other_density,
    }


def cluster_uncertainty(unit: pd.DataFrame, iterations: int = 4000) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    grouped = (
        unit.assign(
            recurrent_carbon=np.where(unit["early_recurrent"], unit["late_carbon_gC"], 0.0),
            recurrent_area=np.where(unit["early_recurrent"], unit["effective_area_km2"], 0.0),
            other_carbon=np.where(~unit["early_recurrent"], unit["late_carbon_gC"], 0.0),
            other_area=np.where(~unit["early_recurrent"], unit["effective_area_km2"], 0.0),
        )
        .groupby("city_id", as_index=False)[["recurrent_carbon", "recurrent_area", "other_carbon", "other_area"]]
        .sum()
    )
    values = grouped[["recurrent_carbon", "recurrent_area", "other_carbon", "other_area"]].to_numpy()
    sampled = rng.integers(0, len(values), size=(iterations, len(values)))
    totals = values[sampled].sum(axis=1)
    carbon_share = totals[:, 0] / (totals[:, 0] + totals[:, 2])
    density_ratio = (totals[:, 0] / totals[:, 1]) / (totals[:, 2] / totals[:, 3])
    bootstrap_rows = pd.DataFrame(
        {"iteration": np.arange(iterations), "carbon_share": carbon_share, "density_ratio": density_ratio}
    )
    leave_region_rows = []
    for region in sorted(unit["region"].unique()):
        sample = unit[~unit["region"].eq(region)]
        row = metrics(sample)
        leave_region_rows.append(
            {
                "region_omitted": region,
                "carbon_share": row["early_recurrent_late_carbon_share"],
                "density_ratio": row["late_carbon_density_ratio"],
            }
        )
    return bootstrap_rows, pd.DataFrame(leave_region_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metadata, zones = build_metadata_and_zones()
    weights = add_cell_geometry_flags(pd.read_parquet(WEIGHTS), zones)
    carbon = extract_late_cell_carbon(weights)
    contracts = allocation_contracts(weights)
    unit_tables = []
    summary_rows = []
    uncertainty_rows = []
    region_rows = []
    for method, allocation in contracts.items():
        unit = unit_table(allocation, carbon, metadata, method)
        unit_tables.append(unit)
        summary_rows.append(metrics(unit))
        bootstrap, leave_region = cluster_uncertainty(unit)
        uncertainty_rows.append(bootstrap.assign(allocation_method=method))
        region_rows.append(leave_region.assign(allocation_method=method))
    units = pd.concat(unit_tables, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    bootstrap = pd.concat(uncertainty_rows, ignore_index=True)
    leave_region = pd.concat(region_rows, ignore_index=True)
    intervals = (
        bootstrap.groupby("allocation_method", as_index=False)
        .agg(
            carbon_share_ci_low=("carbon_share", lambda values: np.quantile(values, 0.025)),
            carbon_share_ci_high=("carbon_share", lambda values: np.quantile(values, 0.975)),
            density_ratio_ci_low=("density_ratio", lambda values: np.quantile(values, 0.025)),
            density_ratio_ci_high=("density_ratio", lambda values: np.quantile(values, 0.975)),
        )
    )
    summary = summary.merge(intervals, on="allocation_method", validate="one_to_one")
    units.to_csv(OUT / "gfed_unit_allocation_sensitivity.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")
    summary.to_csv(OUT / "gfed_allocation_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    bootstrap.to_csv(OUT / "city_cluster_bootstrap.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")
    leave_region.to_csv(OUT / "leave_one_region_out.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# GFED5.1 allocation and clustered-uncertainty audit",
        "",
        "GFED5.1 carbon for 2013-2022 was reallocated under four contracts. The original fractional "
        "method permits overlapping city rings to share a grid cell. The normalized method caps summed "
        "fractions at one. Largest-overlap and centroid contracts assign each cell to one city-zone.",
        "",
        "| Allocation contract | Early-recurrent carbon share | City-bootstrap 95% CI | Density ratio | City-bootstrap 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.allocation_method} | {row.early_recurrent_late_carbon_share:.3f} | "
            f"({row.carbon_share_ci_low:.3f}, {row.carbon_share_ci_high:.3f}) | "
            f"{row.late_carbon_density_ratio:.2f} | ({row.density_ratio_ci_low:.2f}, {row.density_ratio_ci_high:.2f}) |"
        )
    lines.extend(
        [
            "",
            f"Across leave-one-region-out estimates, the early-recurrent carbon share ranged from "
            f"{leave_region['carbon_share'].min():.3f} to {leave_region['carbon_share'].max():.3f}, and "
            f"the density ratio ranged from {leave_region['density_ratio'].min():.2f} to "
            f"{leave_region['density_ratio'].max():.2f}.",
            "",
            "Because GFED5.1 is coarser than the city rings, contract agreement supports the qualitative "
            "concentration result; disagreement would require reporting a range rather than one preferred estimate.",
        ]
    )
    report = OUT / "gfed_allocation_cluster_sensitivity_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
