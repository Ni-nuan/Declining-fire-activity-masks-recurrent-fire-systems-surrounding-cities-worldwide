from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from shapely import affinity, contains_xy


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from main_distance_gradient_analysis import (  # noqa: E402
    YEARS,
    ZONE_MAP,
    clean_columns,
    load_cities,
    read_ignitions,
)


OUT = ROOT / "outputs" / "city_association_matched_controls_v3_pop1m"
GHSL = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
GHSL_LAYER = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
ERA5 = ROOT / "data" / "raw" / "era5_monthly_climate"
EXISTING = ROOT / "outputs" / "robustness_unique_assignment_pop1m_annual" / "fire_city_band_matches_pop1m.csv.gz"

MOLLWEIDE = "ESRI:54009"
OUTER_RADII = {
    "periurban_4p8_25km": (4_800, 25_000),
    "extended_25_50km": (25_000, 50_000),
}
OFFSET_KM = [150, 200, 250, 300, 400, 500, 600]
AZIMUTHS = np.arange(0, 360, 15)
LAND_SAMPLE_RADII_KM = [0, 15, 35, 55]
LAND_SAMPLE_AZIMUTHS = np.arange(0, 360, 45)

LANDCOVER_WEIGHTS = {
    "Evergreen Broadleaf forest": 1.60,
    "Deciduous Broadleaf forest": 1.40,
    "Mixed forest": 1.40,
    "Evergreen Needleleaf forest": 1.30,
    "Deciduous Needleleaf forest": 1.30,
    "Woody savannas": 1.15,
    "Savannas": 1.00,
    "Closed shrublands": 0.95,
    "Open shrublands": 0.85,
    "Grasslands": 0.75,
    "Croplands": 0.65,
    "Urban and built-up": 0.30,
    "Water": 0.00,
}


def all_urban_centres() -> gpd.GeoDataFrame:
    frame = clean_columns(gpd.read_file(GHSL, layer=GHSL_LAYER))
    frame = frame[
        ["ID_UC_G0", "GC_POP_TOT_2025", "GC_UCA_KM2_2025", "GC_DEV_USR_2025", "geometry"]
    ].rename(
        columns={
            "ID_UC_G0": "city_id",
            "GC_POP_TOT_2025": "pop_2025",
            "GC_UCA_KM2_2025": "area_km2_2025",
            "GC_DEV_USR_2025": "region",
        }
    )
    for column in ["city_id", "pop_2025", "area_km2_2025"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["city_id", "pop_2025", "area_km2_2025", "geometry"]).copy()
    frame["city_id"] = frame["city_id"].astype(int)
    frame["geometry"] = frame.geometry.buffer(0)
    return frame


def generate_candidates(cities: gpd.GeoDataFrame) -> pd.DataFrame:
    records = []
    for row in cities.itertuples():
        centre = row.geometry.centroid
        equivalent_radius = np.sqrt(max(row.geometry.area, 1.0) / np.pi)
        for offset_km in OFFSET_KM:
            for azimuth in AZIMUTHS:
                angle = np.deg2rad(azimuth)
                dx = offset_km * 1000 * np.sin(angle)
                dy = offset_km * 1000 * np.cos(angle)
                records.append(
                    {
                        "city_id": int(row.city_id),
                        "source_x": centre.x,
                        "source_y": centre.y,
                        "source_radius_m": equivalent_radius,
                        "offset_km": offset_km,
                        "azimuth": int(azimuth),
                        "dx": dx,
                        "dy": dy,
                        "candidate_x": centre.x + dx,
                        "candidate_y": centre.y + dy,
                    }
                )
    return pd.DataFrame(records)


def add_urban_separation(candidates: pd.DataFrame, all_uc: gpd.GeoDataFrame) -> pd.DataFrame:
    centres = all_uc.geometry.centroid
    coordinates = np.column_stack([centres.x.to_numpy(), centres.y.to_numpy()])
    radii = np.sqrt(all_uc["area_km2_2025"].to_numpy(dtype=float) * 1_000_000 / np.pi)
    candidate_xy = candidates[["candidate_x", "candidate_y"]].to_numpy()

    def edge_gap(mask: np.ndarray, k: int = 8) -> np.ndarray:
        tree = cKDTree(coordinates[mask])
        distance, index = tree.query(candidate_xy, k=min(k, int(mask.sum())))
        distance = np.atleast_2d(distance)
        index = np.atleast_2d(index)
        if distance.shape[0] != len(candidates):
            distance = distance.T
            index = index.T
        neighbour_radii = radii[mask][index]
        source_radii = candidates["source_radius_m"].to_numpy()[:, None]
        return np.min(distance - neighbour_radii - source_radii, axis=1)

    result = candidates.copy()
    result["nearest_any_urban_edge_gap_km"] = edge_gap(np.ones(len(all_uc), dtype=bool)) / 1000
    result["nearest_major_urban_edge_gap_km"] = edge_gap(all_uc["pop_2025"].to_numpy() >= 1_000_000) / 1000
    return result


def approximate_land_fraction(points: pd.DataFrame) -> np.ndarray:
    land = gpd.read_file(LAND).to_crs(MOLLWEIDE)
    land_union = land.geometry.union_all()
    x0 = points["candidate_x"].to_numpy(dtype=float)
    y0 = points["candidate_y"].to_numpy(dtype=float)
    source_radius = points["source_radius_m"].to_numpy(dtype=float)
    samples = []
    for radial_km in LAND_SAMPLE_RADII_KM:
        if radial_km == 0:
            samples.append(contains_xy(land_union, x0, y0))
            continue
        radius = source_radius + radial_km * 1000
        for azimuth in LAND_SAMPLE_AZIMUTHS:
            angle = np.deg2rad(azimuth)
            x = x0 + radius * np.sin(angle)
            y = y0 + radius * np.cos(angle)
            samples.append(contains_xy(land_union, x, y))
    return np.column_stack(samples).mean(axis=1)


def centre_on_land(points: pd.DataFrame) -> np.ndarray:
    land = gpd.read_file(LAND).to_crs(MOLLWEIDE)
    land_union = land.geometry.union_all()
    return contains_xy(
        land_union,
        points["candidate_x"].to_numpy(dtype=float),
        points["candidate_y"].to_numpy(dtype=float),
    )


def source_points(cities: gpd.GeoDataFrame) -> pd.DataFrame:
    centres = cities.geometry.centroid
    return pd.DataFrame(
        {
            "city_id": cities["city_id"].astype(int).to_numpy(),
            "candidate_x": centres.x.to_numpy(),
            "candidate_y": centres.y.to_numpy(),
            "source_radius_m": np.sqrt(cities.geometry.area.to_numpy() / np.pi),
        }
    )


def climate_covariates(points: pd.DataFrame) -> pd.DataFrame:
    geometry = gpd.GeoSeries(gpd.points_from_xy(points["candidate_x"], points["candidate_y"]), crs=MOLLWEIDE)
    geographic = geometry.to_crs("EPSG:4326")
    longitude = geographic.x.to_numpy()
    latitude = geographic.y.to_numpy()
    lon_index = np.rint(np.mod(longitude, 360) / 0.25).astype(int) % 1440
    lat_index = np.clip(np.rint((90 - latitude) / 0.25).astype(int), 0, 720)
    monthly_t = np.zeros((12, len(points)), dtype=np.float64)
    monthly_p = np.zeros((12, len(points)), dtype=np.float64)
    n_years = 0
    for path in sorted(ERA5.glob("era5_monthly_temperature_precipitation_*.nc")):
        with xr.open_dataset(path) as dataset:
            temperature = dataset["t2m"].to_numpy()[:, lat_index, lon_index]
            precipitation = dataset["tp"].to_numpy()[:, lat_index, lon_index]
        monthly_t += temperature
        monthly_p += precipitation
        n_years += 1
        print(f"Climate matching: {path.stem}", flush=True)
    if n_years == 0:
        raise FileNotFoundError("No ERA5 monthly climate files were found")
    monthly_t /= n_years
    monthly_p /= n_years
    output = points[["city_id"]].copy()
    output["longitude"] = longitude
    output["latitude"] = latitude
    output["mean_temperature_c"] = monthly_t.mean(axis=0) - 273.15
    output["temperature_seasonality_c"] = monthly_t.std(axis=0)
    output["annual_precipitation"] = monthly_p.sum(axis=0)
    output["precipitation_seasonality"] = monthly_p.std(axis=0) / (monthly_p.mean(axis=0) + 1e-12)
    return output


def build_controls() -> pd.DataFrame:
    cache = OUT / "matched_control_locations.csv"
    candidate_cache = OUT / "outcome_blind_candidate_pool.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    OUT.mkdir(parents=True, exist_ok=True)
    all_uc = all_urban_centres()
    cities = load_cities(min_pop=1_000_000, top_n=None).to_crs(MOLLWEIDE)
    candidates = generate_candidates(cities)
    candidates = add_urban_separation(candidates, all_uc)
    candidates["land_fraction"] = approximate_land_fraction(candidates)
    candidates["centre_on_land"] = centre_on_land(candidates)
    source = source_points(cities)
    source["land_fraction"] = approximate_land_fraction(source)
    candidates = candidates.merge(
        source[["city_id", "land_fraction"]].rename(columns={"land_fraction": "source_land_fraction"}),
        on="city_id",
        validate="many_to_one",
    )
    candidates["absolute_land_fraction_difference"] = (
        candidates["land_fraction"] - candidates["source_land_fraction"]
    ).abs()
    candidates["strict_eligible"] = (
        candidates["centre_on_land"]
        & (candidates["absolute_land_fraction_difference"] <= 0.12)
        & (candidates["nearest_any_urban_edge_gap_km"] >= 50)
        & (candidates["nearest_major_urban_edge_gap_km"] >= 100)
    )
    candidates["relaxed_eligible"] = (
        candidates["centre_on_land"]
        & (candidates["absolute_land_fraction_difference"] <= 0.20)
        & (candidates["nearest_any_urban_edge_gap_km"] >= 25)
        & (candidates["nearest_major_urban_edge_gap_km"] >= 75)
    )
    candidates["fallback_eligible"] = (
        candidates["centre_on_land"]
        & (candidates["absolute_land_fraction_difference"] <= 0.30)
        & (candidates["nearest_any_urban_edge_gap_km"] >= 0)
        & (candidates["nearest_major_urban_edge_gap_km"] >= 50)
    )
    fallback_candidates = candidates[candidates["fallback_eligible"]].copy()
    missing_fallback = set(cities["city_id"].astype(int)) - set(fallback_candidates["city_id"].astype(int))
    candidates["emergency_eligible"] = False
    if missing_fallback:
        emergency = candidates[
            candidates["city_id"].isin(missing_fallback)
            & candidates["centre_on_land"]
            & (candidates["absolute_land_fraction_difference"] <= 0.40)
            & (candidates["nearest_major_urban_edge_gap_km"] >= 25)
        ].copy()
        emergency["emergency_eligible"] = True
        still_missing = missing_fallback - set(emergency["city_id"].astype(int))
        if still_missing:
            last_resort = candidates[
                candidates["city_id"].isin(still_missing) & candidates["centre_on_land"]
            ].copy()
            last_resort["emergency_eligible"] = True
            emergency = pd.concat([emergency, last_resort], ignore_index=True)
        candidates = pd.concat([fallback_candidates, emergency], ignore_index=True)
    else:
        candidates = fallback_candidates
    candidates = candidates.reset_index(drop=True)
    if candidates.empty:
        raise ValueError("No geometrically eligible translated-control candidates")

    candidate_climate = climate_covariates(candidates)
    source_climate = climate_covariates(source)
    climate_columns = [
        "mean_temperature_c",
        "temperature_seasonality_c",
        "annual_precipitation",
        "precipitation_seasonality",
    ]
    candidates = pd.concat(
        [candidates.reset_index(drop=True), candidate_climate.drop(columns="city_id").reset_index(drop=True)], axis=1
    )
    source = pd.concat([source.reset_index(drop=True), source_climate.drop(columns="city_id").reset_index(drop=True)], axis=1)
    source = source.rename(columns={column: f"source_{column}" for column in climate_columns + ["land_fraction"]})
    candidates = candidates.merge(
        source[["city_id"] + [f"source_{column}" for column in climate_columns]],
        on="city_id",
        validate="many_to_one",
    )
    candidates["absolute_temperature_difference_c"] = (
        candidates["mean_temperature_c"] - candidates["source_mean_temperature_c"]
    ).abs()
    candidates["primary_eligible"] = (
        candidates["strict_eligible"] & (candidates["absolute_temperature_difference_c"] <= 1.5)
    )
    candidates["secondary_eligible"] = (
        candidates["relaxed_eligible"] & (candidates["absolute_temperature_difference_c"] <= 1.5)
    )

    scales = {column: max(float(source[f"source_{column}"].std()), 1e-9) for column in climate_columns}
    scales["land_fraction"] = max(float(source["source_land_fraction"].std()), 0.1)
    score = np.zeros(len(candidates), dtype=float)
    for column in climate_columns + ["land_fraction"]:
        score += ((candidates[column] - candidates[f"source_{column}"]) / scales[column]) ** 2
    candidates["match_score"] = np.sqrt(score)
    candidates.to_csv(candidate_cache, index=False, compression="gzip", encoding="utf-8-sig")

    city_meta = cities.drop(columns="geometry").merge(
        all_uc[["city_id", "region"]].drop_duplicates("city_id"), on="city_id", how="left"
    )
    available = candidates[candidates["secondary_eligible"]].copy()
    counts = available.groupby("city_id").size().rename("available_candidates")
    city_order = city_meta[["city_id", "pop_2025"]].merge(counts, on="city_id", how="left").fillna({"available_candidates": 0})
    city_order = city_order.sort_values(["available_candidates", "pop_2025"], ascending=[True, False])
    selected = []
    selected_xy = []
    for city_id in city_order["city_id"].astype(int):
        pool = available[available["city_id"].eq(city_id)].sort_values(
            ["primary_eligible", "match_score"], ascending=[False, True]
        )
        if pool.empty:
            pool = candidates[candidates["city_id"].eq(city_id)].sort_values(
                ["fallback_eligible", "match_score"], ascending=[False, True]
            )
        if pool.empty:
            raise ValueError(f"No land-centred control candidate for city_id={city_id}")
        choice = None
        relaxed_overlap = False
        for row in pool.itertuples(index=False):
            if not selected_xy:
                choice = row
                break
            distance = np.sqrt(
                (np.asarray(selected_xy)[:, 0] - row.candidate_x) ** 2
                + (np.asarray(selected_xy)[:, 1] - row.candidate_y) ** 2
            )
            if float(distance.min()) >= 110_000:
                choice = row
                break
        if choice is None:
            choice = next(pool.itertuples(index=False))
            relaxed_overlap = True
        record = choice._asdict()
        record["control_overlap_relaxed"] = relaxed_overlap
        if bool(record["primary_eligible"]):
            record["eligibility_contract"] = "primary"
        elif bool(record["secondary_eligible"]):
            record["eligibility_contract"] = "secondary"
        elif bool(record["strict_eligible"]):
            record["eligibility_contract"] = "strict_geometry_only"
        elif bool(record["relaxed_eligible"]):
            record["eligibility_contract"] = "relaxed_geometry_only"
        elif bool(record["fallback_eligible"]):
            record["eligibility_contract"] = "fallback"
        else:
            record["eligibility_contract"] = "outside_common_support"
        selected.append(record)
        selected_xy.append((choice.candidate_x, choice.candidate_y))
    controls = pd.DataFrame(selected).merge(city_meta, on="city_id", how="left", suffixes=("", "_city"))
    controls.to_csv(cache, index=False, encoding="utf-8-sig")
    return controls


def translated_control_bands(controls: pd.DataFrame) -> gpd.GeoDataFrame:
    cities = load_cities(min_pop=1_000_000, top_n=None).to_crs(MOLLWEIDE).set_index("city_id")
    records = []
    for row in controls.itertuples():
        core = affinity.translate(cities.loc[int(row.city_id), "geometry"], xoff=row.dx, yoff=row.dy)
        centre = core.centroid
        for zone, (inner, outer) in OUTER_RADII.items():
            geometry = core.buffer(outer).difference(core.buffer(inner))
            records.append(
                {
                    "pair_id": int(row.city_id),
                    "city_name": row.city_name,
                    "country": row.country,
                    "region": row.region,
                    "zone": zone,
                    "zone_area_km2": geometry.area / 1_000_000,
                    "control_x": centre.x,
                    "control_y": centre.y,
                    "geometry": geometry,
                }
            )
    return gpd.GeoDataFrame(records, crs=MOLLWEIDE)


def match_control_fires(controls: pd.DataFrame) -> pd.DataFrame:
    cache = OUT / "translated_control_fire_matches.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    bands_equal = translated_control_bands(controls)
    bands = bands_equal.to_crs("EPSG:4326")
    rows = []
    for year in YEARS:
        print(f"Matching translated controls: {year}", flush=True)
        fires = read_ignitions(year)
        joined = gpd.sjoin(
            fires,
            bands[["pair_id", "city_name", "country", "region", "zone", "zone_area_km2", "control_x", "control_y", "geometry"]],
            how="inner",
            predicate="within",
        )
        if joined.empty:
            continue
        joined_equal = joined.to_crs(MOLLWEIDE)
        joined["control_distance_m"] = np.sqrt(
            (joined_equal.geometry.x.to_numpy() - joined["control_x"].to_numpy()) ** 2
            + (joined_equal.geometry.y.to_numpy() - joined["control_y"].to_numpy()) ** 2
        )
        joined = joined.sort_values(["year_fire_id", "control_distance_m", "pair_id"]).drop_duplicates("year_fire_id")
        rows.append(
            pd.DataFrame(
                joined[
                    [
                        "year",
                        "year_fire_id",
                        "fire_ID",
                        "size",
                        "duration",
                        "speed",
                        "landcover",
                        "pair_id",
                        "city_name",
                        "country",
                        "region",
                        "zone",
                        "zone_area_km2",
                        "control_distance_m",
                    ]
                ]
            )
        )
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(cache, index=False, compression="gzip", encoding="utf-8-sig")
    return result


def annual_panel(controls: pd.DataFrame, control_matches: pd.DataFrame) -> pd.DataFrame:
    output = OUT / "city_control_annual_panel.csv.gz"
    if output.exists():
        return pd.read_csv(output)
    cities = load_cities(min_pop=1_000_000, top_n=None).to_crs(MOLLWEIDE)
    region = controls[["city_id", "region"]].drop_duplicates("city_id")
    city_area_rows = []
    for row in cities.itertuples():
        for zone, (inner, outer) in OUTER_RADII.items():
            geometry = row.geometry.buffer(outer).difference(row.geometry.buffer(inner))
            city_area_rows.append(
                {
                    "pair_id": int(row.city_id),
                    "city_name": row.city_name,
                    "country": row.country,
                    "zone": zone,
                    "zone_area_km2": geometry.area / 1_000_000,
                }
            )
    city_area = pd.DataFrame(city_area_rows).merge(region, left_on="pair_id", right_on="city_id", how="left").drop(columns="city_id")
    control_area = pd.DataFrame(translated_control_bands(controls).drop(columns="geometry"))[
        ["pair_id", "city_name", "country", "region", "zone", "zone_area_km2"]
    ]
    city_matches = pd.read_csv(EXISTING)
    city_matches = city_matches[city_matches["zone"].isin(OUTER_RADII)].copy()
    city_matches = city_matches.rename(columns={"city_id": "pair_id"})
    city_matches = city_matches.merge(region, left_on="pair_id", right_on="city_id", how="left").drop(columns="city_id")

    def aggregate(matches: pd.DataFrame, areas: pd.DataFrame, object_type: str) -> pd.DataFrame:
        data = matches.copy()
        data["landcover_weight"] = data["landcover"].map(LANDCOVER_WEIGHTS)
        data = data[data["landcover_weight"].notna()].copy()
        data["repi"] = data["size"].clip(lower=0) * data["landcover_weight"]
        grouped = data.groupby(["year", "pair_id", "zone"], as_index=False).agg(
            n_fires=("year_fire_id", "nunique"), fire_size=("size", "sum"), repi=("repi", "sum")
        )
        base = areas.merge(pd.DataFrame({"year": YEARS}), how="cross")
        result = base.merge(grouped, on=["year", "pair_id", "zone"], how="left")
        for column in ["n_fires", "fire_size", "repi"]:
            result[column] = result[column].fillna(0)
        result["object_type"] = object_type
        result["fire_density"] = result["n_fires"] / result["zone_area_km2"] * 1000
        result["fire_size_density"] = result["fire_size"] / result["zone_area_km2"] * 1000
        result["repi_density"] = result["repi"] / result["zone_area_km2"] * 1000
        return result

    panel = pd.concat(
        [aggregate(city_matches, city_area, "city"), aggregate(control_matches, control_area, "control")],
        ignore_index=True,
    )
    panel.to_csv(output, index=False, compression="gzip", encoding="utf-8-sig")
    return panel


def bootstrap_mean(values: pd.Series, iterations: int = 5000) -> tuple[float, float]:
    array = values.dropna().to_numpy(dtype=float)
    rng = np.random.default_rng(20260717)
    estimates = np.empty(iterations)
    for index in range(iterations):
        estimates[index] = rng.choice(array, size=len(array), replace=True).mean()
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def analyse(controls: pd.DataFrame, panel: pd.DataFrame) -> None:
    import statsmodels.formula.api as smf

    subset_ids = {
        "primary_common_support": set(controls.loc[controls["primary_eligible"], "city_id"].astype(int)),
        "secondary_common_support": set(controls.loc[controls["secondary_eligible"], "city_id"].astype(int)),
        "fallback_common_support": set(controls.loc[controls["fallback_eligible"], "city_id"].astype(int)),
        "all_matched": set(controls["city_id"].astype(int)),
    }
    balance_rows = []
    balance_columns = [
        "mean_temperature_c",
        "temperature_seasonality_c",
        "annual_precipitation",
        "precipitation_seasonality",
        "land_fraction",
    ]
    for subset, pair_ids in subset_ids.items():
        selected_controls = controls[controls["city_id"].isin(pair_ids)]
        for column in balance_columns:
            source = selected_controls[f"source_{column}"].to_numpy(dtype=float)
            matched = selected_controls[column].to_numpy(dtype=float)
            pooled = np.sqrt((np.var(source, ddof=1) + np.var(matched, ddof=1)) / 2)
            balance_rows.append(
                {
                    "analysis_subset": subset,
                    "n_pairs": len(selected_controls),
                    "covariate": column,
                    "source_mean": source.mean(),
                    "control_mean": matched.mean(),
                    "standardized_mean_difference": (source.mean() - matched.mean()) / pooled if pooled else 0,
                    "median_absolute_paired_difference": np.median(np.abs(source - matched)),
                }
            )
    balance = pd.DataFrame(balance_rows)
    balance.to_csv(OUT / "matched_covariate_balance.csv", index=False, encoding="utf-8-sig")

    combined = (
        panel.groupby(["pair_id", "city_name", "country", "region", "year", "object_type"], as_index=False)
        .agg(
            n_fires=("n_fires", "sum"),
            fire_size=("fire_size", "sum"),
            repi=("repi", "sum"),
            area_km2=("zone_area_km2", "sum"),
        )
    )
    for metric in ["n_fires", "fire_size", "repi"]:
        combined[f"{metric}_density"] = combined[metric] / combined["area_km2"] * 1000
        combined[f"log1p_{metric}_density"] = np.log1p(combined[f"{metric}_density"])
    combined["is_city"] = combined["object_type"].eq("city").astype(int)
    combined.to_csv(OUT / "combined_outer_city_control_panel.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")

    summary_rows = []
    model_rows = []
    for subset, pair_ids in subset_ids.items():
        subset_data = combined[combined["pair_id"].isin(pair_ids)].copy()
        for metric in ["repi_density", "fire_size_density", "n_fires_density"]:
            pivot = subset_data.pivot(index=["pair_id", "year"], columns="object_type", values=metric).dropna()
            pivot["difference"] = pivot["city"] - pivot["control"]
            pivot["log_difference"] = np.log1p(pivot["city"]) - np.log1p(pivot["control"])
            pair = pivot.groupby("pair_id").agg(
                city_mean=("city", "mean"),
                control_mean=("control", "mean"),
                mean_difference=("difference", "mean"),
                mean_log_difference=("log_difference", "mean"),
                positive_years=("difference", lambda value: int((value > 0).sum())),
            )
            low, high = bootstrap_mean(pair["mean_difference"])
            log_low, log_high = bootstrap_mean(pair["mean_log_difference"])
            statistic, p_value = wilcoxon(pair["mean_difference"], zero_method="wilcox", alternative="two-sided")
            summary_rows.append(
                {
                    "analysis_subset": subset,
                    "metric": metric,
                    "n_pairs": len(pair),
                    "city_mean": pair["city_mean"].mean(),
                    "control_mean": pair["control_mean"].mean(),
                    "paired_mean_difference": pair["mean_difference"].mean(),
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "paired_mean_log_difference": pair["mean_log_difference"].mean(),
                    "log_bootstrap_ci_low": log_low,
                    "log_bootstrap_ci_high": log_high,
                    "cities_with_positive_mean_difference": float((pair["mean_difference"] > 0).mean()),
                    "cities_positive_at_least_11_years": float((pair["positive_years"] >= 11).mean()),
                    "wilcoxon_statistic": statistic,
                    "wilcoxon_p_value": p_value,
                }
            )
            outcome = f"log1p_{metric}"
            model = smf.ols(f"{outcome} ~ is_city + C(pair_id) + C(year)", data=subset_data).fit(
                cov_type="cluster", cov_kwds={"groups": subset_data["pair_id"]}
            )
            coefficient = model.params["is_city"]
            model_rows.append(
                {
                    "analysis_subset": subset,
                    "metric": metric,
                    "n_pairs": len(pair),
                    "coefficient_log1p": coefficient,
                    "cluster_se": model.bse["is_city"],
                    "ci_low": model.conf_int().loc["is_city", 0],
                    "ci_high": model.conf_int().loc["is_city", 1],
                    "p_value": model.pvalues["is_city"],
                    "approx_percent_difference": np.expm1(coefficient) * 100,
                }
            )
            pair.reset_index().to_csv(
                OUT / f"paired_city_control_{subset}_{metric}.csv", index=False, encoding="utf-8-sig"
            )
    summary = pd.DataFrame(summary_rows)
    models = pd.DataFrame(model_rows)
    summary.to_csv(OUT / "paired_city_control_summary.csv", index=False, encoding="utf-8-sig")
    models.to_csv(OUT / "pair_year_fixed_effect_models.csv", index=False, encoding="utf-8-sig")

    repi = summary.loc[
        summary["metric"].eq("repi_density") & summary["analysis_subset"].eq("primary_common_support")
    ].iloc[0]
    repi_model = models.loc[
        models["metric"].eq("repi_density") & models["analysis_subset"].eq("primary_common_support")
    ].iloc[0]
    all_repi_model = models.loc[
        models["metric"].eq("repi_density") & models["analysis_subset"].eq("all_matched")
    ].iloc[0]
    strict_balance = balance[balance["analysis_subset"].eq("primary_common_support")]
    report = [
        "# City-association matched-control experiment",
        "",
        f"Primary climate-and-geometry-common-support pairs: {int(repi.n_pairs)} of {len(controls)}. "
        f"Secondary-common-support pairs: {controls['secondary_eligible'].sum()}. "
        f"Outside-common-support pairs: {(~controls['fallback_eligible']).sum()}. "
        f"Control-overlap relaxation: {controls['control_overlap_relaxed'].mean():.1%}.",
        "",
        f"Mean annual REPI density was {repi.city_mean:.3f} around cities and {repi.control_mean:.3f} around translated controls. "
        f"The paired mean difference was {repi.paired_mean_difference:.3f} "
        f"(city-bootstrap 95% CI {repi.bootstrap_ci_low:.3f} to {repi.bootstrap_ci_high:.3f}).",
        "",
        f"In the pair and year fixed-effect model, the city coefficient was {repi_model.coefficient_log1p:.4f} "
        f"(95% CI {repi_model.ci_low:.4f} to {repi_model.ci_high:.4f}; p={repi_model.p_value:.4g}), "
        f"corresponding to an approximate {repi_model.approx_percent_difference:.1f}% difference on the log1p scale.",
        "",
        f"Cities with a positive 22-year paired mean: {repi.cities_with_positive_mean_difference:.1%}; "
        f"cities positive in at least 11 of 22 years: {repi.cities_positive_at_least_11_years:.1%}.",
        "",
        f"Maximum absolute covariate SMD in the primary sample: "
        f"{strict_balance['standardized_mean_difference'].abs().max():.3f}.",
        "",
        f"All-pair sensitivity model: {all_repi_model.approx_percent_difference:.1f}% "
        f"(95% CI on log1p scale {all_repi_model.ci_low:.4f} to {all_repi_model.ci_high:.4f}; "
        f"p={all_repi_model.p_value:.4g}).",
        "",
        "The experiment tests city centring, not causal urbanization. Controls are non-city-centred regional locations; their wider rings may contain smaller settlements.",
    ]
    (OUT / "city_association_matched_control_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["controls", "gfa", "analysis", "all"], default="all")
    args = parser.parse_args()
    controls = build_controls()
    print(
        f"Controls built: {len(controls)}; primary={controls['primary_eligible'].mean():.1%}; "
        f"secondary={controls['secondary_eligible'].mean():.1%}; "
        f"overlap relaxation={controls['control_overlap_relaxed'].mean():.1%}",
        flush=True,
    )
    if args.stage == "controls":
        return
    matches = match_control_fires(controls)
    if args.stage == "gfa":
        return
    panel = annual_panel(controls, matches)
    analyse(controls, panel)


if __name__ == "__main__":
    main()
