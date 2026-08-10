from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from linearmodels.panel import PanelOLS

from plot_style import SCI_COLORS, apply_sci_style, clean_axes, save_manuscript_figure


ROOT = Path(__file__).resolve().parents[3]
EVENTS = ROOT / "outputs" / "wind_connected_pressure_pop1m" / "candidate_fire_event_wind_alignment.csv.gz"
ANNUAL = ROOT / "outputs" / "reference_mitigation_potential_pop1m" / "annual_city_zone_reference_mitigation_panel.csv"
TYPOLOGY = ROOT / "outputs" / "annual_concentration_landcover_drivers_pop1m" / "all_city_zone_landcover_typology.csv"
CROP_RAW = ROOT / "data" / "raw" / "crop_calendar_sacks" / "All_data_with_climate.csv"
CROP_VALID = ROOT / "outputs" / "crop_calendar_validation_pop1m" / "city_zone_crop_calendar_validation.csv"
CLIMATE = ROOT / "data" / "raw" / "era5_monthly_climate"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
OUT = ROOT / "outputs" / "climate_crop_management_annual_panel_pop1m"
SOURCE = ROOT / "outputs" / "manuscript_ready_package" / "05_source_data" / "FigS20_climate_crop_management_annual_panel"
FIG = ROOT / "outputs" / "manuscript_ready_package" / "03_figures"
CACHE = OUT / "event_climate_crop_month_panel.csv.gz"

MONTH_MID_DOY = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)
COUNTRY_ALIASES = {
    "viet nam": "vietnam",
    "iran islamic republic of": "iran",
    "united states of america": "united states",
    "usa": "united states",
}
PATHWAY = {
    "Croplands": "Cropland-managed",
    "Grasslands": "Open vegetation",
    "Savannas": "Open vegetation",
    "Woody savannas": "Open vegetation",
}


def normalize_name(value: str) -> str:
    text = str(value).strip().lower()
    return COUNTRY_ALIASES.get(text, text)


def haversine_km(lon1: float, lat1: float, lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    radius = 6371.0088
    lon1_r, lat1_r = np.radians(lon1), np.radians(lat1)
    lon2_r, lat2_r = np.radians(lon2), np.radians(lat2)
    dlon, dlat = lon2_r - lon1_r, lat2_r - lat1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return radius * 2 * np.arcsin(np.sqrt(a))


def in_circular_interval(day: float, start: float, end: float) -> bool:
    if pd.isna(start) or pd.isna(end):
        return False
    if end <= 365:
        return start <= day <= end if start <= end else day >= start or day <= end
    return day >= start or day <= end - 365


def month_support(crops: pd.DataFrame, month: int) -> float:
    if crops.empty:
        return np.nan
    weights = crops["match_weight"].to_numpy(dtype=float)
    day = MONTH_MID_DOY[month - 1]
    supported = np.array(
        [in_circular_interval(day, row["Harvest.start"], float(row["Harvest.end"]) + 60) for _, row in crops.iterrows()],
        dtype=float,
    )
    return float(np.average(supported, weights=weights))


def crop_support_lookup() -> pd.DataFrame:
    crop = pd.read_csv(CROP_RAW).rename(columns=lambda name: str(name))
    crop = crop.rename(columns={crop.columns[0]: "row_id"})
    for column in ["lat.avg", "lon.avg", "harvested.area", "Harvest.start", "Harvest.end"]:
        crop[column] = pd.to_numeric(crop[column], errors="coerce")
    crop = crop.loc[
        crop["lat.avg"].notna()
        & crop["lon.avg"].notna()
        & crop["harvested.area"].fillna(0).gt(0)
        & crop["Harvest.start"].notna()
        & crop["Harvest.end"].notna()
    ].copy()
    crop["location_norm"] = crop["Location"].map(normalize_name)
    cities = pd.read_csv(CROP_VALID)
    rows = []
    for city in cities.itertuples(index=False):
        distances = haversine_km(city.lon, city.lat, crop["lon.avg"].to_numpy(), crop["lat.avg"].to_numpy())
        candidates = crop.assign(distance_km=distances)
        nearest = candidates.nsmallest(24, "distance_km")
        exact = candidates.loc[candidates["location_norm"] == normalize_name(city.country)].nsmallest(8, "distance_km")
        candidates = pd.concat([nearest, exact]).drop_duplicates("Data.ID").head(24).copy()
        candidates["match_weight"] = candidates["harvested.area"].clip(lower=0) / (1 + candidates["distance_km"] / 250)
        if candidates["match_weight"].sum() <= 0:
            candidates["match_weight"] = 1.0
        for month in range(1, 13):
            rows.append(
                {
                    "city_id": int(city.city_id),
                    "zone": city.zone,
                    "calendar_month": month,
                    "harvest_post60_support": month_support(candidates, month),
                }
            )
    return pd.DataFrame(rows)


def climate_grid_lookup(events: pd.DataFrame) -> pd.DataFrame:
    points = events[["grid_lat", "grid_lon"]].drop_duplicates().sort_values(["grid_lat", "grid_lon"])
    lat_da = xr.DataArray(points["grid_lat"].to_numpy(), dims="point")
    lon_da = xr.DataArray(points["grid_lon"].to_numpy(), dims="point")
    frames = []
    for year in range(2001, 2025):
        path = CLIMATE / f"era5_monthly_temperature_precipitation_{year}.nc"
        if not path.exists():
            raise FileNotFoundError(path)
        with xr.open_dataset(path) as ds:
            sampled = ds[["t2m", "tp"]].sel(latitude=lat_da, longitude=lon_da, method="nearest")
            for month_index, timestamp in enumerate(pd.to_datetime(sampled["valid_time"].to_numpy())):
                frames.append(
                    pd.DataFrame(
                        {
                            "grid_lat": sampled["latitude"].to_numpy(),
                            "grid_lon": sampled["longitude"].to_numpy(),
                            "calendar_year": int(timestamp.year),
                            "calendar_month": int(timestamp.month),
                            "t2m_k": sampled["t2m"].isel(valid_time=month_index).to_numpy(),
                            "tp_m_day": sampled["tp"].isel(valid_time=month_index).to_numpy(),
                        }
                    )
                )
        print(f"sampled climate grid {year}: {len(points):,} cells")
    lookup = pd.concat(frames, ignore_index=True)
    for variable in ["t2m_k", "tp_m_day"]:
        grouped = lookup.groupby(["grid_lat", "grid_lon", "calendar_month"])[variable]
        mean = grouped.transform("mean")
        std = grouped.transform("std").replace(0, np.nan)
        lookup[f"{variable}_anomaly_z"] = (lookup[variable] - mean) / std
    lookup["hot_anomaly_z"] = lookup["t2m_k_anomaly_z"]
    lookup["dry_anomaly_z"] = -lookup["tp_m_day_anomaly_z"]
    return lookup


def build_event_panel() -> pd.DataFrame:
    events = pd.read_csv(EVENTS)
    events["date"] = pd.to_datetime(events["start_date"], errors="coerce")
    events["calendar_year"] = events["date"].dt.year.astype(int)
    events["calendar_month"] = events["date"].dt.month.astype(int)
    events["grid_lat"] = (events["fire_lat"] * 4).round() / 4
    events["grid_lon"] = ((np.mod(events["fire_lon"], 360) * 4).round() / 4) % 360
    lookup = climate_grid_lookup(events)
    events = events.merge(
        lookup[["grid_lat", "grid_lon", "calendar_year", "calendar_month", "hot_anomaly_z", "dry_anomaly_z"]],
        on=["grid_lat", "grid_lon", "calendar_year", "calendar_month"],
        how="left",
        validate="many_to_one",
    )
    crop_lookup = crop_support_lookup()
    events = events.merge(crop_lookup, on=["city_id", "zone", "calendar_month"], how="left", validate="many_to_one")
    events["is_cropland"] = events["landcover"].eq("Croplands")
    events["cropland_weight"] = events["event_repi_weight"] * events["is_cropland"]
    events["harvest_timing_weighted"] = events["cropland_weight"] * events["harvest_post60_support"].fillna(0)
    events.to_csv(CACHE, index=False, compression="gzip")
    return events


def weighted_mean(frame: pd.DataFrame, value: str, weight: str = "event_repi_weight") -> float:
    valid = frame[value].notna() & frame[weight].gt(0)
    return float(np.average(frame.loc[valid, value], weights=frame.loc[valid, weight])) if valid.any() else np.nan


def build_annual_panel(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, frame in events.groupby(["year", "city_id", "zone"], sort=True):
        total_weight = float(frame["event_repi_weight"].sum())
        cropland_weight = float(frame["cropland_weight"].sum())
        cropland_events = frame.loc[frame["is_cropland"]]
        cropland_event_share = len(cropland_events) / len(frame) if len(frame) else np.nan
        unweighted_harvest_support = float(cropland_events["harvest_post60_support"].mean()) if len(cropland_events) else np.nan
        rows.append(
            {
                "year": int(keys[0]),
                "city_id": int(keys[1]),
                "zone": keys[2],
                "hot_anomaly_z": weighted_mean(frame, "hot_anomaly_z"),
                "dry_anomaly_z": weighted_mean(frame, "dry_anomaly_z"),
                "hot_anomaly_unweighted_z": float(frame["hot_anomaly_z"].mean()),
                "dry_anomaly_unweighted_z": float(frame["dry_anomaly_z"].mean()),
                "cropland_repi_share": cropland_weight / total_weight if total_weight else np.nan,
                "harvest_timing_index": float(frame["harvest_timing_weighted"].sum()) / total_weight if total_weight else np.nan,
                "cropland_harvest_support": float(frame["harvest_timing_weighted"].sum()) / cropland_weight if cropland_weight else np.nan,
                "cropland_event_share": cropland_event_share,
                "harvest_timing_event_index": cropland_event_share * unweighted_harvest_support if pd.notna(unweighted_harvest_support) else 0.0,
                "n_event_links": len(frame),
            }
        )
    climate = pd.DataFrame(rows)
    annual = pd.read_csv(ANNUAL).merge(climate, on=["year", "city_id", "zone"], how="left", validate="one_to_one")
    typology = pd.read_csv(TYPOLOGY)[["city_id", "zone", "dominant_landcover"]].drop_duplicates()
    annual = annual.merge(typology, on=["city_id", "zone"], how="left", validate="many_to_one")
    annual["pathway"] = annual["dominant_landcover"].map(PATHWAY).fillna("Other")
    annual["unit_id"] = annual["city_id"].astype(str) + "__" + annual["zone"]
    annual["arle_density"] = annual["avoidable_emission_proxy"] / annual["zone_area_km2"] * 1000
    annual["log1p_arle_density"] = np.log1p(annual["arle_density"].clip(lower=0))
    annual["above_reference"] = annual["avoidable_emission_proxy"].gt(0).astype(float)
    annual["hot_dry_interaction"] = annual["hot_anomaly_z"] * annual["dry_anomaly_z"]
    annual["hot_dry_unweighted_interaction"] = annual["hot_anomaly_unweighted_z"] * annual["dry_anomaly_unweighted_z"]
    for column in [
        "hot_anomaly_z", "dry_anomaly_z", "hot_dry_interaction", "cropland_repi_share", "harvest_timing_index",
        "hot_anomaly_unweighted_z", "dry_anomaly_unweighted_z", "hot_dry_unweighted_interaction",
        "cropland_event_share", "harvest_timing_event_index",
    ]:
        scale = annual[column].std(ddof=1)
        annual[f"std_{column}"] = (annual[column] - annual[column].mean()) / scale if scale > 0 else np.nan
    return annual


def fit_panel(data: pd.DataFrame, outcome: str, sample: str, predictors: list[str], aggregation: str) -> pd.DataFrame:
    frame = data.copy()
    if sample == "Cropland-managed":
        frame = frame.loc[frame["pathway"] == sample]
    elif sample == "Open vegetation":
        frame = frame.loc[frame["pathway"] == sample]
    frame = frame.dropna(subset=[outcome] + predictors).set_index(["unit_id", "year"]).sort_index()
    result = PanelOLS(frame[outcome], frame[predictors], entity_effects=True, time_effects=True, drop_absorbed=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    rows = []
    for predictor in result.params.index:
        rows.append(
            {
                "outcome": outcome,
                "sample": sample,
                "aggregation": aggregation,
                "predictor": predictor,
                "coefficient": result.params[predictor],
                "standard_error": result.std_errors[predictor],
                "ci_low": result.params[predictor] - 1.96 * result.std_errors[predictor],
                "ci_high": result.params[predictor] + 1.96 * result.std_errors[predictor],
                "p_value": result.pvalues[predictor],
                "n_observations": result.nobs,
                "n_units": frame.index.get_level_values("unit_id").nunique(),
                "r_squared_within": result.rsquared_within,
            }
        )
    return pd.DataFrame(rows)


def two_way_demean(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column] - frame.groupby("unit_id")[column].transform("mean") - frame.groupby("year")[column].transform("mean") + frame[column].mean()


def plot_figure(panel: pd.DataFrame, estimates: pd.DataFrame) -> None:
    apply_sci_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.0), gridspec_kw={"hspace": 0.38, "wspace": 0.30})
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    labels = {
        "std_hot_anomaly_z": "Hot anomaly",
        "std_dry_anomaly_z": "Dry anomaly",
        "std_hot_dry_interaction": "Hot x dry",
        "std_cropland_repi_share": "Cropland share",
        "std_harvest_timing_index": "Harvest-timing index",
    }
    colors = {"All": SCI_COLORS["blue"], "Cropland-managed": SCI_COLORS["orange"], "Open vegetation": SCI_COLORS["green"]}
    order = list(labels)
    y = np.arange(len(order))
    outcome_est = estimates.loc[(estimates["outcome"] == "log1p_arle_density") & (estimates["aggregation"] == "repi_weighted")]
    for offset, sample in zip([-0.18, 0, 0.18], ["All", "Cropland-managed", "Open vegetation"]):
        frame = outcome_est.loc[outcome_est["sample"] == sample].set_index("predictor").reindex(order)
        valid = frame["coefficient"].notna()
        ax_a.errorbar(
            frame.loc[valid, "coefficient"], y[valid] + offset,
            xerr=[frame.loc[valid, "coefficient"] - frame.loc[valid, "ci_low"], frame.loc[valid, "ci_high"] - frame.loc[valid, "coefficient"]],
            fmt="o", color=colors[sample], capsize=2.5, label=sample
        )
    ax_a.axvline(0, color="#555555", linewidth=0.8)
    ax_a.set_yticks(y, [labels[item] for item in order])
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Coefficient for log(1 + ARLE density) (95% CI)")
    clean_axes(ax_a, "x")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    ax_a.set_title("a  Annual pressure intensity", loc="left", fontweight="bold")

    occur = estimates.loc[(estimates["outcome"] == "above_reference") & (estimates["aggregation"] == "repi_weighted")]
    for offset, sample in zip([-0.18, 0, 0.18], ["All", "Cropland-managed", "Open vegetation"]):
        frame = occur.loc[occur["sample"] == sample].set_index("predictor").reindex(order)
        valid = frame["coefficient"].notna()
        ax_b.errorbar(
            frame.loc[valid, "coefficient"], y[valid] + offset,
            xerr=[frame.loc[valid, "coefficient"] - frame.loc[valid, "ci_low"], frame.loc[valid, "ci_high"] - frame.loc[valid, "coefficient"]],
            fmt="o", color=colors[sample], capsize=2.5, label=sample
        )
    ax_b.axvline(0, color="#555555", linewidth=0.8)
    ax_b.set_yticks(y, [labels[item] for item in order])
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Change in annual above-reference probability (95% CI)")
    clean_axes(ax_b, "x")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    ax_b.set_title("b  Annual occurrence margin", loc="left", fontweight="bold")

    analysis = panel.dropna(subset=["log1p_arle_density", "std_hot_anomaly_z", "std_dry_anomaly_z"]).copy()
    analysis["outcome_within"] = two_way_demean(analysis, "log1p_arle_density")
    analysis["hot_dry_score"] = (analysis["std_hot_anomaly_z"] + analysis["std_dry_anomaly_z"]) / 2
    analysis["climate_within"] = two_way_demean(analysis, "hot_dry_score")
    analysis["bin"] = pd.qcut(analysis["climate_within"], 10, labels=False, duplicates="drop")
    bins = analysis.groupby("bin", as_index=False).agg(x=("climate_within", "mean"), y=("outcome_within", "mean"), se=("outcome_within", lambda value: value.std(ddof=1) / np.sqrt(len(value))))
    ax_c.errorbar(bins["x"], bins["y"], yerr=1.96 * bins["se"], fmt="o-", color=SCI_COLORS["blue"], capsize=2.5)
    ax_c.axhline(0, color="#777777", linewidth=0.7)
    ax_c.set_xlabel("Within-unit hot-dry anomaly score (decile mean)")
    ax_c.set_ylabel("Within-unit log(1 + ARLE density)")
    clean_axes(ax_c, "both")
    ax_c.set_title("c  Two-way-demeaned annual relation", loc="left", fontweight="bold")

    sensitivity_rows = []
    for keys, frame in analysis.groupby(["city_id", "city_name", "country", "lon", "lat"], sort=True):
        sensitivity_rows.append(
            {
                "city_id": keys[0],
                "city_name": keys[1],
                "country": keys[2],
                "lon": keys[3],
                "lat": keys[4],
                "climate_pressure_correlation": frame["climate_within"].corr(frame["outcome_within"]),
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)
    land = gpd.read_file(LAND).to_crs(4326)
    land.plot(ax=ax_d, color="#F1F2F2", edgecolor="#A8ADB3", linewidth=0.35)
    points = ax_d.scatter(
        sensitivity["lon"], sensitivity["lat"], c=sensitivity["climate_pressure_correlation"],
        cmap="RdBu_r", vmin=-0.65, vmax=0.65, s=28, edgecolor="white", linewidth=0.45, zorder=3
    )
    ax_d.set_xlim(-180, 180)
    ax_d.set_ylim(-60, 85)
    ax_d.set_xticks(np.arange(-180, 181, 60))
    ax_d.set_yticks(np.arange(-60, 91, 30))
    ax_d.set_xlabel("Longitude")
    ax_d.set_ylabel("Latitude")
    ax_d.grid(color="#D9D9D9", linewidth=0.45, alpha=0.6)
    colorbar = fig.colorbar(points, ax=ax_d, orientation="horizontal", fraction=0.055, pad=0.17)
    colorbar.set_label("City-level hot-dry versus ARLE correlation")
    ax_d.set_title("d  Spatial heterogeneity", loc="left", fontweight="bold")

    save_manuscript_figure(fig, FIG, "FigS20", "climate_crop_management_annual_panel")
    plt.close(fig)
    sensitivity.to_csv(SOURCE / "figs20_city_climate_pressure_correlations.csv", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(CACHE) if CACHE.exists() else build_event_panel()
    panel = build_annual_panel(events)
    base = ["std_hot_anomaly_z", "std_dry_anomaly_z", "std_hot_dry_interaction"]
    managed = base + ["std_cropland_repi_share", "std_harvest_timing_index"]
    base_unweighted = ["std_hot_anomaly_unweighted_z", "std_dry_anomaly_unweighted_z", "std_hot_dry_unweighted_interaction"]
    managed_unweighted = base_unweighted + ["std_cropland_event_share", "std_harvest_timing_event_index"]
    estimates = []
    for outcome in ["log1p_arle_density", "above_reference"]:
        estimates.append(fit_panel(panel, outcome, "All", managed, "repi_weighted"))
        estimates.append(fit_panel(panel, outcome, "Cropland-managed", managed, "repi_weighted"))
        estimates.append(fit_panel(panel, outcome, "Open vegetation", base, "repi_weighted"))
        estimates.append(fit_panel(panel, outcome, "All", managed_unweighted, "event_unweighted"))
        estimates.append(fit_panel(panel, outcome, "Cropland-managed", managed_unweighted, "event_unweighted"))
        estimates.append(fit_panel(panel, outcome, "Open vegetation", base_unweighted, "event_unweighted"))
    estimates = pd.concat(estimates, ignore_index=True)
    panel.to_csv(OUT / "annual_climate_crop_management_panel.csv.gz", index=False, compression="gzip")
    estimates.to_csv(OUT / "annual_panel_fixed_effect_estimates.csv", index=False)
    panel.to_csv(SOURCE / "figs20_annual_panel.csv.gz", index=False, compression="gzip")
    estimates.to_csv(SOURCE / "figs20_fixed_effect_estimates.csv", index=False)
    plot_figure(panel, estimates)
    print(estimates.to_string(index=False))


if __name__ == "__main__":
    main()
