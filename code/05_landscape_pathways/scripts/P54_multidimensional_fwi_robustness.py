from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import xarray as xr
from linearmodels.panel import PanelOLS
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import transform as shp_transform


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "cems_fwi_era5_025"
GHSL = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
GHSL_LAYER = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
WORLD = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
PANEL = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_annual_panel.csv.gz"
)
RECURRENCE = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_recurrence_units.csv"
)
TEMPORAL = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_temporal_validation_units.csv"
)
VIIRS = (
    ROOT
    / "outputs"
    / "independent_viirs_validation_pop1m"
    / "viirs_city_zone_annual_analysis_panel.parquet"
)
OUT = ROOT / "outputs" / "multidimensional_fwi_robustness_pop1m"
FIG = OUT / "figures"
PANELS = FIG / "independent_panels"

YEARS = list(range(2002, 2024))
RADII = {
    "periurban_4p8_25km": (4_800, 25_000),
    "extended_25_50km": (25_000, 50_000),
}
PATHWAY_ORDER = ["Cropland-managed", "Open vegetation", "Forest", "Other"]
QUADRANT_ORDER = [
    "Elevated fire, non-high extreme-FWI frequency",
    "Elevated fire, high extreme-FWI frequency",
    "Not elevated, high extreme-FWI frequency",
    "Neither elevated nor high extreme-FWI frequency",
]
COLORS = {
    "blue": "#5E81AC",
    "blue_light": "#B8C8DC",
    "gold": "#D9A441",
    "gold_light": "#F0D7A1",
    "pink": "#C9798D",
    "olive": "#8C9A63",
    "ink": "#2F343B",
    "grey": "#A6ABB2",
    "light_grey": "#E6E8EB",
}


def clean_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(column).replace("\ufeff", "") for column in frame.columns]
    return frame


def first_netcdf() -> Path:
    files = sorted(RAW.glob("20[0-2][0-9]/*.nc")) + sorted(
        RAW.glob("20[0-2][0-9]/*.nc4")
    )
    if not files:
        raise FileNotFoundError(
            "No CEMS FWI NetCDF files found. Run P53_download_cems_fwi.py first."
        )
    return files[0]


def coordinate_names(dataset: xr.Dataset) -> tuple[str, str, str]:
    lat = next(
        (name for name in ["latitude", "lat"] if name in dataset.coords), None
    )
    lon = next(
        (name for name in ["longitude", "lon"] if name in dataset.coords), None
    )
    time = next(
        (name for name in ["valid_time", "time", "date"] if name in dataset.coords),
        None,
    )
    if not all([lat, lon, time]):
        raise ValueError(f"Unrecognized coordinates: {list(dataset.coords)}")
    return lat, lon, time


def variable_kind(name: str, variable: xr.DataArray) -> str | None:
    text = " ".join(
        [
            name,
            str(variable.attrs.get("long_name", "")),
            str(variable.attrs.get("standard_name", "")),
        ]
    ).lower()
    if name.lower() in {"fwi", "fire_weather_index"} or "fire weather index" in text:
        return "fwi"
    if name.lower() in {
        "dsr",
        "fire_daily_severity_rating",
        "daily_severity_rating",
    } or ("daily severity" in text and "fire" in text):
        return "dsr"
    return None


def load_zones() -> gpd.GeoDataFrame:
    panel = pd.read_csv(PANEL, usecols=["city_id", "zone"]).drop_duplicates()
    panel = panel[panel["zone"].isin(RADII)].copy()
    cities = clean_columns(gpd.read_file(GHSL, layer=GHSL_LAYER))
    cities = cities.rename(columns={"ID_UC_G0": "city_id"})
    cities["city_id"] = pd.to_numeric(cities["city_id"], errors="coerce")
    cities = cities.dropna(subset=["city_id"]).copy()
    cities["city_id"] = cities["city_id"].astype(int)
    cities = cities[cities["city_id"].isin(panel["city_id"])][
        ["city_id", "geometry"]
    ].copy()
    if len(cities) != panel["city_id"].nunique():
        raise ValueError("GHSL city geometry coverage is incomplete")

    rows = []
    for row in panel.itertuples(index=False):
        geometry = cities.loc[cities["city_id"] == row.city_id, "geometry"].iloc[0]
        inner, outer = RADII[row.zone]
        rows.append(
            {
                "city_id": int(row.city_id),
                "zone": row.zone,
                "geometry": geometry.buffer(outer).difference(geometry.buffer(inner)),
            }
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=cities.crs)


def build_fwi_grid_weights(zones: gpd.GeoDataFrame) -> pd.DataFrame:
    cache = OUT / "cems025_city_zone_area_weights.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    with xr.open_dataset(first_netcdf()) as dataset:
        lat_name, lon_name, _ = coordinate_names(dataset)
        latitudes = np.asarray(dataset[lat_name].values, dtype=float)
        longitudes_raw = np.asarray(dataset[lon_name].values, dtype=float)
    longitudes = ((longitudes_raw + 180.0) % 360.0) - 180.0
    if len(latitudes) < 700 or len(longitudes) < 1400:
        raise ValueError("Expected the deterministic 0.25-degree CEMS grid")

    to_wgs = Transformer.from_crs(zones.crs, "EPSG:4326", always_xy=True).transform
    to_equal = Transformer.from_crs("EPSG:4326", zones.crs, always_xy=True).transform
    rows = []
    for number, zone in enumerate(zones.itertuples(index=False), start=1):
        centroid_wgs = shp_transform(to_wgs, zone.geometry.centroid)
        centre_lon = float(centroid_wgs.x)
        centre_lat = float(centroid_wgs.y)
        lat_candidates = np.flatnonzero(np.abs(latitudes - centre_lat) <= 1.5)
        lon_distance = np.abs(((longitudes - centre_lon + 180.0) % 360.0) - 180.0)
        lon_candidates = np.flatnonzero(lon_distance <= 2.0)
        for lat_index in lat_candidates:
            latitude = float(latitudes[lat_index])
            for lon_index in lon_candidates:
                longitude = float(longitudes[lon_index])
                cell_wgs = box(
                    longitude - 0.125,
                    latitude - 0.125,
                    longitude + 0.125,
                    latitude + 0.125,
                )
                cell = shp_transform(to_equal, cell_wgs)
                intersection = zone.geometry.intersection(cell).area
                if intersection <= 0:
                    continue
                rows.append(
                    {
                        "city_id": zone.city_id,
                        "zone": zone.zone,
                        "lat_index": int(lat_index),
                        "lon_index": int(lon_index),
                        "latitude": latitude,
                        "longitude": longitude,
                        "intersection_km2": intersection / 1e6,
                    }
                )
        if number % 100 == 0:
            print(f"FWI grid weights: {number}/{len(zones)} zones", flush=True)
    weights = pd.DataFrame(rows)
    coverage = weights.groupby(["city_id", "zone"])["intersection_km2"].sum()
    if len(coverage) != len(zones):
        raise ValueError("At least one city-zone has no CEMS grid intersection")
    weights.to_parquet(cache, index=False)
    return weights


def extract_year(
    year: int, point_index: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    files = sorted((RAW / str(year)).glob("*.nc")) + sorted(
        (RAW / str(year)).glob("*.nc4")
    )
    if not files:
        raise FileNotFoundError(f"Missing CEMS files for {year}")

    pieces: dict[str, list[tuple[pd.DatetimeIndex, np.ndarray]]] = {
        "fwi": [],
        "dsr": [],
    }
    point_lat = point_index["lat_index"].to_numpy(dtype=int)
    point_lon = point_index["lon_index"].to_numpy(dtype=int)
    for path in files:
        with xr.open_dataset(path, mask_and_scale=True) as dataset:
            lat_name, lon_name, time_name = coordinate_names(dataset)
            dates = pd.DatetimeIndex(pd.to_datetime(dataset[time_name].values))
            for name, variable in dataset.data_vars.items():
                kind = variable_kind(name, variable)
                if kind is None or time_name not in variable.dims:
                    continue
                ordered = variable.transpose(time_name, lat_name, lon_name)
                selected_blocks = []
                chunk_days = int(
                    variable.encoding.get("chunksizes", (73,))[0] or 73
                )
                for start in range(0, len(dates), chunk_days):
                    stop = min(start + chunk_days, len(dates))
                    spatial_block = np.asarray(
                        ordered.isel({time_name: slice(start, stop)}).values,
                        dtype=np.float32,
                    )
                    selected_blocks.append(spatial_block[:, point_lat, point_lon])
                selected = np.concatenate(selected_blocks, axis=0)
                pieces[kind].append(
                    (dates, selected)
                )

    outputs = {}
    common_dates = None
    for kind, parts in pieces.items():
        if not parts:
            raise ValueError(f"{year}: CEMS {kind.upper()} variable not found")
        dates = pd.DatetimeIndex(np.concatenate([part[0].values for part in parts]))
        values = np.concatenate([part[1] for part in parts], axis=0)
        order = np.argsort(dates.values)
        dates = dates[order]
        values = values[order]
        keep = ~dates.duplicated(keep="first")
        dates = dates[keep]
        values = values[keep]
        outputs[kind] = values
        if common_dates is None:
            common_dates = dates
        elif not common_dates.equals(dates):
            raise ValueError(f"{year}: FWI and DSR dates do not align")
    if set(common_dates.year) != {year}:
        raise ValueError(f"{year}: unexpected dates in CEMS files")
    return outputs["fwi"], outputs["dsr"], common_dates


def climatological_day(dates: pd.DatetimeIndex) -> np.ndarray:
    day = dates.dayofyear.to_numpy().astype(int)
    leap = dates.is_leap_year
    after_february = dates.month.to_numpy() > 2
    day[leap & after_february] -= 1
    day[(dates.month == 2) & (dates.day == 29)] = 59
    return day - 1


def local_extreme_thresholds(
    daily_fwi: np.ndarray, dates: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    day = climatological_day(dates)
    thresholds95 = np.full((365, daily_fwi.shape[1]), np.nan, dtype=np.float32)
    thresholds98 = np.full_like(thresholds95, np.nan)
    for centre in range(365):
        distance = np.minimum((day - centre) % 365, (centre - day) % 365)
        sample = daily_fwi[distance <= 4]
        quantiles = np.nanquantile(sample, [0.95, 0.98], axis=0)
        thresholds95[centre] = quantiles[0].astype(np.float32)
        thresholds98[centre] = quantiles[1].astype(np.float32)
        if (centre + 1) % 60 == 0:
            print(f"Local FWI climatology: {centre + 1}/365 days", flush=True)
    return thresholds95, thresholds98


def summarize_cells(
    point_index: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache = OUT / "cems025_cell_year_fire_weather.parquet"
    daily_cache = OUT / "cems025_extracted_daily_fwi.npy"
    date_cache = OUT / "cems025_extracted_daily_dates.csv"
    if cache.exists():
        return pd.read_parquet(cache), pd.read_csv(date_cache, parse_dates=["date"])

    fwi_years = []
    dsr_years = []
    date_parts = []
    for year in YEARS:
        fwi, dsr, dates = extract_year(year, point_index)
        fwi_years.append(fwi)
        dsr_years.append(dsr)
        date_parts.append(dates)
        print(f"{year}: extracted {len(dates)} daily fields", flush=True)
    all_fwi = np.concatenate(fwi_years, axis=0)
    all_dsr = np.concatenate(dsr_years, axis=0)
    all_dates = pd.DatetimeIndex(
        np.concatenate([dates.values for dates in date_parts])
    )
    np.save(daily_cache, all_fwi)
    pd.DataFrame({"date": all_dates}).to_csv(date_cache, index=False)

    threshold95, threshold98 = local_extreme_thresholds(all_fwi, all_dates)
    day = climatological_day(all_dates)
    summaries = []
    start = 0
    for year, fwi, dsr, dates in zip(YEARS, fwi_years, dsr_years, date_parts):
        stop = start + len(dates)
        annual_day = day[start:stop]
        high95 = fwi > threshold95[annual_day]
        high98 = fwi > threshold98[annual_day]
        frame = point_index.copy()
        frame["year"] = year
        frame["fwi_mean"] = np.nanmean(fwi, axis=0)
        frame["fwi_p95"] = np.nanquantile(fwi, 0.95, axis=0)
        frame["fwi_max"] = np.nanmax(fwi, axis=0)
        frame["fwi95_days"] = np.nansum(high95, axis=0)
        frame["fwi98_days"] = np.nansum(high98, axis=0)
        frame["fwi30_days"] = np.nansum(fwi >= 30.0, axis=0)
        frame["fwi50_days"] = np.nansum(fwi >= 50.0, axis=0)
        frame["dsr_mean"] = np.nanmean(dsr, axis=0)
        frame["valid_day_fraction"] = np.isfinite(fwi).mean(axis=0)
        summaries.append(frame)
        start = stop
    cell_year = pd.concat(summaries, ignore_index=True)
    cell_year.to_parquet(cache, index=False)
    return cell_year, pd.DataFrame({"date": all_dates})


def weighted_mean(group: pd.DataFrame, column: str) -> float:
    valid = group[column].notna() & (group["intersection_km2"] > 0)
    if not valid.any():
        return np.nan
    return float(
        np.average(group.loc[valid, column], weights=group.loc[valid, "intersection_km2"])
    )


def robust_z(series: pd.Series) -> pd.Series:
    median = series.median()
    mad = (series - median).abs().median()
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= 0:
        scale = series.std(ddof=0)
    if not np.isfinite(scale) or scale <= 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - median) / scale


def aggregate_city_zones(
    weights: pd.DataFrame, cell_year: pd.DataFrame
) -> pd.DataFrame:
    cache = OUT / "city_zone_year_fire_weather.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    joined = weights.merge(
        cell_year, on=["lat_index", "lon_index", "latitude", "longitude"]
    )
    metrics = [
        "fwi_mean",
        "fwi_p95",
        "fwi_max",
        "fwi95_days",
        "fwi98_days",
        "fwi30_days",
        "fwi50_days",
        "dsr_mean",
        "valid_day_fraction",
    ]
    rows = []
    for keys, group in joined.groupby(["city_id", "zone", "year"], sort=False):
        row = {"city_id": keys[0], "zone": keys[1], "year": keys[2]}
        for metric in metrics:
            row[metric] = weighted_mean(group, metric)
        row["represented_area_km2"] = group["intersection_km2"].sum()
        rows.append(row)
    annual = pd.DataFrame(rows)
    for metric in ["fwi_p95", "fwi95_days", "fwi98_days", "dsr_mean"]:
        annual[f"{metric}_z"] = annual.groupby(["city_id", "zone"])[metric].transform(
            robust_z
        )
    annual["high_fire_weather"] = annual["fwi98_days_z"] > 0
    annual.to_csv(cache, index=False, compression="gzip")
    return annual


def panel_fixed_effects(data: pd.DataFrame) -> pd.DataFrame:
    outcomes = [
        "multi_exceed",
        "extent_flag",
        "persistence_flag",
        "activity_flag",
        "mfad_unconditional",
    ]
    rows = []
    groups = [("All", data)]
    groups.extend(
        (pathway, data[data["pathway"] == pathway])
        for pathway in PATHWAY_ORDER
        if (data["pathway"] == pathway).sum() >= 200
    )
    for label, subset in groups:
        indexed = subset.copy()
        indexed["unit"] = (
            indexed["city_id"].astype(str) + "|" + indexed["zone"].astype(str)
        )
        indexed = indexed.set_index(["unit", "year"]).sort_index()
        for outcome in outcomes:
            model_data = indexed[[outcome, "fwi98_days_z"]].dropna()
            model = PanelOLS(
                model_data[outcome].astype(float),
                model_data[["fwi98_days_z"]],
                entity_effects=True,
                time_effects=True,
                drop_absorbed=True,
            )
            result = model.fit(
                cov_type="clustered", cluster_entity=True, cluster_time=True
            )
            rows.append(
                {
                    "sample": label,
                    "outcome": outcome,
                    "predictor": "fwi98_days_z",
                    "coefficient": result.params["fwi98_days_z"],
                    "std_error": result.std_errors["fwi98_days_z"],
                    "ci_low": result.conf_int().loc["fwi98_days_z", "lower"],
                    "ci_high": result.conf_int().loc["fwi98_days_z", "upper"],
                    "p_value": result.pvalues["fwi98_days_z"],
                    "n_observations": int(result.nobs),
                    "n_units": int(model_data.index.get_level_values("unit").nunique()),
                    "r_squared_within": result.rsquared_within,
                }
            )
    return pd.DataFrame(rows)


def clustered_ols(
    data: pd.DataFrame, outcome: str, adjusted: bool
) -> tuple[object, str]:
    data = data.copy()
    data[outcome] = data[outcome].astype(float)
    terms = [
        "early_recurrent",
        "C(year)",
        "C(zone)",
        "C(region)",
        "C(pathway)",
    ]
    if adjusted:
        terms.append("fwi98_days_z")
    formula = f"{outcome} ~ " + " + ".join(terms)
    result = smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["city_id"]}
    )
    return result, formula


def recurrence_prediction_models(data: pd.DataFrame) -> pd.DataFrame:
    temporal = pd.read_csv(TEMPORAL)[
        ["city_id", "zone", "early_recurrent"]
    ].copy()
    late = data[data["year"].between(2013, 2023)].merge(
        temporal, on=["city_id", "zone"], validate="many_to_one"
    )
    rows = []
    for outcome in ["multi_exceed", "mfad_unconditional"]:
        model_data = late.dropna(
            subset=[
                "city_id",
                "year",
                "zone",
                "region",
                "pathway",
                "early_recurrent",
                "fwi98_days_z",
                outcome,
            ]
        )
        for adjusted in [False, True]:
            result, formula = clustered_ols(model_data, outcome, adjusted)
            term = "early_recurrent[T.True]"
            if term not in result.params:
                term = "early_recurrent"
            rows.append(
                {
                    "analysis": "Later GFA",
                    "outcome": outcome,
                    "model": "FWI-adjusted" if adjusted else "Unadjusted",
                    "term": "early_recurrent",
                    "coefficient": result.params[term],
                    "std_error": result.bse[term],
                    "ci_low": result.conf_int().loc[term, 0],
                    "ci_high": result.conf_int().loc[term, 1],
                    "p_value": result.pvalues[term],
                    "n_observations": int(result.nobs),
                    "n_cities": int(late["city_id"].nunique()),
                    "formula": formula,
                }
            )

    viirs = clean_columns(pd.read_parquet(VIIRS))
    viirs = viirs[viirs["year"].between(2013, 2023)].copy()
    viirs = viirs.drop(
        columns=[
            column
            for column in ["early_recurrent", "pathway", "region"]
            if column in viirs.columns
        ]
    )
    metadata = data[
        ["city_id", "zone", "year", "pathway", "region", "fwi98_days_z"]
    ].drop_duplicates()
    viirs = viirs.merge(metadata, on=["city_id", "zone", "year"])
    viirs = viirs.merge(temporal, on=["city_id", "zone"], validate="many_to_one")
    viirs["log_viirs_density"] = np.log1p(viirs["detections_high_density"])
    viirs_model_data = viirs.dropna(
        subset=[
            "city_id",
            "year",
            "zone",
            "region",
            "pathway",
            "early_recurrent",
            "fwi98_days_z",
            "log_viirs_density",
        ]
    )
    for adjusted in [False, True]:
        result, formula = clustered_ols(
            viirs_model_data,
            "log_viirs_density",
            adjusted,
        )
        term = (
            "early_recurrent[T.True]"
            if "early_recurrent[T.True]" in result.params
            else "early_recurrent"
        )
        rows.append(
            {
                "analysis": "Later VIIRS",
                "outcome": "log_viirs_density",
                "model": "FWI-adjusted" if adjusted else "Unadjusted",
                "term": "early_recurrent",
                "coefficient": result.params[term],
                "std_error": result.bse[term],
                "ci_low": result.conf_int().loc[term, 0],
                "ci_high": result.conf_int().loc[term, 1],
                "p_value": result.pvalues[term],
                "n_observations": int(result.nobs),
                "n_cities": int(viirs["city_id"].nunique()),
                "formula": formula,
            }
        )
    return pd.DataFrame(rows)


def quadrant_tables(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fire = data["multi_exceed"].astype(bool)
    weather = data["high_fire_weather"].astype(bool)
    data = data.copy()
    data["quadrant"] = np.select(
        [
            fire & ~weather,
            fire & weather,
            ~fire & weather,
        ],
        QUADRANT_ORDER[:3],
        default=QUADRANT_ORDER[3],
    )
    summaries = []
    for label, subset in [("All", data)] + [
        (pathway, data[data["pathway"] == pathway]) for pathway in PATHWAY_ORDER
    ]:
        counts = subset["quadrant"].value_counts()
        for quadrant in QUADRANT_ORDER:
            summaries.append(
                {
                    "pathway": label,
                    "quadrant": quadrant,
                    "city_zone_years": int(counts.get(quadrant, 0)),
                    "share": counts.get(quadrant, 0) / len(subset)
                    if len(subset)
                    else np.nan,
                }
            )
    summary = pd.DataFrame(summaries)

    recurrent = pd.read_csv(RECURRENCE)[
        ["city_id", "zone", "recurrent_multi", "cumulative_mfad"]
    ]
    annual = data.merge(recurrent, on=["city_id", "zone"], validate="many_to_one")
    annual = annual[annual["recurrent_multi"]].copy()
    units = (
        annual.groupby(["city_id", "zone"], as_index=False)
        .agg(
            elevated_years=("multi_exceed", "sum"),
            ordinary_weather_elevated_years=(
                "quadrant",
                lambda values: (values == QUADRANT_ORDER[0]).sum(),
            ),
            high_weather_elevated_years=(
                "quadrant",
                lambda values: (values == QUADRANT_ORDER[1]).sum(),
            ),
            mean_fwi98_days=("fwi98_days", "mean"),
            cumulative_mfad=("cumulative_mfad", "first"),
            pathway=("pathway", "first"),
            city_name=("city_name", "first"),
            country=("country", "first"),
            region=("region", "first"),
        )
    )
    units["ordinary_weather_elevated_share"] = (
        units["ordinary_weather_elevated_years"] / units["elevated_years"]
    )
    return summary, units


def city_coordinates() -> pd.DataFrame:
    path = (
        ROOT
        / "outputs"
        / "multidimensional_spatial_clustering_pop1m"
        / "full_sample_city_multidimensional_recurrence.csv"
    )
    return pd.read_csv(path)[["city_id", "lon", "lat"]].drop_duplicates("city_id")


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.2,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.transparent": True,
            "savefig.facecolor": "none",
            "figure.facecolor": "none",
            "axes.facecolor": "none",
        }
    )


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.12,
        1.06,
        label,
        transform=axis.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def export_figure(figure: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".png"), dpi=350, bbox_inches="tight")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def draw_figures(
    fixed_effects: pd.DataFrame,
    prediction: pd.DataFrame,
    quadrants: pd.DataFrame,
    units: pd.DataFrame,
) -> None:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    PANELS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    outcome_labels = {
        "multi_exceed": "Concordant annual elevation",
        "extent_flag": "Mapped extent",
        "persistence_flag": "Cumulative duration",
        "activity_flag": "Activity units",
        "mfad_unconditional": "MFAD ranking score",
    }
    subset = fixed_effects[fixed_effects["sample"] == "All"].copy()
    subset["label"] = subset["outcome"].map(outcome_labels)
    subset = subset.iloc[::-1]
    positions = np.arange(len(subset))
    ax_a.axvline(0, color=COLORS["grey"], lw=0.8)
    ax_a.errorbar(
        subset["coefficient"],
        positions,
        xerr=[
            subset["coefficient"] - subset["ci_low"],
            subset["ci_high"] - subset["coefficient"],
        ],
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["blue_light"],
        capsize=2.2,
        ms=4.0,
    )
    ax_a.set_yticks(positions, subset["label"])
    ax_a.set_xlabel("Coefficient per robust SD of extreme-FWI days")
    ax_a.set_title("Annual fire activity and local extreme fire weather", loc="left")
    ax_a.spines[["top", "right"]].set_visible(False)
    panel_label(ax_a, "a")

    analysis_labels = {
        ("Later GFA", "multi_exceed"): "Later GFA elevation",
        ("Later GFA", "mfad_unconditional"): "Later GFA MFAD",
        ("Later VIIRS", "log_viirs_density"): "Later VIIRS",
    }
    labels = []
    colors = []
    y = []
    for index, row in prediction.iterrows():
        analysis_label = analysis_labels[(row["analysis"], row["outcome"])]
        labels.append(f"{analysis_label}\n{row['model']}")
        colors.append(COLORS["blue"] if row["model"] == "FWI-adjusted" else COLORS["grey"])
        y.append(len(prediction) - 1 - index)
    plotting = prediction.iloc[::-1].copy()
    ax_b.axvline(0, color=COLORS["grey"], lw=0.8)
    for position, (_, row), color in zip(range(len(plotting)), plotting.iterrows(), colors[::-1]):
        ax_b.plot([row["ci_low"], row["ci_high"]], [position, position], color=color, lw=1.3)
        ax_b.plot(row["coefficient"], position, "o", color=color, ms=4)
    ax_b.set_yticks(range(len(plotting)), labels[::-1])
    ax_b.set_xlabel("Early-recurrence coefficient (95% CI)")
    ax_b.set_title(
        "Early recurrence and later activity before/after FWI adjustment",
        loc="left",
    )
    ax_b.spines[["top", "right"]].set_visible(False)
    panel_label(ax_b, "b")

    quadrant_colors = {
        QUADRANT_ORDER[0]: COLORS["pink"],
        QUADRANT_ORDER[1]: COLORS["gold"],
        QUADRANT_ORDER[2]: COLORS["blue_light"],
        QUADRANT_ORDER[3]: COLORS["light_grey"],
    }
    display_paths = ["All", "Cropland-managed", "Open vegetation", "Forest", "Other"]
    left = np.zeros(len(display_paths))
    for quadrant in QUADRANT_ORDER:
        values = (
            quadrants[quadrants["quadrant"] == quadrant]
            .set_index("pathway")
            .reindex(display_paths)["share"]
            .fillna(0)
            .to_numpy()
        )
        ax_c.barh(
            display_paths,
            values,
            left=left,
            color=quadrant_colors[quadrant],
            edgecolor="white",
            linewidth=0.4,
            label=quadrant,
        )
        left += values
    ax_c.set_xlim(0, 1)
    ax_c.set_xlabel("Share of city-zone-years")
    ax_c.set_title("Observed activity and fire-weather quadrants", loc="left")
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=2,
        handlelength=1.4,
        columnspacing=1.0,
    )
    panel_label(ax_c, "c")

    world = gpd.read_file(WORLD).to_crs("EPSG:4326")
    world.plot(ax=ax_d, color="#F2F3F4", edgecolor="#9EA3A8", linewidth=0.35)
    city_rows = []
    mapped_units = units.merge(
        city_coordinates(), on="city_id", validate="many_to_one"
    )
    group_columns = ["city_id", "city_name", "country", "lon", "lat"]
    for keys, group in mapped_units.groupby(group_columns, sort=False):
        city_rows.append(
            {
                **dict(zip(group_columns, keys)),
                "ordinary_share": np.average(
                    group["ordinary_weather_elevated_share"],
                    weights=np.maximum(group["cumulative_mfad"], 1e-9),
                ),
                "cumulative_mfad": group["cumulative_mfad"].sum(),
            }
        )
    city = pd.DataFrame(city_rows)
    norm = Normalize(0, 1)
    scatter = ax_d.scatter(
        city["lon"],
        city["lat"],
        c=city["ordinary_share"],
        s=7 + 18 * np.sqrt(city["cumulative_mfad"] / city["cumulative_mfad"].max()),
        cmap="cividis",
        norm=norm,
        alpha=0.82,
        linewidth=0.25,
        edgecolor="white",
    )
    ax_d.set_xlim(-180, 180)
    ax_d.set_ylim(-60, 85)
    ax_d.set_xlabel("Longitude")
    ax_d.set_ylabel("Latitude")
    ax_d.set_title(
        "Recurrent cities: elevated years without high extreme-FWI frequency",
        loc="left",
    )
    ax_d.spines[["top", "right"]].set_visible(True)
    colorbar = fig.colorbar(
        scatter,
        ax=ax_d,
        orientation="horizontal",
        pad=0.29,
        fraction=0.04,
        aspect=28,
    )
    colorbar.set_label(
        "Share of elevated years without high local extreme-FWI frequency"
    )
    panel_label(ax_d, "d")

    fig.subplots_adjust(
        left=0.12, right=0.98, top=0.94, bottom=0.14, wspace=0.42, hspace=0.72
    )
    export_figure(fig, FIG / "FigFWI1_fire_weather_robustness")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label, source_axis in zip(["a", "b", "c", "d"], axes.ravel()):
        boxes = [source_axis.get_tightbbox(renderer)]
        if label == "d":
            boxes.append(colorbar.ax.get_tightbbox(renderer))
        extent = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(
            PANELS / f"FigFWI1{label}.png",
            dpi=350,
            bbox_inches=extent.padded(0.08),
            transparent=True,
        )
    plt.close(fig)


def write_report(
    weights: pd.DataFrame,
    annual: pd.DataFrame,
    fixed_effects: pd.DataFrame,
    prediction: pd.DataFrame,
    quadrants: pd.DataFrame,
    units: pd.DataFrame,
) -> None:
    all_fe = fixed_effects[
        (fixed_effects["sample"] == "All")
        & (fixed_effects["outcome"] == "multi_exceed")
    ].iloc[0]
    later = prediction[
        (prediction["analysis"] == "Later GFA")
        & (prediction["outcome"] == "multi_exceed")
    ].set_index("model")
    viirs = prediction[prediction["analysis"] == "Later VIIRS"].set_index("model")
    later_retention = (
        later.loc["FWI-adjusted", "coefficient"]
        / later.loc["Unadjusted", "coefficient"]
    )
    viirs_retention = (
        viirs.loc["FWI-adjusted", "coefficient"]
        / viirs.loc["Unadjusted", "coefficient"]
    )
    elevated = quadrants[
        (quadrants["pathway"] == "All")
        & quadrants["quadrant"].isin(QUADRANT_ORDER[:2])
    ]
    ordinary = quadrants[
        (quadrants["pathway"] == "All")
        & (quadrants["quadrant"] == QUADRANT_ORDER[0])
    ]["city_zone_years"].iloc[0]
    ordinary_share = ordinary / elevated["city_zone_years"].sum()

    upgrade = (
        later.loc["FWI-adjusted", "p_value"] < 0.05
        and viirs.loc["FWI-adjusted", "p_value"] < 0.05
        and later_retention >= 0.70
        and viirs_retention >= 0.70
    )
    decision = (
        "Candidate for upgrade to a bounded mechanism result"
        if upgrade
        else "Retain as a Supplementary robustness analysis"
    )
    report = f"""# Independent FWI robustness branch

## Status

This is an independent analysis branch. It has not been merged into the manuscript,
Supplementary Materials, captions or Chinese explanation.

## Data and design

- Source: Copernicus Emergency Management Service historical fire-danger indices,
  ERA5-driven deterministic reanalysis, system 4.1, 0.25 degree, daily, 2002-2023.
- Variables: Canadian Fire Weather Index (FWI) and Fire Daily Severity Rating (DSR).
- Spatial support: exact 4.8-25 km and 25-50 km GHSL city-edge polygons intersected
  with the native CEMS grid; {len(weights):,} non-zero grid-zone intersections.
- Annual scale: {len(annual):,} city-zone-years. FWI remains a weather-potential
  variable and is not used to redefine observed fire recurrence.
- Extreme-day definition: for each grid point and climatological day, daily FWI is
  compared with its local 95th and 98th percentiles estimated from a circular
  nine-day window across 2002-2023. The 98th-percentile count is primary.
- Models: city-zone and year fixed effects for annual observed fire activity;
  city-clustered later-period models compare early-recurrence coefficients before
  and after annual FWI adjustment.

## Results

- Within-unit fixed-effect association between locally extreme FWI days and
  concordant annual fire elevation: beta={all_fe.coefficient:.4f}
  (95% CI {all_fe.ci_low:.4f} to {all_fe.ci_high:.4f}, p={all_fe.p_value:.4g}).
- Early recurrence coefficient for later GFA annual elevation retained
  {later_retention:.1%} of its unadjusted magnitude after FWI adjustment
  (adjusted p={later.loc["FWI-adjusted", "p_value"]:.4g}).
- Early recurrence coefficient for later VIIRS active-fire density retained
  {viirs_retention:.1%} after FWI adjustment
  (adjusted p={viirs.loc["FWI-adjusted", "p_value"]:.4g}).
- Among concordantly elevated city-zone-years, {ordinary_share:.1%} occurred when
  local extreme-FWI frequency was not above that unit's own temporal median.
- Median share of elevated years without high local extreme-FWI frequency among
  recurrent units:
  {units.ordinary_weather_elevated_share.median():.1%}.

## Decision

**{decision}.**

Upgrade requires a statistically supported adjusted recurrence signal, at least
70% coefficient retention for both later GFA and independent VIIRS outcomes, and
a coherent non-high-extreme-FWI/high-activity pathway pattern. Even if these
criteria are met, the result supports a bounded separation of weather opportunity
from realized fire activity; it does not identify ignition causes or policy effects.

## Interpretation boundary

FWI describes meteorological conditions favourable to ignition and spread if an
ignition occurs. It does not contain ignition probability, realized fuel load,
suppression, land management, emissions, exposure or damage. The 0.25-degree grid
is suitable for the combined outer city-edge source screen, but not for claiming
fine-scale conditions within the 0-4.8 km comparator.
"""
    (OUT / "fwi_robustness_report.md").write_text(report, encoding="utf-8")
    decision_record = {
        "decision": decision,
        "upgrade_candidate": bool(upgrade),
        "later_gfa_coefficient_retention": float(later_retention),
        "later_viirs_coefficient_retention": float(viirs_retention),
        "ordinary_weather_share_of_elevated_years": float(ordinary_share),
    }
    (OUT / "upgrade_decision.json").write_text(
        json.dumps(decision_record, indent=2), encoding="utf-8"
    )


def qa_outputs(annual: pd.DataFrame) -> None:
    checks = {
        "expected_city_zone_years": len(annual) == 1048 * 22,
        "years_complete": sorted(annual["year"].unique().tolist()) == YEARS,
        "no_duplicate_city_zone_year": not annual.duplicated(
            ["city_id", "zone", "year"]
        ).any(),
        "valid_fwi_fraction": annual["valid_day_fraction"].median() >= 0.95,
        "all_figures_created": all(
            (FIG / f"FigFWI1_fire_weather_robustness.{suffix}").exists()
            for suffix in ["png", "pdf", "svg", "tiff"]
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    text = "# FWI branch quality audit\n\n"
    text += f"Overall status: **{status}**\n\n"
    for name, passed in checks.items():
        text += f"- {'PASS' if passed else 'FAIL'}: {name}\n"
    (OUT / "fwi_branch_quality_audit.md").write_text(text, encoding="utf-8")
    if status != "PASS":
        raise RuntimeError("FWI branch quality audit failed")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    zones = load_zones()
    weights = build_fwi_grid_weights(zones)
    points = weights[
        ["lat_index", "lon_index", "latitude", "longitude"]
    ].drop_duplicates()
    points = points.sort_values(["lat_index", "lon_index"]).reset_index(drop=True)
    cell_year, _ = summarize_cells(points)
    weather = aggregate_city_zones(weights, cell_year)

    panel = pd.read_csv(PANEL)
    panel = panel[panel["zone"].isin(RADII)].copy()
    data = panel.merge(
        weather, on=["city_id", "zone", "year"], validate="one_to_one"
    )
    data.to_csv(
        OUT / "multidimensional_fire_weather_annual_panel.csv.gz",
        index=False,
        compression="gzip",
    )
    fixed_effects = panel_fixed_effects(data)
    prediction = recurrence_prediction_models(data)
    quadrants, units = quadrant_tables(data)
    fixed_effects.to_csv(OUT / "fwi_fixed_effect_models.csv", index=False)
    prediction.to_csv(OUT / "fwi_adjusted_recurrence_models.csv", index=False)
    quadrants.to_csv(OUT / "fire_weather_activity_quadrants.csv", index=False)
    units.to_csv(OUT / "recurrent_unit_fire_weather_diagnostics.csv", index=False)
    draw_figures(fixed_effects, prediction, quadrants, units)
    write_report(weights, weather, fixed_effects, prediction, quadrants, units)
    qa_outputs(weather)
    print((OUT / "fwi_robustness_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
