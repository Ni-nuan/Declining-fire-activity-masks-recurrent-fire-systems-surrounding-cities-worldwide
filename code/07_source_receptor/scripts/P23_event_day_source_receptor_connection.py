from __future__ import annotations

from pathlib import Path
import sys

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ROOT / "code" / "04_wui_and_city_context" / "scripts"))

from P20_city_association_activity_signature import PATHWAY_MAP  # noqa: E402


CITIES = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "Source_receptor_smoke_validation"
    / "preregistered_city_regions.csv"
)
EVENTS = ROOT / "outputs" / "wind_connected_pressure_pop1m" / "candidate_fire_event_month_panel.csv.gz"
WIND = ROOT / "data" / "raw" / "era5_wind_timeseries_grid"
CAMS = ROOT / "data" / "raw" / "cams_eac4_3hourly_city_regions"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
OUT = ROOT / "outputs" / "event_day_source_receptor_connection_pop1m"
TABLE = OUT / "tables"
FIGURE = OUT / "figures"
SOURCE = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "Event_day_source_receptor_connection"
)

START = pd.Timestamp("2003-01-01")
END = pd.Timestamp("2023-12-31")
ROTATIONS = np.arange(0, 360, 15, dtype=float)
OUTER_ZONES = {"periurban_4p8_25km", "extended_25_50km"}
COLORS = {
    "ink": "#34424D",
    "grid": "#E6E9EB",
    "land": "#F4F4F0",
    "land_edge": "#C9CED2",
    "pm2p5": "#D07B70",
    "omaod550": "#D2A65A",
    "duaod550": "#78A58F",
    "Cropland-managed": "#C9A35D",
    "Open vegetation": "#78A58F",
    "null": "#B8C0C8",
}


def setup() -> None:
    for path in (OUT, TABLE, FIGURE, SOURCE):
        path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": 7.2,
            "axes.titlesize": 8.3,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "axes.edgecolor": COLORS["ink"],
            "axes.linewidth": 0.55,
            "savefig.transparent": True,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def time_name(dataset: xr.Dataset) -> str:
    if "valid_time" in dataset.coords:
        return "valid_time"
    if "time" in dataset.coords:
        return "time"
    raise ValueError("Dataset has no time coordinate")


def daily_wind_panel() -> pd.DataFrame:
    cache = TABLE / "era5_gridpoint_daily_wind.csv.gz"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    manifest = pd.read_csv(WIND / "download_manifest.csv")
    rows: list[pd.DataFrame] = []
    for item in manifest.itertuples(index=False):
        path = ROOT / item.path
        with xr.open_dataset(path) as dataset:
            coordinate = time_name(dataset)
            variables = list(dataset.data_vars)
            u_name = "u10" if "u10" in variables else variables[0]
            v_name = "v10" if "v10" in variables else variables[1]
            hourly_time = pd.to_datetime(dataset[coordinate].to_numpy())
            u_hourly = np.asarray(dataset[u_name]).reshape(-1)
            v_hourly = np.asarray(dataset[v_name]).reshape(-1)
            if len(hourly_time) % 24 != 0 or not hourly_time[0].hour == 0:
                raise ValueError(f"Hourly ERA5 series is not aligned to complete UTC days: {path}")
            daily_time = hourly_time[::24].normalize()
            frame = pd.DataFrame(
                {
                    "date": daily_time,
                    "u10": u_hourly.reshape(-1, 24).mean(axis=1),
                    "v10": v_hourly.reshape(-1, 24).mean(axis=1),
                }
            )
        frame["city_id"] = int(item.city_id)
        frame["point_id"] = item.point_id
        rows.append(frame)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(cache, index=False, compression="gzip", encoding="utf-8-sig")
    return result


def haversine_matrix(
    latitude: np.ndarray,
    longitude: np.ndarray,
    point_latitude: np.ndarray,
    point_longitude: np.ndarray,
) -> np.ndarray:
    lat1 = np.deg2rad(latitude)[:, None]
    lon1 = np.deg2rad(longitude)[:, None]
    lat2 = np.deg2rad(point_latitude)[None, :]
    lon2 = np.deg2rad(point_longitude)[None, :]
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.007181 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def event_wind_panel(wind: pd.DataFrame) -> pd.DataFrame:
    cache = TABLE / "locked_event_daily_wind.csv.gz"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    cities = pd.read_csv(CITIES)
    selected_ids = set(cities["city_id"].astype(int))
    events = pd.read_csv(EVENTS)
    events["date"] = pd.to_datetime(events["start_date"]).dt.normalize()
    events = events[
        events["city_id"].isin(selected_ids)
        & events["date"].between(START, END)
    ].copy()
    events["event_row_id"] = np.arange(len(events))
    events["pathway"] = events["landcover"].map(PATHWAY_MAP).fillna("Other")
    registry = pd.read_csv(WIND / "point_registry.csv")
    assigned: list[pd.DataFrame] = []
    for city_id, group in events.groupby("city_id", sort=False):
        points = registry[registry["city_id"].eq(city_id)].reset_index(drop=True)
        distances = haversine_matrix(
            group["fire_lat"].to_numpy(float),
            group["fire_lon"].to_numpy(float),
            points["latitude"].to_numpy(float),
            points["longitude"].to_numpy(float),
        )
        index = distances.argmin(axis=1)
        copy = group.copy()
        copy["point_id"] = points.loc[index, "point_id"].to_numpy()
        copy["wind_point_distance_km"] = distances[np.arange(len(copy)), index]
        assigned.append(copy)
    events = pd.concat(assigned, ignore_index=True)
    events = events.merge(
        wind,
        on=["city_id", "point_id", "date"],
        how="left",
        validate="many_to_one",
    )
    if events[["u10", "v10"]].isna().any().any():
        raise ValueError("Missing ERA5 daily wind after event matching")
    keep = [
        "event_row_id",
        "fire_ID",
        "city_id",
        "city_name",
        "country",
        "region",
        "date",
        "zone",
        "pathway",
        "fire_lat",
        "fire_lon",
        "source_to_city_distance_km",
        "source_to_city_east_unit",
        "source_to_city_north_unit",
        "event_repi_weight",
        "event_arle_allocation",
        "point_id",
        "wind_point_distance_km",
        "u10",
        "v10",
    ]
    events[keep].to_csv(cache, index=False, compression="gzip", encoding="utf-8-sig")
    return events[keep]


def receptor_panel() -> pd.DataFrame:
    cache = TABLE / "cams_eac4_city_daily_receptors.csv.gz"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    cities = pd.read_csv(CITIES).set_index("city_id")
    rows: list[pd.DataFrame] = []
    for city_id, city in cities.iterrows():
        directory = next(CAMS.glob(f"{int(city_id)}_*"))
        blocks: list[pd.DataFrame] = []
        for path in sorted(directory.glob("cams_eac4_3hourly_pm2p5_*.nc")):
            with xr.open_dataset(path) as dataset:
                coordinate = time_name(dataset)
                latitudes = np.asarray(dataset["latitude"])
                longitudes = np.asarray(dataset["longitude"])
                latitude_index = int(np.abs(latitudes - float(city.city_lat)).argmin())
                longitude_index = int(np.abs(longitudes - float(city.city_lon)).argmin())
                latitude_slice = slice(max(0, latitude_index - 1), min(len(latitudes), latitude_index + 2))
                longitude_slice = slice(max(0, longitude_index - 1), min(len(longitudes), longitude_index + 2))
                spatial = dataset[["pm2p5"]].isel(
                    latitude=latitude_slice,
                    longitude=longitude_slice,
                ).mean(["latitude", "longitude"])
                nearest = dataset[["pm2p5"]].isel(
                    latitude=latitude_index,
                    longitude=longitude_index,
                )
                spatial_daily = spatial.resample({coordinate: "1D"}).mean().load()
                nearest_daily = nearest.resample({coordinate: "1D"}).mean().load()
                frame = pd.DataFrame({"date": pd.to_datetime(spatial_daily[coordinate].to_numpy())})
                for variable in ("pm2p5",):
                    multiplier = 1e9
                    frame[f"{variable}_3x3"] = np.asarray(spatial_daily[variable]).reshape(-1) * multiplier
                    frame[f"{variable}_nearest"] = np.asarray(nearest_daily[variable]).reshape(-1) * multiplier
            blocks.append(frame)
        city_frame = pd.concat(blocks, ignore_index=True).drop_duplicates("date").sort_values("date")
        city_frame["city_id"] = int(city_id)
        rows.append(city_frame)
    result = pd.concat(rows, ignore_index=True)
    result = result[result["date"].between(START, END)].copy()
    result.to_csv(cache, index=False, compression="gzip", encoding="utf-8-sig")
    return result


def source_scores(
    events: pd.DataFrame,
    scope: str,
    strength: str,
    speed_threshold: float,
) -> pd.DataFrame:
    data = events.copy()
    if scope == "outer":
        data = data[data["zone"].isin(OUTER_ZONES)].copy()
    value_column = "event_repi_weight" if strength == "repi" else "event_arle_allocation"
    speed = np.hypot(data["u10"].to_numpy(float), data["v10"].to_numpy(float))
    east = data["source_to_city_east_unit"].to_numpy(float)
    north = data["source_to_city_north_unit"].to_numpy(float)
    weight = data[value_column].to_numpy(float)
    base = data[["city_id", "date"]].copy()
    total = data.groupby(["city_id", "date"], as_index=False)[value_column].sum().rename(
        columns={value_column: "total_source"}
    )
    frames: list[pd.DataFrame] = []
    for angle in ROTATIONS:
        radians = np.deg2rad(angle)
        rotated_u = data["u10"].to_numpy(float) * np.cos(radians) - data["v10"].to_numpy(float) * np.sin(radians)
        rotated_v = data["u10"].to_numpy(float) * np.sin(radians) + data["v10"].to_numpy(float) * np.cos(radians)
        cosine = np.divide(
            rotated_u * east + rotated_v * north,
            speed,
            out=np.zeros_like(speed),
            where=speed > 0,
        )
        score = weight * np.maximum(cosine, 0) * (speed >= speed_threshold)
        temporary = base.copy()
        temporary["score"] = score
        grouped = temporary.groupby(["city_id", "date"], as_index=False)["score"].sum()
        grouped["rotation_degree"] = int(angle)
        frames.append(grouped)
    scores = pd.concat(frames, ignore_index=True)
    scores = scores.merge(total, on=["city_id", "date"], how="left", validate="many_to_one")
    return scores


def absorb(values: np.ndarray, groups: list[np.ndarray], tolerance: float = 1e-10) -> np.ndarray:
    result = values.astype(float).copy()
    for _ in range(100):
        previous = result.copy()
        for codes in groups:
            count = np.bincount(codes)
            total = np.bincount(codes, weights=result)
            mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
            result -= mean[codes]
        if np.max(np.abs(result - previous)) < tolerance:
            break
    return result


def standardize(values: np.ndarray) -> np.ndarray:
    standard_deviation = np.nanstd(values, ddof=1)
    if not np.isfinite(standard_deviation) or standard_deviation == 0:
        raise ValueError("Cannot standardize a constant variable")
    return (values - np.nanmean(values)) / standard_deviation


def coefficient(y: np.ndarray, score: np.ndarray, total: np.ndarray, weights: np.ndarray | None = None) -> float:
    design = np.column_stack([score, total])
    if weights is None:
        cross = design.T @ design
        target = design.T @ y
    else:
        cross = design.T @ (design * weights[:, None])
        target = design.T @ (y * weights)
    return float(np.linalg.solve(cross, target)[0])


def fit_rotation_models(
    receptor: pd.DataFrame,
    scores: pd.DataFrame,
    outcome: str,
    result_window: str,
    bootstrap_draws: int = 2000,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    wide = scores.pivot(index=["city_id", "date"], columns="rotation_degree", values="score").reset_index()
    total = scores.drop_duplicates(["city_id", "date"])[["city_id", "date", "total_source"]]
    wide = wide.merge(total, on=["city_id", "date"], validate="one_to_one")
    panel = receptor.merge(wide, on=["city_id", "date"], how="left")
    rotation_columns = [int(angle) for angle in ROTATIONS]
    panel[rotation_columns + ["total_source"]] = panel[rotation_columns + ["total_source"]].fillna(0)
    if result_window == "day01":
        panel = panel.sort_values(["city_id", "date"])
        next_value = panel.groupby("city_id")[outcome].shift(-1)
        panel["model_outcome"] = (panel[outcome] + next_value) / 2
    else:
        panel["model_outcome"] = panel[outcome]
    panel = panel.dropna(subset=["model_outcome"]).copy()
    panel["city_year"] = panel["city_id"].astype(str) + "_" + panel["date"].dt.year.astype(str)
    panel["city_month"] = panel["city_id"].astype(str) + "_" + panel["date"].dt.month.astype(str)
    year_codes = pd.Categorical(panel["city_year"]).codes
    month_codes = pd.Categorical(panel["city_month"]).codes
    groups = [year_codes, month_codes]
    y = absorb(standardize(panel["model_outcome"].to_numpy(float)), groups)
    total_values = absorb(standardize(np.log1p(panel["total_source"].to_numpy(float))), groups)
    city_codes, city_values = pd.factorize(panel["city_id"], sort=True)
    rows: list[dict[str, float]] = []
    score_arrays: dict[int, np.ndarray] = {}
    for angle in rotation_columns:
        score = absorb(standardize(np.log1p(panel[angle].to_numpy(float))), groups)
        score_arrays[angle] = score
        rows.append({"rotation_degree": angle, "coefficient": coefficient(y, score, total_values)})
    rotations = pd.DataFrame(rows)
    actual = float(rotations.loc[rotations["rotation_degree"].eq(0), "coefficient"].iloc[0])
    null = rotations.loc[~rotations["rotation_degree"].eq(0), "coefficient"].to_numpy()
    empirical_p = float((1 + np.sum(null >= actual)) / len(rotations))
    percentile = float(np.mean(null < actual) * 100)
    actual_score = score_arrays[0]

    cross_by_city: list[tuple[np.ndarray, np.ndarray]] = []
    for city_index in range(len(city_values)):
        keep = city_codes == city_index
        design = np.column_stack([actual_score[keep], total_values[keep]])
        cross_by_city.append((design.T @ design, design.T @ y[keep]))
    rng = np.random.default_rng(20260718)
    draws = np.empty(bootstrap_draws)
    for draw in range(bootstrap_draws):
        sampled = rng.integers(0, len(city_values), len(city_values))
        cross = sum((cross_by_city[index][0] for index in sampled), start=np.zeros((2, 2)))
        target = sum((cross_by_city[index][1] for index in sampled), start=np.zeros(2))
        try:
            draws[draw] = np.linalg.solve(cross, target)[0]
        except np.linalg.LinAlgError:
            draws[draw] = np.nan

    leave_rows: list[dict[str, float]] = []
    for city_index, city_id in enumerate(city_values):
        keep = city_codes != city_index
        leave_rows.append(
            {
                "left_out_city_id": int(city_id),
                "coefficient": coefficient(y[keep], actual_score[keep], total_values[keep]),
            }
        )
    leave = pd.DataFrame(leave_rows)
    summary = {
        "coefficient": actual,
        "bootstrap_ci_low": float(np.nanquantile(draws, 0.025)),
        "bootstrap_ci_high": float(np.nanquantile(draws, 0.975)),
        "rotation_empirical_p": empirical_p,
        "rotation_percentile": percentile,
        "rotation_null_mean": float(np.mean(null)),
        "rotation_null_min": float(np.min(null)),
        "rotation_null_max": float(np.max(null)),
        "leave_one_min": float(leave["coefficient"].min()),
        "leave_one_max": float(leave["coefficient"].max()),
        "n_city_days": int(len(panel)),
        "n_cities": int(len(city_values)),
        "n_source_days": int((panel["total_source"] > 0).sum()),
    }
    return rotations, leave, summary


def run_models(events: pd.DataFrame, receptors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scenarios = [
        ("primary", "outer", "repi", 1.0, "3x3", "day01"),
        ("speed_0p5", "outer", "repi", 0.5, "3x3", "day01"),
        ("speed_2", "outer", "repi", 2.0, "3x3", "day01"),
        ("all_0_50km", "all", "repi", 1.0, "3x3", "day01"),
        ("arle_strength", "outer", "arle", 1.0, "3x3", "day01"),
        ("same_day", "outer", "repi", 1.0, "3x3", "same_day"),
        ("nearest_cell", "outer", "repi", 1.0, "nearest", "day01"),
    ]
    outcome_names = ("pm2p5",)
    summaries: list[dict[str, object]] = []
    rotation_rows: list[pd.DataFrame] = []
    leave_rows: list[pd.DataFrame] = []
    score_cache: dict[tuple[str, str, float], pd.DataFrame] = {}
    for scenario, scope, strength, speed, extraction, window in scenarios:
        key = (scope, strength, speed)
        if key not in score_cache:
            score_cache[key] = source_scores(events, scope, strength, speed)
        scores = score_cache[key]
        for outcome_name in outcome_names:
            outcome = f"{outcome_name}_{extraction}"
            rotations, leave, summary = fit_rotation_models(receptors, scores, outcome, window)
            summaries.append(
                {
                    "scenario": scenario,
                    "scope": scope,
                    "strength": strength,
                    "speed_threshold_m_s": speed,
                    "receptor_extraction": extraction,
                    "result_window": window,
                    "outcome": outcome_name,
                    **summary,
                }
            )
            rotations["scenario"] = scenario
            rotations["outcome"] = outcome_name
            rotation_rows.append(rotations)
            leave["scenario"] = scenario
            leave["outcome"] = outcome_name
            leave_rows.append(leave)
    summary_frame = pd.DataFrame(summaries)
    rotations_frame = pd.concat(rotation_rows, ignore_index=True)
    leave_frame = pd.concat(leave_rows, ignore_index=True)
    summary_frame.to_csv(TABLE / "event_day_source_receptor_model_summary.csv", index=False, encoding="utf-8-sig")
    rotations_frame.to_csv(TABLE / "rotation_null_coefficients.csv", index=False, encoding="utf-8-sig")
    leave_frame.to_csv(TABLE / "leave_one_city_out_coefficients.csv", index=False, encoding="utf-8-sig")
    return summary_frame, rotations_frame, leave_frame


def frame(axis: plt.Axes, grid_axis: str = "x") -> None:
    for side in ("left", "right", "top", "bottom"):
        axis.spines[side].set_visible(True)
        axis.spines[side].set_linewidth(0.55)
        axis.spines[side].set_color(COLORS["ink"])
    axis.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.45)
    axis.set_axisbelow(True)


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(-0.11, 1.06, label, transform=axis.transAxes, fontweight="bold", fontsize=8.8)


def plot_results(summary: pd.DataFrame, rotations: pd.DataFrame, leave: pd.DataFrame) -> None:
    cities = pd.read_csv(CITIES)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.10, hspace=0.72, wspace=0.38)

    land = gpd.read_file(LAND).to_crs("EPSG:4326")
    land.plot(ax=axes[0, 0], color=COLORS["land"], edgecolor=COLORS["land_edge"], linewidth=0.25)
    pathway = cities["selection_order"].le(6).map({True: "Cropland-managed", False: "Open vegetation"})
    for name in ("Cropland-managed", "Open vegetation"):
        data = cities[pathway.eq(name)]
        axes[0, 0].scatter(
            data["city_lon"], data["city_lat"], s=25, color=COLORS[name], edgecolor="white", linewidth=0.5, label=name
        )
    axes[0, 0].set_xlim(-180, 180)
    axes[0, 0].set_ylim(-60, 75)
    axes[0, 0].set_xticks([-120, -60, 0, 60, 120], ["120°W", "60°W", "0°", "60°E", "120°E"])
    axes[0, 0].set_yticks([-30, 0, 30, 60], ["30°S", "0°", "30°N", "60°N"])
    axes[0, 0].set_xlabel("Longitude", labelpad=2)
    axes[0, 0].set_ylabel("Latitude")
    axes[0, 0].set_title("Pre-specified city regions")
    axes[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.31), frameon=False, ncol=2, fontsize=6.2)
    frame(axes[0, 0], "both")
    panel_label(axes[0, 0], "a")

    rotation_contracts = {
        "primary": "Primary REPI",
        "arle_strength": "ARLE strength",
        "same_day": "Same-day receptor",
    }
    y = np.arange(3)[::-1]
    for position, (scenario, label) in zip(y, rotation_contracts.items()):
        data = rotations[(rotations["scenario"].eq(scenario)) & rotations["outcome"].eq("pm2p5")]
        null = data[~data["rotation_degree"].eq(0)]["coefficient"]
        axes[0, 1].scatter(null, np.full(len(null), position), s=12, color=COLORS["null"], alpha=0.8)
        actual = float(data.loc[data["rotation_degree"].eq(0), "coefficient"].iloc[0])
        axes[0, 1].scatter(actual, position, s=36, color=COLORS["pm2p5"], edgecolor="white", linewidth=0.5, zorder=3)
    axes[0, 1].axvline(0, color=COLORS["ink"], linewidth=0.55)
    axes[0, 1].set_yticks(y, list(rotation_contracts.values()))
    axes[0, 1].set_xlabel("Standardized connection coefficient")
    axes[0, 1].set_title("Actual wind must exceed rotated directions")
    frame(axes[0, 1])
    panel_label(axes[0, 1], "b")

    primary_leave = leave[(leave["scenario"].eq("primary")) & leave["outcome"].eq("pm2p5")].merge(
        cities[["city_id", "city_name"]], left_on="left_out_city_id", right_on="city_id"
    ).sort_values("coefficient")
    y = np.arange(len(primary_leave))
    axes[1, 0].axvline(0, color=COLORS["ink"], linewidth=0.55)
    axes[1, 0].scatter(primary_leave["coefficient"], y, color=COLORS["pm2p5"], s=24, edgecolor="white", linewidth=0.4)
    axes[1, 0].set_yticks(y, primary_leave["city_name"])
    axes[1, 0].set_xlabel("PM2.5 coefficient after leaving city out")
    axes[1, 0].set_title("Leave-one-city-out stability")
    frame(axes[1, 0])
    panel_label(axes[1, 0], "c")

    sensitivity = summary[summary["outcome"].eq("pm2p5")].copy()
    order = ["primary", "speed_0p5", "speed_2", "all_0_50km", "arle_strength", "same_day", "nearest_cell"]
    sensitivity = sensitivity.set_index("scenario").loc[order].reset_index()
    names = ["Primary", "Speed ≥0.5", "Speed ≥2", "0-50 km", "ARLE strength", "Same day", "Nearest cell"]
    y = np.arange(len(sensitivity))[::-1]
    axes[1, 1].axvline(0, color=COLORS["ink"], linewidth=0.55)
    axes[1, 1].hlines(y, sensitivity["bootstrap_ci_low"], sensitivity["bootstrap_ci_high"], color=COLORS["ink"], linewidth=0.8)
    axes[1, 1].scatter(sensitivity["coefficient"], y, color=COLORS["pm2p5"], s=26, edgecolor="white", linewidth=0.4)
    axes[1, 1].set_yticks(y, names)
    axes[1, 1].set_xlabel("Standardized actual-wind coefficient")
    axes[1, 1].set_title("Pre-specified sensitivity analyses")
    frame(axes[1, 1])
    panel_label(axes[1, 1], "d")

    for extension in ("png", "pdf", "svg"):
        fig.savefig(FIGURE / f"event_day_source_receptor_connection.{extension}", dpi=400 if extension == "png" else None)
    plt.close(fig)


def write_report(summary: pd.DataFrame, events: pd.DataFrame, receptors: pd.DataFrame) -> None:
    primary = summary[summary["scenario"].eq("primary")].set_index("outcome")
    lines = [
        "# Event-day source-receptor connection test",
        "",
        "## Locked design",
        "",
        "The pre-specified 12-city sample, 4.8-50 km primary source domain, event-day ERA5 wind alignment, actual-versus-rotation test and stopping rule were fixed before inspecting the 3-hourly CAMS receptor result.",
        "",
        "## Data closure",
        "",
        f"Event rows: {len(events):,}; cities: {events['city_id'].nunique()}; calendar range: {events['date'].min().date()} to {events['date'].max().date()}.",
        f"CAMS daily receptor rows: {len(receptors):,}; cities: {receptors['city_id'].nunique()}.",
        f"Median event-to-nearest-wind-point distance: {events['wind_point_distance_km'].median():.2f} km; 99th percentile: {events['wind_point_distance_km'].quantile(0.99):.2f} km.",
        "",
        "## Primary estimates",
        "",
    ]
    row = primary.loc["pm2p5"]
    lines.append(
        f"- PM2.5: beta={row.coefficient:.4f}, city-bootstrap 95% CI {row.bootstrap_ci_low:.4f} to {row.bootstrap_ci_high:.4f}; rotation percentile={row.rotation_percentile:.1f}; empirical p={row.rotation_empirical_p:.4f}; leave-one-city range {row.leave_one_min:.4f} to {row.leave_one_max:.4f}."
    )
    lines.extend(
        [
            "",
            "## Decision rule",
            "",
            "Support requires a positive actual-wind coefficient above at least 95% of the 23 rotated-direction coefficients and no leave-one-city sign reversal. Existing monthly organic-matter and dust-AOD null results prevent chemical-component attribution. Failure is retained as a scale boundary rather than followed by post-hoc city or lag selection.",
        ]
    )
    (OUT / "event_day_source_receptor_connection_report.md").write_text("\n".join(lines), encoding="utf-8")


def export_source(summary: pd.DataFrame, rotations: pd.DataFrame, leave: pd.DataFrame, events: pd.DataFrame) -> None:
    summary.to_csv(SOURCE / "source_model_summary.csv", index=False, encoding="utf-8-sig")
    rotations[rotations["scenario"].eq("primary")].to_csv(
        SOURCE / "source_primary_rotation_null.csv", index=False, encoding="utf-8-sig"
    )
    leave[leave["scenario"].eq("primary")].to_csv(
        SOURCE / "source_primary_leave_one_city_out.csv", index=False, encoding="utf-8-sig"
    )
    events.groupby(["city_id", "city_name", "zone", "pathway"], as_index=False).agg(
        n_event_rows=("event_row_id", "size"),
        total_event_repi=("event_repi_weight", "sum"),
        total_event_arle=("event_arle_allocation", "sum"),
        median_wind_point_distance_km=("wind_point_distance_km", "median"),
    ).to_csv(SOURCE / "source_event_sample_summary.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    setup()
    wind = daily_wind_panel()
    events = event_wind_panel(wind)
    receptors = receptor_panel()
    summary, rotations, leave = run_models(events, receptors)
    plot_results(summary, rotations, leave)
    write_report(summary, events, receptors)
    export_source(summary, rotations, leave, events)
    print((OUT / "event_day_source_receptor_connection_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
