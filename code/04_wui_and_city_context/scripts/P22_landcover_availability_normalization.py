from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import pandas as pd
import rasterio
import statsmodels.formula.api as smf
from affine import Affine
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from shapely import affinity
from shapely.geometry import mapping
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(SCRIPT_DIR))

from main_distance_gradient_analysis import load_cities  # noqa: E402
from P19_city_association_matched_controls import MOLLWEIDE  # noqa: E402


RAW = ROOT / "data" / "raw" / "c3s_land_cover"
MATCHED = ROOT / "outputs" / "city_association_matched_controls_v3_pop1m"
ACTIVITY = ROOT / "outputs" / "city_association_activity_signature_pop1m"
OUT = ROOT / "outputs" / "landcover_availability_normalization_pop1m"
TABLE = OUT / "tables"
FIGURE = OUT / "figures"
SOURCE = ROOT / "outputs" / "manuscript_ready_package" / "05_source_data" / "Landcover_availability_normalization"

BASELINE_YEARS = (2002, 2012, 2022)
AREA_THRESHOLDS_KM2 = (10.0, 25.0, 50.0)
EARTH_AUTHALIC_RADIUS_M = 6_371_007.181

# Strict broad-class crosswalk. Mosaic-natural vegetation remains in Other so the
# cropland and open-vegetation denominators do not overclaim mixed pixels.
CROPLAND_CODES = {10, 11, 12, 20, 30}
OPEN_VEGETATION_CODES = {120, 121, 122, 130, 140, 150, 151, 152, 153, 180}
PATHWAYS = ("Cropland", "Open vegetation", "Other")
METRICS = ("n_fires", "fire_size", "repi")

COLORS = {
    "Cropland": "#C9A35D",
    "Open vegetation": "#78A58F",
    "Other": "#9AA7B4",
    "original": "#B8C0C8",
    "normalized": "#D1786F",
    "composition": "#7FA6C0",
    "intensity": "#D59B69",
    "ink": "#35424D",
    "grid": "#E6E9EB",
}


def setup() -> None:
    for path in (OUT, TABLE, FIGURE, SOURCE):
        path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": 7.2,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.edgecolor": COLORS["ink"],
            "axes.linewidth": 0.55,
            "savefig.transparent": True,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def baseline_for_fire_year(year: int) -> int:
    if year <= 2007:
        return 2002
    if year <= 2017:
        return 2012
    return 2022


def analysis_geometries() -> gpd.GeoDataFrame:
    controls = pd.read_csv(MATCHED / "matched_control_locations.csv")
    controls = controls[controls["primary_eligible"]].copy()
    pair_ids = set(controls["city_id"].astype(int))
    cities = load_cities(min_pop=1_000_000, top_n=None).to_crs(MOLLWEIDE)
    cities = cities[cities["city_id"].isin(pair_ids)].set_index("city_id")
    control_lookup = controls.set_index("city_id")
    records: list[dict[str, object]] = []
    for pair_id in sorted(pair_ids):
        city = cities.loc[pair_id]
        control = control_lookup.loc[pair_id]
        city_core = city.geometry
        control_core = affinity.translate(city_core, xoff=float(control.dx), yoff=float(control.dy))
        for object_type, core in (("city", city_core), ("control", control_core)):
            geometry = core.buffer(50_000).difference(core.buffer(4_800))
            records.append(
                {
                    "pair_id": pair_id,
                    "city_name": city.city_name,
                    "country": city.country,
                    "region": control.region,
                    "object_type": object_type,
                    "polygon_area_km2": geometry.area / 1_000_000,
                    "geometry": geometry,
                }
            )
    frame = gpd.GeoDataFrame(records, crs=MOLLWEIDE).to_crs("EPSG:4326")
    return frame


def extracted_nc(year: int) -> tuple[Path, Path]:
    archive = RAW / f"c3s_land_cover_{year}_global.zip"
    if not archive.exists():
        raise FileNotFoundError(f"Missing land-cover archive: {archive}")
    working = RAW / "_working"
    working.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        members = [name for name in bundle.namelist() if name.lower().endswith(".nc")]
        if len(members) != 1:
            raise ValueError(f"Expected one NetCDF file in {archive}; found {members}")
        target = working / Path(members[0]).name
        if not target.exists() or target.stat().st_size != bundle.getinfo(members[0]).file_size:
            with bundle.open(members[0]) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination, length=16 * 1024 * 1024)
    return target, working


def clipped_window(
    transform: Affine,
    width: int,
    height: int,
    bounds: tuple[float, float, float, float],
) -> Window:
    raw = from_bounds(*bounds, transform=transform).round_offsets().round_lengths()
    full = Window(0, 0, width, height)
    return raw.intersection(full)


def row_pixel_areas_km2(transform: Affine, window: Window) -> np.ndarray:
    rows = np.arange(int(window.row_off), int(window.row_off + window.height), dtype=float)
    north = transform.f + rows * transform.e
    south = north + transform.e
    dlon = abs(transform.a)
    area = (
        EARTH_AUTHALIC_RADIUS_M**2
        * np.deg2rad(dlon)
        * np.abs(np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(south)))
        / 1_000_000
    )
    return area


def classify(values: np.ndarray) -> np.ndarray:
    result = np.full(values.shape, 2, dtype=np.uint8)
    result[np.isin(values, list(CROPLAND_CODES))] = 0
    result[np.isin(values, list(OPEN_VEGETATION_CODES))] = 1
    result[values == 0] = 255
    return result


def summarize_land_cover(year: int, geometries: gpd.GeoDataFrame) -> pd.DataFrame:
    path, working = extracted_nc(year)
    rows: list[dict[str, object]] = []
    try:
        with netCDF4.Dataset(path) as dataset:
            longitude = np.asarray(dataset.variables["lon"][:], dtype=float)
            latitude = np.asarray(dataset.variables["lat"][:], dtype=float)
            dx = float(np.median(np.diff(longitude)))
            dy = float(np.median(np.diff(latitude)))
            if dx <= 0 or dy >= 0:
                raise ValueError(f"Unexpected coordinate ordering: dx={dx}, dy={dy}")
            transform = Affine(dx, 0, longitude[0] - dx / 2, 0, dy, latitude[0] - dy / 2)
            variable = dataset.variables["lccs_class"]
            for index, item in enumerate(geometries.itertuples(index=False), start=1):
                geometry = item.geometry
                window = clipped_window(transform, len(longitude), len(latitude), geometry.bounds)
                row_start = int(window.row_off)
                row_stop = row_start + int(window.height)
                column_start = int(window.col_off)
                column_stop = column_start + int(window.width)
                values = np.ma.filled(
                    variable[0, row_start:row_stop, column_start:column_stop],
                    fill_value=0,
                ).astype(np.uint8)
                local_transform = rasterio.windows.transform(window, transform)
                inside = geometry_mask(
                    [mapping(geometry)],
                    out_shape=values.shape,
                    transform=local_transform,
                    invert=True,
                    all_touched=False,
                )
                groups = classify(values)
                row_area = row_pixel_areas_km2(transform, window)[:, None]
                rasterized_area = float(np.sum(inside * row_area))
                mapped = inside & (groups != 255)
                mapped_area = float(np.sum(mapped * row_area))
                record = {
                    "baseline_year": year,
                    "pair_id": int(item.pair_id),
                    "city_name": item.city_name,
                    "country": item.country,
                    "region": item.region,
                    "object_type": item.object_type,
                    "polygon_area_km2": float(item.polygon_area_km2),
                    "rasterized_area_km2": rasterized_area,
                    "mapped_area_km2": mapped_area,
                    "raster_polygon_area_ratio": rasterized_area / float(item.polygon_area_km2),
                    "mapped_fraction": mapped_area / rasterized_area if rasterized_area else np.nan,
                }
                for group_index, pathway in enumerate(PATHWAYS):
                    record[f"{pathway.lower().replace(' ', '_')}_area_km2"] = float(
                        np.sum((inside & (groups == group_index)) * row_area)
                    )
                rows.append(record)
                if index % 50 == 0:
                    print(f"{year}: summarized {index}/{len(geometries)} polygons", flush=True)
    finally:
        path.unlink(missing_ok=True)
        try:
            working.rmdir()
        except OSError:
            pass
    return pd.DataFrame(rows)


def build_area_panel(geometries: gpd.GeoDataFrame) -> pd.DataFrame:
    output = TABLE / "landcover_area_by_pair_object_baseline.csv.gz"
    if output.exists():
        return pd.read_csv(output)
    frames = [summarize_land_cover(year, geometries) for year in BASELINE_YEARS]
    wide = pd.concat(frames, ignore_index=True)
    long = wide.melt(
        id_vars=[
            "baseline_year",
            "pair_id",
            "city_name",
            "country",
            "region",
            "object_type",
            "polygon_area_km2",
            "rasterized_area_km2",
            "mapped_area_km2",
            "raster_polygon_area_ratio",
            "mapped_fraction",
        ],
        value_vars=["cropland_area_km2", "open_vegetation_area_km2", "other_area_km2"],
        var_name="pathway_area_field",
        value_name="pathway_area_km2",
    )
    field_to_pathway = {
        "cropland_area_km2": "Cropland",
        "open_vegetation_area_km2": "Open vegetation",
        "other_area_km2": "Other",
    }
    long["pathway"] = long["pathway_area_field"].map(field_to_pathway)
    long["pathway_share"] = long["pathway_area_km2"] / long["mapped_area_km2"].replace(0, np.nan)
    long.drop(columns="pathway_area_field").to_csv(output, index=False, compression="gzip", encoding="utf-8-sig")
    return long.drop(columns="pathway_area_field")


def attach_areas(area: pd.DataFrame) -> pd.DataFrame:
    activity = pd.read_csv(ACTIVITY / "pathway_city_control_annual_panel.csv.gz")
    activity = activity[activity["analysis_subset"].eq("primary_common_support")].copy()
    activity["dynamic_baseline_year"] = activity["year"].map(baseline_for_fire_year)
    keys = ["pair_id", "object_type", "pathway"]
    dynamic = activity.merge(
        area,
        left_on=keys + ["dynamic_baseline_year"],
        right_on=keys + ["baseline_year"],
        how="left",
        validate="many_to_one",
    )
    dynamic["area_scenario"] = "nearest_snapshot"
    fixed_area = area[area["baseline_year"].eq(2012)].drop(columns="baseline_year")
    fixed = activity.merge(fixed_area, on=keys, how="left", validate="many_to_one")
    fixed["baseline_year"] = 2012
    fixed["area_scenario"] = "fixed_2012"
    panel = pd.concat([dynamic, fixed], ignore_index=True, sort=False)
    for metric in METRICS:
        panel[f"{metric}_per_1000km2_pathway"] = (
            panel[metric] / panel["pathway_area_km2"].replace(0, np.nan) * 1000
        )
        panel[f"log1p_{metric}_per_1000km2_pathway"] = np.log1p(
            panel[f"{metric}_per_1000km2_pathway"]
        )
    panel.to_csv(TABLE / "pathway_area_normalized_annual_panel.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")
    return panel


def fit_effect(data: pd.DataFrame, outcome: str) -> dict[str, float]:
    model = smf.ols(f"{outcome} ~ is_city + C(pair_id) + C(year)", data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["pair_id"]}
    )
    estimate = float(model.params["is_city"])
    interval = model.conf_int().loc["is_city"]
    return {
        "coefficient": estimate,
        "ci_low": float(interval.iloc[0]),
        "ci_high": float(interval.iloc[1]),
        "p_value": float(model.pvalues["is_city"]),
        "percent_difference": float(np.expm1(estimate) * 100),
        "percent_ci_low": float(np.expm1(interval.iloc[0]) * 100),
        "percent_ci_high": float(np.expm1(interval.iloc[1]) * 100),
        "n_pairs": int(data["pair_id"].nunique()),
        "n_pair_year_objects": int(len(data)),
    }


def normalized_effects(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scenario, pathway), data in panel.groupby(["area_scenario", "pathway"]):
        for threshold in AREA_THRESHOLDS_KM2:
            eligible = data[data["pathway_area_km2"] >= threshold].copy()
            pair_year_count = eligible.groupby(["pair_id", "year"])["object_type"].nunique()
            common = pair_year_count[pair_year_count.eq(2)].index
            eligible = eligible.set_index(["pair_id", "year"]).loc[common].reset_index()
            for metric in METRICS:
                result = fit_effect(eligible, f"log1p_{metric}_per_1000km2_pathway")
                rows.append(
                    {
                        "area_scenario": scenario,
                        "pathway": pathway,
                        "minimum_pathway_area_km2": threshold,
                        "metric": metric,
                        **result,
                    }
                )
    result = pd.DataFrame(rows)
    result["p_bh"] = result.groupby(["area_scenario", "minimum_pathway_area_km2"])["p_value"].transform(
        lambda values: multipletests(values, method="fdr_bh")[1]
    )
    result.to_csv(TABLE / "pathway_area_normalized_fixed_effects.csv", index=False, encoding="utf-8-sig")
    return result


def land_share_summary(area: pd.DataFrame) -> pd.DataFrame:
    data = area[area["baseline_year"].eq(2012)].copy()
    pivot = data.pivot(index=["pair_id", "pathway"], columns="object_type", values="pathway_share").dropna()
    pivot["paired_difference_percentage_points"] = (pivot["city"] - pivot["control"]) * 100
    rng = np.random.default_rng(20260718)
    rows = []
    for pathway, group in pivot.reset_index().groupby("pathway"):
        values = group["paired_difference_percentage_points"].to_numpy()
        draws = np.empty(5000)
        for index in range(len(draws)):
            draws[index] = rng.choice(values, size=len(values), replace=True).mean()
        rows.append(
            {
                "pathway": pathway,
                "n_pairs": len(group),
                "mean_city_share_percent": group["city"].mean() * 100,
                "mean_control_share_percent": group["control"].mean() * 100,
                "paired_difference_percentage_points": values.mean(),
                "ci_low": np.quantile(draws, 0.025),
                "ci_high": np.quantile(draws, 0.975),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(TABLE / "landcover_share_paired_summary_2012.csv", index=False, encoding="utf-8-sig")
    return result


def decomposition(panel: pd.DataFrame) -> pd.DataFrame:
    data = panel[
        panel["area_scenario"].eq("nearest_snapshot") & (panel["pathway_area_km2"] >= 10)
    ].copy()
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        area_wide = data.pivot_table(
            index=["pair_id", "year", "object_type"], columns="pathway", values="pathway_area_km2"
        )
        metric_wide = data.pivot_table(
            index=["pair_id", "year", "object_type"], columns="pathway", values=metric
        )
        complete = area_wide.dropna(subset=list(PATHWAYS)).index.intersection(
            metric_wide.dropna(subset=list(PATHWAYS)).index
        )
        area_wide = area_wide.loc[complete]
        metric_wide = metric_wide.loc[complete]
        shares = area_wide.div(area_wide.sum(axis=1), axis=0)
        intensity = metric_wide.div(area_wide)
        for pair_id, year in sorted(set((idx[0], idx[1]) for idx in complete)):
            try:
                s_city = shares.loc[(pair_id, year, "city"), list(PATHWAYS)].to_numpy(dtype=float)
                s_control = shares.loc[(pair_id, year, "control"), list(PATHWAYS)].to_numpy(dtype=float)
                r_city = intensity.loc[(pair_id, year, "city"), list(PATHWAYS)].to_numpy(dtype=float)
                r_control = intensity.loc[(pair_id, year, "control"), list(PATHWAYS)].to_numpy(dtype=float)
            except KeyError:
                continue
            composition = float(np.sum((s_city - s_control) * (r_city + r_control) / 2))
            within_pathway = float(np.sum((r_city - r_control) * (s_city + s_control) / 2))
            rows.append(
                {
                    "pair_id": pair_id,
                    "year": year,
                    "metric": metric,
                    "total_density_difference": composition + within_pathway,
                    "composition_component": composition,
                    "within_pathway_intensity_component": within_pathway,
                }
            )
    detailed = pd.DataFrame(rows)
    detailed.to_csv(TABLE / "kitagawa_pair_year_decomposition.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")
    pair = detailed.groupby(["pair_id", "metric"], as_index=False)[
        ["total_density_difference", "composition_component", "within_pathway_intensity_component"]
    ].mean()
    summary = pair.groupby("metric", as_index=False)[
        ["total_density_difference", "composition_component", "within_pathway_intensity_component"]
    ].mean()
    sample_size = detailed.groupby("metric", as_index=False).agg(
        n_pairs=("pair_id", "nunique"),
        n_pair_years=("pair_id", "size"),
    )
    summary = summary.merge(sample_size, on="metric", how="left")
    summary.to_csv(TABLE / "kitagawa_decomposition_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def annual_repi_contrast(panel: pd.DataFrame) -> pd.DataFrame:
    data = panel[
        panel["area_scenario"].eq("nearest_snapshot")
        & panel["pathway"].isin(["Cropland", "Open vegetation"])
        & (panel["pathway_area_km2"] >= 25)
    ].copy()
    pivot = data.pivot_table(
        index=["pair_id", "year", "pathway"],
        columns="object_type",
        values="repi_per_1000km2_pathway",
    ).dropna()
    pivot["log_difference"] = np.log1p(pivot["city"]) - np.log1p(pivot["control"])
    pivot = pivot.reset_index()
    rng = np.random.default_rng(20260718)
    rows = []
    for (year, pathway), group in pivot.groupby(["year", "pathway"]):
        pairs = group.groupby("pair_id")["log_difference"].mean().to_numpy()
        draws = np.empty(3000)
        for index in range(len(draws)):
            draws[index] = rng.choice(pairs, size=len(pairs), replace=True).mean()
        rows.append(
            {
                "year": year,
                "pathway": pathway,
                "n_pairs": len(pairs),
                "mean_log_difference": pairs.mean(),
                "ci_low": np.quantile(draws, 0.025),
                "ci_high": np.quantile(draws, 0.975),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(TABLE / "annual_area_normalized_repi_contrast.csv", index=False, encoding="utf-8-sig")
    return result


def original_normalized_comparison(effects: pd.DataFrame) -> pd.DataFrame:
    original = pd.read_csv(ACTIVITY / "pathway_effects.csv")
    original = original[
        original["analysis_subset"].eq("primary_common_support")
        & original["pathway"].isin(["Cropland", "Open vegetation"])
    ].copy()
    original["metric"] = original["metric"].map(
        {
            "n_fires_density": "n_fires",
            "fire_size_density": "fire_size",
            "repi_density": "repi",
        }
    )
    original = original.dropna(subset=["metric"])
    for source, target in (
        ("coefficient", "original_percent_difference"),
        ("ci_low", "original_percent_ci_low"),
        ("ci_high", "original_percent_ci_high"),
    ):
        original[target] = np.expm1(original[source]) * 100
    normalized = effects[
        effects["area_scenario"].eq("nearest_snapshot")
        & effects["minimum_pathway_area_km2"].eq(25)
        & effects["pathway"].isin(["Cropland", "Open vegetation"])
    ].copy()
    comparison = original[
        [
            "pathway",
            "metric",
            "original_percent_difference",
            "original_percent_ci_low",
            "original_percent_ci_high",
        ]
    ].merge(
        normalized[
            [
                "pathway",
                "metric",
                "percent_difference",
                "percent_ci_low",
                "percent_ci_high",
                "p_bh",
                "n_pairs",
            ]
        ].rename(
            columns={
                "percent_difference": "normalized_percent_difference",
                "percent_ci_low": "normalized_percent_ci_low",
                "percent_ci_high": "normalized_percent_ci_high",
                "p_bh": "normalized_p_bh",
            }
        ),
        on=["pathway", "metric"],
        how="inner",
        validate="one_to_one",
    )
    comparison.to_csv(TABLE / "original_vs_area_normalized_effects.csv", index=False, encoding="utf-8-sig")
    return comparison


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(-0.11, 1.06, label, transform=axis.transAxes, fontweight="bold", fontsize=8.7)


def frame(axis: plt.Axes) -> None:
    for side in ("left", "right", "top", "bottom"):
        axis.spines[side].set_visible(True)
        axis.spines[side].set_linewidth(0.55)
        axis.spines[side].set_color(COLORS["ink"])
    axis.grid(axis="x", color=COLORS["grid"], linewidth=0.45)
    axis.set_axisbelow(True)


def plot_results(
    shares: pd.DataFrame,
    comparison: pd.DataFrame,
    decomposition_summary: pd.DataFrame,
    annual: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    fig.subplots_adjust(hspace=0.54, wspace=0.40, bottom=0.11, top=0.95, left=0.10, right=0.98)

    share = shares.set_index("pathway").loc[list(PATHWAYS)].reset_index()
    y = np.arange(len(share))[::-1]
    axes[0, 0].axvline(0, color=COLORS["ink"], linewidth=0.55)
    axes[0, 0].hlines(y, share["ci_low"], share["ci_high"], color=COLORS["ink"], linewidth=0.8)
    axes[0, 0].scatter(
        share["paired_difference_percentage_points"],
        y,
        c=[COLORS[pathway] for pathway in share["pathway"]],
        s=32,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    axes[0, 0].set_yticks(y, share["pathway"])
    axes[0, 0].set_xlabel("City minus control land share (percentage points)")
    axes[0, 0].set_title("Landscape availability differs within matched pairs")
    frame(axes[0, 0])
    panel_label(axes[0, 0], "a")

    selected = comparison.copy()
    selected["label"] = selected["pathway"] + " | " + selected["metric"].map(
        {"n_fires": "events", "fire_size": "fire size", "repi": "REPI"}
    )
    selected = selected.sort_values(["pathway", "metric"])
    y = np.arange(len(selected))[::-1]
    axes[0, 1].axvline(0, color=COLORS["ink"], linewidth=0.55)
    offset = 0.13
    axes[0, 1].hlines(
        y + offset,
        selected["original_percent_ci_low"],
        selected["original_percent_ci_high"],
        color=COLORS["original"],
        linewidth=0.75,
    )
    axes[0, 1].scatter(
        selected["original_percent_difference"],
        y + offset,
        color=COLORS["original"],
        marker="D",
        s=20,
        edgecolor="white",
        linewidth=0.4,
        zorder=3,
        label="Total-ring area denominator",
    )
    axes[0, 1].hlines(
        y - offset,
        selected["normalized_percent_ci_low"],
        selected["normalized_percent_ci_high"],
        color=COLORS["ink"],
        linewidth=0.8,
    )
    axes[0, 1].scatter(
        selected["normalized_percent_difference"],
        y - offset,
        c=[COLORS[pathway] for pathway in selected["pathway"]],
        s=30,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label="Same-pathway area denominator",
    )
    axes[0, 1].set_yticks(y, selected["label"])
    axes[0, 1].set_xlabel("Adjusted city-control difference (%)")
    axes[0, 1].set_title("Area normalization separates pathway effects")
    axes[0, 1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False, ncol=1, fontsize=6.1)
    frame(axes[0, 1])
    panel_label(axes[0, 1], "b")

    decomp = decomposition_summary.set_index("metric").loc[list(METRICS)].reset_index()
    x = np.arange(len(decomp))
    width = 0.34
    axes[1, 0].bar(
        x - width / 2,
        decomp["composition_component"],
        width=width,
        color=COLORS["composition"],
        label="Landscape composition",
    )
    axes[1, 0].bar(
        x + width / 2,
        decomp["within_pathway_intensity_component"],
        width=width,
        color=COLORS["intensity"],
        label="Within-pathway intensity",
    )
    axes[1, 0].axhline(0, color=COLORS["ink"], linewidth=0.55)
    axes[1, 0].set_xticks(x, ["Events", "Fire size", "REPI"])
    axes[1, 0].set_ylabel("Mean city-control density difference")
    axes[1, 0].set_title("Symmetric composition-intensity decomposition")
    axes[1, 0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, ncol=2, fontsize=6.4)
    frame(axes[1, 0])
    panel_label(axes[1, 0], "c")

    axes[1, 1].axhline(0, color=COLORS["ink"], linewidth=0.55)
    for pathway in ("Cropland", "Open vegetation"):
        data = annual[annual["pathway"].eq(pathway)].sort_values("year")
        axes[1, 1].fill_between(data["year"], data["ci_low"], data["ci_high"], color=COLORS[pathway], alpha=0.16)
        axes[1, 1].plot(data["year"], data["mean_log_difference"], color=COLORS[pathway], linewidth=1.2, label=pathway)
    axes[1, 1].set_xlabel("Year")
    axes[1, 1].set_ylabel("Paired log REPI-density difference")
    axes[1, 1].set_title("Annual contrasts use the full time series")
    axes[1, 1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, ncol=2, fontsize=6.4)
    frame(axes[1, 1])
    panel_label(axes[1, 1], "d")

    for extension in ("png", "pdf", "svg"):
        target = FIGURE / f"landcover_availability_normalization.{extension}"
        fig.savefig(target, dpi=400 if extension == "png" else None, transparent=True)
    plt.close(fig)


def write_report(area: pd.DataFrame, effects: pd.DataFrame, shares: pd.DataFrame, decomp: pd.DataFrame) -> None:
    primary = effects[
        effects["area_scenario"].eq("nearest_snapshot")
        & effects["minimum_pathway_area_km2"].eq(25)
        & effects["metric"].eq("repi")
        & effects["pathway"].isin(["Cropland", "Open vegetation"])
    ].set_index("pathway")
    share = shares.set_index("pathway")
    quality = area.drop_duplicates(["baseline_year", "pair_id", "object_type"])
    report = [
        "# Land-cover availability normalization",
        "",
        "## Decision addressed",
        "",
        "This experiment tests whether the previously observed cropland and open-vegetation activity signatures merely reflect how much of each landscape occurs inside city-indexed and matched-control rings, or whether differences remain per unit area of the same broad landscape type.",
        "",
        "## Data and boundary contract",
        "",
        "- Fire outcomes and annual pathway labels are unchanged from the primary city-control experiment.",
        "- The area denominator uses Copernicus Climate Change Service / ESA Climate Change Initiative annual 300 m land-cover maps (DOI: https://doi.org/10.24381/cds.006f2c9a), which are independent of the MCD12Q1 labels stored in Updated GFA.",
        "- Exact translated 4.8-50 km city and control polygons are inherited from P19; only the denominator changes.",
        "- Prespecified snapshots are 2002, 2012 and 2022. Fire years use the nearest snapshot (2002 for 2002-2007, 2012 for 2008-2017 and 2022 for 2018-2023); a fixed-2012 denominator is the temporal sensitivity.",
        "- The primary minimum available pathway area is 25 km2, with 10 and 50 km2 sensitivities. Both members of a matched pair-year must meet the threshold.",
        "- CCI-LCCS cropland codes 10, 11, 12, 20 and 30 define Cropland. Shrubland, grassland, lichen/moss, sparse-vegetation and flooded shrub/herbaceous codes 120-153 and 180 define Open vegetation. Mixed mosaics remain in Other.",
        "- Pair and year fixed effects are fitted to log(1 + outcome per 1,000 km2 of pathway area), with pair-clustered standard errors and within-family Benjamini-Hochberg correction.",
        "",
        "## Rasterization quality",
        "",
        f"Median raster-to-vector polygon-area ratio: {quality['raster_polygon_area_ratio'].median():.4f}; 1st-99th percentile: {quality['raster_polygon_area_ratio'].quantile(0.01):.4f}-{quality['raster_polygon_area_ratio'].quantile(0.99):.4f}.",
        f"Median mapped fraction: {quality['mapped_fraction'].median():.4f}.",
        "",
        "## Primary results",
        "",
        f"At the 2012 snapshot, city rings contained {share.loc['Cropland', 'paired_difference_percentage_points']:.2f} percentage points more cropland than controls (95% CI {share.loc['Cropland', 'ci_low']:.2f} to {share.loc['Cropland', 'ci_high']:.2f}) and {share.loc['Open vegetation', 'paired_difference_percentage_points']:.2f} percentage points more open vegetation (95% CI {share.loc['Open vegetation', 'ci_low']:.2f} to {share.loc['Open vegetation', 'ci_high']:.2f}).",
        f"After normalization by cropland area, the adjusted city-control REPI-density difference was {primary.loc['Cropland', 'percent_difference']:.1f}% (95% CI {primary.loc['Cropland', 'percent_ci_low']:.1f}% to {primary.loc['Cropland', 'percent_ci_high']:.1f}%; FDR p={primary.loc['Cropland', 'p_bh']:.4g}; n={int(primary.loc['Cropland', 'n_pairs'])} pairs).",
        f"After normalization by open-vegetation area, the corresponding difference was {primary.loc['Open vegetation', 'percent_difference']:.1f}% (95% CI {primary.loc['Open vegetation', 'percent_ci_low']:.1f}% to {primary.loc['Open vegetation', 'percent_ci_high']:.1f}%; FDR p={primary.loc['Open vegetation', 'p_bh']:.4g}; n={int(primary.loc['Open vegetation', 'n_pairs'])} pairs).",
        "",
        "## Interpretation boundary",
        "",
        "A remaining positive normalized contrast indicates a within-class city-associated activity signature, not a causal effect of urbanization. A reduced or reversed contrast indicates that landscape availability explained part or all of the earlier total-ring contrast. CCI and MCD12Q1 class definitions are not identical; using an independent denominator reduces same-product circularity but introduces a documented broad-class crosswalk uncertainty.",
        "",
        "## Decomposition",
        "",
        decomp.to_csv(index=False, float_format="%.6g").strip(),
    ]
    (OUT / "landcover_availability_normalization_report.md").write_text("\n".join(report), encoding="utf-8")


def export_source_data(area: pd.DataFrame, effects: pd.DataFrame, comparison: pd.DataFrame, shares: pd.DataFrame, decomp: pd.DataFrame, annual: pd.DataFrame) -> None:
    effects.to_csv(SOURCE / "source_fixed_effects.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(SOURCE / "source_original_vs_area_normalized_effects.csv", index=False, encoding="utf-8-sig")
    shares.to_csv(SOURCE / "source_landcover_share_summary.csv", index=False, encoding="utf-8-sig")
    decomp.to_csv(SOURCE / "source_composition_intensity_decomposition.csv", index=False, encoding="utf-8-sig")
    annual.to_csv(SOURCE / "source_annual_repi_contrasts.csv", index=False, encoding="utf-8-sig")
    area.groupby(["baseline_year", "object_type", "pathway"], as_index=False).agg(
        mean_pathway_share=("pathway_share", "mean"),
        median_pathway_share=("pathway_share", "median"),
        n_polygons=("pair_id", "size"),
    ).to_csv(SOURCE / "source_area_composition_summary.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    setup()
    geometries = analysis_geometries()
    geometries.drop(columns="geometry").to_csv(TABLE / "analysis_polygon_registry.csv", index=False, encoding="utf-8-sig")
    area = build_area_panel(geometries)
    panel = attach_areas(area)
    effects = normalized_effects(panel)
    shares = land_share_summary(area)
    decomp = decomposition(panel)
    annual = annual_repi_contrast(panel)
    comparison = original_normalized_comparison(effects)
    plot_results(shares, comparison, decomp, annual)
    write_report(area, effects, shares, decomp)
    export_source_data(area, effects, comparison, shares, decomp, annual)
    print((OUT / "landcover_availability_normalization_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
