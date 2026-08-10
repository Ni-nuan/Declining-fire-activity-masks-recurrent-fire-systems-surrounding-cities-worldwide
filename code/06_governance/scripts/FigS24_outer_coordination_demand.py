from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OGR_GEOJSON_MAX_OBJ_SIZE", "0")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "outputs" / "manuscript_ready_package"
ANNUAL = ROOT / "outputs" / "full_sample_reference_redesign_pop1m" / "full_sample_annual_panel_active_fire_median.csv.gz"
RECURRENCE = ROOT / "outputs" / "outer_arle_dynamics_pop1m" / "outer_arle_city_zone_recurrence.csv"
MATCHES = ROOT / "outputs" / "robustness_unique_assignment_pop1m_annual" / "fire_city_band_matches_pop1m.csv.gz"
IGNITIONS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_ignitions"
BOUNDARIES = ROOT / "data" / "raw" / "geoboundaries" / "gbOpen_current"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"

OUT = ROOT / "outputs" / "outer_coordination_demand_pop1m"
SOURCE = PACKAGE / "05_source_data" / "FigS24_outer_coordination_demand"
FIG_ROOT = PACKAGE / "03_figures"
REPORT = PACKAGE / "01_manuscript_text" / "109_outer_coordination_demand_results_v1.md"
CAPTION = PACKAGE / "04_captions" / "FigS24_outer_coordination_demand_caption.md"
CACHE = OUT / "recurrent_outer_fire_event_administrative_assignment.csv.gz"
STEM = "FigS24_outer_coordination_demand"

RECURRENCE_THRESHOLD = 0.50
COUNTRY_COVERAGE_TARGET = 0.90
COUNTRY_TO_ISO = {
    "India": "IND",
    "Democratic Republic of the Congo": "COD",
    "Mozambique": "MOZ",
    "Nigeria": "NGA",
    "China": "CHN",
    "Angola": "AGO",
    "Central African Republic": "CAF",
    "Paraguay": "PRY",
    "South Africa": "ZAF",
    "United States": "USA",
    "Zambia": "ZMB",
    "Zimbabwe": "ZWE",
    "Pakistan": "PAK",
    "Vietnam": "VNM",
    "Togo": "TGO",
    "Mali": "MLI",
    "Brazil": "BRA",
    "Republic of the Congo": "COG",
    "Russia": "RUS",
    "Iraq": "IRQ",
    "Egypt": "EGY",
    "Myanmar": "MMR",
    "Indonesia": "IDN",
    "Gambia": "GMB",
    "Australia": "AUS",
}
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
COLORS = {
    "Cropland-managed": "#D7A35D",
    "Open vegetation": "#79AFA4",
    "Forest": "#8EA77B",
    "Other": "#A5A8B0",
    "adm1": "#7D9BC1",
    "adm2": "#C98B8B",
    "axis": "#4B5563",
    "grid": "#ECEFF2",
    "muted": "#667085",
}


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    CAPTION.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg", "tiff"]:
        (FIG_ROOT / ext).mkdir(parents=True, exist_ok=True)


def select_recurrent_country_sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    recurrence = pd.read_csv(RECURRENCE)
    recurrent = recurrence[recurrence["recurrence_fraction"] >= RECURRENCE_THRESHOLD].copy()
    country = recurrent.groupby("country", as_index=False).agg(cumulative_arle=("cumulative_arle", "sum"), n_city_zones=("city_id", "size"))
    country = country.sort_values("cumulative_arle", ascending=False)
    country["cumulative_share"] = country["cumulative_arle"].cumsum() / country["cumulative_arle"].sum()
    include = country["cumulative_share"].shift(fill_value=0) < COUNTRY_COVERAGE_TARGET
    selected_country = country.loc[include].copy()
    missing = sorted(set(selected_country["country"]) - set(COUNTRY_TO_ISO))
    if missing:
        raise ValueError(f"Missing country-to-ISO mappings: {missing}")
    recurrent = recurrent[recurrent["country"].isin(selected_country["country"])].copy()
    return recurrent, selected_country


def load_event_links(keys: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    annual = pd.read_csv(ANNUAL)
    annual = annual.merge(keys[["city_id", "zone"]].drop_duplicates(), on=["city_id", "zone"], how="inner")
    annual = annual[["year", "city_id", "city_name", "country", "region", "zone", "pathway", "repi", "arle"]].copy()
    match_columns = ["year", "fire_ID", "city_id", "zone", "size", "landcover", "distance_to_core_m"]
    matches = pd.read_csv(MATCHES, usecols=match_columns)
    events = matches.merge(keys[["city_id", "zone"]].drop_duplicates(), on=["city_id", "zone"], how="inner", validate="many_to_one")
    return events, annual


def add_ignition_coordinates(events: pd.DataFrame) -> pd.DataFrame:
    years = []
    for year, subset in events.groupby("year", sort=True):
        path = IGNITIONS / f"GFA_v20240409_ignitions_{int(year)}.shp"
        fire_ids = subset["fire_ID"].drop_duplicates()
        attrs = pyogrio.read_dataframe(path, columns=["fire_ID", "lat", "lon", "start_date"], read_geometry=False)
        attrs = attrs[attrs["fire_ID"].isin(fire_ids)].drop_duplicates(["fire_ID", "lat", "lon", "start_date"])
        if attrs["fire_ID"].duplicated().any():
            raise ValueError(f"Conflicting ignition coordinates in {int(year)}")
        attrs = attrs.rename(columns={"lat": "fire_lat", "lon": "fire_lon"})
        merged = subset.merge(attrs[["fire_ID", "fire_lat", "fire_lon", "start_date"]], on="fire_ID", how="left", validate="many_to_one")
        years.append(merged)
        print(f"{int(year)}: {len(merged):,} recurrent outer event links")
    result = pd.concat(years, ignore_index=True)
    if result[["fire_lat", "fire_lon"]].isna().any().any():
        raise ValueError("Missing ignition coordinates after GFA merge.")
    return result


def allocate_arle(events: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    out = events.merge(annual, on=["year", "city_id", "zone"], how="left", validate="many_to_one")
    out["landcover_relative_weight"] = out["landcover"].map(LANDCOVER_WEIGHTS).fillna(0.0)
    out["event_repi_weight"] = out["size"] * out["landcover_relative_weight"]
    keys = ["year", "city_id", "zone"]
    out["event_weight_sum"] = out.groupby(keys)["event_repi_weight"].transform("sum")
    out["event_arle_allocation"] = 0.0
    positive = out["event_weight_sum"] > 0
    out.loc[positive, "event_arle_allocation"] = out.loc[positive, "arle"] * out.loc[positive, "event_repi_weight"] / out.loc[positive, "event_weight_sum"]
    fallback_sum = out.groupby(keys)["size"].transform("sum")
    fallback = (~positive) & (out["arle"] > 0) & (fallback_sum > 0)
    out.loc[fallback, "event_arle_allocation"] = out.loc[fallback, "arle"] * out.loc[fallback, "size"] / fallback_sum.loc[fallback]
    allocated = out.groupby(keys, as_index=False)["event_arle_allocation"].sum()
    check = annual[keys + ["arle"]].merge(allocated, on=keys, how="left")
    check["event_arle_allocation"] = check["event_arle_allocation"].fillna(0.0)
    check["allocation_error"] = check["event_arle_allocation"] - check["arle"]
    check.to_csv(OUT / "qa_recurrent_outer_arle_allocation.csv", index=False)
    if check["allocation_error"].abs().max() > 1e-8:
        raise ValueError("Event allocation did not close to annual redesigned ARLE.")
    return out


def assign_points(points: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame, prefix: str) -> pd.DataFrame:
    fields = ["shapeID", "shapeName", "geometry"]
    joined = gpd.sjoin(points[["geometry"]], polygons[fields], how="left", predicate="within")
    if joined.index.duplicated().any():
        joined = joined.sort_values("shapeID").groupby(level=0).first()
    joined = joined.reindex(points.index)
    missing = joined["shapeID"].isna()
    if missing.any():
        fallback = gpd.sjoin(points.loc[missing, ["geometry"]], polygons[fields], how="left", predicate="intersects")
        if fallback.index.duplicated().any():
            fallback = fallback.sort_values("shapeID").groupby(level=0).first()
        joined.loc[missing, ["shapeID", "shapeName"]] = fallback.reindex(points.index[missing])[["shapeID", "shapeName"]]
    return joined[["shapeID", "shapeName"]].rename(columns={"shapeID": f"{prefix}_id", "shapeName": f"{prefix}_name"})


def assign_country(frame: pd.DataFrame, iso: str) -> pd.DataFrame:
    frame = frame.copy().reset_index(drop=True)
    cities = frame[["city_id", "city_name"]].drop_duplicates("city_id").set_index("city_id")
    city_meta = city_centres().set_index("city_id").loc[cities.index]
    city_points = gpd.GeoDataFrame(city_meta, geometry=gpd.points_from_xy(city_meta["city_lon"], city_meta["city_lat"]), crs="EPSG:4326")
    fire_points = gpd.GeoDataFrame(frame, geometry=gpd.points_from_xy(frame["fire_lon"], frame["fire_lat"]), crs="EPSG:4326")
    for level in ["ADM0", "ADM1", "ADM2"]:
        polygons = gpd.read_file(BOUNDARIES / iso / f"geoBoundaries-{iso}-{level}.geojson").to_crs("EPSG:4326")
        city_assignment = assign_points(city_points, polygons, f"city_core_{level.lower()}")
        source_assignment = assign_points(fire_points, polygons, f"fire_source_{level.lower()}")
        frame = frame.join(source_assignment.reset_index(drop=True))
        frame = frame.merge(city_assignment.reset_index(), on="city_id", how="left", validate="many_to_one")
    core0 = frame["city_core_adm0_id"].notna()
    source0 = frame["fire_source_adm0_id"].notna()
    frame["adm0_known"] = core0
    frame["same_adm0"] = np.where(core0, frame["fire_source_adm0_id"] == frame["city_core_adm0_id"], np.nan)
    for level in ["adm1", "adm2"]:
        core = frame[f"city_core_{level}_id"].notna()
        source = frame[f"fire_source_{level}_id"].notna()
        same_country = source0 & core0
        known = core & ((~same_country) | source)
        frame[f"{level}_known"] = known
        frame[f"same_{level}"] = np.where(known, same_country & (frame[f"fire_source_{level}_id"] == frame[f"city_core_{level}_id"]), np.nan)
    frame["focal_country_iso3"] = iso
    return frame


GHSL_CITY_PATH = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
GHSL_CITY_LAYER = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
_CITY_CENTRES: pd.DataFrame | None = None


def city_centres() -> pd.DataFrame:
    global _CITY_CENTRES
    if _CITY_CENTRES is None:
        cities = gpd.read_file(GHSL_CITY_PATH, layer=GHSL_CITY_LAYER)
        cities.columns = [str(col).replace("\ufeff", "") for col in cities.columns]
        cities = cities[["ID_UC_G0", "geometry"]].rename(columns={"ID_UC_G0": "city_id"})
        cities["city_id"] = pd.to_numeric(cities["city_id"], errors="coerce")
        cities = cities.dropna(subset=["city_id"]).copy()
        cities["city_id"] = cities["city_id"].astype(int)
        projected = cities.to_crs("ESRI:54009")
        projected["geometry"] = projected.geometry.centroid
        projected = projected.to_crs("EPSG:4326")
        projected["city_lon"] = projected.geometry.x
        projected["city_lat"] = projected.geometry.y
        _CITY_CENTRES = pd.DataFrame(projected[["city_id", "city_lon", "city_lat"]]).drop_duplicates("city_id")
    return _CITY_CENTRES.copy()


def build_administrative_assignment(events: pd.DataFrame) -> pd.DataFrame:
    assigned = []
    for country, frame in events.groupby("country", sort=True):
        iso = COUNTRY_TO_ISO[country]
        print(f"Assigning {country} ({iso}): {len(frame):,} event links")
        assigned.append(assign_country(frame, iso))
    return pd.concat(assigned, ignore_index=True)


def source_unit(frame: pd.DataFrame, level: str) -> pd.Series:
    same_country = frame["same_adm0"].fillna(False).astype(bool)
    source_id = frame[f"fire_source_{level}_id"].astype("string")
    unit = source_id.copy()
    unit.loc[~same_country] = "OUTSIDE_FOCAL_COUNTRY"
    unit.loc[same_country & source_id.isna()] = pd.NA
    return unit


def minimum_units_for_share(shares: np.ndarray, target: float) -> int:
    if len(shares) == 0:
        return 0
    return int(np.searchsorted(np.cumsum(np.sort(shares)[::-1]), target, side="left") + 1)


def summarize_units(events: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    positive = events[(events["event_arle_allocation"] > 0) & events["adm2_known"].astype(bool)].copy()
    positive["source_adm2_unit"] = source_unit(positive, "adm2")
    positive = positive.dropna(subset=["source_adm2_unit"])
    unit = positive.groupby(group_cols + ["source_adm2_unit"], as_index=False)["event_arle_allocation"].sum()
    rows = []
    for keys, group in unit.groupby(group_cols, sort=False, dropna=False):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        values = group["event_arle_allocation"].to_numpy(dtype=float)
        total = values.sum()
        shares = values / total
        row = dict(zip(group_cols, key_values))
        row.update(
            {
                "total_arle": total,
                "n_contributing_adm2": len(values),
                "effective_adm2_hhi": 1.0 / np.sum(shares**2),
                "effective_adm2_entropy": float(np.exp(-np.sum(shares * np.log(shares)))),
                "largest_adm2_share": float(shares.max()),
                "n_adm2_to_cover_50pct": minimum_units_for_share(shares, 0.50),
                "n_adm2_to_cover_80pct": minimum_units_for_share(shares, 0.80),
                "n_adm2_to_cover_90pct": minimum_units_for_share(shares, 0.90),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def add_external_shares(events: pd.DataFrame, summary: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    positive = events[events["event_arle_allocation"] > 0].copy()
    rows = []
    for keys, group in positive.groupby(group_cols, sort=False, dropna=False):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, key_values))
        for level in ["adm1", "adm2"]:
            known = group[f"{level}_known"].astype(bool)
            same = group[f"same_{level}"].fillna(False).astype(bool)
            known_arle = group.loc[known, "event_arle_allocation"].sum()
            external_arle = group.loc[known & ~same, "event_arle_allocation"].sum()
            row[f"{level}_known_arle"] = known_arle
            row[f"outside_core_{level}_share"] = external_arle / known_arle if known_arle > 0 else np.nan
        rows.append(row)
    return summary.merge(pd.DataFrame(rows), on=group_cols, how="left", validate="one_to_one")


def coverage_curve(events: pd.DataFrame) -> pd.DataFrame:
    positive = events[(events["event_arle_allocation"] > 0) & events["adm2_known"].astype(bool)].copy()
    positive["source_adm2_unit"] = source_unit(positive, "adm2")
    positive = positive.dropna(subset=["source_adm2_unit"])
    unit = positive.groupby(["city_id", "pathway", "source_adm2_unit"], as_index=False)["event_arle_allocation"].sum()
    rows = []
    for (city_id, pathway), group in unit.groupby(["city_id", "pathway"]):
        values = np.sort(group["event_arle_allocation"].to_numpy(dtype=float))[::-1]
        total = values.sum()
        for k in [1, 2, 3, 5, 10]:
            rows.append({"city_id": city_id, "pathway": pathway, "k_adm2": k, "coverage_share": values[:k].sum() / total, "total_arle": total})
    curve = pd.DataFrame(rows)
    summary = []
    for (pathway, k), group in curve.groupby(["pathway", "k_adm2"]):
        summary.append(
            {
                "pathway": pathway,
                "k_adm2": k,
                "weighted_mean_coverage": np.average(group["coverage_share"], weights=group["total_arle"]),
                "median_city_coverage": group["coverage_share"].median(),
                "n_cities": group["city_id"].nunique(),
            }
        )
    return pd.DataFrame(summary)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "axes.linewidth": 0.55,
            "axes.edgecolor": COLORS["axis"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.transparent": True,
            "savefig.facecolor": "none",
        }
    )


def format_axis(ax: plt.Axes, grid: str | None = "y") -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COLORS["axis"])
        spine.set_linewidth(0.55)
    if grid:
        ax.grid(axis=grid, color=COLORS["grid"], linewidth=0.45)
        ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.10, 1.08, label, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")


def draw(city: pd.DataFrame, pathway: pd.DataFrame, curve: pd.DataFrame) -> plt.Figure:
    apply_style()
    fig = plt.figure(figsize=(7.35, 6.15))
    gs = fig.add_gridspec(2, 2, left=0.08, right=0.97, top=0.89, bottom=0.10, wspace=0.37, hspace=0.55)
    ax_a = fig.add_subplot(gs[0, 0])
    locations = city_centres()
    mapped = city.merge(locations, on="city_id", how="left")
    if LAND.exists():
        gpd.read_file(LAND).to_crs("EPSG:4326").plot(ax=ax_a, color="#F5F6F4", edgecolor="#B9BEC4", linewidth=0.20, zorder=0)
    max_arle = max(float(mapped["total_arle"].quantile(0.98)), 1e-9)
    sizes = 8 + 60 * np.sqrt((mapped["total_arle"] / max_arle).clip(0, 1))
    scatter = ax_a.scatter(mapped["city_lon"], mapped["city_lat"], c=mapped["n_adm2_to_cover_80pct"], s=sizes, cmap="YlOrRd", alpha=0.82, edgecolor="white", linewidth=0.3)
    ax_a.set_xlim(-180, 180)
    ax_a.set_ylim(-58, 82)
    ax_a.set_xticks([-120, -60, 0, 60, 120])
    ax_a.set_xticklabels(["120°W", "60°W", "0°", "60°E", "120°E"])
    ax_a.set_yticks([-40, 0, 40, 80])
    ax_a.set_yticklabels(["40°S", "0°", "40°N", "80°N"])
    ax_a.set_xlabel("Longitude")
    ax_a.set_ylabel("Latitude")
    ax_a.set_title("Local coordination demand varies among recurrent systems")
    format_axis(ax_a, grid=None)
    panel_label(ax_a, "a")
    cbar = fig.colorbar(scatter, ax=ax_a, orientation="horizontal", pad=0.24, fraction=0.055)
    cbar.set_label("Minimum ADM2 units covering 80% of ARLE")

    ax_b = fig.add_subplot(gs[0, 1])
    order = [p for p in ["Cropland-managed", "Open vegetation", "Forest", "Other"] if p in pathway["pathway"].unique()]
    values = [pathway.loc[pathway["pathway"].eq(p), "n_adm2_to_cover_80pct"].to_numpy() for p in order]
    box = ax_b.boxplot(values, tick_labels=order, patch_artist=True, showfliers=False, widths=0.62)
    for patch, name in zip(box["boxes"], order):
        patch.set_facecolor(COLORS[name])
        patch.set_alpha(0.82)
    ax_b.set_ylabel("Minimum ADM2 units for 80% coverage")
    ax_b.set_title("Pathways imply different local coordination spans")
    ax_b.set_xticklabels([name.replace("Cropland-managed", "Cropland-managed").replace("Open vegetation", "Open vegetation") for name in order], rotation=0, ha="center")
    ax_b.tick_params(axis="x", labelsize=5.9, pad=2)
    format_axis(ax_b)
    panel_label(ax_b, "b")

    ax_c = fig.add_subplot(gs[1, 0])
    for name in ["Cropland-managed", "Open vegetation"]:
        data = curve[curve["pathway"].eq(name)]
        if data.empty:
            continue
        ax_c.plot(data["k_adm2"], data["weighted_mean_coverage"] * 100, marker="o", linewidth=1.7, color=COLORS[name], label=name)
    ax_c.set_xticks([1, 2, 3, 5, 10], ["Top 1", "Top 2", "Top 3", "Top 5", "Top 10"])
    ax_c.set_ylim(0, 102)
    ax_c.set_xlabel("Highest-contributing ADM2 units included")
    ax_c.set_ylabel("ARLE covered (%)")
    ax_c.set_title("A small set of source jurisdictions captures most pressure")
    format_axis(ax_c)
    panel_label(ax_c, "c")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)

    ax_d = fig.add_subplot(gs[1, 1])
    summary_rows = []
    for name, group in pathway.groupby("pathway"):
        summary_rows.append(
            {
                "pathway": name,
                "outside_adm1": np.average(group["outside_core_adm1_share"], weights=group["total_arle"]),
                "outside_adm2": np.average(group["outside_core_adm2_share"], weights=group["total_arle"]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary = summary.set_index("pathway").reindex(order).reset_index()
    x = np.arange(len(summary))
    width = 0.36
    ax_d.bar(x - width / 2, summary["outside_adm1"] * 100, width, color=COLORS["adm1"], label="Outside focal ADM1")
    ax_d.bar(x + width / 2, summary["outside_adm2"] * 100, width, color=COLORS["adm2"], label="Outside focal ADM2")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(summary["pathway"], rotation=0, ha="center")
    ax_d.tick_params(axis="x", labelsize=5.9, pad=2)
    ax_d.set_ylabel("ARLE outside focal unit (%)")
    ax_d.set_title("Fine-scale cross-boundary pressure dominates")
    format_axis(ax_d)
    panel_label(ax_d, "d")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=5.8)
    fig.suptitle("Recurrent 4.8-50 km pressure creates measurable cross-jurisdiction coordination demand", fontsize=9.3, fontweight="bold", y=0.982)
    return fig


def save_figure(fig: plt.Figure) -> None:
    for ext in ["png", "pdf", "svg", "tiff"]:
        kwargs = {"dpi": 600, "transparent": True, "bbox_inches": "tight", "pad_inches": 0.04}
        if ext == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(FIG_ROOT / ext / f"{STEM}.{ext}", **kwargs)
        fig.savefig(FIG_ROOT / ext / f"Fig5_v19_coordination_demand.{ext}", **kwargs)
    plt.close(fig)


def weighted_mean(frame: pd.DataFrame, value: str) -> float:
    data = frame[[value, "total_arle"]].dropna()
    return float(np.average(data[value], weights=data["total_arle"]))


def write_report(country: pd.DataFrame, city: pd.DataFrame, pathway: pd.DataFrame, curve: pd.DataFrame, events: pd.DataFrame) -> None:
    coverage = country["cumulative_arle"].sum() / pd.read_csv(RECURRENCE).query("recurrence_fraction >= @RECURRENCE_THRESHOLD")["cumulative_arle"].sum()
    lines = [
        "# Cross-jurisdiction coordination demand in recurrent 4.8-50 km pressure systems",
        "",
        "## Design",
        "",
        f"The analysis includes city-zones above the fire-active annual reference in at least half of 2002-2023. These recurrent units carry 94.0% of full-sample cumulative outer-band ARLE. Countries were added in descending recurrent ARLE order until cumulative coverage first reached {COUNTRY_COVERAGE_TARGET:.0%}; {len(country)} countries cover {coverage:.1%} of recurrent ARLE.",
        "",
        "Redesigned annual ARLE was allocated back to linked GFA fire events in proportion to event REPI. Actual ignition coordinates and city cores were assigned to geoBoundaries ADM1 and ADM2 polygons. For each city and pathway, the analysis counts contributing ADM2 units and calculates the minimum number needed to cover 50%, 80% and 90% of ARLE.",
        "",
        "## Results",
        "",
        f"- Recurrent event links with administrative assignment: {len(events):,}.",
        f"- Recurrent cities represented: {city['city_id'].nunique()}.",
        f"- ARLE-weighted mean minimum ADM2 units for 80% coverage: {weighted_mean(city, 'n_adm2_to_cover_80pct'):.2f}.",
        f"- ARLE-weighted mean effective ADM2 count (inverse HHI): {weighted_mean(city, 'effective_adm2_hhi'):.2f}.",
        f"- ARLE outside the focal ADM1: {weighted_mean(city, 'outside_core_adm1_share'):.1%}; outside focal ADM2: {weighted_mean(city, 'outside_core_adm2_share'):.1%}.",
        "",
        "## Pathway differences",
        "",
    ]
    for name, group in pathway.groupby("pathway"):
        lines.append(
            f"- {name}: {group['city_id'].nunique()} cities; weighted mean {weighted_mean(group, 'n_adm2_to_cover_80pct'):.2f} ADM2 units for 80% coverage; {weighted_mean(group, 'outside_core_adm1_share'):.1%} outside focal ADM1 and {weighted_mean(group, 'outside_core_adm2_share'):.1%} outside focal ADM2."
        )
    lines.extend(["", "## Coverage curves", ""])
    for name in ["Cropland-managed", "Open vegetation"]:
        data = curve[curve["pathway"].eq(name)].set_index("k_adm2")
        if not data.empty:
            lines.append(f"- {name}: the highest-contributing ADM2 covers {data.loc[1, 'weighted_mean_coverage']:.1%}; the top three cover {data.loc[3, 'weighted_mean_coverage']:.1%}; the top five cover {data.loc[5, 'weighted_mean_coverage']:.1%}.")
    lines.extend(
        [
            "",
            "## Governance interpretation",
            "",
            "Recurrent outer-band fire pressure is neither a single-city-core problem nor an unbounded global coordination problem. Most pressure can be covered by a finite set of repeatedly contributing local jurisdictions, while the required span differs by landscape pathway. This provides an operational basis for defining regional monitoring and management coalitions around recurrent source jurisdictions.",
            "",
            "The metrics describe potential spatial coordination demand, not observed institutional cooperation, legal responsibility, administrative cost or policy effectiveness. ADM hierarchy meanings vary among countries, and contemporary boundaries do not reconstruct historical changes.",
        ]
    )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    CAPTION.write_text(
        "**Supplementary Fig. S24 | Cross-jurisdiction coordination demand in recurrent 4.8-50 km fire-pressure systems.** "
        "a, Minimum number of source ADM2 units required to cover 80% of each recurrent city's cumulative ARLE. "
        "b, Distribution of the 80%-coverage count by landscape pathway. c, ARLE coverage obtained by including the highest-contributing one, two, three, five or ten ADM2 source units. "
        "d, ARLE share originating outside the administrative units containing the focal city core. The analysis uses actual GFA ignition coordinates and covers countries representing 90% of recurrent outer-band ARLE. "
        "The metrics indicate potential coordination span, not legal responsibility, institutional performance or policy effects.\n",
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    recurrent, country = select_recurrent_country_sample()
    country.to_csv(OUT / "recurrent_country_coverage_selection.csv", index=False)
    if CACHE.exists():
        assigned = pd.read_csv(CACHE)
        print(f"Reused {len(assigned):,} cached recurrent event links")
    else:
        events, annual = load_event_links(recurrent)
        events = add_ignition_coordinates(events)
        events = allocate_arle(events, annual)
        assigned = build_administrative_assignment(events)
        assigned.to_csv(CACHE, index=False, compression="gzip")
    city = summarize_units(assigned, ["city_id", "city_name", "country"])
    city = add_external_shares(assigned, city, ["city_id", "city_name", "country"])
    pathway = summarize_units(assigned, ["city_id", "city_name", "country", "pathway"])
    pathway = add_external_shares(assigned, pathway, ["city_id", "city_name", "country", "pathway"])
    curve = coverage_curve(assigned)
    city.to_csv(OUT / "recurrent_city_coordination_metrics.csv", index=False)
    pathway.to_csv(OUT / "recurrent_city_pathway_coordination_metrics.csv", index=False)
    curve.to_csv(OUT / "recurrent_pathway_adm2_coverage_curves.csv", index=False)
    country.to_csv(SOURCE / "figs24_country_coverage_selection.csv", index=False)
    city.to_csv(SOURCE / "figs24_city_coordination_metrics.csv", index=False)
    pathway.to_csv(SOURCE / "figs24_city_pathway_coordination_metrics.csv", index=False)
    curve.to_csv(SOURCE / "figs24_pathway_adm2_coverage_curves.csv", index=False)
    figure = draw(city, pathway, curve)
    save_figure(figure)
    write_report(country, city, pathway, curve, assigned)
    print(city.describe(include="all").to_string())
    print(curve.to_string(index=False))


if __name__ == "__main__":
    main()
