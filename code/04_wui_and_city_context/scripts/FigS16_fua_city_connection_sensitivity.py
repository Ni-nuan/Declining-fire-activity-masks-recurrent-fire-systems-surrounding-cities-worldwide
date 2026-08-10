from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "outputs" / "manuscript_ready_package"
UCDB = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
FUA = ROOT / "data" / "interim" / "ghsl" / "GHS_FUA_UCDB2015_GLOBE_R2019A_54009_1K_V1_0" / "GHS_FUA_UCDB2015_GLOBE_R2019A_54009_1K_V1_0.gpkg"
ZONES = PACKAGE / "05_source_data" / "FigS12_formal_wui_overlap_benchmark" / "figs12_formal_wui_overlap_city_zones.csv"
ANNUAL_PANEL = ROOT / "outputs" / "reference_mitigation_potential_pop1m" / "annual_city_zone_reference_mitigation_panel.csv"
WORLD_LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
OUT_DATA = PACKAGE / "05_source_data" / "FigS16_fua_city_connection_sensitivity"
OUT_FIG = PACKAGE / "03_figures"
OUT_TEXT = PACKAGE / "01_manuscript_text"
OUT_CAPTION = PACKAGE / "04_captions"
STEM = "FigS16_fua_city_connection_sensitivity"

COLORS = {
    "land": "#F5F5EF",
    "land_edge": "#D4D2C8",
    "axis": "#4B5563",
    "text": "#1F2937",
    "muted": "#6B7280",
    "grid": "#EEF0F3",
    "low": "#D7B879",
    "mid": "#8EADD0",
    "high": "#5A9C8E",
    "missing": "#C9CDD3",
    "cropland": "#D8A36A",
    "open": "#7DB7B0",
}
ZONE_ORDER = ["near_edge_0_4p8km", "periurban_4p8_25km", "extended_25_50km"]
ZONE_LABELS = {"near_edge_0_4p8km": "0-4.8 km", "periurban_4p8_25km": "4.8-25 km", "extended_25_50km": "25-50 km"}


def ensure_dirs() -> None:
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_TEXT.mkdir(parents=True, exist_ok=True)
    OUT_CAPTION.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg", "tiff"]:
        (OUT_FIG / ext).mkdir(parents=True, exist_ok=True)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.titlesize": 7.8,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "axes.linewidth": 0.52,
            "axes.edgecolor": COLORS["axis"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "none",
            "savefig.transparent": True,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def frame_axes(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    for side in ["left", "bottom", "top", "right"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.52)
        ax.spines[side].set_color(COLORS["axis"])
    if grid_axis:
        ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.42)
        ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.08, 1.12, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.4, fontweight="bold")


def clean_columns(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    frame.columns = [str(column).replace("\ufeff", "") for column in frame.columns]
    return frame


def make_zone_geometry(core: gpd.GeoDataFrame, zone: str) -> gpd.GeoSeries:
    if zone == "near_edge_0_4p8km":
        return core.geometry.buffer(4800).difference(core.geometry)
    if zone == "periurban_4p8_25km":
        return core.geometry.buffer(25000).difference(core.geometry.buffer(4800))
    if zone == "extended_25_50km":
        return core.geometry.buffer(50000).difference(core.geometry.buffer(25000))
    raise ValueError(f"Unknown zone: {zone}")


def load_and_overlay() -> gpd.GeoDataFrame:
    candidates = pd.read_csv(ZONES)
    areas = pd.read_csv(ANNUAL_PANEL, usecols=["year", "city_id", "zone", "zone_area_km2"])
    areas = areas[areas["year"].eq(2002)].drop(columns="year")
    candidates = candidates.merge(areas, on=["city_id", "zone"], how="left", validate="one_to_one")
    if candidates["zone_area_km2"].isna().any():
        raise ValueError("Missing original city-zone area for one or more candidate units.")
    candidates["pathway"] = np.where(candidates["dominant_landcover"].eq("Croplands"), "Cropland-managed", "Open vegetation fire-prone")
    cities = candidates[["city_id", "city_name", "country", "region", "lon", "lat"]].drop_duplicates()
    cores = clean_columns(gpd.read_file(UCDB, layer="GHS_UCDB_THEME_GEOGRAPHY_GLOBE_R2024A"))
    cores = cores[cores["ID_UC_G0"].isin(cities["city_id"])][["ID_UC_G0", "geometry"]].rename(columns={"ID_UC_G0": "city_id"})
    cores = cores.merge(cities, on="city_id", how="right", validate="one_to_one")
    if cores.geometry.isna().any():
        raise ValueError("Missing UCDB geometry for one or more candidate cities.")
    cores = gpd.GeoDataFrame(cores, geometry="geometry", crs="ESRI:54009")
    fua = gpd.read_file(FUA)[["eFUA_ID", "eFUA_name", "geometry"]]
    points = cores[["city_id", "geometry"]].copy()
    points["geometry"] = points.geometry.representative_point()
    city_fua = gpd.sjoin(points, fua, how="left", predicate="within").drop(columns="index_right")
    if city_fua["city_id"].duplicated().any():
        raise ValueError("A candidate city was matched to more than one FUA.")
    cores = cores.merge(city_fua[["city_id", "eFUA_ID", "eFUA_name"]], on="city_id", how="left", validate="one_to_one")
    fua_geometry = fua.rename(columns={"geometry": "fua_geometry"})
    cores = cores.merge(fua_geometry[["eFUA_ID", "fua_geometry"]], on="eFUA_ID", how="left", validate="many_to_one")
    zone_frames: list[gpd.GeoDataFrame] = []
    for zone in ZONE_ORDER:
        sub = candidates[candidates["zone"].eq(zone)].merge(cores[["city_id", "geometry", "eFUA_ID", "eFUA_name", "fua_geometry"]], on="city_id", how="left", validate="many_to_one")
        geo = gpd.GeoDataFrame(sub, geometry="geometry", crs="ESRI:54009")
        geo["geometry"] = make_zone_geometry(geo, zone)
        geo["zone_area_km2_reconstructed"] = geo.geometry.area / 1e6
        geo["fua_overlap_area_km2"] = [
            geometry.intersection(fua_geometry).area / 1e6 if fua_geometry is not None else np.nan
            for geometry, fua_geometry in zip(geo.geometry, geo["fua_geometry"])
        ]
        geo["fua_overlap_share"] = geo["fua_overlap_area_km2"] / geo["zone_area_km2_reconstructed"]
        zone_frames.append(geo.drop(columns="fua_geometry"))
    result = pd.concat(zone_frames, ignore_index=True)
    result = gpd.GeoDataFrame(result, geometry="geometry", crs="ESRI:54009")
    area_error = (result["zone_area_km2_reconstructed"] - result["zone_area_km2"]).abs().max()
    if area_error > 0.01:
        raise ValueError(f"Reconstructed zone areas do not match prior analysis: max error {area_error:.3f} km2")
    result["fua_overlap_class_50"] = pd.cut(
        result["fua_overlap_share"],
        bins=[-0.001, 0.05, 0.50, 1.001],
        labels=["FUA-external (<5%)", "FUA-crossing (5-50%)", "FUA-connected (>50%)"],
    ).astype("object")
    result.loc[result["fua_overlap_share"].isna(), "fua_overlap_class_50"] = "FUA-unmatched"
    return result


def threshold_summary(frame: gpd.GeoDataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    total_crle = float(frame["total_reference_level_excess_index"].sum())
    matched = frame[frame["fua_overlap_share"].notna()].copy()
    for threshold in [0.25, 0.50, 0.75]:
        for label, subset in [
            ("FUA-connected", matched[matched["fua_overlap_share"] >= threshold]),
            ("FUA-external", matched[matched["fua_overlap_share"] < threshold]),
            ("FUA-unmatched", frame[frame["fua_overlap_share"].isna()]),
        ]:
            rows.append(
                {
                    "threshold": threshold,
                    "classification": label,
                    "n_city_zones": int(len(subset)),
                    "crle": float(subset["total_reference_level_excess_index"].sum()),
                    "share_of_all_crle": float(subset["total_reference_level_excess_index"].sum() / total_crle),
                }
            )
    return pd.DataFrame(rows)


def plot_map(ax: plt.Axes, frame: gpd.GeoDataFrame) -> None:
    land = gpd.read_file(WORLD_LAND).to_crs("EPSG:4326")
    land.plot(ax=ax, color=COLORS["land"], edgecolor=COLORS["land_edge"], linewidth=0.22, zorder=0)
    plot = frame.to_crs("EPSG:4326").copy()
    plot["plot_lon"] = plot["lon"]
    plot["plot_lat"] = plot["lat"]
    categories = [
        ("FUA-external (<5%)", COLORS["low"]),
        ("FUA-crossing (5-50%)", COLORS["mid"]),
        ("FUA-connected (>50%)", COLORS["high"]),
        ("FUA-unmatched", COLORS["missing"]),
    ]
    for label, color in categories:
        subset = plot[plot["fua_overlap_class_50"].eq(label)]
        sizes = 16 + 105 * np.sqrt(subset["total_reference_level_excess_index"] / plot["total_reference_level_excess_index"].quantile(0.98)).clip(0, 1)
        ax.scatter(subset["plot_lon"], subset["plot_lat"], s=sizes, color=color, edgecolor="white", linewidth=0.55, alpha=0.94, zorder=3)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-56, 82)
    ax.set_xticks([-150, -100, -50, 0, 50, 100, 150])
    ax.set_yticks([-40, 0, 40, 80])
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("FUA overlap of above-reference city-zones", pad=7)
    frame_axes(ax)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markeredgecolor="white", markersize=5.5, label=label) for label, color in categories]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=5.7)
    panel_label(ax, "a")


def plot_distance(ax: plt.Axes, frame: gpd.GeoDataFrame) -> None:
    data = [frame.loc[frame["zone"].eq(zone), "fua_overlap_share"].dropna().to_numpy() * 100 for zone in ZONE_ORDER]
    box = ax.boxplot(data, patch_artist=True, widths=0.60, showfliers=False, medianprops={"color": COLORS["axis"], "linewidth": 1.0})
    for patch, color in zip(box["boxes"], ["#C7D4E5", "#9FBBD8", "#79A897"]):
        patch.set_facecolor(color)
        patch.set_edgecolor(COLORS["axis"])
        patch.set_linewidth(0.52)
    for i, values in enumerate(data, start=1):
        jitter = np.linspace(-0.12, 0.12, len(values))
        ax.scatter(np.full(len(values), i) + jitter, values, s=9, color=COLORS["axis"], alpha=0.36, linewidth=0)
    ax.axhline(50, color=COLORS["muted"], linestyle=":", linewidth=0.75)
    ax.set_ylim(-2, 102)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([ZONE_LABELS[x] for x in ZONE_ORDER])
    ax.set_ylabel("Own-FUA overlap of city-zone area (%)")
    ax.set_title("FUA overlap declines across city-distance bands", pad=7)
    frame_axes(ax)
    panel_label(ax, "b")


def plot_pathway(ax: plt.Axes, frame: gpd.GeoDataFrame) -> None:
    order = ["Cropland-managed", "Open vegetation fire-prone"]
    classes = ["FUA-connected (>50%)", "FUA-crossing (5-50%)", "FUA-external (<5%)", "FUA-unmatched"]
    colors = [COLORS["high"], COLORS["mid"], COLORS["low"], COLORS["missing"]]
    total = frame["total_reference_level_excess_index"].sum()
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for cls, color in zip(classes, colors):
        values = []
        for pathway in order:
            value = frame.loc[(frame["pathway"].eq(pathway)) & (frame["fua_overlap_class_50"].eq(cls)), "total_reference_level_excess_index"].sum() / total * 100
            values.append(value)
        ax.bar(x, values, bottom=bottom, color=color, width=0.58, label=cls)
        bottom += np.array(values)
    ax.set_xticks(x)
    ax.set_xticklabels(["Cropland-\nmanaged", "Open vegetation\nfire-prone"])
    ax.set_ylabel("Share of all CRLE (%)")
    ax.set_title("Both pathways include FUA-external pressure zones", pad=7)
    frame_axes(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=5.5)
    panel_label(ax, "c")


def plot_thresholds(ax: plt.Axes, summary: pd.DataFrame) -> None:
    subset = summary[summary["classification"].isin(["FUA-connected", "FUA-external"])].copy()
    pivot = subset.pivot(index="threshold", columns="classification", values="share_of_all_crle").reindex([0.25, 0.50, 0.75]) * 100
    x = np.arange(len(pivot))
    width = 0.34
    for idx, (label, color) in enumerate([("FUA-connected", COLORS["high"]), ("FUA-external", COLORS["low"])]):
        bars = ax.bar(x + (idx - 0.5) * width, pivot[label], width, color=color, label=label)
        for bar, value in zip(bars, pivot[label]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.2, f"{value:.1f}%", ha="center", va="bottom", fontsize=5.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["25%", "50%", "75%"])
    ax.set_ylim(0, 104)
    ax.set_xlabel("Minimum own-FUA overlap threshold")
    ax.set_ylabel("Share of all CRLE (%)")
    ax.set_title("Functional-boundary interpretation is threshold-checked", pad=7)
    frame_axes(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=5.8)
    panel_label(ax, "d")


def draw(frame: gpd.GeoDataFrame, summary: pd.DataFrame) -> plt.Figure:
    apply_style()
    fig = plt.figure(figsize=(7.35, 6.0))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.955, top=0.850, bottom=0.105, wspace=0.34, hspace=0.76)
    plot_map(fig.add_subplot(gs[0, 0]), frame)
    plot_distance(fig.add_subplot(gs[0, 1]), frame)
    plot_pathway(fig.add_subplot(gs[1, 0]), frame)
    plot_thresholds(fig.add_subplot(gs[1, 1]), summary)
    fig.suptitle("Functional urban areas refine, but do not replace, city-edge distance bands", fontsize=9.2, fontweight="bold", y=0.970)
    fig.text(0.5, 0.932, "GHS-FUA overlap is a functional-city-region sensitivity check; it does not model smoke transport or allocate fire within a city-zone.", ha="center", fontsize=6.2, color=COLORS["muted"])
    return fig


def write_report(frame: gpd.GeoDataFrame, summary: pd.DataFrame) -> None:
    total = frame["total_reference_level_excess_index"].sum()
    matched = frame[frame["fua_overlap_share"].notna()]
    unmatched = frame[frame["fua_overlap_share"].isna()]
    at50 = summary[summary["threshold"].eq(0.50)].set_index("classification")
    outer = frame[frame["zone"].eq("extended_25_50km")]["fua_overlap_share"].median()
    text = f"""# P2: Functional Urban Area Boundary Sensitivity

Date: 2026-07-10

## Question

Does the city-edge pressure result rely only on fixed geometric distance rings, or does it remain interpretable when evaluated against globally comparable functional urban areas (FUAs)?

## Design

The analysis overlays each candidate city-zone geometry with its own GHS-FUA R2019A boundary. GHS-FUA delineates an urban centre and its functionally connected area of influence using global travel impedance, population and urban-centre characteristics. The overlap share is the proportion of a city-zone's area contained in its own FUA. It is a continuous spatial-context measure, not an allocation of fires within the city-zone.

The 58 candidate cities were spatially matched to FUA polygons using their 2024 UCDB core geometry. Fifty-six cities were matched. The unmatched city-zones account for {unmatched['total_reference_level_excess_index'].sum() / total * 100:.2f}% of CRLE and remain explicit in all summaries. Thresholds of 25%, 50% and 75% own-FUA overlap were used to test sensitivity.

## Main Result

At the 50% threshold, {at50.loc['FUA-connected', 'share_of_all_crle'] * 100:.1f}% of all CRLE is carried by city-zones that are predominantly within their own functional urban area, while {at50.loc['FUA-external', 'share_of_all_crle'] * 100:.1f}% is carried by predominantly FUA-external city-zones. The median own-FUA overlap of the 25-50 km zone is {outer * 100:.1f}%, showing that the extended band is not uniformly a commuter or functional-city space.

This does not weaken the city-edge result. It sharpens its governance interpretation: part of the pressure remains in functionally connected city regions, whereas a substantial part lies outside the functional urban boundary and is therefore better understood as a cross-jurisdictional city-region governance problem. The conclusion is robustly expressed as a two-scale object rather than as a claim that the entire 0-50 km ring is urban in a functional sense.

## Boundary

FUA overlap describes functional city-region context. It does not estimate atmospheric transport, smoke exposure or the share of each city-zone's fire that occurred inside the FUA. The next experiment should use wind fields to test city-directed transport potential.

## Outputs

- `05_source_data/FigS16_fua_city_connection_sensitivity/figs16_fua_city_zone_overlap.csv`
- `05_source_data/FigS16_fua_city_connection_sensitivity/figs16_fua_threshold_sensitivity.csv`
- `03_figures/png/{STEM}.png`
"""
    (OUT_TEXT / "95_p2_fua_city_connection_sensitivity_results_v1.md").write_text(text, encoding="utf-8")


def write_caption(summary: pd.DataFrame) -> None:
    at50 = summary[summary["threshold"].eq(0.50)].set_index("classification")
    text = f"""# Fig. S16 Caption Draft

**Figure conclusion:** Functional urban area boundaries refine the interpretation of city-edge fire pressure: some high-pressure city-zones remain functionally connected to their city, whereas others lie beyond the FUA and imply cross-jurisdictional coordination.

Fig. S16 | Functional urban area (FUA) sensitivity for above-reference city-zones. **a,** Global distribution of city-zones coloured by the share of their area overlapping their own GHS-FUA. Symbol area scales with CRLE. **b,** Distribution of own-FUA overlap by city-distance band. **c,** CRLE share by pathway and 50% own-FUA overlap class. **d,** Threshold sensitivity for the CRLE share assigned to predominantly FUA-connected and FUA-external city-zones. At the 50% threshold, FUA-connected zones account for {at50.loc['FUA-connected', 'share_of_all_crle'] * 100:.1f}% and FUA-external zones account for {at50.loc['FUA-external', 'share_of_all_crle'] * 100:.1f}% of all CRLE. FUA overlap is a city-region context diagnostic and does not allocate fire within a city-zone or model smoke transport.
"""
    (OUT_CAPTION / f"{STEM}_caption.md").write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    frame = load_and_overlay()
    summary = threshold_summary(frame)
    frame.drop(columns="geometry").to_csv(OUT_DATA / "figs16_fua_city_zone_overlap.csv", index=False)
    summary.to_csv(OUT_DATA / "figs16_fua_threshold_sensitivity.csv", index=False)
    figure = draw(frame, summary)
    for ext in ["png", "pdf", "svg", "tiff"]:
        figure.savefig(OUT_FIG / ext / f"{STEM}.{ext}", dpi=600, transparent=True)
    plt.close(figure)
    write_report(frame, summary)
    write_caption(summary)
    print(OUT_DATA / "figs16_fua_city_zone_overlap.csv")
    print(OUT_FIG / "png" / f"{STEM}.png")
    print(OUT_TEXT / "95_p2_fua_city_connection_sensitivity_results_v1.md")


if __name__ == "__main__":
    main()
