"""Formal 10 m Global WUI overlap benchmark using Zenodo GeoTIFF/VRT archives."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from shapely.geometry import box, mapping
from shapely.ops import transform as shp_transform


ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "outputs" / "manuscript_ready_package"
SRC_DIR = OUT_DIR / "05_source_data" / "FigS12_formal_wui_overlap_benchmark"
FIG_PNG = OUT_DIR / "03_figures" / "png" / "FigS12_formal_wui_overlap_benchmark.png"
FIG_PDF = OUT_DIR / "03_figures" / "pdf" / "FigS12_formal_wui_overlap_benchmark.pdf"
FIG_SVG = OUT_DIR / "03_figures" / "svg" / "FigS12_formal_wui_overlap_benchmark.svg"
FIG_TIFF = OUT_DIR / "03_figures" / "tiff" / "FigS12_formal_wui_overlap_benchmark.tiff"

GHSL_GPKG = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
WUI_DIR = ROOT / "data" / "raw" / "global_wui_zenodo"
EXCESS_CSV = (
    OUT_DIR
    / "05_source_data"
    / "Fig2_fig2_spatial_clustering"
    / "fig2_source_above_reference_city_zones.csv"
)
ANNUAL_CSV = (
    ROOT
    / "outputs"
    / "reference_mitigation_potential_pop1m"
    / "annual_city_zone_reference_mitigation_panel.csv"
)
WORLD_SHP = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
PARTIAL_CSV = SRC_DIR / "figs12_formal_wui_overlap_city_zones_geotiff.partial.csv"

CONTINENTS = ["AF", "AS", "EU", "NA", "OC", "SA"]
ZONE_RADII_M = {
    "near_edge_0_4p8km": (0, 4800),
    "periurban_4p8_25km": (4800, 25000),
    "extended_25_50km": (25000, 50000),
}
PALETTE = {
    "Formal WUI-dominant": "#7fb3d5",
    "Non-WUI working-landscape dominant": "#8cc7a1",
    "Mixed WUI-working context": "#d9b66f",
    "Urban/non-vegetated non-WUI dominant": "#c9c9c9",
    "No raster data": "#eeeeee",
}
PLOT_LABELS = {
    "Formal WUI-dominant": "Formal WUI",
    "Non-WUI working-landscape dominant": "Non-WUI working landscape",
    "Mixed WUI-working context": "Mixed WUI-working",
    "Urban/non-vegetated non-WUI dominant": "Urban/non-vegetated",
    "No raster data": "No raster data",
}
PATHWAY_LABELS = {
    "Cropland-managed pathway": "Cropland",
    "Open-vegetation fire-prone": "Open vegetation",
    "Open-vegetation fire-prone pathway": "Open vegetation",
}


def clean_columns(df: pd.DataFrame | gpd.GeoDataFrame) -> pd.DataFrame | gpd.GeoDataFrame:
    df = df.copy()
    df.columns = [str(c).replace("\ufeff", "").replace("锘", "").strip() for c in df.columns]
    return df


def find_col(columns: list[str], suffix: str) -> str:
    matches = [c for c in columns if c.endswith(suffix)]
    if not matches:
        raise KeyError(f"Could not find column ending with {suffix}")
    return matches[0]


def zip_vrt_uri(continent: str) -> str:
    zip_path = (WUI_DIR / f"{continent}.zip").resolve()
    return f"/vsizip/{zip_path.as_posix()}/{continent}/mosaic/WUI.vrt"


def continent_order(region: str, country: str) -> list[str]:
    region = str(region)
    country = str(country)
    if "Africa" in region:
        return ["AF"]
    if "Asia" in region:
        return ["AS"]
    if "Europe" in region:
        return ["EU"]
    if "Northern America" in region:
        return ["NA"]
    if "Latin America" in region or "Caribbean" in region:
        if country in {"Mexico", "Honduras", "Guatemala", "Nicaragua", "Cuba", "Dominican Republic", "Haiti"}:
            return ["NA", "SA"]
        return ["SA", "NA"]
    if "Australia" in region or "Oceania" in region:
        return ["OC"]
    return CONTINENTS


def load_city_geometries(city_ids: set[int]) -> gpd.GeoDataFrame:
    ghsl = gpd.read_file(
        GHSL_GPKG, layer="GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
    )
    ghsl = clean_columns(ghsl)
    id_col = find_col(list(ghsl.columns), "ID_UC_G0")
    name_col = find_col(list(ghsl.columns), "GC_UCN_MAI_2025")
    country_col = find_col(list(ghsl.columns), "GC_CNT_GAD_2025")
    ghsl = ghsl.rename(columns={id_col: "city_id", name_col: "ghsl_name", country_col: "ghsl_country"})
    ghsl["city_id"] = ghsl["city_id"].astype(int)
    return ghsl[ghsl["city_id"].isin(city_ids)][["city_id", "ghsl_name", "ghsl_country", "geometry"]]


def build_zone_geometries(excess: pd.DataFrame) -> gpd.GeoDataFrame:
    ghsl = load_city_geometries(set(excess["city_id"].astype(int)))
    rows = []
    for _, row in excess.iterrows():
        city_geom = ghsl.loc[ghsl["city_id"] == int(row["city_id"]), "geometry"].iloc[0]
        inner_m, outer_m = ZONE_RADII_M[row["zone"]]
        outer = city_geom.buffer(outer_m)
        inner = city_geom if inner_m == 0 else city_geom.buffer(inner_m)
        rows.append({**row.to_dict(), "geometry": outer.difference(inner)})
    zones = gpd.GeoDataFrame(rows, geometry="geometry", crs=ghsl.crs)
    zones["geometry"] = zones.geometry.make_valid()
    return zones


def read_counts_from_src(src: rasterio.io.DatasetReader, geom_src) -> dict[str, int | float]:
    bounds_poly = box(*src.bounds)
    if not geom_src.intersects(bounds_poly):
        return {"valid_wui_pixels": 0}

    minx, miny, maxx, maxy = geom_src.bounds
    try:
        window = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
    except Exception:
        return {"valid_wui_pixels": 0}
    window = window.round_offsets().round_lengths()
    full = Window(0, 0, src.width, src.height)
    window = window.intersection(full)
    if window.width <= 0 or window.height <= 0:
        return {"valid_wui_pixels": 0}

    data = src.read(1, window=window, masked=False)
    transform = src.window_transform(window)
    mask = geometry_mask(
        [mapping(geom_src)],
        out_shape=data.shape,
        transform=transform,
        invert=True,
        all_touched=False,
    )
    vals = data[mask]
    vals = vals[(vals >= 1) & (vals <= 8)]
    counts = {i: 0 for i in range(1, 9)}
    if vals.size:
        unique, n = np.unique(vals, return_counts=True)
        for k, v in zip(unique, n):
            counts[int(k)] = int(v)
    total = int(sum(counts.values()))
    out = {f"class_{i}_pixels": counts[i] for i in range(1, 9)}
    out["valid_wui_pixels"] = total
    out["formal_wui_share"] = sum(counts[i] for i in [1, 2, 3, 4]) / total if total else np.nan
    out["wui_forest_shrub_wetland_share"] = sum(counts[i] for i in [1, 2]) / total if total else np.nan
    out["wui_grassland_share"] = sum(counts[i] for i in [3, 4]) / total if total else np.nan
    out["nonwui_working_landscape_share"] = sum(counts[i] for i in [5, 6, 8]) / total if total else np.nan
    out["nonwui_urban_share"] = counts[7] / total if total else np.nan
    return out


def assign_context(row: pd.Series) -> str:
    if pd.isna(row["formal_wui_share"]):
        return "No raster data"
    if row["formal_wui_share"] >= 0.5:
        return "Formal WUI-dominant"
    if row["nonwui_working_landscape_share"] >= 0.5:
        return "Non-WUI working-landscape dominant"
    if row["nonwui_urban_share"] >= 0.5:
        return "Urban/non-vegetated non-WUI dominant"
    return "Mixed WUI-working context"


def pathway_from_landcover(value: str) -> str:
    return "Cropland-managed pathway" if "Cropland" in str(value) else "Open-vegetation fire-prone pathway"


def weighted_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    total_crle = df["total_reference_level_excess_index"].sum()
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        crle = g["total_reference_level_excess_index"].sum()
        row = dict(zip(group_cols, keys))
        row.update(
            n_city_zones=len(g),
            crle=crle,
            crle_share=crle / total_crle if total_crle else np.nan,
            mean_formal_wui_share=g["formal_wui_share"].mean(),
            crle_weighted_formal_wui_share=np.average(
                g["formal_wui_share"].fillna(0),
                weights=g["total_reference_level_excess_index"],
            )
            if crle > 0
            else np.nan,
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("crle", ascending=False)


def annual_context(overlap: pd.DataFrame) -> pd.DataFrame:
    annual = pd.read_csv(ANNUAL_CSV)
    annual = annual.merge(overlap[["city_id", "zone", "wui_overlap_context"]], on=["city_id", "zone"], how="inner")
    annual["positive_arle"] = annual["avoidable_emission_proxy"].clip(lower=0)
    summary = annual.groupby(["year", "wui_overlap_context"], as_index=False).agg(
        arle=("positive_arle", "sum"),
        observed_repi=("emission_proxy", "sum"),
        n_city_zones=("city_id", "nunique"),
    )
    total = summary.groupby("year", as_index=False)["arle"].sum().rename(columns={"arle": "total_arle"})
    summary = summary.merge(total, on="year", how="left")
    summary["arle_share"] = summary["arle"] / summary["total_arle"]
    return summary


def save_tables(overlap: pd.DataFrame) -> dict[str, pd.DataFrame]:
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    overlap.to_csv(SRC_DIR / "figs12_formal_wui_overlap_city_zones.csv", index=False, encoding="utf-8-sig")
    tables = {
        "overlap": overlap,
        "context": weighted_summary(overlap, ["wui_overlap_context"]),
        "pathway": weighted_summary(overlap, ["pathway", "wui_overlap_context"]),
        "distance": weighted_summary(overlap, ["zone", "wui_overlap_context"]),
        "annual": annual_context(overlap),
    }
    tables["context"].to_csv(SRC_DIR / "figs12_formal_wui_context_summary.csv", index=False, encoding="utf-8-sig")
    tables["pathway"].to_csv(SRC_DIR / "figs12_formal_wui_pathway_summary.csv", index=False, encoding="utf-8-sig")
    tables["distance"].to_csv(SRC_DIR / "figs12_formal_wui_distance_summary.csv", index=False, encoding="utf-8-sig")
    tables["annual"].to_csv(SRC_DIR / "figs12_formal_wui_annual_arle_context.csv", index=False, encoding="utf-8-sig")
    if PARTIAL_CSV.exists():
        PARTIAL_CSV.unlink()
    return tables


def plot_results(tables: dict[str, pd.DataFrame]) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.linewidth": 0.6,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "legend.frameon": False,
        }
    )
    overlap = tables["overlap"]
    context = tables["context"].sort_values("crle_share", ascending=True)
    pathway = tables["pathway"]
    annual = tables["annual"]

    fig = plt.figure(figsize=(7.25, 6.75))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.44)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    ax1.barh(
        context["wui_overlap_context"].map(PLOT_LABELS),
        context["crle_share"] * 100,
        color=[PALETTE.get(x, "#999999") for x in context["wui_overlap_context"]],
        edgecolor="#444444",
        linewidth=0.4,
    )
    ax1.set_xlabel("CRLE share (%)")
    ax1.set_title("a  Formal 10 m WUI benchmark")
    ax1.set_xlim(0, 105)
    for y, v in enumerate(context["crle_share"] * 100):
        if v > 85:
            ax1.text(v - 4.0, y, f"{v:.1f}%", va="center", ha="right", fontsize=6.5)
        else:
            ax1.text(v + 1.0, y, f"{v:.1f}%", va="center", ha="left", fontsize=6.5)

    pivot = pathway.pivot_table(index="pathway", columns="wui_overlap_context", values="crle_share", aggfunc="sum", fill_value=0)
    ordered = [x for x in PALETTE if x in pivot.columns]
    bottom = np.zeros(len(pivot))
    for ctx in ordered:
        vals = pivot[ctx].values * 100
        ax2.barh(
            [PATHWAY_LABELS.get(x, x) for x in pivot.index],
            vals,
            left=bottom,
            color=PALETTE[ctx],
            edgecolor="#444444",
            linewidth=0.35,
            label=PLOT_LABELS.get(ctx, ctx),
        )
        bottom += vals
    ax2.set_xlabel("Share of total CRLE (%)")
    ax2.set_title("b  Pathway contribution")

    world = gpd.read_file(WORLD_SHP).to_crs(4326)
    world.plot(ax=ax3, color="#f3f3f3", edgecolor="#c9c9c9", linewidth=0.25)
    for ctx, g in overlap.groupby("wui_overlap_context"):
        ax3.scatter(
            g["lon"],
            g["lat"],
            s=np.clip(np.sqrt(g["total_reference_level_excess_index"]) * 1.2, 8, 70),
            color=PALETTE.get(ctx, "#999999"),
            edgecolor="#333333",
            linewidth=0.25,
            alpha=0.85,
            label=PLOT_LABELS.get(ctx, ctx),
        )
    ax3.set_xlim(-180, 180)
    ax3.set_ylim(-55, 75)
    ax3.set_xticks(np.arange(-180, 181, 60))
    ax3.set_yticks(np.arange(-40, 81, 40))
    ax3.set_xlabel("Longitude")
    ax3.set_ylabel("Latitude")
    ax3.set_title("c  Above-reference city-zones")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=5.8, columnspacing=1.0, handletextpad=0.4)

    for ctx, g in annual.groupby("wui_overlap_context"):
        ax4.plot(g["year"], g["arle_share"] * 100, color=PALETTE.get(ctx, "#999999"), linewidth=1.6, label=PLOT_LABELS.get(ctx, ctx))
    ax4.set_xlabel("Year")
    ax4.set_ylabel("Annual ARLE share (%)")
    ax4.set_title("d  Annual ARLE context shares")
    ax4.set_xlim(2002, 2023)
    ax4.set_xticks([2002, 2007, 2012, 2017, 2023])
    ax4.legend(loc="center right", fontsize=5.8, handlelength=1.5)

    for ax in [ax1, ax2, ax3, ax4]:
        ax.tick_params(width=0.6, length=2.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)

    for path in [FIG_PNG, FIG_PDF, FIG_SVG, FIG_TIFF]:
        path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=450, bbox_inches="tight", transparent=True)
    fig.savefig(FIG_PDF, bbox_inches="tight", transparent=True)
    fig.savefig(FIG_SVG, bbox_inches="tight", transparent=True)
    fig.savefig(FIG_TIFF, dpi=600, bbox_inches="tight", transparent=True)
    plt.close(fig)


def main() -> None:
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    excess = pd.read_csv(EXCESS_CSV)
    excess["pathway"] = excess["dominant_landcover"].map(pathway_from_landcover)
    zones = build_zone_geometries(excess)
    rasters = {c: rasterio.open(zip_vrt_uri(c)) for c in CONTINENTS}
    records = []
    done = set()
    if PARTIAL_CSV.exists():
        partial = pd.read_csv(PARTIAL_CSV)
        records = partial.to_dict("records")
        done = set(zip(partial["city_id"].astype(int), partial["zone"].astype(str)))
        print(f"Resuming {len(done)} finished city-zones.", flush=True)

    try:
        for idx, row in zones.iterrows():
            key = (int(row["city_id"]), str(row["zone"]))
            if key in done:
                continue
            counts = None
            used_continent = None
            for continent in continent_order(row.get("region", ""), row.get("country", "")):
                src = rasters[continent]
                transformer = Transformer.from_crs(zones.crs, src.crs, always_xy=True).transform
                geom_src = shp_transform(transformer, row.geometry)
                trial = read_counts_from_src(src, geom_src)
                if trial.get("valid_wui_pixels", 0) > 0:
                    counts = trial
                    used_continent = continent
                    break
            if counts is None:
                counts = {"valid_wui_pixels": 0}
                counts.update({f"class_{i}_pixels": 0 for i in range(1, 9)})
                counts.update(
                    formal_wui_share=np.nan,
                    wui_forest_shrub_wetland_share=np.nan,
                    wui_grassland_share=np.nan,
                    nonwui_working_landscape_share=np.nan,
                    nonwui_urban_share=np.nan,
                )
                used_continent = ""
            rec = {k: row[k] for k in excess.columns}
            rec.update(counts)
            rec["wui_overlap_context"] = assign_context(pd.Series(rec))
            rec["wui_continent_archive"] = used_continent
            rec["wui_class_method"] = "Schug et al. Global WUI Zenodo GeoTIFF/VRT, 10 m"
            records.append(rec)
            pd.DataFrame(records).to_csv(PARTIAL_CSV, index=False, encoding="utf-8-sig")
            city_label = str(row["city_name"]).encode("ascii", errors="replace").decode("ascii")
            print(f"{idx + 1:03d}/{len(zones)} {city_label} {row['zone']} -> {rec['wui_overlap_context']}", flush=True)
    finally:
        for src in rasters.values():
            src.close()

    overlap = pd.DataFrame(records)
    tables = save_tables(overlap)
    plot_results(tables)


if __name__ == "__main__":
    main()
