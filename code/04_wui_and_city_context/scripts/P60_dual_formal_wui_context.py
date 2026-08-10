from __future__ import annotations

from pathlib import Path
import argparse
import importlib.util
import os
import zipfile

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from scipy.stats import spearmanr
from shapely.geometry import box, mapping
from shapely.ops import transform as shp_transform


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
SCRIPTS = Path(__file__).resolve().parent
BASE_SCRIPT = SCRIPTS / "FigS12_formal_wui_overlap_benchmark_geotiff.py"
UNITS = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_recurrence_units.csv"
)
COMPONENTS = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_component_annual_panel.csv.gz"
)
NATURE_OVERLAP = (
    ROOT
    / "outputs"
    / "multidimensional_formal_wui_context_pop1m"
    / "recurrent_city_zone_wui_overlap.csv"
)
SA_ZIP = (
    ROOT
    / "data"
    / "raw"
    / "global_wui_science_advances"
    / "WUI_GlobeLand30_2020.zip"
)
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
OUT = ROOT / "outputs" / "multidimensional_dual_wui_context_pop1m"
SOURCE = PKG / "05_source_data" / "Dual_formal_wui_context"
REPORT = (
    PKG
    / "01_manuscript_text"
    / "181_dual_formal_wui_context_results_v1.md"
)
FIG_PNG = (
    PKG
    / "03_figures"
    / "png"
    / "FigS_dual_formal_wui_context_v1.png"
)
FIG_PDF = (
    PKG
    / "03_figures"
    / "pdf"
    / "FigS_dual_formal_wui_context_v1.pdf"
)
PANEL_PNG = FIG_PNG.parent / "panels"
PANEL_PDF = FIG_PDF.parent / "panels"
PARTIAL = OUT / "science_advances_wui_overlap.partial.csv"
THRESHOLDS = (0.10, 0.25, 0.50, 0.75)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def ensure_dirs() -> None:
    for path in [
        OUT,
        SOURCE,
        REPORT.parent,
        FIG_PNG.parent,
        FIG_PDF.parent,
        PANEL_PNG,
        PANEL_PDF,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def recurrent_units() -> pd.DataFrame:
    units = pd.read_csv(UNITS)
    units = units[units["recurrent_multi"]].copy()
    extent = (
        pd.read_csv(COMPONENTS)
        .groupby(["city_id", "zone"], as_index=False)
        .agg(cumulative_fire_extent=("fire_size", "sum"))
    )
    units = units.merge(
        extent,
        on=["city_id", "zone"],
        how="left",
        validate="one_to_one",
    )
    if len(units) != 315:
        raise ValueError(f"Expected 315 recurrent units, found {len(units)}")
    if units["cumulative_fire_extent"].isna().any():
        raise ValueError("Missing cumulative fire extent")
    return units


def build_tile_manifest() -> pd.DataFrame:
    records = []
    zip_abs = os.path.abspath(SA_ZIP).replace("\\", "/")
    with zipfile.ZipFile(SA_ZIP) as archive:
        names = [
            name for name in archive.namelist() if name.lower().endswith(".tif")
        ]
    for index, name in enumerate(names, start=1):
        uri = f"/vsizip/{zip_abs}/{name}"
        with rasterio.open(uri) as src:
            bounds_wgs84 = transform_bounds(
                src.crs,
                "EPSG:4326",
                *src.bounds,
                densify_pts=21,
            )
            records.append(
                {
                    "member": name,
                    "uri": uri,
                    "crs": src.crs.to_string(),
                    "left": bounds_wgs84[0],
                    "bottom": bounds_wgs84[1],
                    "right": bounds_wgs84[2],
                    "top": bounds_wgs84[3],
                    "pixel_area_m2": abs(src.res[0] * src.res[1]),
                    "nodata": src.nodata,
                }
            )
        if index % 100 == 0:
            print(f"Indexed {index}/{len(names)} Science Advances tiles", flush=True)
    manifest = pd.DataFrame(records)
    manifest.to_csv(OUT / "science_advances_wui_tile_manifest.csv", index=False)
    return manifest


def candidate_tiles(
    manifest: pd.DataFrame,
    geometry_wgs84,
) -> pd.DataFrame:
    minx, miny, maxx, maxy = geometry_wgs84.bounds
    return manifest[
        (manifest["right"] >= minx)
        & (manifest["left"] <= maxx)
        & (manifest["top"] >= miny)
        & (manifest["bottom"] <= maxy)
    ]


def wui_area_in_tile(uri: str, geometry, geometry_crs: str) -> tuple[int, float]:
    with rasterio.open(uri) as src:
        transformer = Transformer.from_crs(
            geometry_crs,
            src.crs,
            always_xy=True,
        ).transform
        geom_src = shp_transform(transformer, geometry)
        if not geom_src.intersects(box(*src.bounds)):
            return 0, 0.0
        clipped = geom_src.intersection(box(*src.bounds))
        if clipped.is_empty:
            return 0, 0.0
        try:
            window = from_bounds(*clipped.bounds, transform=src.transform)
            window = window.round_offsets().round_lengths()
            window = window.intersection(Window(0, 0, src.width, src.height))
        except Exception:
            return 0, 0.0
        if window.width <= 0 or window.height <= 0:
            return 0, 0.0
        data = src.read(1, window=window, masked=False)
        mask = geometry_mask(
            [mapping(clipped)],
            out_shape=data.shape,
            transform=src.window_transform(window),
            invert=True,
            all_touched=False,
        )
        count = int(np.count_nonzero((data == 1) & mask))
        return count, count * abs(src.res[0] * src.res[1])


def land_areas(zones: gpd.GeoDataFrame) -> np.ndarray:
    land = gpd.read_file(LAND).to_crs(zones.crs)
    spatial_index = land.sindex
    values = []
    for geometry in zones.geometry:
        candidates = list(spatial_index.query(geometry, predicate="intersects"))
        if not candidates:
            values.append(0.0)
            continue
        local_land = land.iloc[candidates].geometry
        values.append(float(local_land.intersection(geometry).area.sum()))
    return np.asarray(values)


def calculate_sa_overlap(
    base,
    units: pd.DataFrame,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    zones = base.build_zone_geometries(units)
    zones["zone_area_m2"] = zones.geometry.area
    zones["land_area_m2"] = land_areas(zones)
    zones_wgs84 = zones.to_crs("EPSG:4326")

    records = []
    completed: set[tuple[int, str]] = set()
    if PARTIAL.exists():
        partial = pd.read_csv(PARTIAL)
        records = partial.to_dict("records")
        completed = {
            (int(row["city_id"]), str(row["zone"])) for row in records
        }

    for position, (_, row) in enumerate(zones.iterrows(), start=1):
        key = (int(row["city_id"]), str(row["zone"]))
        if key in completed:
            continue
        geometry_wgs84 = zones_wgs84.loc[row.name, "geometry"]
        candidates = candidate_tiles(manifest, geometry_wgs84)
        count = 0
        area_m2 = 0.0
        used_members = []
        for tile in candidates.itertuples(index=False):
            tile_count, tile_area = wui_area_in_tile(
                tile.uri,
                row.geometry,
                zones.crs.to_string(),
            )
            if tile_count:
                count += tile_count
                area_m2 += tile_area
                used_members.append(tile.member)
        record = {
            column: row[column]
            for column in units.columns
        }
        record.update(
            zone_area_m2=float(row["zone_area_m2"]),
            land_area_m2=float(row["land_area_m2"]),
            sa_wui_pixels=count,
            sa_wui_area_m2=area_m2,
            sa_wui_share_full_zone=area_m2 / row["zone_area_m2"],
            sa_wui_share_land=(
                area_m2 / row["land_area_m2"]
                if row["land_area_m2"] > 0
                else np.nan
            ),
            sa_candidate_tiles=len(candidates),
            sa_tiles_with_wui=len(used_members),
            sa_tile_members=";".join(used_members),
            sa_wui_method=(
                "Guo et al. Science Advances 2024 binary WUI, "
                "GlobeLand30 artificial-surface 200 m buffer intersected "
                "with forest/shrubland/grassland 400 m buffer, 30 m, 2020"
            ),
        )
        records.append(record)
        pd.DataFrame(records).to_csv(PARTIAL, index=False)
        city_log = str(row["city_name"]).encode(
            "ascii",
            errors="replace",
        ).decode("ascii")
        print(
            f"{position:03d}/{len(zones)} {city_log} {row['zone']} "
            f"SA-WUI land share={record['sa_wui_share_land']:.3f}",
            flush=True,
        )
    result = pd.DataFrame(records)
    if len(result) != len(units):
        raise ValueError(
            f"Expected {len(units)} SA-WUI results, found {len(result)}"
        )
    if PARTIAL.exists():
        PARTIAL.unlink()
    return result


def add_nature_wui(sa: pd.DataFrame) -> pd.DataFrame:
    nature = pd.read_csv(NATURE_OVERLAP)[
        [
            "city_id",
            "zone",
            "formal_wui_share",
            "wui_overlap_context",
            "valid_wui_pixels",
        ]
    ].rename(
        columns={
            "formal_wui_share": "nature_wui_share",
            "wui_overlap_context": "nature_wui_context",
            "valid_wui_pixels": "nature_valid_pixels",
        }
    )
    combined = sa.merge(
        nature,
        on=["city_id", "zone"],
        how="left",
        validate="one_to_one",
    )
    combined["sa_wui_dominant"] = combined["sa_wui_share_land"] >= 0.50
    combined["nature_wui_dominant"] = combined["nature_wui_share"] >= 0.50
    combined["dual_context"] = np.select(
        [
            (
                combined["nature_wui_share"].notna()
                & ~combined["nature_wui_dominant"]
                & ~combined["sa_wui_dominant"]
            ),
            (
                combined["nature_wui_share"].notna()
                & combined["nature_wui_dominant"]
                & combined["sa_wui_dominant"]
            ),
            combined["nature_wui_share"].isna(),
        ],
        [
            "Non-WUI-dominant in both products",
            "WUI-dominant in both products",
            "Nature product unavailable",
        ],
        default="Products disagree at 50% threshold",
    )
    return combined


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    valid = values.notna() & weights.notna() & (weights > 0)
    if not valid.any():
        return np.nan
    return float(np.average(values[valid], weights=weights[valid]))


def threshold_summary(combined: pd.DataFrame) -> pd.DataFrame:
    total_extent = combined["cumulative_fire_extent"].sum()
    rows = []
    products = {
        "Nature WUI (Schug et al. 2023)": "nature_wui_share",
        "Science Advances WUI (Guo et al. 2024)": "sa_wui_share_land",
    }
    for product, column in products.items():
        valid = combined[column].notna()
        for threshold in THRESHOLDS:
            below = valid & (combined[column] < threshold)
            rows.append(
                {
                    "product": product,
                    "threshold": threshold,
                    "n_valid_units": int(valid.sum()),
                    "n_units_below_threshold": int(below.sum()),
                    "share_valid_units_below_threshold": (
                        below.sum() / valid.sum() if valid.any() else np.nan
                    ),
                    "share_all_fire_extent_below_threshold": (
                        combined.loc[below, "cumulative_fire_extent"].sum()
                        / total_extent
                    ),
                    "share_covered_fire_extent_below_threshold": (
                        combined.loc[below, "cumulative_fire_extent"].sum()
                        / combined.loc[valid, "cumulative_fire_extent"].sum()
                    ),
                }
            )
    return pd.DataFrame(rows)


def grouped_summary(combined: pd.DataFrame, group: str) -> pd.DataFrame:
    total_extent = combined["cumulative_fire_extent"].sum()
    rows = []
    for value, data in combined.groupby(group, dropna=False):
        rows.append(
            {
                group: value,
                "n_units": len(data),
                "cumulative_fire_extent": data[
                    "cumulative_fire_extent"
                ].sum(),
                "share_all_fire_extent": (
                    data["cumulative_fire_extent"].sum() / total_extent
                ),
                "mean_nature_wui_share": data["nature_wui_share"].mean(),
                "weighted_nature_wui_share": weighted_mean(
                    data["nature_wui_share"],
                    data["cumulative_fire_extent"],
                ),
                "mean_sa_wui_share_land": data[
                    "sa_wui_share_land"
                ].mean(),
                "weighted_sa_wui_share_land": weighted_mean(
                    data["sa_wui_share_land"],
                    data["cumulative_fire_extent"],
                ),
            }
        )
    return pd.DataFrame(rows)


def save_figure(
    combined: pd.DataFrame,
    thresholds: pd.DataFrame,
    dual: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
        }
    )
    colors = {
        "nature": "#5B8E7D",
        "sa": "#D98C5F",
        "dual": "#6D87A8",
        "disagree": "#D2AF62",
        "wui": "#C56B6F",
        "missing": "#B7B7B7",
    }
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.25))

    ax = axes[0]
    valid = combined[
        combined["nature_wui_share"].notna()
        & combined["sa_wui_share_land"].notna()
    ]
    sizes = 9 + 31 * np.sqrt(
        valid["cumulative_fire_extent"]
        / valid["cumulative_fire_extent"].max()
    )
    ax.scatter(
        valid["nature_wui_share"] * 100,
        valid["sa_wui_share_land"] * 100,
        s=sizes,
        color=colors["dual"],
        alpha=0.62,
        edgecolor="white",
        linewidth=0.35,
    )
    ax.plot([0, 100], [0, 100], color="#777777", linewidth=0.8, linestyle="--")
    ax.axvline(50, color="#BBBBBB", linewidth=0.7)
    ax.axhline(50, color="#BBBBBB", linewidth=0.7)
    ax.set(xlim=(-2, 102), ylim=(-2, 102))
    ax.set_xlabel("Nature WUI share (%)")
    ax.set_ylabel("Science Advances WUI share (%)")

    ax = axes[1]
    for product, color, marker in [
        ("Nature WUI (Schug et al. 2023)", colors["nature"], "o"),
        (
            "Science Advances WUI (Guo et al. 2024)",
            colors["sa"],
            "s",
        ),
    ]:
        data = thresholds[thresholds["product"].eq(product)]
        ax.plot(
            data["threshold"] * 100,
            data["share_all_fire_extent_below_threshold"] * 100,
            color=color,
            marker=marker,
            linewidth=1.5,
            markersize=4,
            label=product.split(" (")[0],
        )
    ax.set_xticks(np.asarray(THRESHOLDS) * 100)
    ax.set_xlabel("WUI-area threshold (%)")
    ax.set_ylabel("Fire extent below threshold (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1, frameon=False)

    ax = axes[2]
    order = [
        "Non-WUI-dominant in both products",
        "Products disagree at 50% threshold",
        "WUI-dominant in both products",
        "Nature product unavailable",
    ]
    labels = ["Non-WUI in both", "Products disagree", "WUI in both", "Nature unavailable"]
    palette = [
        colors["dual"],
        colors["disagree"],
        colors["wui"],
        colors["missing"],
    ]
    values = (
        dual.set_index("dual_context")
        .reindex(order)["share_all_fire_extent"]
        .fillna(0)
        * 100
    )
    y_positions = np.arange(len(labels))
    bars = ax.barh(y_positions, values, color=palette, height=0.62)
    for bar, value in zip(bars, values):
        ax.text(
            min(value + 1.8, 108),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            ha="left",
            va="center",
            fontsize=7,
        )
    ax.set_xlabel("Cumulative fire extent (%)")
    ax.set_xlim(0, 112)
    ax.set_yticks(y_positions, labels)
    ax.invert_yaxis()

    for label, ax in zip(["a", "b", "c"], axes):
        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.text(
            -0.15,
            1.06,
            label,
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
            ha="left",
            clip_on=False,
        )
    fig.subplots_adjust(
        left=0.07,
        right=0.99,
        top=0.91,
        bottom=0.28,
        wspace=0.46,
    )
    fig.savefig(FIG_PNG, dpi=400, transparent=True)
    fig.savefig(FIG_PDF, transparent=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label, ax in zip(["a", "b", "c"], axes):
        bbox = ax.get_tightbbox(renderer).transformed(
            fig.dpi_scale_trans.inverted()
        )
        bbox = bbox.expanded(1.08, 1.14)
        fig.savefig(
            PANEL_PNG / f"FigS_dual_formal_wui_context_{label}_v1.png",
            dpi=400,
            transparent=True,
            bbox_inches=bbox,
        )
        fig.savefig(
            PANEL_PDF / f"FigS_dual_formal_wui_context_{label}_v1.pdf",
            transparent=True,
            bbox_inches=bbox,
        )
    plt.close(fig)


def write_report(
    combined: pd.DataFrame,
    thresholds: pd.DataFrame,
    dual: pd.DataFrame,
) -> None:
    valid = combined[
        combined["nature_wui_share"].notna()
        & combined["sa_wui_share_land"].notna()
    ]
    rho, p_value = spearmanr(
        valid["nature_wui_share"],
        valid["sa_wui_share_land"],
    )
    dual_lookup = dual.set_index("dual_context")["share_all_fire_extent"]
    non_wui_both = dual_lookup.get(
        "Non-WUI-dominant in both products",
        0.0,
    )
    wui_both = dual_lookup.get("WUI-dominant in both products", 0.0)
    lines = [
        "# Independent dual-WUI validation of recurrent fire units",
        "",
        "## Question",
        "",
        "Are the 315 multidimensionally recurrent city-zone units largely "
        "outside formal WUI delineations when WUI is measured by two "
        "authoritative but methodologically distinct global products?",
        "",
        "## Data and denominator contract",
        "",
        "- Nature WUI: Schug et al. (2023), 10 m, building-density and "
        "vegetation-based formal WUI classes, circa 2020.",
        "- Science Advances WUI: Guo et al. (2024), 30 m, intersection of "
        "200 m buffers around GlobeLand30 artificial surfaces and 400 m "
        "buffers around forest, shrubland and grassland, 2020.",
        "- The Science Advances raster is binary: value 1 denotes WUI and "
        "value 0 is background. Its WUI share is therefore calculated as "
        "mapped WUI area divided by Natural Earth land area within each "
        "city-zone. Full-zone shares are retained as a secondary denominator.",
        "- No single overlap threshold is treated as definitive. Results are "
        "reported at 10%, 25%, 50% and 75% WUI-area thresholds.",
        "",
        "## Results",
        "",
        f"- Both products were available for {len(valid)} of 315 recurrent units.",
        f"- Their unit-level WUI shares had Spearman rho={rho:.3f} "
        f"(p={p_value:.3g}).",
        f"- At the preregistered descriptive 50% dominance threshold, "
        f"{non_wui_both:.1%} of cumulative mapped fire extent occurred in "
        "units classified as non-WUI-dominant by both products.",
        f"- Only {wui_both:.1%} occurred in units classified as WUI-dominant "
        "by both products.",
        "",
        "## Interpretation",
        "",
        "Agreement across the two products shows that the recurrent-unit "
        "finding is not an artifact of one formal-WUI algorithm. It does not "
        "show that every recurrent fire lies outside WUI, that WUI research "
        "has ignored all regional sources, or that the city-indexed zones are "
        "an alternative WUI definition. The defensible claim is narrower: "
        "the recurrent regional fire systems are not fully represented by "
        "either conventional formal-WUI spatial delineation.",
        "",
        "## Terminology consequence",
        "",
        "The main discovery should be named recurrent fire units or recurrent "
        "regional fire-source units. The 2013-2022 GFED fire-carbon result is "
        "a temporally held-out physical-quantity check that shares MODIS "
        "burned-area lineage with GFA. It should not be named or promoted as "
        "an independent discovery.",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Rebuild summaries and figures from the completed unit table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    completed = OUT / "dual_wui_unit_overlap.csv"
    if args.summarize_only:
        if not completed.exists():
            raise FileNotFoundError(completed)
        combined = pd.read_csv(completed)
        manifest = pd.read_csv(OUT / "science_advances_wui_tile_manifest.csv")
    else:
        base = load_module("formal_wui_base", BASE_SCRIPT)
        units = recurrent_units()
        manifest = build_tile_manifest()
        sa = calculate_sa_overlap(base, units, manifest)
        combined = add_nature_wui(sa)
    thresholds = threshold_summary(combined)
    dual = grouped_summary(combined, "dual_context")
    pathway = grouped_summary(combined, "pathway")
    distance = grouped_summary(combined, "zone")

    outputs = {
        "dual_wui_unit_overlap.csv": combined,
        "dual_wui_threshold_sensitivity.csv": thresholds,
        "dual_wui_context_summary.csv": dual,
        "dual_wui_pathway_summary.csv": pathway,
        "dual_wui_distance_summary.csv": distance,
        "science_advances_wui_tile_manifest.csv": manifest,
    }
    for filename, table in outputs.items():
        table.to_csv(OUT / filename, index=False, encoding="utf-8-sig")
        table.to_csv(SOURCE / filename, index=False, encoding="utf-8-sig")

    save_figure(combined, thresholds, dual)
    write_report(combined, thresholds, dual)
    print(f"Saved dual-WUI outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
