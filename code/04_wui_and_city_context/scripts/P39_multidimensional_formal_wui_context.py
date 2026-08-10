from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
SCRIPTS = Path(__file__).resolve().parent
BASE_SCRIPT = (
    SCRIPTS / "FigS12_formal_wui_overlap_benchmark_geotiff.py"
)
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
OLD_OVERLAP = (
    PKG
    / "05_source_data"
    / "FigS27_recurrent_outer_formal_wui_benchmark"
    / "figs12_formal_wui_overlap_city_zones.csv"
)
OUT = ROOT / "outputs" / "multidimensional_formal_wui_context_pop1m"
SOURCE = (
    PKG / "05_source_data" / "Multidimensional_formal_wui_context"
)
REPORT = (
    PKG
    / "01_manuscript_text"
    / "178_multidimensional_formal_wui_context_results_v1.md"
)
PARTIAL = OUT / "new_recurrent_wui_overlap.partial.csv"

COUNT_COLUMNS = [
    *(f"class_{index}_pixels" for index in range(1, 9)),
    "valid_wui_pixels",
    "formal_wui_share",
    "wui_forest_shrub_wetland_share",
    "wui_grassland_share",
    "nonwui_working_landscape_share",
    "nonwui_urban_share",
    "wui_overlap_context",
    "wui_continent_archive",
    "wui_class_method",
]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)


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
    if units["cumulative_fire_extent"].isna().any():
        raise ValueError("Missing cumulative fire extent for recurrent units")
    return units


def reuse_old_overlap(
    units: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    old = pd.read_csv(OLD_OVERLAP)
    old = old[["city_id", "zone"] + COUNT_COLUMNS]
    reused = units.merge(
        old,
        on=["city_id", "zone"],
        how="inner",
        validate="one_to_one",
    )
    missing = units.merge(
        old[["city_id", "zone"]],
        on=["city_id", "zone"],
        how="left",
        indicator=True,
    )
    missing = missing[missing["_merge"].eq("left_only")].drop(
        columns="_merge"
    )
    return reused, missing


def calculate_missing(base, missing: pd.DataFrame) -> pd.DataFrame:
    if missing.empty:
        return missing
    zones = base.build_zone_geometries(missing)
    rasters = {
        continent: base.rasterio.open(base.zip_vrt_uri(continent))
        for continent in base.CONTINENTS
    }
    records = []
    if PARTIAL.exists():
        partial = pd.read_csv(PARTIAL)
        records = partial.to_dict("records")
    completed = {
        (int(record["city_id"]), str(record["zone"]))
        for record in records
    }
    try:
        for index, row in zones.iterrows():
            key = (int(row["city_id"]), str(row["zone"]))
            if key in completed:
                continue
            counts = None
            used = ""
            for continent in base.continent_order(
                row.get("region", ""), row.get("country", "")
            ):
                source = rasters[continent]
                transformer = base.Transformer.from_crs(
                    zones.crs, source.crs, always_xy=True
                ).transform
                geometry = base.shp_transform(transformer, row.geometry)
                trial = base.read_counts_from_src(source, geometry)
                if trial.get("valid_wui_pixels", 0) > 0:
                    counts = trial
                    used = continent
                    break
            if counts is None:
                counts = {
                    "valid_wui_pixels": 0,
                    **{
                        f"class_{class_id}_pixels": 0
                        for class_id in range(1, 9)
                    },
                }
                counts.update(
                    formal_wui_share=np.nan,
                    wui_forest_shrub_wetland_share=np.nan,
                    wui_grassland_share=np.nan,
                    nonwui_working_landscape_share=np.nan,
                    nonwui_urban_share=np.nan,
                )
            record = {column: row[column] for column in missing.columns}
            record.update(counts)
            record["wui_overlap_context"] = base.assign_context(
                pd.Series(record)
            )
            record["wui_continent_archive"] = used
            record["wui_class_method"] = (
                "Schug et al. Global WUI Zenodo GeoTIFF/VRT, 10 m"
            )
            records.append(record)
            pd.DataFrame(records).to_csv(PARTIAL, index=False)
            print(
                f"{len(records):02d}/{len(zones)} "
                f"{row['city_name']} {row['zone']} -> "
                f"{record['wui_overlap_context']}",
                flush=True,
            )
    finally:
        for source in rasters.values():
            source.close()
    result = pd.DataFrame(records)
    if PARTIAL.exists():
        PARTIAL.unlink()
    return result


def weighted_summary(
    overlap: pd.DataFrame, group_columns: list[str]
) -> pd.DataFrame:
    total_extent = overlap["cumulative_fire_extent"].sum()
    rows = []
    for keys, group in overlap.groupby(group_columns, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        extent = group["cumulative_fire_extent"].sum()
        valid = group["formal_wui_share"].notna()
        row = dict(zip(group_columns, keys))
        row.update(
            {
                "n_city_zones": len(group),
                "cumulative_fire_extent": extent,
                "fire_extent_share": (
                    extent / total_extent if total_extent > 0 else np.nan
                ),
                "mean_formal_wui_area_share": group[
                    "formal_wui_share"
                ].mean(),
                "fire_extent_weighted_formal_wui_area_share": (
                    np.average(
                        group.loc[valid, "formal_wui_share"],
                        weights=group.loc[
                            valid, "cumulative_fire_extent"
                        ],
                    )
                    if valid.any()
                    else np.nan
                ),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        "cumulative_fire_extent", ascending=False
    )


def write_report(
    overlap: pd.DataFrame, context: pd.DataFrame
) -> None:
    shares = context.set_index("wui_overlap_context")[
        "fire_extent_share"
    ].to_dict()
    formal = shares.get("Formal WUI-dominant", 0.0)
    working = shares.get("Non-WUI working-landscape dominant", 0.0)
    mixed = shares.get("Mixed WUI-working context", 0.0)
    urban = shares.get(
        "Urban/non-vegetated non-WUI dominant", 0.0
    )
    lines = [
        "# Formal WUI context of multidimensionally recurrent outer zones",
        "",
        "## Design",
        "",
        f"The 315 recurrent 4.8-50 km city-zones were intersected with the "
        "10 m Global WUI classes from Schug et al. Raster-pixel shares define "
        "the WUI context of each geometric zone. Contribution summaries are "
        "weighted by cumulative observed GFA mapped fire extent rather than "
        "MFAD.",
        "",
        f"Raster results were reused for "
        f"{overlap['wui_source'].eq('reused').sum()} unchanged city-zones and "
        f"recalculated for {overlap['wui_source'].eq('new').sum()} newly "
        "selected city-zones.",
        "",
        "## Results",
        "",
        f"- Formal WUI-dominant zones carried {formal:.1%} of cumulative "
        "mapped fire extent.",
        f"- Non-WUI working-landscape-dominant zones carried {working:.1%}.",
        f"- Mixed WUI-working contexts carried {mixed:.1%}.",
        f"- Urban/non-vegetated non-WUI-dominant zones carried {urban:.1%}.",
        "",
        "## Interpretation boundary",
        "",
        "The geometry is not a substitute for formal WUI. The overlay tests "
        "whether the recurrent signal identified by the city-distance design "
        "is already represented by an independent formal WUI product. Areas "
        "outside formal WUI remain within 50 km of a GHSL urban-centre "
        "boundary and are not areas beyond 50 km.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    base = load_module("wui_base", BASE_SCRIPT)
    units = recurrent_units()
    reused, missing = reuse_old_overlap(units)
    reused["wui_source"] = "reused"
    print(
        f"Reusing {len(reused)} WUI overlays; recalculating {len(missing)}",
        flush=True,
    )
    added = calculate_missing(base, missing)
    added["wui_source"] = "new"
    overlap = pd.concat([reused, added], ignore_index=True)
    if len(overlap) != 315:
        raise ValueError(f"Expected 315 recurrent WUI overlays, got {len(overlap)}")

    context = weighted_summary(overlap, ["wui_overlap_context"])
    pathway = weighted_summary(
        overlap, ["pathway", "wui_overlap_context"]
    )
    distance = weighted_summary(
        overlap, ["zone", "wui_overlap_context"]
    )
    tables = {
        "recurrent_city_zone_wui_overlap.csv": overlap,
        "wui_context_fire_extent_summary.csv": context,
        "wui_pathway_fire_extent_summary.csv": pathway,
        "wui_distance_fire_extent_summary.csv": distance,
    }
    for name, frame in tables.items():
        frame.to_csv(OUT / name, index=False)
        frame.to_csv(SOURCE / name, index=False)
    write_report(overlap, context)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
