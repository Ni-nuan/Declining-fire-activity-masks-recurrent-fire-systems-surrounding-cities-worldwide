from __future__ import annotations

import importlib.util
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely


ROOT = Path(__file__).resolve().parents[3]
PRIMARY_SCRIPT = (
    ROOT
    / "code"
    / "02_core_identification"
    / "scripts"
    / "P33_multidimensional_fire_activity_validation.py"
)
CITY_SCRIPT = ROOT / "scripts" / "main_distance_gradient_analysis.py"
PERIMETERS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_perimeters"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "05_analysis_results"
    / "04_area_attribution"
)
SOURCE = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "PNAS_identification_robustness"
    / "04_area_attribution"
)

OUTER_ZONES = ["periurban_4p8_25km", "extended_25_50km"]
ZONE_LIMITS = {
    "periurban_4p8_25km": (4_800, 25_000),
    "extended_25_50km": (25_000, 50_000),
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def city_zone_geometry(city_module) -> gpd.GeoDataFrame:
    cities = city_module.load_cities(min_pop=1_000_000, top_n=None)
    cities = cities.to_crs("ESRI:54009")
    records = []
    for row in cities.itertuples():
        core = shapely.make_valid(row.geometry)
        for zone, (inner_m, outer_m) in ZONE_LIMITS.items():
            geometry = shapely.difference(
                shapely.buffer(core, outer_m),
                shapely.buffer(core, inner_m),
            )
            records.append(
                {
                    "city_id": int(row.city_id),
                    "zone": zone,
                    "geometry": shapely.make_valid(geometry),
                }
            )
    zones = gpd.GeoDataFrame(records, crs="ESRI:54009")
    if len(zones) != 1_048:
        raise ValueError(f"Unexpected city-zone count: {len(zones)}")
    return zones


def zone_area_contracts(zones: gpd.GeoDataFrame) -> pd.DataFrame:
    cache = OUT / "city_zone_geometric_and_land_areas.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    land = gpd.read_file(LAND).to_crs("ESRI:54009")
    land_union = shapely.union_all(shapely.make_valid(land.geometry.to_numpy()))
    geometric_area = shapely.area(zones.geometry.to_numpy()) / 1_000_000
    land_geometry = shapely.intersection(zones.geometry.to_numpy(), land_union)
    land_area = shapely.area(land_geometry) / 1_000_000
    result = zones[["city_id", "zone"]].copy()
    result["geometric_area_km2"] = geometric_area
    result["land_area_km2"] = land_area
    result["land_fraction"] = result["land_area_km2"] / result["geometric_area_km2"]
    if (result["land_area_km2"] <= 0).any():
        raise ValueError("At least one city-zone has zero land-supported area")
    result.to_parquet(cache, index=False)
    return result


def perimeter_intersections(
    events: pd.DataFrame,
    zones: gpd.GeoDataFrame,
) -> pd.DataFrame:
    cache = OUT / "event_zone_perimeter_intersections.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    zone_lookup = {
        (int(row.city_id), row.zone): row.geometry
        for row in zones.itertuples()
    }
    frames = []
    for year, links in events.groupby("year", sort=True):
        needed = set(links["fire_ID"].astype(int))
        perimeters = pyogrio.read_dataframe(
            PERIMETERS / f"GFA_v20240409_perimeters_{int(year)}.shp",
            columns=["fire_ID"],
        )
        perimeters = perimeters[perimeters["fire_ID"].isin(needed)][
            ["fire_ID", "geometry"]
        ].copy()
        perimeters["geometry"] = shapely.make_valid(
            perimeters.geometry.to_numpy()
        )
        perimeters = perimeters.to_crs("ESRI:54009")
        if perimeters["fire_ID"].duplicated().any():
            perimeters = (
                perimeters.groupby("fire_ID", as_index=False)
                .agg(geometry=("geometry", shapely.union_all))
            )
            perimeters = gpd.GeoDataFrame(
                perimeters, geometry="geometry", crs="ESRI:54009"
            )
        data = links[
            ["year", "fire_ID", "city_id", "zone", "size"]
        ].merge(
            perimeters,
            on="fire_ID",
            how="left",
            validate="many_to_one",
        )
        if data["geometry"].isna().any():
            missing = int(data["geometry"].isna().sum())
            raise ValueError(f"{year}: {missing} linked fires lack perimeters")
        zone_geometry = np.asarray(
            [
                zone_lookup[(int(city_id), zone)]
                for city_id, zone in zip(data["city_id"], data["zone"])
            ],
            dtype=object,
        )
        perimeter_geometry = data["geometry"].to_numpy()
        perimeter_area = shapely.area(perimeter_geometry)
        intersection = shapely.intersection(perimeter_geometry, zone_geometry)
        intersection_area = shapely.area(intersection)
        fraction = np.divide(
            intersection_area,
            perimeter_area,
            out=np.zeros(len(data), dtype=float),
            where=perimeter_area > 0,
        )
        fraction = np.clip(fraction, 0, 1)
        data["perimeter_area_km2"] = perimeter_area / 1_000_000
        data["intersection_area_km2"] = intersection_area / 1_000_000
        data["intersection_fraction"] = fraction
        data["intersection_attributed_size"] = (
            data["size"].to_numpy(float) * fraction
        )
        frames.append(
            data[
                [
                    "year",
                    "fire_ID",
                    "city_id",
                    "zone",
                    "size",
                    "perimeter_area_km2",
                    "intersection_area_km2",
                    "intersection_fraction",
                    "intersection_attributed_size",
                ]
            ]
        )
        print(
            f"{int(year)}: {len(data):,} event-zone links, "
            f"area retained {data['intersection_attributed_size'].sum() / data['size'].sum():.1%}",
            flush=True,
        )
    result = pd.concat(frames, ignore_index=True)
    result.to_parquet(cache, index=False)
    return result


def jaccard(left: pd.DataFrame, right: pd.DataFrame) -> float:
    left_set = set(
        map(
            tuple,
            left.loc[left["recurrent_multi"], ["city_id", "zone"]].to_numpy(),
        )
    )
    right_set = set(
        map(
            tuple,
            right.loc[right["recurrent_multi"], ["city_id", "zone"]].to_numpy(),
        )
    )
    return len(left_set & right_set) / len(left_set | right_set)


def evaluate_contract(
    primary,
    events: pd.DataFrame,
    base: pd.DataFrame,
    contract: str,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    components = primary.aggregate_components(events, base)
    full = primary.add_multidimensional_references(
        components, events, range(2002, 2024), f"{contract}_full"
    )
    units = primary.recurrence_units(full, 11)
    early = primary.add_multidimensional_references(
        components, events, range(2002, 2013), f"{contract}_early"
    )
    late = primary.add_multidimensional_references(
        components, events, range(2013, 2024), f"{contract}_late"
    )
    _, temporal, leave_region = primary.temporal_validation(early, late)
    recurrent = units["recurrent_multi"]
    pathway_share = (
        units.loc[recurrent]
        .groupby("pathway")["cumulative_mfad"]
        .sum()
        / units.loc[recurrent, "cumulative_mfad"].sum()
    )
    _, null_summary = primary.matched_null(full, units)
    result = {
        "contract": contract,
        "recurrent_units": int(recurrent.sum()),
        "recurrent_prevalence": float(recurrent.mean()),
        "recurrent_mfad_share": float(
            units.loc[recurrent, "cumulative_mfad"].sum()
            / units["cumulative_mfad"].sum()
        ),
        "early_late_auc": float(temporal["auc"].iloc[0]),
        "auc_ci_low": float(temporal["auc_ci_low"].iloc[0]),
        "auc_ci_high": float(temporal["auc_ci_high"].iloc[0]),
        "late_occurrence_rate_ratio": float(
            temporal["late_occurrence_rate_ratio"].iloc[0]
        ),
        "leave_region_out_auc_min": float(leave_region["auc"].min()),
        "matched_null_p_units": float(null_summary["p_units_upper"].iloc[0]),
        "matched_null_p_share": float(null_summary["p_share_upper"].iloc[0]),
        "cropland_mfad_share": float(
            pathway_share.get("Cropland-managed", 0)
        ),
        "open_vegetation_mfad_share": float(
            pathway_share.get("Open vegetation", 0)
        ),
    }
    units["contract"] = contract
    return result, units


def write_report(
    summary: pd.DataFrame,
    area_audit: pd.DataFrame,
    event_audit: pd.DataFrame,
) -> None:
    primary_row = summary.loc[
        summary["contract"].eq("ignition_full_geometric")
    ].iloc[0]
    combined = summary.loc[
        summary["contract"].eq("perimeter_intersection_land")
    ].iloc[0]
    lines = [
        "# Fire-area attribution and denominator audit",
        "",
        "This audit separates two estimand choices. The numerator sensitivity "
        "allocates each GFA event's final mapped area to the part of its "
        "perimeter that actually intersects the ignition-assigned city zone. "
        "The denominator sensitivity replaces the complete geometric buffer "
        "area with the Natural Earth land-supported area inside that buffer. "
        "Duration and 5 km x 7-day activity dimensions are unchanged.",
        "",
        "## Event and denominator diagnostics",
        "",
        f"- Event-zone links: {len(event_audit):,}.",
        f"- Fire area retained after perimeter-zone intersection: "
        f"{event_audit['intersection_attributed_size'].sum() / event_audit['size'].sum():.1%}.",
        f"- Links with less than 95% of the mapped perimeter inside the "
        f"ignition zone: {(event_audit['intersection_fraction'] < 0.95).mean():.1%}.",
        f"- Median city-zone land fraction: {area_audit['land_fraction'].median():.1%}; "
        f"5th percentile: {area_audit['land_fraction'].quantile(0.05):.1%}.",
        "",
        "## Classification results",
        "",
        "| Contract | Recurrent units | MFAD share | Early-late AUC | "
        "Later rate ratio | Jaccard vs primary | Cropland MFAD | "
        "Open-vegetation MFAD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.contract} | {row.recurrent_units} | "
            f"{row.recurrent_mfad_share:.1%} | {row.early_late_auc:.3f} | "
            f"{row.late_occurrence_rate_ratio:.2f} | "
            f"{row.membership_jaccard_vs_primary:.3f} | "
            f"{row.cropland_mfad_share:.1%} | "
            f"{row.open_vegetation_mfad_share:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            f"The primary contract identifies {int(primary_row.recurrent_units)} "
            f"recurrent units. The most conservative combined contract identifies "
            f"{int(combined.recurrent_units)} units with a membership Jaccard of "
            f"{combined.membership_jaccard_vs_primary:.3f} and an early-late AUC "
            f"of {combined.early_late_auc:.3f}. The study should call the primary "
            "extent dimension an ignition-attributed final mapped fire area unless "
            "the perimeter-intersection contract is promoted. It should not state "
            "that the original denominator was land-clipped.",
        ]
    )
    (OUT / "A5_fire_area_attribution_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    primary = load_module("primary_metric", PRIMARY_SCRIPT)
    city_module = load_module("city_geometry", CITY_SCRIPT)
    events = primary.load_events()
    events["fire_ID"] = events["year_fire_id"].str.split("_").str[-1].astype(int)
    base = primary.load_base()
    zones = city_zone_geometry(city_module)
    area_audit = zone_area_contracts(zones)
    intersections = perimeter_intersections(events, zones)
    event_keys = ["year", "fire_ID", "city_id", "zone"]
    if intersections.duplicated(event_keys).any():
        raise ValueError("Duplicate event-zone intersections")
    events = events.merge(
        intersections[event_keys + ["intersection_attributed_size"]],
        on=event_keys,
        how="left",
        validate="one_to_one",
    )
    if events["intersection_attributed_size"].isna().any():
        raise ValueError("Missing perimeter-zone attributed areas")

    land_base = base.drop(columns="zone_area_km2").merge(
        area_audit[["city_id", "zone", "land_area_km2"]].rename(
            columns={"land_area_km2": "zone_area_km2"}
        ),
        on=["city_id", "zone"],
        how="left",
        validate="many_to_one",
    )
    clipped_events = events.copy()
    clipped_events["size"] = clipped_events["intersection_attributed_size"]

    contracts = [
        ("ignition_full_geometric", events, base),
        ("perimeter_intersection_geometric", clipped_events, base),
        ("ignition_full_land", events, land_base),
        ("perimeter_intersection_land", clipped_events, land_base),
    ]
    rows = []
    unit_frames = []
    for name, contract_events, contract_base in contracts:
        result, units = evaluate_contract(
            primary, contract_events, contract_base, name
        )
        rows.append(result)
        unit_frames.append(units)
        print(
            f"{name}: {result['recurrent_units']} recurrent, "
            f"AUC {result['early_late_auc']:.3f}",
            flush=True,
        )
    summary = pd.DataFrame(rows)
    units = pd.concat(unit_frames, ignore_index=True)
    primary_units = units[units["contract"].eq("ignition_full_geometric")]
    summary["membership_jaccard_vs_primary"] = [
        jaccard(
            primary_units,
            units[units["contract"].eq(contract)],
        )
        for contract in summary["contract"]
    ]
    summary.to_csv(OUT / "area_attribution_contract_summary.csv", index=False)
    units.to_csv(
        OUT / "area_attribution_recurrence_units.csv.gz",
        index=False,
        compression="gzip",
    )
    area_audit.to_csv(OUT / "city_zone_area_audit.csv", index=False)
    event_summary = pd.DataFrame(
        [
            {
                "event_zone_links": len(intersections),
                "original_ignition_attributed_area": intersections["size"].sum(),
                "perimeter_intersection_attributed_area": intersections[
                    "intersection_attributed_size"
                ].sum(),
                "area_retained_share": intersections[
                    "intersection_attributed_size"
                ].sum()
                / intersections["size"].sum(),
                "links_below_95pct_intersection": float(
                    intersections["intersection_fraction"].lt(0.95).mean()
                ),
                "median_intersection_fraction": float(
                    intersections["intersection_fraction"].median()
                ),
            }
        ]
    )
    event_summary.to_csv(OUT / "event_area_audit_summary.csv", index=False)

    for name in [
        "area_attribution_contract_summary.csv",
        "city_zone_area_audit.csv",
        "event_area_audit_summary.csv",
    ]:
        pd.read_csv(OUT / name).to_csv(SOURCE / name, index=False)
    write_report(summary, area_audit, intersections)
    print((OUT / "A5_fire_area_attribution_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
