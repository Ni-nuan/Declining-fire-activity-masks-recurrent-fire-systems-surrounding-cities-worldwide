from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[3]
PRIMARY_SCRIPT = (
    ROOT
    / "code"
    / "02_core_identification"
    / "scripts"
    / "P33_multidimensional_fire_activity_validation.py"
)
DISTANCE_LINKS = (
    ROOT
    / "outputs"
    / "robustness_unique_assignment_pop1m_annual"
    / "fire_city_band_matches_pop1m.csv.gz"
)
EVENT_ATTRIBUTES = (
    ROOT
    / "outputs"
    / "terrain_slope_fire_pop1m"
    / "fire_city_band_slope_matches.csv.gz"
)
IGNITIONS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_ignitions"
PRIMARY_RESULTS = ROOT / "outputs" / "multidimensional_fire_activity_validation_pop1m"
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "05_analysis_results"
    / "01_unique_assignment"
)
SOURCE = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "PNAS_identification_robustness"
    / "01_unique_assignment"
)

OUTER_ZONES = {"periurban_4p8_25km", "extended_25_50km"}


def load_primary_module():
    spec = importlib.util.spec_from_file_location("p33_primary", PRIMARY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def uniquely_assigned_events(primary) -> tuple[pd.DataFrame, pd.DataFrame]:
    link_columns = [
        "year",
        "year_fire_id",
        "fire_ID",
        "city_id",
        "city_name",
        "country",
        "band",
        "zone",
        "distance_to_core_m",
    ]
    links = pd.read_csv(DISTANCE_LINKS, usecols=link_columns)
    link_audit = (
        links.groupby("year_fire_id", as_index=False)
        .agg(
            linked_cities=("city_id", "nunique"),
            linked_rows=("city_id", "size"),
        )
    )
    nearest = (
        links.sort_values(
            ["year_fire_id", "distance_to_core_m", "city_id"],
            ascending=[True, True, True],
        )
        .drop_duplicates("year_fire_id")
        .copy()
    )
    nearest = nearest[nearest["zone"].isin(OUTER_ZONES)].copy()

    attribute_columns = [
        "year",
        "year_fire_id",
        "size",
        "duration",
        "speed",
        "start_date",
        "landcover",
        "city_id",
        "band",
        "lon",
        "lat",
    ]
    attributes = pd.read_csv(EVENT_ATTRIBUTES, usecols=attribute_columns)
    attributes = attributes.drop_duplicates(
        ["year_fire_id", "city_id", "band"]
    )
    events = nearest.merge(
        attributes,
        on=["year", "year_fire_id", "city_id", "band"],
        how="left",
        validate="one_to_one",
    )
    required = ["size", "duration", "speed", "start_date", "landcover", "lon", "lat"]
    missing_rows = events[required].isna().any(axis=1)
    for year, subset in events[missing_rows].groupby("year", sort=True):
        raw = pyogrio.read_dataframe(
            IGNITIONS / f"GFA_v20240409_ignitions_{int(year)}.shp",
            columns=[
                "fire_ID",
                "size",
                "duration",
                "speed",
                "start_date",
                "landcover",
                "lon",
                "lat",
            ],
            read_geometry=False,
        )
        raw = raw[raw["fire_ID"].isin(subset["fire_ID"])].drop_duplicates(
            "fire_ID"
        )
        lookup = raw.set_index("fire_ID")
        for column in required:
            events.loc[subset.index, column] = events.loc[
                subset.index, "fire_ID"
            ].map(lookup[column])
    if events[required].isna().any().any():
        missing = events[required].isna().sum()
        raise ValueError(f"Missing unique-assignment event attributes:\n{missing}")
    if events["year_fire_id"].duplicated().any():
        raise ValueError("A fire remained assigned to more than one city")

    for column in ["size", "duration", "speed", "lon", "lat"]:
        events[column] = pd.to_numeric(events[column], errors="raise")
    events["start_date"] = pd.to_datetime(events["start_date"], errors="raise")
    events["event_pathway"] = events["landcover"].map(primary.pathway)

    transformer = Transformer.from_crs(
        "EPSG:4326", "ESRI:54009", always_xy=True
    )
    x, y = transformer.transform(
        events["lon"].to_numpy(), events["lat"].to_numpy()
    )
    events["cell_x_5km"] = np.floor(np.asarray(x) / 5000).astype(np.int64)
    events["cell_y_5km"] = np.floor(np.asarray(y) / 5000).astype(np.int64)
    events["cell_x_10km"] = np.floor(np.asarray(x) / 10000).astype(np.int64)
    events["cell_y_10km"] = np.floor(np.asarray(y) / 10000).astype(np.int64)
    origin = pd.Timestamp("2000-01-01")
    elapsed_days = (events["start_date"] - origin).dt.days
    events["week_bin_7d"] = (elapsed_days // 7).astype(int)
    events["week_bin_14d"] = (elapsed_days // 14).astype(int)
    return events, link_audit


def recurrent_membership_jaccard(
    primary_units: pd.DataFrame, unique_units: pd.DataFrame
) -> tuple[float, int, int, int]:
    primary_set = set(
        map(
            tuple,
            primary_units.loc[
                primary_units["recurrent_multi"], ["city_id", "zone"]
            ].to_numpy(),
        )
    )
    unique_set = set(
        map(
            tuple,
            unique_units.loc[
                unique_units["recurrent_multi"], ["city_id", "zone"]
            ].to_numpy(),
        )
    )
    intersection = len(primary_set & unique_set)
    union = len(primary_set | unique_set)
    return intersection / union, intersection, len(primary_set), len(unique_set)


def pathway_summary(units: pd.DataFrame) -> pd.DataFrame:
    result = (
        units[units["recurrent_multi"]]
        .groupby("pathway", as_index=False)
        .agg(
            recurrent_units=("city_id", "size"),
            cumulative_mfad=("cumulative_mfad", "sum"),
        )
    )
    result["mfad_share"] = (
        result["cumulative_mfad"] / result["cumulative_mfad"].sum()
    )
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    primary = load_primary_module()
    events, link_audit = uniquely_assigned_events(primary)
    base = primary.load_base()
    components = primary.aggregate_components(events, base)

    full = primary.add_multidimensional_references(
        components, events, list(range(2002, 2024)), "2002-2023"
    )
    early11 = primary.add_multidimensional_references(
        components, events, list(range(2002, 2013)), "2002-2012"
    )
    late11 = primary.add_multidimensional_references(
        components, events, list(range(2013, 2024)), "2013-2023"
    )
    early10 = primary.add_multidimensional_references(
        components, events, list(range(2002, 2012)), "2002-2011"
    )

    full_units = primary.recurrence_units(full, 11)
    early11_units = primary.recurrence_units(early11, 6)
    early10_units = primary.recurrence_units(early10, 5)
    null, null_summary = primary.matched_null(full, full_units)
    temporal_units, temporal_summary, temporal_regions = (
        primary.temporal_validation(early11, late11)
    )
    viirs, viirs_regions, _ = primary.viirs_validation(early10_units)
    gfed, gfed_regions, _ = primary.gfed_validation(early11_units, base)

    primary_units = pd.read_csv(
        PRIMARY_RESULTS / "multidimensional_full_recurrence_units.csv"
    )
    jaccard, intersection, primary_n, unique_n = recurrent_membership_jaccard(
        primary_units, full_units
    )
    pathways = pathway_summary(full_units)
    reference_scopes = (
        full[
            [
                "extent_reference_scope",
                "persistence_reference_scope",
                "activity_reference_scope",
            ]
        ]
        .melt(var_name="attribute", value_name="reference_scope")
        .groupby(["attribute", "reference_scope"], as_index=False)
        .size()
    )
    reference_scopes["share"] = reference_scopes["size"] / len(full)

    audit = pd.DataFrame(
        [
            {
                "all_fire_city_links": int(link_audit["linked_rows"].sum()),
                "unique_fires_with_any_0_50km_link": int(len(link_audit)),
                "fires_linked_to_multiple_cities": int(
                    (link_audit["linked_cities"] > 1).sum()
                ),
                "uniquely_assigned_outer_fires": int(len(events)),
                "primary_recurrent_units": primary_n,
                "unique_assignment_recurrent_units": unique_n,
                "recurrent_membership_intersection": intersection,
                "recurrent_membership_jaccard": jaccard,
            }
        ]
    )

    outputs = {
        "unique_assignment_audit.csv": audit,
        "unique_assignment_component_panel.csv.gz": components,
        "unique_assignment_full_annual_panel.csv.gz": full,
        "unique_assignment_recurrence_units.csv": full_units,
        "unique_assignment_matched_null_summary.csv": null_summary,
        "unique_assignment_temporal_summary.csv": temporal_summary,
        "unique_assignment_temporal_leave_region_out.csv": temporal_regions,
        "unique_assignment_viirs_summary.csv": viirs,
        "unique_assignment_viirs_leave_region_out.csv": viirs_regions,
        "unique_assignment_gfed_summary.csv": gfed,
        "unique_assignment_gfed_leave_region_out.csv": gfed_regions,
        "unique_assignment_pathway_summary.csv": pathways,
        "unique_assignment_reference_scope_audit.csv": reference_scopes,
    }
    for filename, frame in outputs.items():
        destination = OUT / filename
        if filename.endswith(".gz"):
            frame.to_csv(destination, index=False, compression="gzip")
        else:
            frame.to_csv(destination, index=False)
            frame.to_csv(SOURCE / filename, index=False)

    n = null_summary.iloc[0]
    t = temporal_summary.iloc[0]
    v = viirs.iloc[0]
    g = gfed.iloc[0]
    cropland = pathways.loc[pathways["pathway"].eq("Cropland-managed")].iloc[0]
    open_vegetation = pathways.loc[
        pathways["pathway"].eq("Open vegetation")
    ].iloc[0]
    report = f"""# PNAS robustness 1: nearest-city unique assignment

## Purpose

The primary city-indexed estimand retains an event for every intersecting eligible city. This audit assigns every fire within 50 km to the nearest eligible urban-centre boundary before retaining the 4.8-50 km source domain. It therefore tests whether overlapping city buffers create the multidimensional recurrence result.

## Data closure

- Fire-city links before assignment: {int(link_audit['linked_rows'].sum()):,}.
- Unique fires with at least one 0-50 km city link: {len(link_audit):,}.
- Fires linked to more than one city before assignment: {int((link_audit['linked_cities'] > 1).sum()):,}.
- Fires uniquely assigned to the 4.8-50 km domain: {len(events):,}.

## Results

- Recurrent units: {unique_n} under unique assignment, compared with {primary_n} in the city-indexed primary analysis.
- Recurrent membership Jaccard: {jaccard:.3f} ({intersection} shared units).
- Recurrent cumulative MFAD share: {n.observed_recurrent_mfad_share:.1%}; matched-null upper-tail P={n.p_share_upper:.4f}.
- Early-later AUC: {t.auc:.3f} (95% CI {t.auc_ci_low:.3f}-{t.auc_ci_high:.3f}).
- Later VIIRS primary density ratio: {v.density_ratio:.3f} (95% CI {v.ci_low:.3f}-{v.ci_high:.3f}).
- Later GFED carbon-density ratio: {g.carbon_density_ratio:.3f} (95% CI {g.ci_low:.3f}-{g.ci_high:.3f}).
- Cropland MFAD share: {cropland.mfad_share:.1%}; open-vegetation MFAD share: {open_vegetation.mfad_share:.1%}.

## Interpretation boundary

This analysis removes duplicate GFA discovery links across neighbouring city buffers. The VIIRS and GFED outcomes retain their existing spatial contracts, so the audit isolates duplication in discovery rather than redefining every external product.
"""
    (OUT / "unique_assignment_results.md").write_text(report, encoding="utf-8")
    (SOURCE / "unique_assignment_results.md").write_text(report, encoding="utf-8")

    if audit["recurrent_membership_jaccard"].iloc[0] < 0.70:
        raise RuntimeError("Unique-assignment membership Jaccard fell below 0.70")
    if float(t["auc"]) <= 0.75:
        raise RuntimeError("Unique-assignment temporal AUC fell below 0.75")
    if float(v["ci_low"]) <= 1:
        raise RuntimeError("Unique-assignment VIIRS interval crossed one")

    print(report)


if __name__ == "__main__":
    main()
