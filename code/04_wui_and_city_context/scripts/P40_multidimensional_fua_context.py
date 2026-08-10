from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
SCRIPTS = Path(__file__).resolve().parent
BASE_SCRIPT = SCRIPTS / "FigS16_fua_city_connection_sensitivity.py"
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
CITY_COORDS = (
    PKG
    / "05_source_data"
    / "Fig2_v18_spatial_wui_boundary"
    / "fig2_city_spatial_results.csv"
)
INPUT = ROOT / "outputs" / "multidimensional_fua_context_pop1m" / "recurrent_units.csv"
OUT = ROOT / "outputs" / "multidimensional_fua_context_pop1m"
SOURCE = PKG / "05_source_data" / "Multidimensional_fua_context"
REPORT = (
    PKG
    / "01_manuscript_text"
    / "179_multidimensional_fua_context_results_v1.md"
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def prepare_input() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv(UNITS).query("recurrent_multi").copy()
    extent = (
        pd.read_csv(COMPONENTS)
        .groupby(["city_id", "zone"], as_index=False)
        .agg(cumulative_fire_extent=("fire_size", "sum"))
    )
    coordinates = pd.read_csv(CITY_COORDS)[
        ["city_id", "lon", "lat"]
    ].drop_duplicates("city_id")
    data = (
        units.merge(
            extent,
            on=["city_id", "zone"],
            validate="one_to_one",
        )
        .merge(
            coordinates,
            on="city_id",
            how="left",
            validate="many_to_one",
        )
    )
    data["total_reference_level_excess_index"] = data[
        "cumulative_fire_extent"
    ]
    data["dominant_landcover"] = np.select(
        [
            data["pathway"].eq("Cropland-managed"),
            data["pathway"].eq("Forest"),
        ],
        ["Croplands", "Forest"],
        default="Savannas",
    )
    data.to_csv(INPUT, index=False)
    return data


def threshold_summary(frame: pd.DataFrame) -> pd.DataFrame:
    total = frame["cumulative_fire_extent"].sum()
    matched = frame[frame["fua_overlap_share"].notna()]
    rows = []
    for threshold in [0.25, 0.50, 0.75]:
        groups = [
            (
                "FUA-connected",
                matched[matched["fua_overlap_share"].ge(threshold)],
            ),
            (
                "FUA-external",
                matched[matched["fua_overlap_share"].lt(threshold)],
            ),
            (
                "FUA-unmatched",
                frame[frame["fua_overlap_share"].isna()],
            ),
        ]
        for label, subset in groups:
            extent = subset["cumulative_fire_extent"].sum()
            rows.append(
                {
                    "threshold": threshold,
                    "classification": label,
                    "n_city_zones": len(subset),
                    "cumulative_fire_extent": extent,
                    "share_of_all_fire_extent": extent / total,
                }
            )
    return pd.DataFrame(rows)


def write_report(
    data: pd.DataFrame,
    frame: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    at50 = summary[summary["threshold"].eq(0.50)].set_index(
        "classification"
    )
    lines = [
        "# Functional urban area context under multidimensional recurrence",
        "",
        "## Design",
        "",
        f"Each of the {len(data)} recurrent 4.8-25 km or 25-50 km city-zones "
        "was intersected with the focal city's GHSL Functional Urban Area "
        "(FUA). The overlap share is a geometric context diagnostic and does "
        "not allocate individual fires or model smoke transport. Thresholds "
        "of 25%, 50% and 75% own-FUA overlap were prespecified.",
        "",
        "All contribution summaries are weighted by cumulative observed GFA "
        "mapped fire extent, not MFAD.",
        "",
        "## Results",
        "",
        f"- At the 50% threshold, FUA-connected zones carried "
        f"{at50.loc['FUA-connected', 'share_of_all_fire_extent']:.1%} of "
        "mapped fire extent.",
        f"- FUA-external zones carried "
        f"{at50.loc['FUA-external', 'share_of_all_fire_extent']:.1%}.",
        f"- FUA-unmatched zones carried "
        f"{at50.loc['FUA-unmatched', 'share_of_all_fire_extent']:.1%}.",
        f"- Median own-FUA area overlap was "
        f"{frame['fua_overlap_share'].median():.1%}.",
        "",
        "## Interpretation boundary",
        "",
        "The result separates recurrent systems embedded in a functional "
        "city-region from those crossing its boundary. FUA-external does not "
        "mean beyond 50 km; it means outside the focal city's FUA but still "
        "inside the study's 4.8-50 km domain.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    data = prepare_input()
    base = load_module("fua_base", BASE_SCRIPT)
    base.ZONES = INPUT
    base.ANNUAL_PANEL = COMPONENTS
    base.ZONE_ORDER = ["periurban_4p8_25km", "extended_25_50km"]
    frame = base.load_and_overlay()
    if "pathway_x" in frame:
        frame["pathway"] = frame["pathway_x"]
    summary = threshold_summary(frame)
    zone = (
        frame.groupby("zone", as_index=False)
        .agg(
            n_city_zones=("city_id", "size"),
            median_fua_overlap=("fua_overlap_share", "median"),
            cumulative_fire_extent=("cumulative_fire_extent", "sum"),
        )
    )
    zone["fire_extent_share"] = (
        zone["cumulative_fire_extent"]
        / zone["cumulative_fire_extent"].sum()
    )
    tables = {
        "recurrent_city_zone_fua_overlap.csv": frame.drop(
            columns="geometry"
        ),
        "fua_threshold_fire_extent_summary.csv": summary,
        "fua_zone_fire_extent_summary.csv": zone,
    }
    for name, table in tables.items():
        table.to_csv(OUT / name, index=False)
        table.to_csv(SOURCE / name, index=False)
    write_report(data, frame, summary)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
