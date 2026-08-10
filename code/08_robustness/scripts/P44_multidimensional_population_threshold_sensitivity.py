from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
SCRIPTS = ROOT / "code" / "02_core_identification" / "scripts"
PRIMARY_SCRIPT = SCRIPTS / "P33_multidimensional_fire_activity_validation.py"
EXTRA_MATCHES = (
    ROOT
    / "outputs"
    / "population_threshold_sensitivity"
    / "fire_city_band_matches_pop0p5_to_1m.csv.gz"
)
BASE_500K = (
    ROOT
    / "outputs"
    / "population_threshold_sensitivity"
    / "annual_reference_panel_pop500k.csv.gz"
)
IGNITIONS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_ignitions"
OUT = ROOT / "outputs" / "multidimensional_population_threshold_sensitivity"
SOURCE = (
    PKG
    / "05_source_data"
    / "Multidimensional_population_threshold_sensitivity"
)
REPORT = (
    PKG
    / "01_manuscript_text"
    / "183_multidimensional_population_threshold_sensitivity_v1.md"
)
EXTRA_CACHE = OUT / "extra_city_multidimensional_events.csv.gz"

THRESHOLDS = [500_000, 1_000_000, 2_000_000, 5_000_000]
OUTER_ZONES = ["periurban_4p8_25km", "extended_25_50km"]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_base_500k() -> pd.DataFrame:
    usecols = [
        "year",
        "city_id",
        "city_name",
        "country",
        "zone",
        "zone_area_km2",
        "region",
        "pathway",
        "above_reference",
        "arle",
        "pop_2025",
    ]
    base = pd.read_csv(BASE_500K, usecols=usecols)
    base = base[base["zone"].isin(OUTER_ZONES)].copy()
    if base[["city_id", "year", "zone"]].duplicated().any():
        raise ValueError("Duplicate city-zone-years in 500k base panel")
    return base


def enrich_extra_events(primary) -> pd.DataFrame:
    if EXTRA_CACHE.exists():
        return pd.read_csv(EXTRA_CACHE, parse_dates=["start_date"])
    usecols = [
        "year",
        "year_fire_id",
        "fire_ID",
        "size",
        "duration",
        "speed",
        "landcover",
        "city_id",
        "city_name",
        "country",
        "zone",
    ]
    events = pd.read_csv(EXTRA_MATCHES, usecols=usecols)
    events = events[events["zone"].isin(OUTER_ZONES)].copy()
    events = events.drop_duplicates(
        ["city_id", "zone", "year", "year_fire_id"]
    )
    frames = []
    for year, subset in events.groupby("year", sort=True):
        attributes = pyogrio.read_dataframe(
            IGNITIONS / f"GFA_v20240409_ignitions_{int(year)}.shp",
            columns=["fire_ID", "lat", "lon", "start_date"],
            read_geometry=False,
        )
        attributes = attributes[
            attributes["fire_ID"].isin(subset["fire_ID"].unique())
        ].drop_duplicates(["fire_ID", "lat", "lon", "start_date"])
        if attributes["fire_ID"].duplicated().any():
            raise ValueError(
                f"Conflicting ignition attributes in {int(year)}"
            )
        frames.append(
            subset.merge(
                attributes,
                on="fire_ID",
                how="left",
                validate="many_to_one",
            )
        )
    events = pd.concat(frames, ignore_index=True)
    numeric = ["size", "duration", "speed", "lon", "lat"]
    for column in numeric:
        events[column] = pd.to_numeric(
            events[column], errors="coerce"
        )
    events["start_date"] = pd.to_datetime(
        events["start_date"], errors="coerce"
    )
    if events[numeric + ["start_date"]].isna().any().any():
        raise ValueError("Missing attributes in extra-city fire events")
    events["event_pathway"] = events["landcover"].map(primary.pathway)
    transformer = Transformer.from_crs(
        "EPSG:4326", "ESRI:54009", always_xy=True
    )
    x, y = transformer.transform(
        events["lon"].to_numpy(), events["lat"].to_numpy()
    )
    events["cell_x_5km"] = np.floor(np.asarray(x) / 5000).astype(
        np.int64
    )
    events["cell_y_5km"] = np.floor(np.asarray(y) / 5000).astype(
        np.int64
    )
    events["cell_x_10km"] = np.floor(np.asarray(x) / 10000).astype(
        np.int64
    )
    events["cell_y_10km"] = np.floor(np.asarray(y) / 10000).astype(
        np.int64
    )
    origin = pd.Timestamp("2000-01-01")
    days = (events["start_date"] - origin).dt.days
    events["week_bin_7d"] = (days // 7).astype(int)
    events["week_bin_14d"] = (days // 14).astype(int)
    events.to_csv(EXTRA_CACHE, index=False, compression="gzip")
    return events


def summarize_threshold(
    primary,
    threshold: int,
    base: pd.DataFrame,
    events: pd.DataFrame,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    eligible = set(
        base.loc[base["pop_2025"].ge(threshold), "city_id"].unique()
    )
    threshold_base = base[base["city_id"].isin(eligible)].drop(
        columns="pop_2025"
    )
    threshold_events = events[events["city_id"].isin(eligible)]
    components = primary.aggregate_components(
        threshold_events, threshold_base
    )
    full = primary.add_multidimensional_references(
        components,
        threshold_events,
        range(2002, 2024),
        f"full_{threshold}",
    )
    units = primary.recurrence_units(full, 11)
    early = primary.add_multidimensional_references(
        components,
        threshold_events,
        range(2002, 2013),
        f"early_{threshold}",
    )
    late = primary.add_multidimensional_references(
        components,
        threshold_events,
        range(2013, 2024),
        f"late_{threshold}",
    )
    _, temporal, _ = primary.temporal_validation(early, late)
    recurrent = units[units["recurrent_multi"]]
    pathway = (
        recurrent.groupby("pathway")["cumulative_mfad"].sum()
        / recurrent["cumulative_mfad"].sum()
    )
    summary = {
        "population_threshold_2025": threshold,
        "n_cities": len(eligible),
        "n_outer_units": len(units),
        "n_recurrent_units": len(recurrent),
        "recurrent_outer_unit_share": len(recurrent) / len(units),
        "recurrent_units_mfad_share": (
            recurrent["cumulative_mfad"].sum()
            / units["cumulative_mfad"].sum()
        ),
        "early_late_auc": temporal["auc"].iloc[0],
        "early_late_auc_ci_low": temporal["auc_ci_low"].iloc[0],
        "early_late_auc_ci_high": temporal["auc_ci_high"].iloc[0],
        "cropland_mfad_share": pathway.get(
            "Cropland-managed", 0.0
        ),
        "open_vegetation_mfad_share": pathway.get(
            "Open vegetation", 0.0
        ),
    }
    units["population_threshold_2025"] = threshold
    return summary, units


def write_report(summary: pd.DataFrame) -> None:
    lines = [
        "# Population-threshold sensitivity under multidimensional recurrence",
        "",
        "Each 2025 population threshold was treated as a complete analytical "
        "sample. Extent, cumulative duration and 5 km x 7-day activity "
        "references were rebuilt within that sample before recurrence and "
        "early-late validation were calculated. The test therefore does not "
        "filter the one-million-city result after classification.",
        "",
        "| Threshold | Cities | Recurrent units | Recurrent MFAD share | "
        "Early-late AUC | Cropland MFAD | Open-vegetation MFAD |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.population_threshold_2025/1e6:.1f} million | "
            f"{row.n_cities} | {row.recurrent_outer_unit_share:.1%} | "
            f"{row.recurrent_units_mfad_share:.1%} | "
            f"{row.early_late_auc:.3f} | "
            f"{row.cropland_mfad_share:.1%} | "
            f"{row.open_vegetation_mfad_share:.1%} |"
        )
    lines.extend(
        [
            "",
            "The sensitivity addresses dependence on the city-size inclusion "
            "rule. GHSL-UCDB R2024A supplies the 2025 population field used "
            "here, so the analysis does not reconstruct historical population "
            "threshold crossings.",
        ]
    )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    primary = load_module("primary_metric", PRIMARY_SCRIPT)
    base = load_base_500k()
    primary_events = primary.load_events()
    extra_events = enrich_extra_events(primary)
    events = pd.concat(
        [primary_events, extra_events], ignore_index=True
    )
    events = events.drop_duplicates(
        ["city_id", "zone", "year", "year_fire_id"]
    )
    summary_rows = []
    unit_frames = []
    for threshold in THRESHOLDS:
        summary, units = summarize_threshold(
            primary, threshold, base, events
        )
        summary_rows.append(summary)
        unit_frames.append(units)
        print(
            f"Completed {threshold:,}: {summary['n_cities']} cities, "
            f"{summary['n_recurrent_units']} recurrent units",
            flush=True,
        )
    summary = pd.DataFrame(summary_rows)
    units = pd.concat(unit_frames, ignore_index=True)
    summary.to_csv(OUT / "population_threshold_summary.csv", index=False)
    units.to_csv(
        OUT / "population_threshold_recurrence_units.csv.gz",
        index=False,
        compression="gzip",
    )
    summary.to_csv(
        SOURCE / "population_threshold_summary.csv", index=False
    )
    write_report(summary)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
