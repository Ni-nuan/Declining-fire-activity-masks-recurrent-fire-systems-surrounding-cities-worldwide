from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
SCRIPTS = Path(__file__).resolve().parent
BASE_SCRIPT = SCRIPTS / "FigS24_outer_coordination_demand.py"

UNITS = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_recurrence_units.csv"
)
MATCHES = (
    ROOT
    / "outputs"
    / "robustness_unique_assignment_pop1m_annual"
    / "fire_city_band_matches_pop1m.csv.gz"
)
OUT = ROOT / "outputs" / "multidimensional_administrative_coordination_pop1m"
SOURCE = (
    PKG
    / "05_source_data"
    / "Multidimensional_administrative_coordination"
)
REPORT = (
    PKG
    / "01_manuscript_text"
    / "176_multidimensional_administrative_coordination_results_v1.md"
)
CACHE = OUT / "multidimensional_recurrent_fire_administrative_assignment.csv.gz"

COUNTRY_COVERAGE_TARGET = 0.90
COUNTRY_TO_ISO = {
    "Angola": "AGO",
    "Australia": "AUS",
    "Bolivia": "BOL",
    "Brazil": "BRA",
    "Central African Republic": "CAF",
    "China": "CHN",
    "Democratic Republic of the Congo": "COD",
    "Egypt": "EGY",
    "Guatemala": "GTM",
    "Honduras": "HND",
    "India": "IND",
    "Indonesia": "IDN",
    "Iran": "IRN",
    "Iraq": "IRQ",
    "Kazakhstan": "KAZ",
    "Mali": "MLI",
    "Mexico": "MEX",
    "Mozambique": "MOZ",
    "Myanmar": "MMR",
    "Nicaragua": "NIC",
    "Nigeria": "NGA",
    "Pakistan": "PAK",
    "Paraguay": "PRY",
    "Philippines": "PHL",
    "Romania": "ROU",
    "Russia": "RUS",
    "South Africa": "ZAF",
    "Thailand": "THA",
    "Ukraine": "UKR",
    "United States": "USA",
    "Venezuela": "VEN",
    "Vietnam": "VNM",
    "Zambia": "ZMB",
    "Zimbabwe": "ZWE",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)


def select_country_sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    units = pd.read_csv(UNITS)
    recurrent = units[units["recurrent_multi"]].copy()
    recurrent.loc[
        recurrent["country"].astype(str).str.endswith("xico"), "country"
    ] = "Mexico"
    country = (
        recurrent.groupby("country", as_index=False)
        .agg(
            cumulative_mfad=("cumulative_mfad", "sum"),
            recurrent_units=("city_id", "size"),
        )
        .sort_values("cumulative_mfad", ascending=False)
    )
    country["cumulative_mfad_share"] = (
        country["cumulative_mfad"].cumsum() / country["cumulative_mfad"].sum()
    )
    include = (
        country["cumulative_mfad_share"].shift(fill_value=0)
        < COUNTRY_COVERAGE_TARGET
    )
    selected = country.loc[include].copy()
    missing = sorted(set(selected["country"]) - set(COUNTRY_TO_ISO))
    if missing:
        raise ValueError(f"Missing ISO mappings: {missing}")
    recurrent = recurrent[recurrent["country"].isin(selected["country"])].copy()
    return recurrent, selected


def load_events(recurrent: pd.DataFrame) -> pd.DataFrame:
    keys = recurrent[
        ["city_id", "city_name", "country", "zone", "pathway"]
    ].drop_duplicates(["city_id", "zone"])
    usecols = [
        "year",
        "fire_ID",
        "city_id",
        "band",
        "size",
        "landcover",
        "distance_to_core_m",
    ]
    events = pd.read_csv(MATCHES, usecols=usecols)
    events["zone"] = events["band"].map(
        {
            "periurban_4p8_10km": "periurban_4p8_25km",
            "periurban_10_25km": "periurban_4p8_25km",
            "extended_25_50km": "extended_25_50km",
        }
    )
    events = events.merge(
        keys,
        on=["city_id", "zone"],
        how="inner",
        validate="many_to_one",
    )
    events = events.drop_duplicates(["year", "fire_ID", "city_id", "zone"])
    if events["size"].isna().any() or (events["size"] < 0).any():
        raise ValueError("Invalid GFA fire extent in selected event links")
    events["event_extent"] = events["size"].astype(float)
    return events


def build_assignment(base, events: pd.DataFrame) -> pd.DataFrame:
    assigned = []
    for country, frame in events.groupby("country", sort=True):
        iso = COUNTRY_TO_ISO[country]
        print(f"Assigning {country} ({iso}): {len(frame):,} event links")
        assigned.append(base.assign_country(frame, iso))
    return pd.concat(assigned, ignore_index=True)


def source_unit(base, frame: pd.DataFrame, level: str) -> pd.Series:
    return base.source_unit(frame, level)


def minimum_units_for_share(shares: np.ndarray, target: float) -> int:
    if len(shares) == 0:
        return 0
    ordered = np.sort(shares)[::-1]
    return int(np.searchsorted(np.cumsum(ordered), target, side="left") + 1)


def summarize_units(
    base, events: pd.DataFrame, group_cols: list[str]
) -> pd.DataFrame:
    positive = events[
        events["event_extent"].gt(0) & events["adm2_known"].astype(bool)
    ].copy()
    positive["source_adm2_unit"] = source_unit(base, positive, "adm2")
    positive = positive.dropna(subset=["source_adm2_unit"])
    grouped = (
        positive.groupby(
            group_cols + ["source_adm2_unit"], as_index=False, dropna=False
        )["event_extent"]
        .sum()
    )
    rows = []
    for keys, group in grouped.groupby(group_cols, sort=False, dropna=False):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        values = group["event_extent"].to_numpy(dtype=float)
        shares = values / values.sum()
        row = dict(zip(group_cols, key_values))
        row.update(
            {
                "assigned_fire_extent": values.sum(),
                "n_contributing_adm2": len(values),
                "effective_adm2_hhi": 1.0 / np.sum(shares**2),
                "effective_adm2_entropy": float(
                    np.exp(-np.sum(shares * np.log(shares)))
                ),
                "largest_adm2_share": float(shares.max()),
                "n_adm2_to_cover_50pct": minimum_units_for_share(shares, 0.50),
                "n_adm2_to_cover_80pct": minimum_units_for_share(shares, 0.80),
                "n_adm2_to_cover_90pct": minimum_units_for_share(shares, 0.90),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def add_external_shares(
    events: pd.DataFrame, summary: pd.DataFrame, group_cols: list[str]
) -> pd.DataFrame:
    positive = events[events["event_extent"].gt(0)].copy()
    rows = []
    for keys, group in positive.groupby(group_cols, sort=False, dropna=False):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, key_values))
        for level in ["adm1", "adm2"]:
            known = group[f"{level}_known"].astype(bool)
            same = group[f"same_{level}"].fillna(False).astype(bool)
            known_extent = group.loc[known, "event_extent"].sum()
            outside_extent = group.loc[known & ~same, "event_extent"].sum()
            row[f"{level}_known_fire_extent"] = known_extent
            row[f"outside_core_{level}_fire_extent_share"] = (
                outside_extent / known_extent if known_extent > 0 else np.nan
            )
        rows.append(row)
    return summary.merge(
        pd.DataFrame(rows),
        on=group_cols,
        how="left",
        validate="one_to_one",
    )


def coverage_curve(base, events: pd.DataFrame) -> pd.DataFrame:
    positive = events[
        events["event_extent"].gt(0) & events["adm2_known"].astype(bool)
    ].copy()
    positive["source_adm2_unit"] = source_unit(base, positive, "adm2")
    positive = positive.dropna(subset=["source_adm2_unit"])
    grouped = (
        positive.groupby(
            ["city_id", "pathway", "source_adm2_unit"], as_index=False
        )["event_extent"]
        .sum()
    )
    rows = []
    for (city_id, pathway), group in grouped.groupby(["city_id", "pathway"]):
        values = np.sort(group["event_extent"].to_numpy(dtype=float))[::-1]
        total = values.sum()
        for k in [1, 2, 3, 5, 10]:
            rows.append(
                {
                    "city_id": city_id,
                    "pathway": pathway,
                    "k_adm2": k,
                    "coverage_share": values[:k].sum() / total,
                    "fire_extent_weight": total,
                }
            )
    city_curve = pd.DataFrame(rows)
    summaries = []
    for (pathway, k), group in city_curve.groupby(["pathway", "k_adm2"]):
        summaries.append(
            {
                "pathway": pathway,
                "k_adm2": k,
                "extent_weighted_mean_coverage": np.average(
                    group["coverage_share"],
                    weights=group["fire_extent_weight"],
                ),
                "median_city_coverage": group["coverage_share"].median(),
                "n_cities": group["city_id"].nunique(),
            }
        )
    return pd.DataFrame(summaries)


def weighted_mean(
    frame: pd.DataFrame, value: str, weight: str = "assigned_fire_extent"
) -> float:
    data = frame[[value, weight]].dropna()
    return float(np.average(data[value], weights=data[weight]))


def write_report(
    countries: pd.DataFrame,
    recurrent: pd.DataFrame,
    events: pd.DataFrame,
    city: pd.DataFrame,
    pathway: pd.DataFrame,
    curve: pd.DataFrame,
) -> None:
    all_recurrent = pd.read_csv(UNITS).query("recurrent_multi")
    mfad_coverage = (
        countries["cumulative_mfad"].sum()
        / all_recurrent["cumulative_mfad"].sum()
    )
    lines = [
        "# Administrative coordination under the multidimensional recurrence definition",
        "",
        "## Measurement contract",
        "",
        f"- Countries were added by cumulative MFAD until the first set exceeding "
        f"{COUNTRY_COVERAGE_TARGET:.0%}; {len(countries)} countries represent "
        f"{mfad_coverage:.1%} of recurrent MFAD.",
        "- MFAD is used only to define the covered sample. Administrative portfolios "
        "are weighted by observed GFA mapped fire extent and do not allocate MFAD "
        "or an inferred emission quantity to individual fires.",
        f"- Included recurrent city-zones: {len(recurrent):,}; assigned event links: "
        f"{len(events):,}; represented cities: {city['city_id'].nunique():,}.",
        "",
        "## Results",
        "",
        f"- Fire-extent-weighted mean ADM2 units required for 80% coverage: "
        f"{weighted_mean(city, 'n_adm2_to_cover_80pct'):.2f}.",
        f"- Fire-extent-weighted effective ADM2 count (inverse HHI): "
        f"{weighted_mean(city, 'effective_adm2_hhi'):.2f}.",
        f"- Mapped fire extent outside the ADM1 containing the city core: "
        f"{weighted_mean(city, 'outside_core_adm1_fire_extent_share'):.1%}.",
        f"- Mapped fire extent outside the ADM2 containing the city core: "
        f"{weighted_mean(city, 'outside_core_adm2_fire_extent_share'):.1%}.",
        "",
        "## Pathway-specific coordination",
        "",
    ]
    for name, group in pathway.groupby("pathway"):
        lines.append(
            f"- {name}: {group['city_id'].nunique()} cities; "
            f"{weighted_mean(group, 'n_adm2_to_cover_80pct'):.2f} ADM2 units "
            f"for 80% coverage; "
            f"{weighted_mean(group, 'outside_core_adm2_fire_extent_share'):.1%} "
            "of mapped extent outside the focal ADM2."
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "These quantities describe the spatial span of observed fire-source "
            "jurisdictions associated with recurrent city-zone systems. They are "
            "not measures of legal responsibility, institutional cooperation, "
            "policy effectiveness, emissions, health impact or administrative cost.",
        ]
    )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    base = load_module("coordination_base", BASE_SCRIPT)
    recurrent, countries = select_country_sample()
    countries.to_csv(OUT / "country_mfad_coverage_selection.csv", index=False)
    if CACHE.exists():
        assigned = pd.read_csv(CACHE)
        print(f"Reused {len(assigned):,} cached assignments")
    else:
        events = load_events(recurrent)
        events = base.add_ignition_coordinates(events)
        assigned = build_assignment(base, events)
        assigned.to_csv(CACHE, index=False, compression="gzip")

    city_keys = ["city_id", "city_name", "country"]
    pathway_keys = city_keys + ["pathway"]
    city = summarize_units(base, assigned, city_keys)
    city = add_external_shares(assigned, city, city_keys)
    pathway = summarize_units(base, assigned, pathway_keys)
    pathway = add_external_shares(assigned, pathway, pathway_keys)
    curve = coverage_curve(base, assigned)

    tables = {
        "country_mfad_coverage_selection.csv": countries,
        "city_fire_extent_coordination_metrics.csv": city,
        "city_pathway_fire_extent_coordination_metrics.csv": pathway,
        "pathway_adm2_fire_extent_coverage_curves.csv": curve,
    }
    for name, frame in tables.items():
        frame.to_csv(OUT / name, index=False)
        frame.to_csv(SOURCE / name, index=False)
    write_report(countries, recurrent, assigned, city, pathway, curve)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
