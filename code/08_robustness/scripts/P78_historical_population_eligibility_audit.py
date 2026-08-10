from __future__ import annotations

import importlib.util
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PRIMARY_SCRIPT = (
    ROOT
    / "code"
    / "02_core_identification"
    / "scripts"
    / "P33_multidimensional_fire_activity_validation.py"
)
GHSL = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
GHSL_LAYER = "GHS_UCDB_THEME_GHSL_GLOBE_R2024A"
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "05_analysis_results"
    / "06_historical_population"
)
SOURCE = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "PNAS_identification_robustness"
    / "06_historical_population"
)
ELIGIBILITY_YEARS = [2000, 2005, 2010, 2015, 2020, 2025]
THRESHOLD = 1_000_000


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def historical_population() -> pd.DataFrame:
    columns = ["ID_UC_G0"] + [
        f"GH_POP_TOT_{year}" for year in ELIGIBILITY_YEARS
    ]
    population = gpd.read_file(
        GHSL, layer=GHSL_LAYER, ignore_geometry=True
    )
    population.columns = [
        str(column).replace("\ufeff", "") for column in population.columns
    ]
    population = population[columns].rename(
        columns={"ID_UC_G0": "city_id"}
    )
    for column in population.columns:
        population[column] = pd.to_numeric(
            population[column], errors="coerce"
        )
    if population.isna().any().any():
        raise ValueError("Missing historical GHSL population fields")
    population["city_id"] = population["city_id"].astype(int)
    return population


def jaccard(primary_units: pd.DataFrame, units: pd.DataFrame) -> float:
    primary_set = set(
        map(
            tuple,
            primary_units.loc[
                primary_units["recurrent_multi"], ["city_id", "zone"]
            ].to_numpy(),
        )
    )
    comparison = set(
        map(
            tuple,
            units.loc[
                units["recurrent_multi"], ["city_id", "zone"]
            ].to_numpy(),
        )
    )
    return len(primary_set & comparison) / len(primary_set | comparison)


def evaluate(
    primary,
    base: pd.DataFrame,
    events: pd.DataFrame,
    eligible_ids: set[int],
    label: str,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    cohort_base = base[base["city_id"].isin(eligible_ids)].copy()
    cohort_events = events[events["city_id"].isin(eligible_ids)].copy()
    components = primary.aggregate_components(cohort_events, cohort_base)
    full = primary.add_multidimensional_references(
        components, cohort_events, range(2002, 2024), f"{label}_full"
    )
    units = primary.recurrence_units(full, 11)
    early = primary.add_multidimensional_references(
        components, cohort_events, range(2002, 2013), f"{label}_early"
    )
    late = primary.add_multidimensional_references(
        components, cohort_events, range(2013, 2024), f"{label}_late"
    )
    _, temporal, leave_region = primary.temporal_validation(early, late)
    recurrent = units["recurrent_multi"]
    pathway = (
        units.loc[recurrent]
        .groupby("pathway")["cumulative_mfad"]
        .sum()
        / units.loc[recurrent, "cumulative_mfad"].sum()
    )
    result = {
        "eligibility_contract": label,
        "n_cities": len(eligible_ids),
        "n_outer_units": len(units),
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
        "cropland_mfad_share": float(pathway.get("Cropland-managed", 0)),
        "open_vegetation_mfad_share": float(
            pathway.get("Open vegetation", 0)
        ),
    }
    units["eligibility_contract"] = label
    return result, units


def write_report(
    summary: pd.DataFrame,
    contribution: pd.DataFrame,
) -> None:
    lines = [
        "# Historical population-eligibility audit",
        "",
        "The primary sample is a retrospective cohort of the 524 urban centres "
        "whose GHSL-UCDB 2025 population is at least one million. It is not a "
        "sequence of annually reselected one-million-city samples. To test "
        "dependence on later threshold crossing, the multidimensional peer "
        "references and recurrence classification were rebuilt after retaining "
        "only present-day cities that had already reached one million residents "
        "in each historical GHSL population field.",
        "",
        "| Eligibility contract | Cities | Recurrent units | Recurrent MFAD "
        "share | Early-late AUC | Later rate ratio | Jaccard vs 2025 cohort |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.eligibility_contract} | {row.n_cities} | "
            f"{row.recurrent_units} | {row.recurrent_mfad_share:.1%} | "
            f"{row.early_late_auc:.3f} | "
            f"{row.late_occurrence_rate_ratio:.2f} | "
            f"{row.membership_jaccard_vs_2025:.3f} |"
        )
    after_2000 = contribution.loc[
        contribution["cohort"].eq("crossed_after_2000")
    ].iloc[0]
    cohort_2000 = int(
        summary.loc[
            summary["eligibility_contract"].eq("million_plus_by_2000"),
            "n_cities",
        ].iloc[0]
    )
    cohort_2025 = int(
        summary.loc[
            summary["eligibility_contract"].eq("million_plus_by_2025"),
            "n_cities",
        ].iloc[0]
    )
    lines.extend(
        [
            "",
            "## Contribution of later-growing cities",
            "",
            f"{cohort_2025 - cohort_2000} of the {cohort_2025} cities crossed "
            "one million after 2000. Among the primary recurrent set, "
            f"{int(after_2000.n_cities)} such cities contribute "
            f"{int(after_2000.recurrent_units)} recurrent units, equivalent to "
            f"{after_2000.recurrent_unit_share_of_primary:.1%} of primary "
            f"recurrent units and {after_2000.recurrent_mfad_share_of_primary:.1%} "
            "of recurrent MFAD.",
            "",
            "## Boundary",
            "",
            "This audit addresses population eligibility, not historical urban "
            "morphology. All contracts retain the GHSL-UCDB 2025 urban-centre "
            "geometry because annual globally harmonized city-boundary histories "
            "were not used. The defensible estimand is therefore fire history "
            "around present-day major urban centres, with historical-population "
            "cohorts used as a survivorship/look-ahead sensitivity.",
        ]
    )
    (OUT / "A7_historical_population_eligibility_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    primary = load_module("primary_metric", PRIMARY_SCRIPT)
    population = historical_population()
    base = primary.load_base()
    events = primary.load_events()
    current_ids = set(base["city_id"].unique())
    population = population[population["city_id"].isin(current_ids)].copy()
    if len(population) != 524:
        raise ValueError(
            f"Historical population matched {len(population)} current cities"
        )

    rows = []
    frames = []
    for year in ELIGIBILITY_YEARS:
        column = f"GH_POP_TOT_{year}"
        eligible = set(
            population.loc[population[column].ge(THRESHOLD), "city_id"]
        )
        label = f"million_plus_by_{year}"
        result, units = evaluate(
            primary, base, events, eligible, label
        )
        result["eligibility_year"] = year
        rows.append(result)
        frames.append(units)
        print(
            f"{year}: {len(eligible)} cities, "
            f"{result['recurrent_units']} recurrent, "
            f"AUC {result['early_late_auc']:.3f}",
            flush=True,
        )
    summary = pd.DataFrame(rows)
    units = pd.concat(frames, ignore_index=True)
    primary_units = units[
        units["eligibility_contract"].eq("million_plus_by_2025")
    ]
    summary["membership_jaccard_vs_2025"] = [
        jaccard(
            primary_units,
            units[units["eligibility_contract"].eq(contract)],
        )
        for contract in summary["eligibility_contract"]
    ]

    pop_2000_ids = set(
        population.loc[
            population["GH_POP_TOT_2000"].ge(THRESHOLD), "city_id"
        ]
    )
    primary_recurrent = primary_units[primary_units["recurrent_multi"]].copy()
    cohort = np.where(
        primary_recurrent["city_id"].isin(pop_2000_ids),
        "million_plus_by_2000",
        "crossed_after_2000",
    )
    primary_recurrent["cohort"] = cohort
    contribution = (
        primary_recurrent.groupby("cohort", as_index=False)
        .agg(
            recurrent_units=("recurrent_multi", "sum"),
            recurrent_mfad=("cumulative_mfad", "sum"),
            n_cities=("city_id", "nunique"),
        )
    )
    contribution["recurrent_unit_share_of_primary"] = (
        contribution["recurrent_units"]
        / contribution["recurrent_units"].sum()
    )
    contribution["recurrent_mfad_share_of_primary"] = (
        contribution["recurrent_mfad"]
        / contribution["recurrent_mfad"].sum()
    )

    summary.to_csv(
        OUT / "historical_population_contract_summary.csv", index=False
    )
    units.to_csv(
        OUT / "historical_population_recurrence_units.csv.gz",
        index=False,
        compression="gzip",
    )
    contribution.to_csv(
        OUT / "historical_population_contribution.csv", index=False
    )
    population.to_csv(
        OUT / "historical_population_city_registry.csv", index=False
    )
    for name in [
        "historical_population_contract_summary.csv",
        "historical_population_contribution.csv",
    ]:
        pd.read_csv(OUT / name).to_csv(SOURCE / name, index=False)
    write_report(summary, contribution)
    print(
        (OUT / "A7_historical_population_eligibility_report.md").read_text(
            encoding="utf-8"
        )
    )


if __name__ == "__main__":
    main()
