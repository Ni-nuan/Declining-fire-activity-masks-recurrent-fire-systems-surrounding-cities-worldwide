from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent


def load_module(stem: str):
    path = SCRIPT_DIR / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def redraw_persistence() -> None:
    module = load_module("P66_threshold_independent_persistence")
    module.ensure_dirs()
    scores = pd.read_csv(
        module.TABLES / "continuous_persistence_unit_scores.csv.gz"
    )
    current_units = pd.read_csv(module.UNITS)[
        [
            "city_id",
            "zone",
            "years_multi",
            "cumulative_mfad",
            "recurrent_multi",
        ]
    ]
    full_units = scores.loc[scores["period"].eq("full_2002_2023")].merge(
        current_units,
        on=["city_id", "zone"],
        validate="one_to_one",
    )
    module.draw_figures(
        full_units,
        pd.read_csv(module.TABLES / "continuous_persistence_temporal_units.csv"),
        pd.read_csv(module.TABLES / "continuous_persistence_external_models.csv"),
        pd.read_csv(module.TABLES / "continuous_persistence_density_ratios.csv"),
    )


def redraw_viirs() -> None:
    module = load_module("P67_viirs_active_day_intensity_validation")
    module.ensure_dirs()
    module.draw_figures(
        pd.read_parquet(
            module.TABLES / "viirs_city_zone_annual_active_day_analysis_panel.parquet"
        ),
        pd.read_csv(module.TABLES / "viirs_active_day_contracts.csv"),
        pd.read_csv(module.TABLES / "viirs_active_day_stability_audit.csv"),
    )


def redraw_distance_controls() -> None:
    module = load_module("P68_distance_gradient_negative_controls")
    module.ensure_dirs()
    module.draw_figures(
        pd.read_csv(module.TABLES / "paired_distance_log_contrasts.csv"),
        pd.read_csv(module.TABLES / "global_distance_density_ratios.csv"),
        pd.read_csv(module.TABLES / "translated_noncity_control_evidence.csv"),
    )


def redraw_pathways() -> None:
    module = load_module("P70_crop_calendar_fire_weather_pathways")
    module.ensure_dirs()
    module.draw_figures(
        pd.read_csv(module.TABLES / "crop_calendar_enrichment_summary.csv"),
        pd.read_csv(module.TABLES / "crop_calendar_enrichment_contrasts.csv"),
        pd.read_csv(module.TABLES / "fwi_pathway_evidence.csv"),
    )


def redraw_policy() -> None:
    module = load_module("P71_policy_case_admission_audit")
    module.ensure_dirs()
    module.draw_figures(
        pd.read_csv(module.TABLES / "policy_case_admission_audit.csv"),
        pd.read_csv(module.TABLES / "policy_case_current_outcome_trajectories.csv"),
        pd.read_csv(
            module.TABLES / "admitted_governance_case_implementation_timeline.csv"
        ),
    )


def main() -> None:
    redraw_persistence()
    redraw_viirs()
    redraw_distance_controls()
    redraw_pathways()
    redraw_policy()
    print("Redrew five cached upgrade composites without rerunning analyses.")


if __name__ == "__main__":
    main()
