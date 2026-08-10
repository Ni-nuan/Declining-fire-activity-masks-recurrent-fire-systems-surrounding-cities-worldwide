from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
SCRIPTS = Path(__file__).resolve().parent
BASE_SCRIPT = SCRIPTS / "FigS21_strict_policy_synthetic_controls.py"
PANEL = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_annual_panel.csv.gz"
)
CITY_COORDS = (
    PKG
    / "05_source_data"
    / "Fig2_v18_spatial_wui_boundary"
    / "fig2_city_spatial_results.csv"
)
REGISTRY = (
    PKG
    / "05_source_data"
    / "Policy_quasi_experiment"
    / "strict_policy_case_preregistration.csv"
)
OUT = ROOT / "outputs" / "multidimensional_policy_synthetic_controls_pop1m"
SOURCE = (
    PKG
    / "05_source_data"
    / "Multidimensional_policy_synthetic_controls"
)
REPORT = (
    PKG
    / "01_manuscript_text"
    / "180_multidimensional_policy_synthetic_control_results_v1.md"
)

OUTCOMES = {
    "MFAD": {
        "numerator": "mfad_area_product",
        "label": "area-weighted multidimensional fire-activity deviation",
    },
    "Fire extent": {
        "numerator": "fire_size",
        "label": "mapped fire-extent density",
    },
    "Activity units": {
        "numerator": "activity_units_5km_7d",
        "label": "5 km x 7-day activity-unit density",
    },
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def prepare_common(base) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(PANEL)
    coordinates = pd.read_csv(CITY_COORDS)[
        ["city_id", "lon", "lat"]
    ].drop_duplicates("city_id")
    panel = panel.merge(
        coordinates,
        on="city_id",
        how="left",
        validate="many_to_one",
    )
    panel["mfad_area_product"] = (
        panel["mfad"] * panel["zone_area_km2"] / 1000
    )
    cumulative = (
        panel.groupby(["city_id", "pathway"], as_index=False)
        .agg(
            cumulative_mfad=("mfad", "sum"),
            cumulative_fire_extent=("fire_size", "sum"),
        )
        .sort_values(
            ["city_id", "cumulative_mfad", "cumulative_fire_extent"],
            ascending=[True, False, False],
        )
        .drop_duplicates("city_id")
    )
    cities = panel[
        [
            "city_id",
            "city_name",
            "country",
            "region",
            "lon",
            "lat",
        ]
    ].drop_duplicates("city_id")
    cities = cities.merge(
        cumulative[["city_id", "pathway"]],
        on="city_id",
        validate="one_to_one",
    )
    for case_id, scope in base.CASE_SCOPE.items():
        column = f"treated_{case_id}"
        cities[column] = False
        country_mask = cities["country"].eq(scope["country"])
        if scope["adm1"] is None:
            cities.loc[country_mask, column] = True
        else:
            subset = cities.loc[country_mask].copy()
            subset["adm1"] = base.assign_adm1(subset, scope["iso"])
            cities.loc[subset.index, column] = subset["adm1"].isin(
                scope["adm1"]
            )
    return panel, cities


def city_panel_for_outcome(
    panel: pd.DataFrame, outcome_name: str
) -> pd.DataFrame:
    numerator = OUTCOMES[outcome_name]["numerator"]
    city = (
        panel.groupby(
            [
                "year",
                "city_id",
                "city_name",
                "country",
                "region",
                "lon",
                "lat",
            ],
            as_index=False,
        )
        .agg(
            arle=(numerator, "sum"),
            area_km2=("zone_area_km2", "sum"),
        )
    )
    city["outcome"] = np.log1p(
        city["arle"] / city["area_km2"] * 1000
    )
    return city


def outcome_consistency(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case_id, group in summary.groupby("case_id", sort=False):
        valid = group["interpretation_status"].eq("interpretable")
        effects = group.loc[valid, "mean_post_gap_log1p_arle_density"]
        rows.append(
            {
                "case_id": case_id,
                "case_label": group["case_label"].iloc[0],
                "n_outcomes": len(group),
                "n_interpretable_outcomes": int(valid.sum()),
                "all_interpretable_effects_same_sign": (
                    bool(
                        len(effects) > 0
                        and np.all(
                            np.sign(effects)
                            == np.sign(effects.iloc[0])
                        )
                    )
                ),
                "mfad_gap": group.loc[
                    group["outcome_name"].eq("MFAD"),
                    "mean_post_gap_log1p_arle_density",
                ].iloc[0],
                "extent_gap": group.loc[
                    group["outcome_name"].eq("Fire extent"),
                    "mean_post_gap_log1p_arle_density",
                ].iloc[0],
                "activity_gap": group.loc[
                    group["outcome_name"].eq("Activity units"),
                    "mean_post_gap_log1p_arle_density",
                ].iloc[0],
            }
        )
    return pd.DataFrame(rows)


def write_report(
    summary: pd.DataFrame, consistency: pd.DataFrame
) -> None:
    lines = [
        "# Policy synthetic controls after the multidimensional metric redesign",
        "",
        "## Design",
        "",
        "The four policy cases and their spatial scopes and time anchors were "
        "retained from the preregistered policy evidence table because case "
        "selection did not depend on the later recurrence result. Synthetic "
        "controls were re-estimated separately for area-weighted MFAD, mapped "
        "fire-extent density and 5 km x 7-day activity-unit density.",
        "",
        "A case-outcome pair is labelled interpretable only when normalized "
        "pre-policy RMSPE is no greater than 0.5 and the effective donor count "
        "is at least 1.5. Sign agreement is evaluated only among outcomes "
        "meeting that support rule.",
        "",
        "## Case audit",
        "",
    ]
    for row in consistency.itertuples():
        support = summary[
            summary["case_id"].eq(row.case_id)
        ][["outcome_name", "interpretation_status"]]
        support_text = "; ".join(
            f"{item.outcome_name}: {item.interpretation_status}"
            for item in support.itertuples()
        )
        lines.append(
            f"- {row.case_label}: interpretable outcomes "
            f"{row.n_interpretable_outcomes}/{row.n_outcomes}; "
            f"same-sign among supported outcomes = "
            f"{row.all_interpretable_effects_same_sign}. "
            f"Gaps (MFAD, extent, activity) = "
            f"{row.mfad_gap:.3f}, {row.extent_gap:.3f}, "
            f"{row.activity_gap:.3f}. {support_text}."
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "Policy publication dates are time anchors, not proof of treatment "
            "onset, enforcement intensity or compliance. These models are "
            "case-specific response diagnostics. They are not pooled global "
            "causal estimates, and unsupported or outcome-inconsistent cases "
            "must not be described as policy effects.",
        ]
    )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    base = load_module("policy_base", BASE_SCRIPT)
    registry = pd.read_csv(REGISTRY)
    panel, cities = prepare_common(base)

    summary_frames = []
    trajectory_frames = []
    weight_frames = []
    placebo_frames = []
    robustness_frames = []
    for outcome_name in OUTCOMES:
        city_panel = city_panel_for_outcome(panel, outcome_name)
        city_panel = city_panel.merge(
            cities[["city_id", "pathway"]],
            on="city_id",
            validate="many_to_one",
        )
        (
            summary,
            trajectory,
            weights,
            placebos,
            robustness,
        ) = base.run_cases(city_panel, cities, registry)
        for frame in [
            summary,
            trajectory,
            weights,
            placebos,
            robustness,
        ]:
            frame["outcome_name"] = outcome_name
        summary_frames.append(summary)
        trajectory_frames.append(trajectory)
        weight_frames.append(weights)
        placebo_frames.append(placebos)
        robustness_frames.append(robustness)
        print(f"Completed policy outcome: {outcome_name}", flush=True)

    summary = pd.concat(summary_frames, ignore_index=True)
    trajectory = pd.concat(trajectory_frames, ignore_index=True)
    weights = pd.concat(weight_frames, ignore_index=True)
    placebos = pd.concat(placebo_frames, ignore_index=True)
    robustness = pd.concat(robustness_frames, ignore_index=True)
    consistency = outcome_consistency(summary)

    tables = {
        "policy_case_outcome_summary.csv": summary,
        "policy_case_annual_trajectories.csv": trajectory,
        "policy_case_donor_weights.csv": weights,
        "policy_case_placebo_ratios.csv": placebos,
        "policy_case_donor_robustness.csv": robustness,
        "policy_case_multidimensional_consistency.csv": consistency,
        "policy_case_city_scope_assignment.csv": cities,
    }
    for name, frame in tables.items():
        frame.to_csv(OUT / name, index=False)
        frame.to_csv(SOURCE / name, index=False)
    write_report(summary, consistency)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
