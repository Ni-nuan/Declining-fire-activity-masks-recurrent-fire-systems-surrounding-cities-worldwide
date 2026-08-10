from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
CASE_SUMMARY = (
    ROOT
    / "outputs"
    / "strict_policy_synthetic_controls_pop1m"
    / "strict_policy_case_synthetic_control_summary.csv"
)
POLICY_REGISTRY = (
    ROOT
    / "outputs"
    / "policy_anchor_evidence_closure_pop1m"
    / "tables"
    / "policy_anchor_standardized_registry.csv"
)
IMPLEMENTATION = (
    ROOT
    / "outputs"
    / "policy_implementation_intensity_panel"
    / "tables"
    / "implementation_indicator_registry.csv"
)
ANNUAL_PANEL = (
    ROOT
    / "outputs"
    / "multidimensional_fwi_robustness_pop1m"
    / "multidimensional_fire_weather_annual_panel.csv.gz"
)
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "07_upgrade_experiments"
    / "06_policy_case_admission"
)
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

CASE_LABELS = {
    "china_ne_straw_ban": "Northeast China",
    "india_crop_residue": "North India",
    "nigeria_open_burning": "Nigeria",
    "pakistan_punjab_stubble": "Punjab, Pakistan",
}
CRITERIA_LABELS = {
    "documented_anchor": "Documented time anchor",
    "spatial_scope_contains_treated": "Scope contains treated cities",
    "pathway_target_match": "Policy-pathway match",
    "adequate_pre_post": "At least 5 pre/post years",
    "implementation_evidence": "Realized implementation evidence",
    "comparable_annual_dose": "Comparable annual implementation dose",
    "city_zone_dose_alignment": "City-zone dose alignment",
    "outcome_independent_case_selection": "Outcome-independent case selection",
}
COLORS = {
    "china_ne_straw_ban": "#D9856A",
    "india_crop_residue": "#6595BF",
    "pass": "#6FA79B",
    "fail": "#D5A94F",
    "gray": "#7D8791",
}


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg", "tiff"):
        (FIGURES / extension).mkdir(parents=True, exist_ok=True)


def parse_ids(value: str) -> list[int]:
    return [int(item) for item in str(value).split(";") if str(item).strip()]


def implementation_diagnostics(
    implementation: pd.DataFrame,
    case_id: str,
    treated_city_names: str,
) -> dict[str, bool | int]:
    records = implementation[implementation["case_id"].eq(case_id)].copy()
    realized = records[
        records["status"].astype(str).str.startswith("realized")
        & records["comparability_tier"].isin(["A", "B"])
    ]
    annual = realized[realized["temporal_alignment"].isin(["annual", "seasonal_annual"])]
    comparable_series = (
        annual.groupby(["geography", "indicator_name"])["year_start"]
        .nunique()
        .max()
        if not annual.empty
        else 0
    )
    treated_count = len(str(treated_city_names).split(";"))
    city_specific = records[
        records["spatial_alignment"].astype(str).str.contains(
            "city_zone|all_treated_city_zones|treated_city",
            case=False,
            regex=True,
        )
    ]
    return {
        "implementation_records": int(len(records)),
        "realized_comparable_records": int(len(realized)),
        "max_comparable_annual_years": int(comparable_series),
        "city_zone_aligned_records": int(len(city_specific)),
        "implementation_evidence": bool(len(realized) > 0),
        # A province-only series for one subset of cities is not a common dose
        # for a multi-province treated case.
        "comparable_annual_dose": bool(
            comparable_series >= 3
            and treated_count == 1
        ),
        "city_zone_dose_alignment": bool(len(city_specific) >= 3),
    }


def build_admission_audit() -> pd.DataFrame:
    cases = pd.read_csv(CASE_SUMMARY)
    registry = pd.read_csv(POLICY_REGISTRY)
    implementation = pd.read_csv(IMPLEMENTATION)
    cases = cases.merge(
        registry[
            [
                "case_id",
                "anchor_confidence_score",
                "spatial_confidence_score",
                "target_fire_activity",
                "source_url",
                "source_class",
                "spatial_scope_type",
                "spatial_scope_text",
            ]
        ],
        on="case_id",
        how="left",
        validate="one_to_one",
    )
    rows: list[dict[str, bool | float | int | str]] = []
    for case in cases.itertuples(index=False):
        implementation_info = implementation_diagnostics(
            implementation,
            case.case_id,
            case.treated_city_names,
        )
        documented_anchor = bool(
            pd.notna(case.policy_anchor_year)
            and case.anchor_confidence_score >= 2
        )
        spatial_scope = bool(case.spatial_confidence_score >= 2)
        pathway_target = (
            "crop" in str(case.target_fire_activity).lower()
            if case.dominant_pathway == "Cropland-managed"
            else any(
                term in str(case.target_fire_activity).lower()
                for term in ("open burning", "bush", "forest", "savanna")
            )
        )
        adequate = bool(case.n_pre_years >= 5 and case.n_post_years_excluding_anchor >= 5)
        # These cases were discovered from policy-relevant fire patterns, not
        # sampled from a policy universe before outcomes were inspected.
        outcome_independent = False
        causal = bool(
            documented_anchor
            and spatial_scope
            and pathway_target
            and adequate
            and implementation_info["implementation_evidence"]
            and implementation_info["comparable_annual_dose"]
            and implementation_info["city_zone_dose_alignment"]
            and outcome_independent
        )
        governance_case = bool(
            documented_anchor
            and spatial_scope
            and pathway_target
            and implementation_info["implementation_evidence"]
        )
        rows.append(
            {
                "case_id": case.case_id,
                "case_label": CASE_LABELS.get(case.case_id, case.case_label),
                "policy_anchor_year": int(case.policy_anchor_year),
                "dominant_pathway": case.dominant_pathway,
                "n_treated_cities": int(case.n_treated_cities),
                "treated_city_ids": case.treated_city_ids,
                "treated_city_names": case.treated_city_names,
                "n_pre_years": int(case.n_pre_years),
                "n_post_years": int(case.n_post_years_excluding_anchor),
                "documented_anchor": documented_anchor,
                "spatial_scope_contains_treated": spatial_scope,
                "pathway_target_match": pathway_target,
                "adequate_pre_post": adequate,
                **implementation_info,
                "outcome_independent_case_selection": outcome_independent,
                "governance_case_admitted": governance_case,
                "causal_quasi_experiment_admitted": causal,
                "source_url": case.source_url,
                "source_class": case.source_class,
                "spatial_scope_type": case.spatial_scope_type,
                "spatial_scope_text": case.spatial_scope_text,
            }
        )
    return pd.DataFrame(rows)


def current_outcome_panel(audit: pd.DataFrame) -> pd.DataFrame:
    annual = pd.read_csv(ANNUAL_PANEL)
    annual["fire_size_total"] = annual["fire_size"]
    annual["duration_total"] = annual["cumulative_duration"]
    annual["activity_total"] = annual["activity_units_5km_7d"]
    rows: list[pd.DataFrame] = []
    for case in audit.itertuples(index=False):
        city_ids = parse_ids(case.treated_city_ids)
        data = annual[annual["city_id"].isin(city_ids)].copy()
        grouped = data.groupby("year", as_index=False).agg(
            n_city_zones=("city_id", "size"),
            concordant_elevation_share=("multi_exceed", "mean"),
            mapped_extent=("fire_size_total", "sum"),
            cumulative_event_days=("duration_total", "sum"),
            activity_units=("activity_total", "sum"),
            represented_area_km2=("zone_area_km2", "sum"),
            mean_fwi98_days=("fwi98_days", "mean"),
        )
        for metric in ("mapped_extent", "cumulative_event_days", "activity_units"):
            grouped[f"{metric}_density"] = (
                grouped[metric] / grouped["represented_area_km2"] * 1_000
            )
        grouped["case_id"] = case.case_id
        grouped["case_label"] = case.case_label
        grouped["policy_anchor_year"] = case.policy_anchor_year
        grouped["period"] = np.select(
            [
                grouped["year"] < case.policy_anchor_year,
                grouped["year"] > case.policy_anchor_year,
            ],
            ["pre", "post"],
            default="anchor",
        )
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True)


def descriptive_changes(outcomes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    metrics = [
        "concordant_elevation_share",
        "mapped_extent_density",
        "cumulative_event_days_density",
        "activity_units_density",
        "mean_fwi98_days",
    ]
    for (case_id, case_label), data in outcomes.groupby(["case_id", "case_label"]):
        pre = data[data["period"].eq("pre")]
        post = data[data["period"].eq("post")]
        for metric in metrics:
            rows.append(
                {
                    "case_id": case_id,
                    "case_label": case_label,
                    "metric": metric,
                    "pre_mean": pre[metric].mean(),
                    "post_mean": post[metric].mean(),
                    "post_minus_pre": post[metric].mean() - pre[metric].mean(),
                    "n_pre_years": len(pre),
                    "n_post_years": len(post),
                    "interpretation": "descriptive_not_causal",
                }
            )
    return pd.DataFrame(rows)


def implementation_timeline(audit: pd.DataFrame) -> pd.DataFrame:
    implementation = pd.read_csv(IMPLEMENTATION)
    admitted = audit[audit["governance_case_admitted"]]["case_id"]
    timeline = implementation[implementation["case_id"].isin(admitted)].copy()
    timeline["is_realized"] = timeline["status"].astype(str).str.startswith("realized")
    timeline["is_annual"] = timeline["temporal_alignment"].isin(
        ["annual", "seasonal_annual"]
    )
    return timeline


def save_figure(fig: plt.Figure, stem: str) -> None:
    for extension in ("png", "pdf", "svg", "tiff"):
        kwargs = {"transparent": True, "bbox_inches": "tight"}
        if extension in {"png", "tiff"}:
            kwargs["dpi"] = 400
        fig.savefig(FIGURES / extension / f"{stem}.{extension}", **kwargs)


def panel_label(
    ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.06
) -> None:
    ax.text(
        x,
        y,
        label.upper(),
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        ha="left",
        color="#34434D",
        clip_on=False,
    )


def draw_figures(
    audit: pd.DataFrame,
    outcomes: pd.DataFrame,
    timeline: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "axes.labelweight": "normal",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8), constrained_layout=True)
    for axis, case_id, title in (
        (axes[0, 0], "china_ne_straw_ban", "Northeast China"),
        (axes[0, 1], "india_crop_residue", "North India"),
    ):
        data = outcomes[outcomes["case_id"].eq(case_id)]
        anchor = int(data["policy_anchor_year"].iloc[0])
        axis.plot(
            data["year"],
            data["concordant_elevation_share"],
            color=COLORS[case_id],
            marker="o",
            ms=3,
        )
        axis.axvline(anchor, color=COLORS["gray"], linestyle="--", linewidth=1)
        axis.set_xlabel("Year")
        axis.set_ylabel("Share of city-zones concordantly elevated")
        axis.set_title(title, loc="left", fontweight="bold")
        axis.text(
            anchor + 0.2,
            axis.get_ylim()[1] * 0.95,
            "Policy anchor",
            va="top",
            fontsize=8,
            color=COLORS["gray"],
        )

    criteria = list(CRITERIA_LABELS)
    matrix = audit.set_index("case_label")[criteria].astype(int)
    image = axes[1, 0].imshow(
        matrix.to_numpy(),
        aspect="auto",
        cmap=matplotlib.colors.ListedColormap([COLORS["fail"], COLORS["pass"]]),
        vmin=0,
        vmax=1,
    )
    axes[1, 0].set_xticks(
        np.arange(len(criteria)),
        [CRITERIA_LABELS[item] for item in criteria],
        rotation=90,
    )
    axes[1, 0].set_yticks(np.arange(len(matrix)), matrix.index)
    axes[1, 0].set_title("Quasi-experiment admission audit", loc="left", fontweight="bold")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axes[1, 0].text(
                column,
                row,
                "Yes" if matrix.iloc[row, column] else "No",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if matrix.iloc[row, column] else "#473B2B",
            )

    coverage = (
        timeline.groupby(["case_id", "indicator_family"], as_index=False)
        .agg(records=("indicator_name", "size"))
    )
    families = sorted(coverage["indicator_family"].unique())
    x = np.arange(len(families))
    width = 0.35
    for offset, case_id in ((-width / 2, "china_ne_straw_ban"), (width / 2, "india_crop_residue")):
        data = (
            coverage[coverage["case_id"].eq(case_id)]
            .set_index("indicator_family")
            .reindex(families)
            .fillna(0)
        )
        axes[1, 1].bar(
            x + offset,
            data["records"],
            width,
            color=COLORS[case_id],
            label=CASE_LABELS[case_id],
        )
    family_labels = {
        "enforcement": "Enforce.",
        "funding": "Funding",
        "monitored_fire_outcome": "Monitored\nfire",
        "residue_return": "Residue\nreturn",
        "residue_utilization": "Residue\nuse",
        "service_capacity": "Service\ncapacity",
        "verified_management": "Verified\nmanagement",
    }
    axes[1, 1].set_xticks(
        x,
        [family_labels.get(item, item.replace("_", "\n")) for item in families],
        fontsize=8,
    )
    axes[1, 1].set_ylabel("Documented indicator records")
    axes[1, 1].set_title("Implementation evidence coverage", loc="left", fontweight="bold")
    axes[1, 1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    for axis, letter in zip(axes.flat, "abcd"):
        panel_label(axis, letter)
        axis.spines[["top", "right"]].set_visible(True)
        axis.grid(False)
    save_figure(fig, "FigS14_policy_case_admission_audit_v1")
    plt.close(fig)


def write_report(
    audit: pd.DataFrame,
    changes: pd.DataFrame,
    timeline: pd.DataFrame,
) -> pd.DataFrame:
    n_context = int(audit["governance_case_admitted"].sum())
    n_causal = int(audit["causal_quasi_experiment_admitted"].sum())
    gate = pd.DataFrame(
        [
            {
                "gate": "B2_policy_case_admission",
                "status": "context_only" if n_context else "fail",
                "governance_cases_admitted": n_context,
                "causal_quasi_experiments_admitted": n_causal,
                "decision_rule": (
                    "Causal admission requires documented timing and scope, pathway match, "
                    "adequate pre/post years, a comparable annual implementation dose aligned "
                    "to treated city-zones, and outcome-independent case selection."
                ),
            }
        ]
    )
    gate.to_csv(TABLES / "B2_gate_decision.csv", index=False)

    admitted = audit[audit["governance_case_admitted"]]
    case_lines = []
    for case in admitted.itertuples(index=False):
        case_changes = changes[changes["case_id"].eq(case.case_id)].set_index("metric")
        elevation = case_changes.loc["concordant_elevation_share"]
        case_lines.append(
            f"- {case.case_label}: {case.implementation_records} implementation records; "
            f"concordant-elevation share changed descriptively from "
            f"{elevation.pre_mean:.3f} before the anchor to {elevation.post_mean:.3f} after it. "
            f"The comparison is not causal because no common annual city-zone implementation dose exists."
        )
    text = f"""# B2 policy-case admission audit

## Prespecified admission logic

Policy enactment and implementation are separate objects. A case could enter governance interpretation when a documented anchor, spatial scope, target-pathway match and realized implementation evidence were all present. Causal quasi-experimental admission additionally required at least five pre- and post-anchor years, a comparable annual implementation dose aligned to the treated city-zones, and case selection independent of the fire outcomes.

The audit used the current multidimensional annual fire panel for descriptive trajectories. No legacy weighted fire index entered the outcome summary. Policy sources and raw indicators retain their original definitions and units; cumulative snapshots, targets and differently scoped official fire counts were not combined into a synthetic implementation score.

## Admission result

- Governance-context cases admitted: {n_context}.
- Causal quasi-experiments admitted: {n_causal}.
- The admitted governance cases were Northeast China and North India.
- Nigeria and Punjab, Pakistan lacked a comparable implementation evidence series and were not promoted.

{chr(10).join(case_lines)}

## Interpretation

The absence of an admissible quasi-experiment is a design result, not a null policy-effect estimate. Northeast China documents enforcement, monitored fire points and residue-utilization expansion, but definitions vary by province and year and do not provide one dose for all three city regions. North India documents funding, machinery and service capacity, but most post-2019 records are cumulative province-level snapshots and city uptake is unknown.

These cases can show why the identified source landscapes are governance-relevant and what future policy evaluation must record: annual implementation intensity, pathway-specific treatment, seasonal timing, city-source geography and a comparable untreated pool. They cannot identify whether either policy caused the observed annual fire trajectory.
"""
    (OUT / "B2_policy_case_admission_results.md").write_text(text, encoding="utf-8")
    return gate


def main() -> None:
    ensure_dirs()
    audit = build_admission_audit()
    outcomes = current_outcome_panel(audit)
    changes = descriptive_changes(outcomes)
    timeline = implementation_timeline(audit)

    audit.to_csv(TABLES / "policy_case_admission_audit.csv", index=False)
    outcomes.to_csv(TABLES / "policy_case_current_outcome_trajectories.csv", index=False)
    changes.to_csv(TABLES / "policy_case_descriptive_changes.csv", index=False)
    timeline.to_csv(TABLES / "admitted_governance_case_implementation_timeline.csv", index=False)
    draw_figures(audit, outcomes, timeline)
    gate = write_report(audit, changes, timeline)

    print(gate.to_string(index=False), flush=True)
    print(
        audit[
            [
                "case_id",
                "governance_case_admitted",
                "causal_quasi_experiment_admitted",
                "implementation_records",
                "max_comparable_annual_years",
                "city_zone_aligned_records",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
