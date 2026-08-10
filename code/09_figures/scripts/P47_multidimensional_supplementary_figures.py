from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
FIG = PKG / "03_figures" / "supplementary_multidimensional"
PANELS = FIG / "independent_panels"
CAPTIONS = PKG / "04_captions"

VALIDATION = ROOT / "outputs" / "multidimensional_fire_activity_validation_pop1m"
MOBILITY = ROOT / "outputs" / "multidimensional_spatial_mobility_pop1m"
WUI = ROOT / "outputs" / "multidimensional_formal_wui_context_pop1m"
FUA = ROOT / "outputs" / "multidimensional_fua_context_pop1m"
POLICY = ROOT / "outputs" / "multidimensional_policy_synthetic_controls_pop1m"
GPP = ROOT / "outputs" / "multidimensional_gpp_selection_audit_pop1m"
FWI = (
    ROOT
    / "outputs"
    / "multidimensional_fwi_robustness_pop1m"
    / "completion"
)

COLORS = {
    "blue": "#79A7C5",
    "blue_dark": "#557F9E",
    "green": "#78A99B",
    "green_dark": "#4F8578",
    "coral": "#D98C78",
    "gold": "#D6B36C",
    "purple": "#9B93B8",
    "grey": "#C9CFD5",
    "grey_dark": "#7C8791",
    "grid": "#E9EDF0",
    "axis": "#46515B",
    "text": "#26323B",
}
FORMATS = ["png", "pdf", "svg", "tiff"]


def setup() -> None:
    CAPTIONS.mkdir(parents=True, exist_ok=True)
    for extension in FORMATS:
        (FIG / extension).mkdir(parents=True, exist_ok=True)
        (PANELS / extension).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.titlesize": 7.8,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "axes.linewidth": 0.55,
            "axes.edgecolor": COLORS["axis"],
            "axes.labelcolor": COLORS["text"],
            "text.color": COLORS["text"],
            "xtick.color": COLORS["axis"],
            "ytick.color": COLORS["axis"],
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.transparent": True,
            "savefig.facecolor": "none",
        }
    )


def frame(ax: plt.Axes, grid: str | None = "y") -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.55)
        spine.set_color(COLORS["axis"])
    if grid:
        ax.grid(axis=grid, color=COLORS["grid"], linewidth=0.45)
        ax.set_axisbelow(True)


def label(ax: plt.Axes, panel: str, title: str) -> None:
    ax.text(
        -0.12,
        1.06,
        panel.upper(),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color=COLORS["text"],
        clip_on=False,
    )
    ax.set_title(title, loc="left", fontweight="bold", pad=7)


def save(fig: plt.Figure, stem: str, independent: bool = False) -> None:
    base = PANELS if independent else FIG
    for extension in FORMATS:
        path = base / extension / f"{stem}.{extension}"
        kwargs = {"bbox_inches": "tight", "transparent": True}
        if extension in {"png", "tiff"}:
            kwargs["dpi"] = 400 if independent else 350
        fig.savefig(path, **kwargs)


def save_panels(fig: plt.Figure, axes: list[plt.Axes], stems: list[str]) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, stem in zip(axes, stems):
        bbox = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        for extension in FORMATS:
            path = PANELS / extension / f"{stem}.{extension}"
            kwargs = {
                "bbox_inches": bbox.expanded(1.03, 1.08),
                "transparent": True,
            }
            if extension in {"png", "tiff"}:
                kwargs["dpi"] = 400
            fig.savefig(path, **kwargs)


def figure_s1() -> tuple[str, list[str]]:
    sensitivity = pd.read_csv(
        VALIDATION / "multidimensional_metric_sensitivity_summary.csv"
    )
    ablation = pd.read_csv(
        VALIDATION / "multidimensional_metric_component_ablation.csv"
    )
    labels = ["Raw events", "10 km x 14 d", "Median duration"]
    dimensions = ["Extent", "Persistence", "Activity"]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)
    ax = axes[0]
    x = np.arange(len(sensitivity))
    ax.plot(x, sensitivity["temporal_auc"], "o-", color=COLORS["blue_dark"], label="Temporal AUC")
    ax.plot(x, sensitivity["jaccard_with_primary"], "s-", color=COLORS["green_dark"], label="Membership Jaccard")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.82, 1.01)
    ax.set_ylabel("Validation statistic")
    frame(ax)
    label(ax, "a", "One-component representation changes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)

    ax = axes[1]
    x = np.arange(len(ablation))
    ax.plot(x, ablation["viirs_density_ratio"], "o-", color=COLORS["coral"], label="VIIRS ratio")
    ax.plot(x, ablation["gfed_density_ratio"], "s-", color=COLORS["purple"], label="GFED ratio")
    ax.axhline(1, color=COLORS["grey_dark"], linewidth=0.7, linestyle="--")
    ax.set_xticks(x, dimensions)
    ax.set_ylabel("Later density ratio")
    frame(ax)
    label(ax, "b", "Single-attribute ablations")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)

    stem = "FigS1_multidimensional_metric_robustness_v1"
    panels = ["FigS1a_representation_sensitivity_v1", "FigS1b_component_ablation_v1"]
    save(fig, stem)
    save_panels(fig, list(axes), panels)
    plt.close(fig)
    return stem, panels


def clean_region(series: pd.Series) -> pd.Series:
    mapping = {
        "Australia and New Zealand": "Australia/NZ",
        "Central and Southern Asia": "Central/S Asia",
        "Eastern and South-Eastern Asia": "E/SE Asia",
        "Latin America and the Caribbean": "LAC",
        "Northern Africa and Western Asia": "N Africa/W Asia",
        "Sub-Saharan Africa": "Sub-Saharan Africa",
    }
    return series.astype(str).str.replace("\ufeff", "", regex=False).replace(mapping)


def figure_s2() -> tuple[str, list[str]]:
    temporal = pd.read_csv(
        VALIDATION / "multidimensional_temporal_leave_region_out.csv"
    )
    viirs = pd.read_csv(VALIDATION / "multidimensional_viirs_leave_region_out.csv")
    gfed = pd.read_csv(VALIDATION / "multidimensional_gfed_leave_region_out.csv")
    temporal["region"] = clean_region(temporal["left_out_region"])
    viirs["region"] = clean_region(viirs["left_out_region"])
    gfed["region"] = clean_region(gfed["left_out_region"])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)
    ax = axes[0]
    t = temporal.sort_values("auc")
    auc_floor = 0.70
    ax.barh(
        t["region"],
        t["auc"] - auc_floor,
        left=auc_floor,
        color=COLORS["blue"],
    )
    ax.axvline(0.75, color=COLORS["grey_dark"], linestyle="--", linewidth=0.8)
    ax.set_xlim(auc_floor, 0.98)
    ax.set_xlabel("Early-later AUC")
    frame(ax, "x")
    label(ax, "a", "Leave-one-region-out portability")

    ax = axes[1]
    merged = viirs[["region", "density_ratio"]].merge(
        gfed[["region", "density_ratio"]], on="region", suffixes=("_viirs", "_gfed")
    )
    y = np.arange(len(merged))
    ax.scatter(merged["density_ratio_viirs"], y + 0.12, color=COLORS["coral"], label="VIIRS")
    ax.scatter(merged["density_ratio_gfed"], y - 0.12, color=COLORS["purple"], marker="s", label="GFED")
    ax.axvline(1, color=COLORS["grey_dark"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y, merged["region"])
    ax.set_xlabel("Later density ratio")
    frame(ax, "x")
    label(ax, "b", "Leave-one-region-out consequences")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    stem = "FigS2_leave_region_out_validation_v1"
    panels = ["FigS2a_temporal_leave_region_v1", "FigS2b_external_leave_region_v1"]
    save(fig, stem)
    save_panels(fig, list(axes), panels)
    plt.close(fig)
    return stem, panels


def figure_s3() -> tuple[str, list[str]]:
    alternatives = pd.read_csv(FWI / "fwi_alternative_metric_models.csv")
    alternatives = alternatives[
        alternatives["sample"].eq("All")
        & alternatives["metric"].isin(
            ["fwi98_days_z", "fwi95_days_z", "fwi_p95_z", "dsr_mean_z"]
        )
    ].copy()
    metric_order = [
        "Local FWI98 days",
        "Local FWI95 days",
        "Annual FWI P95",
        "Mean DSR",
    ]
    alternatives = (
        alternatives.set_index("metric_label").reindex(metric_order).reset_index()
    )

    slopes = pd.read_csv(FWI / "fwi_pathway_interaction_slopes.csv")
    pathway_order = ["Cropland-managed", "Open vegetation", "Forest", "Other"]
    slopes = slopes.set_index("pathway").reindex(pathway_order).reset_index()

    coverage = pd.read_csv(FWI / "fwi_coverage_sensitivity.csv")
    coverage = coverage[
        coverage["sample"].isin(["All", "Cropland-managed", "Open vegetation", "Forest"])
    ].copy()

    inference = pd.read_csv(FWI / "fwi_covariance_year_sensitivity.csv")
    inference = inference[
        inference["estimator"].isin(
            [
                "Entity + year clustered",
                "Entity clustered",
                "Year clustered",
                "Driscoll-Kraay, bandwidth 3",
                "Leave-one-year-out jackknife",
            ]
        )
    ].copy()

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.7), constrained_layout=True)

    ax = axes[0, 0]
    y = np.arange(len(alternatives))
    ax.errorbar(
        alternatives["coefficient"] * 100,
        y,
        xerr=np.vstack(
            [
                (alternatives["coefficient"] - alternatives["ci_low"]) * 100,
                (alternatives["ci_high"] - alternatives["coefficient"]) * 100,
            ]
        ),
        fmt="o",
        color=COLORS["blue_dark"],
        capsize=2.4,
    )
    ax.axvline(0, color=COLORS["grey_dark"], linewidth=0.8)
    ax.set_yticks(y, metric_order)
    ax.invert_yaxis()
    ax.set_xlabel("Annual-elevation change (percentage points)")
    frame(ax, "x")
    label(ax, "a", "Locally calibrated weather expressions")

    ax = axes[0, 1]
    y = np.arange(len(slopes))
    pathway_colors = [
        COLORS["gold"],
        COLORS["green"],
        COLORS["blue"],
        COLORS["grey_dark"],
    ]
    for position, (_, row), color in zip(y, slopes.iterrows(), pathway_colors):
        ax.errorbar(
            row["coefficient"] * 100,
            position,
            xerr=np.array(
                [
                    [(row["coefficient"] - row["ci_low"]) * 100],
                    [(row["ci_high"] - row["coefficient"]) * 100],
                ]
            ),
            fmt="o",
            color=color,
            capsize=2.4,
        )
    ax.axvline(0, color=COLORS["grey_dark"], linewidth=0.8)
    ax.set_yticks(y, ["Cropland", "Open vegetation", "Forest", "Other"])
    ax.invert_yaxis()
    ax.set_xlabel("Change per robust SD of local FWI98 days\n(percentage points)")
    frame(ax, "x")
    label(ax, "b", "Formal pathway interaction")

    ax = axes[1, 0]
    samples = ["All", "Cropland-managed", "Open vegetation", "Forest"]
    short = ["All", "Cropland", "Open vegetation", "Forest"]
    y = np.arange(len(samples))
    for offset, contract, color, marker in [
        (-0.10, "All coverage", COLORS["grey_dark"], "s"),
        (0.10, ">=80%", COLORS["purple"], "o"),
    ]:
        data = coverage[coverage["coverage"].eq(contract)].set_index("sample").reindex(samples)
        ax.errorbar(
            data["coefficient"] * 100,
            y + offset,
            xerr=np.vstack(
                [
                    (data["coefficient"] - data["ci_low"]) * 100,
                    (data["ci_high"] - data["coefficient"]) * 100,
                ]
            ),
            fmt=marker,
            color=color,
            capsize=2.2,
            label=contract,
        )
    ax.axvline(0, color=COLORS["grey_dark"], linewidth=0.8)
    ax.set_yticks(y, short)
    ax.invert_yaxis()
    ax.set_xlabel("Change per robust SD of local FWI98 days\n(percentage points)")
    frame(ax, "x")
    label(ax, "c", "Land-support coverage sensitivity")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    ax = axes[1, 1]
    estimator_labels = [
        "Entity + year clustered",
        "Entity clustered",
        "Year clustered",
        "Driscoll-Kraay",
        "Leave-one-year-out",
    ]
    y = np.arange(len(inference))
    ax.errorbar(
        inference["coefficient"] * 100,
        y,
        xerr=np.vstack(
            [
                (inference["coefficient"] - inference["ci_low"]) * 100,
                (inference["ci_high"] - inference["coefficient"]) * 100,
            ]
        ),
        fmt="o",
        color=COLORS["blue_dark"],
        capsize=2.4,
    )
    ax.axvline(0, color=COLORS["grey_dark"], linewidth=0.8)
    ax.set_yticks(y, estimator_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Change per robust SD of local FWI98 days\n(percentage points)")
    frame(ax, "x")
    label(ax, "d", "Covariance and year-jackknife sensitivity")

    stem = "FigS3_fwi_annual_robustness_v1"
    panels = [
        "FigS3a_fwi_alternative_metrics_v1",
        "FigS3b_fwi_pathway_interaction_v1",
        "FigS3c_fwi_coverage_sensitivity_v1",
        "FigS3d_fwi_inference_sensitivity_v1",
    ]
    save(fig, stem)
    save_panels(fig, list(axes.ravel()), panels)
    plt.close(fig)
    return stem, panels


def figure_s4() -> tuple[str, list[str]]:
    scale = pd.read_csv(MOBILITY / "multiscale_spatial_mobility_summary.csv")
    null = pd.read_csv(MOBILITY / "within_zone_fire_extent_null_summary.csv").iloc[0]
    scale["km"] = scale["scale_m"] / 1000

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)
    ax = axes[0]
    ax.plot(scale["km"], scale["extent_weighted_repeated_cell_share"] * 100, "o-", color=COLORS["green_dark"], label="Repeated-cell extent")
    ax.plot(scale["km"], scale["median_early_late_jaccard"] * 100, "s-", color=COLORS["blue_dark"], label="Early-late Jaccard")
    ax.set_xticks(scale["km"])
    ax.set_xlabel("Grid size (km)")
    ax.set_ylabel("Share or similarity (%)")
    frame(ax)
    label(ax, "a", "Grid-scale sensitivity")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)

    ax = axes[1]
    values = [
        null["extent_weighted_observed_repeated_share"] * 100,
        null["extent_weighted_null_repeated_share"] * 100,
    ]
    y_floor = min(values) - 2.5
    bars = ax.bar(
        ["Observed", "Within-zone null"],
        np.asarray(values) - y_floor,
        bottom=y_floor,
        color=[COLORS["green"], COLORS["grey"]],
    )
    ax.set_ylabel("Repeated-cell mapped extent (%)")
    ax.set_ylim(y_floor, 100.8)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.18, f"{value:.1f}", ha="center", va="bottom")
    frame(ax)
    label(ax, "b", "Fixed-cell repetition test")

    stem = "FigS4_spatial_mobility_robustness_v1"
    panels = ["FigS4a_grid_scale_mobility_v1", "FigS4b_within_zone_null_v1"]
    save(fig, stem)
    save_panels(fig, list(axes), panels)
    plt.close(fig)
    return stem, panels


def figure_s5() -> tuple[str, list[str]]:
    wui = pd.read_csv(WUI / "wui_context_fire_extent_summary.csv")
    fua = pd.read_csv(FUA / "fua_threshold_fire_extent_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    ax = axes[0]
    order = [
        "Formal WUI-dominant",
        "Mixed WUI-working context",
        "Non-WUI working-landscape dominant",
        "No raster data",
    ]
    short = ["Formal WUI", "Mixed", "Non-WUI working", "No data"]
    w = wui.set_index("wui_overlap_context").reindex(order)
    ax.bar(short, w["fire_extent_share"] * 100, color=[COLORS["coral"], COLORS["gold"], COLORS["green"], COLORS["grey"]])
    ax.set_ylabel("Mapped fire extent (%)")
    ax.tick_params(axis="x", rotation=0)
    frame(ax)
    label(ax, "a", "Formal-WUI context")

    ax = axes[1]
    for classification, color, marker in [
        ("FUA-connected", COLORS["blue_dark"], "o"),
        ("FUA-external", COLORS["green_dark"], "s"),
        ("FUA-unmatched", COLORS["grey_dark"], "^"),
    ]:
        d = fua[fua["classification"] == classification].sort_values("threshold")
        ax.plot(d["threshold"] * 100, d["share_of_all_fire_extent"] * 100, marker=marker, color=color, label=classification)
    ax.set_xticks([25, 50, 75])
    ax.set_xlabel("Own-FUA overlap threshold (%)")
    ax.set_ylabel("Mapped fire extent (%)")
    ax.set_ylim(-5, 110)
    frame(ax)
    label(ax, "b", "Functional-urban-area context")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3)

    stem = "FigS5_wui_fua_context_sensitivity_v1"
    panels = ["FigS5a_wui_context_v1", "FigS5b_fua_thresholds_v1"]
    save(fig, stem)
    save_panels(fig, list(axes), panels)
    plt.close(fig)
    return stem, panels


def figure_s6() -> tuple[str, list[str]]:
    policy = pd.read_csv(POLICY / "policy_case_outcome_summary.csv")
    policy["supported"] = policy["interpretation_status"].eq("interpretable")
    cases = ["Nigeria 2011", "North India 2018", "NE China 2018", "Punjab, Pakistan 2020"]
    outcomes = ["MFAD", "Fire extent", "Activity units"]
    offsets = {"MFAD": -0.18, "Fire extent": 0.0, "Activity units": 0.18}
    colours = {"MFAD": COLORS["purple"], "Fire extent": COLORS["coral"], "Activity units": COLORS["blue_dark"]}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)
    ax = axes[0]
    for outcome in outcomes:
        d = policy[policy["outcome_name"] == outcome].set_index("case_label").reindex(cases)
        x = np.arange(len(cases)) + offsets[outcome]
        ax.scatter(x, d["normalized_pre_rmspe"], color=colours[outcome], label=outcome)
    ax.axhline(0.5, color=COLORS["grey_dark"], linestyle="--", linewidth=0.8, label="Support cutoff")
    ax.set_xticks(np.arange(len(cases)), ["Nigeria", "N India", "NE China", "Punjab"])
    ax.set_ylabel("Normalized pre-policy RMSPE")
    ax.set_ylim(0.15, 1.08)
    frame(ax)
    label(ax, "a", "Synthetic-control pre-fit")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=4)

    ax = axes[1]
    for outcome in outcomes:
        d = policy[policy["outcome_name"] == outcome].set_index("case_label").reindex(cases)
        y = np.arange(len(cases)) + offsets[outcome]
        for x_value, y_value, supported in zip(
            d["mean_post_gap_log1p_arle_density"], y, d["supported"]
        ):
            ax.scatter(
                x_value,
                y_value,
                facecolor=colours[outcome] if supported else "white",
                edgecolor=colours[outcome],
                marker="o",
                s=26,
            )
    ax.axvline(0, color=COLORS["grey_dark"], linewidth=0.8)
    ax.set_yticks(np.arange(len(cases)), cases)
    ax.set_xlabel("Mean post-anchor observed-minus-synthetic gap")
    frame(ax, "x")
    label(ax, "b", "Outcome support and direction")
    ax.text(0.99, 0.02, "Open marker: low support", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2)

    stem = "FigS6_policy_case_support_diagnostics_v1"
    panels = ["FigS6a_policy_prefit_v1", "FigS6b_policy_gap_support_v1"]
    save(fig, stem)
    save_panels(fig, list(axes), panels)
    plt.close(fig)
    return stem, panels


def figure_s7() -> tuple[str, list[str]]:
    gpp = pd.read_csv(GPP / "gpp_eligibility_contract_model_sensitivity.csv")
    gpp = gpp[gpp["outcome"] == "post_minus_pre_log_gpp_residual"].copy()
    labels = {
        "clean_3yr_baseline": "3-year clean",
        "clean_1yr_baseline": "1-year clean",
        "complete_observations_only": "Complete only",
    }
    gpp["label"] = gpp["eligibility_contract"].map(labels)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)
    ax = axes[0]
    bars = ax.bar(gpp["label"], gpp["candidate_share"] * 100, color=[COLORS["green"], COLORS["blue"], COLORS["grey"]])
    ax.set_ylabel("Eligible candidate events (%)")
    ax.set_ylim(0, 108)
    for bar, value in zip(bars, gpp["candidate_share"] * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}", ha="center", va="bottom")
    frame(ax)
    label(ax, "a", "Sample retained by baseline contract")

    ax = axes[1]
    y = np.arange(len(gpp))
    x = gpp["effect_percent"].to_numpy()
    lower = x - gpp["effect_ci_low_percent"].to_numpy()
    upper = gpp["effect_ci_high_percent"].to_numpy() - x
    ax.errorbar(x, y, xerr=np.vstack([lower, upper]), fmt="o", color=COLORS["purple"], capsize=2.5)
    ax.axvline(0, color=COLORS["grey_dark"], linewidth=0.8)
    ax.set_yticks(y, gpp["label"])
    ax.set_xlabel("Adjusted two-year annual-GPP contrast (%)")
    frame(ax, "x")
    label(ax, "b", "Eligibility-sensitive annual-GPP estimate")

    stem = "FigS7_gpp_selection_resolution_audit_v1"
    panels = ["FigS7a_gpp_candidate_retention_v1", "FigS7b_gpp_contract_sensitivity_v1"]
    save(fig, stem)
    save_panels(fig, list(axes), panels)
    plt.close(fig)
    return stem, panels


def main() -> None:
    setup()
    outputs = [
        figure_s1(),
        figure_s2(),
        figure_s3(),
        figure_s4(),
        figure_s5(),
        figure_s6(),
        figure_s7(),
    ]
    rows = []
    for composite, panels in outputs:
        rows.append({"type": "composite", "stem": composite})
        rows.extend({"type": "panel", "stem": panel} for panel in panels)
    pd.DataFrame(rows).to_csv(FIG / "supplementary_figure_manifest.csv", index=False)
    print(f"Created {len(outputs)} supplementary composites and 16 panels.")


if __name__ == "__main__":
    main()
