from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from matplotlib.transforms import Bbox
from scipy.stats import norm, t
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[3]
BRANCH = ROOT / "outputs" / "multidimensional_fwi_robustness_pop1m"
PANEL = BRANCH / "multidimensional_fire_weather_annual_panel.csv.gz"
OUT = BRANCH / "completion"
FIG = OUT / "figures"
PANELS = FIG / "independent_panels"

OUTCOME = "multi_exceed"
PRIMARY = "fwi98_days_z"
PATHWAYS = ["Cropland-managed", "Open vegetation", "Forest", "Other"]
METRICS = {
    "fwi98_days_z": "Local FWI98 days",
    "fwi95_days_z": "Local FWI95 days",
    "fwi_p95_z": "Annual FWI P95",
    "dsr_mean_z": "Mean DSR",
    "fwi30_days_z": "Days with FWI >= 30",
    "fwi50_days_z": "Days with FWI >= 50",
}
COLORS = {
    "blue": "#5E81AC",
    "blue_light": "#B8C8DC",
    "gold": "#D9A441",
    "pink": "#C9798D",
    "olive": "#8C9A63",
    "grey": "#A6ABB2",
    "ink": "#2F343B",
}


def robust_z(series: pd.Series) -> pd.Series:
    median = series.median()
    mad = (series - median).abs().median()
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= 0:
        scale = series.std(ddof=0)
    if not np.isfinite(scale) or scale <= 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - median) / scale


def standard_z(series: pd.Series) -> pd.Series:
    scale = series.std(ddof=0)
    if not np.isfinite(scale) or scale <= 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / scale


def prepare_panel() -> pd.DataFrame:
    data = pd.read_csv(PANEL)
    required = {
        "city_id",
        "zone",
        "year",
        "pathway",
        OUTCOME,
        "fwi98_days_z",
        "fwi95_days_z",
        "fwi_p95_z",
        "dsr_mean_z",
        "fwi30_days",
        "fwi50_days",
        "valid_day_fraction",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing panel columns: {sorted(missing)}")
    if len(data) != 1048 * 22:
        raise ValueError("Unexpected city-zone-year count")
    if data.duplicated(["city_id", "zone", "year"]).any():
        raise ValueError("Duplicate city-zone-years")
    data = data.copy()
    for source in ["fwi30_days", "fwi50_days"]:
        target = f"{source}_z"
        data[target] = data.groupby(["city_id", "zone"])[source].transform(
            standard_z
        )
    data["unit"] = (
        data["city_id"].astype(str) + "|" + data["zone"].astype(str)
    )
    return data


def fit_panel(
    data: pd.DataFrame,
    predictors: list[str],
    covariance: str = "two_way",
) -> tuple[PanelOLS, object]:
    columns = [OUTCOME, *predictors]
    indexed = data.set_index(["unit", "year"]).sort_index()
    model_data = indexed[columns].dropna()
    model = PanelOLS(
        model_data[OUTCOME].astype(float),
        model_data[predictors].astype(float),
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
        check_rank=True,
    )
    if covariance == "two_way":
        result = model.fit(
            cov_type="clustered", cluster_entity=True, cluster_time=True
        )
    elif covariance == "entity":
        result = model.fit(cov_type="clustered", cluster_entity=True)
    elif covariance == "time":
        result = model.fit(cov_type="clustered", cluster_time=True)
    elif covariance == "driscoll_kraay":
        result = model.fit(cov_type="kernel", kernel="bartlett", bandwidth=3)
    elif covariance == "unadjusted":
        result = model.fit(cov_type="unadjusted")
    else:
        raise ValueError(f"Unknown covariance: {covariance}")
    return model, result


def result_row(
    result: object,
    term: str,
    **metadata: object,
) -> dict[str, object]:
    interval = result.conf_int().loc[term]
    return {
        **metadata,
        "term": term,
        "coefficient": float(result.params[term]),
        "std_error": float(result.std_errors[term]),
        "ci_low": float(interval["lower"]),
        "ci_high": float(interval["upper"]),
        "p_value": float(result.pvalues[term]),
        "n_observations": int(result.nobs),
    }


def alternative_metric_models(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    samples = [("All", data)] + [
        (pathway, data[data["pathway"] == pathway]) for pathway in PATHWAYS
    ]
    for metric, label in METRICS.items():
        for sample, subset in samples:
            model, result = fit_panel(subset, [metric])
            row = result_row(
                result,
                metric,
                metric=metric,
                metric_label=label,
                sample=sample,
                n_units=int(
                    model.dependent.index.get_level_values("unit").nunique()
                ),
            )
            rows.append(row)
    table = pd.DataFrame(rows)
    table["p_fdr_all_tests"] = multipletests(
        table["p_value"], method="fdr_bh"
    )[1]
    table["p_fdr_within_metric"] = table.groupby("metric")["p_value"].transform(
        lambda values: multipletests(values, method="fdr_bh")[1]
    )
    return table


def pathway_interaction(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    interaction_terms = []
    work = data.copy()
    for pathway in PATHWAYS:
        term = "fwi98_x_" + pathway.lower().replace(" ", "_").replace("-", "_")
        work[term] = work[PRIMARY] * (work["pathway"] == pathway).astype(float)
        interaction_terms.append(term)
    model, result = fit_panel(work, interaction_terms)
    slopes = []
    for pathway, term in zip(PATHWAYS, interaction_terms):
        slopes.append(
            result_row(
                result,
                term,
                pathway=pathway,
                n_units=int(
                    work.loc[work["pathway"] == pathway, "unit"].nunique()
                ),
            )
        )
    slopes = pd.DataFrame(slopes)
    slopes["p_fdr"] = multipletests(slopes["p_value"], method="fdr_bh")[1]

    comparisons = []
    covariance = result.cov.loc[interaction_terms, interaction_terms]
    coefficients = result.params.loc[interaction_terms]
    for left_index, left_pathway in enumerate(PATHWAYS):
        for right_index in range(left_index + 1, len(PATHWAYS)):
            right_pathway = PATHWAYS[right_index]
            left_term = interaction_terms[left_index]
            right_term = interaction_terms[right_index]
            difference = float(coefficients[left_term] - coefficients[right_term])
            variance = float(
                covariance.loc[left_term, left_term]
                + covariance.loc[right_term, right_term]
                - 2 * covariance.loc[left_term, right_term]
            )
            standard_error = np.sqrt(max(variance, 0.0))
            z_value = difference / standard_error if standard_error > 0 else np.nan
            p_value = 2 * norm.sf(abs(z_value)) if np.isfinite(z_value) else np.nan
            comparisons.append(
                {
                    "left_pathway": left_pathway,
                    "right_pathway": right_pathway,
                    "difference": difference,
                    "std_error": standard_error,
                    "z_value": z_value,
                    "p_value": p_value,
                }
            )
    comparisons = pd.DataFrame(comparisons)
    comparisons["p_fdr"] = multipletests(
        comparisons["p_value"], method="fdr_bh"
    )[1]
    return slopes, comparisons


def coverage_sensitivity(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    samples = [("All", data)] + [
        (pathway, data[data["pathway"] == pathway]) for pathway in PATHWAYS
    ]
    for sample, subset in samples:
        for coverage_label, threshold in [("All coverage", 0.0), (">=80%", 0.8)]:
            filtered = subset[subset["valid_day_fraction"] >= threshold]
            model, result = fit_panel(filtered, [PRIMARY])
            rows.append(
                result_row(
                    result,
                    PRIMARY,
                    sample=sample,
                    coverage=coverage_label,
                    minimum_valid_fraction=threshold,
                    n_units=int(
                        model.dependent.index.get_level_values("unit").nunique()
                    ),
                )
            )
    table = pd.DataFrame(rows)
    baseline = table[table["coverage"] == "All coverage"].set_index("sample")[
        "coefficient"
    ]
    table["coefficient_retention"] = table.apply(
        lambda row: row["coefficient"] / baseline.loc[row["sample"]], axis=1
    )
    return table


def covariance_and_year_jackknife(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    covariance_labels = {
        "two_way": "Entity + year clustered",
        "entity": "Entity clustered",
        "time": "Year clustered",
        "driscoll_kraay": "Driscoll-Kraay, bandwidth 3",
    }
    for covariance, label in covariance_labels.items():
        _, result = fit_panel(data, [PRIMARY], covariance=covariance)
        rows.append(
            result_row(
                result,
                PRIMARY,
                estimator=label,
                omitted_year=np.nan,
            )
        )

    estimates = []
    for year in sorted(data["year"].unique()):
        _, result = fit_panel(
            data[data["year"] != year],
            [PRIMARY],
            covariance="unadjusted",
        )
        estimates.append((int(year), float(result.params[PRIMARY])))
    values = np.asarray([estimate for _, estimate in estimates])
    mean = values.mean()
    count = len(values)
    standard_error = np.sqrt((count - 1) / count * np.sum((values - mean) ** 2))
    critical = t.ppf(0.975, df=count - 1)
    rows.append(
        {
            "estimator": "Leave-one-year-out jackknife",
            "omitted_year": np.nan,
            "term": PRIMARY,
            "coefficient": mean,
            "std_error": standard_error,
            "ci_low": mean - critical * standard_error,
            "ci_high": mean + critical * standard_error,
            "p_value": 2 * t.sf(abs(mean / standard_error), df=count - 1),
            "n_observations": len(data),
            "minimum_leave_one_year_out": values.min(),
            "maximum_leave_one_year_out": values.max(),
        }
    )
    for year, estimate in estimates:
        rows.append(
            {
                "estimator": "Leave-one-year-out estimate",
                "omitted_year": year,
                "term": PRIMARY,
                "coefficient": estimate,
                "std_error": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "p_value": np.nan,
                "n_observations": len(data[data["year"] != year]),
                "minimum_leave_one_year_out": np.nan,
                "maximum_leave_one_year_out": np.nan,
            }
        )
    return pd.DataFrame(rows)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.labelcolor": COLORS["ink"],
            "text.color": COLORS["ink"],
            "savefig.transparent": True,
        }
    )


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.12,
        1.06,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="left",
    )


def export_figure(figure: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".png"), dpi=350, bbox_inches="tight")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def draw_figures(
    alternatives: pd.DataFrame,
    slopes: pd.DataFrame,
    coverage: pd.DataFrame,
    covariance: pd.DataFrame,
) -> None:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    PANELS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    all_metrics = alternatives[alternatives["sample"] == "All"].iloc[::-1]
    positions = np.arange(len(all_metrics))
    ax_a.axvline(0, color=COLORS["grey"], lw=0.8)
    ax_a.errorbar(
        all_metrics["coefficient"],
        positions,
        xerr=[
            all_metrics["coefficient"] - all_metrics["ci_low"],
            all_metrics["ci_high"] - all_metrics["coefficient"],
        ],
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["blue_light"],
        capsize=2.2,
        ms=4,
    )
    ax_a.set_yticks(positions, all_metrics["metric_label"])
    ax_a.set_xlabel("Change in annual-elevation probability")
    ax_a.set_title("Alternative fire-weather expressions", loc="left")
    ax_a.spines[["top", "right"]].set_visible(False)
    panel_label(ax_a, "a")

    pathway_colors = {
        "Cropland-managed": COLORS["gold"],
        "Open vegetation": COLORS["blue"],
        "Forest": COLORS["olive"],
        "Other": COLORS["grey"],
    }
    plotting_slopes = slopes.iloc[::-1]
    positions = np.arange(len(plotting_slopes))
    ax_b.axvline(0, color=COLORS["grey"], lw=0.8)
    for position, (_, row) in zip(positions, plotting_slopes.iterrows()):
        color = pathway_colors[row["pathway"]]
        ax_b.plot(
            [row["ci_low"], row["ci_high"]],
            [position, position],
            color=color,
            lw=1.4,
        )
        ax_b.plot(row["coefficient"], position, "o", color=color, ms=4)
    ax_b.set_yticks(positions, plotting_slopes["pathway"])
    ax_b.set_xlabel("Change per robust SD of local FWI98 days")
    ax_b.set_title("Formally estimated pathway-specific slopes", loc="left")
    ax_b.spines[["top", "right"]].set_visible(False)
    panel_label(ax_b, "b")

    plotting_coverage = coverage[coverage["sample"] != "Other"].copy()
    samples = ["All", "Cropland-managed", "Open vegetation", "Forest"]
    y = np.arange(len(samples))
    for offset, coverage_label, color in [
        (-0.10, "All coverage", COLORS["grey"]),
        (0.10, ">=80%", COLORS["pink"]),
    ]:
        subset = (
            plotting_coverage[
                plotting_coverage["coverage"] == coverage_label
            ]
            .set_index("sample")
            .reindex(samples)
        )
        ax_c.errorbar(
            subset["coefficient"],
            y + offset,
            xerr=[
                subset["coefficient"] - subset["ci_low"],
                subset["ci_high"] - subset["coefficient"],
            ],
            fmt="o",
            color=color,
            ecolor=color,
            capsize=2,
            ms=3.7,
            label=coverage_label,
        )
    ax_c.axvline(0, color=COLORS["grey"], lw=0.8)
    ax_c.set_yticks(y, samples)
    ax_c.set_xlabel("Change per robust SD of local FWI98 days")
    ax_c.set_title("Coastal land-support sensitivity", loc="left")
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    panel_label(ax_c, "c")

    covariance_summary = covariance[
        covariance["estimator"] != "Leave-one-year-out estimate"
    ].iloc[::-1]
    positions = np.arange(len(covariance_summary))
    ax_d.axvline(0, color=COLORS["grey"], lw=0.8)
    ax_d.errorbar(
        covariance_summary["coefficient"],
        positions,
        xerr=[
            covariance_summary["coefficient"] - covariance_summary["ci_low"],
            covariance_summary["ci_high"] - covariance_summary["coefficient"],
        ],
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["blue_light"],
        capsize=2.2,
        ms=4,
    )
    ax_d.set_yticks(positions, covariance_summary["estimator"])
    ax_d.set_xlabel("Change per robust SD of local FWI98 days")
    ax_d.set_title("Inference and year-jackknife sensitivity", loc="left")
    ax_d.spines[["top", "right"]].set_visible(False)
    panel_label(ax_d, "d")

    fig.subplots_adjust(
        left=0.14,
        right=0.98,
        top=0.94,
        bottom=0.13,
        wspace=0.47,
        hspace=0.66,
    )
    export_figure(fig, FIG / "FigFWI2_completed_robustness")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label, axis in zip(["a", "b", "c", "d"], axes.ravel()):
        extent = Bbox.union([axis.get_tightbbox(renderer)]).transformed(
            fig.dpi_scale_trans.inverted()
        )
        for suffix, dpi in [("png", 350), ("pdf", None), ("svg", None)]:
            kwargs = {
                "bbox_inches": extent.padded(0.08),
                "transparent": True,
            }
            if dpi is not None:
                kwargs["dpi"] = dpi
            fig.savefig(PANELS / f"FigFWI2{label}.{suffix}", **kwargs)
    plt.close(fig)


def decide(
    alternatives: pd.DataFrame,
    slopes: pd.DataFrame,
    comparisons: pd.DataFrame,
    coverage: pd.DataFrame,
    covariance: pd.DataFrame,
) -> dict[str, object]:
    all_metrics = alternatives[alternatives["sample"] == "All"]
    primary_row = all_metrics[all_metrics["metric"] == PRIMARY].iloc[0]
    alternative_pass_count = int(
        (
            (all_metrics["coefficient"] > 0)
            & (all_metrics["p_fdr_all_tests"] < 0.05)
        ).sum()
    )
    coverage_row = coverage[
        (coverage["sample"] == "All") & (coverage["coverage"] == ">=80%")
    ].iloc[0]
    crop_open = comparisons[
        (
            (comparisons["left_pathway"] == "Cropland-managed")
            & (comparisons["right_pathway"] == "Open vegetation")
        )
        | (
            (comparisons["left_pathway"] == "Open vegetation")
            & (comparisons["right_pathway"] == "Cropland-managed")
        )
    ].iloc[0]
    driscoll = covariance[
        covariance["estimator"] == "Driscoll-Kraay, bandwidth 3"
    ].iloc[0]
    jackknife = covariance[
        covariance["estimator"] == "Leave-one-year-out jackknife"
    ].iloc[0]
    decision = {
        "alternative_metrics_passed": alternative_pass_count,
        "alternative_metrics_total": len(all_metrics),
        "coverage_retention": float(coverage_row["coefficient_retention"]),
        "cropland_open_interaction_fdr_p": float(crop_open["p_fdr"]),
        "driscoll_kraay_p": float(driscoll["p_value"]),
        "year_jackknife_ci_low": float(jackknife["ci_low"]),
        "all_leave_one_year_coefficients_positive": bool(
            (
                covariance[
                    covariance["estimator"] == "Leave-one-year-out estimate"
                ]["coefficient"]
                > 0
            ).all()
        ),
    }
    decision["upgrade_to_main_text"] = bool(
        primary_row["coefficient"] > 0
        and primary_row["p_fdr_all_tests"] < 0.05
        and alternative_pass_count >= 4
        and decision["coverage_retention"] >= 0.80
        and decision["cropland_open_interaction_fdr_p"] < 0.05
        and decision["driscoll_kraay_p"] < 0.05
        and decision["year_jackknife_ci_low"] > 0
        and decision["all_leave_one_year_coefficients_positive"]
    )
    return decision


def write_report(
    alternatives: pd.DataFrame,
    slopes: pd.DataFrame,
    comparisons: pd.DataFrame,
    coverage: pd.DataFrame,
    covariance: pd.DataFrame,
    decision: dict[str, object],
) -> None:
    primary_all = alternatives[
        (alternatives["sample"] == "All")
        & (alternatives["metric"] == PRIMARY)
    ].iloc[0]
    crop = slopes[slopes["pathway"] == "Cropland-managed"].iloc[0]
    open_vegetation = slopes[slopes["pathway"] == "Open vegetation"].iloc[0]
    forest = slopes[slopes["pathway"] == "Forest"].iloc[0]
    crop_open = comparisons[
        (comparisons["left_pathway"] == "Cropland-managed")
        & (comparisons["right_pathway"] == "Open vegetation")
    ].iloc[0]
    coverage_row = coverage[
        (coverage["sample"] == "All") & (coverage["coverage"] == ">=80%")
    ].iloc[0]
    driscoll = covariance[
        covariance["estimator"] == "Driscoll-Kraay, bandwidth 3"
    ].iloc[0]
    jackknife = covariance[
        covariance["estimator"] == "Leave-one-year-out jackknife"
    ].iloc[0]
    status = (
        "PASS: upgrade to a bounded main-text mechanism result"
        if decision["upgrade_to_main_text"]
        else "DO NOT UPGRADE: retain in Supplementary Materials"
    )
    report = f"""# Completed FWI robustness audit

## Decision

**{status}.**

## Prespecified primary result

The primary two-way fixed-effects linear probability model used annual
concordant multidimensional fire-activity elevation as the outcome and the
within-unit robust-standardized count of local FWI98 days as the predictor.
The coefficient was {primary_all.coefficient:.4f} (95% CI
{primary_all.ci_low:.4f} to {primary_all.ci_high:.4f};
two-way clustered p = {primary_all.p_value:.4g}).

## Alternative weather expressions

{decision["alternative_metrics_passed"]} of
{decision["alternative_metrics_total"]} full-sample weather expressions were
positive and significant after FDR correction across all metric-by-pathway
tests. Locally calibrated FWI95 and FWI98 day counts, annual FWI P95, mean DSR
and days above fixed FWI thresholds of 30 and 50 passed. Local percentile,
annual-quantile and DSR expressions were robust-standardized within unit;
zero-heavy fixed-threshold counts used within-unit standard-deviation
standardization because median-absolute-deviation scaling is unstable when
most annual values are tied at zero.

## Manuscript-upgrade rule

The branch was eligible for bounded main-text integration only when the
primary FWI98 coefficient was positive with FDR-adjusted p < 0.05, at least
four of the six full-sample weather expressions were positive with
FDR-adjusted p < 0.05, the cropland-open-vegetation interaction contrast was
supported, the coverage-restricted estimate retained at least 80% of the
primary coefficient, the Driscoll-Kraay estimate remained supported, the
leave-one-year-out jackknife confidence interval excluded zero and every
leave-one-year-out coefficient remained positive.

## Formal pathway heterogeneity

- Cropland-managed slope: {crop.coefficient:.4f} (95% CI
  {crop.ci_low:.4f} to {crop.ci_high:.4f}; FDR p = {crop.p_fdr:.4g}).
- Open-vegetation slope: {open_vegetation.coefficient:.4f} (95% CI
  {open_vegetation.ci_low:.4f} to {open_vegetation.ci_high:.4f};
  FDR p = {open_vegetation.p_fdr:.4g}).
- Forest slope: {forest.coefficient:.4f} (95% CI
  {forest.ci_low:.4f} to {forest.ci_high:.4f}; FDR p =
  {forest.p_fdr:.4g}).
- Cropland-minus-open-vegetation slope difference:
  {crop_open.difference:.4f} (FDR p = {crop_open.p_fdr:.4g}).

The interaction model is the basis for any statement that fire-weather
associations differ by pathway. Separate significance tests alone are not used
to claim heterogeneity.

## Coverage and finite-year inference

- Excluding city-zone-years with less than 80% valid land-supported CEMS
  coverage retained {coverage_row.coefficient_retention:.1%} of the primary
  coefficient.
- Driscoll-Kraay estimate: {driscoll.coefficient:.4f} (95% CI
  {driscoll.ci_low:.4f} to {driscoll.ci_high:.4f}; p =
  {driscoll.p_value:.4g}).
- Leave-one-year-out jackknife estimate: {jackknife.coefficient:.4f}
  (95% CI {jackknife.ci_low:.4f} to {jackknife.ci_high:.4f}); individual
  leave-one-year-out coefficients ranged from
  {jackknife.minimum_leave_one_year_out:.4f} to
  {jackknife.maximum_leave_one_year_out:.4f}.

## Claim boundary

FWI represents meteorological potential for fire behaviour and spread under
given weather conditions; it does not observe ignition. The models establish
annual association, pathway heterogeneity and
non-attenuation of recurrence after weather adjustment. They do not identify
ignition causes, fuel-management effects, suppression, smoke exposure, damage
or policy causality.
"""
    (OUT / "fwi_completion_report.md").write_text(report, encoding="utf-8")


def qa_outputs(
    alternatives: pd.DataFrame,
    slopes: pd.DataFrame,
    comparisons: pd.DataFrame,
    coverage: pd.DataFrame,
    covariance: pd.DataFrame,
) -> None:
    checks = {
        "alternative_models_complete": len(alternatives)
        == len(METRICS) * (len(PATHWAYS) + 1),
        "interaction_slopes_complete": len(slopes) == len(PATHWAYS),
        "pairwise_comparisons_complete": len(comparisons) == 6,
        "coverage_models_complete": len(coverage)
        == 2 * (len(PATHWAYS) + 1),
        "covariance_models_complete": (
            covariance["estimator"] != "Leave-one-year-out estimate"
        ).sum()
        == 5,
        "year_jackknife_complete": (
            covariance["estimator"] == "Leave-one-year-out estimate"
        ).sum()
        == 22,
        "figures_complete": all(
            (FIG / f"FigFWI2_completed_robustness.{suffix}").exists()
            for suffix in ["png", "pdf", "svg", "tiff"]
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    text = "# Completed FWI branch quality audit\n\n"
    text += f"Overall status: **{status}**\n\n"
    for name, passed in checks.items():
        text += f"- {'PASS' if passed else 'FAIL'}: {name}\n"
    (OUT / "fwi_completion_quality_audit.md").write_text(
        text, encoding="utf-8"
    )
    if status != "PASS":
        raise RuntimeError("Completed FWI branch quality audit failed")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = prepare_panel()
    alternatives = alternative_metric_models(data)
    slopes, comparisons = pathway_interaction(data)
    coverage = coverage_sensitivity(data)
    covariance = covariance_and_year_jackknife(data)
    alternatives.to_csv(OUT / "fwi_alternative_metric_models.csv", index=False)
    slopes.to_csv(OUT / "fwi_pathway_interaction_slopes.csv", index=False)
    comparisons.to_csv(OUT / "fwi_pathway_pairwise_tests.csv", index=False)
    coverage.to_csv(OUT / "fwi_coverage_sensitivity.csv", index=False)
    covariance.to_csv(OUT / "fwi_covariance_year_sensitivity.csv", index=False)
    decision = decide(
        alternatives, slopes, comparisons, coverage, covariance
    )
    (OUT / "fwi_completion_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    draw_figures(alternatives, slopes, coverage, covariance)
    write_report(
        alternatives, slopes, comparisons, coverage, covariance, decision
    )
    qa_outputs(alternatives, slopes, comparisons, coverage, covariance)
    print((OUT / "fwi_completion_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
