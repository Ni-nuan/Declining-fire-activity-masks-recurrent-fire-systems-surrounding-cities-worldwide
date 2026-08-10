from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_style import SCI_COLORS, apply_sci_style, clean_axes


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "outputs" / "manuscript_ready_package"
OUT = ROOT / "outputs" / "policy_type_response_diagnostics_pop1m"
TABLE = OUT / "tables"
FIG = OUT / "figures"
READY_FIG = PACKAGE / "03_figures"
DOC = ROOT / "docs" / "policy_type_response_diagnostics.md"
REPORT = OUT / "policy_type_response_diagnostics_report.md"

AUDIT = ROOT / "outputs" / "policy_case_selection_transparency_audit_pop1m" / "tables" / "policy_case_selection_audit_registry.csv"
ANNUAL = ROOT / "outputs" / "policy_case_annual_trajectory_closure_pop1m" / "tables" / "policy_case_annual_trajectory_panel.csv"
MATCHED = ROOT / "outputs" / "policy_case_annual_trajectory_closure_pop1m" / "tables" / "policy_case_matched_annual_diagnostic_panel.csv"

YEAR_START = 2002
YEAR_END = 2023
PRIMARY_RESPONSE_TYPES = ["burning regulation / prohibition", "residue alternative management"]
CONTRAST_TYPES = ["planned fire / smoke-risk management", "planned fire / prevention management"]

TYPE_COLORS = {
    "burning regulation / prohibition": SCI_COLORS["blue"],
    "residue alternative management": SCI_COLORS["teal"],
    "governance-gap context": SCI_COLORS["orange"],
    "planned fire / smoke-risk management": SCI_COLORS["purple"],
    "planned fire / prevention management": SCI_COLORS["brown"],
    "post-period evidence opportunity": SCI_COLORS["gray"],
}


def ensure_dirs() -> None:
    for path in [OUT, TABLE, FIG, DOC.parent]:
        path.mkdir(parents=True, exist_ok=True)


def as_number(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def sen_slope(x: np.ndarray, y: np.ndarray) -> float:
    slopes: list[float] = []
    for i in range(len(x) - 1):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        valid = dx != 0
        slopes.extend((dy[valid] / dx[valid]).tolist())
    return float(np.median(slopes)) if slopes else np.nan


def mk_sen(frame: pd.DataFrame, metric: str, prefix: str) -> dict:
    series = frame[["year", metric]].replace([np.inf, -np.inf], np.nan).dropna().sort_values("year")
    if len(series) < 4:
        return {
            f"{prefix}_n_years": int(len(series)),
            f"{prefix}_{metric}_sen_slope_per_year": np.nan,
            f"{prefix}_{metric}_mk_p_value": np.nan,
            f"{prefix}_{metric}_trend_direction": "insufficient",
        }
    x = series["year"].to_numpy(dtype=float)
    y = series[metric].to_numpy(dtype=float)
    slope = sen_slope(x, y)
    _tau, p_value = kendalltau(x, y, nan_policy="omit")
    if pd.isna(slope) or pd.isna(p_value) or p_value >= 0.05:
        direction = "not_significant"
    elif slope > 0:
        direction = "increasing"
    elif slope < 0:
        direction = "decreasing"
    else:
        direction = "not_significant"
    return {
        f"{prefix}_n_years": int(len(series)),
        f"{prefix}_{metric}_sen_slope_per_year": float(slope),
        f"{prefix}_{metric}_mk_p_value": float(p_value),
        f"{prefix}_{metric}_trend_direction": direction,
    }


def safe_pct_change(post: float, pre: float) -> float:
    if pd.isna(pre) or abs(pre) < 1e-9:
        return np.nan
    return (post - pre) / abs(pre)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    audit = pd.read_csv(AUDIT)
    annual = pd.read_csv(ANNUAL)
    matched = pd.read_csv(MATCHED)
    audit = as_number(
        audit,
        [
            "policy_anchor_year",
            "total_reference_level_excess_index",
            "share_of_policy_registry_excess",
            "selection_transparency_score",
            "evidence_traceability_score",
        ],
    )
    annual = as_number(
        annual,
        [
            "year",
            "policy_anchor_year",
            "reference_level_excess_index",
            "relative_emission_pressure_index",
            "n_city_zones",
        ],
    )
    matched = as_number(
        matched,
        [
            "year",
            "policy_anchor_year",
            "mean_density_difference",
            "mean_relative_emission_pressure_difference",
            "mean_treated_density",
            "mean_control_density",
        ],
    )
    keep = [
        "case_id",
        "case_short_label",
        "case_region_name",
        "country",
        "policy_type_group",
        "manuscript_role",
        "policy_anchor_year",
        "anchor_timing_class",
        "total_reference_level_excess_index",
        "share_of_policy_registry_excess",
        "selection_transparency_score",
        "inclusion_decision",
        "source_url",
    ]
    annual = annual.merge(audit[keep], on="case_id", how="left", suffixes=("", "_audit"))
    matched = matched.merge(audit[keep], on="case_id", how="left", suffixes=("", "_audit"))
    for frame in [annual, matched]:
        if "policy_anchor_year_audit" in frame.columns:
            frame["policy_anchor_year"] = frame["policy_anchor_year"].where(
                frame["policy_anchor_year"].notna(), frame["policy_anchor_year_audit"]
            )
    return audit, annual, matched


def diagnostic_scope(row: pd.Series) -> str:
    if row["policy_type_group"] in PRIMARY_RESPONSE_TYPES and row["anchor_timing_class"] == "within annual study period":
        return "primary response diagnostic"
    if row["policy_type_group"] in CONTRAST_TYPES:
        return "contrast only: different policy objective"
    if row["anchor_timing_class"] == "post-period evidence":
        return "excluded: post-period evidence opportunity"
    if "without single anchor" in str(row["anchor_timing_class"]):
        return "context only: no single event anchor"
    return "supplementary diagnostic"


def response_gap_score(row: pd.Series) -> int:
    score = 0
    if row["post_mean_reference_level_excess_index"] > row["pre_mean_reference_level_excess_index"]:
        score += 1
    if row["post_reference_level_excess_index_sen_slope_per_year"] > 0:
        score += 1
    if row["full_reference_level_excess_index_trend_direction"] == "increasing":
        score += 1
    if row["post_mean_density_difference"] > row["pre_mean_density_difference"]:
        score += 1
    if row["full_matched_mean_density_difference_trend_direction"] == "increasing":
        score += 1
    return score


def add_response_components(diagnostics: pd.DataFrame) -> pd.DataFrame:
    out = diagnostics.copy()
    out["component_post_mean_excess_above_pre"] = (
        out["post_mean_reference_level_excess_index"] > out["pre_mean_reference_level_excess_index"]
    )
    out["component_post_excess_sen_positive"] = out["post_reference_level_excess_index_sen_slope_per_year"] > 0
    out["component_full_excess_trend_increasing"] = out["full_reference_level_excess_index_trend_direction"].eq(
        "increasing"
    )
    out["component_post_matched_difference_above_pre"] = np.where(
        out["post_mean_density_difference"].notna() & out["pre_mean_density_difference"].notna(),
        out["post_mean_density_difference"] > out["pre_mean_density_difference"],
        np.nan,
    )
    out["component_full_matched_difference_trend_increasing"] = np.where(
        out["full_matched_mean_density_difference_trend_direction"].notna(),
        out["full_matched_mean_density_difference_trend_direction"].eq("increasing"),
        np.nan,
    )
    return out


def response_class(row: pd.Series) -> str:
    scope = row["diagnostic_scope"]
    if not scope.startswith("primary"):
        return scope
    if row["response_gap_score"] >= 4:
        return "strong continued-pressure diagnostic"
    if row["response_gap_score"] >= 3:
        return "moderate continued-pressure diagnostic"
    if row["post_reference_level_excess_index_sen_slope_per_year"] < 0:
        return "post-anchor decline diagnostic"
    return "weak or mixed response diagnostic"


def make_case_diagnostics(audit: pd.DataFrame, annual: pd.DataFrame, matched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case in audit.itertuples():
        case_id = case.case_id
        anchor = case.policy_anchor_year
        sub = annual[annual["case_id"].eq(case_id)].sort_values("year").copy()
        msub = matched[matched["case_id"].eq(case_id)].sort_values("year").copy()
        row = {
            "case_id": case_id,
            "case_short_label": case.case_short_label,
            "case_region_name": case.case_region_name,
            "country": case.country,
            "policy_type_group": case.policy_type_group,
            "manuscript_role": case.manuscript_role,
            "policy_anchor_year": anchor,
            "anchor_timing_class": case.anchor_timing_class,
            "total_reference_level_excess_index": case.total_reference_level_excess_index,
            "share_of_policy_registry_excess": case.share_of_policy_registry_excess,
            "selection_transparency_score": case.selection_transparency_score,
            "diagnostic_scope": diagnostic_scope(pd.Series(case._asdict())),
        }
        if pd.isna(anchor):
            row.update(
                {
                    "pre_n_years": np.nan,
                    "post_n_years": np.nan,
                    "pre_mean_reference_level_excess_index": np.nan,
                    "post_mean_reference_level_excess_index": np.nan,
                    "post_minus_pre_mean_reference_level_excess_index": np.nan,
                    "post_pre_pct_change_reference_level_excess_index": np.nan,
                    "pre_mean_density_difference": np.nan,
                    "post_mean_density_difference": np.nan,
                    "post_minus_pre_mean_density_difference": np.nan,
                }
            )
        else:
            pre = sub[sub["year"].lt(anchor)]
            post = sub[sub["year"].ge(anchor)]
            mpre = msub[msub["year"].lt(anchor)]
            mpost = msub[msub["year"].ge(anchor)]
            pre_mean = pre["reference_level_excess_index"].mean()
            post_mean = post["reference_level_excess_index"].mean()
            pre_match = mpre["mean_density_difference"].mean()
            post_match = mpost["mean_density_difference"].mean()
            row.update(
                {
                    "pre_n_years": int(pre["year"].nunique()),
                    "post_n_years": int(post["year"].nunique()),
                    "pre_mean_reference_level_excess_index": pre_mean,
                    "post_mean_reference_level_excess_index": post_mean,
                    "post_minus_pre_mean_reference_level_excess_index": post_mean - pre_mean,
                    "post_pre_pct_change_reference_level_excess_index": safe_pct_change(post_mean, pre_mean),
                    "pre_mean_density_difference": pre_match,
                    "post_mean_density_difference": post_match,
                    "post_minus_pre_mean_density_difference": post_match - pre_match,
                }
            )
            row.update(mk_sen(pre, "reference_level_excess_index", "pre"))
            row.update(mk_sen(post, "reference_level_excess_index", "post"))
            row.update(mk_sen(sub, "reference_level_excess_index", "full"))
            row.update(mk_sen(mpre, "mean_density_difference", "pre_matched"))
            row.update(mk_sen(mpost, "mean_density_difference", "post_matched"))
            row.update(mk_sen(msub, "mean_density_difference", "full_matched"))
            row["slope_change_post_minus_pre_reference_level_excess_index"] = (
                row.get("post_reference_level_excess_index_sen_slope_per_year", np.nan)
                - row.get("pre_reference_level_excess_index_sen_slope_per_year", np.nan)
            )
            row["slope_change_post_minus_pre_mean_density_difference"] = (
                row.get("post_matched_mean_density_difference_sen_slope_per_year", np.nan)
                - row.get("pre_matched_mean_density_difference_sen_slope_per_year", np.nan)
            )
        rows.append(row)
    diagnostics = pd.DataFrame(rows)
    diagnostics = add_response_components(diagnostics)
    diagnostics["response_gap_score"] = diagnostics.apply(response_gap_score, axis=1)
    diagnostics["policy_response_pattern"] = diagnostics.apply(response_class, axis=1)
    return diagnostics.sort_values(
        ["diagnostic_scope", "policy_type_group", "share_of_policy_registry_excess"],
        ascending=[True, True, False],
    )


def make_event_time_panel(diagnostics: pd.DataFrame, annual: pd.DataFrame, matched: pd.DataFrame) -> pd.DataFrame:
    eligible = diagnostics[diagnostics["policy_anchor_year"].notna()][
        [
            "case_id",
            "case_short_label",
            "policy_type_group",
            "manuscript_role",
            "diagnostic_scope",
            "policy_anchor_year",
            "pre_mean_reference_level_excess_index",
            "pre_mean_density_difference",
        ]
    ].copy()
    panel = annual.merge(eligible, on="case_id", how="inner", suffixes=("", "_diag"))
    matched_keep = matched[
        ["case_id", "year", "mean_density_difference", "mean_relative_emission_pressure_difference"]
    ].copy()
    panel = panel.merge(matched_keep, on=["case_id", "year"], how="left")
    panel["event_time_year"] = panel["year"] - panel["policy_anchor_year_diag"]
    panel["reference_level_excess_anomaly_vs_pre_mean"] = (
        panel["reference_level_excess_index"] - panel["pre_mean_reference_level_excess_index"]
    )
    panel["density_difference_anomaly_vs_pre_mean"] = (
        panel["mean_density_difference"] - panel["pre_mean_density_difference"]
    )
    panel["reference_level_excess_ratio_to_pre_mean"] = np.where(
        panel["pre_mean_reference_level_excess_index"].abs() > 1e-9,
        panel["reference_level_excess_index"] / panel["pre_mean_reference_level_excess_index"],
        np.nan,
    )
    return panel


def make_type_summary(diagnostics: pd.DataFrame, event_panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy_type, sub in diagnostics.groupby("policy_type_group"):
        primary = sub[sub["diagnostic_scope"].eq("primary response diagnostic")]
        response_base = primary if not primary.empty else sub
        total_excess = sub["total_reference_level_excess_index"].sum()
        row = {
            "policy_type_group": policy_type,
            "n_cases": int(len(sub)),
            "n_primary_response_cases": int(len(primary)),
            "cases": "; ".join(sub["case_short_label"].dropna().astype(str)),
            "cumulative_reference_level_excess_index": total_excess,
            "share_of_policy_registry_excess": sub["share_of_policy_registry_excess"].sum(),
            "mean_response_gap_score": response_base["response_gap_score"].mean(),
            "n_strong_or_moderate_continued_pressure": int(
                response_base["policy_response_pattern"].isin(
                    ["strong continued-pressure diagnostic", "moderate continued-pressure diagnostic"]
                ).sum()
            ),
            "weighted_post_minus_pre_mean_reference_level_excess_index": np.average(
                response_base["post_minus_pre_mean_reference_level_excess_index"].fillna(0),
                weights=response_base["total_reference_level_excess_index"].clip(lower=1),
            ),
            "weighted_post_minus_pre_mean_density_difference": np.average(
                response_base["post_minus_pre_mean_density_difference"].fillna(0),
                weights=response_base["total_reference_level_excess_index"].clip(lower=1),
            ),
        }
        ep = event_panel[event_panel["policy_type_group"].eq(policy_type)]
        post = ep[ep["event_time_year"].ge(0)]
        row["event_time_post_mean_reference_level_excess_anomaly"] = post[
            "reference_level_excess_anomaly_vs_pre_mean"
        ].mean()
        row["event_time_post_mean_density_difference_anomaly"] = post[
            "density_difference_anomaly_vs_pre_mean"
        ].mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("share_of_policy_registry_excess", ascending=False)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.08,
        1.05,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color="#111111",
    )


def plot_response(diagnostics: pd.DataFrame, event_panel: pd.DataFrame, type_summary: pd.DataFrame) -> None:
    apply_sci_style()
    plt.rcParams.update(
        {
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.0))

    ax = axes[0, 0]
    plot_types = type_summary[type_summary["policy_type_group"].isin(PRIMARY_RESPONSE_TYPES)].copy()
    plot_types = plot_types.sort_values("share_of_policy_registry_excess")
    y = np.arange(len(plot_types))
    bars = ax.barh(
        y,
        plot_types["share_of_policy_registry_excess"] * 100,
        color=[TYPE_COLORS[t] for t in plot_types["policy_type_group"]],
        alpha=0.9,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(["\n".join(textwrap.wrap(v, 28)) for v in plot_types["policy_type_group"]])
    for bar, row in zip(bars, plot_types.itertuples()):
        ax.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"RGS={row.mean_response_gap_score:.1f}; cases={int(row.n_primary_response_cases)}",
            va="center",
            fontsize=7.2,
        )
    ax.set_xlim(0, max(100, (plot_types["share_of_policy_registry_excess"] * 100).max() + 20))
    ax.set_xlabel("Share of policy-registry cumulative excess (%)")
    ax.set_title("Primary policy types selected for response diagnostics", pad=7)
    clean_axes(ax)
    add_panel_label(ax, "A")

    ax = axes[0, 1]
    event_primary = event_panel[event_panel["policy_type_group"].isin(PRIMARY_RESPONSE_TYPES)].copy()
    event_primary = event_primary[event_primary["event_time_year"].between(-8, 5)]
    for policy_type, sub in event_primary.groupby("policy_type_group"):
        grouped = (
            sub.groupby("event_time_year", as_index=False)
            .agg(mean_anomaly=("reference_level_excess_anomaly_vs_pre_mean", "mean"))
            .sort_values("event_time_year")
        )
        ax.plot(
            grouped["event_time_year"],
            grouped["mean_anomaly"],
            color=TYPE_COLORS.get(policy_type, SCI_COLORS["gray"]),
            linewidth=2.4,
            marker="o",
            markersize=3.2,
            label=policy_type,
        )
    ax.axvline(0, color="#333333", linestyle="--", linewidth=0.9)
    ax.axhline(0, color="#555555", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Years relative to policy/context anchor")
    ax.set_ylabel("Reference-level excess anomaly vs pre-anchor mean")
    ax.set_title("Event-time diagnostic around policy anchors", pad=7)
    ax.legend(loc="upper left", frameon=False)
    clean_axes(ax)
    add_panel_label(ax, "B")

    ax = axes[1, 0]
    case_plot = diagnostics[diagnostics["diagnostic_scope"].eq("primary response diagnostic")].copy()
    case_plot = case_plot.sort_values(["policy_type_group", "share_of_policy_registry_excess"], ascending=[True, False])
    component_cols = [
        "component_post_mean_excess_above_pre",
        "component_post_excess_sen_positive",
        "component_full_excess_trend_increasing",
        "component_post_matched_difference_above_pre",
        "component_full_matched_difference_trend_increasing",
    ]
    component_labels = [
        "post mean\n> pre",
        "post Sen\n> 0",
        "full trend\nincreases",
        "matched post\n> pre",
        "matched trend\nincreases",
    ]
    matrix = case_plot[component_cols].astype("float").to_numpy()
    masked = np.ma.masked_invalid(matrix)
    cmap = matplotlib.colors.ListedColormap(["#F3F4F6", SCI_COLORS["teal"]])
    cmap.set_bad("#D1D5DB")
    ax.imshow(masked, aspect="auto", vmin=0, vmax=1, cmap=cmap)
    ax.set_xticks(np.arange(len(component_labels)))
    ax.set_xticklabels(component_labels, fontsize=7.2)
    ax.set_yticks(np.arange(len(case_plot)))
    ax.set_yticklabels(
        [
            f"{row.case_short_label} ({int(row.response_gap_score)}/5)"
            for row in case_plot.itertuples()
        ],
        fontsize=7.2,
    )
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if pd.isna(value):
                label = "NA"
            else:
                label = "yes" if value >= 0.5 else "no"
            ax.text(j, i, label, ha="center", va="center", fontsize=6.6, color="#111111")
    ax.set_title("Response-gap score components", pad=7)
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    add_panel_label(ax, "C")

    ax = axes[1, 1]
    case_plot = case_plot[case_plot["post_minus_pre_mean_density_difference"].notna()].sort_values(
        "post_minus_pre_mean_density_difference"
    )
    y = np.arange(len(case_plot))
    colors = [TYPE_COLORS[t] for t in case_plot["policy_type_group"]]
    ax.barh(y, case_plot["post_minus_pre_mean_density_difference"], color=colors, alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(case_plot["case_short_label"])
    for i, row in enumerate(case_plot.itertuples()):
        ax.text(
            row.post_minus_pre_mean_density_difference + (1.0 if row.post_minus_pre_mean_density_difference >= 0 else -1.0),
            i,
            f"RGS={int(row.response_gap_score)}",
            va="center",
            ha="left" if row.post_minus_pre_mean_density_difference >= 0 else "right",
            fontsize=7.2,
        )
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Post-minus-pre matched-control density difference")
    ax.set_title("Matched-control diagnostic after policy anchors", pad=7)
    clean_axes(ax, grid_axis="x")
    add_panel_label(ax, "D")

    fig.suptitle("Policy-type response diagnostics under transparent case selection", fontsize=10.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.89, bottom=0.08, wspace=0.30, hspace=0.38)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIG / f"policy_type_response_diagnostics.{ext}", dpi=600, transparent=True)
    for ext in ["png", "pdf", "svg", "tiff"]:
        out_dir = READY_FIG / ext
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"FigS2_policy_type_response_diagnostics.{ext}", dpi=600, transparent=True)
    plt.close(fig)


def write_outputs(diagnostics: pd.DataFrame, event_panel: pd.DataFrame, type_summary: pd.DataFrame) -> None:
    diagnostics.to_csv(TABLE / "policy_response_case_diagnostics.csv", index=False, encoding="utf-8-sig")
    event_panel.to_csv(TABLE / "policy_response_event_time_panel.csv", index=False, encoding="utf-8-sig")
    type_summary.to_csv(TABLE / "policy_response_type_summary.csv", index=False, encoding="utf-8-sig")
    method = pd.DataFrame(
        [
            {
                "component": "policy-response diagnostic",
                "definition": "Annual descriptive comparison of post-anchor pressure patterns within registered policy-context cases.",
                "boundary": "Not a causal policy-effect estimate.",
            },
            {
                "component": "pre-anchor period",
                "definition": "Years before the policy/context anchor year.",
                "boundary": "Used as descriptive baseline only.",
            },
            {
                "component": "post-anchor period",
                "definition": "Anchor year and later years within 2002-2023.",
                "boundary": "Includes anchor year to retain at least four annual observations for 2020 anchors.",
            },
            {
                "component": "response-gap score",
                "definition": "0-5 diagnostic count: post mean excess higher than pre; post excess slope positive; full annual excess trend increasing; post matched density difference higher than pre; full matched difference trend increasing.",
                "boundary": "Transparent summary score, not a statistical test or causal effect size.",
            },
        ]
    )
    method.to_csv(TABLE / "policy_response_method_definitions.csv", index=False, encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(TABLE / "policy_type_response_diagnostics_workbook.xlsx") as writer:
            diagnostics.to_excel(writer, sheet_name="case_diagnostics", index=False)
            type_summary.to_excel(writer, sheet_name="type_summary", index=False)
            event_panel.to_excel(writer, sheet_name="event_time_panel", index=False)
            method.to_excel(writer, sheet_name="method", index=False)
    except Exception as exc:
        (OUT / "xlsx_export_skipped.txt").write_text(str(exc), encoding="utf-8")


def fmt(value: float, digits: int = 2) -> str:
    if pd.isna(value):
        return "NA"
    return f"{value:.{digits}f}"


def write_report(diagnostics: pd.DataFrame, type_summary: pd.DataFrame) -> None:
    primary = diagnostics[diagnostics["diagnostic_scope"].eq("primary response diagnostic")].copy()
    primary_share = primary["share_of_policy_registry_excess"].sum()
    type_lines = "\n".join(
        [
            (
                f"- {row.policy_type_group}: {int(row.n_primary_response_cases)} primary cases "
                f"({row.cases}), share = {row.share_of_policy_registry_excess * 100:.1f}%, "
                f"mean response-gap score = {row.mean_response_gap_score:.1f}, "
                f"weighted post-minus-pre excess = {row.weighted_post_minus_pre_mean_reference_level_excess_index:.1f}."
            )
            for row in type_summary[type_summary["policy_type_group"].isin(PRIMARY_RESPONSE_TYPES)].itertuples()
        ]
    )
    case_lines = "\n".join(
        [
            (
                f"- {row.case_short_label}: {row.policy_type_group}; post-minus-pre excess mean = "
                f"{fmt(row.post_minus_pre_mean_reference_level_excess_index, 1)}, "
                f"post-minus-pre matched density difference = {fmt(row.post_minus_pre_mean_density_difference, 2)}, "
                f"response-gap score = {int(row.response_gap_score)}/5; {row.policy_response_pattern}."
            )
            for row in primary.sort_values("share_of_policy_registry_excess", ascending=False).itertuples()
        ]
    )
    text = f"""# Policy-Type Response Diagnostics

## Purpose

This analysis quantifies policy-response patterns after the case-selection transparency audit. It compares policy/context types using the same annual 2002-2023 scale as the main analysis.

## Method Boundary

The output is a **policy-response diagnostic**, not a causal policy-effect estimate. Policy anchors are used to align annual trajectories descriptively. Matched controls are used as diagnostics, not as a formal counterfactual identification strategy.

Post-anchor period is defined as the anchor year and later years within 2002-2023. This keeps 2020-anchor cases evaluable with four annual observations.

## Main Diagnostic Result

Primary policy-response cases include burning regulation/prohibition and residue alternative management. Together they cover {len(primary)} cases and {primary_share * 100:.1f}% of policy-registry cumulative reference-level excess.

{type_lines}

## Case-Level Patterns

{case_lines}

## Interpretation

The two dominant policy types both show continued above-reference pressure in the registered city-edge systems. The strongest wording is therefore not "these policies failed", but rather: **under both prohibition/regulation and residue-management policy contexts, the selected city-edge systems retain elevated or increasing annual pressure, indicating potential implementation gaps, coverage gaps, or behavioral-transition constraints at urban edges.**

## Outputs

- Figure: `outputs/policy_type_response_diagnostics_pop1m/figures/policy_type_response_diagnostics.png`
- Case diagnostics: `outputs/policy_type_response_diagnostics_pop1m/tables/policy_response_case_diagnostics.csv`
- Policy-type summary: `outputs/policy_type_response_diagnostics_pop1m/tables/policy_response_type_summary.csv`
- Event-time panel: `outputs/policy_type_response_diagnostics_pop1m/tables/policy_response_event_time_panel.csv`
- Method definitions: `outputs/policy_type_response_diagnostics_pop1m/tables/policy_response_method_definitions.csv`
"""
    DOC.write_text(text, encoding="utf-8")
    REPORT.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    audit, annual, matched = load_inputs()
    diagnostics = make_case_diagnostics(audit, annual, matched)
    event_panel = make_event_time_panel(diagnostics, annual, matched)
    type_summary = make_type_summary(diagnostics, event_panel)
    write_outputs(diagnostics, event_panel, type_summary)
    plot_response(diagnostics, event_panel, type_summary)
    write_report(diagnostics, type_summary)
    print(f"Wrote diagnostics: {TABLE / 'policy_response_case_diagnostics.csv'}")
    print(f"Wrote figure: {FIG / 'policy_type_response_diagnostics.png'}")
    print(f"Wrote report: {DOC}")


if __name__ == "__main__":
    main()
