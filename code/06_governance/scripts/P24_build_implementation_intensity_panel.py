from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
REGISTRY = ROOT / "data" / "external" / "policy_implementation_intensity" / "policy_implementation_source_registry.csv"
TRAJECTORIES = ROOT / "outputs" / "strict_policy_synthetic_controls_pop1m" / "strict_policy_case_annual_trajectories.csv"
OUT = ROOT / "outputs" / "policy_implementation_intensity_panel"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
SOURCE = ROOT / "outputs" / "manuscript_ready_package" / "05_source_data" / "Policy_implementation_intensity"

COLORS = {
    "ink": "#34424D",
    "grid": "#E6E9EB",
    "observed": "#D07B70",
    "synthetic": "#7A8F9E",
    "Heilongjiang": "#6FA18A",
    "Jilin": "#D3A45F",
    "funding": "#80A7C3",
    "fire": "#C66F68",
}


def setup() -> None:
    for path in (OUT, TABLES, FIGURES, SOURCE):
        path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": 7.4,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "axes.edgecolor": COLORS["ink"],
            "axes.linewidth": 0.55,
            "savefig.transparent": True,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    registry = pd.read_csv(REGISTRY)
    required = {
        "case_id",
        "geography",
        "year_start",
        "year_end",
        "indicator_family",
        "indicator_name",
        "value",
        "unit",
        "status",
        "comparability_tier",
        "source_url",
    }
    missing = sorted(required.difference(registry.columns))
    if missing:
        raise ValueError(f"Implementation registry is missing columns: {missing}")
    if registry[list(required)].isna().any().any():
        raise ValueError("Implementation registry contains missing required fields")
    trajectories = pd.read_csv(TRAJECTORIES)
    trajectories = trajectories[trajectories["case_id"].isin(["india_crop_residue", "china_ne_straw_ban"])].copy()
    if trajectories.groupby("case_id")["year"].nunique().ne(22).any():
        raise ValueError("Expected 22 annual observations for each policy case")
    return registry, trajectories


def coverage_tables(registry: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    coverage = (
        registry.groupby(["case_id", "comparability_tier", "indicator_family"], as_index=False)
        .agg(records=("indicator_name", "size"), first_year=("year_start", "min"), last_year=("year_end", "max"))
        .sort_values(["case_id", "comparability_tier", "indicator_family"])
    )
    years = []
    for row in registry.itertuples(index=False):
        for year in range(int(row.year_start), int(row.year_end) + 1):
            years.append(
                {
                    "case_id": row.case_id,
                    "geography": row.geography,
                    "year": year,
                    "indicator_family": row.indicator_family,
                    "comparability_tier": row.comparability_tier,
                    "status": row.status,
                }
            )
    annual_coverage = pd.DataFrame(years).drop_duplicates()
    return coverage, annual_coverage


def outcome_change_table(trajectories: pd.DataFrame) -> pd.DataFrame:
    rows = []
    anchors = {"india_crop_residue": 2018, "china_ne_straw_ban": 2018}
    for case_id, group in trajectories.groupby("case_id"):
        group = group.sort_values("year")
        anchor = anchors[case_id]
        pre = group[group["year"].between(anchor - 5, anchor - 1)]
        post = group[group["year"].between(anchor + 1, 2023)]
        rows.append(
            {
                "case_id": case_id,
                "anchor_year": anchor,
                "pre_mean_observed": pre["observed"].mean(),
                "post_mean_observed": post["observed"].mean(),
                "pre_mean_gap": pre["gap"].mean(),
                "post_mean_gap": post["gap"].mean(),
                "observed_change_post_minus_pre": post["observed"].mean() - pre["observed"].mean(),
                "gap_change_post_minus_pre": post["gap"].mean() - pre["gap"].mean(),
                "interpretation": "descriptive only; legal anchor is not implementation dose",
            }
        )
    return pd.DataFrame(rows)


def draw_outcome(ax: plt.Axes, data: pd.DataFrame, title: str) -> None:
    ax.plot(data["year"], data["observed"], color=COLORS["observed"], marker="o", ms=3.0, lw=1.25, label="Observed")
    ax.plot(data["year"], data["synthetic"], color=COLORS["synthetic"], marker="o", ms=2.6, lw=1.0, label="Synthetic")
    ax.axvline(2018, color=COLORS["ink"], lw=0.8, ls="--", alpha=0.75)
    ax.text(2018.18, ax.get_ylim()[1], "programme / policy anchor", va="top", fontsize=6.2, color=COLORS["ink"])
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel("Annual log(1 + ARLE density)")
    ax.set_xlim(2012.5, 2023.5)
    ax.set_xticks(np.arange(2013, 2024, 2))
    ax.grid(axis="y", color=COLORS["grid"], lw=0.5)


def draw_india(ax: plt.Axes, registry: pd.DataFrame) -> None:
    up = registry[registry["case_id"].eq("india_crop_residue")]
    funds = up[(up["indicator_family"].eq("funding")) & (up["status"].str.startswith("realized_annual"))]
    fires = up[up["indicator_family"].eq("monitored_fire_outcome")]
    ax.bar(funds["year_start"] - 0.12, funds["value"], width=0.5, color=COLORS["funding"], label="UP annual CRM funds")
    ax.set_ylabel("Funds released (INR crore)")
    ax.set_xlim(2017.4, 2023.6)
    ax.set_xticks(np.arange(2018, 2024))
    ax.grid(axis="y", color=COLORS["grid"], lw=0.5)
    other = ax.twinx()
    other.plot(fires["year_start"], fires["value"], color=COLORS["fire"], marker="o", lw=1.2, label="UP-NCR seasonal fires")
    other.set_ylabel("UP-NCR fire counts (context only)")
    for row in fires.itertuples(index=False):
        other.annotate(f"{int(row.value)}", (row.year_start, row.value), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.2)
    ax.set_title("c  Uttar Pradesh implementation records\nare incomplete and spatially uneven", loc="left", fontweight="bold", pad=6)
    handles = ax.get_legend_handles_labels()[0] + other.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + other.get_legend_handles_labels()[1]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.4)


def draw_china(ax: plt.Axes, registry: pd.DataFrame) -> None:
    data = registry[
        registry["case_id"].eq("china_ne_straw_ban")
        & registry["indicator_family"].eq("residue_utilization")
        & registry["status"].str.startswith("realized")
    ].copy()
    markers = {"Heilongjiang": "o", "Jilin": "s"}
    for geography, group in data.groupby("geography"):
        group = group.sort_values(["year_start", "value"])
        ax.scatter(
            group["year_start"],
            group["value"],
            color=COLORS[geography],
            marker=markers[geography],
            s=24,
            label=geography,
            zorder=3,
        )
        if geography == "Heilongjiang":
            line = group.drop_duplicates("year_start", keep="last")
            ax.plot(line["year_start"], line["value"], color=COLORS[geography], lw=0.9, alpha=0.8)
    ax.axvline(2018, color=COLORS["ink"], lw=0.8, ls="--", alpha=0.75)
    ax.set_xlim(2017.4, 2023.6)
    ax.set_ylim(50, 101)
    ax.set_xticks(np.arange(2018, 2024))
    ax.set_ylabel("Reported straw utilization (%)")
    ax.grid(axis="y", color=COLORS["grid"], lw=0.5)
    ax.set_title("d  Province-level straw utilization rose\nunder non-identical definitions", loc="left", fontweight="bold", pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.4)
    ax.text(2020.05, 60.0, "Jilin 2020: 58% five-pathway\nvs 74.58% broader utilization", fontsize=6.1, color=COLORS["ink"])


def figure(registry: pd.DataFrame, trajectories: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25), constrained_layout=False)
    draw_outcome(axes[0, 0], trajectories[trajectories["case_id"].eq("india_crop_residue") & trajectories["year"].ge(2013)], "a  North India city-zone pressure")
    draw_outcome(axes[0, 1], trajectories[trajectories["case_id"].eq("china_ne_straw_ban") & trajectories["year"].ge(2013)], "b  Northeast China city-zone pressure")
    draw_india(axes[1, 0], registry)
    draw_china(axes[1, 1], registry)
    axes[0, 0].legend(loc="upper center", bbox_to_anchor=(1.06, -0.20), ncol=2, frameon=False, fontsize=6.4)
    axes[0, 1].legend().remove() if axes[0, 1].get_legend() else None
    for ax in axes.flat:
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    fig.subplots_adjust(left=0.09, right=0.93, top=0.95, bottom=0.13, hspace=0.62, wspace=0.40)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(FIGURES / f"policy_implementation_intensity_panel.{suffix}", dpi=600 if suffix == "png" else None, bbox_inches="tight", transparent=True)
    plt.close(fig)


def markdown_table(frame: pd.DataFrame) -> str:
    display = frame.fillna("").astype(str)
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.to_numpy().tolist()]
    return "\n".join([header, separator, *rows])


def report(registry: pd.DataFrame, coverage: pd.DataFrame, changes: pd.DataFrame) -> None:
    lines = [
        "# Policy implementation-intensity evidence panel",
        "",
        "## Scope",
        "",
        "This audit separates legal anchors from documented implementation. It retains raw indicators and their original units; no composite score, interpolation or causal regression is used.",
        "",
        "## Evidence coverage",
        "",
        markdown_table(coverage),
        "",
        "## Annual outcome contrast",
        "",
        markdown_table(changes.round(3)),
        "",
        "## Interpretation",
        "",
        "North India shows that programme resources accumulated after 2018, but the exact treated-city geography lacks a complete annual implementation series. UP-NCR fire counts are narrower than the analytical geography and therefore cannot validate the four-city outcome.",
        "",
        "Northeast China shows documented increases in straw utilization and strong official fire-control signals, yet the city-zone ARLE outcome did not fall one-to-one with those province-wide indicators. The contrast is scientifically useful because the measures answer different questions: province-wide utilization and official control-period fire counts do not directly measure recurrent above-reference pressure in the 4.8-50 km zones around Harbin, Changchun and Jilin City.",
        "",
        "The defensible manuscript conclusion is that policy enactment and even broad implementation statistics are insufficient treatment definitions for this outcome. Future evaluation must align implementation, pathway, season and city-source geography. The panel does not identify policy success or failure.",
        "",
        "## Data-quality cautions",
        "",
        "- Cumulative records are snapshots and must not be summed across releases.",
        "- Targets are not realized outcomes.",
        "- The two Jilin 2020 utilization values use different definitions and are intentionally retained rather than averaged.",
        "- UP-NCR seasonal fire counts do not cover the four treated analytical cities.",
        "- Official fire points and GFA events are different monitoring products and are not numerically interchangeable.",
        "",
        f"Registry records: {len(registry)}.",
    ]
    (OUT / "policy_implementation_intensity_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    setup()
    registry, trajectories = load_data()
    coverage, annual_coverage = coverage_tables(registry)
    changes = outcome_change_table(trajectories)
    registry.to_csv(TABLES / "implementation_indicator_registry.csv", index=False, encoding="utf-8-sig")
    coverage.to_csv(TABLES / "implementation_evidence_coverage.csv", index=False, encoding="utf-8-sig")
    annual_coverage.to_csv(TABLES / "implementation_annual_coverage.csv", index=False, encoding="utf-8-sig")
    changes.to_csv(TABLES / "policy_case_outcome_change_summary.csv", index=False, encoding="utf-8-sig")
    trajectories.to_csv(TABLES / "policy_case_annual_outcomes.csv", index=False, encoding="utf-8-sig")
    figure(registry, trajectories)
    report(registry, coverage, changes)
    for path in TABLES.glob("*.csv"):
        (SOURCE / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
