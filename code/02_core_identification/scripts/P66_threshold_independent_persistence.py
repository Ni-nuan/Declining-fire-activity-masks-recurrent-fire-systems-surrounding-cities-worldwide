from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[3]
PNAS = ROOT / "outputs" / "pnas_submission_package"
INPUT = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_annual_panel.csv.gz"
)
UNITS = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_recurrence_units.csv"
)
VIIRS = (
    ROOT
    / "outputs"
    / "independent_viirs_validation_pop1m"
    / "viirs_city_zone_annual_analysis_panel.parquet"
)
GFED = (
    ROOT
    / "outputs"
    / "gfed5_recurrent_carbon_accounting_pop1m"
    / "outer_zone_gfed5_monthly_2002_2022.parquet"
)
OUT = PNAS / "07_upgrade_experiments" / "01_threshold_independent_persistence"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

ATTRIBUTES = {
    "extent": ("extent_density", "extent_reference"),
    "persistence": ("persistence_density", "persistence_reference"),
    "activity": ("activity_density", "activity_reference"),
}
PERIODS = {
    "full_2002_2023": (2002, 2023),
    "early11_2002_2012": (2002, 2012),
    "late11_2013_2023": (2013, 2023),
    "early10_2002_2011": (2002, 2011),
}
SEED = 20260727
N_BOOT = 3000
COLORS = {
    "blue": "#5B8DB8",
    "green": "#77A89A",
    "coral": "#D98770",
    "gold": "#D7B46A",
    "gray": "#7C8793",
}


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "pdf", "svg", "tiff"]:
        (FIGURES / extension).mkdir(parents=True, exist_ok=True)


def load_panel() -> pd.DataFrame:
    panel = pd.read_csv(INPUT)
    if len(panel) != 23_056:
        raise ValueError(f"Expected 23,056 annual records, found {len(panel):,}")
    panel["unit_id"] = (
        panel["city_id"].astype(str) + "|" + panel["zone"].astype(str)
    )
    if panel["unit_id"].nunique() != 1_048:
        raise ValueError("Unexpected number of city-zone units")
    return panel


def empirical_bayes_effect(
    panel: pd.DataFrame,
    observed: str,
    reference: str,
    start_year: int,
    end_year: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    data = panel.loc[panel["year"].between(start_year, end_year)].copy()
    data["log_contrast"] = np.log1p(data[observed].clip(lower=0)) - np.log1p(
        data[reference].clip(lower=0)
    )
    data["year_adjusted"] = data["log_contrast"] - data.groupby("year")[
        "log_contrast"
    ].transform("mean")
    grouped = (
        data.groupby(
            ["unit_id", "city_id", "city_name", "country", "region", "zone"],
            as_index=False,
        )
        .agg(
            raw_effect=("year_adjusted", "mean"),
            within_variance=("year_adjusted", "var"),
            n_years=("year_adjusted", "size"),
        )
        .fillna({"within_variance": 0.0})
    )
    grouped["sampling_variance"] = grouped["within_variance"] / grouped["n_years"]
    grand_mean = float(grouped["raw_effect"].mean())
    between_observed = float(grouped["raw_effect"].var(ddof=1))
    mean_sampling = float(grouped["sampling_variance"].mean())
    tau2 = max(between_observed - mean_sampling, 1e-12)
    grouped["shrinkage"] = tau2 / (tau2 + grouped["sampling_variance"])
    grouped["eb_effect"] = grand_mean + grouped["shrinkage"] * (
        grouped["raw_effect"] - grand_mean
    )
    standard_deviation = float(grouped["eb_effect"].std(ddof=1))
    grouped["standardized_effect"] = (
        grouped["eb_effect"] - grouped["eb_effect"].mean()
    ) / standard_deviation
    diagnostics = {
        "start_year": start_year,
        "end_year": end_year,
        "n_units": len(grouped),
        "grand_mean": grand_mean,
        "between_observed_variance": between_observed,
        "mean_sampling_variance": mean_sampling,
        "estimated_between_unit_variance": tau2,
        "mean_shrinkage": float(grouped["shrinkage"].mean()),
        "min_shrinkage": float(grouped["shrinkage"].min()),
        "max_shrinkage": float(grouped["shrinkage"].max()),
    }
    return grouped, diagnostics


def build_scores(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_frames = []
    diagnostics = []
    for period, (start_year, end_year) in PERIODS.items():
        merged = None
        for attribute, (observed, reference) in ATTRIBUTES.items():
            effects, audit = empirical_bayes_effect(
                panel, observed, reference, start_year, end_year
            )
            diagnostics.append(
                {"period": period, "attribute": attribute, **audit}
            )
            keep = [
                "unit_id",
                "city_id",
                "city_name",
                "country",
                "region",
                "zone",
                "raw_effect",
                "eb_effect",
                "standardized_effect",
                "shrinkage",
            ]
            effects = effects[keep].rename(
                columns={
                    "raw_effect": f"{attribute}_raw_effect",
                    "eb_effect": f"{attribute}_eb_effect",
                    "standardized_effect": f"{attribute}_z",
                    "shrinkage": f"{attribute}_shrinkage",
                }
            )
            keys = [
                "unit_id",
                "city_id",
                "city_name",
                "country",
                "region",
                "zone",
            ]
            merged = effects if merged is None else merged.merge(
                effects, on=keys, validate="one_to_one"
            )
        z_columns = [f"{attribute}_z" for attribute in ATTRIBUTES]
        values = np.sort(merged[z_columns].to_numpy(dtype=float), axis=1)
        merged["continuous_persistence_score"] = values[:, 1]
        merged["mean_persistence_score"] = merged[z_columns].mean(axis=1)
        merged["period"] = period
        score_frames.append(merged)
    return pd.concat(score_frames, ignore_index=True), pd.DataFrame(diagnostics)


def bootstrap_temporal(units: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    cities = units["city_id"].drop_duplicates().to_numpy()
    rows = []
    for draw in range(N_BOOT):
        sampled = rng.choice(cities, size=len(cities), replace=True)
        pieces = [
            units.loc[units["city_id"].eq(city)] for city in sampled
        ]
        sample = pd.concat(pieces, ignore_index=True)
        rho = spearmanr(
            sample["early_score"], sample["late_score"], nan_policy="omit"
        ).statistic
        auc = roc_auc_score(sample["late_recurrent"], sample["early_score"])
        rows.append({"draw": draw, "spearman_rho": rho, "late_auc": auc})
    return pd.DataFrame(rows)


def temporal_validation(
    panel: pd.DataFrame, scores: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    early = scores.loc[
        scores["period"].eq("early11_2002_2012"),
        ["unit_id", "city_id", "zone", "continuous_persistence_score"],
    ].rename(columns={"continuous_persistence_score": "early_score"})
    late = scores.loc[
        scores["period"].eq("late11_2013_2023"),
        ["unit_id", "continuous_persistence_score"],
    ].rename(columns={"continuous_persistence_score": "late_score"})
    late_flags = (
        panel.loc[panel["year"].between(2013, 2023)]
        .groupby("unit_id", as_index=False)
        .agg(late_elevated_years=("multi_exceed", "sum"))
    )
    late_flags["late_recurrent"] = late_flags["late_elevated_years"] >= 6
    units = early.merge(late, on="unit_id", validate="one_to_one").merge(
        late_flags, on="unit_id", validate="one_to_one"
    )
    rho = spearmanr(units["early_score"], units["late_score"]).statistic
    auc = roc_auc_score(units["late_recurrent"], units["early_score"])
    bootstrap = bootstrap_temporal(units)
    summary = pd.DataFrame(
        [
            {
                "metric": "early_late_score_spearman",
                "estimate": rho,
                "ci_low": bootstrap["spearman_rho"].quantile(0.025),
                "ci_high": bootstrap["spearman_rho"].quantile(0.975),
            },
            {
                "metric": "early_score_late_recurrence_auc",
                "estimate": auc,
                "ci_low": bootstrap["late_auc"].quantile(0.025),
                "ci_high": bootstrap["late_auc"].quantile(0.975),
            },
        ]
    )
    return units, bootstrap, summary


def clustered_model(
    frame: pd.DataFrame, outcome: str, score: str
) -> dict[str, float | str | int]:
    model = smf.ols(
        f"np.log1p({outcome}) ~ {score} + C(year)", data=frame
    ).fit(cov_type="cluster", cov_kwds={"groups": frame["city_id"]})
    return {
        "outcome": outcome,
        "score": score,
        "n_observations": int(model.nobs),
        "n_cities": int(frame["city_id"].nunique()),
        "coefficient": float(model.params[score]),
        "standard_error": float(model.bse[score]),
        "ci_low": float(model.conf_int().loc[score, 0]),
        "ci_high": float(model.conf_int().loc[score, 1]),
        "p_value": float(model.pvalues[score]),
        "r_squared": float(model.rsquared),
    }


def city_bootstrap_density_ratio(
    frame: pd.DataFrame,
    total_column: str,
    group_column: str,
    draws: int = N_BOOT,
) -> tuple[float, np.ndarray]:
    annual = (
        frame.groupby(["city_id", "zone", group_column], as_index=False)
        .agg(
            total=(total_column, "sum"),
            exposure_area=("zone_area_km2", lambda values: values.sum()),
        )
    )
    by_city = (
        annual.groupby(["city_id", group_column], as_index=False)[
            ["total", "exposure_area"]
        ]
        .sum()
    )
    cities = by_city["city_id"].drop_duplicates().to_numpy()

    def ratio(data: pd.DataFrame) -> float:
        grouped = data.groupby(group_column)[["total", "exposure_area"]].sum()
        return float(
            (grouped.loc[True, "total"] / grouped.loc[True, "exposure_area"])
            / (grouped.loc[False, "total"] / grouped.loc[False, "exposure_area"])
        )

    estimate = ratio(by_city)
    rng = np.random.default_rng(SEED + 17)
    boot = np.empty(draws, dtype=float)
    indexed = {city: by_city.loc[by_city["city_id"].eq(city)] for city in cities}
    for draw in range(draws):
        sampled = rng.choice(cities, size=len(cities), replace=True)
        sample = pd.concat([indexed[city] for city in sampled], ignore_index=True)
        boot[draw] = ratio(sample)
    return estimate, boot


def external_validation(
    scores: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    early10 = scores.loc[
        scores["period"].eq("early10_2002_2011"),
        ["city_id", "zone", "continuous_persistence_score"],
    ].rename(columns={"continuous_persistence_score": "early_score"})
    early10["score_top_quartile"] = (
        early10["early_score"]
        >= early10["early_score"].quantile(0.75)
    )
    viirs = pd.read_parquet(VIIRS).merge(
        early10, on=["city_id", "zone"], validate="many_to_one"
    )
    models = [
        clustered_model(
            viirs, "detections_high_density", "early_score"
        ),
        clustered_model(
            viirs, "frp_high_mw_density", "early_score"
        ),
    ]
    ratios = []
    for outcome, total in [
        ("VIIRS high-confidence detections", "detections_high_annualized"),
        ("VIIRS high-confidence FRP", "frp_high_mw_annualized"),
    ]:
        estimate, boot = city_bootstrap_density_ratio(
            viirs, total, "score_top_quartile"
        )
        ratios.append(
            {
                "outcome": outcome,
                "density_ratio": estimate,
                "ci_low": np.quantile(boot, 0.025),
                "ci_high": np.quantile(boot, 0.975),
                "comparison": "top score quartile vs lower three quartiles",
            }
        )

    early11 = scores.loc[
        scores["period"].eq("early11_2002_2012"),
        [
            "city_id",
            "zone",
            "continuous_persistence_score",
        ],
    ].rename(columns={"continuous_persistence_score": "early_score"})
    early11["score_top_quartile"] = (
        early11["early_score"]
        >= early11["early_score"].quantile(0.75)
    )
    area = (
        pd.read_csv(INPUT, usecols=["city_id", "zone", "zone_area_km2"])
        .drop_duplicates(["city_id", "zone"])
    )
    gfed = (
        pd.read_parquet(GFED)
        .loc[lambda data: data["year"].between(2013, 2022)]
        .groupby(["city_id", "zone", "year"], as_index=False)
        .agg(carbon_gC=("carbon_gC", "sum"))
        .merge(area, on=["city_id", "zone"], validate="many_to_one")
        .merge(early11, on=["city_id", "zone"], validate="many_to_one")
    )
    gfed["carbon_density"] = gfed["carbon_gC"] / gfed["zone_area_km2"]
    models.append(clustered_model(gfed, "carbon_density", "early_score"))
    estimate, boot = city_bootstrap_density_ratio(
        gfed, "carbon_gC", "score_top_quartile"
    )
    ratios.append(
        {
            "outcome": "GFED carbon",
            "density_ratio": estimate,
            "ci_low": np.quantile(boot, 0.025),
            "ci_high": np.quantile(boot, 0.975),
            "comparison": "top score quartile vs lower three quartiles",
        }
    )
    return pd.DataFrame(models), pd.DataFrame(ratios)


def save_figure(
    figure: plt.Figure, stem: str, dpi: int = 320
) -> None:
    for extension in ["png", "pdf", "svg", "tiff"]:
        kwargs = {"dpi": dpi, "bbox_inches": "tight"}
        if extension == "png":
            kwargs["transparent"] = True
        figure.savefig(FIGURES / extension / f"{stem}.{extension}", **kwargs)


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
    full_units: pd.DataFrame,
    temporal_units: pd.DataFrame,
    external_models: pd.DataFrame,
    ratios: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.linewidth": 0.7,
            "axes.titleweight": "bold",
        }
    )
    panels: list[tuple[str, plt.Figure]] = []

    fig_a, ax = plt.subplots(figsize=(4.2, 3.2))
    for recurrent, color, label in [
        (False, COLORS["gray"], "Other units"),
        (True, COLORS["coral"], "Rule-defined recurrent"),
    ]:
        values = full_units.loc[
            full_units["recurrent_multi"].eq(recurrent),
            "continuous_persistence_score",
        ]
        ax.hist(
            values,
            bins=30,
            density=True,
            alpha=0.55,
            color=color,
            label=label,
        )
    ax.set_xlabel("Threshold-independent persistence score")
    ax.set_ylabel("Density")
    ax.set_title("Continuous persistence separates recurrent systems")
    ax.legend(frameon=False, loc="upper left")
    panels.append(("FigS9A_continuous_score_distribution", fig_a))

    fig_b, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.scatter(
        temporal_units["early_score"],
        temporal_units["late_score"],
        s=13,
        alpha=0.48,
        color=COLORS["green"],
        edgecolors="none",
    )
    coefficients = np.polyfit(
        temporal_units["early_score"], temporal_units["late_score"], 1
    )
    x = np.linspace(
        temporal_units["early_score"].min(),
        temporal_units["early_score"].max(),
        100,
    )
    ax.plot(x, np.polyval(coefficients, x), color=COLORS["coral"], lw=1.5)
    ax.axhline(0, color="#BBBBBB", lw=0.7)
    ax.axvline(0, color="#BBBBBB", lw=0.7)
    ax.set_xlabel("Early score, 2002-2012")
    ax.set_ylabel("Later score, 2013-2023")
    ax.set_title("Continuous persistence transfers across time")
    panels.append(("FigS9B_early_late_score", fig_b))

    fig_c, ax = plt.subplots(figsize=(4.2, 3.2))
    labels = [
        "VIIRS detections",
        "VIIRS FRP",
        "GFED carbon",
    ]
    order = [
        "detections_high_density",
        "frp_high_mw_density",
        "carbon_density",
    ]
    plot = external_models.set_index("outcome").loc[order].reset_index()
    positions = np.arange(len(plot))
    ax.errorbar(
        plot["coefficient"],
        positions,
        xerr=[
            plot["coefficient"] - plot["ci_low"],
            plot["ci_high"] - plot["coefficient"],
        ],
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["blue"],
        capsize=3,
    )
    ax.axvline(0, color="#888888", lw=0.8, ls="--")
    ax.set_yticks(positions, labels)
    ax.set_xlabel("Change in log(1 + outcome density) per score SD")
    ax.set_title("Early continuous score predicts later outcomes")
    ax.invert_yaxis()
    panels.append(("FigS9C_continuous_external_models", fig_c))

    fig_d, ax = plt.subplots(figsize=(4.2, 3.2))
    positions = np.arange(len(ratios))
    ax.errorbar(
        ratios["density_ratio"],
        positions,
        xerr=[
            ratios["density_ratio"] - ratios["ci_low"],
            ratios["ci_high"] - ratios["density_ratio"],
        ],
        fmt="o",
        color=COLORS["gold"],
        ecolor=COLORS["gold"],
        capsize=3,
    )
    ax.axvline(1, color="#888888", lw=0.8, ls="--")
    ax.set_yticks(positions, ["VIIRS detections", "VIIRS FRP", "GFED carbon"])
    ax.set_xlabel("Top-quartile / other-unit density ratio")
    ax.set_title("High persistence scores concentrate later outcomes")
    ax.invert_yaxis()
    panels.append(("FigS9D_continuous_density_ratios", fig_d))

    for stem, figure in panels:
        save_figure(figure, stem)

    composite, axes = plt.subplots(2, 2, figsize=(8.8, 6.8))
    for target, (_, source) in zip(axes.ravel(), panels):
        source_axis = source.axes[0]
        for artist in source_axis.get_children():
            pass
        target.remove()
    plt.close(composite)

    combined, axes = plt.subplots(2, 2, figsize=(9.2, 7.0))
    axes = axes.ravel()
    for recurrent, color, label in [
        (False, COLORS["gray"], "Other units"),
        (True, COLORS["coral"], "Rule-defined recurrent"),
    ]:
        values = full_units.loc[
            full_units["recurrent_multi"].eq(recurrent),
            "continuous_persistence_score",
        ]
        axes[0].hist(values, bins=30, density=True, alpha=0.55, color=color, label=label)
    axes[0].set(
        xlabel="Threshold-independent persistence score",
        ylabel="Density",
        title="Continuous persistence separates recurrent systems",
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].scatter(
        temporal_units["early_score"],
        temporal_units["late_score"],
        s=10,
        alpha=0.42,
        color=COLORS["green"],
        edgecolors="none",
    )
    axes[1].plot(x, np.polyval(coefficients, x), color=COLORS["coral"], lw=1.4)
    axes[1].axhline(0, color="#BBBBBB", lw=0.6)
    axes[1].axvline(0, color="#BBBBBB", lw=0.6)
    axes[1].set(
        xlabel="Early score, 2002-2012",
        ylabel="Later score, 2013-2023",
        title="Continuous persistence transfers across time",
    )
    axes[2].errorbar(
        plot["coefficient"],
        positions,
        xerr=[
            plot["coefficient"] - plot["ci_low"],
            plot["ci_high"] - plot["coefficient"],
        ],
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["blue"],
        capsize=3,
    )
    axes[2].axvline(0, color="#888888", lw=0.8, ls="--")
    axes[2].set_yticks(positions, labels)
    axes[2].set(
        xlabel="Log-density change per score SD",
        title="Early score predicts later outcomes",
    )
    axes[2].invert_yaxis()
    axes[3].errorbar(
        ratios["density_ratio"],
        np.arange(len(ratios)),
        xerr=[
            ratios["density_ratio"] - ratios["ci_low"],
            ratios["ci_high"] - ratios["density_ratio"],
        ],
        fmt="o",
        color=COLORS["gold"],
        ecolor=COLORS["gold"],
        capsize=3,
    )
    axes[3].axvline(1, color="#888888", lw=0.8, ls="--")
    axes[3].set_yticks(
        np.arange(len(ratios)),
        ["VIIRS detections", "VIIRS FRP", "GFED carbon"],
    )
    axes[3].set(
        xlabel="Top-quartile / other-unit density ratio",
        title="High scores concentrate later outcomes",
    )
    axes[3].invert_yaxis()
    for axis, letter in zip(axes, "abcd"):
        panel_label(axis, letter)
    combined.subplots_adjust(
        left=0.12, right=0.98, top=0.94, bottom=0.10, wspace=0.42, hspace=0.42
    )
    save_figure(combined, "FigS9_threshold_independent_persistence_v1")
    plt.close("all")


def main() -> None:
    ensure_dirs()
    panel = load_panel()
    scores, diagnostics = build_scores(panel)
    temporal_units, temporal_bootstrap, temporal_summary = temporal_validation(
        panel, scores
    )
    external_models, density_ratios = external_validation(scores)

    current_units = pd.read_csv(UNITS)[
        [
            "city_id",
            "zone",
            "years_multi",
            "cumulative_mfad",
            "recurrent_multi",
        ]
    ]
    full_units = scores.loc[
        scores["period"].eq("full_2002_2023")
    ].merge(current_units, on=["city_id", "zone"], validate="one_to_one")

    rho_current = spearmanr(
        full_units["continuous_persistence_score"], full_units["years_multi"]
    ).statistic
    auc_current = roc_auc_score(
        full_units["recurrent_multi"], full_units["continuous_persistence_score"]
    )
    agreement = pd.DataFrame(
        [
            {
                "metric": "score_vs_rule_years_spearman",
                "estimate": rho_current,
            },
            {
                "metric": "score_vs_rule_recurrence_auc",
                "estimate": auc_current,
            },
        ]
    )

    temporal_full = temporal_summary.set_index("metric")
    viirs_row = external_models.loc[
        external_models["outcome"].eq("detections_high_density")
    ].iloc[0]
    a1_full = bool(
        temporal_full.loc["early_late_score_spearman", "ci_low"] > 0
        and viirs_row["ci_low"] > 0
    )
    gate = pd.DataFrame(
        [
            {
                "gate": "A1_threshold_independent_persistence",
                "status": "full" if a1_full else "not_full",
                "temporal_spearman_ci_low": temporal_full.loc[
                    "early_late_score_spearman", "ci_low"
                ],
                "viirs_detection_coefficient_ci_low": viirs_row["ci_low"],
                "decision_rule": (
                    "Full when early-late score Spearman CI and later VIIRS "
                    "detection coefficient CI are both above zero."
                ),
            }
        ]
    )

    scores.to_csv(
        TABLES / "continuous_persistence_unit_scores.csv.gz",
        index=False,
        compression="gzip",
    )
    diagnostics.to_csv(
        TABLES / "continuous_persistence_model_diagnostics.csv", index=False
    )
    temporal_units.to_csv(
        TABLES / "continuous_persistence_temporal_units.csv", index=False
    )
    temporal_bootstrap.to_csv(
        TABLES / "continuous_persistence_temporal_bootstrap.csv.gz",
        index=False,
        compression="gzip",
    )
    temporal_summary.to_csv(
        TABLES / "continuous_persistence_temporal_summary.csv", index=False
    )
    external_models.to_csv(
        TABLES / "continuous_persistence_external_models.csv", index=False
    )
    density_ratios.to_csv(
        TABLES / "continuous_persistence_density_ratios.csv", index=False
    )
    agreement.to_csv(
        TABLES / "continuous_persistence_rule_agreement.csv", index=False
    )
    gate.to_csv(TABLES / "A1_gate_decision.csv", index=False)

    draw_figures(full_units, temporal_units, external_models, density_ratios)

    temporal_text = temporal_summary.set_index("metric")
    model_text = external_models.set_index("outcome")
    report = f"""# A1 threshold-independent persistence results

## Frozen design

For each annual attribute, the continuous contrast was `log1p(observed) - log1p(reference)`. Annual common variation was removed before an empirical-Bayes random-intercept estimate was calculated for every city-zone. The primary continuous score was the second-highest of the three standardized attribute effects. It uses no 11-of-22-year threshold and prevents one extreme attribute from compensating for two weak attributes.

## Results

- Full-period score versus rule-defined elevated-year count: Spearman rho = {rho_current:.3f}.
- Score discrimination of the rule-defined recurrent group: AUC = {auc_current:.3f}.
- Early-later continuous-score portability: Spearman rho = {temporal_text.loc['early_late_score_spearman', 'estimate']:.3f} (95% whole-city bootstrap CI {temporal_text.loc['early_late_score_spearman', 'ci_low']:.3f} to {temporal_text.loc['early_late_score_spearman', 'ci_high']:.3f}).
- Early continuous-score discrimination of later recurrent status: AUC = {temporal_text.loc['early_score_late_recurrence_auc', 'estimate']:.3f} (95% CI {temporal_text.loc['early_score_late_recurrence_auc', 'ci_low']:.3f} to {temporal_text.loc['early_score_late_recurrence_auc', 'ci_high']:.3f}).
- Later VIIRS high-confidence detection association: coefficient = {model_text.loc['detections_high_density', 'coefficient']:.3f} (95% city-clustered CI {model_text.loc['detections_high_density', 'ci_low']:.3f} to {model_text.loc['detections_high_density', 'ci_high']:.3f}; p = {model_text.loc['detections_high_density', 'p_value']:.3g}).
- Later VIIRS FRP association: coefficient = {model_text.loc['frp_high_mw_density', 'coefficient']:.3f} (95% CI {model_text.loc['frp_high_mw_density', 'ci_low']:.3f} to {model_text.loc['frp_high_mw_density', 'ci_high']:.3f}; p = {model_text.loc['frp_high_mw_density', 'p_value']:.3g}).
- Later GFED carbon association: coefficient = {model_text.loc['carbon_density', 'coefficient']:.3f} (95% CI {model_text.loc['carbon_density', 'ci_low']:.3f} to {model_text.loc['carbon_density', 'ci_high']:.3f}; p = {model_text.loc['carbon_density', 'p_value']:.3g}).

## Gate

**A1 status: {'FULL' if a1_full else 'NOT FULL'}.**

The result is considered fully supportive only when the early-later continuous-score Spearman interval and the later VIIRS detection coefficient interval are both above zero. This analysis is a threshold-independent confirmation; it does not replace the interpretable two-of-three main classification.
"""
    (OUT / "A1_threshold_independent_persistence_results.md").write_text(
        report, encoding="utf-8"
    )
    print(gate.to_string(index=False))
    print(temporal_summary.to_string(index=False))
    print(external_models.to_string(index=False))


if __name__ == "__main__":
    main()
