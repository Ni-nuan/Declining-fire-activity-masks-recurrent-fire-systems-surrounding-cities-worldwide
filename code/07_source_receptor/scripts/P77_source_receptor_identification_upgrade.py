from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P23_PATH = Path(__file__).with_name("P23_event_day_source_receptor_connection.py")
P69_PATH = Path(__file__).with_name("P69_raw_dimension_source_receptor_validation.py")
REGISTRY = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "Source_receptor_smoke_validation"
    / "preregistered_city_regions.csv"
)
RECURRENCE = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_recurrence_units.csv"
)
DAILY_WIND = (
    ROOT
    / "outputs"
    / "event_day_source_receptor_connection_pop1m"
    / "tables"
    / "era5_gridpoint_daily_wind.csv.gz"
)
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "05_analysis_results"
    / "05_source_receptor_upgrade"
)
SOURCE = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "PNAS_identification_robustness"
    / "05_source_receptor_upgrade"
)

STRENGTHS = ["fire_size", "cumulative_duration", "event_count"]
LABELS = {
    "fire_size": "Fire-event area",
    "cumulative_duration": "Cumulative event-days",
    "event_count": "Fire-event count",
}
N_BOOT = 3_000
N_DATE_PERM = 999
SEED = 20260727


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selection_audit() -> pd.DataFrame:
    registry = pd.read_csv(REGISTRY)
    units = pd.read_csv(RECURRENCE)
    current = (
        units.groupby("city_id", as_index=False)
        .agg(
            current_recurrent_any=("recurrent_multi", "any"),
            current_recurrent_zones=("recurrent_multi", "sum"),
            current_max_years=("years_multi", "max"),
            current_total_mfad=("cumulative_mfad", "sum"),
        )
    )
    audit = registry.merge(
        current, on="city_id", how="left", validate="one_to_one"
    )
    if audit["current_recurrent_any"].isna().any():
        missing = audit.loc[
            audit["current_recurrent_any"].isna(), "city_id"
        ].tolist()
        raise ValueError(f"Registry cities missing current classification: {missing}")
    audit["selection_basis_current_metric"] = False
    audit["outcome_blind_selection"] = True
    audit["current_role"] = np.where(
        audit["current_recurrent_any"],
        "current recurrent mechanism case",
        "current non-recurrent contrast case",
    )
    return audit


def prepare_panel(
    p23,
    receptors: pd.DataFrame,
    scores: pd.DataFrame,
    outcome: str = "pm2p5_3x3",
) -> tuple[
    pd.DataFrame,
    dict[int, np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    wide = scores.pivot(
        index=["city_id", "date"],
        columns="rotation_degree",
        values="score",
    ).reset_index()
    total = scores.drop_duplicates(["city_id", "date"])[
        ["city_id", "date", "total_source"]
    ]
    wide = wide.merge(total, on=["city_id", "date"], validate="one_to_one")
    receptor_wind = pd.read_csv(DAILY_WIND, parse_dates=["date"])
    receptor_wind = receptor_wind[
        receptor_wind["point_id"].eq("r1c1")
    ][["city_id", "date", "u10", "v10"]].copy()
    receptor_wind["receptor_wind_speed"] = np.hypot(
        receptor_wind["u10"], receptor_wind["v10"]
    )
    panel = receptors.merge(
        receptor_wind[["city_id", "date", "receptor_wind_speed"]],
        on=["city_id", "date"],
        how="left",
        validate="one_to_one",
    ).merge(wide, on=["city_id", "date"], how="left")
    if panel["receptor_wind_speed"].isna().any():
        raise ValueError("Missing daily receptor wind-speed controls")
    rotations = sorted(
        int(column) for column in wide.columns if isinstance(column, (int, np.integer))
    )
    panel[rotations + ["total_source"]] = panel[
        rotations + ["total_source"]
    ].fillna(0)
    panel = panel.sort_values(["city_id", "date"]).reset_index(drop=True)
    grouped = panel.groupby("city_id", sort=False)[outcome]
    panel["outcome_day01"] = (panel[outcome] + grouped.shift(-1)) / 2
    panel["outcome_pre12"] = (grouped.shift(1) + grouped.shift(2)) / 2
    panel["lag_pm2p5"] = grouped.shift(1)
    panel["lag3_pm2p5"] = grouped.shift(3)
    panel = panel.dropna(
        subset=["outcome_day01", "outcome_pre12", "lag_pm2p5", "lag3_pm2p5"]
    ).reset_index(drop=True)
    panel["city_year"] = (
        panel["city_id"].astype(str) + "_" + panel["date"].dt.year.astype(str)
    )
    panel["city_calendar_month"] = (
        panel["city_id"].astype(str) + "_" + panel["date"].dt.month.astype(str)
    )
    year_codes = pd.Categorical(panel["city_year"]).codes
    month_codes = pd.Categorical(panel["city_calendar_month"]).codes
    groups = [year_codes, month_codes]

    y_raw = panel["outcome_day01"].to_numpy(float)
    y = p23.absorb(p23.standardize(y_raw), groups)
    total_values = p23.absorb(
        p23.standardize(np.log1p(panel["total_source"].to_numpy(float))),
        groups,
    )
    lag_values = p23.absorb(
        p23.standardize(panel["lag_pm2p5"].to_numpy(float)), groups
    )
    receptor_wind_values = p23.absorb(
        p23.standardize(panel["receptor_wind_speed"].to_numpy(float)), groups
    )
    score_arrays = {}
    for angle in rotations:
        score_arrays[angle] = p23.absorb(
            p23.standardize(np.log1p(panel[angle].to_numpy(float))),
            groups,
        )
    return (
        panel,
        score_arrays,
        y,
        total_values,
        lag_values,
        receptor_wind_values,
    )


def coefficient(
    y: np.ndarray,
    score: np.ndarray,
    total: np.ndarray,
    lag: np.ndarray,
    receptor_wind: np.ndarray,
) -> float:
    design = np.column_stack([score, total, lag, receptor_wind])
    return float(np.linalg.lstsq(design, y, rcond=None)[0][0])


def city_bootstrap(
    panel: pd.DataFrame,
    y: np.ndarray,
    score: np.ndarray,
    total: np.ndarray,
    lag: np.ndarray,
    receptor_wind: np.ndarray,
    draws: int = N_BOOT,
) -> np.ndarray:
    city_codes, cities = pd.factorize(panel["city_id"], sort=True)
    sufficient = []
    for city_index in range(len(cities)):
        keep = city_codes == city_index
        design = np.column_stack(
            [score[keep], total[keep], lag[keep], receptor_wind[keep]]
        )
        sufficient.append((design.T @ design, design.T @ y[keep]))
    rng = np.random.default_rng(SEED)
    output = np.full(draws, np.nan)
    for draw in range(draws):
        sampled = rng.integers(0, len(cities), len(cities))
        cross = sum(
            (sufficient[index][0] for index in sampled),
            start=np.zeros((4, 4)),
        )
        target = sum(
            (sufficient[index][1] for index in sampled),
            start=np.zeros(4),
        )
        try:
            output[draw] = np.linalg.solve(cross, target)[0]
        except np.linalg.LinAlgError:
            continue
    return output


def leave_one_city(
    panel: pd.DataFrame,
    y: np.ndarray,
    score: np.ndarray,
    total: np.ndarray,
    lag: np.ndarray,
    receptor_wind: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for city_id in sorted(panel["city_id"].unique()):
        keep = panel["city_id"].ne(city_id).to_numpy()
        rows.append(
            {
                "left_out_city_id": int(city_id),
                "coefficient": coefficient(
                    y[keep],
                    score[keep],
                    total[keep],
                    lag[keep],
                    receptor_wind[keep],
                ),
            }
        )
    return pd.DataFrame(rows)


def date_permutation_null(
    panel: pd.DataFrame,
    y: np.ndarray,
    score: np.ndarray,
    total: np.ndarray,
    lag: np.ndarray,
    receptor_wind: np.ndarray,
) -> np.ndarray:
    # Permutation within city x calendar year x month preserves the source
    # distribution at the scale used to absorb annual and seasonal structure.
    cells = (
        panel["city_id"].astype(str)
        + "_"
        + panel["date"].dt.to_period("M").astype(str)
    )
    indices = [
        group.index.to_numpy()
        for _, group in panel.groupby(cells, sort=False)
        if len(group) > 1
    ]
    rng = np.random.default_rng(SEED + 1)
    output = np.empty(N_DATE_PERM)
    for draw in range(N_DATE_PERM):
        permuted = score.copy()
        for index in indices:
            permuted[index] = score[rng.permutation(index)]
        output[draw] = coefficient(
            y, permuted, total, lag, receptor_wind
        )
    return output


def placebo_model(
    p23,
    panel: pd.DataFrame,
    score: np.ndarray,
    total: np.ndarray,
    receptor_wind: np.ndarray,
) -> tuple[float, np.ndarray]:
    groups = [
        pd.Categorical(panel["city_year"]).codes,
        pd.Categorical(panel["city_calendar_month"]).codes,
    ]
    y = p23.absorb(
        p23.standardize(panel["outcome_pre12"].to_numpy(float)), groups
    )
    lag = p23.absorb(
        p23.standardize(panel["lag3_pm2p5"].to_numpy(float)), groups
    )
    estimate = coefficient(y, score, total, lag, receptor_wind)
    bootstrap = city_bootstrap(
        panel, y, score, total, lag, receptor_wind
    )
    return estimate, bootstrap


def post_pre_change_model(
    p23,
    panel: pd.DataFrame,
    score: np.ndarray,
    total: np.ndarray,
    receptor_wind: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    groups = [
        pd.Categorical(panel["city_year"]).codes,
        pd.Categorical(panel["city_calendar_month"]).codes,
    ]
    raw_change = (
        panel["outcome_day01"] - panel["outcome_pre12"]
    ).to_numpy(float)
    y = p23.absorb(p23.standardize(raw_change), groups)
    baseline = p23.absorb(
        p23.standardize(panel["outcome_pre12"].to_numpy(float)), groups
    )
    estimate = coefficient(
        y, score, total, baseline, receptor_wind
    )
    bootstrap = city_bootstrap(
        panel, y, score, total, baseline, receptor_wind
    )
    date_null = date_permutation_null(
        panel, y, score, total, baseline, receptor_wind
    )
    return estimate, bootstrap, date_null, float(np.std(raw_change, ddof=1))


def raw_effect_scale(
    panel: pd.DataFrame,
    estimate: float,
    ci_low: float,
    ci_high: float,
    outcome_sd: float | None = None,
) -> dict[str, float]:
    raw_score = np.log1p(panel[0].to_numpy(float))
    positive = raw_score[raw_score > 0]
    q25, q75 = np.quantile(positive, [0.25, 0.75])
    delta_standardized = (q75 - q25) / np.std(raw_score, ddof=1)
    if outcome_sd is None:
        outcome_sd = float(
            np.std(panel["outcome_day01"].to_numpy(float), ddof=1)
        )
    return {
        "positive_source_log_q25": float(q25),
        "positive_source_log_q75": float(q75),
        "iqr_effect_ug_m3": float(estimate * outcome_sd * delta_standardized),
        "iqr_effect_ci_low_ug_m3": float(
            ci_low * outcome_sd * delta_standardized
        ),
        "iqr_effect_ci_high_ug_m3": float(
            ci_high * outcome_sd * delta_standardized
        ),
    }


def fit_strength(
    p23,
    p69,
    events: pd.DataFrame,
    receptors: pd.DataFrame,
    strength: str,
) -> tuple[dict[str, float | int | str], pd.DataFrame, pd.DataFrame]:
    scores = p69.raw_source_scores(events, strength, speed_threshold=1.0)
    panel, score_arrays, y, total, lag, receptor_wind = prepare_panel(
        p23, receptors, scores
    )
    actual_score = score_arrays[0]
    estimate = coefficient(
        y, actual_score, total, lag, receptor_wind
    )
    bootstrap = city_bootstrap(
        panel, y, actual_score, total, lag, receptor_wind
    )
    ci_low, ci_high = np.nanquantile(bootstrap, [0.025, 0.975])
    leave = leave_one_city(
        panel, y, actual_score, total, lag, receptor_wind
    )
    rotation_values = np.asarray(
        [
            coefficient(
                y, score_arrays[angle], total, lag, receptor_wind
            )
            for angle in sorted(score_arrays)
            if angle != 0
        ]
    )
    date_null = date_permutation_null(
        panel, y, actual_score, total, lag, receptor_wind
    )
    placebo, placebo_bootstrap = placebo_model(
        p23, panel, actual_score, total, receptor_wind
    )
    placebo_low, placebo_high = np.nanquantile(
        placebo_bootstrap, [0.025, 0.975]
    )
    raw_scale = raw_effect_scale(panel, estimate, ci_low, ci_high)
    (
        change_estimate,
        change_bootstrap,
        change_date_null,
        change_outcome_sd,
    ) = post_pre_change_model(
        p23, panel, actual_score, total, receptor_wind
    )
    change_low, change_high = np.nanquantile(
        change_bootstrap, [0.025, 0.975]
    )
    change_scale = raw_effect_scale(
        panel,
        change_estimate,
        float(change_low),
        float(change_high),
        outcome_sd=change_outcome_sd,
    )

    recurrent_ids = set(
        selection_audit()
        .loc[lambda data: data["current_recurrent_any"], "city_id"]
        .astype(int)
    )
    keep = panel["city_id"].isin(recurrent_ids).to_numpy()
    recurrent_estimate = coefficient(
        y[keep],
        actual_score[keep],
        total[keep],
        lag[keep],
        receptor_wind[keep],
    )
    result = {
        "strength": strength,
        "strength_label": LABELS[strength],
        "coefficient_lag_adjusted": estimate,
        "bootstrap_ci_low": float(ci_low),
        "bootstrap_ci_high": float(ci_high),
        "rotation_percentile": float(100 * np.mean(rotation_values < estimate)),
        "rotation_empirical_p": float(
            (1 + np.sum(rotation_values >= estimate))
            / (1 + len(rotation_values))
        ),
        "date_permutation_p": float(
            (1 + np.sum(date_null >= estimate)) / (1 + len(date_null))
        ),
        "date_null_q975": float(np.quantile(date_null, 0.975)),
        "placebo_pre_event_coefficient": float(placebo),
        "placebo_ci_low": float(placebo_low),
        "placebo_ci_high": float(placebo_high),
        "post_pre_change_coefficient": float(change_estimate),
        "post_pre_change_ci_low": float(change_low),
        "post_pre_change_ci_high": float(change_high),
        "post_pre_change_date_permutation_p": float(
            (1 + np.sum(change_date_null >= change_estimate))
            / (1 + len(change_date_null))
        ),
        "post_pre_change_iqr_ug_m3": change_scale["iqr_effect_ug_m3"],
        "post_pre_change_iqr_ci_low_ug_m3": change_scale[
            "iqr_effect_ci_low_ug_m3"
        ],
        "post_pre_change_iqr_ci_high_ug_m3": change_scale[
            "iqr_effect_ci_high_ug_m3"
        ],
        "leave_one_city_min": float(leave["coefficient"].min()),
        "leave_one_city_max": float(leave["coefficient"].max()),
        "current_recurrent_9_city_coefficient": recurrent_estimate,
        "n_cities": int(panel["city_id"].nunique()),
        "n_city_days": int(len(panel)),
        "n_source_days": int(panel["total_source"].gt(0).sum()),
        **raw_scale,
    }
    leave["strength"] = strength
    nulls = pd.concat(
        [
            pd.DataFrame(
                {
                    "model_contract": "lag_adjusted_level",
                    "permutation": np.arange(N_DATE_PERM),
                    "coefficient": date_null,
                }
            ),
            pd.DataFrame(
                {
                    "model_contract": "post_minus_pre_change",
                    "permutation": np.arange(N_DATE_PERM),
                    "coefficient": change_date_null,
                }
            ),
        ],
        ignore_index=True,
    )
    return result, leave, nulls


def write_report(summary: pd.DataFrame, audit: pd.DataFrame) -> None:
    lines = [
        "# Source-receptor identification upgrade",
        "",
        "## Case-selection audit",
        "",
        "The 12 city regions were locked before CAMS PM2.5 outcome retrieval, "
        "so receptor outcomes did not determine case inclusion. However, the "
        "registry was originally constructed with the superseded fire-pressure "
        "metric. Under the current multidimensional classification, "
        f"{int(audit['current_recurrent_any'].sum())} cities contain at least "
        "one recurrent outer unit and the remaining "
        f"{int((~audit['current_recurrent_any']).sum())} serve as outcome-blind "
        "non-recurrent contrasts. The cohort is a deliberately varied mechanism "
        "sample, not a probability sample of global cities.",
        "",
        "## Upgraded event-day models",
        "",
        "Lag-adjusted level models relate wind-aligned source strength to mean "
        "day-0/day-1 city PM2.5 while controlling total source strength, prior-"
        "day PM2.5 and daily receptor wind speed from the central registered "
        "ERA5 point (r1c1). The primary event-time contrast "
        "uses day-0/day-1 minus day-1/day-2 PM2.5 and controls the pre-event "
        "baseline, total source strength and receptor wind speed. All models "
        "absorb city-year and city-calendar-month effects and use whole-city "
        "bootstrap intervals. Date falsification uses 999 permutations within "
        "city-year-month cells. The separate pre-event placebo treats mean day-"
        "1/day-2 PM2.5 as the outcome and controls day-3 PM2.5.",
        "",
        "| Source dimension | Post-minus-pre beta (95% CI) | Positive-day IQR "
        "change (ug m-3) | Date-permutation p | Pre-event beta (95% CI) | "
        "Leave-one-city range |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.strength_label} | {row.post_pre_change_coefficient:.4f} "
            f"({row.post_pre_change_ci_low:.4f}, "
            f"{row.post_pre_change_ci_high:.4f}) | "
            f"{row.post_pre_change_iqr_ug_m3:.3f} "
            f"({row.post_pre_change_iqr_ci_low_ug_m3:.3f}, "
            f"{row.post_pre_change_iqr_ci_high_ug_m3:.3f}) | "
            f"{row.post_pre_change_date_permutation_p:.3f} | "
            f"{row.placebo_pre_event_coefficient:.4f} "
            f"({row.placebo_ci_low:.4f}, {row.placebo_ci_high:.4f}) | "
            f"{row.leave_one_city_min:.4f} to "
            f"{row.leave_one_city_max:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "The fire-area dimension remains positive when the outcome is "
            "expressed as post-event minus pre-event PM2.5 change. The duration "
            "and count dimensions are directionally positive but their whole-city "
            "bootstrap intervals include zero. All three pre-event placebo "
            "coefficients are positive, revealing residual seasonal, pollution-"
            "persistence or case-context structure. The evidence therefore supports "
            "a bounded event-time connection, strongest for mapped area, rather "
            "than chemical plume attribution, a globally representative causal "
            "effect, or a health effect.",
        ]
    )
    (OUT / "A6_source_receptor_upgrade_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    p23 = load_module("p23_source_receptor", P23_PATH)
    p69 = load_module("p69_raw_source", P69_PATH)
    audit = selection_audit()
    events = p69.locked_event_panel()
    receptors = pd.read_csv(p69.RECEPTOR, parse_dates=["date"])
    rows = []
    leave_frames = []
    null_frames = []
    for strength in STRENGTHS:
        result, leave, nulls = fit_strength(
            p23, p69, events, receptors, strength
        )
        rows.append(result)
        leave_frames.append(leave)
        nulls["strength"] = strength
        null_frames.append(nulls)
        print(
            f"{strength}: beta={result['coefficient_lag_adjusted']:.4f}, "
            f"date p={result['date_permutation_p']:.3f}, "
            f"placebo={result['placebo_pre_event_coefficient']:.4f}",
            flush=True,
        )
    summary = pd.DataFrame(rows)
    leave = pd.concat(leave_frames, ignore_index=True)
    date_null = pd.concat(null_frames, ignore_index=True)
    audit.to_csv(OUT / "source_receptor_case_selection_audit.csv", index=False)
    summary.to_csv(OUT / "source_receptor_upgrade_summary.csv", index=False)
    leave.to_csv(OUT / "source_receptor_upgrade_leave_one_city.csv", index=False)
    date_null.to_csv(
        OUT / "source_receptor_date_permutation_null.csv.gz",
        index=False,
        compression="gzip",
    )
    for name in [
        "source_receptor_case_selection_audit.csv",
        "source_receptor_upgrade_summary.csv",
        "source_receptor_upgrade_leave_one_city.csv",
    ]:
        pd.read_csv(OUT / name).to_csv(SOURCE / name, index=False)
    date_null.to_csv(
        SOURCE / "source_receptor_date_permutation_null.csv.gz",
        index=False,
        compression="gzip",
    )
    write_report(summary, audit)
    print(f"Wrote {OUT / 'A6_source_receptor_upgrade_report.md'}")


if __name__ == "__main__":
    main()
