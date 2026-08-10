from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P23_PATH = Path(__file__).with_name("P23_event_day_source_receptor_connection.py")
LOCKED_WIND = (
    ROOT
    / "outputs"
    / "event_day_source_receptor_connection_pop1m"
    / "tables"
    / "locked_event_daily_wind.csv.gz"
)
RECEPTOR = (
    ROOT
    / "outputs"
    / "event_day_source_receptor_connection_pop1m"
    / "tables"
    / "cams_eac4_city_daily_receptors.csv.gz"
)
MONTHLY_ALIGNMENT = (
    ROOT
    / "outputs"
    / "wind_connected_pressure_pop1m"
    / "candidate_fire_event_wind_alignment.csv.gz"
)
EVENT_ATTRIBUTES = (
    ROOT
    / "outputs"
    / "robustness_unique_assignment_pop1m_annual"
    / "fire_city_band_matches_pop1m.csv.gz"
)
TRAJECTORY_REPORT = (
    ROOT
    / "outputs"
    / "trajectory_mechanistic_validation_pop1m"
    / "trajectory_mechanistic_validation_report.md"
)
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "07_upgrade_experiments"
    / "04_source_receptor"
)
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

ROTATIONS = np.arange(0, 360, 15, dtype=float)
GLOBAL_ROTATIONS = np.arange(0, 360, 1, dtype=float)
OUTER_ZONES = {"periurban_4p8_25km", "extended_25_50km"}
STRENGTH_LABELS = {
    "fire_size": "Fire-event area",
    "cumulative_duration": "Cumulative event-days",
    "event_count": "Fire-event count",
}
COLORS = {
    "area": "#D9856A",
    "duration": "#6FA79B",
    "events": "#6595BF",
    "gray": "#A8B0B7",
    "ink": "#35434D",
}


def load_p23():
    spec = importlib.util.spec_from_file_location("p23_source_receptor", P23_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {P23_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg", "tiff"):
        (FIGURES / extension).mkdir(parents=True, exist_ok=True)


def event_attribute_lookup() -> pd.DataFrame:
    attributes = pd.read_csv(
        EVENT_ATTRIBUTES,
        usecols=["year", "fire_ID", "city_id", "size", "duration"],
    )
    attributes = attributes.drop_duplicates(["year", "fire_ID", "city_id"])
    attributes = attributes.rename(
        columns={"size": "fire_size", "duration": "cumulative_duration"}
    )
    attributes["event_count"] = 1.0
    return attributes


def locked_event_panel() -> pd.DataFrame:
    wind = pd.read_csv(LOCKED_WIND, parse_dates=["date"])
    event_years = pd.read_csv(
        MONTHLY_ALIGNMENT,
        usecols=["year", "fire_ID", "city_id", "start_date"],
    )
    event_years["date"] = pd.to_datetime(event_years["start_date"]).dt.normalize()
    event_years = event_years.drop_duplicates(["fire_ID", "city_id", "date"])
    wind = wind.merge(
        event_years[["year", "fire_ID", "city_id", "date"]],
        on=["fire_ID", "city_id", "date"],
        how="left",
        validate="many_to_one",
    )
    panel = wind.merge(
        event_attribute_lookup(),
        on=["year", "fire_ID", "city_id"],
        how="left",
        validate="many_to_one",
    )
    if panel[list(STRENGTH_LABELS)].isna().any().any():
        raise ValueError("Missing raw event attributes in locked event-day panel")
    return panel


def raw_source_scores(
    events: pd.DataFrame,
    strength: str,
    speed_threshold: float = 1.0,
) -> pd.DataFrame:
    data = events[events["zone"].isin(OUTER_ZONES)].copy()
    speed = np.hypot(data["u10"].to_numpy(float), data["v10"].to_numpy(float))
    east = data["source_to_city_east_unit"].to_numpy(float)
    north = data["source_to_city_north_unit"].to_numpy(float)
    weight = data[strength].to_numpy(float)
    base = data[["city_id", "date"]].copy()
    total = (
        data.groupby(["city_id", "date"], as_index=False)[strength]
        .sum()
        .rename(columns={strength: "total_source"})
    )
    frames: list[pd.DataFrame] = []
    for angle in ROTATIONS:
        radians = np.deg2rad(angle)
        rotated_u = data["u10"].to_numpy(float) * np.cos(radians) - data[
            "v10"
        ].to_numpy(float) * np.sin(radians)
        rotated_v = data["u10"].to_numpy(float) * np.sin(radians) + data[
            "v10"
        ].to_numpy(float) * np.cos(radians)
        cosine = np.divide(
            rotated_u * east + rotated_v * north,
            speed,
            out=np.zeros_like(speed),
            where=speed > 0,
        )
        temporary = base.copy()
        temporary["score"] = weight * np.maximum(cosine, 0) * (speed >= speed_threshold)
        grouped = temporary.groupby(["city_id", "date"], as_index=False)["score"].sum()
        grouped["rotation_degree"] = int(angle)
        frames.append(grouped)
    scores = pd.concat(frames, ignore_index=True)
    return scores.merge(total, on=["city_id", "date"], how="left", validate="many_to_one")


def run_event_day_models(
    events: pd.DataFrame,
    receptors: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p23 = load_p23()
    summary_rows: list[dict[str, float | int | str]] = []
    rotation_rows: list[pd.DataFrame] = []
    leave_rows: list[pd.DataFrame] = []

    scenarios = []
    for strength in STRENGTH_LABELS:
        scenarios.append((f"primary_{strength}", strength, 1.0, "3x3", "day01"))
    scenarios.extend(
        [
            ("area_speed_0p5", "fire_size", 0.5, "3x3", "day01"),
            ("area_speed_2", "fire_size", 2.0, "3x3", "day01"),
            ("area_same_day", "fire_size", 1.0, "3x3", "same_day"),
            ("area_nearest_cell", "fire_size", 1.0, "nearest", "day01"),
        ]
    )
    cache: dict[tuple[str, float], pd.DataFrame] = {}
    for scenario, strength, speed, extraction, window in scenarios:
        key = (strength, speed)
        if key not in cache:
            cache[key] = raw_source_scores(events, strength, speed)
        outcome = f"pm2p5_{extraction}"
        rotations, leave, summary = p23.fit_rotation_models(
            receptors,
            cache[key],
            outcome,
            window,
            bootstrap_draws=3_000,
        )
        summary_rows.append(
            {
                "scenario": scenario,
                "strength": strength,
                "speed_threshold_m_s": speed,
                "receptor_extraction": extraction,
                "result_window": window,
                "outcome": "pm2p5",
                **summary,
            }
        )
        rotations["scenario"] = scenario
        rotations["strength"] = strength
        rotation_rows.append(rotations)
        leave["scenario"] = scenario
        leave["strength"] = strength
        leave_rows.append(leave)
    return (
        pd.DataFrame(summary_rows),
        pd.concat(rotation_rows, ignore_index=True),
        pd.concat(leave_rows, ignore_index=True),
    )


def global_monthly_rotation_screen() -> tuple[pd.DataFrame, pd.DataFrame]:
    events = pd.read_csv(MONTHLY_ALIGNMENT)
    attributes = event_attribute_lookup()
    events = events.merge(
        attributes,
        on=["year", "fire_ID", "city_id"],
        how="left",
        validate="many_to_one",
    )
    if events[list(STRENGTH_LABELS)].isna().any().any():
        missing = events[list(STRENGTH_LABELS)].isna().any(axis=1).sum()
        raise ValueError(f"Global wind panel missing raw event attributes: {missing}")
    events = events[events["zone"].isin(OUTER_ZONES)].copy()

    u = events["u10_m_s"].to_numpy(float)
    v = events["v10_m_s"].to_numpy(float)
    speed = np.hypot(u, v)
    east = events["source_to_city_east_unit"].to_numpy(float)
    north = events["source_to_city_north_unit"].to_numpy(float)
    speed_ok = speed >= 1.0

    summary_rows: list[dict[str, float | int | str]] = []
    annual_rows: list[pd.DataFrame] = []
    for strength in STRENGTH_LABELS:
        weight = events[strength].to_numpy(float)
        rotation_totals = np.zeros(len(GLOBAL_ROTATIONS))
        actual_scores = np.zeros(len(events))
        for index, angle in enumerate(GLOBAL_ROTATIONS):
            radians = np.deg2rad(angle)
            rotated_u = u * np.cos(radians) - v * np.sin(radians)
            rotated_v = u * np.sin(radians) + v * np.cos(radians)
            cosine = np.divide(
                rotated_u * east + rotated_v * north,
                speed,
                out=np.zeros_like(speed),
                where=speed > 0,
            )
            score = weight * np.maximum(cosine, 0) * speed_ok
            rotation_totals[index] = score.sum()
            if angle == 0:
                actual_scores = score
        actual = rotation_totals[0]
        null = rotation_totals[1:]
        summary_rows.append(
            {
                "strength": strength,
                "observed_aligned_strength": actual,
                "total_strength": weight.sum(),
                "observed_aligned_share": actual / weight.sum(),
                "rotation_null_mean_share": null.mean() / weight.sum(),
                "rotation_null_2p5_share": np.quantile(null, 0.025) / weight.sum(),
                "rotation_null_97p5_share": np.quantile(null, 0.975) / weight.sum(),
                "observed_percentile": 100 * np.mean(null < actual),
                "empirical_upper_p": (1 + np.sum(null >= actual)) / (1 + len(null)),
            }
        )
        annual = events[["year"]].copy()
        annual["total_strength"] = weight
        annual["aligned_strength"] = actual_scores
        annual = annual.groupby("year", as_index=False).sum()
        annual["aligned_share"] = annual["aligned_strength"] / annual["total_strength"]
        annual["strength"] = strength
        annual_rows.append(annual)
    return pd.DataFrame(summary_rows), pd.concat(annual_rows, ignore_index=True)


def save_figure(fig: plt.Figure, stem: str) -> None:
    for extension in ("png", "pdf", "svg", "tiff"):
        kwargs = {"transparent": True, "bbox_inches": "tight"}
        if extension in {"png", "tiff"}:
            kwargs["dpi"] = 400
        fig.savefig(FIGURES / extension / f"{stem}.{extension}", **kwargs)


def draw_figures(
    summary: pd.DataFrame,
    rotations: pd.DataFrame,
    global_screen: pd.DataFrame,
    global_annual: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "axes.labelweight": "normal",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6), constrained_layout=True)
    primary = summary[summary["scenario"].str.startswith("primary_")].copy()
    primary["label"] = primary["strength"].map(STRENGTH_LABELS)
    positions = np.arange(len(primary))[::-1]
    axes[0, 0].errorbar(
        primary["coefficient"],
        positions,
        xerr=[
            primary["coefficient"] - primary["bootstrap_ci_low"],
            primary["bootstrap_ci_high"] - primary["coefficient"],
        ],
        fmt="o",
        color=COLORS["area"],
        ecolor=COLORS["area"],
        capsize=3,
    )
    axes[0, 0].axvline(0, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[0, 0].set_yticks(positions, primary["label"])
    axes[0, 0].set_xlabel("Standardized PM2.5 connection coefficient")
    axes[0, 0].set_title("a  Event-day source-receptor estimates", loc="left", fontweight="bold")

    colors = {
        "fire_size": COLORS["area"],
        "cumulative_duration": COLORS["duration"],
        "event_count": COLORS["events"],
    }
    for position, row in enumerate(primary.itertuples(index=False)):
        data = rotations[rotations["scenario"].eq(row.scenario)]
        null = data[~data["rotation_degree"].eq(0)]
        axes[0, 1].scatter(
            null["coefficient"],
            np.full(len(null), position),
            color=COLORS["gray"],
            s=16,
            alpha=0.8,
        )
        actual = data[data["rotation_degree"].eq(0)]["coefficient"].iloc[0]
        axes[0, 1].scatter(
            actual,
            position,
            color=colors[row.strength],
            s=42,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
    axes[0, 1].axvline(0, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[0, 1].set_yticks(np.arange(len(primary)), primary["label"])
    axes[0, 1].set_xlabel("Actual and rotated-direction coefficients")
    axes[0, 1].set_title("b  Direction-rotation falsification", loc="left", fontweight="bold")

    positions = np.arange(len(global_screen))[::-1]
    axes[1, 0].scatter(
        global_screen["observed_aligned_share"],
        positions,
        color=COLORS["events"],
        label="Observed",
        s=40,
    )
    axes[1, 0].errorbar(
        global_screen["rotation_null_mean_share"],
        positions,
        xerr=[
            global_screen["rotation_null_mean_share"]
            - global_screen["rotation_null_2p5_share"],
            global_screen["rotation_null_97p5_share"]
            - global_screen["rotation_null_mean_share"],
        ],
        fmt="o",
        color=COLORS["gray"],
        ecolor=COLORS["gray"],
        capsize=3,
        label="Rotation null",
    )
    axes[1, 0].set_yticks(
        positions,
        global_screen["strength"].map(STRENGTH_LABELS),
    )
    axes[1, 0].set_xlabel("Wind-aligned share")
    axes[1, 0].set_title("c  Global monthly-wind screen", loc="left", fontweight="bold")
    axes[1, 0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    for strength, color in colors.items():
        data = global_annual[global_annual["strength"].eq(strength)]
        axes[1, 1].plot(
            data["year"],
            data["aligned_share"],
            marker="o",
            ms=3,
            color=color,
            label=STRENGTH_LABELS[strength],
        )
    axes[1, 1].set_xlabel("Year")
    axes[1, 1].set_ylabel("Monthly-wind-aligned share")
    axes[1, 1].set_title("d  Annual global screening series", loc="left", fontweight="bold")
    axes[1, 1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(True)
        axis.grid(False)
    save_figure(fig, "FigS12_raw_dimension_source_receptor_validation_v1")
    plt.close(fig)


def write_report(
    summary: pd.DataFrame,
    global_screen: pd.DataFrame,
) -> pd.DataFrame:
    primary = summary[summary["scenario"].str.startswith("primary_")].copy()
    primary["passes"] = (
        primary["coefficient"].gt(0)
        & primary["bootstrap_ci_low"].gt(0)
        & primary["rotation_percentile"].ge(95)
        & primary["leave_one_min"].gt(0)
    )
    n_pass = int(primary["passes"].sum())
    status = "full" if n_pass >= 2 else "directional" if (primary["coefficient"] > 0).sum() >= 2 else "fail"
    gate = pd.DataFrame(
        [
            {
                "gate": "A4_raw_dimension_source_receptor",
                "status": status,
                "raw_dimensions_passing": n_pass,
                "global_dimensions_above_rotation_95pct": int(
                    (global_screen["observed_aligned_share"] > global_screen["rotation_null_97p5_share"]).sum()
                ),
                "trajectory_admission": "failed_boundary",
                "decision_rule": (
                    "Full when at least two raw event-strength dimensions have positive "
                    "coefficients, bootstrap lower bounds above zero, actual-wind "
                    "percentiles at or above 95, and no leave-one-city sign reversal."
                ),
            }
        ]
    )
    gate.to_csv(TABLES / "A4_gate_decision.csv", index=False)

    lines = []
    for row in primary.itertuples(index=False):
        lines.append(
            f"- {STRENGTH_LABELS[row.strength]}: beta={row.coefficient:.4f} "
            f"(95% whole-city bootstrap CI {row.bootstrap_ci_low:.4f} to "
            f"{row.bootstrap_ci_high:.4f}); rotation percentile={row.rotation_percentile:.1f}; "
            f"leave-one-city range {row.leave_one_min:.4f} to {row.leave_one_max:.4f}; "
            f"pass={bool(row.passes)}."
        )
    global_lines = []
    for row in global_screen.itertuples(index=False):
        global_lines.append(
            f"- {STRENGTH_LABELS[row.strength]}: observed aligned share "
            f"{row.observed_aligned_share:.3f}, rotation-null mean "
            f"{row.rotation_null_mean_share:.3f} (95% envelope "
            f"{row.rotation_null_2p5_share:.3f} to {row.rotation_null_97p5_share:.3f})."
        )
    text = f"""# A4 raw-dimension wind and source-receptor validation

## Frozen design

The global screen used all 524 cities and monthly near-surface ERA5 winds to ask whether raw fire-event area, cumulative event-days or event count was preferentially aligned from the 4.8-50 km source domain toward city receptors. The null rotated wind direction through 359 non-zero one-degree angles while preserving city, year, event location and source strength.

The receptor analysis used the 12 city regions selected before outcome inspection. Each GFA event was matched to event-day ERA5 10-m wind at the nearest registered source grid point. Wind-projected raw source strength was related to same-day-plus-next-day CAMS EAC4 city PM2.5 after absorbing city-year and city-calendar-month effects and controlling total source strength. Uncertainty used whole-city bootstrap resampling; directional specificity used 23 non-zero 15-degree rotations; influence was checked by leaving out each city.

## Event-day receptor results

{chr(10).join(lines)}

## Global screening boundary

{chr(10).join(global_lines)}

## Gate

**A4 status: {status.upper()}.**

The event-day model tests transport consistency, not chemical plume attribution or health effects. The global monthly screen is intentionally coarser and is retained even when it does not exceed its rotation null. The separate pressure-level back-trajectory pilot failed its admission rule and therefore remains a negative mechanistic boundary rather than main evidence.
"""
    (OUT / "A4_raw_dimension_source_receptor_results.md").write_text(text, encoding="utf-8")
    return gate


def main() -> None:
    ensure_dirs()
    events = locked_event_panel()
    receptors = pd.read_csv(RECEPTOR, parse_dates=["date"])
    summary, rotations, leave = run_event_day_models(events, receptors)
    global_screen, global_annual = global_monthly_rotation_screen()

    summary.to_csv(TABLES / "raw_dimension_event_day_model_summary.csv", index=False)
    rotations.to_csv(TABLES / "raw_dimension_rotation_coefficients.csv", index=False)
    leave.to_csv(TABLES / "raw_dimension_leave_one_city_out.csv", index=False)
    global_screen.to_csv(TABLES / "global_raw_dimension_rotation_screen.csv", index=False)
    global_annual.to_csv(TABLES / "global_raw_dimension_annual_alignment.csv", index=False)
    draw_figures(summary, rotations, global_screen, global_annual)
    gate = write_report(summary, global_screen)
    print(gate.to_string(index=False), flush=True)
    print(
        summary[summary["scenario"].str.startswith("primary_")].to_string(index=False),
        flush=True,
    )
    print(global_screen.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
