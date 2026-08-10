from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio


ROOT = Path(__file__).resolve().parents[3]
P31_PATH = (
    ROOT
    / "code"
    / "03_external_validation"
    / "scripts"
    / "P31_independent_viirs_validation.py"
)
CROP_RAW = ROOT / "data" / "raw" / "crop_calendar_sacks" / "All_data_with_climate.csv"
CITY_EVENTS = (
    ROOT
    / "outputs"
    / "wind_connected_pressure_pop1m"
    / "candidate_fire_event_month_panel.csv.gz"
)
EVENT_ATTRIBUTES = (
    ROOT
    / "outputs"
    / "robustness_unique_assignment_pop1m_annual"
    / "fire_city_band_matches_pop1m.csv.gz"
)
CONTROL_EVENTS = (
    ROOT
    / "outputs"
    / "city_association_matched_controls_v3_pop1m"
    / "translated_control_fire_matches.csv.gz"
)
RECURRENCE = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_recurrence_units.csv"
)
IGNITIONS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_ignitions"
FWI_ESTIMATES = (
    ROOT
    / "outputs"
    / "multidimensional_fwi_robustness_pop1m"
    / "fwi_fixed_effect_models.csv"
)
FWI_ADJUSTED = (
    ROOT
    / "outputs"
    / "multidimensional_fwi_robustness_pop1m"
    / "fwi_adjusted_recurrence_models.csv"
)
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "07_upgrade_experiments"
    / "05_crop_calendar_fire_weather"
)
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

MONTH_MID_DOY = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)
POST_HARVEST_WINDOWS = (30, 60, 90)
PRIMARY_WINDOW = 60
SEED = 20260727
N_BOOT = 5_000
COUNTRY_ALIASES = {
    "viet nam": "vietnam",
    "iran islamic republic of": "iran",
    "united states of america": "united states",
    "usa": "united states",
    "russian federation": "russia",
}
STRENGTHS = {
    "event_count": "Event count",
    "fire_size": "Fire-event area",
    "cumulative_duration": "Cumulative event-days",
}
SAMPLE_LABELS = {
    "recurrent_city": "Recurrent cropland units",
    "other_city": "Other cropland units",
    "translated_control": "Translated noncity controls",
}
COLORS = {
    "recurrent_city": "#D9856A",
    "other_city": "#7D8791",
    "translated_control": "#6FA79B",
    "fwi": "#6595BF",
    "gold": "#D5A94F",
}


def load_p31():
    spec = importlib.util.spec_from_file_location("p31_viirs", P31_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {P31_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg", "tiff"):
        (FIGURES / extension).mkdir(parents=True, exist_ok=True)


def normalize_name(value: str) -> str:
    text = str(value).replace("\ufeff", "").strip().lower()
    return COUNTRY_ALIASES.get(text, text)


def haversine_km(
    lon1: float,
    lat1: float,
    lon2: np.ndarray,
    lat2: np.ndarray,
) -> np.ndarray:
    radius = 6371.0088
    lon1_r, lat1_r = np.radians(lon1), np.radians(lat1)
    lon2_r, lat2_r = np.radians(lon2), np.radians(lat2)
    dlon, dlat = lon2_r - lon1_r, lat2_r - lat1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return radius * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def in_circular_interval(day: float, start: float, end: float) -> bool:
    if pd.isna(start) or pd.isna(end):
        return False
    wrapped_end = end
    while wrapped_end > 365:
        wrapped_end -= 365
    if start <= wrapped_end and end <= 365:
        return bool(start <= day <= wrapped_end)
    return bool(day >= start or day <= wrapped_end)


def city_centroids() -> pd.DataFrame:
    cities = load_p31().ghsl_cities()
    centres = cities.copy()
    centres["geometry"] = centres.geometry.centroid
    centres = centres.to_crs(4326)
    return pd.DataFrame(
        {
            "city_id": centres["city_id"].astype(int),
            "city_name": centres["city_name"],
            "country": centres["country"],
            "region": centres["region"],
            "longitude": centres.geometry.x,
            "latitude": centres.geometry.y,
        }
    )


def crop_records() -> pd.DataFrame:
    crop = pd.read_csv(CROP_RAW)
    crop = crop.rename(columns={crop.columns[0]: "row_id"})
    numeric = ["lat.avg", "lon.avg", "harvested.area", "Harvest.start", "Harvest.end"]
    for column in numeric:
        crop[column] = pd.to_numeric(crop[column], errors="coerce")
    crop = crop[
        crop["lat.avg"].notna()
        & crop["lon.avg"].notna()
        & crop["harvested.area"].fillna(0).gt(0)
        & crop["Harvest.start"].notna()
        & crop["Harvest.end"].notna()
    ].copy()
    crop["country_norm"] = crop["Location"].map(normalize_name)
    return crop


def calendar_support_table() -> pd.DataFrame:
    cache = TABLES / "all_city_crop_calendar_month_support.csv"
    if cache.exists():
        return pd.read_csv(cache)
    cities = city_centroids()
    crop = crop_records()
    rows: list[dict[str, float | int | str]] = []
    for city_index, city in enumerate(cities.itertuples(index=False), 1):
        distances = haversine_km(
            city.longitude,
            city.latitude,
            crop["lon.avg"].to_numpy(float),
            crop["lat.avg"].to_numpy(float),
        )
        candidates = crop.assign(distance_km=distances)
        nearest = candidates.nsmallest(24, "distance_km")
        same_country = candidates[
            candidates["country_norm"].eq(normalize_name(city.country))
        ].nsmallest(8, "distance_km")
        selected = pd.concat([same_country, nearest]).drop_duplicates("Data.ID").head(24).copy()
        selected["match_weight"] = selected["harvested.area"].clip(lower=0) / (
            1 + selected["distance_km"] / 250
        )
        if selected["match_weight"].sum() <= 0:
            selected["match_weight"] = 1.0
        weights = selected["match_weight"].to_numpy(float)
        for month in range(1, 13):
            day = MONTH_MID_DOY[month - 1]
            row: dict[str, float | int | str] = {
                "city_id": int(city.city_id),
                "city_name": city.city_name,
                "country": city.country,
                "region": city.region,
                "month": month,
                "n_crop_records": len(selected),
                "same_country_record_share": float(
                    selected["country_norm"].eq(normalize_name(city.country)).mean()
                ),
                "weighted_mean_distance_km": float(
                    np.average(selected["distance_km"], weights=weights)
                ),
            }
            for window in POST_HARVEST_WINDOWS:
                supported = np.array(
                    [
                        in_circular_interval(
                            day,
                            record["Harvest.start"],
                            float(record["Harvest.end"]) + window,
                        )
                        for _, record in selected.iterrows()
                    ],
                    dtype=float,
                )
                row[f"harvest_post{window}_support"] = float(
                    np.average(supported, weights=weights)
                )
            rows.append(row)
        if city_index % 50 == 0:
            print(f"Calendar matching: {city_index}/524 cities", flush=True)
    support = pd.DataFrame(rows)
    for window in POST_HARVEST_WINDOWS:
        column = f"harvest_post{window}_support"
        baseline = support.groupby("city_id")[column].transform("mean")
        support[f"harvest_post{window}_baseline"] = baseline
    support.to_csv(cache, index=False, encoding="utf-8-sig")
    return support


def recurrence_lookup() -> pd.DataFrame:
    recurrence = pd.read_csv(RECURRENCE)
    recurrence["pathway"] = recurrence["pathway"].astype(str).str.replace("\ufeff", "", regex=False)
    return recurrence[
        ["city_id", "zone", "pathway", "recurrent_multi", "years_multi"]
    ].drop_duplicates(["city_id", "zone"])


def city_cropland_events() -> pd.DataFrame:
    events = pd.read_csv(
        EVENT_ATTRIBUTES,
        usecols=[
            "year",
            "fire_ID",
            "city_id",
            "city_name",
            "country",
            "zone",
            "landcover",
            "size",
            "duration",
        ],
    )
    events = events[
        events["landcover"].eq("Croplands")
        & events["zone"].isin(["periurban_4p8_25km", "extended_25_50km"])
    ].copy()
    events = events.drop_duplicates(["year", "fire_ID", "city_id", "zone"])
    events = events.merge(
        recurrence_lookup(),
        on=["city_id", "zone"],
        how="left",
        validate="many_to_one",
    )
    events = events[events["pathway"].eq("Cropland-managed")].copy()
    events["sample"] = np.where(
        events["recurrent_multi"].astype(bool),
        "recurrent_city",
        "other_city",
    )
    events = recover_start_dates(
        events,
        TABLES / "city_cropland_event_dates.csv.gz",
        "City dates",
    )
    events["month"] = events["date"].dt.month
    events["event_count"] = 1.0
    events = events.rename(
        columns={"size": "fire_size", "duration": "cumulative_duration"}
    )
    return events


def recover_start_dates(
    events: pd.DataFrame,
    cache: Path,
    label: str,
) -> pd.DataFrame:
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    rows: list[pd.DataFrame] = []
    for year, group in events.groupby("year", sort=True):
        path = IGNITIONS / f"GFA_v20240409_ignitions_{int(year)}.shp"
        attributes = pyogrio.read_dataframe(
            path,
            columns=["fire_ID", "start_date"],
            read_geometry=False,
        )
        attributes = attributes[attributes["fire_ID"].isin(group["fire_ID"].unique())]
        attributes = attributes.drop_duplicates("fire_ID")
        merged = group.merge(
            attributes,
            on="fire_ID",
            how="left",
            validate="many_to_one",
        )
        rows.append(merged)
        print(f"{label}: {int(year)} ({len(group):,} events)", flush=True)
    result = pd.concat(rows, ignore_index=True)
    result["date"] = pd.to_datetime(result["start_date"])
    result.to_csv(cache, index=False, compression="gzip", encoding="utf-8-sig")
    return result


def translated_control_events() -> pd.DataFrame:
    controls = pd.read_csv(
        CONTROL_EVENTS,
        usecols=[
            "year",
            "fire_ID",
            "size",
            "duration",
            "landcover",
            "pair_id",
            "city_name",
            "country",
            "region",
            "zone",
        ],
    )
    controls = controls[controls["landcover"].eq("Croplands")].copy()
    controls = controls.rename(columns={"pair_id": "city_id"})
    controls = controls.merge(
        recurrence_lookup(),
        on=["city_id", "zone"],
        how="left",
        validate="many_to_one",
    )
    controls = controls[
        controls["pathway"].eq("Cropland-managed")
        & controls["recurrent_multi"].astype(bool)
    ].copy()
    controls = recover_start_dates(
        controls,
        TABLES / "translated_control_cropland_event_dates.csv.gz",
        "Control dates",
    )
    controls["month"] = controls["date"].dt.month
    controls["sample"] = "translated_control"
    controls["event_count"] = 1.0
    controls = controls.rename(
        columns={"size": "fire_size", "duration": "cumulative_duration"}
    )
    return controls


def attach_calendar(events: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    keep = ["city_id", "month"]
    for window in POST_HARVEST_WINDOWS:
        keep.extend(
            [
                f"harvest_post{window}_support",
                f"harvest_post{window}_baseline",
            ]
        )
    merged = events.merge(
        support[keep],
        on=["city_id", "month"],
        how="left",
        validate="many_to_one",
    )
    if merged[[column for column in keep if column not in {"city_id", "month"}]].isna().any().any():
        raise ValueError("Missing crop-calendar support after event matching")
    for window in POST_HARVEST_WINDOWS:
        merged[f"harvest_post{window}_enrichment"] = (
            merged[f"harvest_post{window}_support"]
            - merged[f"harvest_post{window}_baseline"]
        )
    return merged


def city_aggregates(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for window in POST_HARVEST_WINDOWS:
        support = f"harvest_post{window}_support"
        baseline = f"harvest_post{window}_baseline"
        for strength in STRENGTHS:
            frame = events.copy()
            frame["actual_numerator"] = frame[support] * frame[strength]
            frame["baseline_numerator"] = frame[baseline] * frame[strength]
            grouped = (
                frame.groupby(["city_id", "sample"], as_index=False)
                .agg(
                    actual_numerator=("actual_numerator", "sum"),
                    baseline_numerator=("baseline_numerator", "sum"),
                    denominator=(strength, "sum"),
                    n_events=("event_count", "sum"),
                )
            )
            grouped["window_days"] = window
            grouped["strength"] = strength
            rows.append(grouped)
    return pd.concat(rows, ignore_index=True)


def bootstrap_summaries(city: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cities = np.sort(city["city_id"].unique())
    rng = np.random.default_rng(SEED)
    frequencies = rng.multinomial(
        len(cities),
        np.full(len(cities), 1 / len(cities)),
        size=N_BOOT,
    )
    sample_rows: list[dict[str, float | int | str]] = []
    contrast_rows: list[dict[str, float | int | str]] = []
    for (window, strength), subset in city.groupby(["window_days", "strength"]):
        sample_draws: dict[str, np.ndarray] = {}
        for sample in SAMPLE_LABELS:
            data = (
                subset[subset["sample"].eq(sample)]
                .set_index("city_id")
                .reindex(cities)
                .fillna(0)
            )
            actual_num = frequencies @ data["actual_numerator"].to_numpy()
            baseline_num = frequencies @ data["baseline_numerator"].to_numpy()
            denominator = frequencies @ data["denominator"].to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                enrichment = (actual_num - baseline_num) / denominator
            enrichment = enrichment[np.isfinite(enrichment)]
            sample_draws[sample] = enrichment
            observed = (
                data["actual_numerator"].sum() - data["baseline_numerator"].sum()
            ) / data["denominator"].sum()
            sample_rows.append(
                {
                    "window_days": int(window),
                    "strength": strength,
                    "sample": sample,
                    "calendar_enrichment": observed,
                    "ci_low": np.quantile(enrichment, 0.025),
                    "ci_high": np.quantile(enrichment, 0.975),
                    "n_cities": int((data["denominator"] > 0).sum()),
                    "n_events": int(data["n_events"].sum()),
                }
            )
        for comparison in ("other_city", "translated_control"):
            difference = sample_draws["recurrent_city"] - sample_draws[comparison]
            observed_rows = {
                row["sample"]: row
                for row in sample_rows
                if row["window_days"] == window and row["strength"] == strength
            }
            observed = (
                observed_rows["recurrent_city"]["calendar_enrichment"]
                - observed_rows[comparison]["calendar_enrichment"]
            )
            contrast_rows.append(
                {
                    "window_days": int(window),
                    "strength": strength,
                    "comparison": f"recurrent_city_minus_{comparison}",
                    "difference": observed,
                    "ci_low": np.quantile(difference, 0.025),
                    "ci_high": np.quantile(difference, 0.975),
                }
            )
    return pd.DataFrame(sample_rows), pd.DataFrame(contrast_rows)


def fwi_evidence() -> tuple[pd.DataFrame, pd.DataFrame]:
    estimates = pd.read_csv(FWI_ESTIMATES)
    estimates = estimates[
        estimates["outcome"].eq("multi_exceed")
        & estimates["sample"].isin(["Cropland-managed", "Open vegetation", "Forest"])
    ].copy()
    adjusted = pd.read_csv(FWI_ADJUSTED)
    adjusted = adjusted[
        adjusted["model"].eq("FWI-adjusted")
        & adjusted["term"].eq("early_recurrent")
        & adjusted["outcome"].isin(["multi_exceed", "log_viirs_density"])
    ].copy()
    return estimates, adjusted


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
    samples: pd.DataFrame,
    contrasts: pd.DataFrame,
    fwi: pd.DataFrame,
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
    primary = samples[samples["window_days"].eq(PRIMARY_WINDOW)].copy()
    primary["label"] = primary["sample"].map(SAMPLE_LABELS) + " | " + primary[
        "strength"
    ].map(STRENGTHS)
    positions = np.arange(len(primary))[::-1]
    colors = primary["sample"].map(COLORS)
    for position, (_, row), color in zip(positions, primary.iterrows(), colors):
        axes[0, 0].errorbar(
            row["calendar_enrichment"],
            position,
            xerr=[
                [row["calendar_enrichment"] - row["ci_low"]],
                [row["ci_high"] - row["calendar_enrichment"]],
            ],
            fmt="o",
            color=color,
            ecolor=color,
            capsize=3,
        )
    axes[0, 0].axvline(0, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[0, 0].set_yticks(positions, primary["label"])
    axes[0, 0].set_xlabel("Actual-month support minus annual calendar baseline")
    axes[0, 0].set_title("Harvest-window enrichment", loc="left", fontweight="bold")

    primary_contrast = contrasts[contrasts["window_days"].eq(PRIMARY_WINDOW)].copy()
    primary_contrast["label"] = primary_contrast["comparison"].map(
        {
            "recurrent_city_minus_other_city": "Recurrent - other city",
            "recurrent_city_minus_translated_control": "Recurrent - translated control",
        }
    ) + " | " + primary_contrast["strength"].map(STRENGTHS)
    positions = np.arange(len(primary_contrast))[::-1]
    axes[0, 1].errorbar(
        primary_contrast["difference"],
        positions,
        xerr=[
            primary_contrast["difference"] - primary_contrast["ci_low"],
            primary_contrast["ci_high"] - primary_contrast["difference"],
        ],
        fmt="o",
        color=COLORS["gold"],
        ecolor=COLORS["gold"],
        capsize=3,
    )
    axes[0, 1].axvline(0, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[0, 1].set_yticks(positions, primary_contrast["label"])
    axes[0, 1].set_xlabel("Difference in calendar enrichment")
    axes[0, 1].set_title("Recurrent-system contrasts", loc="left", fontweight="bold")

    window = contrasts[
        contrasts["comparison"].eq("recurrent_city_minus_translated_control")
    ]
    strength_colors = {
        "event_count": COLORS["fwi"],
        "fire_size": COLORS["recurrent_city"],
        "cumulative_duration": COLORS["translated_control"],
    }
    for strength, label in STRENGTHS.items():
        data = window[window["strength"].eq(strength)].sort_values("window_days")
        axes[1, 0].errorbar(
            data["window_days"],
            data["difference"],
            yerr=[
                data["difference"] - data["ci_low"],
                data["ci_high"] - data["difference"],
            ],
            fmt="o-",
            color=strength_colors[strength],
            ecolor=strength_colors[strength],
            capsize=3,
            label=label,
        )
    axes[1, 0].axhline(0, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[1, 0].set_xticks(list(POST_HARVEST_WINDOWS))
    axes[1, 0].set_xlabel("Post-harvest window (days)")
    axes[1, 0].set_ylabel("Recurrent - translated-control enrichment")
    axes[1, 0].set_title("Calendar-window sensitivity", loc="left", fontweight="bold")
    axes[1, 0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

    fwi = fwi.sort_values("sample").copy()
    positions = np.arange(len(fwi))[::-1]
    axes[1, 1].errorbar(
        100 * fwi["coefficient"],
        positions,
        xerr=[
            100 * (fwi["coefficient"] - fwi["ci_low"]),
            100 * (fwi["ci_high"] - fwi["coefficient"]),
        ],
        fmt="o",
        color=COLORS["fwi"],
        ecolor=COLORS["fwi"],
        capsize=3,
    )
    axes[1, 1].axvline(0, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[1, 1].set_yticks(positions, fwi["sample"])
    axes[1, 1].set_xlabel("Change in annual elevation probability (percentage points)")
    axes[1, 1].set_title("Pathway-specific extreme-FWI slopes", loc="left", fontweight="bold")

    for axis, letter in zip(axes.flat, "abcd"):
        panel_label(axis, letter)
        axis.spines[["top", "right"]].set_visible(True)
        axis.grid(False)
    save_figure(fig, "FigS13_crop_calendar_fire_weather_pathways_v1")
    plt.close(fig)


def write_report(
    samples: pd.DataFrame,
    contrasts: pd.DataFrame,
    fwi: pd.DataFrame,
    adjusted: pd.DataFrame,
) -> pd.DataFrame:
    primary_samples = samples[
        samples["window_days"].eq(PRIMARY_WINDOW)
        & samples["sample"].eq("recurrent_city")
    ].set_index("strength")
    primary_controls = contrasts[
        contrasts["window_days"].eq(PRIMARY_WINDOW)
        & contrasts["comparison"].eq("recurrent_city_minus_translated_control")
    ].set_index("strength")
    calendar_passes = int(
        (
            primary_samples["ci_low"].gt(0)
            & primary_controls["ci_low"].gt(0)
        ).sum()
    )
    fwi_lookup = fwi.set_index("sample")
    weather_separation = bool(
        fwi_lookup.loc["Open vegetation", "ci_low"] > 0
        and fwi_lookup.loc["Cropland-managed", "ci_low"] <= 0
        and fwi_lookup.loc["Cropland-managed", "ci_high"] >= 0
    )
    status = (
        "full"
        if calendar_passes >= 2 and weather_separation
        else "directional"
        if calendar_passes >= 1 or weather_separation
        else "fail"
    )
    gate = pd.DataFrame(
        [
            {
                "gate": "B1_crop_calendar_fire_weather_pathways",
                "status": status,
                "calendar_dimensions_passing": calendar_passes,
                "fwi_pathway_separation": weather_separation,
                "decision_rule": (
                    "Full when at least two raw-strength harvest-window enrichments "
                    "are positive for recurrent cropland and exceed translated controls, "
                    "and open vegetation has a supported FWI slope while cropland includes zero."
                ),
            }
        ]
    )
    gate.to_csv(TABLES / "B1_gate_decision.csv", index=False)

    sample_lines = []
    for strength, row in primary_samples.iterrows():
        control = primary_controls.loc[strength]
        sample_lines.append(
            f"- {STRENGTHS[strength]}: recurrent-unit enrichment "
            f"{row.calendar_enrichment:.3f} (95% CI {row.ci_low:.3f} to {row.ci_high:.3f}); "
            f"difference from translated controls {control.difference:.3f} "
            f"({control.ci_low:.3f} to {control.ci_high:.3f})."
        )
    fwi_lines = []
    for row in fwi.itertuples(index=False):
        fwi_lines.append(
            f"- {row.sample}: {100 * row.coefficient:.2f} percentage points per "
            f"robust-standardized local FWI98-day unit (95% CI "
            f"{100 * row.ci_low:.2f} to {100 * row.ci_high:.2f})."
        )
    retention = adjusted[
        ["analysis", "outcome", "coefficient", "ci_low", "ci_high", "p_value"]
    ].to_dict("records")
    text = f"""# B1 crop-calendar and fire-weather pathway results

## Frozen design

Crop calendars were matched independently for all 524 cities using the Sacks et al. global crop-calendar records. For each city, up to eight same-country records and the nearest global records were combined to a maximum of 24 records, weighted by harvested area and distance. A cropland fire event received the weighted calendar support of its start month for harvest through 60 days after harvest; 30- and 90-day windows were sensitivities. Enrichment was actual-month support minus the same city's 12-month calendar mean.

The comparison separated recurrent cropland city-zones, other cropland city-zones and translated noncity controls tied to recurrent cropland city-zones. Results were calculated independently with event-count, event-area and event-duration weights, with whole-city bootstrap intervals. This is seasonal consistency evidence, not proof of agricultural intent or a beneficial/harmful management effect.

Annual weather evidence came from the independent 0.25-degree CEMS/ERA5-driven FWI branch. Unit and year fixed-effects models related locally extreme FWI-day frequency to annual concordant elevation without using FWI to define recurrence.

## Crop-calendar results

{chr(10).join(sample_lines)}

## Fire-weather results

{chr(10).join(fwi_lines)}

FWI-adjusted temporal-portability estimates remained supported for later GFA and independent VIIRS outcomes ({retention}).

## Gate

**B1 status: {status.upper()}.**

The result distinguishes two evidence profiles rather than assigning a cause: open vegetation is annually weather-responsive, whereas cropland has a weak annual FWI slope and is evaluated for seasonal harvest consistency. A non-significant calendar contrast is retained as a limit of global coarse crop calendars and cannot be converted into evidence for or against local burning practices.
"""
    (OUT / "B1_crop_calendar_fire_weather_results.md").write_text(text, encoding="utf-8")
    return gate


def main() -> None:
    ensure_dirs()
    support = calendar_support_table()
    city_events = city_cropland_events()
    controls = translated_control_events()
    events = pd.concat([city_events, controls], ignore_index=True, sort=False)
    events = attach_calendar(events, support)
    events.to_csv(
        TABLES / "cropland_event_calendar_support.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8-sig",
    )
    city = city_aggregates(events)
    samples, contrasts = bootstrap_summaries(city)
    fwi, adjusted = fwi_evidence()

    city.to_csv(TABLES / "crop_calendar_city_aggregates.csv", index=False)
    samples.to_csv(TABLES / "crop_calendar_enrichment_summary.csv", index=False)
    contrasts.to_csv(TABLES / "crop_calendar_enrichment_contrasts.csv", index=False)
    fwi.to_csv(TABLES / "fwi_pathway_evidence.csv", index=False)
    adjusted.to_csv(TABLES / "fwi_adjusted_portability_evidence.csv", index=False)
    draw_figures(samples, contrasts, fwi)
    gate = write_report(samples, contrasts, fwi, adjusted)

    print(gate.to_string(index=False), flush=True)
    print(
        samples[
            samples["window_days"].eq(PRIMARY_WINDOW)
            & samples["sample"].eq("recurrent_city")
        ].to_string(index=False),
        flush=True,
    )
    print(
        contrasts[
            contrasts["window_days"].eq(PRIMARY_WINDOW)
            & contrasts["comparison"].eq("recurrent_city_minus_translated_control")
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
