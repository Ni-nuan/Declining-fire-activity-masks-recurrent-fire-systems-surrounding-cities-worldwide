from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
SCRIPTS = Path(__file__).resolve().parent
BASE_SCRIPT = SCRIPTS / "P11_gosif_recurrence_productivity_response.py"
CELLS = (
    ROOT
    / "outputs"
    / "multidimensional_spatial_mobility_pop1m"
    / "new_recurrent_cell_year_multiscale.parquet"
)
OUT = ROOT / "outputs" / "multidimensional_gpp_selection_audit_pop1m"
SOURCE = (
    PKG / "05_source_data" / "Multidimensional_gpp_selection_audit"
)
REPORT = (
    PKG
    / "01_manuscript_text"
    / "181_multidimensional_gpp_selection_audit_results_v1.md"
)

YEARS = np.arange(2001, 2025)
FIRE_YEARS = np.arange(2002, 2024)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def standardized_mean_difference(
    included: pd.Series, excluded: pd.Series
) -> float:
    pooled = np.sqrt(
        (included.var(ddof=1) + excluded.var(ddof=1)) / 2
    )
    return (
        (included.mean() - excluded.mean()) / pooled
        if pooled > 0
        else np.nan
    )


def map_fire_cells() -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = pd.read_parquet(CELLS)
    cells = cells[cells["scale_m"].eq(5000)].copy()
    transformer = Transformer.from_crs(
        "ESRI:54009", "EPSG:4326", always_xy=True
    )
    coordinates = cells[["gx", "gy"]].drop_duplicates().copy()
    lon, lat = transformer.transform(
        (coordinates["gx"].to_numpy() + 0.5) * 5000,
        (coordinates["gy"].to_numpy() + 0.5) * 5000,
    )
    coordinates["lon"] = lon
    coordinates["lat"] = lat
    coordinates["gpp_col"] = (
        np.floor((coordinates["lon"] + 180) / 0.05)
        .astype(int)
        .clip(0, 7199)
    )
    coordinates["gpp_row"] = (
        np.floor((90 - coordinates["lat"]) / 0.05)
        .astype(int)
        .clip(0, 3599)
    )
    cells = cells.merge(
        coordinates, on=["gx", "gy"], validate="many_to_one"
    )
    owner = (
        cells.groupby(
            [
                "gpp_row",
                "gpp_col",
                "city_id",
                "city_name",
                "country",
                "region",
            ],
            as_index=False,
        )["fire_extent"]
        .sum()
        .sort_values("fire_extent", ascending=False)
        .drop_duplicates(["gpp_row", "gpp_col"])
        .drop(columns="fire_extent")
    )
    owner["region"] = (
        owner["region"].astype(str).str.lstrip("\ufeff")
    )
    fire = (
        cells.groupby(["gpp_row", "gpp_col", "year"], as_index=False)
        .agg(
            fire_extent=("fire_extent", "sum"),
            n_fires=("n_fires", "sum"),
        )
    )
    pathway = (
        cells.groupby(
            ["gpp_row", "gpp_col", "year", "pathway"],
            as_index=False,
        )["fire_extent"]
        .sum()
        .sort_values("fire_extent", ascending=False)
        .drop_duplicates(["gpp_row", "gpp_col", "year"])
        .drop(columns="fire_extent")
    )
    fire = fire.merge(
        pathway,
        on=["gpp_row", "gpp_col", "year"],
        validate="one_to_one",
    ).merge(
        owner,
        on=["gpp_row", "gpp_col"],
        validate="many_to_one",
    )
    return fire, owner


def within_pixel_model(
    base, events: pd.DataFrame, outcome: str
) -> dict[str, float]:
    aliased = events.copy()
    aliased["arle"] = aliased["fire_extent"]
    result = base.within_pixel_model(aliased, outcome)
    result["event_covariate"] = "log1p mapped fire extent"
    return result


def build_candidate_events(
    base,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fire_all, owner = map_fire_cells()
    gpp_all, pixels_all = base.load_gpp(owner)
    valid_pixel = (
        np.isfinite(gpp_all).all(axis=1) & (gpp_all > 0).all(axis=1)
    )
    pixel_status = pixels_all.copy()
    pixel_status["complete_positive_series"] = valid_pixel
    candidate_all = fire_all.loc[
        fire_all["year"].between(2005, 2021)
    ].merge(
        pixel_status,
        on=["gpp_row", "gpp_col"],
        validate="many_to_one",
    )
    completeness = (
        candidate_all.groupby(
            "complete_positive_series", as_index=False
        )
        .agg(
            fire_pixel_years=("year", "size"),
            mapped_fire_extent=("fire_extent", "sum"),
            pixels=("gpp_row", "nunique"),
        )
    )

    gpp = gpp_all[valid_pixel]
    pixels = (
        pixels_all.loc[valid_pixel]
        .reset_index(drop=True)
        .reset_index(names="pixel_id")
    )
    history = fire_all.merge(
        pixels,
        on=["gpp_row", "gpp_col"],
        validate="many_to_one",
    )
    fire_flag = np.zeros(
        (len(pixels), len(FIRE_YEARS)), dtype=bool
    )
    pixel_index = history["pixel_id"].to_numpy(dtype=int)
    year_index = (
        history["year"].to_numpy(dtype=int) - FIRE_YEARS[0]
    )
    fire_flag[pixel_index, year_index] = True
    fire = history.loc[
        history["year"].between(2005, 2021)
    ].copy()
    pixel_index = fire["pixel_id"].to_numpy(dtype=int)
    fire_index = fire["year"].to_numpy(dtype=int) - FIRE_YEARS[0]

    log_gpp = np.log(gpp)
    residual = (
        log_gpp
        - log_gpp.mean(axis=1, keepdims=True)
        - log_gpp.mean(axis=0, keepdims=True)
        + log_gpp.mean()
    )
    gpp_index = fire["year"].to_numpy(dtype=int) - YEARS[0]
    baseline = np.median(
        np.stack(
            [
                gpp[pixel_index, gpp_index - offset]
                for offset in [3, 2, 1]
            ],
            axis=1,
        ),
        axis=1,
    )
    prior_1yr = fire_flag[pixel_index, fire_index - 1]
    prior_3yr = np.stack(
        [
            fire_flag[pixel_index, fire_index - offset]
            for offset in [3, 2, 1]
        ],
        axis=1,
    ).any(axis=1)
    collision_2yr = np.stack(
        [
            fire_flag[pixel_index, fire_index + offset]
            for offset in [1, 2]
        ],
        axis=1,
    ).any(axis=1)
    post = np.stack(
        [
            gpp[pixel_index, gpp_index + offset]
            for offset in [1, 2]
        ],
        axis=1,
    )
    post_residual = np.stack(
        [
            residual[pixel_index, gpp_index + offset]
            for offset in [1, 2]
        ],
        axis=1,
    )
    pre_residual = np.stack(
        [
            residual[pixel_index, gpp_index - offset]
            for offset in [3, 2, 1]
        ],
        axis=1,
    )
    events = fire[
        [
            "pixel_id",
            "year",
            "pathway",
            "city_id",
            "city_name",
            "country",
            "region",
            "fire_extent",
        ]
    ].copy()
    events["baseline_gpp"] = baseline
    events["prior_fire_1yr"] = prior_1yr
    events["prior_fire_3yr"] = prior_3yr
    events["collision_2yr"] = collision_2yr
    events["post_minus_pre_log_gpp_residual"] = (
        post_residual.mean(axis=1) - pre_residual.mean(axis=1)
    )
    events["returned_to_90pct_within_2yr"] = (
        post.max(axis=1) >= 0.9 * baseline
    )
    events["eligible_clean_3yr"] = ~events["prior_fire_3yr"]
    events["eligible_clean_1yr"] = ~events["prior_fire_1yr"]
    events["eligible_complete_only"] = True

    intervals = []
    for pixel_id in range(len(pixels)):
        years = FIRE_YEARS[fire_flag[pixel_id]]
        intervals.extend(
            (pixel_id, int(gap)) for gap in np.diff(years)
        )
    interval_table = pd.DataFrame(
        intervals,
        columns=["pixel_id", "interfire_interval_years"],
    )
    return events, completeness, interval_table


def audit_distributions(
    events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    included = events[events["eligible_clean_3yr"]]
    excluded = events[~events["eligible_clean_3yr"]]
    continuous_rows = []
    for metric in ["fire_extent", "baseline_gpp"]:
        left = (
            np.log1p(included[metric])
            if metric == "fire_extent"
            else included[metric]
        )
        right = (
            np.log1p(excluded[metric])
            if metric == "fire_extent"
            else excluded[metric]
        )
        continuous_rows.append(
            {
                "metric": metric,
                "included_mean": included[metric].mean(),
                "excluded_mean": excluded[metric].mean(),
                "standardized_mean_difference_transformed": (
                    standardized_mean_difference(left, right)
                ),
            }
        )
    continuous = pd.DataFrame(continuous_rows)
    categorical_rows = []
    for variable in ["region", "pathway", "year"]:
        for category in sorted(events[variable].astype(str).unique()):
            left = (
                included[variable].astype(str).eq(category).mean()
            )
            right = (
                excluded[variable].astype(str).eq(category).mean()
            )
            categorical_rows.append(
                {
                    "variable": variable,
                    "category": category,
                    "included_share": left,
                    "excluded_share": right,
                    "percentage_point_difference": 100
                    * (left - right),
                }
            )
    categorical = pd.DataFrame(categorical_rows)
    rows = []
    for keys, group in events.groupby(["region", "pathway"]):
        eligible = group["eligible_clean_3yr"]
        rows.append(
            {
                "region": keys[0],
                "pathway": keys[1],
                "candidate_events": len(group),
                "eligible_events": int(eligible.sum()),
                "event_eligibility_share": eligible.mean(),
                "candidate_fire_extent": group["fire_extent"].sum(),
                "eligible_fire_extent": group.loc[
                    eligible, "fire_extent"
                ].sum(),
            }
        )
    eligibility = pd.DataFrame(rows)
    eligibility["fire_extent_eligibility_share"] = (
        eligibility["eligible_fire_extent"]
        / eligibility["candidate_fire_extent"]
    )
    return continuous, categorical, eligibility


def model_sensitivity(
    base, events: pd.DataFrame
) -> pd.DataFrame:
    contracts = {
        "clean_3yr_baseline": events["eligible_clean_3yr"],
        "clean_1yr_baseline": events["eligible_clean_1yr"],
        "complete_observations_only": events[
            "eligible_complete_only"
        ],
    }
    rows = []
    for contract, mask in contracts.items():
        subset = events[mask].copy()
        for outcome in [
            "post_minus_pre_log_gpp_residual",
            "returned_to_90pct_within_2yr",
        ]:
            result = within_pixel_model(base, subset, outcome)
            result["eligibility_contract"] = contract
            result["candidate_share"] = len(subset) / len(events)
            result["collision_event_share"] = subset[
                "collision_2yr"
            ].mean()
            rows.append(result)
    models = pd.DataFrame(rows)
    log_rows = models[
        models["outcome"].eq("post_minus_pre_log_gpp_residual")
    ]
    models.loc[log_rows.index, "effect_percent"] = (
        np.exp(log_rows["coefficient"]) - 1
    ) * 100
    models.loc[log_rows.index, "effect_ci_low_percent"] = (
        np.exp(log_rows["ci_low"]) - 1
    ) * 100
    models.loc[log_rows.index, "effect_ci_high_percent"] = (
        np.exp(log_rows["ci_high"]) - 1
    ) * 100
    return models


def write_report(
    events: pd.DataFrame,
    completeness: pd.DataFrame,
    continuous: pd.DataFrame,
    categorical: pd.DataFrame,
    models: pd.DataFrame,
) -> None:
    valid_share = (
        completeness.loc[
            completeness["complete_positive_series"],
            "fire_pixel_years",
        ].sum()
        / completeness["fire_pixel_years"].sum()
    )
    strict_share = events["eligible_clean_3yr"].mean()
    max_smd = continuous[
        "standardized_mean_difference_transformed"
    ].abs().max()
    max_gap = categorical.loc[
        categorical["variable"].isin(["region", "pathway"]),
        "percentage_point_difference",
    ].abs().max()
    strict = models[
        models["outcome"].eq("post_minus_pre_log_gpp_residual")
        & models["eligibility_contract"].eq("clean_3yr_baseline")
    ].iloc[0]
    lines = [
        "# Annual GOSIF-GPP selection audit under multidimensional recurrence",
        "",
        f"Complete positive 2001-2024 GPP series covered "
        f"{valid_share:.1%} of mapped 2005-2021 fire-pixel-years. Among "
        f"complete-series candidates, {strict_share:.1%} had a three-year "
        "mapped fire-free baseline.",
        "",
        f"The largest absolute standardized difference in fire extent or "
        f"baseline GPP was {max_smd:.2f}; the largest region/pathway "
        f"composition difference was {max_gap:.1f} percentage points.",
        "",
        f"Under the strict clean-baseline contract, the adjusted two-year "
        f"annual-GPP contrast associated with a repeat fire within two years "
        f"was {strict.effect_percent:+.2f}% "
        f"(95% CI {strict.effect_ci_low_percent:+.2f}% to "
        f"{strict.effect_ci_high_percent:+.2f}%).",
        "",
        "This annual product cannot resolve subannual recovery trajectories "
        "or ecosystem carbon balance. The branch is retained as a "
        "Supplementary selection-and-resolution audit, not as evidence that "
        "repeated fire has no ecological cost.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    base = load_module("gpp_base", BASE_SCRIPT)
    events, completeness, intervals = build_candidate_events(base)
    continuous, categorical, eligibility = audit_distributions(events)
    models = model_sensitivity(base, events)
    tables = {
        "gpp_candidate_event_eligibility.parquet": events,
        "pixel_series_completeness.csv": completeness,
        "included_excluded_continuous_balance.csv": continuous,
        "included_excluded_categorical_balance.csv": categorical,
        "eligibility_by_region_pathway.csv": eligibility,
        "gpp_eligibility_contract_model_sensitivity.csv": models,
        "interfire_intervals.csv": intervals,
    }
    for name, frame in tables.items():
        if name.endswith(".parquet"):
            frame.to_parquet(OUT / name, index=False)
        else:
            frame.to_csv(OUT / name, index=False)
            frame.to_csv(SOURCE / name, index=False)
    write_report(
        events, completeness, continuous, categorical, models
    )
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
