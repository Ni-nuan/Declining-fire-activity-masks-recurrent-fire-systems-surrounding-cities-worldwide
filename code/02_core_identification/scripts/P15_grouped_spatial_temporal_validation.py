from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "outputs" / "manuscript_ready_package"
UNITS = (
    PACKAGE
    / "05_source_data"
    / "FigS31_spatiotemporal_recurrence_validation"
    / "figs31_early_late_validation_units.csv"
)
GHSL = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
GHSL_LAYER = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
OUT = ROOT / "outputs" / "grouped_spatial_temporal_validation_pop1m"
SEED = 20260717


def load_units() -> pd.DataFrame:
    units = pd.read_csv(UNITS)
    cities = gpd.read_file(GHSL, layer=GHSL_LAYER)
    cities.columns = [str(column).replace("\ufeff", "") for column in cities.columns]
    cities = cities[["ID_UC_G0", "geometry"]]
    cities = cities.rename(columns={"ID_UC_G0": "city_id"})
    centroids = cities.to_crs("ESRI:54009").geometry.centroid
    points = gpd.GeoSeries(centroids, crs="ESRI:54009").to_crs("EPSG:4326")
    cities["lon"] = points.x.to_numpy()
    cities["lat"] = points.y.to_numpy()
    cities["city_id"] = pd.to_numeric(cities["city_id"], errors="coerce")
    cities = cities.dropna(subset=["city_id"]).drop_duplicates("city_id")
    cities["city_id"] = cities["city_id"].astype(int)
    units = units.merge(cities[["city_id", "lon", "lat"]], on="city_id", validate="many_to_one")
    units["spatial_block"] = (
        np.floor((units["lon"] + 180) / 30).astype(int).astype(str)
        + "_"
        + np.floor((units["lat"] + 60) / 20).astype(int).astype(str)
    )
    units["late_recurrent"] = units["late_recurrent"].astype(int)
    return units


def model(features: list[str], categorical: list[str]):
    numeric = [column for column in features if column not in categorical]
    transformers = []
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    if numeric:
        transformers.append(("numeric", StandardScaler(), numeric))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    return make_pipeline(preprocessor, LogisticRegression(max_iter=3000, class_weight="balanced"))


def splits(units: pd.DataFrame, scheme: str):
    y = units["late_recurrent"].to_numpy()
    if scheme == "random_stratified":
        yield from StratifiedKFold(10, shuffle=True, random_state=SEED).split(units, y)
    elif scheme == "grouped_city":
        yield from GroupKFold(10).split(units, y, groups=units["city_id"])
    elif scheme == "spatial_block":
        yield from LeaveOneGroupOut().split(units, y, groups=units["spatial_block"])
    elif scheme == "leave_region_out":
        yield from LeaveOneGroupOut().split(units, y, groups=units["region"])
    else:
        raise ValueError(scheme)


def out_of_fold_predictions(
    units: pd.DataFrame,
    scheme: str,
    features: list[str],
    categorical: list[str],
) -> tuple[np.ndarray, pd.DataFrame]:
    y = units["late_recurrent"].to_numpy()
    probabilities = np.full(len(units), np.nan)
    rows = []
    for fold, (train, test) in enumerate(splits(units, scheme), start=1):
        if len(np.unique(y[train])) < 2:
            continue
        estimator = model(features, categorical)
        estimator.fit(units.iloc[train][features], y[train])
        probabilities[test] = estimator.predict_proba(units.iloc[test][features])[:, 1]
        test_auc = roc_auc_score(y[test], probabilities[test]) if len(np.unique(y[test])) == 2 else np.nan
        rows.append(
            {
                "scheme": scheme,
                "fold": fold,
                "n_train": len(train),
                "n_test": len(test),
                "test_prevalence": y[test].mean(),
                "fold_auc": test_auc,
            }
        )
    if np.isnan(probabilities).any():
        raise ValueError(f"{scheme} left {np.isnan(probabilities).sum()} observations without predictions")
    return probabilities, pd.DataFrame(rows)


def city_bootstrap_auc(
    units: pd.DataFrame, base_probability: np.ndarray, full_probability: np.ndarray, n_boot: int = 3000
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    cities = units["city_id"].unique()
    rows = []
    y = units["late_recurrent"].to_numpy()
    for iteration in range(n_boot):
        sampled = rng.choice(cities, size=len(cities), replace=True)
        index = np.concatenate([np.flatnonzero(units["city_id"].to_numpy() == city) for city in sampled])
        if len(np.unique(y[index])) < 2:
            continue
        base_auc = roc_auc_score(y[index], base_probability[index])
        full_auc = roc_auc_score(y[index], full_probability[index])
        rows.append(
            {
                "iteration": iteration,
                "base_auc": base_auc,
                "full_auc": full_auc,
                "auc_increment": full_auc - base_auc,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    units = load_units()
    y = units["late_recurrent"].to_numpy()
    configurations = {
        "strict_context": (["region", "zone"], ["region", "zone"]),
        "strict_plus_early": (["region", "zone", "early_years"], ["region", "zone"]),
        "landscape_sensitivity": (["region", "zone", "pathway", "early_years"], ["region", "zone", "pathway"]),
    }
    schemes = ["random_stratified", "grouped_city", "spatial_block", "leave_region_out"]
    prediction_table = units[
        ["city_id", "city_name", "country", "region", "zone", "pathway", "lon", "lat", "spatial_block", "early_years", "late_years", "late_recurrent"]
    ].copy()
    fold_tables = []
    summary_rows = []
    bootstrap_tables = []
    for scheme in schemes:
        predictions = {}
        for name, (features, categorical) in configurations.items():
            probability, folds = out_of_fold_predictions(units, scheme, features, categorical)
            predictions[name] = probability
            prediction_table[f"p_{scheme}_{name}"] = probability
            folds["model"] = name
            fold_tables.append(folds)
            summary_rows.append(
                {
                    "scheme": scheme,
                    "model": name,
                    "n_units": len(units),
                    "n_cities": units["city_id"].nunique(),
                    "n_groups": (
                        units["city_id"].nunique()
                        if scheme == "grouped_city"
                        else units["spatial_block"].nunique()
                        if scheme == "spatial_block"
                        else units["region"].nunique()
                        if scheme == "leave_region_out"
                        else 10
                    ),
                    "pooled_auc": roc_auc_score(y, probability),
                    "brier_score": brier_score_loss(y, probability),
                }
            )
        boot = city_bootstrap_auc(units, predictions["strict_context"], predictions["strict_plus_early"])
        boot["scheme"] = scheme
        bootstrap_tables.append(boot)

    summary = pd.DataFrame(summary_rows)
    bootstrap = pd.concat(bootstrap_tables, ignore_index=True)
    ci = (
        bootstrap.groupby("scheme", as_index=False)
        .agg(
            base_auc_ci_low=("base_auc", lambda values: np.quantile(values, 0.025)),
            base_auc_ci_high=("base_auc", lambda values: np.quantile(values, 0.975)),
            full_auc_ci_low=("full_auc", lambda values: np.quantile(values, 0.025)),
            full_auc_ci_high=("full_auc", lambda values: np.quantile(values, 0.975)),
            increment_ci_low=("auc_increment", lambda values: np.quantile(values, 0.025)),
            increment_ci_high=("auc_increment", lambda values: np.quantile(values, 0.975)),
        )
    )
    wide = summary.pivot(index="scheme", columns="model", values="pooled_auc")
    strict = pd.DataFrame(
        {
            "scheme": wide.index,
            "context_auc": wide["strict_context"].to_numpy(),
            "context_plus_early_auc": wide["strict_plus_early"].to_numpy(),
            "landscape_sensitivity_auc": wide["landscape_sensitivity"].to_numpy(),
        }
    )
    strict["auc_increment"] = strict["context_plus_early_auc"] - strict["context_auc"]
    strict = strict.merge(ci, on="scheme", validate="one_to_one")

    prediction_table.to_csv(OUT / "out_of_fold_predictions.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")
    pd.concat(fold_tables, ignore_index=True).to_csv(OUT / "fold_diagnostics.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT / "validation_metrics.csv", index=False, encoding="utf-8-sig")
    strict.to_csv(OUT / "strict_validation_summary.csv", index=False, encoding="utf-8-sig")
    bootstrap.to_csv(OUT / "city_cluster_bootstrap_auc.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")

    lines = [
        "# Grouped and spatial temporal-validation audit",
        "",
        "The strict model uses only region, distance band and the number of above-reference years in "
        "2002-2012 to classify recurrence in 2013-2023. Full-period dominant landscape is excluded from "
        "the primary forecast to prevent future-information leakage and is retained only as a sensitivity model.",
        "",
        "| Holdout design | Context AUC | + early recurrence AUC | Increment (city-bootstrap 95% CI) |",
        "|---|---:|---:|---:|",
    ]
    for row in strict.itertuples():
        lines.append(
            f"| {row.scheme} | {row.context_auc:.3f} | {row.context_plus_early_auc:.3f} | "
            f"{row.auc_increment:.3f} ({row.increment_ci_low:.3f}, {row.increment_ci_high:.3f}) |"
        )
    lines.extend(
        [
            "",
            "Grouped-city holdout keeps both distance zones of each city in the same fold. Spatial-block "
            "holdout removes one 30 degrees longitude by 20 degrees latitude block at a time. Leave-region-out "
            "tests transfer to an unseen GHSL macro-region. These are transportability tests, not causal models.",
        ]
    )
    report = OUT / "grouped_spatial_temporal_validation_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
