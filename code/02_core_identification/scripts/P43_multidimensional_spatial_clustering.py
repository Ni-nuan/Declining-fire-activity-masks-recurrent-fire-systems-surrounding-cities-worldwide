from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
SCRIPTS = Path(__file__).resolve().parent
BASE_SCRIPT = SCRIPTS / "FigS25_full_sample_outer_spatial_recurrence.py"
UNITS = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_full_recurrence_units.csv"
)
CITY_COORDS = (
    PKG
    / "05_source_data"
    / "Fig2_v18_spatial_wui_boundary"
    / "fig2_city_spatial_results.csv"
)
OUT = ROOT / "outputs" / "multidimensional_spatial_clustering_pop1m"
SOURCE = (
    PKG / "05_source_data" / "Multidimensional_spatial_clustering"
)
REPORT = (
    PKG
    / "01_manuscript_text"
    / "182_multidimensional_spatial_clustering_results_v1.md"
)
N_PERM = 999
SEED = 20260723


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def city_panel() -> pd.DataFrame:
    units = pd.read_csv(UNITS)
    city = (
        units.groupby(
            ["city_id", "city_name", "country"], as_index=False
        )
        .agg(
            cumulative_mfad=("cumulative_mfad", "sum"),
            maximum_recurrence_years=("years_multi", "max"),
            mean_recurrence_years=("years_multi", "mean"),
            recurrent_outer_zones=("recurrent_multi", "sum"),
        )
    )
    coords = pd.read_csv(CITY_COORDS)[
        ["city_id", "lon", "lat"]
    ].drop_duplicates("city_id")
    city = city.merge(
        coords, on="city_id", how="left", validate="one_to_one"
    )
    if len(city) != 524 or city[["lon", "lat"]].isna().any().any():
        raise ValueError("Expected 524 cities with valid coordinates")
    city["log_cumulative_mfad"] = np.log1p(
        city["cumulative_mfad"]
    )
    city["is_recurrent_system"] = city[
        "recurrent_outer_zones"
    ].gt(0)
    return city


def analyse(
    base, city: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(SEED)
    rows = []
    null_8 = None
    for k in [4, 8, 12, 16]:
        weights = base.knn_weights(
            city[["lon", "lat"]].to_numpy(), k
        )
        for metric in [
            "log_cumulative_mfad",
            "is_recurrent_system",
        ]:
            values = city[metric].astype(float).to_numpy()
            observed, p_value, null = base.permutation_test(
                values, weights, N_PERM, rng
            )
            rows.append(
                {
                    "k_neighbors": k,
                    "metric": metric,
                    "moran_i": observed,
                    "permutation_p": p_value,
                }
            )
            if k == 8 and metric == "log_cumulative_mfad":
                null_8 = null
    weights_8 = base.knn_weights(
        city[["lon", "lat"]].to_numpy(), 8
    )
    local_i, local_p, lag = base.local_moran(
        city["log_cumulative_mfad"].to_numpy(),
        weights_8,
        N_PERM,
        rng,
    )
    local = city.copy()
    local["local_moran_i"] = local_i
    local["local_permutation_p"] = local_p
    local["local_fdr_p"] = base.bh_fdr(local_p)
    centered = (
        city["log_cumulative_mfad"]
        - city["log_cumulative_mfad"].mean()
    )
    local["spatial_lag_standardized"] = lag
    local["is_high_high_p05"] = (
        centered.gt(0) & (lag > 0) & (local_p < 0.05)
    )
    local["is_high_high_fdr05"] = (
        centered.gt(0)
        & (lag > 0)
        & local["local_fdr_p"].lt(0.05)
    )
    return pd.DataFrame(rows), local, null_8


def write_report(
    city: pd.DataFrame,
    moran: pd.DataFrame,
    local: pd.DataFrame,
) -> None:
    recurrent = city[city["is_recurrent_system"]]
    high_high = local[local["is_high_high_p05"]]
    total = city["cumulative_mfad"].sum()
    k8 = moran[
        moran["k_neighbors"].eq(8)
        & moran["metric"].eq("log_cumulative_mfad")
    ].iloc[0]
    fdr = local[local["is_high_high_fdr05"]]
    lines = [
        "# Full-sample spatial clustering under multidimensional recurrence",
        "",
        f"All {len(city):,} population-threshold cities were retained. The "
        "two outer zones were aggregated at city level only after their "
        "annual multidimensional classification had been completed.",
        "",
        f"At least one recurrent outer zone occurred around "
        f"{len(recurrent):,} cities and these cities carried "
        f"{recurrent['cumulative_mfad'].sum()/total:.1%} of full-sample "
        "cumulative MFAD.",
        "",
        f"With eight nearest neighbours, global Moran's I for log cumulative "
        f"MFAD was {k8.moran_i:.3f} "
        f"(permutation p={k8.permutation_p:.4f}).",
        "",
        f"There were {len(high_high)} local high-high cities at unadjusted "
        f"p<0.05, carrying "
        f"{high_high['cumulative_mfad'].sum()/total:.1%} of cumulative MFAD; "
        f"{len(fdr)} remained after Benjamini-Hochberg correction.",
        "",
        "Spatial clusters identify geographically organized recurrent "
        "systems for subsequent regional diagnosis. They do not identify "
        "causal policy effects, transported smoke exposure or legal "
        "responsibility.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    base = load_module("spatial_base", BASE_SCRIPT)
    city = city_panel()
    moran, local, null = analyse(base, city)
    tables = {
        "full_sample_city_multidimensional_recurrence.csv": city,
        "global_moran_sensitivity.csv": moran,
        "local_moran_city_results.csv": local,
        "global_moran_k8_permutation_null.csv": pd.DataFrame(
            {"permuted_moran_i": null}
        ),
    }
    for name, frame in tables.items():
        frame.to_csv(OUT / name, index=False)
        frame.to_csv(SOURCE / name, index=False)
    write_report(city, moran, local)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
