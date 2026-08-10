from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from plot_style import SCI_COLORS, apply_sci_style, clean_axes, save_manuscript_figure


ROOT = Path(__file__).resolve().parents[3]
ANNUAL = ROOT / "outputs" / "reference_mitigation_potential_pop1m" / "annual_city_zone_reference_mitigation_panel.csv"
TYPOLOGY = ROOT / "outputs" / "annual_concentration_landcover_drivers_pop1m" / "all_city_zone_landcover_typology.csv"
REGISTRY = ROOT / "outputs" / "manuscript_ready_package" / "05_source_data" / "Policy_quasi_experiment" / "strict_policy_case_preregistration.csv"
BOUNDARIES = ROOT / "data" / "raw" / "geoboundaries" / "gbOpen_current"
OUT = ROOT / "outputs" / "strict_policy_synthetic_controls_pop1m"
SOURCE = ROOT / "outputs" / "manuscript_ready_package" / "05_source_data" / "FigS21_strict_policy_synthetic_controls"
FIG = ROOT / "outputs" / "manuscript_ready_package" / "03_figures"

CASE_SCOPE = {
    "nigeria_open_burning": {"country": "Nigeria", "iso": "NGA", "adm1": None},
    "india_crop_residue": {"country": "India", "iso": "IND", "adm1": ["Punjab", "Haryāna", "Uttar Pradesh", "Delhi"]},
    "china_ne_straw_ban": {"country": "China", "iso": "CHN", "adm1": ["Jilin Province", "Heilongjiang Province"]},
    "pakistan_punjab_stubble": {"country": "Pakistan", "iso": "PAK", "adm1": ["Punjab"]},
}
CASE_LABEL = {
    "nigeria_open_burning": "Nigeria 2011",
    "india_crop_residue": "North India 2018",
    "china_ne_straw_ban": "NE China 2018",
    "pakistan_punjab_stubble": "Punjab, Pakistan 2020",
}
PATHWAY = {
    "Croplands": "Cropland-managed",
    "Grasslands": "Open vegetation",
    "Savannas": "Open vegetation",
    "Woody savannas": "Open vegetation",
}


def assign_adm1(cities: pd.DataFrame, iso: str) -> pd.Series:
    polygons = gpd.read_file(BOUNDARIES / iso / f"geoBoundaries-{iso}-ADM1.geojson").to_crs(4326)
    points = gpd.GeoDataFrame(cities.copy(), geometry=gpd.points_from_xy(cities["lon"], cities["lat"]), crs=4326)
    joined = gpd.sjoin(points, polygons[["shapeName", "geometry"]], how="left", predicate="within")
    if joined.index.duplicated().any():
        joined = joined.groupby(level=0).first()
    return joined.reindex(cities.index)["shapeName"]


def build_city_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    annual = pd.read_csv(ANNUAL)
    annual["arle"] = annual["avoidable_emission_proxy"].clip(lower=0)
    city = (
        annual.groupby(["year", "city_id", "city_name", "country", "region", "lon", "lat"], as_index=False)
        .agg(arle=("arle", "sum"), area_km2=("zone_area_km2", "sum"), repi=("emission_proxy", "sum"))
    )
    city["arle_density"] = city["arle"] / city["area_km2"] * 1000
    city["outcome"] = np.log1p(city["arle_density"])

    typology = pd.read_csv(TYPOLOGY)
    typology["pathway"] = typology["dominant_landcover"].map(PATHWAY).fillna("Other")
    cumulative = annual.groupby(["city_id", "zone"], as_index=False)["arle"].sum()
    cumulative = cumulative.merge(typology[["city_id", "zone", "pathway"]], on=["city_id", "zone"], how="left")
    dominant = cumulative.groupby(["city_id", "pathway"], as_index=False)["arle"].sum()
    dominant = dominant.sort_values(["city_id", "arle"], ascending=[True, False]).drop_duplicates("city_id")
    city = city.merge(dominant[["city_id", "pathway"]], on="city_id", how="left", validate="many_to_one")
    cities = city.drop_duplicates("city_id")[["city_id", "city_name", "country", "region", "lon", "lat", "pathway"]].copy()
    for case_id, scope in CASE_SCOPE.items():
        column = f"treated_{case_id}"
        cities[column] = False
        country_mask = cities["country"].eq(scope["country"])
        if scope["adm1"] is None:
            cities.loc[country_mask, column] = True
        else:
            subset = cities.loc[country_mask].copy()
            subset["adm1"] = assign_adm1(subset, scope["iso"])
            cities.loc[subset.index, column] = subset["adm1"].isin(scope["adm1"])
    return city, cities


def region_trajectory(city_panel: pd.DataFrame, treated_ids: list[int]) -> pd.Series:
    treated = city_panel.loc[city_panel["city_id"].isin(treated_ids)]
    annual = treated.groupby("year").agg(arle=("arle", "sum"), area=("area_km2", "sum"))
    return np.log1p(annual["arle"] / annual["area"] * 1000).reindex(range(2002, 2024))


def fit_weights(target: np.ndarray, donors: np.ndarray) -> np.ndarray:
    penalty = max(10.0, np.sqrt(len(target)) * 5.0)
    matrix = np.vstack([donors, np.full((1, donors.shape[1]), penalty)])
    vector = np.concatenate([target, [penalty]])
    weights, _ = nnls(matrix, vector)
    if weights.sum() <= 0:
        weights[np.argmin(np.sqrt(np.mean((donors - target[:, None]) ** 2, axis=0)))] = 1.0
    return weights / weights.sum()


def synthetic_fit(target: pd.Series, donor_matrix: pd.DataFrame, anchor: int, top_n: int = 30) -> dict:
    pre_years = [year for year in target.index if year < anchor]
    post_years = [year for year in target.index if year > anchor]
    donor_matrix = donor_matrix.dropna(axis=1)
    rmspe_screen = np.sqrt(((donor_matrix.loc[pre_years].subtract(target.loc[pre_years], axis=0)) ** 2).mean())
    screened = donor_matrix[rmspe_screen.nsmallest(min(top_n, len(rmspe_screen))).index]
    weights = fit_weights(target.loc[pre_years].to_numpy(), screened.loc[pre_years].to_numpy())
    synthetic = pd.Series(screened.to_numpy() @ weights, index=screened.index)
    gap = target - synthetic
    pre_rmspe = float(np.sqrt(np.mean(gap.loc[pre_years] ** 2)))
    post_rmspe = float(np.sqrt(np.mean(gap.loc[post_years] ** 2)))
    return {
        "synthetic": synthetic,
        "gap": gap,
        "pre_rmspe": pre_rmspe,
        "post_rmspe": post_rmspe,
        "rmspe_ratio": post_rmspe / max(pre_rmspe, 1e-8),
        "mean_post_gap": float(gap.loc[post_years].mean()),
        "weights": pd.Series(weights, index=screened.columns),
        "effective_donors": float(1 / np.sum(weights**2)),
        "normalized_pre_rmspe": pre_rmspe / max(float(target.loc[pre_years].std(ddof=1)), 1e-8),
        "n_pre": len(pre_years),
        "n_post": len(post_years),
    }


def placebo_ratios(donor_matrix: pd.DataFrame, anchor: int) -> pd.DataFrame:
    rows = []
    for pseudo_id in donor_matrix.columns:
        remaining = donor_matrix.drop(columns=pseudo_id)
        if remaining.shape[1] < 5:
            continue
        fit = synthetic_fit(donor_matrix[pseudo_id], remaining, anchor, top_n=min(20, remaining.shape[1]))
        rows.append({"pseudo_city_id": pseudo_id, "rmspe_ratio": fit["rmspe_ratio"], "normalized_pre_rmspe": fit["normalized_pre_rmspe"]})
    return pd.DataFrame(rows)


def run_cases(city_panel: pd.DataFrame, cities: pd.DataFrame, registry: pd.DataFrame):
    treated_any = cities[[column for column in cities if column.startswith("treated_")]].any(axis=1)
    summaries, trajectories, weights_all, placebos_all, robustness_all = [], [], [], [], []
    for case in registry.itertuples(index=False):
        treated_ids = cities.loc[cities[f"treated_{case.case_id}"], "city_id"].astype(int).tolist()
        if not treated_ids:
            summaries.append({"case_id": case.case_id, "status": "no treated city in annual panel"})
            continue
        target = region_trajectory(city_panel, treated_ids)
        treated_pathway = cities.loc[cities["city_id"].isin(treated_ids), "pathway"].mode().iloc[0]
        donor_ids = cities.loc[(~treated_any) & cities["pathway"].eq(treated_pathway), "city_id"].astype(int).tolist()
        donor_matrix = city_panel.loc[city_panel["city_id"].isin(donor_ids)].pivot(index="year", columns="city_id", values="outcome").reindex(range(2002, 2024))
        donor_matrix = donor_matrix.dropna(axis=1)
        fit = synthetic_fit(target, donor_matrix, int(case.policy_anchor_year))
        robustness = []
        for top_n in sorted(set([15, 20, donor_matrix.shape[1]])):
            robust_fit = synthetic_fit(target, donor_matrix, int(case.policy_anchor_year), top_n=top_n)
            record = {
                "case_id": case.case_id,
                "specification": f"top_{top_n}_pretrajectory_donors" if top_n < donor_matrix.shape[1] else "all_eligible_donors",
                "mean_post_gap": robust_fit["mean_post_gap"],
                "normalized_pre_rmspe": robust_fit["normalized_pre_rmspe"],
                "effective_donors": robust_fit["effective_donors"],
            }
            robustness.append(record)
            robustness_all.append(record)
        for donor_id, donor_weight in fit["weights"].items():
            if donor_weight <= 0.01 or donor_matrix.shape[1] <= 6:
                continue
            robust_fit = synthetic_fit(target, donor_matrix.drop(columns=donor_id), int(case.policy_anchor_year))
            record = {
                "case_id": case.case_id,
                "specification": f"leave_out_weighted_donor_{donor_id}",
                "mean_post_gap": robust_fit["mean_post_gap"],
                "normalized_pre_rmspe": robust_fit["normalized_pre_rmspe"],
                "effective_donors": robust_fit["effective_donors"],
            }
            robustness.append(record)
            robustness_all.append(record)
        robust_gaps = np.array([item["mean_post_gap"] for item in robustness], dtype=float)
        placebos = placebo_ratios(donor_matrix, int(case.policy_anchor_year))
        eligible_placebos = placebos.loc[placebos["normalized_pre_rmspe"] <= max(1.0, 2 * fit["normalized_pre_rmspe"])]
        p_value = (1 + (eligible_placebos["rmspe_ratio"] >= fit["rmspe_ratio"]).sum()) / (1 + len(eligible_placebos))
        status = "interpretable" if fit["normalized_pre_rmspe"] <= 0.5 and fit["effective_donors"] >= 1.5 else "poor pre-policy support"
        summaries.append(
            {
                "case_id": case.case_id,
                "case_label": CASE_LABEL[case.case_id],
                "policy_anchor_year": int(case.policy_anchor_year),
                "n_treated_cities": len(treated_ids),
                "treated_city_ids": ";".join(map(str, treated_ids)),
                "treated_city_names": ";".join(cities.loc[cities["city_id"].isin(treated_ids), "city_name"]),
                "dominant_pathway": treated_pathway,
                "n_donor_cities": donor_matrix.shape[1],
                "n_pre_years": fit["n_pre"],
                "n_post_years_excluding_anchor": fit["n_post"],
                "pre_rmspe": fit["pre_rmspe"],
                "normalized_pre_rmspe": fit["normalized_pre_rmspe"],
                "post_rmspe": fit["post_rmspe"],
                "post_pre_rmspe_ratio": fit["rmspe_ratio"],
                "mean_post_gap_log1p_arle_density": fit["mean_post_gap"],
                "effective_donor_count": fit["effective_donors"],
                "n_eligible_placebos": len(eligible_placebos),
                "placebo_p_value": p_value,
                "robustness_gap_min": float(np.min(robust_gaps)),
                "robustness_gap_max": float(np.max(robust_gaps)),
                "robustness_sign_consistent": bool(np.all(np.sign(robust_gaps) == np.sign(fit["mean_post_gap"]))),
                "interpretation_status": status,
            }
        )
        for year in target.index:
            trajectories.append(
                {
                    "case_id": case.case_id,
                    "year": year,
                    "event_time": year - int(case.policy_anchor_year),
                    "observed": target.loc[year],
                    "synthetic": fit["synthetic"].loc[year],
                    "gap": fit["gap"].loc[year],
                }
            )
        for donor_id, weight in fit["weights"].items():
            if weight > 1e-6:
                weights_all.append({"case_id": case.case_id, "donor_city_id": donor_id, "weight": weight})
        placebos["case_id"] = case.case_id
        placebos_all.append(placebos)
    return (
        pd.DataFrame(summaries),
        pd.DataFrame(trajectories),
        pd.DataFrame(weights_all),
        pd.concat(placebos_all, ignore_index=True),
        pd.DataFrame(robustness_all),
    )


def plot_figure(summary: pd.DataFrame, trajectory: pd.DataFrame, placebos: pd.DataFrame) -> None:
    apply_sci_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.3, 8.2), gridspec_kw={"hspace": 0.42, "wspace": 0.38})
    case_axes = axes.ravel()[:4]
    for ax, case_id in zip(case_axes, CASE_SCOPE):
        frame = trajectory.loc[trajectory["case_id"] == case_id]
        row = summary.loc[summary["case_id"] == case_id].iloc[0]
        ax.plot(frame["year"], frame["observed"], color=SCI_COLORS["orange"], marker="o", markersize=3, label="Observed")
        ax.plot(frame["year"], frame["synthetic"], color=SCI_COLORS["blue"], marker="s", markersize=3, label="Synthetic")
        ax.axvline(row["policy_anchor_year"], color="#666666", linestyle="--", linewidth=0.9)
        ax.set_xlabel("GFA fire-season year")
        ax.set_ylabel("log(1 + ARLE density)")
        clean_axes(ax, "y")
        ax.set_title(f"{chr(97 + list(CASE_SCOPE).index(case_id))}  {CASE_LABEL[case_id]}", loc="left", fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    ax_e = axes.ravel()[4]
    plot = summary.sort_values("mean_post_gap_log1p_arle_density")
    y = np.arange(len(plot))
    colors = [SCI_COLORS["green"] if value < 0 else SCI_COLORS["red"] for value in plot["mean_post_gap_log1p_arle_density"]]
    ax_e.barh(y, plot["mean_post_gap_log1p_arle_density"], color=colors)
    ax_e.axvline(0, color="#555555", linewidth=0.8)
    compact_case_labels = {
        "Nigeria 2011": "Nigeria\n2011",
        "North India 2018": "North India\n2018",
        "NE China 2018": "NE China\n2018",
        "Punjab, Pakistan 2020": "Punjab, Pakistan\n2020",
    }
    ax_e.set_yticks(y, [compact_case_labels[label] for label in plot["case_label"]])
    ax_e.tick_params(axis="y", labelsize=7.3, pad=2)
    ax_e.set_xlabel("Mean post-policy observed - synthetic gap")
    clean_axes(ax_e, "x")
    ax_e.set_title("e  Case-specific post-policy gaps", loc="left", fontweight="bold")

    ax_f = axes.ravel()[5]
    for index, row in summary.iterrows():
        null = placebos.loc[placebos["case_id"] == row["case_id"], "rmspe_ratio"]
        x = np.full(len(null), index, dtype=float) + np.linspace(-0.13, 0.13, len(null))
        ax_f.scatter(x, null, s=12, color="#B8BDC3", alpha=0.75)
        ax_f.scatter(index, row["post_pre_rmspe_ratio"], s=48, color=SCI_COLORS["red"], edgecolor="white", linewidth=0.5, zorder=3)
    ax_f.set_xticks(range(len(summary)), [CASE_LABEL[item].replace(" ", "\n", 1) for item in summary["case_id"]])
    ax_f.set_ylabel("Post/pre RMSPE ratio")
    clean_axes(ax_f, "y")
    ax_f.set_title("f  In-space placebo comparison", loc="left", fontweight="bold")
    save_manuscript_figure(fig, FIG, "FigS21", "strict_policy_synthetic_controls")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    registry = pd.read_csv(REGISTRY)
    city_panel, cities = build_city_panel()
    summary, trajectory, weights, placebos, robustness = run_cases(city_panel, cities, registry)
    summary.to_csv(OUT / "strict_policy_case_synthetic_control_summary.csv", index=False)
    trajectory.to_csv(OUT / "strict_policy_case_annual_trajectories.csv", index=False)
    weights.to_csv(OUT / "strict_policy_case_donor_weights.csv", index=False)
    placebos.to_csv(OUT / "strict_policy_case_placebo_ratios.csv", index=False)
    robustness.to_csv(OUT / "strict_policy_case_donor_robustness.csv", index=False)
    cities.to_csv(OUT / "strict_policy_case_city_scope_assignment.csv", index=False)
    for name, frame in {
        "figs21_case_summary.csv": summary,
        "figs21_annual_trajectories.csv": trajectory,
        "figs21_donor_weights.csv": weights,
        "figs21_placebo_ratios.csv": placebos,
        "figs21_donor_robustness.csv": robustness,
    }.items():
        frame.to_csv(SOURCE / name, index=False)
    plot_figure(summary, trajectory, placebos)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
