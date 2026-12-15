"""E14-Lite: compare two archived panels with both matched-control estimators."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.formula.api import ols
from threadpoolctl import threadpool_limits

from build_fig1d_development import paired_contrast


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
REBUILD = OUT / "rebuild_v20260408"
STAGE = REBUILD / "05_fig1d_development"
CURRENT = STAGE / "c3s_origin_v2"
OLD = OUT / "city_association_matched_controls_v3_pop1m"
NORMALIZATION = OUT / "landcover_availability_normalization_pop1m/tables"
HISTORICAL_FIGURE = OUT / "manuscript_ready_package/05_source_data/Multidimensional_downstream_integration/city_control_physical_effects.csv"
SOURCES = {
    "old_all_panel": OLD / "combined_outer_city_control_panel.csv.gz",
    "old_pathway_panel": NORMALIZATION / "pathway_area_normalized_annual_panel.csv.gz",
    "old_matched_locations": OLD / "matched_control_locations.csv",
    "old_all_model": OLD / "pair_year_fixed_effect_models.csv",
    "old_pair_log_bootstrap": OLD / "paired_city_control_summary.csv",
    "old_pathway_model": NORMALIZATION / "pathway_area_normalized_fixed_effects.csv",
    "old_figure_input": HISTORICAL_FIGURE,
    "new_panel": CURRENT / "development_city_control_annual_panel.parquet",
    "new_location_registry": STAGE / "reused_primary_control_locations.csv",
    "new_effects": CURRENT / "original_scale_city_control_effects.csv",
    "new_pre_c3s_effects": STAGE / "original_scale_city_control_effects.csv",
    "new_fig1d_plot_data": ROOT / "source_data/main_figures/Fig1D/original_scale_city_control_effects.csv",
    "new_contract": CURRENT / "analysis_contract.json",
    "new_verifier": CURRENT / "independent_verification.json",
}
CODE = [Path(__file__), Path(__file__).with_name("build_fig1d_development.py"),
        Path(__file__).with_name("build_fig1d_c3s_origin.py"),
        ROOT / "scripts/main_distance_gradient_analysis.py"]
YEARS = list(range(2003, 2023))
PATHWAYS = ["All landscapes", "Cropland", "Open vegetation"]
METRICS = ["n_events_density", "event_area_km2_density"]
PAIR_KEY = ["pathway", "pair_id", "year"]
SIDE_KEY = PAIR_KEY + ["object_type"]
PAYLOAD = ["denominator_km2", "n_events", "event_area_km2", *METRICS]
RTOL, ATOL = 1e-11, 1e-9


def read_inputs():
    old_locations = pd.read_csv(SOURCES["old_matched_locations"])
    new_locations = pd.read_csv(SOURCES["new_location_registry"])
    primary = old_locations.loc[old_locations.primary_eligible].set_index("city_id").sort_index()
    current = new_locations.set_index("city_id").sort_index()
    assert len(primary) == len(current) == 302 and primary.index.is_unique
    pd.testing.assert_frame_equal(primary, current, check_dtype=False, rtol=RTOL, atol=ATOL)

    combined = pd.read_csv(SOURCES["old_all_panel"])
    combined = combined.loc[combined.pair_id.isin(primary.index)].assign(pathway=PATHWAYS[0])
    combined = combined.rename(columns={"area_km2": "denominator_km2", "n_fires": "n_events", "fire_size": "event_area_km2",
                                        "n_fires_density": METRICS[0], "fire_size_density": METRICS[1]})
    landscape = pd.read_csv(SOURCES["old_pathway_panel"])
    landscape = landscape.loc[landscape.area_scenario.eq("nearest_snapshot") & landscape.pathway.isin(PATHWAYS[1:])]
    assert set(landscape.analysis_subset) == {"primary_common_support"}
    landscape = landscape.rename(columns={"pathway_area_km2": "denominator_km2", "n_fires": "n_events", "fire_size": "event_area_km2",
                                          "n_fires_per_1000km2_pathway": METRICS[0], "fire_size_per_1000km2_pathway": METRICS[1]})
    prior = pd.concat([combined[SIDE_KEY + PAYLOAD], landscape[SIDE_KEY + PAYLOAD]], ignore_index=True)
    updated = pd.read_parquet(SOURCES["new_panel"])
    updated = updated.loc[updated.assignment.eq("pair_local_symmetric"), SIDE_KEY + PAYLOAD + ["common_eligible"]].copy()

    for panel, years in [(prior, list(range(2002, 2024))), (updated, YEARS)]:
        expected = len(years) * len(primary) * len(PATHWAYS) * 2
        assert set(panel.pair_id) == set(primary.index) and len(panel) == expected
        assert set(panel.year) == set(years) and set(panel.pathway) == set(PATHWAYS)
        assert set(panel.object_type) == {"city", "control"} and not panel.duplicated(SIDE_KEY).any()
        assert panel[["denominator_km2", "n_events", "event_area_km2"]].ge(0).all().all()
        assert np.equal(panel.n_events, panel.n_events.astype(int)).all()
        side_ok = panel.pathway.eq(PATHWAYS[0]) | panel.denominator_km2.ge(25)
        pair_ok = side_ok.groupby([panel[column] for column in PAIR_KEY]).transform("all")
        if "common_eligible" in panel:
            assert pair_ok.eq(panel.common_eligible).all()
        panel["common_eligible"] = pair_ok
        for count, density in zip(["n_events", "event_area_km2"], METRICS):
            calc = panel[count] / panel.denominator_km2.where(panel.denominator_km2.gt(0)) * 1000
            np.testing.assert_allclose(calc, panel[density], rtol=RTOL, atol=ATOL, equal_nan=True)
    return prior, updated


def common_support(prior, updated):
    check = prior.loc[prior.year.isin(YEARS)].merge(updated, on=SIDE_KEY, suffixes=("_old", "_new"),
                                                     validate="one_to_one", how="outer", indicator=True)
    assert check._merge.eq("both").all()
    np.testing.assert_allclose(check.denominator_km2_old, check.denominator_km2_new, rtol=RTOL, atol=ATOL)
    assert check.common_eligible_old.eq(check.common_eligible_new).all()
    check["abs_denominator_difference_km2"] = (check.denominator_km2_old - check.denominator_km2_new).abs()
    support = check.groupby("pathway").agg(
        both_candidate_pair_year_sides=("pair_id", "size"),
        common_eligible_pair_year_sides=("common_eligible_new", "sum"),
        max_abs_denominator_difference_km2=("abs_denominator_difference_km2", "max")).reset_index()
    keys = check.loc[check.common_eligible_new, SIDE_KEY]
    panels = [panel.merge(keys, on=SIDE_KEY, validate="one_to_one") for panel in (prior, updated)]
    return panels, support


def fixed_effects(wide):
    # With both sides observed in every pair-year, city minus 1/2 is orthogonal
    # to pair and year dummies. Its clustered score uses only the two-side residual difference.
    annual = np.log1p(wide.city) - np.log1p(wide.control)
    estimate = float(annual.mean())
    scores = (annual - estimate).groupby("pair_id").sum()
    clusters, pair_years = len(scores), len(annual)
    year_count = wide.index.get_level_values("year").nunique()
    assert wide.groupby("pair_id").size().max() == year_count  # One full pair ensures pair/year connectivity.
    observations, model_rank = 2 * pair_years, clusters + year_count
    correction = clusters / (clusters - 1) * (observations - 1) / (observations - model_rank)
    se = np.sqrt(correction * float(scores @ scores)) / pair_years
    low, high = estimate + norm.ppf([0.025, 0.975]) * se
    return {"estimate": estimate, "ci_low": low, "ci_high": high,
            "percent": np.expm1(estimate) * 100, "percent_ci_low": np.expm1(low) * 100,
            "percent_ci_high": np.expm1(high) * 100, "p_value": 2 * norm.sf(abs(estimate / se))}


def fit_panels(panel, version, support_name):
    rows, fit_errors = [], []
    for pathway, group in panel.groupby("pathway", sort=False):
        for metric in METRICS:
            wide = group.pivot(index=["pair_id", "year"], columns="object_type", values=metric).sort_index()
            assert wide.notna().all().all() and wide.ge(0).all().all()
            means = wide.groupby("pair_id").mean()
            n_years = wide.groupby("pair_id").size()
            row = {"panel_version": version, "support": support_name, "pathway": pathway,
                   "metric": metric, "n_pairs": len(means), "n_pair_years": len(wide),
                   "first_fire_season": group.year.min(), "last_fire_season": group.year.max(),
                   "min_eligible_seasons_per_pair": n_years.min(), "max_eligible_seasons_per_pair": n_years.max(),
                   "city_mean_density": means.city.mean(), "control_mean_density": means.control.mean()}
            raw = paired_contrast(means)
            np.testing.assert_allclose(raw["percent_difference"], np.expm1(np.log(row["city_mean_density"])
                                       - np.log(row["control_mean_density"])) * 100, rtol=RTOL, atol=ATOL)
            rows.append({**row, "specification": "A_original_scale", "scale": "original mean density difference per 1000 km2",
                         "estimate": raw["original_scale_difference"], "ci_low": raw["difference_ci_low"],
                         "ci_high": raw["difference_ci_high"], "percent": raw["percent_difference"],
                         "percent_ci_low": raw["percent_ci_low"], "percent_ci_high": raw["percent_ci_high"],
                         "p_value": raw["paired_mean_difference_t_p"], "interval": "95% paired percentile bootstrap, 5000 replicates"})
            fe = fixed_effects(wide)
            rows.append({**row, "specification": "B_log1p_pair_year_FE", "scale": "city coefficient on natural log(1 + density)",
                         **fe, "interval": "95% pair-clustered normal Wald"})

            # Check against the actual formula and inference settings used in archived P19/P22.
            model_data = group[SIDE_KEY + [metric]].assign(is_city=group.object_type.eq("city").astype(int),
                                                         response=np.log1p(group[metric]))
            model = ols("response ~ is_city + C(pair_id) + C(year)", data=model_data).fit(
                cov_type="cluster", cov_kwds={"groups": model_data.pair_id})
            direct = np.r_[model.params["is_city"], model.conf_int().loc["is_city"], model.pvalues["is_city"]]
            fast = np.asarray([fe[f] for f in ["estimate", "ci_low", "ci_high", "p_value"]])
            np.testing.assert_allclose(direct, fast, rtol=RTOL, atol=ATOL)
            fit_errors.append({**row, "max_abs_full_design_vs_orthogonal_FE": np.max(np.abs(direct - fast))})
    return pd.DataFrame(rows), fit_errors


def check_reference(comparison, prior_full):
    key = ["pathway", "metric"]
    cols = ["percent", "percent_ci_low", "percent_ci_high"]
    current = pd.read_csv(SOURCES["new_effects"]).rename(columns={"percent_difference": "percent"})
    selected = current.loc[current.assignment.eq("pair_local_symmetric")].set_index(key).sort_index()
    data = comparison.loc[comparison.panel_version.eq("v20260408") & comparison.specification.eq("A_original_scale")]
    data = data.set_index(key).sort_index()
    np.testing.assert_allclose(data[cols], selected[cols], rtol=RTOL, atol=ATOL)
    assert data.n_pairs.eq(selected.n_pairs).all() and data.n_pair_years.eq(selected.eligible_pair_years).all()
    published = pd.read_csv(SOURCES["new_fig1d_plot_data"])
    pd.testing.assert_frame_equal(published, pd.read_csv(SOURCES["new_effects"]), check_dtype=False, rtol=RTOL, atol=ATOL)

    coefficient_map = {"estimate": "coefficient", "ci_low": "ci_low", "ci_high": "ci_high", "p_value": "p_value"}
    archived_all = pd.read_csv(SOURCES["old_all_model"])
    archived_all = archived_all.loc[archived_all.analysis_subset.eq("primary_common_support")].assign(pathway=PATHWAYS[0])
    archived_all["metric"] = archived_all.metric.map({"n_fires_density": METRICS[0], "fire_size_density": METRICS[1]})
    archived_all = archived_all.rename(columns={"coefficient_log1p": "coefficient"})
    archived_path = pd.read_csv(SOURCES["old_pathway_model"])
    archived_path = archived_path.loc[archived_path.area_scenario.eq("nearest_snapshot") &
                                      archived_path.minimum_pathway_area_km2.eq(25) & archived_path.pathway.isin(PATHWAYS[1:])].copy()
    archived_path["metric"] = archived_path.metric.map({"n_fires": METRICS[0], "fire_size": METRICS[1]})
    legacy = pd.concat([archived_all, archived_path], ignore_index=True).dropna(subset=["metric"]).set_index(key).sort_index()
    full_fe = prior_full.loc[prior_full.specification.eq("B_log1p_pair_year_FE")].set_index(key).sort_index()
    np.testing.assert_allclose(full_fe[list(coefficient_map)], legacy[list(coefficient_map.values())], rtol=RTOL, atol=ATOL)
    assert full_fe.n_pairs.eq(legacy.n_pairs).all()

    plotted = pd.read_csv(SOURCES["old_figure_input"])
    plotted[["pathway", "metric"]] = plotted.label.str.split(": ", expand=True)
    plotted["metric"] = plotted.metric.map({"activity frequency": METRICS[0], "fire extent": METRICS[1]})
    plotted = plotted.rename(columns={"percent_difference": "percent"}).set_index(key).sort_index()
    old_raw = pd.read_csv(SOURCES["old_pair_log_bootstrap"])
    old_raw = old_raw.loc[old_raw.analysis_subset.eq("primary_common_support")].assign(pathway=PATHWAYS[0])
    old_raw["metric"] = old_raw.metric.map({"n_fires_density": METRICS[0], "fire_size_density": METRICS[1]})
    old_raw = old_raw.dropna(subset=["metric"]).set_index(key).sort_index()
    boot_cols = ["paired_mean_log_difference", "log_bootstrap_ci_low", "log_bootstrap_ci_high"]
    rendered = plotted.copy()
    rendered.loc[old_raw.index, cols] = 100 * np.expm1(old_raw[boot_cols].to_numpy())
    path_index = full_fe.index[full_fe.index.get_level_values("pathway") != PATHWAYS[0]]
    rendered.loc[path_index, cols] = full_fe.loc[path_index, cols]
    np.testing.assert_allclose(rendered[cols], plotted[cols], rtol=RTOL, atol=ATOL)
    rendered["historical_interval_source"] = np.where(rendered.index.get_level_values("pathway") == PATHWAYS[0],
                                                       "P19 whole-pair bootstrap of mean paired log differences",
                                                       "P22 pair-clustered normal Wald from log1p pair-and-year fixed effects")
    errors = {"new_1204_original_scale_max_abs_percent_or_interval_difference": float(np.max(np.abs(data[cols] - selected[cols]))),
              "historical_0811_plot_source_max_abs_percent_or_interval_difference": float(np.max(np.abs(rendered[cols] - plotted[cols]))),
              "historical_FE_archive_max_abs_coefficient_interval_or_p_difference":
                  float(np.max(np.abs(full_fe[list(coefficient_map)].to_numpy() - legacy[list(coefficient_map.values())].to_numpy())))}
    return rendered.reset_index(), errors


def draw(table, directory):
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), sharey=True)
    intervals = table.set_index(["specification", "panel_version", "pathway", "metric"])
    keys = [(pathway, metric) for pathway in PATHWAYS for metric in METRICS]
    versions = [("v20240409", -0.12, "#986534"), ("v20260408", 0.12, "#287c83")]
    limits = [(-105, 185), (-30, 70)]
    for ax, spec, label, xlim in zip(axes, ["A_original_scale", "B_log1p_pair_year_FE"],
                              ["A  Arithmetic mean density contrast (%)", "B  Transformed log coefficient (%)"], limits, strict=True):
        ax.axvline(0, color="#657179", ls="--", lw=.8)
        for i, (pathway, metric) in enumerate(keys):
            for version, offset, color in versions:
                row = intervals.loc[spec, version, pathway, metric]
                ax.errorbar(row.percent, i + offset, xerr=[[row.percent-row.percent_ci_low], [row.percent_ci_high-row.percent]],
                            color=color, fmt="o", ms=4, capsize=2, label=version if i == 0 else None)
        sel = table.loc[table.specification.eq(spec)]
        assert sel.percent_ci_low.min() >= xlim[0] and sel.percent_ci_high.max() <= xlim[1]
        ax.set(xlabel=label, xlim=xlim)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(keys)), [p+" | "+("Events" if m == METRICS[0] else "Area") for p,m in keys])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.canvas.draw()
    bounds = np.asarray([ax.get_position().bounds for ax in axes])
    errors = np.ptp(bounds[:,1:], axis=0) * np.array([fig.get_figheight(),fig.get_figwidth(),fig.get_figheight()]) * 72
    assert errors.max() <= 1.5
    (directory/"panel_alignment.json").write_text(json.dumps(dict(axes=bounds.tolist(),
        differences_y_width_height_pt=errors.tolist(), tolerance_pt=1.5),indent=2)+"\n",encoding="utf-8")
    for ext in ["png", "pdf"]:
        fig.savefig(directory / f"estimator_diagnostic.{ext}", dpi=250)
    plt.close(fig)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(path):
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REBUILD / "68_final_supplement_1204/E14-Lite")
    parser.add_argument("--draw-only", action="store_true", help="Refresh diagnostics from the existing comparison table")
    args = parser.parse_args()
    destination = args.output.resolve()
    assert destination.is_relative_to(REBUILD / "68_final_supplement_1204"), "Use the isolated final-supplement directory"
    if args.draw_only:
        draw(pd.read_csv(destination/"common_support_estimates.csv"), destination)
        p = destination/"provenance.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["code"] = [record(path) for path in CODE]
        d["outputs"] = [record(path) for path in sorted(destination.iterdir()) if path.is_file() and path != p]
        p.write_text(json.dumps(d, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        return
    assert not destination.exists() or not any(destination.iterdir()), "Output directory already contains results"
    inputs = {key: record(path) for key, path in SOURCES.items()}
    old, new = read_inputs()
    (prior_common, updated_common), support = common_support(old, new)
    with threadpool_limits(limits=1):
        current, current_errors = fit_panels(updated_common, "v20260408", "common_2003_2022")
        historical, historical_errors = fit_panels(prior_common, "v20240409", "common_2003_2022")
        prior_full, full_errors = fit_panels(old.loc[old.common_eligible], "v20240409", "original_0811_2002_2023")
    comparison = pd.concat([historical, current], ignore_index=True)
    verification = pd.DataFrame(current_errors + historical_errors + full_errors)
    historical_source, archived_errors = check_reference(comparison, prior_full)
    bridge = pd.concat([pd.read_csv(SOURCES[key]).assign(ignition_land_cover=product) for key, product in
                        [("new_pre_c3s_effects", "GFA event-dominant class"), ("new_effects", "C3S class at ignition point")]],
                       ignore_index=True)
    assert inputs == {key: record(path) for key, path in SOURCES.items()}

    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in [("common_support_estimates", comparison), ("common_support", support),
                        ("historical_full_period_estimates", prior_full), ("historical_figure_source_trace", historical_source),
                        ("existing_v20260408_assignment_and_landcover_checks", bridge), ("independent_fixed_effects_checks", verification)]:
        frame.to_csv(destination / f"{name}.csv", index=False)
    draw(comparison, destination)
    qa = {"passed": True, "common_support_contrasts": len(comparison), "full_design_FE_checks": len(verification),
          "max_abs_formula_fixed_effects_difference": float(verification.max_abs_full_design_vs_orthogonal_FE.max()),
          "absolute_tolerance": ATOL, "relative_tolerance": RTOL, "tolerance_rationale": "Allow only float or archived CSV serialization rounding across equivalent computations",
          "reused_primary_registries_match": True, "old_new_common_eligibility_identical": True,
          "input_hashes_unchanged": True, **archived_errors}
    (destination / "verification.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    provenance = {"inputs": inputs, "code": [record(path) for path in CODE],
                  "analysis_command": f"python scripts/rebuild_v20260408/{Path(__file__).name}",
                  "support": "Intersection of same translated locations, sides, pathways, and eligible pair-years in 2003–2022",
                  "metrics": "Mapped raw event count or the sum of full mapped event area, per 1000 km2",
                  "source_versions_and_assignment": {"v20240409": "archived unique city assignments and nearest translated control; all-landscape P19 also filters to weighted GFA land-cover classes",
                                                       "v20260408": "independent pair-local point assignment on both sides, all mapped and duplicate-audited records"},
                  "land_cover": {"v20240409": "GFA event land cover grouping in numerator, independent C3S class-area denominator",
                                 "v20260408": "consistent same-snapshot C3S ignition-point class and class-area denominator"},
                  "bootstrap": {"seed": 20261016, "draws": 5000, "unit": "whole matched pair, both sides and all eligible years"},
                  "interpretation": "Same-estimator old/new comparison changes the entire input bundle. Exponentiated log coefficients are ratios on the shifted geometric-mean scale, not ratios of untransformed arithmetic mean densities. No new matching, raw satellite files or models for distance or causality.",
                  "outputs": [record(path) for path in sorted(destination.iterdir())]}
    (destination / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
