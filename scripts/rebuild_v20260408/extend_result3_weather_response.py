"""Add2023/24 weather using locked development thresholds; fit22-season panels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from audit_result3_selected_perimeters import sha, save_json
from compare_result3_weather_windows import climate_day, robust_series
from fit_result3_weather_response import fit_twfe, estimate_row

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "32_result3_extended_weather_response"
OLD = BASE / "16_result3_weather_response"
PREV = BASE / "15_result3_weather_window_sensitivity"
INPUT = BASE / "31_result3_weather_extension_inputs"
DAILY = ROOT / "outputs/multidimensional_fwi_robustness_pop1m"
KEY = ["city_id", "zone"]
METRICS = ["fwi98_days", "fwi95_days", "fwi_mean"]
RESPONSES = ["multi_exceed", "log_extent", "log_duration", "log_activity"]
PATHWAYS = ["Cropland-managed", "Open vegetation", "Forest", "Other"]


def initialize():
    assert not OUT.exists(), "Keep all previous outputs; do not rerun completed stages"
    extraction = json.loads((INPUT / "point_extraction_verification.json").read_text())
    assert extraction["status"] == "EXACT_POINT_DATE_EXTRACTION_PASS_ANNUAL_CALIBRATION_PENDING"
    assert sha(INPUT / "required_daily_fwi_extension.npy") == extraction["array_sha256"]
    prior = json.loads((BASE / "18_result3_crop_timing/analysis_freeze_manifest.json").read_text())
    protected = dict(prior["files"])
    sources = [Path(__file__), ROOT / "inputs/checkpoints/result3_weather_extension_spec_20261020.md",
        OLD / "model_unit_order.csv", OLD / "model_weather_area_coverage.csv", OLD / "model_response_panel.parquet",
        OLD / "global_calendar_scenarios.csv", OLD / "all_compatible_unit_tile_contributions.parquet",
        OLD / "unique_unit_cell_tile_weights.parquet", PREV / "cell_tile_weights.parquet",
        BASE / "20_result2_recent_holdout/recent_referenced_panel.csv.gz",
        INPUT / "point_extraction_verification.json", INPUT / "required_daily_fwi_extension.npy", INPUT / "required_daily_dates.csv",
        Path(__file__).with_name("fit_result3_weather_response.py"), Path(__file__).with_name("compare_result3_weather_windows.py")]
    manifests = [(PREV, pd.read_csv(PREV / "checkpoint_manifest.csv")), (OLD, pd.read_csv(OLD / "checkpoint_extension_manifest.csv"))]
    for folder, table in manifests:
        if "role" in table:
            table = table.loc[table.role.eq("surviving_calendar")]
        for row in table.itertuples(index=False):
            path = folder / row.file
            assert sha(path) == row.sha256
            sources.append(path)
    for name, digest in protected.items():
        assert sha(ROOT / name) == digest, name
    OUT.mkdir()
    (OUT / "recent_point_annual").mkdir()
    save_json(OUT / "analysis_contract.json", dict(status="AUTHORIZED_22SEASON_WEATHER_INCREMENT_BEFORE_NEW_ANNUAL_OR_MODEL_READ",
        authorization="2026-10-20 user: 如果补充完整后可以直接推进",
        specification="inputs/checkpoints/result3_weather_extension_spec_20261020.md",
        years=list(range(2003, 2025)), units=1046, cities=523, scenarios=500,
        fixed="Same development thresholds, source weights/missing mask, pathways,500savedcalendar scenarios, existing20year outcomes and weather contributions",
        incremental="Compute2023/24annualpointquantities, aggregate withfixedweights, standardize22seasons, same6plannedmodel/specificationfamilies",
        inference="Two-way city/fire-season clustered covariance; t21 for22seasons; city-only tNcity-1; two-response contrast BH per scenario/specification; no variance repair",
        no_old_threshold_or_geometry_recalculation=True, no_new_labels_or_word_methods_figures=True,
        protected_files=protected, source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources}))
    units = pd.read_csv(OLD / "model_unit_order.csv")
    coverage = pd.read_csv(OLD / "model_weather_area_coverage.csv")
    assert len(units) == 1046 and units.city_id.nunique() == 523
    units.to_csv(OUT / "model_unit_order.csv", index=False)
    coverage.to_csv(OUT / "model_weather_area_coverage.csv", index=False)
    return units, coverage, manifests


def recent_contributions(units, coverage, manifests):
    parts = pd.concat([pd.read_parquet(OLD / "unique_unit_cell_tile_weights.parquet", use_threads=False),
        pd.read_parquet(PREV / "cell_tile_weights.parquet", use_threads=False)], ignore_index=True)
    parts = parts.merge(units[KEY], on=KEY, validate="many_to_one")
    parts = parts.loc[parts.weather_valid & parts.area_km2.gt(0)]
    candidates = pd.read_parquet(OLD / "all_compatible_unit_tile_contributions.parquet", columns=["tile", "rule"], use_threads=False).drop_duplicates().sort_values(["tile", "rule"])
    old_dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(DAILY / "cems025_extracted_daily_dates.csv").date))
    new_dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(INPUT / "required_daily_dates.csv").date))
    old_values = np.load(DAILY / "cems025_extracted_daily_fwi.npy", mmap_mode="r", allow_pickle=False)
    new_values = np.load(INPUT / "required_daily_fwi_extension.npy", mmap_mode="r", allow_pickle=False)
    denominator = coverage.set_index(KEY).valid_area_km2
    rows, audit = [], []
    for rule_number, candidate in enumerate(candidates.itertuples(index=False)):
        tile, rule = candidate.tile, candidate.rule
        relevant = parts.loc[parts.tile.eq(tile)]
        ids = np.sort(relevant.point_id.unique()).astype(int)
        thresholds = np.full((2, 365, len(ids)), np.nan, dtype=np.float32)
        supplied = np.zeros(len(ids), dtype=int)
        for folder, table in manifests:
            selected = table.loc[table.tile.eq(tile) & table.rule.eq(rule)]
            if "role" in selected:
                selected = selected.loc[selected.role.eq("surviving_calendar")]
            for row in selected.itertuples(index=False):
                with np.load(folder / row.file, allow_pickle=False) as saved:
                    common, needed_index, source_index = np.intersect1d(ids, saved["point_ids"], return_indices=True)
                    thresholds[:, :, needed_index] = saved["thresholds"][:, :, source_index]
                    supplied[needed_index] += 1
        assert np.isfinite(thresholds).all() and (supplied == 1).all(), (tile, rule, "Missing/duplicate frozen threshold lineage")
        offset, month = map(int, rule.replace("o", "").replace("m", "").split("_"))
        annual = np.empty((2, len(ids), 3), dtype=np.float64)
        for yi, year in enumerate([2023, 2024]):
            start = pd.Timestamp(year+offset, month, 1)
            dates = pd.date_range(start, start+pd.DateOffset(years=1)-pd.Timedelta(days=1))
            values = np.empty((len(dates), len(ids)), dtype=np.float32)
            previous = dates <= old_dates[-1]
            for flag, index, source in [(previous, old_dates, old_values), (~previous, new_dates, new_values)]:
                positions = index.get_indexer(dates[flag])
                assert (positions >= 0).all()
                values[flag] = source[np.ix_(positions, ids)]
            assert np.isfinite(values).all() and (values >= 0).all(), (tile, rule, year, "Required date missing; do not change mask")
            days = climate_day(dates)
            annual[yi, :, 0] = (values > thresholds[1, days]).sum(axis=0)
            annual[yi, :, 1] = (values > thresholds[0, days]).sum(axis=0)
            annual[yi, :, 2] = values.mean(axis=0, dtype=np.float64)
        filename = f"{tile}_{rule}.npz"
        np.savez_compressed(OUT / "recent_point_annual" / filename, point_ids=ids, annual=annual, years=[2023, 2024])
        audit.append(dict(tile=tile, rule=rule, points=len(ids), quantities=annual.size, checkpoint_file=filename,
            sha256=sha(OUT / "recent_point_annual" / filename)))
        for key, unit in relevant.groupby(KEY, sort=True):
            weights = unit.groupby("point_id").area_km2.sum().reindex(ids, fill_value=0).to_numpy()
            result = np.einsum("ypm,p->ym", annual, weights)/denominator.loc[key]
            for i, year in enumerate([2023, 2024]):
                rows.append(dict(city_id=int(key[0]), zone=key[1], tile=tile, rule=rule, year=year,
                    component_valid_area_km2=float(weights.sum()), role="surviving_calendar",
                    **dict(zip(METRICS, map(float, result[i])))))
        if (rule_number+1) % 30 == 0:
            print(f"Recent annual weather: {rule_number+1}/{len(candidates)} fixed tile/rules", flush=True)
    pd.DataFrame(audit).to_csv(OUT / "recent_checkpoint_manifest.csv", index=False)
    zero_components = pd.read_parquet(OLD / "all_compatible_unit_tile_contributions.parquet",
        columns=KEY+["tile", "rule", "component_valid_area_km2"], use_threads=False).drop_duplicates()
    zero_components = zero_components.loc[zero_components.component_valid_area_km2.eq(0)]
    for component in zero_components.to_dict("records"):
        for year in [2023, 2024]:
            rows.append(dict(**component, year=year, role="surviving_calendar", **{metric:0. for metric in METRICS}))
    recent = pd.DataFrame(rows)
    assert not recent.duplicated(KEY+["tile", "rule", "year"]).any()
    recent.to_parquet(OUT / "recent_unit_tile_contributions.parquet", index=False)
    return recent


def panels(recent, units):
    scenarios = pd.read_csv(OLD / "global_calendar_scenarios.csv")
    scenarios.to_csv(OUT / "global_calendar_scenarios.csv", index=False)
    combined = pd.concat([pd.read_parquet(OLD / "all_compatible_unit_tile_contributions.parquet", use_threads=False), recent], ignore_index=True)
    combined.to_parquet(OUT / "all_compatible_unit_tile_contributions.parquet", index=False)
    lookup = {key:i for i, key in enumerate(units[KEY].itertuples(index=False, name=None))}
    groups = {}
    for key, group in combined.groupby(["tile", "rule"]):
        order = group.sort_values(KEY+["year"])
        target = np.array([lookup[k]*22+year-2003 for k, year in zip(order[KEY].itertuples(index=False, name=None), order.year)])
        assert len(np.unique(target)) == len(target)
        groups[key] = target, order[METRICS[:2]].to_numpy()
    raw = np.zeros((500, 1046*22, 2))
    for row in scenarios.itertuples(index=False):
        target, value = groups[(row.tile, row.rule)]
        raw[row.scenario, target] += value
    raw = raw.reshape(500, 1046, 22, 2)
    old_raw = np.load(OLD / "scenario_weather_raw.npy", mmap_mode="r", allow_pickle=False)
    np.testing.assert_allclose(raw[:, :, :20, :], old_raw, rtol=0, atol=0)
    z = np.empty_like(raw)
    branches = []
    for scenario in range(500):
        standard, fallback, constant = robust_series(raw[scenario].transpose(1, 0, 2))
        z[scenario] = standard.transpose(1, 0, 2)
        for metric in range(2):
            branches.append(dict(scenario=scenario, metric=METRICS[metric], mad_fallback_units=int(fallback[:, metric].sum()), constant_units=int(constant[:, metric].sum())))
    np.save(OUT / "scenario_weather_raw.npy", raw, allow_pickle=False)
    np.save(OUT / "scenario_weather_z.npy", z, allow_pickle=False)
    pd.DataFrame(branches).to_csv(OUT / "weather_standardization_branches.csv", index=False)
    response_old = pd.read_parquet(OLD / "model_response_panel.parquet", use_threads=False)
    response_recent = pd.read_csv(BASE / "20_result2_recent_holdout/recent_referenced_panel.csv.gz")
    response_recent = response_recent.merge(units[KEY+["pathway"]], on=KEY, suffixes=("", "_frozen"), validate="many_to_one")
    assert response_recent.pathway.eq(response_recent.pathway_frozen).all()
    for source, target in [("fire_size", "log_extent"), ("cumulative_duration", "log_duration"), ("activity_units_5km_7d", "log_activity")]:
        response_recent[target] = np.log1p(response_recent[source])
    columns = KEY+["year", "pathway", "multi_exceed", "fire_size", "cumulative_duration", "activity_units_5km_7d"]+RESPONSES[1:]
    response = pd.concat([response_old[columns], response_recent[columns]], ignore_index=True).sort_values(KEY+["year"]).reset_index(drop=True)
    response["multi_exceed"] = response.multi_exceed.astype(float)
    assert len(response) == 1046*22 and not response.duplicated(KEY+["year"]).any()
    assert response.groupby(KEY).size().eq(22).all() and np.isfinite(response[RESPONSES]).all().all()
    response.to_parquet(OUT / "model_response_panel.parquet", index=False)
    return z, response


def model_tables(z, response, units, coverage):
    labels = units.pathway.map({name:i for i, name in enumerate(PATHWAYS)}).to_numpy()
    cities = pd.factorize(units.city_id, sort=True)[0]
    y = response[RESPONSES].to_numpy().reshape(1046, 22, 4)
    full = np.ones(1046, dtype=bool)
    specifications = [("primary_fwi98", 0, full, "two_way", [0, 1]), ("companion_fwi95", 1, full, "two_way", [0, 1]),
        ("physical_companions_fwi98", 0, full, "two_way", [2, 3]),
        ("coverage90_fwi98", 0, coverage.valid_area_fraction.to_numpy() >= .90, "two_way", [0, 1]),
        ("city_covariance_fwi98", 0, full, "city", [0, 1]), ("dk3_covariance_fwi98", 0, full, "driscoll_kraay", [0, 1])]
    slopes, contrasts, covariances, samples = [], [], [], []
    for spec, metric, mask, covtype, response_ids in specifications:
        ncity = len(np.unique(cities[mask]))
        df = ncity-1 if covtype == "city" else min(ncity, 22)-1
        samples.append(dict(specification=spec, n_units=int(mask.sum()), n_cities=ncity, n_observations=int(mask.sum()*22), df_reference=df,
            **{f"units_{i}":int((labels[mask] == i).sum()) for i in range(4)}))
        for scenario in range(500):
            beta, matrices = fit_twfe(z[scenario, mask, :, metric], y[mask][:, :, response_ids], labels[mask], cities[mask], covtype)
            family = []
            for j, response_id in enumerate(response_ids):
                factor = 100. if response_id == 0 else 1.
                b, cov = beta[:, j]*factor, matrices[j]*factor**2
                meta = dict(specification=spec, scenario=scenario, response=RESPONSES[response_id], metric=METRICS[metric], covariance=covtype,
                    df_reference=df, minimum_covariance_eigenvalue=float(np.linalg.eigvalsh(cov).min()))
                for i, pathway in enumerate(PATHWAYS):
                    slopes.append(dict(**meta, pathway=pathway, **estimate_row(b, cov, np.eye(4)[i], df)))
                row = dict(**meta, contrast="Cropland-managed minus Open vegetation", **estimate_row(b, cov, np.array([1., -1., 0., 0.]), df))
                family.append(row)
                contrasts.append(row)
                covariances.extend(dict(specification=spec, scenario=scenario, response=RESPONSES[response_id], row=i, column=k,
                    covariance_value=float(cov[i, k])) for i in range(4) for k in range(4))
            qs = multipletests([r["p_value"] if np.isfinite(r["p_value"]) else 1 for r in family], method="fdr_bh")[1]
            for row, q in zip(family, qs):
                row["q_bh_two_response_family"] = float(q) if np.isfinite(row["p_value"]) else np.nan
        print(f"Extended weather models {spec}: 500 scenarios PASS fit", flush=True)
    pd.DataFrame(slopes).to_csv(OUT / "pathway_slopes.csv", index=False)
    table = pd.DataFrame(contrasts)
    table.to_csv(OUT / "cropland_open_contrasts.csv", index=False)
    pd.DataFrame(covariances).to_parquet(OUT / "coefficient_covariances.parquet", index=False)
    pd.DataFrame(samples).to_csv(OUT / "model_samples.csv", index=False)
    summaries = []
    for key, group in table.groupby(["specification", "response"]):
        summaries.append(dict(specification=key[0], response=key[1], scenarios=len(group),
            valid_inference=int(group.inference_status.eq("VALID_CONDITIONAL").sum()), negative_estimates=int(group.coefficient.lt(0).sum()),
            positive_estimates=int(group.coefficient.gt(0).sum()), coefficient_min=float(group.coefficient.min()), coefficient_max=float(group.coefficient.max()),
            conditional_ci_envelope_low=float(group.ci_low.min()), conditional_ci_envelope_high=float(group.ci_high.max()),
            bh_q_below_05=int(group.q_bh_two_response_family.lt(.05).sum()), bh_q_min=float(group.q_bh_two_response_family.min()),
            bh_q_max=float(group.q_bh_two_response_family.max()), indefinite_covariance_matrices=int(group.minimum_covariance_eigenvalue.lt(0).sum())))
    pd.DataFrame(summaries).to_csv(OUT / "scenario_contrast_summary.csv", index=False)
    return summaries


def main():
    units, coverage, manifests = initialize()
    recent = recent_contributions(units, coverage, manifests)
    z, response = panels(recent, units)
    with threadpool_limits(limits=1):
        summaries = model_tables(z, response, units, coverage)
    contract = json.loads((OUT / "analysis_contract.json").read_text())
    for mapping in [contract["source_sha256"], contract["protected_files"]]:
        for path, digest in mapping.items():
            assert sha(ROOT / path) == digest, path
    save_json(OUT / "summary.json", dict(status="EXTENDED_WEATHER_COMPUTED_INDEPENDENT_VERIFICATION_PENDING",
        units=1046, cities=523, seasons=22, scenarios=500, contrast_summaries=summaries,
        old_thresholds_and_contributions_unchanged=True, no_figures_or_manuscript_edits=True))
    save_json(OUT / "delivery_manifest.json", {str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob("*") if p.is_file()})


if __name__ == "__main__":
    main()
