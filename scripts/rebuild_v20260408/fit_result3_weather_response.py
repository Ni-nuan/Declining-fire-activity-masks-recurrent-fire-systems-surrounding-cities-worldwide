"""Prospectively specified, coherent-calendar weather response models.

Only the new 16 directory is written. Historical classifiers and main scripts
are never executed; the verified window helper functions are reused explicitly.
"""
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

import compare_result3_weather_windows as windows

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rebuild_v20260408/16_result3_weather_response"
PREV = ROOT / "outputs/rebuild_v20260408/15_result3_weather_window_sensitivity"
REC = ROOT / "outputs/rebuild_v20260408/14_result3_fire_season_recovery"
QA = ROOT / "outputs/rebuild_v20260408/13_result3_weather_readiness"
OLD = ROOT / "outputs/multidimensional_fwi_robustness_pop1m"
KEYS = ["city_id", "zone"]
PATHWAYS = ["Cropland-managed", "Open vegetation", "Forest", "Other"]
RESPONSES = ["multi_exceed", "log_extent", "log_duration", "log_activity"]
YEARS = np.arange(2003, 2023)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                        allow_nan=False), encoding="utf-8")


def preflight():
    assert not (OUT / "summary.json").exists(), "Preserve completed models"
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    assert contract["status"] == "PROSPECTIVE_AUTHOR_APPROVED_WEATHER_RESPONSE_SCENARIOS"
    protected = json.loads((PREV / "provenance.json").read_text(encoding="utf-8"))["protected_files"]
    for folder in [PREV, ROOT / "outputs/rebuild_v20260408/12_result3_landscape_composition"]:
        for path in folder.rglob("*"):
            if path.is_file():
                protected[str(path.relative_to(ROOT))] = digest(path)
    for path in [Path(windows.__file__),
                 ROOT / "outputs/rebuild_v20260408/04_fig1c_development/development_referenced_panel.csv.gz",
                 ROOT / "outputs/rebuild_v20260408/01_smoke_2003/working_city_subbands.parquet"]:
        name = str(path.relative_to(ROOT))
        if name in protected:
            assert digest(path) == protected[name], name
        else:
            protected[name] = digest(path)
    for name, expected in protected.items():
        assert digest(ROOT / name) == expected, name
    dump("preflight.json", dict(contract_sha256=digest(OUT / "analysis_contract.json"),
                                script_sha256=digest(Path(__file__)), protected_files=protected))
    print(f"Preflight PASS: {len(protected)} protected files", flush=True)
    return protected


def complete_unique_weights(points, registry, overlap):
    """Extend, not rerun, the verified 282-unit spatial split."""
    unique = registry.loc[registry.comparison_status.eq("unique_calendar_no_comparison_needed"), KEYS]
    needed = overlap.merge(unique, on=KEYS, validate="many_to_one")
    bands = gpd.read_parquet(ROOT / "outputs/rebuild_v20260408/01_smoke_2003/working_city_subbands.parquet",
                             columns=[*KEYS, "geometry"])
    rings = bands.merge(unique, on=KEYS).to_crs(windows.MOLL).dissolve(by=KEYS).reset_index()
    weights = pd.read_parquet(OLD / "cems025_city_zone_area_weights.parquet").merge(unique, on=KEYS)
    cells = gpd.GeoDataFrame(points[["point_id", "lat_index", "lon_index"]],
        geometry=gpd.GeoSeries(shapely.box(points.longitude.to_numpy() - .125,
        points.latitude.to_numpy() - .125, points.longitude.to_numpy() + .125,
        points.latitude.to_numpy() + .125), crs="EPSG:4326")).to_crs(windows.MOLL)
    parts = weights.merge(cells, on=["lat_index", "lon_index"], validate="many_to_one").merge(
        rings.rename(columns={"geometry": "ring"}), on=KEYS, validate="many_to_one")
    geometry = shapely.intersection(parts.geometry.to_numpy(), parts.ring.to_numpy())
    assert np.allclose(shapely.area(geometry) / 1e6, parts.intersection_km2, rtol=1e-6, atol=.001)
    parts = gpd.GeoDataFrame(parts.drop(columns=["geometry", "ring"]), geometry=geometry, crs=windows.MOLL)
    parts["source_row"] = np.arange(len(parts))
    tiles = windows.tile_grid(needed.tile.unique())
    coarse, coarse_error = windows.split_parts(parts, tiles, 1000)
    fine, fine_error = windows.split_parts(parts, tiles, 500)
    index = ["source_row", "tile"]
    compare = coarse.set_index(index).area_km2.to_frame("coarse").join(
        fine.set_index(index).area_km2.rename("fine"), how="outer").fillna(0)
    denom = compare.index.get_level_values("source_row").map(parts.set_index("source_row").intersection_km2)
    discrepancy = np.abs(compare.fine - compare.coarse) / np.asarray(denom)
    assert discrepancy.max() <= 1e-5
    missing = pd.read_csv(QA / "all_days_missing_weather_points.csv").point_id
    fine["weather_valid"] = ~fine.point_id.isin(missing)
    fine.to_parquet(OUT / "unique_unit_cell_tile_weights.parquet", index=False)
    coverage = fine.groupby(KEYS).area_km2.sum().to_frame("all_area_km2")
    coverage["valid_area_km2"] = fine[fine.weather_valid].groupby(KEYS).area_km2.sum()
    assert len(coverage) == 766 and coverage.valid_area_km2.gt(0).all()
    coverage["valid_area_fraction"] = coverage.valid_area_km2 / coverage.all_area_km2
    coverage.to_csv(OUT / "unique_unit_weather_area_coverage.csv")
    dump("geometry_extension_qa.json", dict(source_cell_parts=len(parts), split_rows=len(fine),
        coarse_area_relative_error=coarse_error, fine_area_relative_error=fine_error,
        maximum_normalized_resolution_difference=float(discrepancy.max()), unique_units=len(coverage)))
    return fine, coverage


def complete_unique_weather(parts, coverage, candidates, dates, points):
    """Use verified existing annual point quantities; compute new points only."""
    cached = np.load(OLD / "cems025_extracted_daily_fwi.npy", mmap_mode="r", allow_pickle=False)
    prior = pd.read_csv(PREV / "checkpoint_manifest.csv")
    days = windows.climate_day(dates)
    records, manifest = [], []
    (OUT / "checkpoint_extensions").mkdir(exist_ok=True)
    for tile, component in parts.groupby("tile", sort=True):
        rules = candidates[candidates.tile.eq(tile) & candidates.full_compatible]
        assert len(rules) == 1, tile
        offset, month = int(rules.iloc[0].start_year_offset), int(rules.iloc[0].start_month)
        rule = f"o{offset}_m{month:02d}"
        ids = np.sort(component.loc[component.weather_valid, "point_id"].unique()).astype(int)
        annual = np.empty((20, len(ids), 3))
        existing = prior[prior.tile.eq(tile) & prior.rule.eq(rule) & prior.role.eq("surviving_calendar")]
        reused = np.array([], dtype=int)
        if len(existing):
            assert len(existing) == 1
            with np.load(PREV / existing.iloc[0].file, allow_pickle=False) as saved:
                reused = np.intersect1d(ids, saved["point_ids"])
                annual[:, np.searchsorted(ids, reused)] = saved["annual"][:, np.searchsorted(saved["point_ids"], reused)]
        added = np.setdiff1d(ids, reused)
        bounds = windows.window_indices(dates, offset, month)
        if len(added):
            values = np.asarray(cached[:, added])
            thresholds, extra, support = windows.calibrated_weather(values, days, bounds)
            annual[:, np.searchsorted(ids, added)] = extra
            path = OUT / "checkpoint_extensions" / f"{tile}_{rule}.npz"
            np.savez_compressed(path, point_ids=added, thresholds=thresholds, annual=extra,
                                support=np.asarray(support), windows=np.asarray(bounds), rule=[offset, month])
            manifest.append(dict(tile=tile, rule=rule, added_points=len(added), reused_points=len(reused),
                file=str(path.relative_to(OUT)), sha256=digest(path)))
        assert np.isfinite(annual).all()
        for (city_id, zone), unit in component.groupby(KEYS):
            land = unit[unit.weather_valid]
            grouped = land.groupby("point_id").area_km2.sum().reindex(ids, fill_value=0).to_numpy()
            contribution = np.einsum("ypm,p->ym", annual, grouped) / coverage.loc[(city_id, zone), "valid_area_km2"]
            for i, year in enumerate(YEARS):
                row = dict(city_id=int(city_id), zone=zone, tile=tile, rule=rule, year=int(year),
                           component_valid_area_km2=float(grouped.sum()), role="surviving_calendar")
                row.update({name:float(contribution[i, j]) for j, name in enumerate(windows.METRICS)})
                records.append(row)
        print(f"Unique weather {tile}/{rule}: {len(added)} new, {len(reused)} reused points", flush=True)
    pd.DataFrame(manifest).to_csv(OUT / "checkpoint_extension_manifest.csv", index=False)
    result = pd.DataFrame(records)
    result.to_parquet(OUT / "unique_unit_tile_contributions.parquet", index=False)
    return result


def scenario_table(candidates, tiles):
    rng = np.random.default_rng(20261019)
    records = []
    # Draw in scenario-major, sorted-tile order, saved before response values.
    rules = {tile:list(candidates.loc[candidates.tile.eq(tile) & candidates.full_compatible,
        ["start_year_offset", "start_month"]].sort_values(["start_year_offset", "start_month"]).itertuples(index=False, name=None))
        for tile in sorted(tiles)}
    assert all(rules.values())
    for scenario in range(500):
        for tile, options in rules.items():
            choice = 0 if scenario == 0 else len(options)-1 if scenario == 1 else (
                int(rng.integers(len(options))) if len(options) > 1 else 0)
            offset, month = options[choice]
            records.append(dict(scenario=scenario, tile=tile, rule=f"o{offset}_m{month:02d}",
                                start_year_offset=int(offset), start_month=int(month)))
    return pd.DataFrame(records)


def weather_panels(contributions, units, scenarios):
    index = pd.MultiIndex.from_frame(units[KEYS])
    unit_lookup = {key:i for i, key in enumerate(index)}
    groups = {}
    for (tile, rule), frame in contributions.groupby(["tile", "rule"]):
        ordered = frame.sort_values([*KEYS, "year"])
        keys = list(ordered[KEYS].itertuples(index=False, name=None))
        target = np.asarray([unit_lookup[key]*20+int(year)-2003 for key, year in zip(keys, ordered.year)])
        assert len(np.unique(target)) == len(target)
        groups[tile, rule] = (target, ordered[windows.METRICS[:2]].to_numpy())
    raw = np.zeros((500, len(units)*20, 2))
    for row in scenarios.itertuples(index=False):
        target, values = groups[row.tile, row.rule]
        raw[row.scenario, target] += values
    raw = raw.reshape(500, len(units), 20, 2)
    z = np.empty_like(raw)
    branch_rows = []
    for scenario in range(500):
        standardized, fallback, constant = windows.robust_series(raw[scenario].transpose(1, 0, 2))
        z[scenario] = standardized.transpose(1, 0, 2)
        for metric in range(2):
            branch_rows.append(dict(scenario=scenario, metric=windows.METRICS[metric],
                mad_fallback_units=int(fallback[:, metric].sum()), constant_units=int(constant[:, metric].sum())))
    assert np.isfinite(z).all()
    np.save(OUT / "scenario_weather_raw.npy", raw, allow_pickle=False)
    np.save(OUT / "scenario_weather_z.npy", z, allow_pickle=False)
    pd.DataFrame(branch_rows).to_csv(OUT / "weather_standardization_branches.csv", index=False)
    return z


def demean(array):
    return array-array.mean(axis=1, keepdims=True)-array.mean(axis=0, keepdims=True)+array.mean(axis=(0, 1), keepdims=True)


def cluster_meat(score, groups):
    _, inverse = np.unique(groups, return_inverse=True)
    n_groups = int(inverse.max())+1
    summed = np.zeros((n_groups, score.shape[1]))
    np.add.at(summed, inverse, score)
    correction = n_groups/(n_groups-1)*(len(score)-1)/len(score)
    return summed.T@summed*correction


def fit_twfe(weather, y, labels, cities, covariance="two_way"):
    nunit, ntime = weather.shape
    x = demean(weather[:, :, None]*(labels[:, None, None] == np.arange(4)[None, None, :]))
    yy = demean(y)
    xx = x.reshape(-1, 4)
    if np.linalg.matrix_rank(xx) != 4:
        raise ValueError("Weather interactions are not full rank; no automatic dropped slope")
    bread = np.linalg.inv(xx.T@xx)
    beta = bread@xx.T@yy.reshape(-1, y.shape[-1])
    residual = yy.reshape(-1, y.shape[-1])-xx@beta
    city = np.repeat(cities, ntime)
    season = np.tile(np.arange(ntime), nunit)
    city_time = city*ntime+season
    n = len(xx)
    scale = n/(n-(nunit+ntime-1)-4)
    covariances = []
    for response in range(y.shape[-1]):
        score = xx*residual[:, response, None]
        if covariance == "two_way":
            meat = cluster_meat(score, city)+cluster_meat(score, season)-cluster_meat(score, city_time)
        elif covariance == "city":
            meat = cluster_meat(score, city)
        elif covariance == "driscoll_kraay":
            scores = score.reshape(nunit, ntime, 4).sum(axis=0)
            meat = scores.T@scores
            for lag in range(1, 4):
                cross = scores[lag:].T@scores[:-lag]
                meat += (1-lag/4)*(cross+cross.T)
        else:
            raise ValueError(covariance)
        cov = bread@meat@bread*scale
        covariances.append((cov+cov.T)/2)
    return beta, np.asarray(covariances)


def estimate_row(beta, covariance, contrast, df):
    coefficient = float(contrast@beta)
    variance = float(contrast@covariance@contrast)
    if variance <= 0:
        return dict(coefficient=coefficient, variance=variance, std_error=np.nan,
                    ci_low=np.nan, ci_high=np.nan, p_value=np.nan,
                    inference_status="NONPOSITIVE_VARIANCE_NOT_REPAIRED")
    se = np.sqrt(variance)
    critical = t.ppf(.975, df)
    return dict(coefficient=coefficient, variance=variance, std_error=float(se),
                ci_low=float(coefficient-critical*se), ci_high=float(coefficient+critical*se),
                p_value=float(2*t.sf(abs(coefficient/se), df)), inference_status="VALID_CONDITIONAL")


def model_tables(z, response, units, coverage):
    labels = units.pathway.map({name:i for i, name in enumerate(PATHWAYS)}).to_numpy()
    assert np.isfinite(labels).all()
    cities = pd.factorize(units.city_id, sort=True)[0]
    y = response[RESPONSES].to_numpy().reshape(len(units), 20, 4)
    high_coverage = coverage.valid_area_fraction.to_numpy() >= .90
    specifications = [
        ("primary_fwi98", 0, np.ones(len(units), bool), "two_way", [0, 1]),
        ("companion_fwi95", 1, np.ones(len(units), bool), "two_way", [0, 1]),
        ("physical_companions_fwi98", 0, np.ones(len(units), bool), "two_way", [2, 3]),
        ("coverage90_fwi98", 0, high_coverage, "two_way", [0, 1]),
        ("city_covariance_fwi98", 0, np.ones(len(units), bool), "city", [0, 1]),
        ("dk3_covariance_fwi98", 0, np.ones(len(units), bool), "driscoll_kraay", [0, 1])]
    slopes, contrasts, covariance_rows, sample_rows = [], [], [], []
    for spec, metric, mask, covtype, response_ids in specifications:
        ncity = len(np.unique(cities[mask]))
        df = ncity-1 if covtype == "city" else 19
        selected_y = y[mask][:, :, response_ids]
        sample_rows.append(dict(specification=spec, n_units=int(mask.sum()), n_cities=ncity,
            n_observations=int(mask.sum()*20), df_reference=df,
            **{f"units_{i}":int((labels[mask] == i).sum()) for i in range(4)}))
        for scenario in range(500):
            beta, covs = fit_twfe(z[scenario, mask, :, metric], selected_y, labels[mask], cities[mask], covtype)
            family = []
            for j, response_id in enumerate(response_ids):
                factor = 100. if response_id == 0 else 1.
                b, cov = beta[:, j]*factor, covs[j]*factor**2
                metadata = dict(specification=spec, scenario=scenario, response=RESPONSES[response_id],
                    metric=windows.METRICS[metric], covariance=covtype, df_reference=df,
                    minimum_covariance_eigenvalue=float(np.linalg.eigvalsh(cov).min()))
                for i, pathway in enumerate(PATHWAYS):
                    slopes.append(dict(**metadata, pathway=pathway, **estimate_row(b, cov, np.eye(4)[i], df)))
                contrast = np.array([1., -1., 0., 0.])
                row = dict(**metadata, contrast="Cropland-managed minus Open vegetation",
                           **estimate_row(b, cov, contrast, df))
                contrasts.append(row)
                family.append(row)
                covariance_rows.extend(dict(specification=spec, scenario=scenario, response=RESPONSES[response_id],
                    row=i, column=k, covariance_value=float(cov[i, k])) for i in range(4) for k in range(4))
            # Keep both planned tests in the family if one variance is invalid.
            adjusted = multipletests([r["p_value"] if np.isfinite(r["p_value"]) else 1. for r in family], method="fdr_bh")[1]
            for row, q in zip(family, adjusted):
                row["q_bh_two_response_family"] = float(q) if np.isfinite(row["p_value"]) else np.nan
        print(f"Models {spec}: 500 scenarios, {int(mask.sum())} units, {ncity} city clusters", flush=True)
    pd.DataFrame(slopes).to_csv(OUT / "pathway_slopes.csv", index=False)
    contrast_table = pd.DataFrame(contrasts)
    contrast_table.to_csv(OUT / "cropland_open_contrasts.csv", index=False)
    pd.DataFrame(covariance_rows).to_parquet(OUT / "coefficient_covariances.parquet", index=False)
    pd.DataFrame(sample_rows).to_csv(OUT / "model_samples.csv", index=False)
    summaries = []
    for (spec, response_name), group in contrast_table.groupby(["specification", "response"]):
        valid = group.inference_status.eq("VALID_CONDITIONAL")
        summaries.append(dict(specification=spec, response=response_name, scenarios=len(group),
            valid_inference=int(valid.sum()), negative_estimates=int(group.coefficient.lt(0).sum()),
            positive_estimates=int(group.coefficient.gt(0).sum()),
            coefficient_min=float(group.coefficient.min()), coefficient_max=float(group.coefficient.max()),
            conditional_ci_envelope_low=float(group.ci_low.min()), conditional_ci_envelope_high=float(group.ci_high.max()),
            bh_q_below_05=int(group.q_bh_two_response_family.lt(.05).sum()),
            bh_q_min=float(group.q_bh_two_response_family.min()), bh_q_max=float(group.q_bh_two_response_family.max()),
            indefinite_covariance_matrices=int(group.minimum_covariance_eigenvalue.lt(0).sum())))
    pd.DataFrame(summaries).to_csv(OUT / "scenario_contrast_summary.csv", index=False)
    return summaries


def main():
    protected = preflight()
    registry = pd.read_csv(PREV / "all_unit_registry.csv")
    labels = pd.read_csv(ROOT / "outputs/rebuild_v20260408/12_result3_landscape_composition/unit_composition.csv")
    registry = registry.merge(labels, on=KEYS, validate="one_to_one")
    registry["weather_model_status"] = np.where(registry.comparison_status.eq("fixed_rule_contradiction"),
        "UNASSIGNED_H12V10_RETAINED_IN_STUDY", "INCLUDED_WEATHER_MODEL")
    assert registry.loc[registry.weather_model_status.str.startswith("UNASSIGNED"), "city_id"].tolist() == [1375, 1375]
    registry.to_csv(OUT / "all_unit_model_registry.csv", index=False)
    units = registry[registry.weather_model_status.eq("INCLUDED_WEATHER_MODEL")].sort_values(KEYS).reset_index(drop=True)
    assert len(units) == 1046 and units.city_id.nunique() == 523
    units.to_csv(OUT / "model_unit_order.csv", index=False)
    overlap = pd.read_csv(REC / "unit_tile_recovery_coverage.csv")
    candidates = pd.read_csv(REC / "candidate_windows.csv")
    active_overlap = overlap.merge(units[KEYS], on=KEYS, validate="many_to_one")
    scenarios = scenario_table(candidates, active_overlap.tile.unique())
    scenarios.to_csv(OUT / "global_calendar_scenarios.csv", index=False)
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(OLD / "cems025_extracted_daily_dates.csv").date))
    weights = pd.read_parquet(OLD / "cems025_city_zone_area_weights.parquet")
    points = weights[["lat_index", "lon_index", "latitude", "longitude"]].drop_duplicates().sort_values(["lat_index", "lon_index"]).reset_index(drop=True)
    points["point_id"] = points.index
    parts, unique_coverage = complete_unique_weights(points, registry, overlap)
    print("Unique-unit geometry extension PASS", flush=True)
    added = complete_unique_weather(parts, unique_coverage, candidates, dates, points)
    previous = pd.read_parquet(PREV / "unit_tile_candidate_contributions.parquet")
    previous = previous[previous.role.eq("surviving_calendar")].merge(units[KEYS], on=KEYS, validate="many_to_one")
    assert not set(map(tuple, added[KEYS].drop_duplicates().to_numpy())) & set(map(tuple, previous[KEYS].drop_duplicates().to_numpy()))
    contributions = pd.concat([previous, added], ignore_index=True)
    contributions.to_parquet(OUT / "all_compatible_unit_tile_contributions.parquet", index=False)
    coverage = pd.concat([pd.read_csv(PREV / "unit_weather_area_coverage.csv"), unique_coverage.reset_index()], ignore_index=True)
    coverage = units[KEYS].merge(coverage, on=KEYS, validate="one_to_one")
    assert len(coverage) == 1046 and coverage.valid_area_km2.gt(0).all()
    coverage.to_csv(OUT / "model_weather_area_coverage.csv", index=False)
    z = weather_panels(contributions, units, scenarios)
    # First response-value read occurs only after contract, preflight and scenarios.
    source = ROOT / "outputs/rebuild_v20260408/04_fig1c_development/development_referenced_panel.csv.gz"
    data = pd.read_csv(source, usecols=[*KEYS, "year", "pathway", "multi_exceed", "fire_size",
                                      "cumulative_duration", "activity_units_5km_7d", "classification_period"])
    assert sorted(data.year.unique()) == YEARS.tolist() and len(data) == 1048*20
    assert not data.duplicated([*KEYS, "year"]).any()
    assert data.groupby(KEYS).size().eq(20).all()
    selected = data.merge(units[KEYS+["pathway"]], on=KEYS, suffixes=("", "_frozen"), validate="many_to_one")
    assert selected.pathway.eq(selected.pathway_frozen).all()
    assert selected.multi_exceed.isin([False, True, 0, 1]).all()
    selected["multi_exceed"] = selected.multi_exceed.astype(float)
    for raw, target in [("fire_size", "log_extent"), ("cumulative_duration", "log_duration"),
                        ("activity_units_5km_7d", "log_activity")]:
        assert np.isfinite(selected[raw]).all() and selected[raw].ge(0).all()
        selected[target] = np.log1p(selected[raw])
    selected = selected.sort_values([*KEYS, "year"]).reset_index(drop=True)
    assert len(selected) == 1046*20
    assert np.array_equal(selected[KEYS].drop_duplicates().to_numpy(), units[KEYS].to_numpy())
    selected.to_parquet(OUT / "model_response_panel.parquet", index=False)
    summaries = model_tables(z, selected, units, coverage)
    for name, expected in protected.items():
        assert digest(ROOT / name) == expected, name
    dump("summary.json", dict(status="MODELS_COMPLETE_PENDING_INDEPENDENT_VERIFICATION_AUTHOR_REVIEW",
        units=1046, cities=523, years=20, scenarios=500, no_calendar_selected=True,
        no_holdout_fire_records_read=True, no_figures_or_manuscript_edits=True,
        protected_files_unchanged=len(protected), contrast_summaries=summaries))
    dump("provenance.json", dict(contract_sha256=digest(OUT / "analysis_contract.json"),
        script_sha256=digest(Path(__file__)), protected_files=protected,
        outputs={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob("*") if p.is_file() and p.name != "provenance.json"}))
    print("Models complete; independent verification required", flush=True)


if __name__ == "__main__":
    main()
