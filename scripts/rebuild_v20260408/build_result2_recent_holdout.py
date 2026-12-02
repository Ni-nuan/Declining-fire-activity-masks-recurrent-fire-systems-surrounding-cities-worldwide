"""Evaluate the locked recent-period design; no tuning or holdout-model fitting."""

from datetime import datetime, timezone
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from scipy.stats import rankdata

from audit_fig1a_readiness import ROOT, digest
from build_fig1c_development import legacy_module
from smoke_test_2003 import add_activity_keys, aggregate_panel, check_event_ids, KEYS
from prepare_result2_recent_holdout import OUT, BASE, KEY, DENS, SCORES, write_json


YEARS = [2023, 2024]
METRICS = ["extent", "persistence", "activity"]


def validate_lock():
    lock = json.loads((OUT / "pre_outcome_lock.json").read_text(encoding="utf-8"))
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    for name, sha in lock["files"].items():
        assert digest(OUT / name) == sha, name
    for item in contract["inputs"].values():
        assert digest(ROOT / item["path"]) == item["sha256"], item["path"]
    for name, sha in contract["protected_files"].items():
        assert digest(ROOT / name) == sha, name
    return lock, contract


def read_year(year, bands, zones):
    assert year in YEARS
    archive = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
    source = f"/vsizip/{archive.as_posix()}/GFA_v20260408_ignitions_{year}.shp"
    events = pyogrio.read_dataframe(source, columns=["fire_ID", "lat", "lon", "size", "duration", "start_date", "end_date", "landcover", "MODIS_tile"], use_arrow=True, fid_as_index=True)
    qa = {"year": year, "raw_records": len(events), "source": source}
    assert events.crs == "EPSG:4326"
    for column in ["fire_ID", "lat", "lon", "size", "duration"]:
        events[column] = pd.to_numeric(events[column], errors="raise")
    for column in ["start_date", "end_date"]:
        events[column] = pd.to_datetime(events[column], errors="raise")
    checks = {
        "nonfinite_numeric": int((~np.isfinite(events[["fire_ID", "lat", "lon", "size", "duration"]]).all(axis=1)).sum()),
        "bad_dates": int((events[["start_date", "end_date"]].isna().any(axis=1) | events.end_date.lt(events.start_date)).sum()),
        "nonpositive": int((events["size"].le(0) | events.duration.le(0)).sum()),
        "noninteger": int((events.fire_ID.mod(1).ne(0) | events.duration.mod(1).ne(0)).sum()),
        "invalid_coordinates": int((~events.lat.between(-90, 90) | ~events.lon.between(-180, 180)).sum()),
        "invalid_geometry": int((events.geometry.isna() | events.geometry.is_empty | ~events.geometry.is_valid | events.geom_type.ne("Point")).sum())}
    qa["checks"] = checks
    write_json(f"event_qa_{year}.json", qa)
    assert not any(checks.values()), checks
    duplicate = events.fire_ID.duplicated(keep=False)
    if duplicate.any():
        full = pyogrio.read_dataframe(source, fids=events.index[duplicate].to_numpy(), use_arrow=False)
        assert not full.drop_duplicates().fire_ID.duplicated().any(), "Conflicting complete source records"
    events, qa["exact_duplicates_removed"] = check_event_ids(events)
    qa["max_geometry_coordinate_difference_degrees"] = float(max((events.geometry.x-events.lon).abs().max(), (events.geometry.y-events.lat).abs().max()))
    assert qa["max_geometry_coordinate_difference_degrees"] <= 1e-3
    events["year"] = year
    events["source_fid"] = events.index.to_numpy()
    events["fire_ID"] = events.fire_ID.astype(np.int64)
    events["duration"] = events.duration.astype(np.int64)
    joined = gpd.sjoin(events, bands[["city_id", "zone", "band", "geometry"]], how="inner", predicate="within")
    matched = joined.drop(columns="index_right").drop_duplicates(KEYS).copy()
    assert not matched.duplicated(["city_id", "year", "fire_ID"]).any()
    candidates = pd.read_csv(BASE / "14_result3_fire_season_recovery/candidate_windows.csv")
    compatibility = []
    for tile, frame in matched.groupby("MODIS_tile"):
        rules = candidates.loc[candidates.tile.eq(tile) & candidates.full_compatible]
        assert len(rules), f"No development-compatible calendar for matched tile {tile}"
        compatible = 0
        for rule in rules.itertuples():
            start = pd.Timestamp(year + int(rule.start_year_offset), int(rule.start_month), 1)
            end = start + pd.DateOffset(years=1)
            compatible += int(frame.start_date.ge(start).all() and frame.start_date.lt(end).all())
        compatibility.append({"tile": tile, "year": year, "development_candidates": len(rules), "compatible_with_recent_dates": compatible})
        assert compatible, f"Recent dates contradict all frozen calendar candidates: {tile}"
    pd.DataFrame(compatibility).to_csv(OUT / f"calendar_encoding_check_{year}.csv", index=False)
    matched = add_activity_keys(matched)
    panel = aggregate_panel(matched, zones, year)
    assert len(panel) == 1046 and panel.raw_event_count.sum() == len(matched)
    np.testing.assert_allclose(panel.fire_size.sum(), matched["size"].sum(), rtol=1e-12)
    assert panel.cumulative_duration.sum() == matched.duration.sum()
    qa.update({"matched_links": len(matched), "matched_distinct_events": int(matched.fire_ID.nunique()),
        "no_event_units": int((~panel.has_matched_events).sum()), "aggregation_closed": True,
        "date_span_duration_mismatches": int(events.duration.ne((events.end_date-events.start_date).dt.days+1).sum()),
        "field_or_landcover_exclusions": False})
    matched.to_parquet(OUT / f"matched_events_{year}.parquet", index=False)
    panel.to_csv(OUT / f"components_{year}.csv", index=False)
    write_json(f"event_qa_{year}.json", qa)
    print(f"{year}: {len(events):,} source records; {len(matched):,} links; aggregation passed", flush=True)
    return panel


def classify(panel, history):
    legacy = legacy_module()
    data = panel.merge(history[KEY + ["region", "pathway"] + [m+"_fixed_reference" for m in METRICS]], on=KEY, validate="many_to_one").reset_index(drop=True)
    hierarchy = [(["year", "region", "zone", "pathway"], "region_zone_pathway"),
                 (["year", "region", "zone"], "region_zone"),
                 (["year", "zone", "pathway"], "global_zone_pathway"), (["year", "zone"], "global_zone")]
    for metric in METRICS:
        ref = pd.Series(np.nan, index=data.index)
        count = pd.Series(0, index=data.index)
        scope = pd.Series("", index=data.index)
        for cols, name in hierarchy:
            candidate, n = legacy.loo_reference(data, metric+"_density", cols)
            fill = ref.isna() & candidate.notna()
            ref.loc[fill], count.loc[fill], scope.loc[fill] = candidate.loc[fill], n.loc[fill], name
        assert ref.notna().all() and ref.gt(0).all() and count.ge(10).all()
        data[metric+"_reference"] = ref
        data[metric+"_reference_n"] = count
        data[metric+"_reference_scope"] = scope
        data[metric+"_flag"] = data[metric+"_density"].gt(ref)
        data[metric+"_fixed_flag"] = data[metric+"_density"].gt(data[metric+"_fixed_reference"])
    data["multi_exceed"] = data[[m+"_flag" for m in METRICS]].sum(axis=1).ge(2)
    data["fixed_multi_exceed"] = data[[m+"_fixed_flag" for m in METRICS]].sum(axis=1).ge(2)
    return data


def auc(y, scores):
    y = np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return np.full(scores.shape[1], np.nan)
    return (rankdata(scores, axis=0)[y].sum(axis=0)-n1*(n1+1)/2)/(n1*n0)


def statistics(history, outcomes, prediction):
    group = history.recurrent_multi.to_numpy(bool)
    score = history[SCORES].to_numpy(float)
    pred_columns = [family+model for family in ("logistic", "shallow_hgb") for model in ("_M0", "_M1")]
    pred = prediction[pred_columns].to_numpy(float)
    rows = []
    def add(period, kind, target, name, value):
        rows.append({"id": f"{period}:{kind}:{target}:{name}", "period": str(period), "kind": kind, "target": target, "name": name, "estimate": float(value)})
    for year in YEARS:
        frame = outcomes[year]
        for target, col in (("annual", "multi_exceed"), ("fixed", "fixed_multi_exceed")):
            y = frame[col].to_numpy(float)
            rates = [y[mask].mean() for mask in (group, ~group)]
            for name, value in zip(("Recurrent", "Other"), rates):
                add(year, "elevation_rate", target, name, value)
            add(year, "rate_difference", target, "Recurrent-Other", rates[0]-rates[1])
            add(year, "rate_ratio", target, "Recurrent/Other", rates[0]/rates[1] if rates[1] else np.nan)
            values = auc(y, score)
            for name, value in zip(SCORES, values):
                add(year, "auc", target, name, value)
            for j, name in enumerate(SCORES[1:], 1):
                add(year, "delta_auc", target, "R-"+name, values[0]-values[j])
            if target == "annual":
                modelauc = auc(y, pred)
                for j, family in enumerate(("logistic", "shallow_hgb")):
                    b0, b1 = ((pred[:, j*2:j*2+2]-y[:, None])**2).mean(axis=0)
                    vals = [modelauc[2*j], modelauc[2*j+1], modelauc[2*j+1]-modelauc[2*j], b0, b1, b0-b1]
                    for name, value in zip(("M0", "M1", "M1-M0", "Brier_M0", "Brier_M1", "Brier_gain"), vals):
                        add(year, "joint", family, name, value)
        for density in DENS:
            values = frame[density].to_numpy(float)
            means = [values[mask].mean() for mask in (group, ~group)]
            for name, value in zip(("Recurrent", "Other"), means):
                add(year, "physical_mean", density, name, value)
            add(year, "physical_ratio", density, "Recurrent/Other", means[0]/means[1] if means[1] else np.nan)
    yearly = pd.DataFrame(rows)
    for (kind, target, name), frame in yearly.groupby(["kind", "target", "name"], sort=False):
        assert len(frame) == 2
        add("mean_2023_2024", kind, target, name, frame.estimate.mean() if frame.estimate.notna().all() else np.nan)
    physical = (outcomes[2023][DENS].to_numpy(float) + outcomes[2024][DENS].to_numpy(float))/2
    ranks = rankdata(np.column_stack([score, physical]), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(ranks, rowvar=False)[:5, 5:]
    for i, name in enumerate(SCORES):
        for j, density in enumerate(DENS):
            add("mean_2023_2024", "spearman", density, name, corr[i, j])
    return pd.DataFrame(rows)


def main():
    assert not (OUT / "summary.json").exists(), "Completed evaluation exists; do not overwrite"
    lock, contract = validate_lock()
    assert (OUT / "pre_outcome_verification.json").exists(), "Independent pre-outcome gate required"
    gate = json.loads((OUT / "pre_outcome_verification.json").read_text(encoding="utf-8"))
    assert gate["status"] == "PASS"
    write_json("outcome_read_started.json", {"started_at_utc": datetime.now(timezone.utc).isoformat(), "allowed_payload_years": YEARS,
        "pre_outcome_lock_sha256": digest(OUT / "pre_outcome_lock.json"), "builder_sha256": digest(Path(__file__))})
    history = pd.read_csv(OUT / "development_scores_fixed.csv")
    history = history.loc[history.eligible].sort_values(KEY).reset_index(drop=True)
    bands = gpd.read_parquet(BASE / "01_smoke_2003/working_city_subbands.parquet").merge(history[KEY], on=KEY, validate="many_to_one")
    zones = pd.read_csv(BASE / "01_smoke_2003/annual_city_zone_components_2003.csv")[KEY + ["city_name", "country", "zone_area_km2"]].merge(history[KEY], on=KEY, validate="one_to_one")
    panels = []
    for year in YEARS:
        checkpoint = OUT / f"components_{year}.csv"
        qa_path = OUT / f"event_qa_{year}.json"
        if checkpoint.exists() and json.loads(qa_path.read_text())["aggregation_closed"]:
            panels.append(pd.read_csv(checkpoint))
        else:
            panels.append(read_year(year, bands, zones))
    result = classify(pd.concat(panels, ignore_index=True), history)
    result.to_csv(OUT / "recent_referenced_panel.csv.gz", index=False)
    outcomes = {year: result.loc[result.year.eq(year)].sort_values(KEY).reset_index(drop=True) for year in YEARS}
    for frame in outcomes.values():
        pd.testing.assert_frame_equal(frame[KEY], history[KEY])
    prediction = pd.read_csv(OUT / "locked_recent_predictions.csv").merge(history[KEY], on=KEY, validate="one_to_one").sort_values(KEY).reset_index(drop=True)
    estimate = statistics(history, outcomes, prediction)
    cities = np.sort(history.city_id.unique())
    slots = np.array([np.flatnonzero(history.city_id.to_numpy() == city) for city in cities])
    assert slots.shape == (523, 2)
    draws = np.random.default_rng(20261019).integers(0, len(cities), size=(1999, len(cities)), dtype=np.int32)
    np.save(OUT / "bootstrap_city_draws.npy", draws)
    pd.DataFrame({"city_slot": np.arange(len(cities)), "city_id": cities}).to_csv(OUT / "bootstrap_city_order.csv", index=False)
    replicates = np.empty((len(draws), len(estimate)))
    for i, draw in enumerate(draws):
        index = slots[draw].ravel()
        stats = statistics(history.iloc[index].reset_index(drop=True),
            {year: frame.iloc[index].reset_index(drop=True) for year, frame in outcomes.items()}, prediction.iloc[index].reset_index(drop=True))
        np.testing.assert_array_equal(stats.id, estimate.id)
        replicates[i] = stats.estimate.to_numpy()
        if (i+1) % 500 == 0:
            print(f"Bootstrap {i+1}/1999", flush=True)
    np.save(OUT / "bootstrap_statistics.npy", replicates)
    estimate["valid_bootstrap"] = np.isfinite(replicates).sum(axis=0)
    assert estimate.valid_bootstrap.ge(.95*len(draws)).all(), estimate.loc[estimate.valid_bootstrap.lt(.95*len(draws)), "id"].tolist()
    estimate["ci_low"], estimate["ci_high"] = np.nanquantile(replicates, [.025, .975], axis=0)
    estimate.to_csv(OUT / "recent_estimates.csv", index=False)
    result.groupby(["year", "extent_reference_scope"]).size().rename("rows").to_csv(OUT / "reference_scope_frequency.csv")
    summary = {"status": "RECENT_TEST_COMPUTED_INDEPENDENT_VERIFICATION_PENDING", "years": YEARS,
        "units": len(history), "cities": len(cities), "fixed_recurrent_units": int(history.recurrent_multi.sum()),
        "other_units": int((~history.recurrent_multi).sum()), "full_registry_unchanged": 1048,
        "excluded_from_recent_only": "Santa Cruz de la Sierra both zones: incompatible development calendar encoding",
        "year_2025_payload_read": False, "coverage_interpretation": "End-of-record eligibility conditional on development-compatible calendar family; not pixel-level completeness certification",
        "uncertainty": "1999 paired city bootstrap, fixed models, percentile nominal 95%; no spatial/refit uncertainty"}
    write_json("summary.json", summary)
    validate_lock()
    write_json("provenance.json", {"builder_sha256": digest(Path(__file__)), "pre_outcome_lock_sha256": digest(OUT / "pre_outcome_lock.json"),
        "allowed_recent_payloads_read": YEARS, "holdout_model_fits": 0, "protected_files_unchanged": len(contract["protected_files"]),
        "outputs": {path.name: digest(path) for path in OUT.iterdir() if path.is_file() and path.name not in lock["files"] and path.name != "provenance.json"}})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(estimate.loc[estimate.period.eq("mean_2023_2024") & ((estimate.kind.eq("elevation_rate") & estimate.target.eq("annual")) |
        (estimate.kind.eq("joint") & estimate.name.eq("M1-M0")))].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
