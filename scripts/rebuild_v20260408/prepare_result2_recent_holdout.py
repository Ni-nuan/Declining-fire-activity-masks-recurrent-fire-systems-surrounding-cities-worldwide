"""Freeze coverage eligibility, development scores and annual models before holdout reads."""

from datetime import datetime, timezone
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_fig1a_readiness import dbf_fields, digest, ROOT
from build_result2_joint_history import estimator


BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "20_result2_recent_holdout"
KEY = ["city_id", "zone"]
DENS = ["extent_density", "persistence_density", "activity_density"]
SCORES = ["R", "A", "D", "H", "F"]
SPEC = ROOT / "inputs/checkpoints/result2_recent_holdout_spec_20261019.md"


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def features(frame, expanded, family):
    values = frame[["A", "D", "H", "F"] + (["R"] if expanded else [])].to_numpy(float).copy()
    assert np.isfinite(values).all() and (values >= 0).all()
    if family == "logistic":
        values[:, :3] = np.log1p(values[:, :3])
    return values


def eligibility(candidates, overlaps):
    rows = []
    for year in (2023, 2024, 2025):
        for tile in sorted(overlaps.tile.unique()):
            valid = candidates.loc[candidates.tile.eq(tile) & candidates.full_compatible]
            ends = [pd.Timestamp(year + int(row.start_year_offset) + 1, int(row.start_month), 1)
                    for row in valid.itertuples()]
            rows.append({"tile": tile, "year": year, "n_candidates": len(ends),
                         "latest_candidate_end_exclusive": str(max(ends).date()) if ends else "",
                         "eligible": bool(ends and max(ends) <= pd.Timestamp("2026-02-01")),
                         "reason": "all_candidate_windows_ended" if ends and max(ends) <= pd.Timestamp("2026-02-01")
                         else "no_compatible_calendar" if not ends else "possible_right_censoring"})
    tiles = pd.DataFrame(rows)
    joined = overlaps[KEY + ["tile", "annulus_area_fraction"]].merge(tiles, on="tile", validate="many_to_many")
    units = joined.groupby(KEY + ["year"], as_index=False).agg(eligible=("eligible", "all"),
        n_tiles=("tile", "size"), area_fraction=("annulus_area_fraction", "sum"))
    np.testing.assert_allclose(units.area_fraction, 1, rtol=1e-10, atol=1e-10)
    common = units.loc[units.year.isin([2023, 2024])].groupby(KEY).eligible.all().rename("eligible").reset_index()
    return tiles, units, common


def main():
    assert not (OUT / "pre_outcome_lock.json").exists(), "Preparation already locked; do not overwrite"
    OUT.mkdir(parents=True, exist_ok=True)
    files = {"specification": SPEC,
        "calendar_candidates": BASE / "14_result3_fire_season_recovery/candidate_windows.csv",
        "tile_overlaps": BASE / "14_result3_fire_season_recovery/unit_tile_recovery_coverage.csv",
        "calendar_verification": BASE / "14_result3_fire_season_recovery/independent_verification.json",
        "development_classification": BASE / "04_fig1c_development/development_referenced_panel.csv.gz",
        "development_units": BASE / "04_fig1c_development/development_recurrence_units.csv",
        "early_scores": BASE / "07_result2_history_baseline/unit_scores_outcomes.csv",
        "training_annual_panel": BASE / "04_fig1c_development/temporal_increment/temporal_classified_panel.csv.gz",
        "city_subbands": BASE / "01_smoke_2003/working_city_subbands.parquet",
        "model_definition": ROOT / "scripts/rebuild_v20260408/build_result2_joint_history.py"}
    protected = json.loads((BASE / "18_result3_crop_timing/provenance.json").read_text(encoding="utf-8"))["protected_files"]
    protected.update(json.loads((BASE / "18_result3_crop_timing/analysis_freeze_manifest.json").read_text(encoding="utf-8"))["files"])
    for folder, names in (("18_result3_crop_timing", ["analysis_freeze_manifest.json"]),
                          ("19_result3_spatial_readiness", ["summary.json", "provenance.json", "proposed_spatial_specification.md"])):
        for name in names:
            path = BASE / folder / name
            protected[str(path.relative_to(ROOT))] = digest(path)
    for name, sha in protected.items():
        assert digest(ROOT / name) == sha, name
    contract = {"status": "AUTHOR_AUTHORIZED_RECENT_TEST_PROSPECTIVE", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "specification": str(SPEC.relative_to(ROOT)), "specification_sha256": digest(SPEC),
        "inputs": {name: {"path": str(path.relative_to(ROOT)), "sha256": digest(path)} for name, path in files.items()},
        "development": [2003, 2022], "outcome_years": [2023, 2024], "unread_years": [2002, 2025, 2026],
        "coverage_cutoff_lower_bound": "2026-02-01", "bootstrap": {"replicates": 1999, "seed": 20261019},
        "model_rule": "Early-decade features -> individual later-decade annual labels; unit total weight 1; full-development scores for recent prediction",
        "protected_files": protected, "holdout_payloads_read": False}
    write_json("analysis_contract.json", contract)
    candidates = pd.read_csv(files["calendar_candidates"])
    overlaps = pd.read_csv(files["tile_overlaps"])
    tiles, unit_year, common = eligibility(candidates, overlaps)
    tiles.to_csv(OUT / "tile_year_eligibility.csv", index=False)
    unit_year.to_csv(OUT / "unit_year_eligibility.csv", index=False)
    units = pd.read_csv(files["development_units"]).merge(common, on=KEY, validate="one_to_one")
    units.to_csv(OUT / "evaluation_registry.csv", index=False)
    assert len(units) == 1048 and units.eligible.sum() == 1046
    assert units.loc[~units.eligible, "city_id"].eq(1375).all()
    panel = pd.read_csv(files["development_classification"])
    assert len(panel) == 20960 and panel.groupby(KEY).size().eq(20).all()
    history = panel.groupby(KEY)[DENS].mean().rename(columns=dict(zip(DENS, ["A", "D", "H"])))
    history["R"] = panel.groupby(KEY).multi_exceed.mean()
    history["F"] = panel.groupby(KEY).has_matched_events.mean()
    for metric in ("extent", "persistence", "activity"):
        history[metric + "_fixed_reference"] = panel.groupby(KEY)[metric + "_reference"].median()
    history = units.merge(history.reset_index(), on=KEY, validate="one_to_one").sort_values(KEY).reset_index(drop=True)
    np.testing.assert_array_equal(history.R.ge(.5), history.recurrent_multi)
    assert history.recurrent_multi.sum() == 323
    history.to_csv(OUT / "development_scores_fixed.csv", index=False)
    early = pd.read_csv(files["early_scores"])[KEY + SCORES].copy()
    early["R"] /= 10
    train_panel = pd.read_csv(files["training_annual_panel"])
    training = train_panel.loc[train_panel.year.between(2013, 2022), KEY + ["year", "multi_exceed"]].merge(
        early, on=KEY, validate="many_to_one").sort_values(KEY + ["year"]).reset_index(drop=True)
    assert len(training) == 10480 and training.groupby(KEY).size().eq(10).all()
    training["sample_weight"] = .1
    training.to_csv(OUT / "annual_model_training.csv.gz", index=False)
    models, model_info = {}, {}
    predictions = history[KEY + ["eligible"]].copy()
    with threadpool_limits(limits=1):
        for family in ("logistic", "shallow_hgb"):
            for expanded in (False, True):
                name = family + ("_M1" if expanded else "_M0")
                model = estimator(family)
                params = {"logisticregression__sample_weight": training.sample_weight.to_numpy()} if family == "logistic" else {"sample_weight": training.sample_weight.to_numpy()}
                import warnings
                from sklearn.exceptions import ConvergenceWarning
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    model.fit(features(training, expanded, family), training.multi_exceed.astype(int), **params)
                predictions[name] = model.predict_proba(features(history, expanded, family))[:, 1]
                models[name] = model
                model_info[name] = {"class": str(type(model)), "parameter_repr": repr(model), "trained_before_holdout": True}
    assert np.isfinite(predictions.iloc[:, 3:]).all().all()
    predictions.to_csv(OUT / "locked_recent_predictions.csv", index=False)
    joblib.dump(models, OUT / "annual_models.joblib")
    write_json("model_information.json", model_info)
    archive = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
    archive_md5 = digest(archive, "md5")
    assert archive_md5 == "f80b45adbfd8ee1737d2a16cee8bc7ea"
    headers = {}
    with zipfile.ZipFile(archive) as z:
        for year in (2023, 2024):
            member = f"GFA_v20260408_ignitions_{year}.dbf"
            with z.open(member) as stream:
                headers[str(year)] = dbf_fields(stream)
    write_json("holdout_dbf_headers.json", headers)
    paths = [path for path in OUT.iterdir() if path.is_file()]
    lock = {"status": "MODELS_AND_ELIGIBILITY_LOCKED_BEFORE_RECENT_OUTCOMES", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {path.name: digest(path) for path in paths}, "script_sha256": digest(Path(__file__)),
        "source_archive_md5": archive_md5, "archive_bytes": archive.stat().st_size,
        "archive_mtime_ns": archive.stat().st_mtime_ns, "holdout_payloads_read": False,
        "eligible_units": int(units.eligible.sum()), "eligible_recurrent_units": int((units.eligible & units.recurrent_multi).sum()),
        "unit_eligibility_by_year": {str(year): int(frame.eligible.sum()) for year, frame in unit_year.groupby("year")}}
    write_json("pre_outcome_lock.json", lock)
    print(json.dumps({key: value for key, value in lock.items() if key != "files"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
