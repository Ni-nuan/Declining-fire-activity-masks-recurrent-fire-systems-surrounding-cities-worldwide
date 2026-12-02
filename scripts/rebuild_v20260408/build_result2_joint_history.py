"""Approved 2B: paired joint-history models with fixed grouped evaluation."""

import json
import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from build_result2_history_baseline import ROOT, digest


SOURCE = ROOT / "outputs/rebuild_v20260408/07_result2_history_baseline"
OUT = ROOT / "outputs/rebuild_v20260408/08_result2_joint_history"
HISTORY = ["A", "D", "H", "F"]
FAMILIES = ["logistic", "shallow_hgb"]
CONFIGS = [(outcome, family) for outcome in ("annual", "fixed") for family in FAMILIES]
METRICS = ["auc_M0", "auc_M1", "delta_auc", "brier_M0", "brier_M1", "brier_gain"]
SEED, REPLICATES = 20261018, 1999


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding="utf-8")


def protected_files():
    previous = json.loads((SOURCE / "provenance.json").read_text())
    files = {ROOT / name: sha for name, sha in previous["protected_files"].items()}
    for name, sha in previous["outputs"].items():
        assert digest(SOURCE / name) == sha, name
    qa = json.loads((SOURCE / "figure_qa.json").read_text())
    assert qa["user_approval"].startswith("PASS")
    for extension, sha in qa["exports"].items():
        assert digest(SOURCE / f"R2_history_comparison_DRAFT.{extension}") == sha
    files.update({path: digest(path) for path in SOURCE.iterdir() if path.is_file()})
    for path, sha in files.items():
        assert digest(path) == sha, f"Protected file mismatch: {path}"
    return files


def features(units, expanded, family):
    columns = HISTORY + (["R"] if expanded else [])
    values = units[columns].to_numpy(float).copy()
    assert np.isfinite(values).all() and (values >= 0).all()
    if family == "logistic":
        values[:, :3] = np.log1p(values[:, :3])
        if expanded:
            values[:, 4] /= 10
    return values


def estimator(family):
    if family == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, l1_ratio=0.0,
            solver="lbfgs", max_iter=2000, tol=1e-6, fit_intercept=True, class_weight=None))
    assert family == "shallow_hgb"
    return HistGradientBoostingClassifier(loss="log_loss", learning_rate=.05, max_iter=100,
        max_leaf_nodes=7, max_depth=3, min_samples_leaf=20, l2_regularization=1.0,
        max_bins=255, max_features=1.0, categorical_features=None, early_stopping=False,
        class_weight=None, random_state=SEED)


def fit_pair(train, test, outcome, family):
    y = train[f"Y_{outcome}"].to_numpy(int)
    assert set(np.unique(y)) == {0, 1}, "Training fold has only one class"
    models, predictions = [], []
    for expanded in (False, True):
        model = estimator(family)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(features(train, expanded, family), y)
        probability = model.predict_proba(features(test, expanded, family))[:, 1]
        assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
        models.append(model)
        predictions.append(probability)
    if family == "logistic":
        a, b = [model.named_steps["standardscaler"] for model in models]
        np.testing.assert_allclose(a.mean_, b.mean_[:4], rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(a.scale_, b.scale_[:4], rtol=1e-14, atol=1e-14)
    return models, np.column_stack(predictions)


def make_membership(units):
    membership = units[["city_id", "zone", "region"]].copy()
    membership["city_fold"] = -1
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(splitter.split(units, groups=units.city_id)):
        assert not set(units.iloc[train].city_id) & set(units.iloc[test].city_id)
        membership.loc[test, "city_fold"] = fold
    regions = sorted(units.region.unique())
    assert len(regions) == 8
    membership["region_fold"] = membership.region.map(dict(zip(regions, range(8))))
    assert membership.groupby("city_id")[["city_fold", "region_fold"]].nunique().eq(1).all().all()
    assert membership.city_fold.ge(0).all()
    return membership


def aggregate(y, p0, p1, folds):
    """Fold-pair-weighted AUC, sample-weighted Brier; columns are configurations."""
    y, p0, p1 = [np.asarray(value, dtype=float) for value in (y, p0, p1)]
    if y.ndim == 1:
        y, p0, p1 = [value[:, None] for value in (y, p0, p1)]
    width = y.shape[1]
    numerators = np.zeros((2, width))
    pair_total = np.zeros(width)
    undefined = np.zeros(width, dtype=bool)
    for fold in np.unique(folds):
        mask = np.asarray(folds) == fold
        labels = y[mask]
        n1, n0 = labels.sum(axis=0), (1 - labels).sum(axis=0)
        pairs = n1 * n0
        undefined |= pairs == 0
        ranks = rankdata(np.column_stack([p0[mask], p1[mask]]), axis=0)
        for i in range(2):
            numerator = (ranks[:, i*width:(i+1)*width] * labels).sum(axis=0) - n1 * (n1 + 1) / 2
            numerators[i] += numerator
        pair_total += pairs
    auc = np.divide(numerators, pair_total, out=np.full_like(numerators, np.nan), where=pair_total != 0)
    auc[:, undefined] = np.nan
    b0, b1 = ((p0-y)**2).mean(axis=0), ((p1-y)**2).mean(axis=0)
    return np.column_stack([auc[0], auc[1], auc[1]-auc[0], b0, b1, b0-b1])


def configuration_arrays(predictions, scheme, n_units):
    arrays = []
    for column in ("y", "p0", "p1"):
        values = []
        for outcome, family in CONFIGS:
            rows = predictions.loc[predictions.scheme.eq(scheme) & predictions.outcome.eq(outcome)
                                   & predictions.family.eq(family)].sort_values("unit_row")
            np.testing.assert_array_equal(rows.unit_row, np.arange(n_units))
            values.append(rows[column].to_numpy())
        arrays.append(np.column_stack(values))
    return arrays


def bootstrap_draws(units, membership):
    city_map = membership[["city_id", "city_fold"]].drop_duplicates().sort_values(["city_fold", "city_id"]).reset_index(drop=True)
    city_map["slot"] = np.arange(len(city_map))
    rng = np.random.default_rng(SEED)
    draws = np.empty((REPLICATES, len(city_map)), dtype=np.int32)
    for fold in range(5):
        slots = city_map.index[city_map.city_fold.eq(fold)].to_numpy()
        draws[:, slots] = rng.integers(slots.min(), slots.max()+1, size=(REPLICATES, len(slots)), dtype=np.int32)
    unit_rows = np.array([np.flatnonzero(units.city_id.to_numpy() == city) for city in city_map.city_id])
    assert unit_rows.shape == (524, 2)
    return city_map, draws, unit_rows


def model_metadata(model, family):
    if family == "logistic":
        scale, classifier = model.named_steps.values()
        return {"parameters": classifier.get_params(), "mean": scale.mean_.tolist(),
            "variance": scale.var_.tolist(), "scale": scale.scale_.tolist(),
            "constant_columns": np.flatnonzero(scale.var_ == 0).tolist(),
            "coefficient": classifier.coef_.tolist(), "intercept": classifier.intercept_.tolist(),
            "iterations": classifier.n_iter_.tolist()}
    return {"parameters": model.get_params(), "iterations": int(model.n_iter_)}


def main():
    assert not (OUT / "provenance.json").exists(), "Completed analysis must not be overwritten"
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    assert contract["status"] == "APPROVED_FOR_2B_EXECUTION"
    assert digest(ROOT / contract["specification"]) == contract["specification_sha256"]
    assert digest(SOURCE / "unit_scores_outcomes.csv") == contract["source_sha256"]
    protected = protected_files()
    units = pd.read_csv(SOURCE / "unit_scores_outcomes.csv").sort_values(["city_id", "zone"]).reset_index(drop=True)
    assert len(units) == 1048 and not units.duplicated(["city_id", "zone"]).any()
    assert units.city_id.nunique() == 524 and units.groupby("city_id").size().eq(2).all()
    assert not units[HISTORY + ["R", "Y_annual", "Y_fixed", "region"]].isna().any().any()
    assert units.groupby("city_id").region.nunique().eq(1).all()
    for column in HISTORY + ["R"]:
        assert np.isfinite(units[column]).all() and units[column].ge(0).all()
    for column in ("Y_annual", "Y_fixed"):
        assert set(units[column].unique()) == {0, 1}
    membership = make_membership(units)
    membership.insert(0, "unit_row", np.arange(len(units)))
    membership.to_csv(OUT / "fold_membership.csv", index=False)
    write_json("runtime.json", {"python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "joblib": joblib.__version__, "threadpool_limit": 1, "backend": "Python/nx"})
    (OUT / "models").mkdir(exist_ok=False)
    prediction_blocks, fit_records, fold_records = [], [], []
    with threadpool_limits(limits=1):
        for scheme, column in (("city5", "city_fold"), ("region8", "region_fold")):
            folds = membership[column].to_numpy()
            for fold in sorted(np.unique(folds)):
                train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                assert not set(units.iloc[train].city_id) & set(units.iloc[test].city_id)
                if scheme == "region8":
                    assert not set(units.iloc[train].region) & set(units.iloc[test].region)
                for outcome, family in CONFIGS:
                    assert units.iloc[test][f"Y_{outcome}"].nunique() == 2, "Undefined test-fold AUC; stop without re-splitting"
                    models, probability = fit_pair(units.iloc[train], units.iloc[test], outcome, family)
                    name = f"models/{scheme}_fold{fold}_{outcome}_{family}.joblib"
                    joblib.dump(models, OUT / name, compress=3)
                    metadata = {"scheme": scheme, "fold": int(fold), "outcome": outcome,
                        "family": family, "train_units": len(train), "test_units": len(test),
                        "train_cities": int(units.iloc[train].city_id.nunique()),
                        "test_cities": int(units.iloc[test].city_id.nunique()),
                        "M0_features": HISTORY, "M1_features": HISTORY + ["R"],
                        "models": name, "M0": model_metadata(models[0], family), "M1": model_metadata(models[1], family)}
                    fit_records.append(metadata)
                    block = units.iloc[test][["city_id", "zone", "region"]].copy()
                    block.insert(0, "unit_row", test)
                    block = block.assign(scheme=scheme, fold=fold, outcome=outcome, family=family,
                        y=units.iloc[test][f"Y_{outcome}"].to_numpy(), p0=probability[:, 0], p1=probability[:, 1])
                    prediction_blocks.append(block)
                    values = aggregate(block.y.to_numpy(), block.p0.to_numpy(), block.p1.to_numpy(), np.zeros(len(test)))[0]
                    n1, n0 = int(block.y.sum()), int(len(block)-block.y.sum())
                    fold_records.append({"scheme": scheme, "fold": int(fold), "outcome": outcome,
                        "family": family, "test_region": str(block.region.iloc[0]) if scheme == "region8" else "mixed",
                        "n_units": len(test), "n_cities": int(block.city_id.nunique()), "positive": n1,
                        "negative": n0, "positive_negative_pairs": n1*n0, **dict(zip(METRICS, values))})
                print(f"Fitted paired models: {scheme}, fold {fold+1}/{len(np.unique(folds))}", flush=True)
    predictions = pd.concat(prediction_blocks, ignore_index=True)
    assert len(predictions) == 8384
    predictions.to_csv(OUT / "test_predictions.csv", index=False)
    pd.DataFrame(fold_records).to_csv(OUT / "fold_estimates.csv", index=False)
    write_json("fit_metadata.json", fit_records)
    records = []
    for scheme, column in (("city5", "city_fold"), ("region8", "region_fold")):
        arrays = configuration_arrays(predictions, scheme, len(units))
        values = aggregate(*arrays, membership[column].to_numpy())
        for i, (outcome, family) in enumerate(CONFIGS):
            for j, metric in enumerate(METRICS):
                records.append({"id": f"{scheme}:{outcome}:{family}:{metric}", "scheme": scheme,
                    "outcome": outcome, "family": family, "metric": metric, "estimate": values[i, j]})
    summary = pd.DataFrame(records)
    arrays = configuration_arrays(predictions, "city5", len(units))
    city_map, draws, unit_rows = bootstrap_draws(units, membership)
    city_map.to_csv(OUT / "bootstrap_city_map.csv", index=False)
    np.savez_compressed(OUT / "bootstrap_city_indices.npz", draws=draws)
    samples = np.empty((REPLICATES, len(CONFIGS)*len(METRICS)))
    folds = membership.city_fold.to_numpy()
    for b, draw in enumerate(draws):
        index = unit_rows[draw].ravel()
        samples[b] = aggregate(*(array[index] for array in arrays), folds[index]).ravel()
        if (b+1) % 500 == 0:
            print(f"Fixed-prediction paired bootstrap: {b+1}/{REPLICATES}", flush=True)
    columns = summary.loc[summary.scheme.eq("city5"), "id"].tolist()
    pd.DataFrame(samples, columns=columns).to_csv(OUT / "bootstrap_estimates.csv.gz", index=False)
    valid = np.isfinite(samples).sum(axis=0)
    write_json("bootstrap_validity.json", {name: int(n) for name, n in zip(columns, valid)})
    assert (valid >= .95 * REPLICATES).all(), "Insufficient valid conditional bootstrap samples; stop intervals"
    summary["lower95"], summary["upper95"], summary["valid_replicates"] = np.nan, np.nan, np.nan
    mask = summary.scheme.eq("city5")
    limits = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    summary.loc[mask, ["lower95", "upper95"]] = limits.T
    summary.loc[mask, "valid_replicates"] = valid
    summary.to_csv(OUT / "aggregate_estimates.csv", index=False)
    assert all(digest(path) == sha for path, sha in protected.items())
    names = ["fold_membership.csv", "runtime.json", "fit_metadata.json", "test_predictions.csv",
        "fold_estimates.csv", "bootstrap_city_map.csv", "bootstrap_city_indices.npz",
        "bootstrap_estimates.csv.gz", "bootstrap_validity.json", "aggregate_estimates.csv"]
    names += [str(path.relative_to(OUT)).replace("\\", "/") for path in sorted((OUT / "models").iterdir())]
    write_json("provenance.json", {"status": "COMPUTED_AWAITING_INDEPENDENT_VERIFICATION_AND_USER_REVIEW",
        "script_sha256": digest(__file__), "contract_sha256": digest(OUT / "analysis_contract.json"),
        "source_sha256": contract["source_sha256"], "units": 1048, "cities": 524,
        "paired_fits": len(fit_records), "models": 2*len(fit_records), "test_prediction_rows": len(predictions),
        "bootstrap_replicates": REPLICATES, "bootstrap_seed": SEED,
        "bootstrap_scope": "conditional on fixed fitted predictions and folds; no model refits",
        "protected_files": {str(path.relative_to(ROOT)): sha for path, sha in protected.items()},
        "outputs": {name: digest(OUT / name) for name in names},
        "raw_event_files_opened": [], "holdout_files_opened": [], "threshold_changes": []})
    print(summary.loc[summary.metric.isin(["delta_auc", "brier_gain"])].to_string(index=False))


if __name__ == "__main__":
    main()
