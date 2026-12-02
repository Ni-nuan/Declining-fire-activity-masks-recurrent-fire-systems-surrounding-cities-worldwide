"""Approved analytic N2 comparison using early counts only for predictions."""

import json
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.stats import betabinom

from build_result2_history_baseline import ROOT, digest


BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "09_result2_null_propensity/N2_stable_propensity"
N1 = BASE / "09_result2_null_propensity/N1_matched_randomization"
KEY = ["city_id", "zone"]
GROUPS = ["All", "Early recurrent", "Other"]
PRIORS = [("uniform_primary", 1., 1.), ("jeffreys_sensitivity", .5, .5)]


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding="utf-8")


def predict(early, a, b):
    early = np.asarray(early, dtype=float)
    assert np.isfinite(early).all() and np.equal(early, np.floor(early)).all()
    assert ((early >= 0) & (early <= 10)).all() and a > 0 and b > 0
    alpha, beta = a + early, b + 10 - early
    k = np.arange(11)
    probabilities = betabinom.pmf(k[None, :], 10, alpha[:, None], beta[:, None])
    mean = 10 * alpha / (alpha + beta)
    recurrent = betabinom.sf(4, 10, alpha, beta)
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=2e-13, rtol=0)
    np.testing.assert_allclose(probabilities @ k, mean, atol=2e-13, rtol=0)
    np.testing.assert_allclose(probabilities[:, 5:].sum(axis=1), recurrent, atol=2e-13, rtol=0)
    np.testing.assert_allclose(np.cumsum(probabilities, axis=1),
        betabinom.cdf(k[None, :], 10, alpha[:, None], beta[:, None]), atol=2e-13, rtol=0)
    return probabilities, mean, recurrent


def protected_files():
    prior = json.loads((N1 / "provenance.json").read_text(encoding="utf-8"))
    files = dict(prior["protected_files"])
    for name, sha in prior["outputs"].items():
        assert digest(N1 / name) == sha, name
    for path in N1.iterdir():
        if path.is_file():
            files[str(path.relative_to(ROOT))] = digest(path)
    for name, sha in files.items():
        assert digest(ROOT / name) == sha, name
    return files


def main():
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    assert digest(ROOT / contract["specification"]) == contract["specification_sha256"]
    assert not (OUT / "provenance.json").exists(), "Preserve completed package"
    protected = protected_files()
    for name, sha in contract["inputs"].items():
        assert digest(ROOT / name) == sha, name
    temporal = BASE / "04_fig1c_development/temporal_increment"
    temporal_prov = json.loads((temporal / "provenance.json").read_text(encoding="utf-8"))
    assert temporal_prov["outputs"]["exceedance_trajectories.csv"] == digest(temporal / "exceedance_trajectories.csv")
    history = BASE / "07_result2_history_baseline"
    history_prov = json.loads((history / "provenance.json").read_text(encoding="utf-8"))
    assert history_prov["outputs"]["unit_scores_outcomes.csv"] == digest(history / "unit_scores_outcomes.csv")
    units = pd.read_csv(history / "unit_scores_outcomes.csv")
    assert len(units) == 1048 and units.city_id.nunique() == 524
    assert not units.duplicated(KEY).any() and units.groupby("city_id").size().eq(2).all()
    for name in ["R", "later_annual_years"]:
        values = units[name].to_numpy(float)
        assert np.isfinite(values).all() and np.equal(values, np.floor(values)).all()
        assert ((values >= 0) & (values <= 10)).all()
    np.testing.assert_array_equal(units.group.eq("Early recurrent"), units.R.ge(5))
    np.testing.assert_array_equal(units.Y_annual, units.later_annual_years.ge(5).astype(int))
    assert units.group.value_counts().to_dict() == {"Other": 708, "Early recurrent": 340}
    annual = pd.read_csv(temporal / "exceedance_trajectories.csv")
    annual = annual.loc[annual.reference.eq("Annual peers")].copy()
    assert len(annual) == 40 and not annual.duplicated(["group", "year"]).any()
    assert set(annual.group) == set(GROUPS[1:])
    for group in GROUPS[1:]:
        subset = annual.loc[annual.group.eq(group)]
        selected = units.loc[units.group.eq(group)]
        assert sorted(subset.year) == list(range(2003, 2023))
        assert subset.n_units.eq(len(selected)).all()
        for start, column in [(2003, "R"), (2013, "later_annual_years")]:
            assert subset.loc[subset.year.between(start, start+9), "n_exceeding"].sum() == selected[column].sum()
    combined = annual.groupby("year", as_index=False)[["n_units", "n_exceeding"]].sum()
    combined["group"], combined["reference"] = "All", "Annual peers"
    combined["exceedance_percent"] = 100 * combined.n_exceeding / combined.n_units
    annual = pd.concat([annual, combined], ignore_index=True).sort_values(["group", "year"])
    np.testing.assert_allclose(annual.exceedance_percent, 100*annual.n_exceeding/annual.n_units, atol=1e-12)
    annual.to_csv(OUT / "observed_annual_rates.csv", index=False)
    periods = []
    for group in GROUPS:
        for period, first in [("early_2003_2012", 2003), ("later_2013_2022", 2013)]:
            rows = annual.loc[annual.group.eq(group) & annual.year.between(first, first+9)]
            periods.append(dict(group=group, period=period, n_units=int(rows.n_units.iloc[0]),
                total_exceeding_unit_years=int(rows.n_exceeding.sum()),
                mean_annual_exceedance_percent=float(100*rows.n_exceeding.sum()/rows.n_units.sum()),
                minimum_annual_percent=float(rows.exceedance_percent.min()),
                maximum_annual_percent=float(rows.exceedance_percent.max())))
    pd.DataFrame(periods).to_csv(OUT / "observed_period_rates.csv", index=False)
    predictions, summaries, distributions = [], [], []
    for prior, a, b in PRIORS:
        pmf, mean, recurrent = predict(units.R.to_numpy(), a, b)
        prediction = units[KEY + ["city_name", "country", "region", "group", "R", "later_annual_years"]].copy()
        prediction.insert(0, "prior", prior)
        prediction["posterior_alpha"], prediction["posterior_beta"] = a + units.R, b + 10 - units.R
        prediction["expected_later_years"], prediction["prob_later_at_least_5"] = mean, recurrent
        for k in range(11):
            prediction[f"prob_{k}_years"] = pmf[:, k]
        predictions.append(prediction)
        for group in GROUPS:
            mask = np.ones(len(units), bool) if group == "All" else units.group.eq(group).to_numpy()
            observed = units.loc[mask, "later_annual_years"].to_numpy(int)
            expected_count = float(recurrent[mask].sum())
            summaries.append(dict(prior=prior, group=group, n_units=int(mask.sum()),
                observed_later_recurrent_units=int((observed >= 5).sum()),
                expected_later_recurrent_units=expected_count,
                observed_minus_expected_recurrent_units=float((observed >= 5).sum()-expected_count),
                observed_mean_later_years=float(observed.mean()),
                expected_mean_later_years=float(mean[mask].mean())))
            for k in range(11):
                distributions.append(dict(prior=prior, group=group, later_years=k,
                    observed_units=int((observed == k).sum()), expected_units=float(pmf[mask, k].sum())))
    pd.concat(predictions, ignore_index=True).to_csv(OUT / "unit_predictions.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "group_summary.csv", index=False)
    pd.DataFrame(distributions).to_csv(OUT / "count_distributions.csv", index=False)
    for name, sha in protected.items():
        assert digest(ROOT / name) == sha, name
    names = ["unit_predictions.csv", "group_summary.csv", "count_distributions.csv",
             "observed_annual_rates.csv", "observed_period_rates.csv"]
    write_json("provenance.json", {
        "status": "COMPUTED_AWAITING_INDEPENDENT_VERIFICATION_AND_REVIEW",
        "script_sha256": digest(ROOT / "scripts/rebuild_v20260408/build_result2_stable_propensity.py"),
        "contract_sha256": digest(OUT / "analysis_contract.json"),
        "inputs": contract["inputs"], "outputs": {name: digest(OUT/name) for name in names},
        "protected_files": protected,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "raw_event_files_opened": [], "holdout_files_opened": [],
        "global_intervals_or_p_values": False, "new_figures": False,
        "scope": "early-only stationary-propensity expectation comparison; not a global test of extra temporal memory"})
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
