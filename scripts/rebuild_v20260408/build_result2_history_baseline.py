"""Approved 2A comparison from the existing development-only temporal cache."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/rebuild_v20260408/04_fig1c_development/temporal_increment"
OUT = ROOT / "outputs/rebuild_v20260408/07_result2_history_baseline"
KEY = ["city_id", "zone"]
SCORES = ["R", "A", "D", "H", "F"]
DENSITIES = ["extent_density", "persistence_density", "activity_density"]
REPLICATES, SEED = 1999, 20261017


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding="utf-8")


def protected_files():
    from draw_result2_temporal_v2 import protected_files as temporal_protected
    files = temporal_protected()
    provenance = json.loads((SOURCE / "provenance.json").read_text(encoding="utf-8"))
    files.update({ROOT / path: sha for path, sha in provenance["protected_files"].items()})
    for version in ("visual_v2", "visual_v3", "visual_v4", "visual_v5"):
        directory = SOURCE / version
        qa = json.loads((directory / "figure_qa.json").read_text(encoding="utf-8"))
        for figure in qa["figures"]:
            for extension, sha in figure["exports"].items():
                assert digest(directory / f"{figure['name']}.{extension}") == sha
        files.update({path: digest(path) for path in directory.iterdir() if path.is_file()})
    for path, sha in files.items():
        assert digest(path) == sha, f"Protected input mismatch: {path}"
    return files


def summarize_early(panel):
    early = panel.loc[panel.year.between(2003, 2012)]
    grouped = early.groupby(KEY, sort=True)
    assert grouped.size().eq(10).all()
    scores = grouped[DENSITIES].mean().rename(columns=dict(zip(DENSITIES, ["A", "D", "H"])))
    scores["R"] = grouped.multi_exceed.sum().astype(int)
    scores["F"] = grouped.has_matched_events.mean()
    return scores[SCORES]


def summarize_later(panel):
    later = panel.loc[panel.year.between(2013, 2022)]
    grouped = later.groupby(KEY, sort=True)
    assert grouped.size().eq(10).all()
    result = grouped[DENSITIES].mean().add_prefix("later_")
    result["later_annual_years"] = grouped.multi_exceed.sum().astype(int)
    result["later_fixed_years"] = grouped.fixed_multi_exceed.sum().astype(int)
    result["Y_annual"] = result.later_annual_years.ge(5).astype(int)
    result["Y_fixed"] = result.later_fixed_years.ge(5).astype(int)
    return result


def auc_from_ranks(y, ranks):
    positive = np.asarray(y, dtype=bool)
    n1, n0 = positive.sum(), (~positive).sum()
    if not n1 or not n0:
        return np.full(ranks.shape[1], np.nan)
    return (ranks[positive].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def rank_correlations(x, y):
    ranks = rankdata(np.column_stack([x, y]), axis=0)
    centered = ranks - ranks.mean(axis=0)
    norms = np.sqrt((centered ** 2).sum(axis=0))
    denominator = np.outer(norms[:x.shape[1]], norms[x.shape[1]:])
    numerator = centered[:, :x.shape[1]].T @ centered[:, x.shape[1]:]
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                     where=denominator != 0)


def statistics(units):
    x = units[SCORES].to_numpy(float)
    ranks = rankdata(x, axis=0)
    records = []

    def add(kind, outcome, score, value):
        records.append({"id": f"{kind}:{outcome}:{score}", "kind": kind,
                        "outcome": outcome, "score": score, "estimate": float(value)})

    for outcome in ("annual", "fixed"):
        auc = auc_from_ranks(units[f"Y_{outcome}"].to_numpy(), ranks)
        for score, value in zip(SCORES, auc):
            add("auc", outcome, score, value)
        for j, score in enumerate(SCORES[1:], 1):
            add("delta_auc", outcome, f"R-{score}", auc[0] - auc[j])
    physical = [f"later_{name}" for name in DENSITIES]
    corr = rank_correlations(x, units[physical + ["later_annual_years"]].to_numpy(float))
    for i, score in enumerate(SCORES):
        for j, name in enumerate(DENSITIES):
            add("spearman", name, score, corr[i, j])
    add("spearman", "annual_year_counts", "R", corr[0, 3])
    group = units.R.to_numpy() >= 5
    rates = []
    for mask, label in ((group, "Early recurrent"), (~group, "Other")):
        rate = units.loc[mask, "later_annual_years"].mean() / 10
        rates.append(rate)
        add("annual_exceedance_rate", "later", label, rate)
    add("rate_ratio", "later", "Early recurrent/Other",
        rates[0] / rates[1] if rates[1] else np.nan)
    return pd.DataFrame(records)


def cluster_indices(units, draws):
    keys = units[KEY].copy().reset_index(drop=True)
    cities = np.sort(keys.city_id.unique())
    rows = np.array([np.flatnonzero(keys.city_id.to_numpy() == city) for city in cities])
    assert rows.shape == (524, 2)
    return cities, rows[np.asarray(draws)].reshape(-1)


def load_inputs(contract):
    for name, sha in contract["inputs"].items():
        assert digest(SOURCE / name) == sha, f"Source mismatch: {name}"
    columns = KEY + ["year", "zone_area_km2", "fire_size", "cumulative_duration",
        "raw_event_count", "activity_units_5km_7d", "has_matched_events", *DENSITIES,
        "multi_exceed", "fixed_multi_exceed", "early_recurrent", "group", "pathway",
        "coverage_status", "zero_interpretation"]
    panel = pd.read_csv(SOURCE / "temporal_classified_panel.csv.gz", usecols=columns)
    assert len(panel) == 20960 and not panel.duplicated(KEY + ["year"]).any()
    assert not panel.isna().any().any()
    assert sorted(panel.year.unique()) == list(range(2003, 2023))
    assert panel.groupby(KEY).year.nunique().eq(20).all()
    assert panel.groupby(KEY).zone_area_km2.nunique().eq(1).all()
    assert panel.zone_area_km2.gt(0).all()
    for column in ("has_matched_events", "multi_exceed", "fixed_multi_exceed", "early_recurrent"):
        assert panel[column].dtype == bool
    for column in DENSITIES + ["fire_size", "cumulative_duration", "raw_event_count", "activity_units_5km_7d"]:
        assert np.isfinite(panel[column]).all() and panel[column].ge(0).all()
    for density, total in zip(DENSITIES, ["fire_size", "cumulative_duration", "activity_units_5km_7d"]):
        np.testing.assert_allclose(panel[density], panel[total] / panel.zone_area_km2 * 1000,
                                   rtol=1e-12, atol=1e-12)
    assert panel.has_matched_events.eq(panel.raw_event_count.gt(0)).all()
    assert panel.has_matched_events.eq(panel.fire_size.gt(0)).all()
    assert panel.groupby(KEY)[["pathway", "group", "early_recurrent"]].nunique().eq(1).all().all()
    early = pd.read_csv(SOURCE / "early_defined_units.csv").set_index(KEY).sort_index()
    later = pd.read_csv(SOURCE / "later_unit_year_counts.csv").set_index(KEY).sort_index()
    assert len(early) == 1048 and not early.index.duplicated().any()
    assert len(later) == 1048 and not later.index.duplicated().any()
    scores, outcomes = summarize_early(panel), summarize_later(panel)
    pd.testing.assert_index_equal(early.index, scores.index)
    pd.testing.assert_index_equal(early.index, outcomes.index)
    pd.testing.assert_index_equal(early.index, later.index)
    np.testing.assert_array_equal(scores.R, early.early_years_multi)
    np.testing.assert_array_equal(scores.R.ge(5), early.early_recurrent)
    for column in ("later_annual_years", "later_fixed_years"):
        np.testing.assert_array_equal(outcomes[column], later[column])
    np.testing.assert_array_equal(later.group, early.group)
    labels = panel.groupby(KEY).first().sort_index()
    np.testing.assert_array_equal(labels.group, early.group)
    np.testing.assert_array_equal(labels.early_recurrent, early.early_recurrent)
    assert early.early_recurrent.sum() == 340
    units = early[["city_name", "country", "region", "pathway", "group"]].join(scores).join(outcomes).reset_index()
    assert units.city_id.nunique() == 524 and units.groupby("city_id").size().eq(2).all()
    modified = panel.copy()
    modified.loc[modified.year.ge(2013), DENSITIES] = 987654.0
    modified.loc[modified.year.ge(2013), ["has_matched_events", "multi_exceed"]] = True
    pd.testing.assert_frame_equal(summarize_early(modified), scores, check_exact=True)
    return panel, units


def main():
    assert not (OUT / "estimates.csv").exists(), "Completed analysis exists; do not overwrite"
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    assert contract["status"] == "APPROVED_FOR_2A_EXECUTION"
    assert digest(ROOT / contract["specification"]) == contract["specification_sha256"]
    protected = protected_files()
    panel, units = load_inputs(contract)
    units.to_csv(OUT / "unit_scores_outcomes.csv", index=False)
    distributions = []
    for score in SCORES:
        values = units[score]
        distributions.append({"score": score, "n": len(values), "unique_values": values.nunique(),
            "largest_tie_n": int(values.value_counts().max()),
            "largest_tie_fraction": float(values.value_counts().max() / len(values)),
            **{name: float(value) for name, value in values.describe().items()}})
    pd.DataFrame(distributions).to_csv(OUT / "score_distributions.csv", index=False)
    fire_years = np.rint(units.F * 10).astype(int)
    pd.DataFrame({"fire_years": np.arange(11), "n_units": fire_years.value_counts().reindex(range(11), fill_value=0).to_numpy()}).to_csv(OUT / "fire_year_distribution.csv", index=False)
    pairs = [(0, 1), (0, 2), (1, 2)]
    diagnostics = []
    early = panel.loc[panel.year.le(2012)]
    for _, block in early.groupby(KEY, sort=True):
        values = block.sort_values("year")[DENSITIES].to_numpy(float)
        corr = rank_correlations(values, values)
        for i, j in pairs:
            diagnostics.append({"city_id": int(block.city_id.iloc[0]), "zone": block.zone.iloc[0],
                "metric1": DENSITIES[i], "metric2": DENSITIES[j], "rho": corr[i, j]})
    diagnostic = pd.DataFrame(diagnostics)
    diagnostic.to_csv(OUT / "within_unit_correlations.csv", index=False)
    summaries = []
    between = rank_correlations(units[["A", "D", "H"]].to_numpy(), units[["A", "D", "H"]].to_numpy())
    for i, j in pairs:
        values = diagnostic.loc[diagnostic.metric1.eq(DENSITIES[i]) & diagnostic.metric2.eq(DENSITIES[j]), "rho"]
        summaries.append({"metric1": DENSITIES[i], "metric2": DENSITIES[j],
            "between_unit_rho": between[i, j], "between_n": len(units),
            "within_valid_n": int(values.notna().sum()), "within_undefined_n": int(values.isna().sum()),
            "within_median": values.median(), "within_q25": values.quantile(.25), "within_q75": values.quantile(.75)})
    pd.DataFrame(summaries).to_csv(OUT / "metric_correlations.csv", index=False)
    point = statistics(units)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, 524, size=(REPLICATES, 524), dtype=np.int32)
    np.savez_compressed(OUT / "bootstrap_city_indices.npz", draws=draws)
    cities = np.sort(units.city_id.unique())
    pd.DataFrame({"draw_index": np.arange(524), "city_id": cities}).to_csv(OUT / "bootstrap_city_map.csv", index=False)
    samples = np.empty((REPLICATES, len(point)))
    for b, draw in enumerate(draws):
        _, index = cluster_indices(units, draw)
        estimate = statistics(units.iloc[index].reset_index(drop=True))
        assert estimate.id.tolist() == point.id.tolist()
        samples[b] = estimate.estimate.to_numpy()
        if (b + 1) % 500 == 0:
            print(f"Paired city bootstrap: {b + 1}/{REPLICATES}", flush=True)
    valid = np.isfinite(samples).sum(axis=0)
    assert np.all(valid >= .95 * REPLICATES), "Insufficient valid bootstrap samples; stop interval delivery"
    point["lower95"], point["upper95"] = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    point["valid_replicates"] = valid
    point.to_csv(OUT / "estimates.csv", index=False)
    pd.DataFrame(samples, columns=point.id).to_csv(OUT / "bootstrap_estimates.csv.gz", index=False)
    assert all(digest(path) == sha for path, sha in protected.items())
    output_names = ["unit_scores_outcomes.csv", "score_distributions.csv", "fire_year_distribution.csv",
        "within_unit_correlations.csv", "metric_correlations.csv", "bootstrap_city_indices.npz",
        "bootstrap_city_map.csv", "bootstrap_estimates.csv.gz", "estimates.csv"]
    write_json("provenance.json", {"status": "COMPUTED_AWAITING_INDEPENDENT_VERIFICATION_AND_FIGURE_REVIEW",
        "script_sha256": digest(__file__), "contract_sha256": digest(OUT / "analysis_contract.json"),
        "inputs": contract["inputs"], "n_units": 1048, "n_cities": 524, "n_statistics": len(point),
        "replicates": REPLICATES, "seed": SEED, "early_group": 340, "other_group": 708,
        "early_score_later_perturbation_test": "PASS", "count_and_density_closure": "PASS",
        "coverage_status": sorted(panel.coverage_status.unique().tolist()),
        "zero_interpretation": sorted(panel.zero_interpretation.unique().tolist()),
        "protected_files": {str(path.relative_to(ROOT)): sha for path, sha in protected.items()},
        "outputs": {name: digest(OUT / name) for name in output_names},
        "raw_event_files_opened": [], "holdout_files_opened": [], "fitted_models": []})
    print(point.loc[point.kind.eq("auc"), ["outcome", "score", "estimate", "lower95", "upper95"]].to_string(index=False))


if __name__ == "__main__":
    main()
