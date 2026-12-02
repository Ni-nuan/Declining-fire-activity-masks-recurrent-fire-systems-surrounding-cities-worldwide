"""Approved N1 matched random allocations from frozen development marks only."""

import copy
import hashlib
import json
import platform

import numpy as np
import pandas as pd

from build_result2_history_baseline import ROOT, digest


SOURCE = ROOT / "outputs/rebuild_v20260408/04_fig1c_development"
OUT = ROOT / "outputs/rebuild_v20260408/09_result2_null_propensity/N1_matched_randomization"
KEY = ["city_id", "zone"]
ZONES = ["periurban_4p8_25km", "extended_25_50km"]
SCHEMES = [("N1B_paired_city", 1), ("N1A_separate_units", 2)]
REPLICATES = 9999


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding="utf-8")


def protect():
    previous = ROOT / "outputs/rebuild_v20260408/08_result2_joint_history"
    provenance = json.loads((previous / "provenance.json").read_text())
    files = {ROOT / name: sha for name, sha in provenance["protected_files"].items()}
    files.update({previous / name: sha for name, sha in provenance["outputs"].items()})
    for directory in (previous, previous / "visual_v1"):
        files.update({path: digest(path) for path in directory.iterdir() if path.is_file()})
    for name in ("development_referenced_panel.csv.gz", "development_recurrence_units.csv", "summary.json"):
        files[SOURCE / name] = digest(SOURCE / name)
    for path, sha in files.items():
        assert digest(path) == sha, f"Protected file mismatch: {path}"
    return files


def load_inputs(contract):
    for name, sha in contract["inputs"].items():
        assert digest(SOURCE / name) == sha, name
    units = pd.read_csv(SOURCE / "development_recurrence_units.csv")
    assert len(units) == 1048 and not units.duplicated(KEY).any()
    cities = np.sort(units.city_id.unique())
    assert len(cities) == 524 and units.groupby("city_id").size().eq(2).all()
    assert set(units.zone) == set(ZONES)
    order = pd.MultiIndex.from_product([cities, ZONES], names=KEY)
    units = units.set_index(KEY).loc[order].reset_index()
    assert not units.isna().any().any() and units.groupby("city_id").region.nunique().eq(1).all()
    units.insert(0, "unit_id", np.arange(len(units)))
    columns = KEY + ["year", "region", "pathway", "multi_exceed", "mfad"]
    panel = pd.read_csv(SOURCE / "development_referenced_panel.csv.gz", usecols=columns)
    assert len(panel) == 20960 and not panel.duplicated(KEY + ["year"]).any()
    assert not panel.isna().any().any() and panel.multi_exceed.dtype == bool
    assert sorted(panel.year.unique()) == list(range(2003, 2023))
    assert panel.groupby(KEY).year.nunique().eq(20).all()
    assert panel.groupby(KEY)[["region", "pathway"]].nunique().eq(1).all().all()
    panel = panel.merge(units[["unit_id", *KEY, "region", "pathway"]], on=KEY, validate="many_to_one", suffixes=("", "_unit"))
    assert panel.region.eq(panel.region_unit).all() and panel.pathway.eq(panel.pathway_unit).all()
    panel = panel.sort_values(["year", "unit_id"])
    flag = panel.multi_exceed.to_numpy().reshape(20, 1048)
    mfad = panel.mfad.to_numpy(float).reshape(20, 1048)
    assert np.isfinite(mfad).all() and (mfad >= 0).all() and (mfad[~flag] == 0).all()
    np.testing.assert_array_equal(flag.sum(axis=0), units.years_multi)
    np.testing.assert_array_equal(flag.sum(axis=0) >= 10, units.recurrent_multi)
    np.testing.assert_allclose(mfad.sum(axis=0), units.cumulative_mfad, rtol=1e-12, atol=1e-12)
    observed = summarize(flag, mfad)
    summary = json.loads((SOURCE / "summary.json").read_text())
    assert observed[0] == summary["recurrent_units"] == 323
    np.testing.assert_allclose(observed[1], summary["recurrent_mfad_share"], rtol=1e-13)
    return units, flag, mfad, observed


def make_strata(units):
    city = units.pivot(index=["city_id", "region"], columns="zone", values="pathway").reset_index().sort_values("city_id").reset_index(drop=True)
    city["city_index"] = np.arange(len(city))
    schemes = {}
    paired = []
    for i, (keys, block) in enumerate(city.groupby(["region", *ZONES], sort=True)):
        paired.append({"stratum_id": i, "region": keys[0], "inner_pathway": keys[1],
                       "outer_pathway": keys[2], "member_indices": block.city_index.tolist()})
    separate = []
    for i, (keys, block) in enumerate(units.groupby(["region", "zone", "pathway"], sort=True)):
        separate.append({"stratum_id": i, "region": keys[0], "zone": keys[1],
                         "pathway": keys[2], "member_indices": block.unit_id.tolist()})
    schemes["N1B_paired_city"], schemes["N1A_separate_units"] = paired, separate
    assert len(paired) == 70 and len(separate) == 58
    assert sum(len(s["member_indices"]) == 1 for s in paired) == 21
    return schemes


def assignment(rng, groups, paired, n_years=20, n_units=1048):
    width = n_units // 2 if paired else n_units
    mapping = np.broadcast_to(np.arange(width), (n_years, width)).copy()
    for indices in groups:
        if len(indices) > 1:
            mapping[:, indices] = rng.permuted(np.broadcast_to(indices, (n_years, len(indices))), axis=1)
    if paired:
        mapping = (2*mapping[:, :, None] + np.array([0, 1])).reshape(n_years, n_units)
    return mapping


def summarize(flag, mfad, threshold=10):
    recurrent = flag.sum(axis=0) >= threshold
    cumulative = mfad.sum(axis=0)
    assert cumulative.sum() > 0
    return int(recurrent.sum()), float(cumulative[recurrent].sum() / cumulative.sum())


def holm(pvalues):
    values = np.asarray(pvalues)
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values))
    result[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return result


def layer_diagnostics(strata, flag, mfad):
    rows = []
    for scheme, blocks in strata.items():
        paired = scheme == "N1B_paired_city"
        f = flag.reshape(20, 524, 2) if paired else flag[:, :, None]
        m = mfad.reshape(20, 524, 2) if paired else mfad[:, :, None]
        for block in blocks:
            members = block["member_indices"]
            for year in range(20):
                fv, mv = f[year, members], m[year, members]
                joint = np.column_stack([fv, mv])
                nf, nm, nj = [len(np.unique(value, axis=0)) for value in (fv, mv, joint)]
                reason = "singleton" if len(members) == 1 else ("identical_joint_marks" if nj == 1 else "variable_marks")
                rows.append({"scheme": scheme, "stratum_id": block["stratum_id"], "year": year+2003,
                    "members": len(members), "unit_year_records": len(members)*(2 if paired else 1),
                    "flag_vectors": nf, "mfad_vectors": nm, "joint_vectors": nj,
                    "no_flag_exchange": nf == 1, "no_mfad_exchange": nm == 1,
                    "reason": reason, "flag_total": int(fv.sum()), "mfad_total": float(mv.sum())})
    return pd.DataFrame(rows)


def main():
    assert not (OUT / "provenance.json").exists(), "Completed N1 analysis must not be overwritten"
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    assert contract["status"] == "APPROVED_FOR_N1_EXECUTION"
    assert digest(ROOT / contract["specification"]) == contract["specification_sha256"]
    protected = protect()
    units, flag, mfad, observed = load_inputs(contract)
    strata = make_strata(units)
    units.to_csv(OUT / "observed_unit_order.csv", index=False)
    write_json("strata.json", strata)
    diagnostics = layer_diagnostics(strata, flag, mfad)
    diagnostics.to_csv(OUT / "exchangeability_diagnostics.csv", index=False)
    diagnostic_summary = diagnostics.groupby(["scheme", "reason"], as_index=False).agg(
        layer_years=("year", "size"), unit_year_records=("unit_year_records", "sum"),
        flag_total=("flag_total", "sum"), mfad_total=("mfad_total", "sum"))
    diagnostic_summary["record_share"] = diagnostic_summary.unit_year_records / len(flag.ravel())
    diagnostic_summary["mfad_share"] = diagnostic_summary.mfad_total / mfad.sum()
    diagnostic_summary.to_csv(OUT / "exchangeability_summary.csv", index=False)
    write_json("runtime.json", {"python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "rng": "PCG64/default_rng", "reordering": "Generator.permuted(axis=1), independent rows"})
    results, summaries, replay, replay_maps = [], [], [], {}
    year_flag_total, year_mfad_total = flag.sum(axis=1), mfad.sum(axis=1)
    replay_indices = {0, 4999, 9998}
    for scheme, seed in SCHEMES:
        groups = [np.array(block["member_indices"], dtype=int) for block in strata[scheme]]
        rng = np.random.default_rng(np.random.SeedSequence([20261018, seed]))
        values = np.empty((REPLICATES, 2))
        for b in range(REPLICATES):
            state = copy.deepcopy(rng.bit_generator.state) if b in replay_indices else None
            mapping = assignment(rng, groups, scheme == "N1B_paired_city")
            simulated_flag = np.take_along_axis(flag, mapping, axis=1)
            simulated_mfad = np.take_along_axis(mfad, mapping, axis=1)
            np.testing.assert_array_equal(simulated_flag.sum(axis=1), year_flag_total)
            np.testing.assert_allclose(simulated_mfad.sum(axis=1), year_mfad_total, rtol=1e-12, atol=1e-10)
            values[b] = summarize(simulated_flag, simulated_mfad)
            if b in replay_indices:
                key = f"{scheme}_{b}"
                compact = mapping.astype("<u2")
                replay_maps[key] = compact
                replay.append({"scheme": scheme, "replicate": b, "key": key,
                    "rng_state_before": state,
                    "mapping_sha256": hashlib.sha256(compact.tobytes()).hexdigest(),
                    "recurrent_units": int(values[b, 0]), "recurrent_mfad_share": values[b, 1]})
            if (b+1) % 2500 == 0:
                print(f"{scheme}: {b+1}/{REPLICATES}", flush=True)
        result = pd.DataFrame(values, columns=["recurrent_units", "recurrent_mfad_share"])
        result.insert(0, "replicate", np.arange(REPLICATES))
        result.insert(0, "scheme", scheme)
        result.recurrent_units = result.recurrent_units.astype(int)
        results.append(result)
        for j, metric in enumerate(["recurrent_units", "recurrent_mfad_share"]):
            sample = values[:, j]
            tail = int((sample >= observed[j]).sum())
            summaries.append({"scheme": scheme, "metric": metric, "observed": observed[j],
                "null_mean": float(sample.mean()), "null_median": float(np.median(sample)),
                "null_q025": float(np.quantile(sample, .025)), "null_q975": float(np.quantile(sample, .975)),
                "null_min": float(sample.min()), "null_max": float(sample.max()),
                "upper_tail_count": tail, "replicates": REPLICATES, "p_upper": (1+tail)/(REPLICATES+1)})
    distributions = pd.concat(results, ignore_index=True)
    distributions.to_csv(OUT / "null_distributions.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary["p_holm_four_tests"] = holm(summary.p_upper)
    summary.to_csv(OUT / "null_summary.csv", index=False)
    write_json("replay_states.json", replay)
    np.savez_compressed(OUT / "replay_mappings.npz", **replay_maps)
    assert all(digest(path) == sha for path, sha in protected.items())
    names = ["observed_unit_order.csv", "strata.json", "exchangeability_diagnostics.csv", "exchangeability_summary.csv",
        "runtime.json", "null_distributions.csv", "null_summary.csv", "replay_states.json", "replay_mappings.npz"]
    write_json("provenance.json", {"status": "COMPUTED_AWAITING_INDEPENDENT_VERIFICATION_AND_REVIEW",
        "script_sha256": digest(__file__), "contract_sha256": digest(OUT / "analysis_contract.json"),
        "inputs": contract["inputs"], "units": 1048, "cities": 524, "years": list(range(2003, 2023)),
        "threshold": 10, "observed_recurrent_units": observed[0], "observed_recurrent_mfad_share": observed[1],
        "replicates_each": REPLICATES, "replay_indices": sorted(replay_indices),
        "all_replicates_preserve_annual_flag_and_mfad_totals": True,
        "protected_files": {str(path.relative_to(ROOT)): sha for path, sha in protected.items()},
        "outputs": {name: digest(OUT / name) for name in names},
        "raw_event_files_opened": [], "holdout_files_opened": [], "N2_executed": False,
        "scope": "conditional matched-allocation null, not exclusion of stable place propensity or causal memory"})
    print(summary.to_string(index=False))
    print(diagnostic_summary.to_string(index=False))


if __name__ == "__main__":
    main()
