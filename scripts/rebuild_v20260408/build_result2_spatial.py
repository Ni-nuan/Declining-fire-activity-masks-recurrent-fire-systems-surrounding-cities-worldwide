"""Approved spatial organization from frozen C city/unit summaries only."""

import copy
import json
import platform
import time

import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import cdist
from statsmodels.stats.multitest import multipletests

from build_result2_history_baseline import ROOT, digest


SOURCE = ROOT / "outputs/rebuild_v20260408/04_fig1c_development"
OUT = ROOT / "outputs/rebuild_v20260408/10_result2_spatial_organization"
METRICS = ["log_recurrent_mfad", "log_all_mfad", "recurrent_indicator"]
REPLICATES, BATCH = 99999, 512
REPLAY = [0, 49999, 99998]


def write_json(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def protect():
    previous = ROOT/"outputs/rebuild_v20260408/09_result2_null_propensity/N2_stable_propensity"
    provenance = json.loads((previous/"provenance.json").read_text(encoding="utf-8"))
    files = dict(provenance["protected_files"])
    for name, sha in provenance["outputs"].items():
        assert digest(previous/name) == sha, name
    for path in previous.iterdir():
        if path.is_file():
            files[str(path.relative_to(ROOT))] = digest(path)
    for name, sha in files.items():
        assert digest(ROOT/name) == sha, name
    return files


def neighbors(coords, city_ids, k):
    coords = np.deg2rad(np.asarray(coords))
    lon, lat = coords.T
    xyz = np.column_stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    distances = cdist(xyz, xyz)
    np.fill_diagonal(distances, np.inf)
    index = np.stack([np.lexsort((city_ids, row))[:k] for row in distances])
    km = 2 * 6371.0 * np.arcsin(np.clip(np.take_along_axis(distances, index, axis=1)/2, 0, 1))
    return index, km


def global_i(values, index):
    centered = values-values.mean()
    q = centered@centered
    assert q > 0
    return float(np.sum(centered*centered[index].mean(axis=1))/q)


def local_i(values, index):
    centered = values-values.mean()
    q = centered@centered
    assert q > 0
    lag = centered[index].mean(axis=1)
    return (len(values)-1)*centered*lag/q, -centered**2/q, lag


def tail_count(simulated, observed):
    return int(np.count_nonzero(simulated >= observed-1e-12*(1+abs(observed))))


def conditional_draws(rng, pool_size, k, size):
    """Uniform ordered samples: independently reject only within-row repeats."""
    assert 0 < k <= pool_size
    draws = np.empty((size, k), dtype=np.int64)
    for column in range(k):
        values = rng.integers(pool_size, size=size)
        if column:
            repeated = np.any(values[:, None] == draws[:, :column], axis=1)
            while repeated.any():
                values[repeated] = rng.integers(pool_size, size=int(repeated.sum()))
                repeated = np.any(values[:, None] == draws[:, :column], axis=1)
        draws[:, column] = values
    return draws


def categories(centered, lag):
    return np.select([(centered > 0)&(lag > 0), (centered < 0)&(lag < 0),
                      (centered > 0)&(lag < 0), (centered < 0)&(lag > 0)],
                     ["HH", "LL", "HL", "LH"], default="Axis")


def main():
    started = time.perf_counter()
    contract = json.loads((OUT/"analysis_contract.json").read_text(encoding="utf-8"))
    assert not (OUT/"provenance.json").exists(), "Preserve completed science"
    assert digest(ROOT/contract["specification"]) == contract["specification_sha256"]
    protected = protect()
    for name, sha in contract["inputs"].items():
        assert digest(SOURCE/name) == sha, name
    city = pd.read_csv(SOURCE/"development_recurrent_city_map.csv").sort_values("city_id").reset_index(drop=True)
    units = pd.read_csv(SOURCE/"development_recurrence_units.csv")
    assert len(city) == city.city_id.nunique() == 524 and len(units) == 1048
    assert not units.duplicated(["city_id", "zone"]).any()
    assert set(city.city_id) == set(units.city_id)
    assert city.is_recurrent_system.sum() == 199 and units.recurrent_multi.sum() == 323
    assert not city.isna().any().any()
    assert city.lon.between(-180, 180).all() and city.lat.between(-90, 90).all()
    assert not city.duplicated(["lon", "lat"]).any()
    all_mfad = units.groupby("city_id").cumulative_mfad.sum().reindex(city.city_id)
    recurrent = units.loc[units.recurrent_multi].groupby("city_id").cumulative_mfad.sum().reindex(city.city_id, fill_value=0)
    np.testing.assert_allclose(city.all_zone_cumulative_mfad, all_mfad, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(city.recurrent_zone_cumulative_mfad, recurrent, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(city.is_recurrent_system, recurrent.to_numpy() > 0)
    city[METRICS[0]] = np.log1p(city.recurrent_zone_cumulative_mfad)
    city[METRICS[1]] = np.log1p(city.all_zone_cumulative_mfad)
    city[METRICS[2]] = city.is_recurrent_system.astype(int)
    assert np.isfinite(city[METRICS]).all().all()
    city.to_csv(OUT/"city_inputs.csv", index=False)
    edge_rows, diagnostics, graphs = [], [], {}
    for k in [4, 8, 12, 16]:
        index, km = neighbors(city[["lon", "lat"]].to_numpy(), city.city_id.to_numpy(), k)
        assert all(len(set(row)) == k and i not in row for i, row in enumerate(index))
        graphs[k] = index
        cross = city.region.to_numpy()[index] != city.region.to_numpy()[:, None]
        for i, row in enumerate(index):
            for rank, j in enumerate(row):
                edge_rows.append(dict(k=k, city_id=int(city.city_id.iloc[i]), neighbor_city_id=int(city.city_id.iloc[j]),
                    rank=rank+1, weight=1/k, distance_km=float(km[i, rank]), cross_region=bool(cross[i, rank])))
        diagnostics.append(dict(k=k, edges=int(index.size), cross_region_share=float(cross.mean()),
            minimum_distance_km=float(km.min()), median_distance_km=float(np.median(km)),
            q95_distance_km=float(np.percentile(km, 95)), maximum_distance_km=float(km.max()),
            median_farthest_neighbor_km=float(np.median(km[:, -1]))))
    pd.DataFrame(edge_rows).to_csv(OUT/"neighbor_edges.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/"neighbor_diagnostics.csv", index=False)
    global_rows, global_null, global_replays, replay_maps = [], {}, [], {}
    for k, index in graphs.items():
        for metric_id, metric in enumerate(METRICS):
            values = city[metric].to_numpy(float)
            centered = values-values.mean()
            q = centered@centered
            observed = global_i(values, index)
            rng = np.random.default_rng(np.random.SeedSequence([20261018, 30, k, metric_id]))
            result = np.empty(REPLICATES)
            key = f"k{k}_{metric}"
            for start in range(0, REPLICATES, BATCH):
                length = min(BATCH, REPLICATES-start)
                record = [rep for rep in REPLAY if start <= rep < start+length]
                if record:
                    before = copy.deepcopy(rng.bit_generator.state)
                mapping = rng.permuted(np.broadcast_to(np.arange(len(city)), (length, len(city))), axis=1)
                permuted = centered[mapping]
                simulated = np.sum(permuted * permuted[:, index].mean(axis=2), axis=1)/q
                result[start:start+length] = simulated
                for rep in record:
                    replay_key = f"global_{key}_{rep}"
                    replay_maps[replay_key] = mapping[rep-start].astype(np.uint16)
                    global_replays.append(dict(key=replay_key, metric=metric, k=k, replicate=rep,
                        batch_start=start, batch_length=length, state_before_batch=before, statistic=float(result[rep])))
            count = tail_count(result, observed)
            global_rows.append(dict(k=k, metric=metric, observed_i=observed, upper_tail_count=count,
                p_upper=(count+1)/(REPLICATES+1), null_mean=float(result.mean()),
                null_q025=float(np.percentile(result, 2.5)), null_q975=float(np.percentile(result, 97.5))))
            global_null[key] = result
            print(f"Global {key}: I={observed:.6f}, P={(count+1)/(REPLICATES+1):.6g}", flush=True)
    global_table = pd.DataFrame(global_rows)
    global_table["p_holm_12"] = multipletests(global_table.p_upper, method="holm")[1]
    global_table.to_csv(OUT/"global_results.csv", index=False)
    np.savez_compressed(OUT/"global_nulls.npz", **global_null)
    write_json("global_replays.json", global_replays)
    values = city[METRICS[0]].to_numpy(float)
    centered = values-values.mean()
    q = centered@centered
    observed, expected, lag = local_i(values, graphs[8])
    np.testing.assert_allclose(observed.sum(), (len(city)-1)*global_i(values, graphs[8]), atol=1e-11)
    local = city.copy()
    local["centered_value"], local["centered_lag"] = centered, lag
    local["local_i"], local["conditional_expectation"] = observed, expected
    local["quadrant"] = categories(centered, lag)
    local_rows, local_replays = [], []
    for i, row in city.iterrows():
        rng = np.random.default_rng(np.random.SeedSequence([20261018, 31, int(row.city_id)]))
        initial = copy.deepcopy(rng.bit_generator.state)
        sampled = conditional_draws(rng, len(city)-1, 8, REPLICATES)
        sampled += sampled >= i
        simulated = (len(city)-1)*centered[i]*centered[sampled].mean(axis=1)/q
        extreme = abs(simulated-expected[i])
        count = tail_count(extreme, abs(observed[i]-expected[i]))
        local_rows.append(dict(upper_extremeness_count=count, p_conditional=(count+1)/(REPLICATES+1),
            simulated_mean=float(simulated.mean()), simulated_variance=float(simulated.var(ddof=0)),
            simulated_q025=float(np.percentile(simulated, 2.5)), simulated_q975=float(np.percentile(simulated, 97.5))))
        maps = []
        for rep in REPLAY:
            key = f"local_{int(row.city_id)}_{rep}"
            replay_maps[key] = sampled[rep].astype(np.uint16)
            maps.append(dict(key=key, replicate=rep, statistic=float(simulated[rep])))
        local_replays.append(dict(city_id=int(row.city_id), index=i, state_initial=initial, draws=maps))
        if (i+1) % 50 == 0:
            print(f"Local cities {i+1}/{len(city)}", flush=True)
    local = pd.concat([local, pd.DataFrame(local_rows)], axis=1)
    local["q_by"] = multipletests(local.p_conditional, method="fdr_by")[1]
    local["q_bh"] = multipletests(local.p_conditional, method="fdr_bh")[1]
    local["map_class"] = np.where(local.q_by <= .05, local.quadrant, "Not retained")
    local.to_csv(OUT/"local_results.csv", index=False)
    write_json("local_replays.json", local_replays)
    np.savez_compressed(OUT/"replay_mappings.npz", **replay_maps)
    counts = []
    for adjustment, column in [("unadjusted", "p_conditional"), ("BH", "q_bh"), ("BY", "q_by")]:
        for kind in ["HH", "LL", "HL", "LH", "Axis"]:
            mask = local[column].le(.05) & local.quadrant.eq(kind)
            counts.append(dict(adjustment=adjustment, quadrant=kind, retained_cities=int(mask.sum()),
                recurrent_mfad=float(local.loc[mask, "recurrent_zone_cumulative_mfad"].sum()),
                recurrent_mfad_share=float(local.loc[mask, "recurrent_zone_cumulative_mfad"].sum()/city.recurrent_zone_cumulative_mfad.sum())))
    pd.DataFrame(counts).to_csv(OUT/"local_class_summary.csv", index=False)
    regional = []
    for region, part in local.groupby("region", sort=True):
        selected = part.loc[part.map_class.eq("HH")]
        regional.append(dict(region=region, sampled_cities=len(part), retained_hh_cities=len(selected),
            share_of_full_cohort=len(selected)/len(city), recurrent_mfad=float(selected.recurrent_zone_cumulative_mfad.sum()),
            share_of_total_recurrent_mfad=float(selected.recurrent_zone_cumulative_mfad.sum()/city.recurrent_zone_cumulative_mfad.sum())))
    pd.DataFrame(regional).to_csv(OUT/"regional_hh_summary.csv", index=False)
    for name, sha in protected.items():
        assert digest(ROOT/name) == sha, name
    names = ["city_inputs.csv", "neighbor_edges.csv", "neighbor_diagnostics.csv", "global_results.csv",
        "global_nulls.npz", "global_replays.json", "local_results.csv", "local_replays.json", "replay_mappings.npz",
        "local_class_summary.csv", "regional_hh_summary.csv"]
    write_json("provenance.json", {"status": "COMPUTED_AWAITING_INDEPENDENT_VERIFICATION_AND_REVIEW",
        "script_sha256": digest(__file__), "contract_sha256": digest(OUT/"analysis_contract.json"),
        "inputs": contract["inputs"], "outputs": {name: digest(OUT/name) for name in names}, "protected_files": protected,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "elapsed_seconds": time.perf_counter()-started}, "raw_event_files_opened": [], "holdout_files_opened": [],
        "scope": "conditional spatial randomization in the frozen city cohort, not causal city effects or independent fire systems"})
    print(global_table.to_string(index=False), flush=True)
    print(pd.DataFrame(counts).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
