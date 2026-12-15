"""Check the 1215 evidence and recompute selected displays without upstream files."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "rebuild_v20260408"))
from build_result2_joint_history import aggregate, bootstrap_draws

DATA = Path(__file__).resolve().parents[1] / "source_data/1215"


def check_files():
    manifest = json.loads((DATA / "sha256.json").read_text(encoding="utf8"))
    for name, digest in manifest.items():
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    print(f"Verified {len(manifest)} evidence files")


def wui():
    rows = pd.read_csv(DATA / "dual_wui/recurrent_comparison.csv")
    rows = rows.query("attribution == 'city_indexed' and scope == 'pooled_4p8_50km' "
                      "and measure == 'event_area_km2' and support == 'all_links'").set_index("product")
    for product, expected in [("Schug 10 m", [5.45, 93.26, 1.30]),
                              ("Guo 30 m, zero as unmapped", [1.44, 98.56, 0])]:
        row = rows.loc[product]
        pct = 100 * row[["wui_weight", "non_wui_weight", "unknown_weight"]].to_numpy(float) / row.total_weight
        np.testing.assert_allclose(pct.round(2), expected)
        np.testing.assert_allclose(pct.sum(), 100)
        print("Table S3", product, pct.round(2))


def viirs():
    predictions = pd.read_csv(DATA / "E18/out_of_fold_predictions.csv.gz", float_precision="round_trip")
    for row in pd.read_csv(DATA / "E18/summary.csv").itertuples():
        sample = predictions.loc[predictions.metric == row.metric].reset_index(drop=True)
        counts = sample.groupby(sample.R >= 5).viirs_persistent.agg(["sum", "size"])
        np.testing.assert_array_equal(counts.values, [[row.other_positive, row.other_units],
                                                     [row.early_positive, row.early_units]])
        args = [sample[k].to_numpy() for k in ("viirs_persistent", "p0", "p1", "city_fold")]
        result = aggregate(*args)[0, :3]
        np.testing.assert_allclose(result, [row.M0, row.M1, row.delta])
        _, draws, pairs = bootstrap_draws(sample, sample)
        gains = [aggregate(*(x[i] for x in args))[0, 2] for i in pairs[draws].reshape(len(draws), -1)]
        interval = np.nanquantile(gains, [.025, .975])
        np.testing.assert_equal(np.isfinite(gains).sum(), row.bootstrap_valid)
        np.testing.assert_allclose(interval, [row.delta_lo, row.delta_hi])
        print("E18", row.metric, result.round(5), interval.round(5))


def coverage():
    units = pd.read_csv(DATA / "E12/units.csv.gz")
    keys = ["window", "scale_m", "mode", "budget"]
    totals = units.groupby(keys).sum(numeric_only=True)
    observed = totals[["frequency_covered_area", "area_covered_area", "random_expected_area",
                       "new_cell_area"]].div(totals.later_area, axis=0)
    expected = pd.read_csv(DATA / "E12/summary.csv").set_index(keys).sort_index()
    pd.testing.assert_index_equal(observed.index, expected.index)
    np.testing.assert_allclose(observed, expected[["frequency", "area", "random_expected", "new_cell_share"]])
    print("E12 verified", len(expected), "comparisons")
    keys = ["period", "scheme"]
    cities = pd.read_csv(DATA / "E13-Lite/city_coverage.csv").groupby(keys).sum(numeric_only=True)
    pooled = 100 * cities[["history_selected_km2", "geometry_selected_km2"]].div(cities.known_km2, axis=0)
    summary = pd.read_csv(DATA / "E13-Lite/coverage_summary.csv").set_index(keys).sort_index()
    pd.testing.assert_index_equal(pooled.index, summary.index)
    np.testing.assert_allclose(pooled, summary[["pooled_history_pct", "pooled_geometry_pct"]])
    print("Fig. 4C pooled percentages", pooled.loc[("2023-2024", "q80")].values.round(2))


if __name__ == "__main__":
    check_files()
    wui()
    coverage()
    viirs()
