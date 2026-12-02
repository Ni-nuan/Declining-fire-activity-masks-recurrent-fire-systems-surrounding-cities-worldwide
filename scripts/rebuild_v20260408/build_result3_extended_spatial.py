"""Add only recent grids, reuse verified development grids, report full spectrum."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from audit_result3_selected_perimeters import sha, save_json
from result3_spatial_grid_core import grid_fraction, metrics, repeated_share, bh_adjust

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
READY = BASE / "26_result3_2003_2024_readiness"
RECENT = BASE / "27_result3_recent_geometry"
OLD = BASE / "25_result3_spatial_grid"
OUT = BASE / "28_result3_extended_spatial"
KEY = ["city_id", "zone", "pathway"]
VARIANTS = [dict(mode="full_source", scale_m=s) for s in [2500, 5000, 10000]] + [dict(mode="strict_zone", scale_m=5000)]


def initialize():
    assert not OUT.exists()
    assert json.loads((RECENT / "independent_verification.json").read_text())["status"] == "RECENT_GEOMETRY_INDEPENDENT_VERIFICATION_PASS"
    previous = json.loads((RECENT / "analysis_contract.json").read_text(encoding="utf-8"))
    protected = {**previous["protected_files"], **json.loads((RECENT / "delivery_manifest.json").read_text())}
    protected[str((RECENT / "independent_verification.json").relative_to(ROOT))] = sha(RECENT / "independent_verification.json")
    sources = [OLD / "analysis_zones.parquet", OLD / "unit_metrics.csv", READY / "common_22season_cohort.csv"]
    sources += [OLD / "cell_year" / f"cells_{y}.parquet" for y in range(2003, 2023)]
    sources += [RECENT / "years" / f"event_geometries_{y}.parquet" for y in [2023, 2024]]
    sources += [Path(__file__), Path(__file__).with_name("result3_spatial_grid_core.py")]
    protected.update({str(p.relative_to(ROOT)): sha(p) for p in sources})
    for name, digest in protected.items():
        assert sha(ROOT / name) == digest, name
    cohort = pd.read_csv(READY / "common_22season_cohort.csv")[KEY].sort_values(["city_id", "zone"]).reset_index(drop=True)
    assert len(cohort) == 321 and cohort.city_id.nunique() == 198
    links = pd.read_parquet(READY / "required_recent_event_links.parquet")
    OUT.mkdir()
    for name in ["footprints", "cell_year", "clipping"]:
        (OUT / name).mkdir()
    save_json(OUT / "analysis_contract.json", dict(status="PROSPECTIVE_22SEASON_SPATIAL_AND_SPECTRUM",
        authority="inputs/checkpoints/result3_extension_contract_20261020.md",
        periods={"development": [2003, 2022], "extended": [2003, 2024]}, fixed_units=321,
        frequency="All1..T integer thresholds, unit and pooled allocation plus cell-count shares; mark2/3/5/10 and ceil(.25/.5/.75*T) descriptively",
        halves={"development": [[2003, 2012], [2013, 2022]], "extended": [[2003, 2013], [2014, 2024]],
                "fixed_length_companion": [[2003, 2012], [2015, 2024]]},
        conditional_null="Full-source5km>=2 only,999,seed20260723,sorted321,batches32;upperBH informative;lowerdiagnostic",
        verification_units_zero_based=[0, 1, 17, 160, 320], protected_files=protected,
        prohibited="No labels/references/source changes, development reintersections, high-threshold inference, figures/Word/Methods"))
    cohort.to_csv(OUT / "cohort.csv", index=False)
    zones = {(r.city_id, r.zone):shapely.from_wkb(r.projected_wkb) for r in pd.read_parquet(OLD / "analysis_zones.parquet").itertuples(index=False)}
    return cohort, links, zones


def recent_grids(links, zones):
    progress = []
    group_keys = KEY + ["year", "gx", "gy"]
    for year in [2023, 2024]:
        events = pd.read_parquet(RECENT / "years" / f"event_geometries_{year}.parquet")
        geometry = shapely.from_wkb(events.projected_wkb.to_numpy())
        areas = events.projected_area_m2.to_numpy()
        rows, max_error = [], 0.
        for i, row in enumerate(events.itertuples(index=False)):
            x, y, weight = grid_fraction(geometry[i], 2500, areas[i])
            error = abs(float(weight.sum())-1)
            assert error <= 1e-8
            max_error = max(max_error, error)
            rows.extend((row.fire_ID, int(a), int(b), float(c)) for a, b, c in zip(x, y, weight))
        footprint = pd.DataFrame(rows, columns=["fire_ID", "gx_2500", "gy_2500", "fraction"])
        footprint.to_parquet(OUT / "footprints" / f"full_{year}.parquet", index=False)
        annual_links = links.loc[links.year.eq(year)]
        joined = annual_links.merge(footprint, on="fire_ID", validate="many_to_many")
        joined["mapped_extent"] = joined["size"]*joined.fraction
        cells = []
        for scale in [2500, 5000, 10000]:
            factor = scale//2500
            joined["gx"], joined["gy"] = joined.gx_2500//factor, joined.gy_2500//factor
            target = joined.groupby(group_keys, as_index=False).mapped_extent.sum()
            target["mode"], target["scale_m"] = "full_source", scale
            cells.append(target)
        positions = dict(zip(events.fire_ID, range(len(events))))
        clip_rows, clip_links = [], []
        for row in annual_links.itertuples(index=False):
            position = positions[row.fire_ID]
            clipped = shapely.intersection(geometry[position], zones[(row.city_id, row.zone)])
            fraction = float(clipped.area/areas[position])
            assert clipped.is_valid and 0 <= fraction <= 1+1e-9
            x, y, weights = grid_fraction(clipped, 5000, areas[position])
            assert abs(float(weights.sum())-fraction) <= 1e-8
            clip_links.append((row.city_id, row.zone, row.fire_ID, fraction, row.size*fraction, clipped.geom_type))
            clip_rows.extend((row.city_id, row.zone, row.pathway, year, int(a), int(b), row.size*float(c)) for a, b, c in zip(x, y, weights))
        clip = pd.DataFrame(clip_rows, columns=group_keys+["mapped_extent"]).groupby(group_keys, as_index=False).mapped_extent.sum()
        clip["mode"], clip["scale_m"] = "strict_zone", 5000
        pd.DataFrame(clip_links, columns=["city_id", "zone", "fire_ID", "fraction_kept", "mapped_extent", "intersection_type"]).to_parquet(
            OUT / "clipping" / f"links_{year}.parquet", index=False)
        cells.append(clip)
        annual = pd.concat(cells, ignore_index=True)
        annual.to_parquet(OUT / "cell_year" / f"cells_{year}.parquet", index=False)
        progress.append(dict(year=year, events=len(events), links=len(annual_links), base_positive_intersections=len(footprint),
            max_event_fraction_error=max_error, cell_year_rows=len(annual)))
        pd.DataFrame(progress).to_csv(OUT / "grid_progress.csv", index=False)
        print(json.dumps(progress[-1]), flush=True)


def load_cells(cohort):
    frames = []
    for year in range(2003, 2025):
        path = (OLD if year <= 2022 else OUT) / "cell_year" / f"cells_{year}.parquet"
        frames.append(pd.read_parquet(path).merge(cohort, on=KEY, how="inner", validate="many_to_one"))
    return pd.concat(frames, ignore_index=True)


def jaccard(frame, early, late):
    a = set(map(tuple, frame.loc[frame.year.between(*early), ["gx", "gy"]].to_numpy()))
    b = set(map(tuple, frame.loc[frame.year.between(*late), ["gx", "gy"]].to_numpy()))
    return len(a & b)/len(a | b) if a | b else np.nan


def calculate_observed(cells, cohort):
    frequency, results, shifts = [], [], []
    old_metrics = pd.read_csv(OLD / "unit_metrics.csv").merge(cohort, on=KEY, validate="many_to_one")
    for label, end in [("development", 2022), ("extended", 2024)]:
        for key, group in cells.loc[cells.year.le(end)].groupby(KEY+["mode", "scale_m"], sort=True):
            record = dict(zip(KEY+["mode", "scale_m"], key), period=label, seasons=end-2002)
            total = group.groupby(["gx", "gy"], sort=True).agg(active_years=("year", "nunique"), allocation=("mapped_extent", "sum"))
            for k in range(1, end-2001):
                mask = total.active_years.ge(k)
                frequency.append({**record, "minimum_years": k, "minimum_proportion": k/(end-2002),
                    "cells_at_least": int(mask.sum()), "total_cells": len(total),
                    "allocation_at_least": float(total.loc[mask, "allocation"].sum()), "total_allocation": float(total.allocation.sum()),
                    "allocation_share": float(total.loc[mask, "allocation"].sum()/total.allocation.sum()), "cell_share": float(mask.mean())})
            if label == "development":
                match = old_metrics.loc[old_metrics.city_id.eq(key[0]) & old_metrics.zone.eq(key[1]) & old_metrics["mode"].eq(key[3]) & old_metrics.scale_m.eq(key[4])]
                assert len(match) == 1
                measured = match.iloc[0].drop(labels=KEY+["mode", "scale_m", "support_status"]).to_dict()
            else:
                measured, pairs = metrics(group, int(key[-1]))
                measured["early_late_jaccard"] = jaccard(group, (2003, 2013), (2014, 2024))
                measured["fixed_length_early_late_jaccard"] = jaccard(group, (2003, 2012), (2015, 2024))
                shifts.extend({**record, **p} for p in pairs)
            results.append({**record, **measured})
        print(f"{label}: observed measures and complete frequency spectrum", flush=True)
    frequency = pd.DataFrame(frequency)
    observed = pd.DataFrame(results)
    assert len(observed) == 321*4*2 and len(frequency) == 321*4*42
    frequency.to_csv(OUT / "unit_frequency_spectrum.csv", index=False)
    observed.to_csv(OUT / "unit_metrics.csv", index=False)
    pd.DataFrame(shifts).to_csv(OUT / "centroid_comparisons.csv", index=False)
    summary_rows = []
    for key, group in frequency.groupby(["period", "seasons", "mode", "scale_m", "minimum_years"], sort=True):
        summary_rows.append(dict(zip(["period", "seasons", "mode", "scale_m", "minimum_years"], key),
            pooled_allocation_share=float(group.allocation_at_least.sum()/group.total_allocation.sum()),
            median_unit_allocation_share=float(group.allocation_share.median()),
            unit_q25=float(group.allocation_share.quantile(.25)), unit_q75=float(group.allocation_share.quantile(.75)),
            pooled_cell_share=float(group.cells_at_least.sum()/group.total_cells.sum()), units=len(group)))
    pd.DataFrame(summary_rows).to_csv(OUT / "frequency_summary.csv", index=False)
    marks = []
    for period, seasons in [("development", 20), ("extended", 22)]:
        for name, threshold in [("2years", 2), ("3years", 3), ("5years", 5), ("10years", 10)] + [
                (f"{int(q*100)}percent", int(np.ceil(q*seasons))) for q in [.25, .5, .75]]:
            marks.append(dict(period=period, seasons=seasons, mark=name, minimum_years=threshold))
    pd.DataFrame(marks).to_csv(OUT / "descriptive_threshold_registry.csv", index=False)
    return observed


def null_test(cells, observed, cohort):
    rng = np.random.default_rng(20260723)
    selected = cells.loc[cells["mode"].eq("full_source") & cells.scale_m.eq(5000)]
    measured = observed.loc[observed.period.eq("extended") & observed["mode"].eq("full_source") & observed.scale_m.eq(5000)].set_index(["city_id", "zone"])
    draws = np.full((321, 999), np.nan)
    rows, states = [], []
    for i, unit in enumerate(cohort.itertuples(index=False)):
        group = selected.loc[selected.city_id.eq(unit.city_id) & selected.zone.eq(unit.zone)]
        array = group.pivot_table(index="year", columns=["gx", "gy"], values="mapped_extent", fill_value=0, aggfunc="sum").reindex(range(2003, 2025), fill_value=0).to_numpy()
        states.append(dict(unit_index=i, city_id=unit.city_id, zone=unit.zone, state=rng.bit_generator.state))
        value = float(repeated_share(array))
        assert abs(value-measured.loc[(unit.city_id, unit.zone), "repeated_cell_share"]) <= 1e-12
        row = dict(unit_index=i, city_id=unit.city_id, zone=unit.zone, pathway=unit.pathway, cells=array.shape[1], observed_share=value)
        if array.shape[1] < 2:
            row.update(status="UNINFORMATIVE_SUPPORT_LT2", test_eligible=False)
        else:
            for start in range(0, 999, 32):
                count = min(32, 999-start)
                simulated = rng.permuted(np.broadcast_to(array, (count, *array.shape)), axis=2)
                draws[i, start:start+count] = repeated_share(simulated)
            draw = draws[i]
            eligible = np.ptp(draw) > 1e-12
            row.update(status="INFORMATIVE" if eligible else "UNINFORMATIVE_SIMULATED_NULL_CONSTANT", test_eligible=bool(eligible),
                null_mean=float(draw.mean()), null_q025=float(np.quantile(draw, .025)), null_q975=float(np.quantile(draw, .975)),
                p_upper_raw=float((1+(draw >= value-1e-12).sum())/1000),
                p_lower_diagnostic=float((1+(draw <= value+1e-12).sum())/1000))
        rows.append(row)
        if (i+1) % 40 == 0:
            print(f"Extended conditional null {i+1}/321", flush=True)
    null = pd.DataFrame(rows)
    null["q_upper_BH"] = np.nan
    valid = null.test_eligible
    null.loc[valid, "q_upper_BH"] = bh_adjust(null.loc[valid, "p_upper_raw"].to_numpy())
    null["higher_than_conditional_null_BH05"] = null.q_upper_BH.le(.05)
    null.to_csv(OUT / "conditional_null_5km.csv", index=False)
    np.save(OUT / "conditional_null_draws.npy", draws)
    save_json(OUT / "null_rng_states.json", states)


def main():
    cohort, links, zones = initialize()
    print("Extended grid/spectrum contract saved BEFORE intersections", flush=True)
    recent_grids(links, zones)
    cells = load_cells(cohort)
    observed = calculate_observed(cells, cohort)
    null_test(cells, observed, cohort)
    protected = json.loads((OUT / "analysis_contract.json").read_text())["protected_files"]
    for name, digest in protected.items():
        assert sha(ROOT / name) == digest, name
    save_json(OUT / "summary.json", dict(status="EXTENDED_SPATIAL_COMPUTED_INDEPENDENT_VERIFICATION_PENDING",
        units=321, cities=198, seasons=22, reused_development_years=20, newly_gridded_years=[2023, 2024],
        observed_metric_rows=len(observed), protected_paths_unchanged=len(protected), figures_created=False, old_results_unchanged=True))
    save_json(OUT / "delivery_manifest.json", {str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob("*") if p.is_file()})


if __name__ == "__main__":
    main()
