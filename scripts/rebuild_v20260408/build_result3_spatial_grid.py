"""D2 full-source multiscale grids, 5km strict-zone check, and fixed null."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from build_result3_event_geometry_library import ROOT, BASE, sha, save_json
from result3_spatial_grid_core import grid_fraction, metrics, repeated_share, bh_adjust

LIBRARY = BASE / "24_result3_event_geometry_library"
OUT = BASE / "25_result3_spatial_grid"
BANDS = BASE / "01_smoke_2003/working_city_subbands.parquet"
COHORT_KEYS = ["city_id", "zone", "pathway"]


def initialize():
    verification = json.loads((LIBRARY / "independent_verification.json").read_text())
    assert verification["status"] == "FORMAL_EVENT_GEOMETRY_LIBRARY_INDEPENDENT_VERIFICATION_PASS"
    if OUT.exists():
        assert (OUT / "preflight_crs_failure/analysis_contract.json").exists()
        assert not (OUT / "analysis_zones.parquet").exists(), "Preserve any started D2 run"
    library_contract = json.loads((LIBRARY / "analysis_contract.json").read_text(encoding="utf-8"))
    protected = {**library_contract["protected_files"], **json.loads((LIBRARY / "delivery_manifest.json").read_text())}
    protected[str((LIBRARY / "independent_verification.json").relative_to(ROOT))] = sha(LIBRARY / "independent_verification.json")
    for name, expected in protected.items():
        assert sha(ROOT / name) == expected, name
    links = pd.read_parquet(LIBRARY / "frozen_event_unit_links.parquet")
    cohort = links[COHORT_KEYS].drop_duplicates().sort_values(["city_id", "zone"]).reset_index(drop=True)
    assert len(cohort) == 323 and len(links) == 664122
    OUT.mkdir(exist_ok=True)
    for name in ["footprints", "cell_year", "clipping"]:
        (OUT / name).mkdir(exist_ok=True)
    save_json(OUT / "analysis_contract.json", dict(status="AUTHOR_AUTHORIZED_D2_PRESPECIFIED_CONTRACT",
        authorization="Author accepted formal geometry adoption and continuation into D2 after library verification",
        years=list(range(2003, 2023)), cohort_units=323, primary_scale_m=5000, other_full_scales_m=[2500, 10000],
        primary_object="Full footprints of zone-attributed events; sum original event size once across all components",
        allocation="source_size*intersection_area/full_event_area; no normalization to intersection sum",
        strict_zone_check="5km only, original fixed zone, same full-event denominator; zero overlap is zero allocated area, not event exclusion",
        intersection_semantics="Intermediate point/line contacts contribute zero area; full source Polygon/MultiPolygon retained unchanged",
        active_definition="strictly positive mapped allocation, no minimum cell/event threshold",
        measures=["cumulative allocation share in cells active >=2fileyears", "2003-12 vs2013-22 active-cell Jaccard",
                  "cumulative-allocation-weighted longest consecutive cell run", "median consecutive-fileyear centroid WGS84 geodesic shift"],
        centroid="allocation weighted grid centers; gapped active-year pairs separate; planar distances implementation companion",
        null="Main full-source5km only; historical active support; independently permute annual cell values including zeros",
        permutations=999, seed=20260723, generator="numpy default_rng, sorted city_id/zone, batches32, permuted(axis=2)",
        null_ties="ratio difference <=1e-12 treated as numerical tie; upper primary, lower diagnostic only",
        multiple_testing="BH across informative main-unit upper tests; simulated null spread <=1e-12 or support<2 marked uninformative, no unit removal",
        clipping_null="No separate clipping null-test family; compare same four descriptive measures only",
        verification_units_zero_based=[0, 1, 17, 161, 322],
        source_bands_sha256=sha(BANDS), source_bands_stored_crs="EPSG:4326", analysis_zone_crs="ESRI:54009",
        zone_conversion="Reproject the frozen geographic subbands; do not regenerate boundaries or buffer",
        startup_correction="Prior no-outcome CRS assertion snapshot preserved under preflight_crs_failure",
        protected_files=protected,
        source_legacy_sha256=sha(ROOT / "inputs/checkpoints/legacy_spatial_mobility.py"),
        scripts={str(path.relative_to(ROOT)):sha(path) for path in [Path(__file__), Path(__file__).with_name("result3_spatial_grid_core.py")]},
        prohibited="No new repairs/filters/labels, holdout/weather/raw event reads, downloaded inputs, manuscript/Methods changes or figures"))
    cohort.to_csv(OUT / "cohort.csv", index=False)
    bands = gpd.read_parquet(BANDS)
    assert bands.crs == "EPSG:4326"
    bands = bands.to_crs("ESRI:54009")
    assert bands.crs == "ESRI:54009"
    zones = {}
    for row in cohort.itertuples(index=False):
        geometries = bands.loc[bands.city_id.eq(row.city_id) & bands.zone.eq(row.zone)].geometry.to_numpy()
        assert len(geometries)
        zone = shapely.union_all(geometries)
        assert zone.is_valid and zone.area > 0
        zones[(row.city_id, row.zone)] = zone
    pd.DataFrame([dict(city_id=cid, zone=zone, projected_wkb=bytes(shapely.to_wkb(geometry)))
        for (cid, zone), geometry in zones.items()]).to_parquet(OUT / "analysis_zones.parquet", index=False)
    return links, cohort, zones


def build_grids(links, zones):
    totals = []
    for year in range(2003, 2023):
        events = pd.read_parquet(LIBRARY / "years" / f"event_geometries_{year}.parquet")
        geometries = shapely.from_wkb(events.projected_wkb.to_numpy())
        area = events.projected_area_m2.to_numpy()
        footprint_rows = []
        max_error = 0.0
        for i, row in enumerate(events.itertuples(index=False)):
            gx, gy, fraction = grid_fraction(geometries[i], 2500, area[i])
            error = abs(float(fraction.sum())-1)
            assert error <= 1e-8, (year, row.fire_ID, error)
            max_error = max(max_error, error)
            footprint_rows.extend((int(row.fire_ID), int(x), int(y), float(weight)) for x, y, weight in zip(gx, gy, fraction))
        footprints = pd.DataFrame(footprint_rows, columns=["fire_ID", "gx_2500", "gy_2500", "fraction"])
        footprints.to_parquet(OUT / "footprints" / f"full_{year}.parquet", index=False)
        annual_links = links.loc[links.year.eq(year)]
        joined = annual_links.merge(footprints, on="fire_ID", validate="many_to_many")
        joined["mapped_extent"] = joined["size"]*joined.fraction
        cells = []
        group_keys = COHORT_KEYS + ["year", "gx", "gy"]
        for scale in [2500, 5000, 10000]:
            factor = scale//2500
            joined["gx"], joined["gy"] = joined.gx_2500//factor, joined.gy_2500//factor
            grouped = joined.groupby(group_keys, as_index=False).mapped_extent.sum()
            grouped["mode"], grouped["scale_m"] = "full_source", scale
            cells.append(grouped)
        # Link-wise strict-zone allocation retains the original full-event denominator.
        positions = dict(zip(events.fire_ID, range(len(events))))
        clipped_rows, clipped_link_rows = [], []
        for row in annual_links.itertuples(index=False):
            position = positions[row.fire_ID]
            intersection = shapely.intersection(geometries[position], zones[(row.city_id, row.zone)])
            assert intersection.is_valid
            fraction_kept = float(intersection.area/area[position])
            assert 0 <= fraction_kept <= 1+1e-9
            gx, gy, fractions = grid_fraction(intersection, 5000, area[position])
            assert abs(float(fractions.sum())-fraction_kept) <= 1e-8
            clipped_link_rows.append((row.city_id, row.zone, row.fire_ID, fraction_kept, row.size*fraction_kept, intersection.geom_type))
            clipped_rows.extend((row.city_id, row.zone, row.pathway, year, int(x), int(y), row.size*float(weight))
                                for x, y, weight in zip(gx, gy, fractions))
        clipped_links = pd.DataFrame(clipped_link_rows, columns=["city_id", "zone", "fire_ID", "fraction_kept", "mapped_extent", "intersection_type"])
        clipped_links.to_parquet(OUT / "clipping" / f"links_{year}.parquet", index=False)
        clipped = pd.DataFrame(clipped_rows, columns=group_keys+["mapped_extent"])
        clipped = clipped.groupby(group_keys, as_index=False).mapped_extent.sum()
        clipped["mode"], clipped["scale_m"] = "strict_zone", 5000
        cells.append(clipped)
        annual = pd.concat(cells, ignore_index=True)
        assert annual.mapped_extent.gt(0).all()
        expected = annual_links.groupby(["city_id", "zone"])["size"].sum()
        for scale in [2500, 5000, 10000]:
            actual = annual.loc[annual["mode"].eq("full_source") & annual.scale_m.eq(scale)].groupby(["city_id", "zone"]).mapped_extent.sum()
            np.testing.assert_allclose(actual.reindex(expected.index), expected, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(clipped.mapped_extent.sum(), clipped_links.mapped_extent.sum(), rtol=1e-8, atol=1e-9)
        annual.to_parquet(OUT / "cell_year" / f"cells_{year}.parquet", index=False)
        totals.append(dict(year=year, events=len(events), links=len(annual_links), base_positive_intersections=len(footprints),
                           max_event_fraction_error=max_error, cell_year_rows=len(annual), zero_clipped_links=int(clipped_links.fraction_kept.eq(0).sum())))
        pd.DataFrame(totals).to_csv(OUT / "grid_progress.csv", index=False)
        print(json.dumps(totals[-1]), flush=True)


def observed_metrics(cohort):
    cells = pd.concat([pd.read_parquet(OUT / "cell_year" / f"cells_{year}.parquet") for year in range(2003, 2023)], ignore_index=True)
    results, shifts = [], []
    for key, group in cells.groupby(["city_id", "zone", "pathway", "mode", "scale_m"], sort=True):
        record = dict(zip(["city_id", "zone", "pathway", "mode", "scale_m"], key))
        measured, pairs = metrics(group, int(key[-1]))
        results.append({**record, **measured})
        shifts.extend({**record, **pair} for pair in pairs)
    observed = pd.DataFrame(results)
    required = cohort.merge(pd.DataFrame([dict(mode="full_source", scale_m=s) for s in [2500, 5000, 10000]] +
                                         [dict(mode="strict_zone", scale_m=5000)]), how="cross")
    observed = required.merge(observed, on=COHORT_KEYS+["mode", "scale_m"], how="left", validate="one_to_one")
    observed["support_status"] = np.where(observed.n_cells.notna(), "POSITIVE_ALLOCATED_SUPPORT", "NO_POSITIVE_CLIPPED_SUPPORT_UNDEFINED")
    assert len(observed) == 1292
    observed.to_csv(OUT / "unit_metrics.csv", index=False)
    pd.DataFrame(shifts).to_csv(OUT / "centroid_comparisons.csv", index=False)
    return cells, observed


def conditional_null(cells, observed, cohort):
    rng = np.random.default_rng(20260723)
    all_draws = np.full((len(cohort), 999), np.nan)
    records, states = [], []
    selected = cells.loc[cells["mode"].eq("full_source") & cells.scale_m.eq(5000)]
    observed_main = observed.loc[observed["mode"].eq("full_source") & observed.scale_m.eq(5000)].set_index(["city_id", "zone"])
    for i, unit in enumerate(cohort.itertuples(index=False)):
        group = selected.loc[selected.city_id.eq(unit.city_id) & selected.zone.eq(unit.zone)]
        pivot = group.pivot_table(index="year", columns=["gx", "gy"], values="mapped_extent", fill_value=0, aggfunc="sum").reindex(range(2003, 2023), fill_value=0)
        array = pivot.to_numpy()
        states.append(dict(unit_index=i, city_id=unit.city_id, zone=unit.zone, state=rng.bit_generator.state))
        observed_share = float(repeated_share(array))
        assert abs(observed_share-observed_main.loc[(unit.city_id, unit.zone), "repeated_cell_share"]) <= 1e-12
        row = dict(unit_index=i, city_id=unit.city_id, zone=unit.zone, pathway=unit.pathway, cells=array.shape[1], observed_share=observed_share)
        if array.shape[1] < 2:
            row.update(status="UNINFORMATIVE_SUPPORT_LT2", test_eligible=False)
            records.append(row)
            continue
        for start in range(0, 999, 32):
            count = min(32, 999-start)
            simulated = rng.permuted(np.broadcast_to(array, (count, *array.shape)), axis=2)
            if start == 0:
                np.testing.assert_allclose(np.sort(simulated, axis=2), np.broadcast_to(np.sort(array, axis=1), simulated.shape), rtol=0, atol=0)
            all_draws[i, start:start+count] = repeated_share(simulated)
        draw = all_draws[i]
        eligible = np.ptp(draw) > 1e-12
        row.update(status="INFORMATIVE" if eligible else "UNINFORMATIVE_SIMULATED_NULL_CONSTANT", test_eligible=bool(eligible),
            null_mean=float(draw.mean()), null_q025=float(np.quantile(draw, .025)), null_q975=float(np.quantile(draw, .975)),
            p_upper_raw=float((1+(draw >= observed_share-1e-12).sum())/1000),
            p_lower_diagnostic=float((1+(draw <= observed_share+1e-12).sum())/1000))
        records.append(row)
        if (i+1) % 25 == 0:
            print(f"Conditional null {i+1}/{len(cohort)}", flush=True)
    null = pd.DataFrame(records)
    null["q_upper_BH"] = np.nan
    valid = null.test_eligible
    if valid.any():
        null.loc[valid, "q_upper_BH"] = bh_adjust(null.loc[valid, "p_upper_raw"].to_numpy())
    null["higher_than_conditional_null_BH05"] = null.q_upper_BH.le(.05)
    null.to_csv(OUT / "conditional_null_5km.csv", index=False)
    np.save(OUT / "conditional_null_draws.npy", all_draws)
    save_json(OUT / "null_rng_states.json", states)
    return null


def main():
    links, cohort, zones = initialize()
    print("D2 contract saved before any new grid intersection", flush=True)
    build_grids(links, zones)
    cells, observed = observed_metrics(cohort)
    null = conditional_null(cells, observed, cohort)
    summary = dict(status="D2_COMPUTED_PENDING_INDEPENDENT_VERIFICATION_AUTHOR_REVIEW",
        units=323, unit_metric_rows=len(observed), null_informative=int(null.test_eligible.sum()),
        null_uninformative=int((~null.test_eligible).sum()),
        upper_BH05_units=int(null.higher_than_conditional_null_BH05.sum()),
        no_new_labels=True, figures_created=False, manuscript_modified=False)
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    for name, expected in contract["protected_files"].items():
        assert sha(ROOT / name) == expected, name
    save_json(OUT / "summary.json", summary)
    save_json(OUT / "delivery_manifest.json", {str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob("*") if p.is_file()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
