"""Locate recurrent-unit ignition origins in WUI; do not estimate perimeter overlap."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from audit_fig1a_readiness import ROOT, digest
from build_fig1b_development import classify_locations, WUI, CONTINENTS
from build_fig1c_development import verify_frozen


BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "06_recurrent_ignition_wui"
A = BASE / "02_fig1a_development"
B = BASE / "03_fig1b_development"
C = BASE / "04_fig1c_development"
D = BASE / "05_fig1d_development/c3s_origin_v2"
EARLY_SMOKE = BASE / "01_smoke_2003"
YEARS = list(range(2003, 2023))
KEYS = ["city_id", "zone"]
ZONES = ["periurban_4p8_25km", "extended_25_50km"]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def assert_identity(events):
    if not events.year.isin(YEARS).all() or events.duplicated(["year", "fire_ID", "city_id"]).any():
        raise ValueError("Invalid year or duplicate same-city event membership")
    if not events.zone.isin(ZONES).all() or not events["size"].gt(0).all():
        raise ValueError("Invalid outer zone or event size")
    consistency = events.groupby(["year", "fire_ID"])[["lon", "lat", "size", "wui_class"]].nunique(dropna=False)
    if not consistency.le(1).all().all():
        raise ValueError("Same event has inconsistent point, size or WUI category")


def summarize(events):
    assert_identity(events)
    rows = []
    for attribution in ["city_indexed", "unique_events"]:
        for scope in ["pooled_4p8_50km"] + ZONES:
            frame = events if scope == "pooled_4p8_50km" else events.loc[events.zone.eq(scope)]
            if attribution == "unique_events":
                frame = frame.drop_duplicates(["year", "fire_ID"])
            wui = frame.wui_class.between(1, 4)
            non = frame.wui_class.between(5, 8)
            unknown = ~(wui | non)
            for measure in ["event_count", "event_area_km2"]:
                weights = pd.Series(1., index=frame.index) if measure == "event_count" else frame["size"]
                total = float(weights.sum())
                if total <= 0:
                    raise ValueError("Empty composition denominator")
                a, b, u = float(weights[wui].sum()), float(weights[non].sum()), float(weights[unknown].sum())
                if not np.isclose(a+b+u, total, rtol=1e-12, atol=1e-9):
                    raise ValueError("WUI composition does not close")
                rows.append({"attribution": attribution, "scope": scope, "measure": measure,
                             "total_weight": total, "wui_weight": a, "non_wui_weight": b, "unknown_weight": u,
                             "wui_percent": a/total*100, "non_wui_percent": b/total*100, "unknown_percent": u/total*100,
                             "valid_only_non_wui_percent": b/(a+b)*100 if a+b else np.nan,
                             "non_wui_unknown_lower_bound_percent": b/total*100,
                             "non_wui_unknown_upper_bound_percent": (b+u)/total*100,
                             "event_links_or_distinct_events": len(frame), "represented_cities": frame.city_id.nunique(),
                             "represented_units": len(frame[KEYS].drop_duplicates())})
    result = pd.DataFrame(rows)
    for measure in result.measure.unique():
        selected = result.loc[result.attribution.eq("city_indexed") & result.measure.eq(measure)]
        total = selected.loc[selected.scope.eq("pooled_4p8_50km"), "total_weight"].item()
        if not np.isclose(total, selected.loc[selected.scope.isin(ZONES), "total_weight"].sum()):
            raise ValueError("City-indexed zones do not close to the pooled domain")
    return result


def main():
    if (OUT / "provenance.json").exists():
        raise ValueError("Completed WUI module exists; review before rerunning")
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    if contract["years"] != YEARS:
        raise ValueError("Unexpected analysis period")
    for folder in [A, B, C]:
        verify_frozen(folder)
    old_b = json.loads((B / "provenance.json").read_text(encoding="utf-8"))
    for continent in CONTINENTS:
        path = WUI / f"{continent}.zip"
        if path.stat().st_size != old_b["wui_archive_stats"][continent]["bytes"] or path.stat().st_mtime_ns != old_b["wui_archive_stats"][continent]["mtime_ns"]:
            raise ValueError("WUI archive changed from reviewed B input")
    protected_files = [ROOT / "inputs/checkpoints/original_manuscript.docx", ROOT / "inputs/checkpoints/original_reviewer_list.docx",
                       D / "original_scale_city_control_effects.csv"]
    protected_files += [D / f"Fig1D_development_DRAFT.{ext}" for ext in ["png", "svg", "pdf", "tiff"]]
    protected_files += list((C / "temporal_increment").glob("C_temporal_*_DRAFT.*"))
    protected = {str(path.relative_to(ROOT)): digest(path) for path in protected_files}
    units = pd.read_csv(C / "development_recurrence_units.csv")
    recurrent = units.loc[units.recurrent_multi, KEYS + ["country", "region", "pathway"]]
    if len(recurrent) != 323 or recurrent.city_id.nunique() != 199 or recurrent.duplicated(KEYS).any():
        raise ValueError("Frozen recurrent-unit definition changed")
    c_provenance = json.loads((C / "provenance.json").read_text(encoding="utf-8"))
    frames, cache_hashes, matching = [], {}, []
    for year in YEARS:
        source = (EARLY_SMOKE if year == 2003 else A / "years") / f"matched_events_{year}.parquet"
        cache_hashes[str(year)] = digest(source)
        if cache_hashes[str(year)] != c_provenance["event_cache_sha256"][str(year)]:
            raise ValueError("Verified event cache changed")
        events = gpd.read_parquet(source, columns=["year", "city_id", "zone", "fire_ID", "size", "geometry"])
        if events.crs != "EPSG:4326" or not events.year.eq(year).all():
            raise ValueError("Unexpected cached event CRS/year")
        events = events.merge(recurrent, on=KEYS, how="inner", validate="many_to_one")
        events["lon"], events["lat"] = events.geometry.x, events.geometry.y
        selected = pd.DataFrame(events.drop(columns="geometry"))
        frames.append(selected)
        matching.append({"year": year, "event_city_links": len(selected), "event_area_km2": selected["size"].sum(),
                         "unique_events": len(selected[["year", "fire_ID"]].drop_duplicates())})
    events = pd.concat(frames, ignore_index=True)
    physical = pd.read_csv(A / "development_city_zone_components.csv.gz").merge(recurrent[KEYS], on=KEYS, validate="many_to_one")
    target = physical.groupby(KEYS+["year"]).fire_size.sum().sort_index()
    observed = events.groupby(KEYS+["year"])["size"].sum().reindex(target.index, fill_value=0)
    np.testing.assert_allclose(observed, target, rtol=1e-12, atol=1e-9)
    if len(events[KEYS].drop_duplicates()) != 323:
        raise ValueError("Recurrent-unit event accounting lost a unit")
    print(f"Loaded {len(events):,} recurrent-unit event links; geometry-derived unique points={len(events[['lon','lat']].drop_duplicates()):,}", flush=True)
    point_cache = OUT / "ignition_location_wui.parquet"
    if point_cache.exists():
        receipt = json.loads((OUT / "point_checkpoint.json").read_text(encoding="utf-8"))
        if receipt["source_cache_sha256"] != cache_hashes or digest(point_cache) != receipt["point_table_sha256"]:
            raise ValueError("Point checkpoint sources changed")
        locations = pd.read_parquet(point_cache)
        direct_checks = receipt["direct_vrt_checks"]
    else:
        locations, direct_checks = classify_locations(events)
        locations.to_parquet(point_cache, index=False)
        write_json(OUT / "point_checkpoint.json", {"source_cache_sha256": cache_hashes,
                   "point_table_sha256": digest(point_cache), "direct_vrt_checks": direct_checks})
    events = events.merge(locations[["lon", "lat", "wui_class", "wui_archive"]], on=["lon", "lat"], validate="many_to_one", how="left")
    if events.wui_class.isna().any():
        raise ValueError("Unclassified point join loss")
    result = summarize(events)
    events.to_parquet(OUT / "recurrent_event_ignition_wui.parquet", index=False)
    result.to_csv(OUT / "wui_composition_by_scope.csv", index=False)
    pd.DataFrame(matching).to_csv(OUT / "annual_recurrent_event_closure.csv", index=False)
    yearly = events.assign(wui_group=np.select([events.wui_class.between(1, 4), events.wui_class.between(5, 8)],
                                               ["Formal WUI", "Non-WUI"], default="Unknown"))
    yearly.groupby(["year", "zone", "wui_group"], as_index=False).agg(
        event_links=("fire_ID", "size"), event_area_km2=("size", "sum")).to_csv(OUT / "annual_wui_composition.csv", index=False)
    for path in protected_files:
        if digest(path) != protected[str(path.relative_to(ROOT))]:
            raise ValueError("Protected manuscript or output changed")
    for folder in [A, B, C]:
        verify_frozen(folder)
    write_json(OUT / "provenance.json", {"status": "RECURRENT_ORIGIN_WUI_FOR_REVIEW_NOT_FROZEN",
        "script_sha256": digest(Path(__file__)), "reused_B_lookup_sha256": digest(ROOT / "scripts/rebuild_v20260408/build_fig1b_development.py"),
        "contract_sha256": digest(OUT / "analysis_contract.json"), "unit_list_sha256": digest(C / "development_recurrence_units.csv"),
        "source_cache_sha256": cache_hashes, "protected_files": protected, "wui_archive_stats": old_b["wui_archive_stats"],
        "wui_manifest_sha256": digest(WUI / "global_wui_zenodo_manifest.csv"), "direct_vrt_checks": direct_checks,
        "event_links": len(events), "distinct_events": len(events[["year", "fire_ID"]].drop_duplicates()),
        "sampled_unique_locations": len(locations), "recurrent_units": 323, "recurrent_cities": 199,
        "summary_sha256": digest(OUT / "wui_composition_by_scope.csv"), "event_table_sha256": digest(OUT / "recurrent_event_ignition_wui.parquet"),
        "raw_or_holdout_event_reads": [], "old_figures_unchanged": True,
        "classification_object": "Actual ignition point on ca.2020 WUI map; not full perimeter overlap or annual historical WUI"})
    print(result.loc[result.scope.eq("pooled_4p8_50km"), ["attribution", "measure", "total_weight", "wui_percent", "non_wui_percent", "unknown_percent"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
