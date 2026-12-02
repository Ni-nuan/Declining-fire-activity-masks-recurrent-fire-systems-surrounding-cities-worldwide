"""Rebuild matched city/control contrasts on untransformed development densities."""

from datetime import datetime, timezone
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer
from scipy.stats import ttest_1samp
from shapely import affinity
from statsmodels.stats.multitest import multipletests

from audit_fig1a_readiness import ROOT, GHSL, digest
from smoke_test_2003 import load_cities_and_bands
from build_fig1c_development import verify_frozen


OUT = ROOT / "outputs/rebuild_v20260408/05_fig1d_development"
SMOKE = ROOT / "outputs/rebuild_v20260408/01_smoke_2003"
FIG1A = ROOT / "outputs/rebuild_v20260408/02_fig1a_development"
CONTROLS = ROOT / "outputs/city_association_matched_controls_v3_pop1m/matched_control_locations.csv"
AREAS = ROOT / "outputs/landcover_availability_normalization_pop1m/tables/landcover_area_by_pair_object_baseline.csv.gz"
REGISTRY = AREAS.parent / "analysis_polygon_registry.csv"
ARCHIVE = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
YEARS = list(range(2003, 2023))
PATHWAYS = ["All landscapes", "Cropland", "Open vegetation"]
PATHWAY_MAP = {"Croplands": "Cropland", "Grasslands": "Open vegetation", "Savannas": "Open vegetation",
               "Woody savannas": "Open vegetation", "Closed shrublands": "Open vegetation", "Open shrublands": "Open vegetation"}
CONTRACT = {
    "years": YEARS, "cohort": "524 original cities; 302 prespecified primary-eligible matched pairs",
    "control_selection": "Reuse outcome-blind matched locations; no reselection using the new fire release",
    "climate_matching": "Original 2001–2024 climatology; static spatial matching, not a prospective temporal validation",
    "geometry": "Original cores and translated copies; ESRI:54009 buffers, 4.8–50 km annuli; point within WGS84 polygons",
    "assignment": "Primary: independent per-pair ignition attribution on both sides; old nearest-control-only rule as sensitivity",
    "metrics": ["mapped-event count per 1000 km2", "complete ignition-attributed event area per 1000 km2"],
    "denominators": "All landscapes: geometric annulus area; Cropland/Open vegetation: independently mapped C3S pathway area",
    "pathway_eligibility": "At least 25 km2 on BOTH sides in each pair/fire-season; nearest of 2002/2012/2022 snapshots, earlier tie",
    "estimand": "Ratio of equal-pair arithmetic mean densities minus one, times 100; pair means average their eligible development years",
    "absolute_contrast": "Mean of original-scale paired density differences, also reported",
    "zeros": "Keep zero-event observations; no log transform, pseudo-count or per-pair division by zero",
    "uncertainty": "5000 whole-pair nonparametric bootstrap draws, preserving both sides and all eligible years; percentile 95% intervals",
    "tests": "Two-sided one-sample t test on pair-level original-scale differences; BH adjustment separately for two all-landscape and four pathway contrasts",
    "narrative": "Matched spatial associations, not causal urbanization effects; mapped-event density is distinct from coarsened 5-km/7-day activity",
    "holdout_event_reads": False, "landcover_exclusions": False,
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def snapshot_year(year):
    if year not in YEARS:
        raise ValueError("Only development fire seasons are allowed")
    return 2002 if year <= 2007 else 2012 if year <= 2017 else 2022


def build_geometry(controls):
    cities, _, _ = load_cities_and_bands()
    cities = cities.set_index("city_id")
    records = []
    for row in controls.itertuples():
        core = cities.loc[row.city_id].geometry
        shifted = affinity.translate(core, xoff=row.dx, yoff=row.dy)
        for side, shape in [("city", core), ("control", shifted)]:
            geometry = shape.buffer(50000).difference(shape.buffer(4800))
            records.append({"pair_id": row.city_id, "object_type": side,
                            "polygon_area_km2": geometry.area / 1e6,
                            "control_x": shifted.centroid.x, "control_y": shifted.centroid.y,
                            "geometry": geometry})
    geometry = gpd.GeoDataFrame(records, crs="ESRI:54009")
    if not geometry.geometry.is_valid.all() or geometry.geometry.is_empty.any():
        raise ValueError("Invalid matched annulus geometry")
    original = pd.read_csv(REGISTRY, usecols=["pair_id", "object_type", "polygon_area_km2"])
    checked = geometry.drop(columns="geometry").merge(original, on=["pair_id", "object_type"],
                                                       suffixes=("_new", "_cached"), how="inner", validate="one_to_one")
    if len(checked) != 604 or not np.allclose(checked.polygon_area_km2_new, checked.polygon_area_km2_cached, rtol=1e-10):
        raise ValueError("Rebuilt geometry does not agree with the independent area registry")
    selected = geometry.loc[geometry.pair_id.isin(original.pair_id.unique())].drop(columns="geometry")
    cached = pd.read_csv(AREAS)
    checked_area = cached.merge(selected[["pair_id", "object_type", "polygon_area_km2"]],
                               on=["pair_id", "object_type"], suffixes=("_cached", "_new"), validate="many_to_one")
    if not np.allclose(checked_area.polygon_area_km2_cached, checked_area.polygon_area_km2_new, rtol=1e-10):
        raise ValueError("Cached C3S denominators refer to a different geometry")
    geometry.to_parquet(OUT / "matched_annuli.parquet", index=False)
    return geometry


def match_controls(year, bands, expected):
    if year not in YEARS:
        raise ValueError("Holdout event reads are prohibited")
    source = f"/vsizip/{ARCHIVE.as_posix()}/GFA_v20260408_ignitions_{year}.shp"
    events = pyogrio.read_dataframe(source, columns=["fire_ID", "lat", "lon", "size", "landcover"], use_arrow=True)
    if len(events) != expected.raw_event_rows or events.crs != "EPSG:4326":
        raise ValueError("Raw source differs from verified development input")
    events = events.drop_duplicates()
    if len(events) != expected.unique_event_ids or events.fire_ID.duplicated().any():
        raise ValueError("Event identities differ from the prior full-attribute duplicate audit")
    joined = gpd.sjoin(events, bands[["pair_id", "control_x", "control_y", "geometry"]],
                       how="inner", predicate="within").drop(columns="index_right").reset_index(drop=True)
    if joined.duplicated(["pair_id", "fire_ID"]).any():
        raise ValueError("Duplicate same-pair control assignment")
    transformer = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
    x, y = transformer.transform(joined.geometry.x.to_numpy(), joined.geometry.y.to_numpy())
    joined["control_distance_m"] = np.hypot(np.asarray(x) - joined.control_x, np.asarray(y) - joined.control_y)
    joined = joined.sort_values(["fire_ID", "control_distance_m", "pair_id"]).copy()
    joined["legacy_nearest"] = ~joined.fire_ID.duplicated()
    joined["year"] = year
    result = pd.DataFrame(joined[["year", "pair_id", "fire_ID", "size", "landcover", "control_distance_m", "legacy_nearest"]])
    qa = {"year": year, "raw_event_rows": int(expected.raw_event_rows), "unique_source_events": int(expected.unique_event_ids),
          "control_event_links": len(result), "unique_control_events": int(result.fire_ID.nunique()),
          "duplicate_record_identity_reused_from_prior_full_source_audit": True,
          "holdout_records_read": False}
    return result, qa


def annual_densities(year, city_events, control_events, geometry, area_cache, primary_ids, assignment):
    if assignment == "legacy_nearest_control":
        control_events = control_events.loc[control_events.legacy_nearest]
    frames = []
    for side, events in [("city", city_events), ("control", control_events)]:
        events = events.loc[events.pair_id.isin(primary_ids)].copy()
        if events.duplicated(["pair_id", "fire_ID"]).any():
            raise ValueError("Duplicate event within a pair and side")
        events["pathway"] = events.landcover.map(PATHWAY_MAP).fillna("Other")
        all_events = events.assign(pathway="All landscapes")
        tagged = pd.concat([all_events, events.loc[events.pathway.isin(PATHWAYS[1:])]], ignore_index=True)
        grouped = tagged.groupby(["pair_id", "pathway"], as_index=False).agg(
            n_events=("fire_ID", "nunique"), event_area_km2=("size", "sum"))
        base_all = geometry.loc[geometry.object_type.eq(side) & geometry.pair_id.isin(primary_ids),
                                ["pair_id", "polygon_area_km2"]].rename(columns={"polygon_area_km2": "denominator_km2"})
        base_all["pathway"] = "All landscapes"
        base_path = area_cache.loc[area_cache.baseline_year.eq(snapshot_year(year)) & area_cache.object_type.eq(side) &
                                   area_cache.pathway.isin(PATHWAYS[1:]), ["pair_id", "pathway", "pathway_area_km2"]]
        base_path = base_path.rename(columns={"pathway_area_km2": "denominator_km2"})
        base = pd.concat([base_all, base_path], ignore_index=True)
        panel = base.merge(grouped, on=["pair_id", "pathway"], how="left", validate="one_to_one")
        panel[["n_events", "event_area_km2"]] = panel[["n_events", "event_area_km2"]].fillna(0)
        panel["object_type"], panel["year"], panel["assignment"] = side, year, assignment
        panel["eligible_side"] = panel.pathway.eq("All landscapes") | panel.denominator_km2.ge(25)
        for metric in ["n_events", "event_area_km2"]:
            panel[f"{metric}_density"] = panel[metric] / panel.denominator_km2.where(panel.denominator_km2.gt(0)) * 1000
        frames.append(panel)
    panel = pd.concat(frames, ignore_index=True)
    panel["common_eligible"] = panel.groupby(["pair_id", "year", "pathway"]).eligible_side.transform("all")
    return panel


def paired_contrast(pair, draws=5000, seed=20261016):
    if pair.empty or pair[["city", "control"]].isna().any().any() or pair[["city", "control"]].lt(0).any().any():
        raise ValueError("Invalid original-scale paired means")
    city, control = pair.city.to_numpy(), pair.control.to_numpy()
    if control.mean() <= 0:
        raise ValueError("Relative contrast has a zero control mean")
    difference = city - control
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(pair), np.full(len(pair), 1 / len(pair)), size=draws)
    city_boot, control_boot = counts @ city / len(pair), counts @ control / len(pair)
    if (control_boot <= 0).any():
        raise ValueError("A bootstrap sample has zero control mean; review before relative reporting")
    percent_boot = (city_boot / control_boot - 1) * 100
    absolute_boot = city_boot - control_boot
    p = float(ttest_1samp(difference, popmean=0).pvalue) if np.std(difference, ddof=1) > 0 else (1. if np.mean(difference) == 0 else 0.)
    return {"n_pairs": len(pair), "city_mean_density": float(city.mean()), "control_mean_density": float(control.mean()),
            "original_scale_difference": float(difference.mean()),
            "difference_ci_low": float(np.quantile(absolute_boot, .025)), "difference_ci_high": float(np.quantile(absolute_boot, .975)),
            "percent_difference": float((city.mean() / control.mean() - 1) * 100),
            "percent_ci_low": float(np.quantile(percent_boot, .025)), "percent_ci_high": float(np.quantile(percent_boot, .975)),
            "paired_mean_difference_t_p": p, "bootstrap_draws": draws}


def summarize(panel):
    rows, pair_frames = [], []
    for (assignment, pathway), group in panel.loc[panel.common_eligible].groupby(["assignment", "pathway"], sort=True):
        for metric in ["n_events_density", "event_area_km2_density"]:
            wide = group.pivot(index=["pair_id", "year"], columns="object_type", values=metric)
            if wide[["city", "control"]].isna().any().any():
                raise ValueError("Unpaired or missing eligible observation")
            pair = wide.groupby("pair_id").mean().reset_index()
            pair["eligible_years"] = wide.groupby("pair_id").size().to_numpy()
            pair["assignment"], pair["pathway"], pair["metric"] = assignment, pathway, metric
            result = paired_contrast(pair)
            rows.append({"assignment": assignment, "pathway": pathway, "metric": metric,
                         "eligible_pair_years": len(wide), "minimum_eligible_years": int(pair.eligible_years.min()), **result})
            pair_frames.append(pair)
    effects = pd.DataFrame(rows)
    effects["test_family"] = np.where(effects.pathway.eq("All landscapes"), "all_landscapes_two_outcomes", "two_pathways_two_outcomes")
    effects["p_bh"] = effects.groupby(["assignment", "test_family"])["paired_mean_difference_t_p"].transform(
        lambda values: multipletests(values, method="fdr_bh")[1])
    return effects, pd.concat(pair_frames, ignore_index=True)


def main():
    if (OUT / "figure_freeze_manifest.json").exists():
        raise ValueError("Frozen Fig.1D requires explicit authorization before recomputation")
    (OUT / "years").mkdir(parents=True, exist_ok=True)
    contract_path = OUT / "analysis_contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text(encoding="utf-8")) != CONTRACT:
        raise ValueError("Prospective analysis contract changed; review before rerunning")
    write_json(contract_path, CONTRACT)
    for folder in ["02_fig1a_development", "03_fig1b_development", "04_fig1c_development"]:
        verify_frozen(ROOT / "outputs/rebuild_v20260408" / folder)
    original = json.loads((SMOKE / "provenance.json").read_text(encoding="utf-8"))
    if digest(GHSL) != original["ghsl_sha256"] or ARCHIVE.stat().st_size != original["archive_bytes"] or ARCHIVE.stat().st_mtime_ns != original["archive_mtime_ns"]:
        raise ValueError("Source geometry or ignition archive changed")
    controls = pd.read_csv(CONTROLS)
    if len(controls) != 524 or controls.city_id.duplicated().any():
        raise ValueError("Unexpected cached matched-location registry")
    primary_ids = set(controls.loc[controls.primary_eligible, "city_id"])
    if len(primary_ids) != 302:
        raise ValueError("Primary outcome-blind sample changed")
    geometry_path = OUT / "matched_annuli.parquet"
    geometry = gpd.read_parquet(geometry_path) if geometry_path.exists() else build_geometry(controls)
    bands = geometry.loc[geometry.object_type.eq("control")].to_crs("EPSG:4326")
    area = pd.read_csv(AREAS)
    if len(area) != 5436 or area.duplicated(["baseline_year", "pair_id", "object_type", "pathway"]).any() or set(area.pair_id) != primary_ids:
        raise ValueError("Incomplete or duplicated C3S denominator cache")
    verified = pd.read_csv(FIG1A / "annual_quality_summary.csv").set_index("year")
    frames, checks = [], []
    for year in YEARS:
        matched_path, qa_path = OUT / "years" / f"control_matches_{year}.parquet", OUT / "years" / f"qa_{year}.json"
        if matched_path.exists() and qa_path.exists():
            control_events = pd.read_parquet(matched_path)
            qa = json.loads(qa_path.read_text(encoding="utf-8"))
        else:
            control_events, qa = match_controls(year, bands, verified.loc[year])
            control_events.to_parquet(matched_path, index=False)
            write_json(qa_path, qa)
        city_path = SMOKE / "matched_events_2003.parquet" if year == 2003 else FIG1A / "years" / f"matched_events_{year}.parquet"
        city_events = pd.read_parquet(city_path, columns=["year", "city_id", "fire_ID", "size", "landcover"]).rename(columns={"city_id": "pair_id"})
        for assignment in ["pair_local_symmetric", "legacy_nearest_control"]:
            frames.append(annual_densities(year, city_events, control_events, geometry, area, primary_ids, assignment))
        selected = control_events.loc[control_events.pair_id.isin(primary_ids)]
        qa["primary_control_links"] = len(selected)
        qa["primary_control_links_removed_by_legacy_nearest"] = int((~selected.legacy_nearest).sum())
        checks.append(qa)
        print(f"{year}: {len(selected):,} primary control links; legacy nearest removes {qa['primary_control_links_removed_by_legacy_nearest']:,}", flush=True)
    panel = pd.concat(frames, ignore_index=True)
    effects, pairs = summarize(panel)
    panel.to_parquet(OUT / "development_city_control_annual_panel.parquet", index=False)
    pairs.to_csv(OUT / "original_scale_pair_means.csv", index=False)
    effects.to_csv(OUT / "original_scale_city_control_effects.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "annual_matching_qa.csv", index=False)
    controls.loc[controls.primary_eligible].to_csv(OUT / "reused_primary_control_locations.csv", index=False)
    provenance = {"completed_at_utc": datetime.now(timezone.utc).isoformat(), "status": "DEVELOPMENT_FIG1D_FOR_REVIEW",
                  "script_sha256": digest(Path(__file__)), "contract_sha256": digest(contract_path),
                  "matched_locations_sha256": digest(CONTROLS), "C3S_area_cache_sha256": digest(AREAS),
                  "geometry_registry_sha256": digest(REGISTRY), "geometry_sha256": digest(geometry_path),
                  "ghsl_sha256": original["ghsl_sha256"], "ignition_md5_from_readiness": original["archive_md5_from_readiness"],
                  "years": YEARS, "holdout_files_opened": [], "legacy_fire_outcomes_used": False,
                  "reused_inputs": ["outcome-blind matched locations and static matching covariates", "independent C3S pathway-area denominators", "new-release development city-event caches"],
                  "source_metadata_note": "Matching climatology spans 2001–2024; not an early-only predictive benchmark",
                  "metric_note": "n_events is mapped-event frequency, not the 5-km/7-day activity metric used in A/C",
                  "inference_note": "Equal pair weights; percentile whole-pair bootstrap CIs; paired-difference t tests with separate BH families",
                  "scope_note": "All primary-eligible city landscapes, not only recurrent units; no causal or universal city-specific claim",
                  "quality_note": "Input authenticity and local completeness remain unclosed; bootstrap treats matched pairs as independent clusters",
                  "effects_sha256": digest(OUT / "original_scale_city_control_effects.csv")}
    write_json(OUT / "provenance.json", provenance)
    print(effects.loc[effects.assignment.eq("pair_local_symmetric"), ["pathway", "metric", "n_pairs", "percent_difference", "percent_ci_low", "percent_ci_high", "p_bh"]].to_string(index=False))


if __name__ == "__main__":
    main()
