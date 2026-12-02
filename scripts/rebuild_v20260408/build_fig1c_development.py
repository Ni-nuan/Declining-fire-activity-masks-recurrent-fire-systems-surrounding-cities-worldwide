"""Rebuild P021 discovery using development-only peer references and cached events."""

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_fig1a_readiness import ROOT, CODE, digest


OUT = ROOT / "outputs/rebuild_v20260408/04_fig1c_development"
FIG1A = ROOT / "outputs/rebuild_v20260408/02_fig1a_development"
SMOKE = ROOT / "outputs/rebuild_v20260408/01_smoke_2003"
LEGACY_PATH = CODE / "code/02_core_identification/scripts/P33_multidimensional_fire_activity_validation.py"
YEARS = list(range(2003, 2023))
THRESHOLD = (len(YEARS) + 1) // 2
KEYS = ["city_id", "zone"]


def legacy_module():
    spec = importlib.util.spec_from_file_location("legacy_recurrence_definitions", LEGACY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_frozen(directory):
    manifest = json.loads((directory / "figure_freeze_manifest.json").read_text(encoding="utf-8"))
    for section in ["frozen_figure_exports", "supporting_data_fingerprints"]:
        for name, expected in manifest[section].items():
            if digest(directory / name) != expected:
                raise ValueError(f"Frozen input changed: {name}")


def pathway_composition(events, units):
    contribution = events.groupby(KEYS + ["event_pathway"], as_index=False).agg(extent_km2=("size", "sum"))
    contribution["extent_share"] = contribution.extent_km2 / contribution.groupby(KEYS).extent_km2.transform("sum")
    ranked = contribution.sort_values(KEYS + ["extent_km2", "event_pathway"], ascending=[True, True, False, True])
    dominant = ranked.drop_duplicates(KEYS).rename(columns={"event_pathway": "dominant_fire_pathway", "extent_share": "dominant_extent_share"})
    dominant = units[KEYS].merge(dominant, on=KEYS, how="left", validate="one_to_one")
    dominant["no_development_events"] = dominant.dominant_fire_pathway.isna()
    dominant["dominant_fire_pathway"] = dominant.dominant_fire_pathway.fillna("Other")
    return contribution, dominant


def city_summary(units, coordinates):
    all_city = units.groupby(["city_id", "city_name", "country", "region"], as_index=False).agg(
        all_zone_cumulative_mfad=("cumulative_mfad", "sum"), recurrent_zones=("recurrent_multi", "sum"),
        maximum_recurrence_years=("years_multi", "max"))
    recurrent = units.loc[units.recurrent_multi].groupby("city_id", as_index=False).agg(
        recurrent_zone_cumulative_mfad=("cumulative_mfad", "sum"))
    city = all_city.merge(recurrent, on="city_id", how="left", validate="one_to_one")
    city["recurrent_zone_cumulative_mfad"] = city.recurrent_zone_cumulative_mfad.fillna(0)
    city["is_recurrent_system"] = city.recurrent_zones.gt(0)
    city = city.merge(coordinates, on="city_id", how="left", validate="one_to_one")
    if city[["lon", "lat"]].isna().any().any():
        raise ValueError("Missing static map coordinates")
    return city


def main():
    if (OUT / "figure_freeze_manifest.json").exists():
        raise ValueError("Frozen Fig.1C requires explicit authorization before recomputation")
    OUT.mkdir(parents=True, exist_ok=True)
    verify_frozen(FIG1A)
    verify_frozen(ROOT / "outputs/rebuild_v20260408/03_fig1b_development")
    legacy = legacy_module()
    panel_path = FIG1A / "development_city_zone_components.csv.gz"
    panel = pd.read_csv(panel_path)
    if (sorted(panel.year.unique()) != YEARS or len(panel) != 1048 * len(YEARS) or
            panel.duplicated(KEYS + ["year"]).any() or not panel.groupby(KEYS).size().eq(len(YEARS)).all()):
        raise ValueError("Incomplete or unexpected development panel")
    region_path = ROOT / "outputs/full_sample_reference_redesign_pop1m/full_sample_annual_panel_active_fire_median.csv.gz"
    regions = pd.read_csv(region_path, usecols=["city_id", "region"]).drop_duplicates()
    regions["region"] = regions.region.str.replace("\ufeff", "", regex=False)
    panel = panel.merge(regions, on="city_id", validate="many_to_one", how="left")
    if panel.region.isna().any():
        raise ValueError("Missing static GHSL region metadata")
    frames, event_hashes = [], {}
    for year in YEARS:
        path = (SMOKE / "matched_events_2003.parquet" if year == 2003 else FIG1A / "years" / f"matched_events_{year}.parquet")
        events = pd.read_parquet(path, columns=["year", "city_id", "zone", "fire_ID", "size", "landcover"])
        if not events.year.eq(year).all() or events.duplicated(KEYS + ["year", "fire_ID"]).any():
            raise ValueError("Unexpected event-cache year or duplicate identity")
        frames.append(events)
        event_hashes[str(year)] = digest(path)
    events = pd.concat(frames, ignore_index=True)
    physical = events.groupby(KEYS + ["year"], as_index=False).agg(size=("size", "sum"))
    closure = panel.merge(physical, on=KEYS + ["year"], how="left", validate="one_to_one")
    if not np.allclose(closure.fire_size, closure["size"].fillna(0), rtol=1e-12, atol=1e-10):
        raise ValueError("Cached event areas do not close to the development panel")
    events["event_pathway"] = events.landcover.map(legacy.pathway)
    panel["pathway"] = "Other"  # Explicit fallback for units with no development-period fire events.
    print("Reusing P33's leave-one-out annual references and two-of-three rule", flush=True)
    classified = legacy.add_multidimensional_references(panel, events, YEARS, "development_2003_2022")
    units = legacy.recurrence_units(classified, THRESHOLD)
    contribution, dominant = pathway_composition(events, units)
    check_pathway = units.merge(dominant, on=KEYS, validate="one_to_one")
    if not check_pathway.pathway.eq(check_pathway.dominant_fire_pathway).all():
        raise ValueError("Period-pathway aggregation does not agree with the original classifier")
    if len(units) != 1048 or units.duplicated(KEYS).any():
        raise ValueError("Unexpected recurrence-unit keys")
    reference_checks = {}
    scope_rows = []
    for metric in ["extent", "persistence", "activity"]:
        reference_checks[metric] = bool(classified[f"{metric}_reference"].gt(0).all() and classified[f"{metric}_reference_n"].ge(10).all())
        scopes = classified.groupby(f"{metric}_reference_scope", as_index=False).size()
        scopes.columns = ["scope", "unit_years"]
        scopes["metric"] = metric
        scopes["share"] = scopes.unit_years / len(classified)
        scope_rows.append(scopes)
    if not all(reference_checks.values()):
        raise ValueError("Nonpositive or undersized peer reference")
    coords_path = ROOT / "inputs/checkpoints/baseline_city_coordinates.csv"
    coordinates = pd.read_csv(coords_path, usecols=["city_id", "lon", "lat"]).drop_duplicates()
    city = city_summary(units, coordinates)
    recurrent = units.loc[units.recurrent_multi]
    region = recurrent.groupby("region", as_index=False).agg(
        recurrent_units=("city_id", "size"), recurrent_cities=("city_id", "nunique"),
        cumulative_mfad=("cumulative_mfad", "sum"))
    region["recurrent_mfad_share"] = region.cumulative_mfad / recurrent.cumulative_mfad.sum()
    region = region.sort_values("cumulative_mfad", ascending=False)
    if not np.isclose(city.recurrent_zone_cumulative_mfad.sum(), recurrent.cumulative_mfad.sum()):
        raise ValueError("City/region/recurrent-unit MFAD mismatch")
    summary = {"development_years": YEARS, "recurrence_threshold_years": THRESHOLD,
               "recurrence_fraction_rule": "at least half; ceil(T/2), preserving 11/22, 6/11 and 5/10 in original P33",
               "total_units": len(units), "recurrent_units": int(units.recurrent_multi.sum()),
               "total_cities": len(city), "recurrent_cities": int(city.is_recurrent_system.sum()),
               "recurrent_unit_share": float(units.recurrent_multi.mean()),
               "total_mfad": float(units.cumulative_mfad.sum()), "recurrent_mfad": float(recurrent.cumulative_mfad.sum()),
               "recurrent_mfad_share": float(recurrent.cumulative_mfad.sum() / units.cumulative_mfad.sum()),
               "asian_regions_recurrent_mfad_share": float(region.loc[region.region.isin(["Central and Southern Asia", "Eastern and South-Eastern Asia"]), "recurrent_mfad_share"].sum()),
               "latin_america_subsaharan_recurrent_mfad_share": float(region.loc[region.region.isin(["Latin America and the Caribbean", "Sub-Saharan Africa"]), "recurrent_mfad_share"].sum()),
               "no_development_event_units": int(dominant.no_development_events.sum()),
               "reference_checks_passed": reference_checks,
               "holdout_files_opened": [], "status": "DEVELOPMENT_RELATIVE_RECURRENCE_DISCOVERY_FOR_REVIEW",
               "boundary": "Relative elevation, not persistent/increasing absolute fire burden; fixed-reference, simple-history and validation work pending"}
    classified.to_csv(OUT / "development_referenced_panel.csv.gz", index=False)
    units.to_csv(OUT / "development_recurrence_units.csv", index=False)
    city.to_csv(OUT / "development_recurrent_city_map.csv", index=False)
    region.to_csv(OUT / "development_recurrent_region_summary.csv", index=False)
    contribution.to_csv(OUT / "development_fire_pathway_contributions.csv", index=False)
    dominant.to_csv(OUT / "development_dominant_fire_pathway.csv", index=False)
    pd.concat(scope_rows).to_csv(OUT / "reference_scope_frequency.csv", index=False)
    units.groupby("years_multi").size().rename("units").to_csv(OUT / "recurrence_year_count_distribution.csv")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    provenance = {"completed_at_utc": datetime.now(timezone.utc).isoformat(),
                  "script_sha256": digest(Path(__file__)), "legacy_classifier_sha256": digest(LEGACY_PATH),
                  "panel_input_sha256": digest(panel_path), "event_cache_sha256": event_hashes,
                  "region_input_sha256": digest(region_path), "coordinate_input_sha256": digest(coords_path),
                  "legacy_functions_used": ["pathway", "add_multidimensional_references", "recurrence_units"],
                  "legacy_main_executed": False, "historical_outcomes_used": False,
                  "historical_metadata_only": ["city_id-region mapping", "city_id-lon-lat for map display"],
                  "raw_or_holdout_event_files_opened": [], "new_release_event_caches_only": True,
                  "pathway_rule": "Largest cumulative ignition-attributed event area by broad fire category within 2003–2022; alphabetical category tie-break; no-event units Other",
                  "map_mfad_rule": "Sum recurrent zones only; all-zone MFAD retained in a separate explicitly named column",
                  "summary_sha256": digest(OUT / "summary.json"),
                  "units_sha256": digest(OUT / "development_recurrence_units.csv"),
                  "city_map_sha256": digest(OUT / "development_recurrent_city_map.csv")}
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(region.to_string(index=False))


if __name__ == "__main__":
    main()
