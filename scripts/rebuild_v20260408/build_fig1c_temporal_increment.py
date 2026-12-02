"""Early-defined groups and fixed-reference sensitivity; never modify C discovery."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_fig1a_readiness import ROOT, digest
from build_fig1c_development import legacy_module, verify_frozen


C = ROOT / "outputs/rebuild_v20260408/04_fig1c_development"
OUT = C / "temporal_increment"
A = C.parent / "02_fig1a_development"
SMOKE = C.parent / "01_smoke_2003"
D = C.parent / "05_fig1d_development/c3s_origin_v2"
KEYS = ["city_id", "zone"]
EARLY = list(range(2003, 2013))
LATE = list(range(2013, 2023))
METRICS = {"extent": "fire_size", "persistence": "cumulative_duration", "activity": "activity_units_5km_7d"}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def classify(base, early_events):
    if not early_events.year.isin(EARLY).all():
        raise ValueError("Dominant-pathway inputs must contain early events only")
    legacy = legacy_module()
    events = early_events.copy()
    events["event_pathway"] = events.landcover.map(legacy.pathway)
    base = base.copy()
    base["pathway"] = "Other"
    # The only events supplied to period_pathways are early records. Peer
    # medians remain grouped by year; no later data enter early references.
    dynamic = legacy.add_multidimensional_references(base, events, EARLY + LATE, "early_pathway_frozen")
    early = dynamic.loc[dynamic.year.isin(EARLY)].copy()
    units = legacy.recurrence_units(early, 5).rename(columns={
        "recurrent_multi": "early_recurrent", "years_multi": "early_years_multi"})
    units["group"] = np.where(units.early_recurrent, "Early recurrent", "Other")
    groups = units[KEYS + ["group", "early_recurrent", "early_years_multi", "pathway"]]
    fixed = groups.copy()
    for metric in METRICS:
        reference = early.groupby(KEYS, as_index=False).agg(
            **{f"{metric}_fixed_reference": (f"{metric}_reference", "median"),
               f"{metric}_early_reference_min_n": (f"{metric}_reference_n", "min")})
        fixed = fixed.merge(reference, on=KEYS, validate="one_to_one")
    if not fixed[[f"{m}_fixed_reference" for m in METRICS]].gt(0).all().all():
        raise ValueError("Fixed reference must be positive")
    result = dynamic.merge(fixed.drop(columns="pathway"), on=KEYS, validate="many_to_one")
    flags = []
    for metric in METRICS:
        column = f"{metric}_fixed_flag"
        result[column] = result[f"{metric}_density"] > result[f"{metric}_fixed_reference"]
        flags.append(column)
    result["fixed_multi_exceed"] = result[flags].sum(axis=1).ge(2)
    return result, units, fixed


def describe(panel):
    physical, proportions = [], []
    for (group, year), frame in panel.groupby(["group", "year"], sort=True):
        for metric, source in METRICS.items():
            values = frame[f"{metric}_density"]
            physical.append({"group": group, "year": year, "metric": metric, "n_units": len(frame),
                             "mean_density": values.mean(), "median_density": values.median(),
                             "q25_density": values.quantile(.25), "q75_density": values.quantile(.75),
                             "physical_total": frame[source].sum(), "mean_physical": frame[source].mean()})
        for method, column in [("Annual peers", "multi_exceed"), ("Fixed early", "fixed_multi_exceed")]:
            proportions.append({"group": group, "year": year, "reference": method,
                                "n_units": len(frame), "n_exceeding": int(frame[column].sum()),
                                "exceedance_percent": frame[column].mean() * 100})
    physical, proportions = pd.DataFrame(physical), pd.DataFrame(proportions)
    rows = []
    for (group, metric), frame in physical.groupby(["group", "metric"]):
        before = frame.loc[frame.year.isin(EARLY), "mean_density"].mean()
        after = frame.loc[frame.year.isin(LATE), "mean_density"].mean()
        rows.append({"group": group, "metric": metric, "early_mean_density": before,
                     "later_mean_density": after, "later_minus_early_percent": (after / before - 1) * 100})
    late = panel.loc[panel.year.isin(LATE)].groupby(KEYS + ["group"], as_index=False).agg(
        later_annual_years=("multi_exceed", "sum"), later_fixed_years=("fixed_multi_exceed", "sum"))
    late_rows = []
    for group, frame in late.groupby("group"):
        for method, column in [("Annual peers", "later_annual_years"), ("Fixed early", "later_fixed_years")]:
            late_rows.append({"group": group, "reference": method, "n_units": len(frame),
                              "mean_later_exceedance_percent": frame[column].mean() / len(LATE) * 100,
                              "later_recurrent_units_ge5": int(frame[column].ge(5).sum()),
                              "later_recurrent_unit_percent": frame[column].ge(5).mean() * 100})
    return physical, proportions, pd.DataFrame(rows), late, pd.DataFrame(late_rows)


def main():
    if (OUT / "provenance.json").exists():
        raise ValueError("Completed temporal increment exists; review before rerunning")
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    if contract["early_years"] != EARLY or contract["later_years"] != LATE:
        raise ValueError("Unexpected period specification")
    for folder in [A, C.parent / "03_fig1b_development", C]:
        verify_frozen(folder)
    files = [ROOT / "inputs/checkpoints/original_manuscript.docx", ROOT / "inputs/checkpoints/original_reviewer_list.docx",
             D / "original_scale_city_control_effects.csv"]
    files += [D / f"Fig1D_development_DRAFT.{ext}" for ext in ["png", "svg", "pdf", "tiff"]]
    protected = {str(path.relative_to(ROOT)): digest(path) for path in files}
    base = pd.read_csv(A / "development_city_zone_components.csv.gz")
    region = pd.read_csv(C / "development_recurrence_units.csv", usecols=KEYS + ["region"]).drop_duplicates()
    base = base.merge(region, on=KEYS, validate="many_to_one")
    if len(base) != 20960 or sorted(base.year.unique()) != EARLY+LATE or base.duplicated(KEYS+["year"]).any():
        raise ValueError("Incomplete or invalid physical panel")
    old_provenance = json.loads((C / "provenance.json").read_text(encoding="utf-8"))
    frames, inputs = [], {}
    for year in EARLY:
        path = (SMOKE if year == 2003 else A / "years") / f"matched_events_{year}.parquet"
        fingerprint = digest(path)
        if fingerprint != old_provenance["event_cache_sha256"][str(year)]:
            raise ValueError("Verified early event cache changed")
        frames.append(pd.read_parquet(path, columns=["year", "city_id", "zone", "size", "landcover"]))
        inputs[str(year)] = fingerprint
    result, units, fixed = classify(base, pd.concat(frames, ignore_index=True))
    physical, proportions, periods, later, later_summary = describe(result)
    if len(units) != 1048 or units.duplicated(KEYS).any() or len(result) != len(base):
        raise ValueError("Unit or panel keys changed")
    if not result.groupby(KEYS).size().eq(20).all() or not proportions.groupby("group").n_units.nunique().eq(1).all():
        raise ValueError("Changing group denominator")
    for metric in METRICS:
        if not result[f"{metric}_reference_n"].ge(10).all():
            raise ValueError("Undersized active peer group")
    result.to_csv(OUT / "temporal_classified_panel.csv.gz", index=False)
    units.to_csv(OUT / "early_defined_units.csv", index=False)
    fixed.to_csv(OUT / "fixed_early_references.csv", index=False)
    physical.to_csv(OUT / "physical_density_trajectories.csv", index=False)
    proportions.to_csv(OUT / "exceedance_trajectories.csv", index=False)
    periods.to_csv(OUT / "early_later_physical_summary.csv", index=False)
    later.to_csv(OUT / "later_unit_year_counts.csv", index=False)
    later_summary.to_csv(OUT / "later_group_summary.csv", index=False)
    scopes = result.groupby(["year", "extent_reference_scope"], as_index=False).size()
    scopes.to_csv(OUT / "annual_reference_scope_frequency.csv", index=False)
    for path in files:
        if digest(path) != protected[str(path.relative_to(ROOT))]:
            raise ValueError("Protected output changed")
    for folder in [A, C.parent / "03_fig1b_development", C]:
        verify_frozen(folder)
    summary = {"status": "C_TEMPORAL_INCREMENT_FOR_REVIEW_NOT_FROZEN", "early_recurrent_units": int(units.early_recurrent.sum()),
               "other_units": int((~units.early_recurrent).sum()), "early_pathway_other_units": int(units.pathway.eq("Other").sum()),
               "early_years": EARLY, "later_years": LATE, "holdout_files_opened": [],
               "scope": "Within-development temporal diagnosis; not untouched holdout or historical-baseline added-value test"}
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "provenance.json", {"script_sha256": digest(Path(__file__)), "contract_sha256": digest(OUT / "analysis_contract.json"),
        "legacy_classifier_sha256": old_provenance["legacy_classifier_sha256"], "early_event_cache_hashes": inputs,
        "physical_panel_sha256": digest(A / "development_city_zone_components.csv.gz"), "protected_files": protected,
        "outputs": {path.name: digest(path) for path in OUT.glob("*.csv*")}, "holdout_files_opened": [],
        "raw_event_files_opened": [], "main_C_discovery_unchanged": True})
    print(json.dumps(summary), flush=True)
    print(periods.round(4).to_string(index=False), flush=True)
    print(later_summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
