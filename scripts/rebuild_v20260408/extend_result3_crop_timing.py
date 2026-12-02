"""Reuse frozen 20-year aggregates and add two years of like-for-like crop timing."""

from datetime import date
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

from audit_result3_selected_perimeters import sha, save_json
from build_result3_crop_timing import calendar_support, monthly_support, joint_difference
from smoke_test_2003 import check_event_ids

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
OLD = BASE / "18_result3_crop_timing"
PRE = BASE / "17_result3_crop_calendar_readiness"
OUT = BASE / "30_result3_extended_crop_timing"
ARCHIVE = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
START, END = date(2002, 1, 1), date(2025, 12, 31)
STRENGTHS = ["event_count", "fire_size", "cumulative_duration"]
SAMPLES = ["recurrent_city", "other_city", "translated_control"]


def prepare():
    assert not OUT.exists()
    units = pd.read_csv(BASE / "04_fig1c_development/development_recurrence_units.csv")
    groups = units.loc[units.pathway.eq("Cropland-managed"), ["city_id", "zone", "recurrent_multi"]]
    assert len(groups) == 412 and groups.recurrent_multi.sum() == 146
    bands = gpd.read_parquet(OLD / "translated_original_zones.parquet")
    controls = bands.merge(groups.loc[groups.recurrent_multi, ["city_id", "zone"]], on=["city_id", "zone"], validate="one_to_one")
    assert controls.crs == "EPSG:4326"
    old_contract = json.loads((OLD / "analysis_contract.json").read_text(encoding="utf-8"))
    protected = {**old_contract["protected_files"], **json.loads((OLD / "analysis_freeze_manifest.json").read_text())["files"]}
    sources = [Path(__file__), Path(__file__).with_name("build_result3_crop_timing.py"), ARCHIVE,
        OLD / "translated_original_zones.parquet", OLD / "city_calendar_aggregates.csv", OLD / "calendar_month_correspondence.csv",
        PRE / "calendar_selected_record_links.csv", BASE / "04_fig1c_development/development_recurrence_units.csv"]
    sources += [BASE / "20_result2_recent_holdout" / f"matched_events_{y}.parquet" for y in [2023, 2024]]
    source_hash = {str(p.relative_to(ROOT)):sha(p) for p in sources}
    for name, digest in protected.items():
        assert sha(ROOT / name) == digest, name
    OUT.mkdir()
    (OUT / "years").mkdir()
    save_json(OUT / "analysis_contract.json", dict(status="PROSPECTIVE_CROP_22SEASON_INCREMENT",
        authorization="2026-10-20 author authorizes all necessary prior-module increments",
        years=list(range(2003, 2025)), fixed_cropland_units=412, recurrent_cropland_units=146,
        object="Same frozen development pathway labels and translated control polygons/pairs; GFA Croplands events",
        recent_access="2023/24 verified city caches; raw ignition Croplands point/identity attributes to recover fixed-zone controls only; no2025/2002 fire files",
        calendar="Same selected24 records/weights; daily leap-aware all-day baseline, inclusive start..harvest_end+W; W60 primary W30/90 companions",
        actual_date_support=[str(START), str(END)], temporal_scope="Local2023/24file seasons, not calendar2023/24",
        reuse="Do not recompute development events or20year calendar aggregates; add recent aggregate numerators/denominators; combined22year pooled ratio",
        uncertainty="5000whole-city draws seed20260727; all groups/zones paired, active-city registry union; percentile intervals; joint-valid contrast draws",
        quality="Same within500/same-country record reweighting, common-available companions and legacy monthly comparison",
        protected_files=protected, source_sha256=source_hash, no_figures_word_methods_or_new_labels=True))
    progress = []
    for year in [2023, 2024]:
        city = pd.read_parquet(BASE / "20_result2_recent_holdout" / f"matched_events_{year}.parquet",
            columns=["year", "fire_ID", "city_id", "zone", "landcover", "size", "start_date", "duration"])
        city = city.loc[city.landcover.eq("Croplands")].merge(groups, on=["city_id", "zone"], validate="many_to_one")
        city["sample"] = np.where(city.recurrent_multi, "recurrent_city", "other_city")
        source_path = f"/vsizip/{ARCHIVE.as_posix()}/GFA_v20260408_ignitions_{year}.shp"
        fields = ["fire_ID", "lat", "lon", "size", "duration", "start_date", "end_date", "landcover", "MODIS_tile"]
        raw = pyogrio.read_dataframe(source_path, columns=fields, where="landcover = 'Croplands'", use_arrow=True, fid_as_index=True)
        assert raw.crs == "EPSG:4326" and raw.geom_type.eq("Point").all() and raw.is_valid.all()
        raw["start_date"], raw["end_date"] = pd.to_datetime(raw.start_date), pd.to_datetime(raw.end_date)
        assert raw[fields].notna().all().all() and np.isfinite(raw[["fire_ID", "lat", "lon", "size", "duration"]]).all().all()
        assert raw["size"].gt(0).all() and raw.duration.gt(0).all() and raw.end_date.ge(raw.start_date).all()
        duplicates = raw.fire_ID.duplicated(keep=False)
        if duplicates.any():
            full = pyogrio.read_dataframe(source_path, fids=raw.index[duplicates].to_numpy(), use_arrow=False)
            assert not full.drop_duplicates().fire_ID.duplicated().any()
        raw, removed = check_event_ids(raw)
        raw["source_fid"], raw["year"] = raw.index.to_numpy(), year
        matched = gpd.sjoin(raw, controls[["city_id", "zone", "geometry"]], how="inner", predicate="within").drop(columns="index_right")
        assert not matched.duplicated(["fire_ID", "city_id", "zone"]).any()
        matched["sample"] = "translated_control"
        matched.to_parquet(OUT / "years" / f"control_source_links_{year}.parquet", index=False)
        columns = ["year", "fire_ID", "city_id", "zone", "sample", "start_date", "size", "duration"]
        events = pd.concat([city[columns], matched[columns]], ignore_index=True)
        assert not events.duplicated(["year", "fire_ID", "city_id", "zone", "sample"]).any()
        events["start_date"] = pd.to_datetime(events.start_date)
        assert events.start_date.between(pd.Timestamp(START), pd.Timestamp(END)).all()
        events.to_parquet(OUT / "years" / f"events_{year}.parquet", index=False)
        progress.append(dict(year=year, city_links=len(city), control_links=len(matched), source_crop_records=len(raw), exact_duplicates_removed=int(removed),
            first=str(events.start_date.min().date()), last=str(events.start_date.max().date())))
        print(json.dumps(progress[-1]), flush=True)
    save_json(OUT / "event_preparation_qa.json", dict(years=progress, fixed_control_zones=len(controls), new_pairs_selected=False))
    return units


def aggregate_recent(units):
    from audit_result3_crop_readiness import normalize
    records = pd.read_csv(PRE / "calendar_selected_record_links.csv").rename(columns={"Harvest.start":"Harvest_start", "Harvest.end":"Harvest_end"})
    records = records.merge(units.drop_duplicates("city_id")[["city_id", "country"]], on="city_id", validate="many_to_one")
    records["same_country"] = records.Location.map(normalize).eq(records.country.map(normalize))
    events = pd.concat([pd.read_parquet(OUT / "years" / f"events_{y}.parquet") for y in [2023, 2024]], ignore_index=True)
    events = events.rename(columns={"size":"fire_size", "duration":"cumulative_duration"})
    events["event_count"] = 1.
    days = pd.date_range(START, END)
    year_labels = days.year.to_numpy()
    rows, monthly = [], []
    available = {"within500":set(), "same_country":set()}
    for cid, frame in events.groupby("city_id", sort=True):
        selected = records.loc[records.city_id.eq(cid)].copy()
        variants = {"all":selected, "within500":selected.loc[selected.distance_km.le(500)].copy(), "same_country":selected.loc[selected.same_country].copy()}
        offsets = (frame.start_date-pd.Timestamp(START)).dt.days.to_numpy()
        actual_years, months = frame.start_date.dt.year.to_numpy(), frame.start_date.dt.month.to_numpy()-1
        for variant, calendar in variants.items():
            if calendar.empty:
                continue
            calendar = calendar.copy()
            calendar["normalized_weight"] /= calendar.normalized_weight.sum()
            if variant != "all":
                available[variant].add(cid)
            for window in [30, 60, 90]:
                support = calendar_support(calendar, window, start=START, end=END)
                baseline = {y:float(support[year_labels == y].mean()) for y in np.unique(year_labels)}
                values, bases = support[offsets], np.array([baseline[y] for y in actual_years])
                old_support = monthly_support(calendar, window) if variant == "all" else None
                for sample, _ in frame.groupby("sample"):
                    mask = frame["sample"].eq(sample).to_numpy()
                    for strength in STRENGTHS:
                        weight = frame.loc[mask, strength].to_numpy(float)
                        common = dict(window_days=window, strength=strength, city_id=cid, sample=sample, denominator=float(weight.sum()), n_events=int(mask.sum()))
                        rows.append(dict(specification="daily_"+variant, **common, actual_numerator=float(np.dot(values[mask], weight)), baseline_numerator=float(np.dot(bases[mask], weight))))
                        if variant == "all":
                            rows.append(dict(specification="monthly_legacy", **common, actual_numerator=float(np.dot(old_support[months[mask]], weight)), baseline_numerator=float(old_support.mean()*weight.sum())))
                    if variant == "all" and window == 60:
                        for month in range(12):
                            chosen = mask & (months == month)
                            monthly.append(dict(city_id=cid, sample=sample, month=month+1, n_events=int(chosen.sum()), actual_support_sum=float(values[chosen].sum()), baseline_support_sum=float(bases[chosen].sum())))
    recent = pd.DataFrame(rows)
    for variant, ids in available.items():
        extra = recent.loc[recent.specification.eq("daily_all") & recent.city_id.isin(ids)].copy()
        extra["specification"] = "daily_all_common_"+variant
        recent = pd.concat([recent, extra], ignore_index=True)
    recent.to_csv(OUT / "recent_city_calendar_aggregates.csv", index=False)
    keys = ["specification", "window_days", "strength", "city_id", "sample"]
    combined = pd.concat([pd.read_csv(OLD / "city_calendar_aggregates.csv"), recent], ignore_index=True).groupby(keys, as_index=False)[["actual_numerator", "baseline_numerator", "denominator", "n_events"]].sum()
    combined.to_csv(OUT / "city_calendar_aggregates.csv", index=False)
    pd.concat([pd.read_csv(OLD / "calendar_month_correspondence.csv"), pd.DataFrame(monthly)], ignore_index=True).groupby(["city_id", "sample", "month"], as_index=False)[["n_events", "actual_support_sum", "baseline_support_sum"]].sum().to_csv(OUT / "calendar_month_correspondence.csv", index=False)
    return combined


def bootstrap(aggregates):
    cities = np.array(sorted(aggregates.city_id.unique()))
    frequencies = np.random.default_rng(20260727).multinomial(len(cities), np.full(len(cities), 1/len(cities)), size=5000)
    pd.DataFrame({"city_id":cities}).to_csv(OUT / "bootstrap_city_order.csv", index=False)
    np.save(OUT / "city_bootstrap_frequencies.npy", frequencies)
    summaries, contrasts = [], []
    for (spec, window, strength), subset in aggregates.groupby(["specification", "window_days", "strength"], sort=True):
        observed, draws = {}, {}
        for sample in SAMPLES:
            data = subset.loc[subset["sample"].eq(sample)].set_index("city_id").reindex(cities).fillna(0)
            actual, baseline, denom = (data[col].to_numpy(float) for col in ["actual_numerator", "baseline_numerator", "denominator"])
            numerator = actual-baseline
            assert denom.sum() > 0
            d = frequencies @ denom
            values = np.divide(frequencies @ numerator, d, out=np.full(5000, np.nan), where=d > 0)
            valid = np.isfinite(values)
            assert valid.sum() >= 4750
            observed[sample], draws[sample] = float(numerator.sum()/denom.sum()), values
            summaries.append(dict(specification=spec, window_days=int(window), strength=strength, sample=sample,
                calendar_enrichment=observed[sample], actual_support=float(actual.sum()/denom.sum()), baseline_support=float(baseline.sum()/denom.sum()),
                ci_low=float(np.quantile(values[valid], .025)), ci_high=float(np.quantile(values[valid], .975)), valid_draws=int(valid.sum()),
                n_cities=int((denom > 0).sum()), n_events=int(data.n_events.sum()), total_strength=float(denom.sum())))
        for other in SAMPLES[1:]:
            difference, valid = joint_difference(draws["recurrent_city"], draws[other])
            assert valid.sum() >= 4750
            contrasts.append(dict(specification=spec, window_days=int(window), strength=strength, comparison="recurrent_city_minus_"+other,
                difference=observed["recurrent_city"]-observed[other], ci_low=float(np.quantile(difference, .025)),
                ci_high=float(np.quantile(difference, .975)), joint_valid_draws=int(valid.sum())))
    pd.DataFrame(summaries).to_csv(OUT / "calendar_enrichment_summary.csv", index=False)
    pd.DataFrame(contrasts).to_csv(OUT / "calendar_enrichment_contrasts.csv", index=False)
    return [r for r in summaries if r["specification"] == "daily_all" and r["window_days"] == 60 and r["strength"] == "event_count"]


def main():
    units = prepare()
    aggregates = aggregate_recent(units)
    primary = bootstrap(aggregates)
    contract = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    for mapping in [contract["protected_files"], contract["source_sha256"]]:
        for path, digest in mapping.items():
            assert sha(ROOT / path) == digest, path
    save_json(OUT / "summary.json", dict(status="EXTENDED_CROP_COMPUTED_INDEPENDENT_VERIFICATION_PENDING", primary=primary,
        units_fixed=412, recurrent_crop_units_fixed=146, seasons=22, old_aggregates_reused=True, protected_paths_unchanged=len(contract["protected_files"])))
    save_json(OUT / "delivery_manifest.json", {str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob("*") if p.is_file()})
    print(json.dumps(primary), flush=True)


if __name__ == "__main__":
    main()
