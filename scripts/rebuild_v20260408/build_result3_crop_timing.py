"""Approved daily crop-calendar timing reconstruction, development data only."""

import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import struct
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import affinity

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "18_result3_crop_timing"
PRE = BASE / "17_result3_crop_calendar_readiness"
ARCHIVE = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
UNITS = BASE / "04_fig1c_development/development_recurrence_units.csv"
LOCATIONS = ROOT / "outputs/city_association_matched_controls_v3_pop1m/matched_control_locations.csv"
BANDS = BASE / "01_smoke_2003/working_city_subbands.parquet"
YEARS = list(range(2003, 2023))
WINDOWS = [30, 60, 90]
STRENGTHS = ["event_count", "fire_size", "cumulative_duration"]
SAMPLES = ["recurrent_city", "other_city", "translated_control"]
START, END = date(2002, 1, 1), date(2023, 12, 31)
N_BOOT, SEED = 5000, 20260727


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def city_file(year):
    assert year in YEARS
    return BASE / ("01_smoke_2003" if year == 2003 else "02_fig1a_development/years") / f"matched_events_{year}.parquet"


def control_file(year):
    assert year in YEARS
    return BASE / "05_fig1d_development/c3s_origin_v2/years" / f"source_points_{year}.parquet"


def setup_contract():
    OUT.mkdir(exist_ok=True)
    (OUT / "years").mkdir(exist_ok=True)
    inputs = [ARCHIVE, UNITS, LOCATIONS, BANDS, BASE / "05_fig1d_development/matched_annuli.parquet",
              PRE / "calendar_selected_record_links.csv", PRE / "calendar_match_quality_by_city.csv",
              PRE / "proposed_analysis_specification.md"]
    for year in YEARS:
        inputs.extend([city_file(year), control_file(year)])
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    protected = {}
    for folder in [BASE / "12_result3_landscape_composition/visual_v2_original_style",
                   BASE / "16_result3_weather_response/visual_v1_original_style"]:
        path = folder / "figure_freeze_manifest.json"
        seal = json.loads(path.read_text(encoding="utf-8"))
        protected.update(seal["files"])
        protected[str(path.relative_to(ROOT))] = digest(path)
    old = json.loads((BASE / "16_result3_weather_response/provenance.json").read_text(encoding="utf-8"))
    protected.update(old["protected_files"])
    for name, expected in protected.items():
        assert digest(ROOT / name) == expected, name
    contract = dict(status="AUTHOR_APPROVED_PROSPECTIVE_CROP_TIMING_CONTRACT",
        authorization="Author 可以推进 after delivery of the daily crop-timing specification and explicit request to confirm it",
        years=YEARS, event_class="GFA Croplands in frozen Cropland-managed units; retain independent city attribution",
        main="Daily date-specific regional-calendar support minus actual-calendar-year all-day baseline, W60, event count weighted pooled ratio",
        windows=WINDOWS, strengths=STRENGTHS, samples=SAMPLES,
        calendar="Reuse524city selected24record links; weighted area/(1+distance/250); cross-year periods, actual leap dates, inclusive harvest-start through harvest-end+W days, union coverage",
        quality="All24 main; within500km-only and same-country-only selected-record reweighting, separately; missing support not zero; all-record common-available cohorts also reported",
        monthly="Faithful old365day month-midpoint circular logic and12month mean baseline on same new events, supplementary implementation comparator",
        noncity="302 previously primary-eligible pairs only; same paired-city regional calendar; translated original boundary annuli, never centroid-distance thresholds; only recurrent cropland zones",
        raw_access="Development selected control IDs only: fire_ID,start_date,duration; no raw geometries or other raw fields; stream IDs then decode selected attributes; no holdout files",
        bootstrap=dict(draws=N_BOOT, seed=SEED, cluster="Whole city, all groups and zones together", estimand="Event-strength pooled ratio, not equal-city mean", interval="95percent percentile; no new P-value system", draw_policy="Common draw IDs; pairwise joint-valid mask, never individually filtered difference arrays"),
        date_support=[str(START), str(END)], no_downloads=True, no_manuscript_or_methods_edit=True,
        input_sha256=hashes, protected_files=protected)
    path = OUT / "analysis_contract.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == contract, "Changed prospective contract"
    else:
        write_json(path, contract)
    return contract


def calendar_support(records, window, start=START, end=END):
    """Union each recurring harvest record before weighting; overlaps never double count."""
    result = np.zeros((end-start).days+1, dtype=float)
    weights = records.normalized_weight.to_numpy(float)
    assert len(weights) and np.isclose(weights.sum(), 1)
    for r, weight in zip(records.itertuples(index=False), weights):
        lo = date(2001, 1, 1) + timedelta(days=int(r.Harvest_start)-1)
        hi = date(2001, 1, 1) + timedelta(days=int(r.Harvest_end)-1)
        mask = np.zeros(len(result), dtype=bool)
        for year in range(start.year-2, end.year+1):
            begin = date(year, lo.month, lo.day)
            finish = date(year+int((hi.month,hi.day)<(lo.month,lo.day)), hi.month, hi.day)+timedelta(days=window)
            a, b = max(0, (begin-start).days), min(len(result), (finish-start).days+1)
            if a < b:
                mask[a:b] = True
        result += weight*mask
    assert result.min() >= -1e-12 and result.max() <= 1+1e-12
    return result


def monthly_support(records, window):
    mids = np.array([15,46,74,105,135,166,196,227,258,288,319,349])
    result = np.zeros(12)
    for r in records.itertuples(index=False):
        finish = r.Harvest_end+window
        wrapped = finish
        while wrapped > 365:
            wrapped -= 365
        values = ((mids >= r.Harvest_start) & (mids <= wrapped)) if r.Harvest_start <= wrapped and finish <= 365 else ((mids >= r.Harvest_start) | (mids <= wrapped))
        result += r.normalized_weight*values
    return result


def joint_difference(first, second):
    valid = np.isfinite(first) & np.isfinite(second)
    return (first-second)[valid], valid


def raw_attributes(archive, year, wanted):
    """Decode only selected IDs' approved attributes; retain source FIDs for checks."""
    rows = []
    with archive.open(f"GFA_v20260408_ignitions_{year}.dbf") as stream:
        head = stream.read(32)
        count = struct.unpack_from("<I", head, 4)[0]
        hlen, rlen = struct.unpack_from("<HH", head, 8)
        descriptors = stream.read(hlen-32)
        offsets, offset = {}, 1
        for pos in range(0, len(descriptors)-1, 32):
            item = descriptors[pos:pos+32]
            name = item[:11].split(b"\0",1)[0].decode("ascii")
            if name in {"fire_ID", "start_date", "duration"}:
                offsets[name] = (offset, item[16])
            offset += item[16]
        assert offset == rlen and len(offsets) == 3
        id_offset, id_len = offsets["fire_ID"]
        for start in range(0, count, 32768):
            n = min(32768, count-start)
            block = stream.read(n*rlen)
            assert len(block) == n*rlen
            for j in range(n):
                base = j*rlen
                assert block[base:base+1] == b" "
                event_id = int(block[base+id_offset:base+id_offset+id_len])
                if event_id not in wanted:
                    continue
                fields = {}
                for name in ["start_date", "duration"]:
                    a, width = offsets[name]
                    fields[name] = block[base+a:base+a+width].strip().decode("ascii")
                rows.append(dict(fire_ID=event_id, start_date=fields["start_date"][:10],
                                 duration=float(fields["duration"]), source_fid=start+j))
        assert stream.read() in {b"", b"\x1a"}
    frame = pd.DataFrame(rows, columns=["fire_ID","start_date","duration","source_fid"])
    if len(frame):
        assert frame.groupby("fire_ID").start_date.nunique().max() == 1
        assert frame.groupby("fire_ID").duration.nunique().max() == 1
    frame = frame.drop_duplicates("fire_ID")
    assert set(frame.fire_ID) == wanted
    frame["start_date"] = pd.to_datetime(frame.start_date)
    assert frame.start_date.notna().all() and frame.duration.gt(0).all()
    return frame, count, len(rows)-len(frame)


def prepare_events(contract):
    units = pd.read_csv(UNITS)
    groups = units.loc[units.pathway.eq("Cropland-managed"), ["city_id","zone","recurrent_multi"]].copy()
    assert len(groups) == 412 and groups.recurrent_multi.sum() == 146
    locations = pd.read_csv(LOCATIONS)
    locations = locations.loc[locations.primary_eligible].set_index("city_id")
    assert len(locations) == 302
    eligible = set(groups.loc[groups.recurrent_multi, "city_id"]) & set(locations.index)
    # Transform the frozen original bands, not new centroid-distance circles.
    bands = gpd.read_parquet(BANDS).to_crs("ESRI:54009")
    bands = bands.loc[bands.city_id.isin(eligible)].dissolve(by=["city_id","zone"]).reset_index()
    bands["geometry"] = [affinity.translate(r.geometry, xoff=locations.loc[r.city_id,"dx"], yoff=locations.loc[r.city_id,"dy"]) for r in bands.itertuples()]
    annuli = gpd.read_parquet(BASE / "05_fig1d_development/matched_annuli.parquet")
    errors = []
    for cid, frame in bands.groupby("city_id"):
        target = annuli.loc[annuli.pair_id.eq(cid) & annuli.object_type.eq("control")].geometry.iloc[0]
        errors.append(frame.geometry.union_all().symmetric_difference(target).area/target.area)
    assert max(errors) < 1e-8
    bands = bands[["city_id","zone","geometry"]].to_crs(4326)
    bands.to_parquet(OUT/"translated_original_zones.parquet", index=False)
    accounting = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for year in YEARS:
            checkpoint = OUT/"years"/f"events_{year}.parquet"
            receipt = checkpoint.with_suffix(".json")
            if checkpoint.exists() and receipt.exists():
                saved = json.loads(receipt.read_text())
                assert saved["sha256"] == digest(checkpoint)
                assert saved["contract_sha256"] == digest(OUT/"analysis_contract.json")
                accounting.append(saved)
                continue
            city = pd.read_parquet(city_file(year), columns=["year","fire_ID","city_id","zone","landcover","size","start_date","duration"])
            city = city.loc[city.landcover.eq("Croplands")].merge(groups, on=["city_id","zone"], validate="many_to_one")
            city["sample"] = np.where(city.recurrent_multi, "recurrent_city", "other_city")
            assert not city.duplicated(["year","fire_ID","city_id","zone"]).any()
            point_receipt = json.loads(control_file(year).with_suffix(".json").read_text())
            assert digest(control_file(year)) == point_receipt["sha256"]
            control = pd.read_parquet(control_file(year), filters=[("object_type","==","control"),("gfa_landcover","==","Croplands"),("pair_id","in",sorted(eligible))])
            control = control.rename(columns={"pair_id":"city_id"})
            assert not control.duplicated(["city_id","fire_ID"]).any()
            control["zone"] = ""
            for cid, indices in control.groupby("city_id").groups.items():
                points = gpd.points_from_xy(control.loc[indices,"sample_lon"], control.loc[indices,"sample_lat"])
                memberships = np.zeros(len(indices), dtype=int)
                for r in bands.loc[bands.city_id.eq(cid)].itertuples():
                    inside = np.asarray(points.within(r.geometry))
                    memberships += inside
                    control.loc[np.asarray(indices)[inside],"zone"] = r.zone
                assert (memberships == 1).all(), (year,cid,"Zone membership did not close")
            all_control_crop_links = len(control)
            control = control.merge(groups.loc[groups.recurrent_multi], on=["city_id","zone"], validate="many_to_one")
            attrs, source_rows, duplicates = raw_attributes(archive, year, set(control.fire_ID))
            attrs.to_parquet(OUT/"years"/f"control_attributes_{year}.parquet", index=False)
            control = control.merge(attrs, on="fire_ID", validate="many_to_one")
            control["sample"] = "translated_control"
            control[["city_id","fire_ID","zone","sample_lon","sample_lat","size"]].to_parquet(OUT/"years"/f"control_zone_links_{year}.parquet", index=False)
            columns = ["year","fire_ID","city_id","zone","sample","start_date","size","duration"]
            events = pd.concat([city[columns],control[columns]],ignore_index=True)
            events["year"] = year
            events["start_date"] = pd.to_datetime(events.start_date)
            assert events.start_date.between(pd.Timestamp(START),pd.Timestamp(END)).all()
            assert events[["start_date","duration","size"]].notna().all().all()
            assert events.duration.gt(0).all() and events["size"].gt(0).all()
            assert not events.duplicated(["year","fire_ID","city_id","zone","sample"]).any()
            events.to_parquet(checkpoint,index=False)
            saved = dict(year=year, city_links=len(city), control_links=len(control),
                all_control_crop_links_in_eligible_pairs=all_control_crop_links, selected_control_ids=len(attrs),
                raw_id_records_scanned=source_rows, identical_selected_raw_duplicates=duplicates,
                sha256=digest(checkpoint), contract_sha256=digest(OUT/"analysis_contract.json"))
            write_json(receipt,saved)
            accounting.append(saved)
            print(f"Prepared{year}: city{len(city)}, control{len(control)}, selectedIDs{len(attrs)}",flush=True)
    write_json(OUT/"event_preparation_qa.json",dict(years=accounting,
        max_relative_translated_zone_closure_error=max(errors), eligible_control_cities=len(eligible),
        holdout_records_read=False, old_event_dates_read=False, centroid_distance_used_for_zones=False))


def analyze(contract):
    events = pd.concat([pd.read_parquet(OUT/"years"/f"events_{y}.parquet") for y in YEARS],ignore_index=True)
    events = events.rename(columns={"size":"fire_size","duration":"cumulative_duration"})
    events["event_count"] = 1.0
    records = pd.read_csv(PRE/"calendar_selected_record_links.csv").rename(columns={"Harvest.start":"Harvest_start","Harvest.end":"Harvest_end"})
    quality = pd.read_csv(PRE/"calendar_match_quality_by_city.csv").set_index("city_id")
    links = records.merge(pd.read_csv(UNITS).drop_duplicates("city_id")[["city_id","country"]],on="city_id",validate="many_to_one")
    from audit_result3_crop_readiness import normalize
    links["same_country"] = links.Location.map(normalize).eq(links.country.map(normalize))
    days = pd.date_range(START,END)
    year_labels = np.array(days.year)
    year_list = sorted(set(year_labels))
    aggregate, monthly = [], []
    available = {"within500":set(),"same_country":set()}
    for cid, frame in events.groupby("city_id",sort=True):
        all_records = links.loc[links.city_id.eq(cid)].copy()
        variants = {"all":all_records, "within500":all_records.loc[all_records.distance_km.le(500)].copy(),
                    "same_country":all_records.loc[all_records.same_country].copy()}
        offsets = (frame.start_date-pd.Timestamp(START)).dt.days.to_numpy()
        event_year = frame.start_date.dt.year.to_numpy()
        months = frame.start_date.dt.month.to_numpy()-1
        for variant, selected in variants.items():
            if selected.empty:
                continue
            selected = selected.copy()
            selected["normalized_weight"] /= selected.normalized_weight.sum()
            if variant != "all": available[variant].add(cid)
            for window in WINDOWS:
                support = calendar_support(selected,window)
                baseline = {year:float(support[year_labels==year].mean()) for year in year_list}
                values = support[offsets]
                baselines = np.array([baseline[y] for y in event_year])
                for sample, subset in frame.groupby("sample"):
                    mask = frame["sample"].eq(sample).to_numpy()
                    for strength in STRENGTHS:
                        weights = frame.loc[mask,strength].to_numpy(float)
                        aggregate.append(dict(specification="daily_"+variant,window_days=window,strength=strength,
                            city_id=cid,sample=sample,actual_numerator=float(np.dot(values[mask],weights)),
                            baseline_numerator=float(np.dot(baselines[mask],weights)),denominator=float(weights.sum()),n_events=int(mask.sum())))
                    if variant == "all" and window == 60:
                        for month in range(12):
                            select = mask & (months == month)
                            monthly.append(dict(city_id=cid,sample=sample,month=month+1,n_events=int(select.sum()),
                                actual_support_sum=float(values[select].sum()),baseline_support_sum=float(baselines[select].sum())))
                if variant == "all":
                    old_support = monthly_support(selected,window)
                    for sample, subset in frame.groupby("sample"):
                        mask = frame["sample"].eq(sample).to_numpy()
                        for strength in STRENGTHS:
                            weights = frame.loc[mask,strength].to_numpy(float)
                            aggregate.append(dict(specification="monthly_legacy",window_days=window,strength=strength,
                                city_id=cid,sample=sample,actual_numerator=float(np.dot(old_support[months[mask]],weights)),
                                baseline_numerator=float(old_support.mean()*weights.sum()),denominator=float(weights.sum()),n_events=int(mask.sum())))
    agg = pd.DataFrame(aggregate)
    for variant, ids in available.items():
        frame = agg.loc[agg.specification.eq("daily_all") & agg.city_id.isin(ids)].copy()
        frame["specification"] = "daily_all_common_"+variant
        agg = pd.concat([agg,frame],ignore_index=True)
    agg.to_csv(OUT/"city_calendar_aggregates.csv",index=False)
    pd.DataFrame(monthly).to_csv(OUT/"calendar_month_correspondence.csv",index=False)
    city_ids = np.array(sorted(events.city_id.unique()))
    frequencies = np.random.default_rng(SEED).multinomial(len(city_ids),np.full(len(city_ids),1/len(city_ids)),size=N_BOOT)
    np.save(OUT/"city_bootstrap_frequencies.npy",frequencies)
    pd.DataFrame({"city_id":city_ids}).to_csv(OUT/"bootstrap_city_order.csv",index=False)
    summaries, contrasts = [], []
    for (spec,window,strength), subset in agg.groupby(["specification","window_days","strength"],sort=True):
        draws, observed = {}, {}
        for sample in SAMPLES:
            data = subset.loc[subset["sample"].eq(sample)].set_index("city_id").reindex(city_ids).fillna(0)
            actual, baseline, denom = (data[c].to_numpy(float) for c in ["actual_numerator","baseline_numerator","denominator"])
            assert denom.sum() > 0, (spec,sample,"Empty analysis group")
            numerator = actual-baseline
            draw_denom = frequencies @ denom
            values = np.divide(frequencies @ numerator,draw_denom,out=np.full(N_BOOT,np.nan),where=draw_denom>0)
            valid = np.isfinite(values)
            assert valid.sum() >= .95*N_BOOT, "Insufficient bootstrap support"
            observed[sample] = float(numerator.sum()/denom.sum())
            draws[sample] = values
            summaries.append(dict(specification=spec,window_days=int(window),strength=strength,sample=sample,
                calendar_enrichment=observed[sample],actual_support=float(actual.sum()/denom.sum()),baseline_support=float(baseline.sum()/denom.sum()),
                ci_low=float(np.quantile(values[valid],.025)),ci_high=float(np.quantile(values[valid],.975)),valid_draws=int(valid.sum()),
                n_cities=int((denom>0).sum()),n_events=int(data.n_events.sum()),total_strength=float(denom.sum())))
        for comparison in SAMPLES[1:]:
            difference, valid = joint_difference(draws["recurrent_city"],draws[comparison])
            assert valid.sum() >= .95*N_BOOT
            contrasts.append(dict(specification=spec,window_days=int(window),strength=strength,
                comparison="recurrent_city_minus_"+comparison,difference=observed["recurrent_city"]-observed[comparison],
                ci_low=float(np.quantile(difference,.025)),ci_high=float(np.quantile(difference,.975)),joint_valid_draws=int(valid.sum())))
    pd.DataFrame(summaries).to_csv(OUT/"calendar_enrichment_summary.csv",index=False)
    pd.DataFrame(contrasts).to_csv(OUT/"calendar_enrichment_contrasts.csv",index=False)
    availability = []
    for variant, ids in available.items():
        for sample, frame in events.groupby("sample"):
            availability.append(dict(variant=variant,sample=sample,all_cities=frame.city_id.nunique(),
                available_cities=frame.loc[frame.city_id.isin(ids)].city_id.nunique(),all_events=len(frame),available_events=int(frame.city_id.isin(ids).sum())))
    pd.DataFrame(availability).to_csv(OUT/"calendar_quality_availability.csv",index=False)
    primary = [r for r in summaries if r["specification"]=="daily_all" and r["window_days"]==60 and r["strength"]=="event_count"]
    write_json(OUT/"summary.json",dict(status="COMPUTED_PENDING_INDEPENDENT_VERIFICATION",primary=primary,
        event_links=len(events),cities=len(city_ids),summary_rows=len(summaries),contrast_rows=len(contrasts),
        no_holdout_fire_read=True,no_methods_or_manuscript_edit=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["prepare","analyze","all"],default="all")
    args = parser.parse_args()
    contract = setup_contract()
    if args.stage in {"prepare","all"}: prepare_events(contract)
    if args.stage in {"analyze","all"}: analyze(contract)
    for name, expected in {**contract["input_sha256"],**contract["protected_files"]}.items():
        assert digest(ROOT/name)==expected,name
    write_json(OUT/"provenance.json",dict(script_sha256=digest(Path(__file__)),contract_sha256=digest(OUT/"analysis_contract.json"),
        input_sha256=contract["input_sha256"],protected_files=contract["protected_files"],
        outputs={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob("*") if p.is_file() and p.name!="provenance.json"}))
    print("Crop timing stage completed:",args.stage,flush=True)


if __name__=="__main__": main()
