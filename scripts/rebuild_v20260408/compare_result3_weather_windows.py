"""Compare all supported calendars' weather inputs; never choose a calendar."""
from datetime import date
import hashlib
import itertools
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/rebuild_v20260408/15_result3_weather_window_sensitivity"
REC=ROOT/"outputs/rebuild_v20260408/14_result3_fire_season_recovery"
QA=ROOT/"outputs/rebuild_v20260408/13_result3_weather_readiness"
OLD=ROOT/"outputs/multidimensional_fwi_robustness_pop1m"
YEARS=list(range(2003,2023))
KEYS=["city_id","zone"]
METRICS=["fwi98_days","fwi95_days","fwi_mean"]
RADIUS=6371007.181
SINU=f"+proj=sinu +R={RADIUS} +lon_0=0 +units=m +no_defs"
MOLL="ESRI:54009"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def dump(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def climate_day(dates):
    result=dates.dayofyear.to_numpy().astype(int)
    result[dates.is_leap_year & (dates.month>2)]-=1
    result[(dates.month==2)&(dates.day==29)]=59
    return result-1


def window_indices(dates,offset,month):
    result=[]
    for year in YEARS:
        start=pd.Timestamp(year+offset,month,1)
        end=pd.Timestamp(year+offset+1,month,1)
        lo=int(dates.searchsorted(start));hi=int(dates.searchsorted(end))
        if lo>=len(dates) or dates[lo]!=start or hi>len(dates) or dates[hi-1]!=end-pd.Timedelta(days=1):
            raise ValueError("Candidate dates outside verified weather cache")
        result.append((lo,hi))
    assert all(a[1]==b[0] for a,b in zip(result[:-1],result[1:]))
    return result


def calibrated_weather(values,days,windows):
    assert np.isfinite(values).all(), "No temporal missingness permitted in this diagnostic"
    first,last=windows[0][0],windows[-1][1]
    reference=np.arange(first,last)
    thresholds=np.empty((2,365,values.shape[1]),dtype=np.float32)
    support=[]
    for centre in range(365):
        distance=np.minimum((days[reference]-centre)%365,(centre-days[reference])%365)
        selected=reference[distance<=4]
        support.append(len(selected))
        thresholds[:,centre]=np.quantile(values[selected],[.95,.98],axis=0,method="linear").astype(np.float32)
    annual=np.empty((20,values.shape[1],3),dtype=np.float64)
    for i,(lo,hi) in enumerate(windows):
        block=values[lo:hi]
        annual[i,:,0]=(block>thresholds[1,days[lo:hi]]).sum(axis=0)
        annual[i,:,1]=(block>thresholds[0,days[lo:hi]]).sum(axis=0)
        annual[i,:,2]=block.mean(axis=0,dtype=np.float64)
    return thresholds,annual,support


def robust_series(values):
    med=np.median(values,axis=0)
    scale=1.4826*np.median(np.abs(values-med),axis=0)
    mad_zero=scale<=0
    scale=np.where(mad_zero,np.std(values,axis=0,ddof=0),scale)
    constant=scale<=0
    safe=np.where(constant,1,scale)
    z=(values-med)/safe
    z[:,constant]=0
    return z,mad_zero,constant


def tile_grid(names):
    width=math.pi*RADIUS/18
    records=[]
    for tile in sorted(names):
        h,v=int(tile[1:3]),int(tile[4:6])
        x=-math.pi*RADIUS+h*width;y=math.pi*RADIUS/2-v*width
        records.append(dict(tile=tile,geometry=shapely.box(x,y-width,x+width,y)))
    return gpd.GeoDataFrame(records,crs=SINU)


def split_parts(parts,tiles,spacing):
    fine=parts.copy()
    fine.geometry=shapely.segmentize(fine.geometry.to_numpy(),spacing)
    split=gpd.overlay(fine.to_crs(SINU),tiles,how="intersection",keep_geom_type=False).to_crs(MOLL)
    split["raw_area_km2"]=split.area/1e6
    split=split[split.raw_area_km2>0].copy()
    totals=split.groupby("source_row").raw_area_km2.sum()
    expected=parts.set_index("source_row").intersection_km2
    assert len(totals)==len(expected)
    error=((totals-expected)/expected).abs()
    assert error.max()<1e-6, "Projection split fails source-weight closure"
    split["area_km2"]=split.raw_area_km2*split.intersection_km2/split.source_row.map(totals)
    return split.drop(columns="geometry"),float(error.max())


def prepare_weights(overlap,points):
    affected=overlap.loc[overlap.status.isin(["multiple_compatible_windows","no_compatible_window"]),KEYS].drop_duplicates()
    needed=overlap.merge(affected,on=KEYS,validate="many_to_one")
    bands=gpd.read_parquet(ROOT/"outputs/rebuild_v20260408/01_smoke_2003/working_city_subbands.parquet",columns=[*KEYS,"geometry"])
    rings=bands.merge(affected,on=KEYS).to_crs(MOLL).dissolve(by=KEYS).reset_index()
    weights=pd.read_parquet(OLD/"cems025_city_zone_area_weights.parquet").merge(affected,on=KEYS)
    cells=gpd.GeoDataFrame(points[["point_id","lat_index","lon_index"]],geometry=gpd.GeoSeries(shapely.box(
        points.longitude.to_numpy()-.125,points.latitude.to_numpy()-.125,
        points.longitude.to_numpy()+.125,points.latitude.to_numpy()+.125),crs="EPSG:4326")).to_crs(MOLL)
    parts=weights.merge(cells,on=["lat_index","lon_index"],validate="many_to_one").merge(
        rings.rename(columns={"geometry":"ring"}),on=KEYS,validate="many_to_one")
    geometry=shapely.intersection(parts.geometry.to_numpy(),parts.ring.to_numpy())
    assert np.allclose(shapely.area(geometry)/1e6,parts.intersection_km2,rtol=1e-6,atol=.001)
    parts=gpd.GeoDataFrame(parts.drop(columns=["geometry","ring"]),geometry=geometry,crs=MOLL)
    parts["source_row"]=np.arange(len(parts))
    tiles=tile_grid(needed.tile.unique())
    coarse,coarse_error=split_parts(parts,tiles,1000)
    fine,fine_error=split_parts(parts,tiles,500)
    index=["source_row","tile"]
    comparison=coarse.set_index(index).area_km2.to_frame("coarse").join(fine.set_index(index).area_km2.rename("fine"),how="outer").fillna(0)
    denom=comparison.index.get_level_values("source_row").map(parts.set_index("source_row").intersection_km2)
    discrepancy=np.abs(comparison.fine-comparison.coarse)/np.asarray(denom)
    assert discrepancy.max()<=1e-5, "Tile split resolution check fails"
    missing=pd.read_csv(QA/"all_days_missing_weather_points.csv").point_id
    fine["weather_valid"]=~fine.point_id.isin(missing)
    fine.to_parquet(OUT/"cell_tile_weights.parquet",index=False)
    coverage=fine.groupby(KEYS).area_km2.sum().to_frame("all_area_km2")
    coverage["valid_area_km2"]=fine[fine.weather_valid].groupby(KEYS).area_km2.sum()
    assert coverage.valid_area_km2.gt(0).all()
    coverage["valid_area_fraction"]=coverage.valid_area_km2/coverage.all_area_km2
    coverage.to_csv(OUT/"unit_weather_area_coverage.csv")
    dump("geometry_qa.json",dict(source_cell_parts=len(parts),split_rows=len(fine),
        coarse_area_relative_error=coarse_error,fine_area_relative_error=fine_error,
        maximum_normalized_resolution_difference=float(discrepancy.max()),
        valid_units=len(coverage),fixed_source_weights_preserved=True))
    return fine,coverage


def main():
    assert not (OUT/"summary.json").exists(), "Preserve completed diagnostic"
    contract_path=OUT/"analysis_contract.json"
    contract=json.loads(contract_path.read_text(encoding="utf-8"))
    assert contract["status"]=="PROSPECTIVE_AUTHOR_APPROVED_WINDOW_INPUT_SENSITIVITY_ONLY"
    prior=json.loads((REC/"provenance.json").read_text(encoding="utf-8"))
    protected=dict(prior["protected_files"])
    for directory in [REC,QA]:
        for path in directory.rglob("*"):
            if path.is_file(): protected[str(path.relative_to(ROOT))]=digest(path)
    material=json.loads((QA/"material_verification.json").read_text(encoding="utf-8"))
    for name,expected in material["fingerprints"].items():
        assert digest(ROOT/name)==expected,name
        protected[name]=expected
    archive=ROOT/"data/raw/gfa_v20260408_full/SHP_ignitions.zip"
    assert digest(archive)==prior["archive_sha256"]
    protected[str(archive.relative_to(ROOT))]=prior["archive_sha256"]
    for name,expected in protected.items(): assert digest(ROOT/name)==expected,name
    dump("preflight.json",dict(contract_sha256=digest(contract_path),script_sha256=digest(Path(__file__)),
        protected_files=protected))
    dates=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(OLD/"cems025_extracted_daily_dates.csv").date))
    assert dates.equals(pd.date_range("2002-01-01","2023-12-31"))
    cached=np.load(OLD/"cems025_extracted_daily_fwi.npy",mmap_mode="r",allow_pickle=False)
    weights=pd.read_parquet(OLD/"cems025_city_zone_area_weights.parquet")
    points=weights[["lat_index","lon_index","latitude","longitude"]].drop_duplicates().sort_values(["lat_index","lon_index"]).reset_index(drop=True)
    points["point_id"]=points.index
    overlap=pd.read_csv(REC/"unit_tile_recovery_coverage.csv")
    candidates=pd.read_csv(REC/"candidate_windows.csv")
    parts,coverage=prepare_weights(overlap,points)
    print(f"Spatial split PASS: {len(parts)}cell-tile parts in {len(coverage)}affected units",flush=True)
    days=climate_day(dates)
    windows={}
    records=[]
    checkpoint_rows=[]
    (OUT/"checkpoints").mkdir(exist_ok=True)
    for tile,component in parts.groupby("tile",sort=True):
        tile_rules=candidates[candidates.tile.eq(tile)&candidates.full_compatible][["start_year_offset","start_month"]]
        illustration=tile=="h12v10"
        rules=[(0,2),(0,3)] if illustration else list(tile_rules.itertuples(index=False,name=None))
        assert rules
        valid_component=component[component.weather_valid].copy()
        ids=np.sort(valid_component.point_id.unique()).astype(int)
        values=np.asarray(cached[:,ids])
        assert np.isfinite(values).all()
        for offset,month in rules:
            offset,month=int(offset),int(month)
            rule=f"o{offset}_m{month:02d}"
            if (offset,month) not in windows: windows[(offset,month)]=window_indices(dates,offset,month)
            bounds=windows[(offset,month)]
            if len(ids):
                thresholds,annual,support=calibrated_weather(values,days,bounds)
            else:
                thresholds=np.empty((2,365,0),dtype=np.float32)
                annual=np.empty((20,0,3),dtype=np.float64)
                support=[0]*365
            path=OUT/"checkpoints"/f"{tile}_{rule}.npz"
            np.savez_compressed(path,point_ids=ids,thresholds=thresholds,annual=annual,
                windows=np.asarray(bounds),support=np.asarray(support),rule=np.asarray([offset,month]))
            checkpoint_rows.append(dict(tile=tile,rule=rule,start_year_offset=offset,start_month=month,
                role="inadmissible_fixed_rule_illustration" if illustration else "surviving_calendar",
                valid_points=len(ids),reference_first=str(dates[bounds[0][0]].date()),
                reference_last=str(dates[bounds[-1][1]-1].date()),file=str(path.relative_to(OUT)),sha256=digest(path)))
            # Every spatial tile part is retained, including zero-weather-area parts.
            for (city_id,zone),unit_part in component.groupby(KEYS):
                land=unit_part[unit_part.weather_valid]
                if len(land):
                    grouped=land.groupby("point_id").area_km2.sum().reindex(ids,fill_value=0).to_numpy()
                    contribution=np.einsum("ypm,p->ym",annual,grouped)/coverage.loc[(city_id,zone),"valid_area_km2"]
                    component_valid_area=float(grouped.sum())
                else:
                    contribution=np.zeros((20,3));component_valid_area=0.
                for i,year in enumerate(YEARS):
                    row=dict(city_id=int(city_id),zone=zone,tile=tile,rule=rule,year=year,
                        component_valid_area_km2=component_valid_area,
                        role="inadmissible_fixed_rule_illustration" if illustration else "surviving_calendar")
                    row.update({name:float(contribution[i,j]) for j,name in enumerate(METRICS)})
                    records.append(row)
            print(f"Weather windows {tile}/{rule}: {len(ids)}valid points, {len(bounds)}seasons",flush=True)
    contributions=pd.DataFrame(records)
    contributions.to_parquet(OUT/"unit_tile_candidate_contributions.parquet",index=False)
    pd.DataFrame(checkpoint_rows).to_csv(OUT/"checkpoint_manifest.csv",index=False)
    sensitivity,envelopes,combination_records=compare_units(contributions,overlap)
    sensitivity.to_csv(OUT/"unit_sensitivity_summary.csv",index=False)
    envelopes.to_csv(OUT/"unit_year_weather_envelopes.csv",index=False)
    pd.DataFrame(combination_records).to_csv(OUT/"unit_combination_catalogue.csv",index=False)
    anomaly_diagnosis(contributions,dates,archive)
    registry=overlap[KEYS].drop_duplicates().sort_values(KEYS).reset_index(drop=True)
    bad=set(map(tuple,overlap.loc[overlap.status.eq("no_compatible_window"),KEYS].to_numpy()))
    ambiguous=set(map(tuple,sensitivity[KEYS].to_numpy()))
    registry["comparison_status"]=["fixed_rule_contradiction" if tuple(row) in bad else
        "ambiguous_compared" if tuple(row) in ambiguous else "unique_calendar_no_comparison_needed" for row in registry[KEYS].to_numpy()]
    assert len(registry)==1048 and len(sensitivity)==280
    registry.to_csv(OUT/"all_unit_registry.csv",index=False)
    metric_summary={}
    for metric in METRICS:
        raw=sensitivity[f"{metric}_maximum_raw_range"]
        z=sensitivity[f"{metric}_maximum_z_range"]
        metric_summary[metric]=dict(units_compared=280,raw_invariant_units=int((raw<=1e-9).sum()),
            z_invariant_units=int((z<=1e-9).sum()),
            max_raw_range_quantiles={str(q):float(raw.quantile(q)) for q in [.5,.9,.95,1.]},
            max_z_range_quantiles={str(q):float(z.quantile(q)) for q in [.5,.9,.95,1.]})
    for name,expected in protected.items(): assert digest(ROOT/name)==expected,name
    summary=dict(status="WINDOW_WEATHER_INPUT_COMPARISON_COMPLETE_NOT_MODEL_ROBUSTNESS",
        all_units_retained=1048,ambiguous_units_compared=280,contradictory_units_not_assigned=2,
        surviving_rules_for_ambiguous_tiles=149,checkpoints=len(checkpoint_rows),
        total_unit_combinations=len(combination_records),maximum_unit_combinations=int(sensitivity.combinations.max()),
        metric_summary=metric_summary,
        no_calendar_selected=True,no_model_executed=True,no_holdout_fire_records_read=True,
        boundary="Exact unit-marginal envelopes, not jointly realized global panels or a robustness verdict for regression")
    dump("summary.json",summary)
    dump("provenance.json",dict(contract_sha256=digest(contract_path),script_sha256=digest(Path(__file__)),
        protected_files=protected,protected_files_unchanged=len(protected),
        outputs={str(path.relative_to(OUT)):digest(path) for path in OUT.rglob("*") if path.is_file() and path.name not in {"provenance.json"}}))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def compare_units(contributions,overlap):
    ambiguous=overlap.loc[overlap.status.eq("multiple_compatible_windows"),KEYS].drop_duplicates()
    work=contributions[contributions.role.eq("surviving_calendar")].merge(ambiguous,on=KEYS,validate="many_to_one")
    summaries,envelopes,catalogue=[],[],[]
    for (city_id,zone),data in work.groupby(KEYS,sort=True):
        choices=[]
        for tile,tile_data in data.groupby("tile",sort=True):
            options=[]
            for rule,rule_data in tile_data.groupby("rule",sort=True):
                assert rule_data.year.sort_values().tolist()==YEARS
                options.append((f"{tile}:{rule}",rule_data.sort_values("year")[METRICS].to_numpy()))
            choices.append(options)
        raw_options=[];z_options=[];fallback_counts=np.zeros(3,dtype=int);constant_counts=np.zeros(3,dtype=int)
        for index,combination in enumerate(itertools.product(*choices)):
            raw=np.sum([item[1] for item in combination],axis=0)
            z,fallback,constant=robust_series(raw)
            raw_options.append(raw);z_options.append(z)
            fallback_counts+=fallback;constant_counts+=constant
            catalogue.append(dict(city_id=int(city_id),zone=zone,combination=index,
                tile_rules=";".join(item[0] for item in combination)))
        raw_options=np.stack(raw_options);z_options=np.stack(z_options)
        assert 2<=len(raw_options)<=24
        low,high=raw_options.min(axis=0),raw_options.max(axis=0)
        zlow,zhigh=z_options.min(axis=0),z_options.max(axis=0)
        row=dict(city_id=int(city_id),zone=zone,combinations=len(raw_options))
        for j,metric in enumerate(METRICS):
            row[f"{metric}_maximum_raw_range"]=float((high-low)[:,j].max())
            row[f"{metric}_maximum_z_range"]=float((zhigh-zlow)[:,j].max())
            row[f"{metric}_mad_fallback_combinations"]=int(fallback_counts[j])
            row[f"{metric}_constant_combinations"]=int(constant_counts[j])
        summaries.append(row)
        for i,year in enumerate(YEARS):
            row=dict(city_id=int(city_id),zone=zone,year=year)
            for j,metric in enumerate(METRICS):
                row.update({f"{metric}_raw_min":float(low[i,j]),f"{metric}_raw_max":float(high[i,j]),
                    f"{metric}_z_min":float(zlow[i,j]),f"{metric}_z_max":float(zhigh[i,j])})
            envelopes.append(row)
    assert len(catalogue)==1332
    return pd.DataFrame(summaries),pd.DataFrame(envelopes),catalogue


def anomaly_diagnosis(contributions,dates,archive):
    monthly=[];checks=[]
    support=pd.read_csv(REC/"tile_year_date_support.csv")
    for year in [2007,2008,2009]:
        frame=pyogrio.read_dataframe(f"/vsizip/{archive.as_posix()}/GFA_v20260408_ignitions_{year}.shp",
            columns=["start_date","start_DOY","MODIS_tile"],where="MODIS_tile = 'h12v10'",read_geometry=False,use_arrow=True)
        assert frame.MODIS_tile.eq("h12v10").all()
        assert len(frame)==int(support[(support.year==year)&support.tile.eq("h12v10")].records.iloc[0])
        actual=pd.to_datetime(frame.start_date,format="%Y-%m-%d",errors="raise")
        mismatch=int((actual.dt.dayofyear!=frame.start_DOY).sum())
        checks.append(dict(file_label=year,records=len(frame),date_doy_mismatches=mismatch))
        for month,count in actual.dt.strftime("%Y-%m").value_counts().sort_index().items():
            monthly.append(dict(file_label=year,calendar_month=month,records=int(count)))
    pd.DataFrame(monthly).to_csv(OUT/"h12v10_source_month_counts.csv",index=False)
    diagnostic=pd.read_csv(REC/"contradictory_tile_year_diagnostics.csv")
    pairs=[]
    for left,right in zip(diagnostic.itertuples(index=False),diagnostic.iloc[1:].itertuples(index=False)):
        def rules(row):
            return [tuple(map(int,part.replace("offset","").replace("month","").split(":"))) for part in row.candidate_rules.split(";")]
        for (lo,lm),(ro,rm) in itertools.product(rules(left),rules(right)):
            gap=(date(right.year+ro,rm,1)-date(left.year+lo+1,lm,1)).days
            pairs.append(dict(left_year=left.year,right_year=right.year,left_offset=lo,left_month=lm,
                right_offset=ro,right_month=rm,gap_days=gap))
    pd.DataFrame(pairs).to_csv(OUT/"h12v10_adjacent_window_gaps.csv",index=False)
    illustration=contributions[contributions.role.eq("inadmissible_fixed_rule_illustration")&contributions.year.isin([2007,2008,2009])].copy()
    assert len(illustration)==12
    illustration.to_csv(OUT/"h12v10_weather_illustration.csv",index=False)
    dump("h12v10_diagnosis.json",dict(status="DIAGNOSED_ENCODING_INCOMPATIBILITY_CAUSE_UNDETERMINED_NO_REPAIR",
        source_date_doy_checks=checks,
        february2009_source_records_in_2007_2009_files=sum(item["records"] for item in monthly if item["calendar_month"]=="2009-02"),
        windows_2008_to_2009_gap_days=[item["gap_days"] for item in pairs if item["left_year"]==2008],
        interpretation="Date/DOY agreement can exclude a simple field-parser mismatch, not establish why encoding differs. No ignition records in a month is not proof of missing observations. February/March weather illustrations are not repaired/admissible full-development calendars."))


if __name__=="__main__":
    main()
