"""Author-authorized 41-case calibration and all-input component protection."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from result4_precision_calibration_core import allocate,LEVELS

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/rebuild_v20260408'
OUT=BASE/'43_result4_areal_allocation/precision_calibration_20261021'
PRIOR=BASE/'43_result4_areal_allocation/isolated_numeric_trial/spatial_indexed_audit'
SPEC=ROOT/"inputs/checkpoints/result4_precision_calibration_contract_20261021.md"
GRIDS=[1e-6,1e-5,1e-4,1e-3]
BUDGET=1e-5


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8388608),b''):
            h.update(chunk)
    return h.hexdigest()


def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def guard(geometries,ids,grid,kind,year):
    original_area=shapely.area(geometries)
    assert shapely.is_valid(geometries).all() and (original_area>0).all()
    reduced=shapely.set_precision(geometries,grid)
    parts,owner=shapely.get_parts(geometries,return_index=True)
    part_area=shapely.area(parts)
    counts=shapely.get_num_geometries(geometries)
    single=counts[owner]==1
    reduced_parts=np.empty(len(parts),dtype=object)
    reduced_parts[single]=reduced[owner[single]]
    reduced_parts[~single]=shapely.set_precision(parts[~single],grid)
    after=shapely.area(reduced_parts)
    collapsed=(part_area>0)&(after<=0)
    lost=np.bincount(owner,weights=collapsed.astype(int),minlength=len(geometries)).astype(int)
    reduced_area=shapely.area(reduced)
    details=[dict(kind=kind,year=year,grid_m=grid,input_key=str(ids[owner[i]]),component_index=int(i),
                  original_component_area_m2=float(part_area[i])) for i in np.flatnonzero(collapsed)]
    table=pd.DataFrame(dict(input_key=np.asarray(ids).astype(str),original_area_m2=original_area,
        grid_m=grid,working_area_m2=reduced_area,area_change_m2=reduced_area-original_area,
        original_component_count=counts,working_component_count=shapely.get_num_geometries(reduced),
        collapsed_positive_components=lost,working_valid=shapely.is_valid(reduced)))
    table['kind'],table['year']=kind,year
    record=dict(kind=kind,year=year,grid_m=grid,status='COMPUTED',inputs=len(geometries),
        positive_components=int((part_area>0).sum()),collapsed_positive_components=int(collapsed.sum()),
        component_count_changed=int((table.original_component_count!=table.working_component_count).sum()),
        invalid_working=int((~table.working_valid).sum()),max_abs_area_change_m2=float(abs(reduced_area-original_area).max()),
        max_relative_area_change=float((abs(reduced_area-original_area)/original_area).max()),
        max_scaled_coordinate=float(abs(shapely.get_coordinates(geometries)).max()/grid))
    return reduced,record,table,details


def event_path(year):
    stage='24_result3_event_geometry_library' if year<=2022 else '27_result3_recent_geometry'
    return BASE/f'{stage}/years/event_geometries_{year}.parquet'


def point_path(year):
    stage='40_result4_development_sources' if year<=2022 else '41_result4_recent_administrative'
    return BASE/f'{stage}/years/points_{year}.parquet'


def main():
    assert not OUT.exists(),'Preserve calibration history'
    protected=dict(json.loads((BASE/'43_result4_areal_allocation/run_v5_event_centred_boolean/analysis_contract.json').read_text())['protected_files'])
    extras=[SPEC,Path(__file__),Path(__file__).with_name('result4_precision_calibration_core.py'),
        Path(__file__).with_name('test_result4_precision_calibration.py'),Path(__file__).with_name('verify_result4_precision_calibration.py')]
    for p in extras:
        key=str(p.relative_to(ROOT))
        assert key not in protected or protected[key]==sha(p),key
        protected[key]=sha(p)
    for key,expected in protected.items():
        assert sha(ROOT/key)==expected,key
    selected=pd.read_csv(PRIOR/'locked_sample.csv')
    ids=sorted(set(selected.fire_ID)|{30602422})
    assert len(ids)==41
    locked=pd.DataFrame(dict(fire_ID=ids,year=2003))
    locked['selection_reason']=locked.fire_ID.map(lambda x:'new_spatial_crosscheck_failure' if x==30602422 else 'unchanged_previous40')
    OUT.mkdir(); (OUT/'input_guards').mkdir()
    locked.to_csv(OUT/'locked_sample.csv',index=False)
    save('analysis_contract.json',dict(status='AUTHORIZED_CALIBRATION_NOT_PRODUCTION',created_at_utc=datetime.now(timezone.utc).isoformat(),
        protected_files=protected,sample_sha256=sha(OUT/'locked_sample.csv'),grids_m=GRIDS,
        share_budget=BUDGET,budget_is_project_proposal_not_literature_standard=True,global_lattice=True,
        original_denominator=True,production_adoption=False,shapely=shapely.__version__,geos=shapely.geos_version_string))
    frames={l:gpd.read_parquet(BASE/f'42_result4_footprint_scope/candidate_boundaries_{l}_projected.parquet').reset_index(drop=True) for l in LEVELS}
    guards,collapsed=[],[]
    work_bounds={g:{} for g in GRIDS}
    for level,frame in frames.items():
        for grid in GRIDS:
            reduced,record,table,details=guard(frame.geometry.to_numpy(),frame.admin_id.to_numpy(),grid,level,0)
            guards.append(record); collapsed.extend(details)
            work_bounds[grid][level]=reduced
            table.to_parquet(OUT/f'input_guards/{level}_{grid:g}.parquet',index=False)
    pd.DataFrame(guards).to_csv(OUT/'input_guard_summary.csv',index=False)
    print('All4610candidate boundaries quantified at four grids',flush=True)
    source=pd.read_parquet(event_path(2003),filters=[('fire_ID','in',ids)],
        columns=['fire_ID','source_size','projected_wkb','projected_area_m2']).sort_values('fire_ID')
    records,allocations,geometry_rows=[],[],[]
    for row in source.itertuples():
        original=shapely.from_wkb(row.projected_wkb)
        x0,y0,x1,y1=original.bounds
        origin=np.rint([(x0+x1)/2,(y0+y1)/2])
        positions={}
        for level,frame in frames.items():
            b=shapely.bounds(frame.geometry.to_numpy())
            positions[level]=np.flatnonzero((b[:,0]<=x1+.15)&(b[:,2]>=x0-.15)&(b[:,1]<=y1+.15)&(b[:,3]>=y0-.15))
        for grid in GRIDS:
            try:
                snapped=shapely.set_precision(original,grid)
                event=shapely.transform(snapped,lambda xy:xy-origin)
                original_work=shapely.transform(original,lambda xy:xy-origin)
                assert event.is_valid and event.area>0
                layers={}
                for level,idx in positions.items():
                    geoms=shapely.transform(work_bounds[grid][level][idx],lambda xy:xy-origin)
                    assert shapely.is_valid(geoms).all()
                    layers[level]=[(str(frames[level].admin_id.iloc[j]),str(frames[level].iso3.iloc[j]),g) for j,g in zip(idx,geoms)]
                results={}
                for alternate in [False,True]:
                    scheme='overlap_union' if alternate else 'per_polygon'
                    area,geometries,partitions=allocate(event,layers,grid,alternate)
                    results[scheme]=(area,geometries,partitions)
                    for (level,key),value in area.items():
                        allocations.append(dict(fire_ID=int(row.fire_ID),grid_m=grid,scheme=scheme,level=level,key=key,
                            original_area_m2=row.projected_area_m2,source_size=row.source_size,
                            area_m2=value,share=value/row.projected_area_m2,
                            allocated_km2=row.source_size*value/row.projected_area_m2))
                a,ga,pa=results['per_polygon']; b,gb,pb=results['overlap_union']
                keys=a.keys()|b.keys()
                diff=max(abs(a.get(k,0)-b.get(k,0)) for k in keys)
                l1=max(sum(abs(a.get(k,0)-b.get(k,0)) for k in keys if k[0]==level) for level in LEVELS)
                spatial=max(float(shapely.symmetric_difference(ga.get(k,shapely.Polygon()),gb.get(k,shapely.Polygon()),grid_size=grid).area) for k in keys)
                work_res=max(abs(event.area-v) for totals in [pa,pb] for v in totals.values())
                original_res=max(abs(original.area-v) for totals in [pa,pb] for v in totals.values())
                records.append(dict(fire_ID=int(row.fire_ID),grid_m=grid,status='COMPUTED',original_area_m2=original.area,
                    working_area_m2=event.area,event_area_change_m2=event.area-original.area,
                    event_symmetric_difference_m2=original_work.symmetric_difference(event).area,
                    event_hausdorff_m=float(shapely.hausdorff_distance(original_work,event)),
                    max_formula_area_difference_m2=diff,max_formula_share_difference=diff/original.area,
                    max_formula_l1_share_difference=l1/original.area,
                    max_formula_geometry_difference_m2=spatial,max_formula_geometry_share_difference=spatial/original.area,
                    max_working_conservation_residual_m2=work_res,max_original_conservation_residual_m2=original_res,
                    max_working_conservation_share=work_res/original.area,max_original_conservation_share=original_res/original.area))
                if row.fire_ID==30602422:
                    for scheme,(area,geometries,parts) in results.items():
                        geometry_rows.append(dict(fire_ID=int(row.fire_ID),grid_m=grid,scheme=scheme,role='cross_ISO',wkb=geometries['ADM0','CROSS_ISO'].wkb))
            except (AssertionError,shapely.errors.GEOSException) as exc:
                records.append(dict(fire_ID=int(row.fire_ID),grid_m=grid,status='ERROR',error_type=type(exc).__name__,error=str(exc)))
            pd.DataFrame(records).to_csv(OUT/'sample_case_results.csv',index=False)
            pd.DataFrame(allocations).to_parquet(OUT/'sample_allocations.parquet',index=False)
        print(f'41case calibration: {row.fire_ID} complete',flush=True)
    pd.DataFrame(geometry_rows).to_parquet(OUT/'new_case_conflict_geometries.parquet',index=False)
    for year in range(2003,2025):
        links=pd.read_parquet(point_path(year),columns=['fire_ID'])
        events=pd.read_parquet(event_path(year),filters=[('fire_ID','in',links.fire_ID.unique().tolist())],
            columns=['fire_ID','projected_wkb','projected_area_m2'])
        assert events.fire_ID.is_unique and set(events.fire_ID)==set(links.fire_ID)
        geoms=shapely.from_wkb(events.projected_wkb.to_numpy())
        np.testing.assert_array_equal(shapely.area(geoms),events.projected_area_m2)
        for grid in GRIDS:
            reduced,record,table,details=guard(geoms,events.fire_ID.to_numpy(),grid,'event',year)
            guards.append(record); collapsed.extend(details)
            table.to_parquet(OUT/f'input_guards/events_{year}_{grid:g}.parquet',index=False)
        pd.DataFrame(guards).to_csv(OUT/'input_guard_summary.csv',index=False)
        print(f'{year}: all{len(events)} frozen event components checked across four grids',flush=True)
    pd.DataFrame(collapsed,columns=['kind','year','grid_m','input_key','component_index','original_component_area_m2']).to_csv(OUT/'collapsed_components.csv',index=False)
    a=pd.DataFrame(allocations)
    cases=pd.DataFrame(records)
    guard_table=pd.DataFrame(guards)
    summary=[]
    comparison=[]
    for coarse in GRIDS:
        for fine in [g for g in GRIDS if g<coarse]:
            x=a.pivot_table(index=['fire_ID','scheme','level','key'],columns='grid_m',values='share',aggfunc='sum').fillna(0)
            common=set(cases.loc[cases.grid_m.eq(coarse)&cases.status.eq('COMPUTED'),'fire_ID'])&set(cases.loc[cases.grid_m.eq(fine)&cases.status.eq('COMPUTED'),'fire_ID'])
            x=x[x.index.get_level_values('fire_ID').isin(common)]
            delta=(x[coarse]-x[fine]).abs()
            comparison.append(dict(coarse_grid_m=coarse,fine_grid_m=fine,common_events=len(common),max_category_share_change=float(delta.max()),
                max_l1_share_change=float(delta.groupby(level=['fire_ID','scheme','level']).sum().max())))
    pd.DataFrame(comparison).to_csv(OUT/'grid_convergence.csv',index=False)
    for grid in GRIDS:
        g=guard_table[guard_table.grid_m.eq(grid)]
        c=cases[cases.grid_m.eq(grid)]
        ok=c[c.status.eq('COMPUTED')]
        numeric=max(float(ok[col].max()) for col in ['max_formula_share_difference','max_formula_l1_share_difference','max_formula_geometry_share_difference','max_working_conservation_share','max_original_conservation_share'])
        event_guards=g[g.kind.eq('event')]
        assert event_guards.inputs.sum()==563899
        eligible=len(c)==41 and c.status.eq('COMPUTED').all() and g.collapsed_positive_components.sum()==0 and g.invalid_working.sum()==0 and numeric<=BUDGET and event_guards.max_relative_area_change.max()<=BUDGET
        summary.append(dict(grid_m=grid,sample_cases=len(c),sample_computed=len(ok),collapsed_components=int(g.collapsed_positive_components.sum()),
            changed_component_count_inputs=int(g.component_count_changed.sum()),event_count=int(event_guards.inputs.sum()),
            max_sample_numeric_share=numeric,max_formula_share=float(ok.max_formula_share_difference.max()),
            max_original_conservation_share=float(ok.max_original_conservation_share.max()),
            max_event_input_area_change_share=float(event_guards.max_relative_area_change.max()),eligible=bool(eligible)))
    eligible=[r['grid_m'] for r in summary if r['eligible']]
    candidates=[g for g in eligible if any(f<g for f in eligible) and all(
        r['max_category_share_change']<=BUDGET and r['max_l1_share_change']<=BUDGET for r in comparison if r['coarse_grid_m']==g and r['fine_grid_m'] in eligible)]
    recommendation=max(candidates) if candidates else None
    # Sample contribution to the frozen full-city denominator, not a full-period error bound.
    links=pd.read_parquet(point_path(2003),columns=['city_id','fire_ID']).drop_duplicates()
    core=pd.read_csv(BASE/'39_result4_source_pilot/core_comparison_eligibility.csv')
    totals=pd.read_csv(BASE/'41_result4_recent_administrative/full_2003_2024_core_sources.csv')[['city_id','level','total_km2']]
    joined=a.merge(links,on='fire_ID',validate='many_to_many').merge(core[['city_id','level','admin_id','core_comparison_defined']],on=['city_id','level'],validate='many_to_one')
    unresolved=joined.key.isin(['UNCOVERED','MULTIPLE','CROSS_ISO'])
    joined['outside_km2']=np.where(~unresolved&joined.key.ne(joined.admin_id)&joined.core_comparison_defined,joined.allocated_km2,0.)
    city=joined.groupby(['city_id','level','grid_m','scheme']).outside_km2.sum().reset_index().merge(totals,on=['city_id','level'],validate='many_to_one')
    city['sample_outside_contribution_to_full_total']=city.outside_km2/city.total_km2
    city.to_csv(OUT/'sample_city_contributions.csv',index=False)
    for key,expected in protected.items():
        assert sha(ROOT/key)==expected,key
    save('summary.json',dict(status='CALIBRATION_COMPLETE_AUTHOR_PARAMETER_REVIEW_PENDING',grids=summary,share_budget=BUDGET,
        proposed_grid_m=recommendation,total_frozen_events=563899,candidate_boundaries=4610,
        protected_files_verified=len(protected),full_production_restarted=False))
    save('delivery_manifest.json',{str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob('*') if p.is_file()})
    print((OUT/'summary.json').read_text(),flush=True)


if __name__=='__main__':
    main()
