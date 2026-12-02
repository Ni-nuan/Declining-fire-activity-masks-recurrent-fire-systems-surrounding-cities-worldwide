"""Sample-only interface correction; reuse immutable full-input component guards."""
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from calibrate_result4_precision import ROOT,BASE,GRIDS,BUDGET,sha,event_path,point_path
from result4_precision_areal_core import allocate,LEVELS

GUARDS=BASE/'43_result4_areal_allocation/precision_calibration_20261021'
OUT=GUARDS/'areal_operator_addendum'


def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    assert not OUT.exists()
    parent_contract=json.loads((GUARDS/'analysis_contract.json').read_text())
    protected=dict(parent_contract['protected_files'])
    protected.update(json.loads((GUARDS/'delivery_manifest.json').read_text()))
    extras=[GUARDS/'delivery_manifest.json',Path(__file__),Path(__file__).with_name('result4_precision_areal_core.py'),
        Path(__file__).with_name('test_result4_precision_areal.py'),Path(__file__).with_name('verify_result4_precision_calibration_areal.py'),
        ROOT/"inputs/checkpoints/result4_precision_areal_operator_addendum_20261021.md"]
    for p in extras:
        protected[str(p.relative_to(ROOT))]=sha(p)
    for key,value in protected.items():
        assert sha(ROOT/key)==value,key
    OUT.mkdir()
    sample=pd.read_csv(GUARDS/'locked_sample.csv')
    sample.to_csv(OUT/'locked_sample.csv',index=False)
    save('analysis_contract.json',dict(status='AREAL_INTERFACE_CORRECTION_CALIBRATION_NOT_PRODUCTION',
        created_at_utc=datetime.now(timezone.utc).isoformat(),protected_files=protected,
        grids_m=GRIDS,share_budget=BUDGET,original_denominator=True,global_lattice=True,production_adoption=False,
        full_input_guards_reused=str(GUARDS.relative_to(ROOT))))
    frames={l:gpd.read_parquet(BASE/f'42_result4_footprint_scope/candidate_boundaries_{l}_projected.parquet').reset_index(drop=True) for l in LEVELS}
    source=pd.read_parquet(event_path(2003),filters=[('fire_ID','in',sample.fire_ID.tolist())],
        columns=['fire_ID','source_size','projected_wkb','projected_area_m2']).sort_values('fire_ID')
    positions={}
    for row in source.itertuples():
        x0,y0,x1,y1=shapely.from_wkb(row.projected_wkb).bounds
        positions[row.fire_ID]={}
        for level,frame in frames.items():
            b=shapely.bounds(frame.geometry.to_numpy())
            positions[row.fire_ID][level]=np.flatnonzero((b[:,0]<=x1+.15)&(b[:,2]>=x0-.15)&(b[:,1]<=y1+.15)&(b[:,3]>=y0-.15))
    working={g:{} for g in GRIDS}
    selected_rows=[]
    for level,frame in frames.items():
        indices=sorted({int(j) for positions_by_level in positions.values() for j in positions_by_level[level]})
        selected_rows.extend(dict(level=level,source_index=j,admin_id=frame.admin_id.iloc[j]) for j in indices)
        for grid in GRIDS:
            reduced=shapely.set_precision(frame.geometry.to_numpy()[indices],grid)
            working[grid][level]=dict(zip(indices,reduced))
        print(f'{level}: rebuild working views for{len(indices)} sample-candidate boundaries only',flush=True)
    pd.DataFrame(selected_rows).to_csv(OUT/'selected_boundary_rows.csv',index=False)
    cases,allocations,traces,conflicts=[],[],[],[]
    for row in source.itertuples():
        original=shapely.from_wkb(row.projected_wkb)
        x0,y0,x1,y1=original.bounds
        origin=np.rint([(x0+x1)/2,(y0+y1)/2])
        for grid in GRIDS:
            try:
                event=shapely.transform(shapely.set_precision(original,grid),lambda xy:xy-origin)
                original_work=shapely.transform(original,lambda xy:xy-origin)
                layers={}
                for level,indices in positions[row.fire_ID].items():
                    geoms=np.array([working[grid][level][int(j)] for j in indices],dtype=object)
                    moved=shapely.transform(geoms,lambda xy:xy-origin)
                    assert shapely.is_valid(moved).all()
                    layers[level]=[(str(frames[level].admin_id.iloc[j]),str(frames[level].iso3.iloc[j]),g) for j,g in zip(indices,moved)]
                results={}
                for alternate in [False,True]:
                    scheme='overlap_union' if alternate else 'per_polygon'
                    area,geometry,partition,trace=allocate(event,layers,grid,alternate)
                    results[scheme]=(area,geometry,partition)
                    for (level,key),value in area.items():
                        allocations.append(dict(fire_ID=int(row.fire_ID),grid_m=grid,scheme=scheme,level=level,key=key,
                            original_area_m2=row.projected_area_m2,source_size=row.source_size,area_m2=value,
                            share=value/row.projected_area_m2,allocated_km2=row.source_size*value/row.projected_area_m2))
                    for detail in trace:
                        traces.append(dict(fire_ID=int(row.fire_ID),grid_m=grid,scheme=scheme,
                            work_origin_x=float(origin[0]),work_origin_y=float(origin[1]),**detail))
                    if row.fire_ID==30602422:
                        conflicts.append(dict(fire_ID=int(row.fire_ID),grid_m=grid,scheme=scheme,
                            conflict_area_m2=area['ADM0','CROSS_ISO'],wkb=geometry['ADM0','CROSS_ISO'].wkb))
                a,ga,pa=results['per_polygon']; b,gb,pb=results['overlap_union']; keys=a.keys()|b.keys()
                diff=max(abs(a.get(k,0)-b.get(k,0)) for k in keys)
                l1=max(sum(abs(a.get(k,0)-b.get(k,0)) for k in keys if k[0]==level) for level in LEVELS)
                spatial=max(float(shapely.symmetric_difference(ga.get(k,shapely.Polygon()),gb.get(k,shapely.Polygon()),grid_size=grid).area) for k in keys)
                work_res=max(abs(event.area-v) for totals in [pa,pb] for v in totals.values())
                original_res=max(abs(original.area-v) for totals in [pa,pb] for v in totals.values())
                cases.append(dict(fire_ID=int(row.fire_ID),grid_m=grid,status='COMPUTED',original_area_m2=original.area,
                    working_area_m2=event.area,event_area_change_m2=event.area-original.area,
                    event_symmetric_difference_m2=original_work.symmetric_difference(event).area,
                    event_hausdorff_m=float(shapely.hausdorff_distance(original_work,event)),
                    max_formula_area_difference_m2=diff,max_formula_share_difference=diff/original.area,
                    max_formula_l1_share_difference=l1/original.area,max_formula_geometry_difference_m2=spatial,
                    max_formula_geometry_share_difference=spatial/original.area,
                    max_working_conservation_residual_m2=work_res,max_original_conservation_residual_m2=original_res,
                    max_working_conservation_share=work_res/original.area,max_original_conservation_share=original_res/original.area))
            except (AssertionError,shapely.errors.GEOSException) as exc:
                cases.append(dict(fire_ID=int(row.fire_ID),grid_m=grid,status='ERROR',error_type=type(exc).__name__,error=str(exc)))
        pd.DataFrame(cases).to_csv(OUT/'sample_case_results.csv',index=False)
        print(f'41case areal calibration: {row.fire_ID} complete',flush=True)
    c=pd.DataFrame(cases); a=pd.DataFrame(allocations)
    a.to_parquet(OUT/'sample_allocations.parquet',index=False)
    pd.DataFrame(traces,columns=['fire_ID','grid_m','scheme','work_origin_x','work_origin_y','operation','stage','geom_type','area_m2','wkb']).to_parquet(OUT/'lower_dimensional_trace.parquet',index=False)
    pd.DataFrame(conflicts).to_parquet(OUT/'new_case_conflict_geometries.parquet',index=False)
    guard=pd.read_csv(GUARDS/'input_guard_summary.csv')
    comparison=[]
    pivot=a.pivot(index=['fire_ID','scheme','level','key'],columns='grid_m',values='share').fillna(0)
    for coarse in GRIDS:
        for fine in [g for g in GRIDS if g<coarse]:
            common=set(c.loc[c.grid_m.eq(coarse)&c.status.eq('COMPUTED'),'fire_ID'])&set(c.loc[c.grid_m.eq(fine)&c.status.eq('COMPUTED'),'fire_ID'])
            x=pivot[pivot.index.get_level_values('fire_ID').isin(common)]
            d=(x[coarse]-x[fine]).abs()
            comparison.append(dict(coarse_grid_m=coarse,fine_grid_m=fine,common_events=len(common),
                max_category_share_change=float(d.max()),max_l1_share_change=float(d.groupby(level=['fire_ID','scheme','level']).sum().max())))
    pd.DataFrame(comparison).to_csv(OUT/'grid_convergence.csv',index=False)
    summary=[]
    for grid in GRIDS:
        sub=c[c.grid_m.eq(grid)]; ok=sub[sub.status.eq('COMPUTED')]; g=guard[guard.grid_m.eq(grid)]
        numeric=max(float(ok[col].max()) for col in ['max_formula_share_difference','max_formula_l1_share_difference','max_formula_geometry_share_difference','max_working_conservation_share','max_original_conservation_share'])
        event_guards=g[g.kind.eq('event')]
        eligible=len(sub)==41 and sub.status.eq('COMPUTED').all() and g.collapsed_positive_components.sum()==0 and g.invalid_working.sum()==0 and numeric<=BUDGET and event_guards.max_relative_area_change.max()<=BUDGET
        summary.append(dict(grid_m=grid,sample_computed=len(ok),collapsed_components=int(g.collapsed_positive_components.sum()),
            changed_component_count_inputs=int(g.component_count_changed.sum()),event_count=int(event_guards.inputs.sum()),
            max_sample_numeric_share=numeric,max_formula_share=float(ok.max_formula_share_difference.max()),
            max_formula_l1_share=float(ok.max_formula_l1_share_difference.max()),
            max_original_conservation_share=float(ok.max_original_conservation_share.max()),
            max_event_input_area_change_share=float(event_guards.max_relative_area_change.max()),eligible=bool(eligible)))
    eligible=[s['grid_m'] for s in summary if s['eligible']]
    choices=[g for g in eligible if any(f<g for f in eligible) and all(r['max_category_share_change']<=BUDGET and r['max_l1_share_change']<=BUDGET
        for r in comparison if r['coarse_grid_m']==g and r['fine_grid_m'] in eligible)]
    proposal=max(choices) if choices else None
    links=pd.read_parquet(point_path(2003),columns=['city_id','fire_ID']).drop_duplicates()
    core=pd.read_csv(BASE/'39_result4_source_pilot/core_comparison_eligibility.csv')
    total=pd.read_csv(BASE/'41_result4_recent_administrative/full_2003_2024_core_sources.csv')[['city_id','level','total_km2']]
    joined=a.merge(links,on='fire_ID',validate='many_to_many').merge(core[['city_id','level','admin_id','core_comparison_defined']],on=['city_id','level'],validate='many_to_one')
    outside=~joined.key.isin(['UNCOVERED','MULTIPLE','CROSS_ISO'])&joined.key.ne(joined.admin_id)
    joined['outside_km2']=np.where(joined.core_comparison_defined,np.where(outside,joined.allocated_km2,0.),np.nan)
    city=joined.groupby(['city_id','level','grid_m','scheme','core_comparison_defined']).outside_km2.sum(min_count=1).reset_index().merge(total,on=['city_id','level'],validate='many_to_one')
    city['sample_outside_contribution_to_full_total']=city.outside_km2/city.total_km2
    city.to_csv(OUT/'sample_city_contributions.csv',index=False)
    for key,value in protected.items():
        assert sha(ROOT/key)==value,key
    save('summary.json',dict(status='CALIBRATION_COMPLETE_AUTHOR_PARAMETER_REVIEW_PENDING',grids=summary,share_budget=BUDGET,
        proposed_grid_m=proposal,total_frozen_events=563899,candidate_boundaries=4610,
        lower_dimensional_trace_rows=len(traces),protected_files_verified=len(protected),
        full_input_guards_recomputed=False,full_production_restarted=False))
    save('delivery_manifest.json',{str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob('*') if p.is_file()})
    print((OUT/'summary.json').read_text(),flush=True)


if __name__=='__main__':
    main()
