from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
from scipy.stats import spearmanr
from shapely.geometry import box
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
LINKS = ROOT / "outputs" / "recurrent_outer_climate_panel_pop1m" / "recurrent_outer_fire_event_links.csv.gz"
PERIMETERS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_perimeters"
PANEL = ROOT / "outputs" / "full_sample_reference_redesign_pop1m" / "full_sample_annual_panel_active_fire_median.csv.gz"
RECURRENCE = ROOT / "outputs" / "outer_arle_dynamics_pop1m" / "outer_arle_city_zone_recurrence.csv"
CITY = PKG / "05_source_data" / "FigS25_full_sample_outer_spatial_recurrence" / "local_moran_city_results.csv"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
OUT = ROOT / "outputs" / "spatiotemporal_recurrence_validation_pop1m"
SOURCE = PKG / "05_source_data" / "FigS31_spatiotemporal_recurrence_validation"
FIG = PKG / "03_figures"
REPORT = PKG / "01_manuscript_text" / "124_spatiotemporal_recurrence_validation_results_v1.md"
CAPTION = PKG / "04_captions" / "FigS31_spatiotemporal_recurrence_validation_caption.md"
STEM = "FigS31_spatiotemporal_recurrence_validation"
BASE_M = 2500
SCALES = [2500, 5000, 10000]
N_PERM = 999
SEED = 20260713


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True); SOURCE.mkdir(parents=True, exist_ok=True); CAPTION.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["png","pdf","svg","tiff"]: (FIG/ext).mkdir(parents=True, exist_ok=True)


def load_links() -> pd.DataFrame:
    use=["year","fire_ID","size","city_id","city_name","country","region","zone","pathway","event_repi_weight","event_arle_allocation"]
    d=pd.read_csv(LINKS,usecols=use)
    if d[["city_id","zone"]].drop_duplicates().shape[0] != 312: raise ValueError("Expected 312 recurrent city-zones")
    return d


def fire_grid_footprints(links: pd.DataFrame) -> pd.DataFrame:
    cache=OUT/"gfa_perimeter_base_2p5km_grid_footprints.parquet"
    if cache.exists(): return pd.read_parquet(cache)
    frames=[]
    for year,q in links.groupby("year",sort=True):
        ids=set(q.fire_ID.unique())
        g=pyogrio.read_dataframe(PERIMETERS/f"GFA_v20240409_perimeters_{year}.shp",columns=["fire_ID"])
        g=g[g.fire_ID.isin(ids)][["fire_ID","geometry"]].copy().to_crs("ESRI:54009")
        rows=[]
        for fire_id,geom in zip(g.fire_ID,g.geometry):
            if geom is None or geom.is_empty: continue
            if not geom.is_valid: geom=geom.buffer(0)
            area=geom.area
            if area <= 0: continue
            minx,miny,maxx,maxy=geom.bounds
            gx0=int(np.floor(minx/BASE_M));gx1=int(np.floor(maxx/BASE_M));gy0=int(np.floor(miny/BASE_M));gy1=int(np.floor(maxy/BASE_M))
            local=[]
            for gx in range(gx0,gx1+1):
                for gy in range(gy0,gy1+1):
                    inter=geom.intersection(box(gx*BASE_M,gy*BASE_M,(gx+1)*BASE_M,(gy+1)*BASE_M)).area
                    if inter>0: local.append((gx,gy,inter))
            total=sum(x[2] for x in local)
            for gx,gy,inter in local: rows.append((year,int(fire_id),gx,gy,inter/total))
        frames.append(pd.DataFrame(rows,columns=["year","fire_ID","gx_2500","gy_2500","footprint_fraction"]))
        print(f"{year}: {len(g):,} fire perimeters -> {len(rows):,} base-grid intersections",flush=True)
    out=pd.concat(frames,ignore_index=True);out.to_parquet(cache,index=False);return out


def cell_year_panel(links: pd.DataFrame, footprint: pd.DataFrame) -> pd.DataFrame:
    cache=OUT/"recurrent_zone_cell_year_multiscale.parquet"
    if cache.exists(): return pd.read_parquet(cache)
    d=links.merge(footprint,on=["year","fire_ID"],how="inner",validate="many_to_many")
    d["cell_fire_size"]=d["size"]*d.footprint_fraction;d["cell_repi"]=d.event_repi_weight*d.footprint_fraction;d["cell_arle"]=d.event_arle_allocation*d.footprint_fraction
    frames=[]
    keys=["year","city_id","city_name","country","region","zone","pathway"]
    for scale in SCALES:
        factor=scale//BASE_M;d["gx"]=(d.gx_2500//factor).astype(int);d["gy"]=(d.gy_2500//factor).astype(int)
        q=d.groupby(keys+["gx","gy"],as_index=False).agg(fire_size=("cell_fire_size","sum"),repi=("cell_repi","sum"),arle=("cell_arle","sum"),n_fires=("fire_ID","nunique"))
        q["scale_m"]=scale;frames.append(q)
    out=pd.concat(frames,ignore_index=True);out.to_parquet(cache,index=False);return out


def longest_run(years: np.ndarray) -> int:
    if not len(years): return 0
    years=np.sort(np.unique(years));best=run=1
    for a,b in zip(years[:-1],years[1:]):
        run=run+1 if b==a+1 else 1;best=max(best,run)
    return int(best)


def unit_metrics(cells: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    keys=["city_id","city_name","country","region","zone","pathway","scale_m"]
    for key,g in cells.groupby(keys,sort=False):
        cell=g.groupby(["gx","gy"],as_index=False).agg(n_fire_years=("year","nunique"),n_arle_years=("arle",lambda z:int((z>0).sum())),cum_repi=("repi","sum"),cum_arle=("arle","sum"))
        active_early=set(map(tuple,g[g.year<=2012][["gx","gy"]].drop_duplicates().to_numpy()));active_late=set(map(tuple,g[g.year>=2013][["gx","gy"]].drop_duplicates().to_numpy()))
        jacc=len(active_early&active_late)/len(active_early|active_late) if active_early|active_late else np.nan
        total_repi=cell.cum_repi.sum();total_arle=cell.cum_arle.sum();weights=cell.cum_arle.to_numpy()
        p=weights[weights>0]/weights[weights>0].sum() if (weights>0).any() else np.array([])
        entropy=-(p*np.log(p)).sum()/np.log(len(p)) if len(p)>1 else 0.0
        runs=[]
        for _,cg in g[g.arle>0].groupby(["gx","gy"]): runs.append((longest_run(cg.year.to_numpy()),cg.arle.sum()))
        weighted_run=np.average([x[0] for x in runs],weights=[x[1] for x in runs]) if runs else 0
        annual=g.groupby("year",as_index=False).agg(arle=("arle","sum"),repi=("repi","sum"))
        max_year_share=annual.arle.max()/annual.arle.sum() if annual.arle.sum()>0 else np.nan
        cent=[];scale=int(key[-1])
        for year,yg in g[g.arle>0].groupby("year"):
            w=yg.arle.to_numpy();cent.append((year,np.average((yg.gx+.5)*scale,weights=w),np.average((yg.gy+.5)*scale,weights=w)))
        shifts=[]
        for a,b in zip(cent[:-1],cent[1:]): shifts.append(np.hypot(b[1]-a[1],b[2]-a[2])/1000)
        row=dict(zip(keys,key));row.update(n_cells=len(cell),n_repeated_fire_cells=int((cell.n_fire_years>=2).sum()),n_repeated_arle_cells=int((cell.n_arle_years>=2).sum()),
            repeated_fire_repi_share=cell.loc[cell.n_fire_years>=2,"cum_repi"].sum()/total_repi if total_repi else np.nan,
            repeated_arle_share=cell.loc[cell.n_arle_years>=2,"cum_arle"].sum()/total_arle if total_arle else np.nan,
            early_late_cell_jaccard=jacc,normalized_arle_entropy=entropy,arle_weighted_longest_cell_run=weighted_run,
            max_year_arle_share=max_year_share,median_centroid_shift_km=np.median(shifts) if shifts else np.nan,cumulative_arle=total_arle)
        rows.append(row)
    return pd.DataFrame(rows)


def spatial_null(cells: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    cache=OUT/"within_zone_spatial_null_5km.csv"
    if cache.exists():
        cached=pd.read_csv(cache)
        if "permutation_p_lower" in cached.columns: return cached
    rng=np.random.default_rng(SEED);rows=[];g5=cells[cells.scale_m==5000]
    observed=metrics[metrics.scale_m==5000].set_index(["city_id","zone"])
    for key,g in g5.groupby(["city_id","zone"],sort=False):
        piv=g.pivot_table(index="year",columns=["gx","gy"],values="arle",aggfunc="sum",fill_value=0).reindex(range(2002,2024),fill_value=0)
        arr=piv.to_numpy();total=arr.sum()
        if total<=0 or arr.shape[1]<2: continue
        obs=float(observed.loc[key,"repeated_arle_share"]);null=np.empty(N_PERM)
        for r in range(N_PERM):
            sim=np.zeros_like(arr)
            for i,row in enumerate(arr): sim[i]=row[rng.permutation(arr.shape[1])]
            years=(sim>0).sum(axis=0);cum=sim.sum(axis=0);null[r]=cum[years>=2].sum()/total
        rows.append({"city_id":key[0],"zone":key[1],"observed_repeated_arle_share":obs,"null_mean":null.mean(),"null_q025":np.quantile(null,.025),"null_q975":np.quantile(null,.975),"permutation_p_upper":(1+(null>=obs).sum())/(N_PERM+1),"permutation_p_lower":(1+(null<=obs).sum())/(N_PERM+1)})
    out=pd.DataFrame(rows);out.to_csv(cache,index=False);return out


def zone_matched_null(panel: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    d=panel[panel.zone.isin(["periurban_4p8_25km","extended_25_50km"])].copy().reset_index(drop=True)
    unit=d[["city_id","zone"]].drop_duplicates().sort_values(["city_id","zone"]).reset_index(drop=True);unit["uid"]=np.arange(len(unit));d=d.merge(unit,on=["city_id","zone"])
    observed=d.groupby("uid").agg(years=("above_reference","sum"),cum_arle=("arle","sum"));obs_n=int((observed.years>=11).sum());obs_share=observed.loc[observed.years>=11,"cum_arle"].sum()/observed.cum_arle.sum()
    groups=[g.index.to_numpy() for _,g in d.groupby(["year","region","pathway","zone"],sort=False)];rng=np.random.default_rng(SEED+1);rows=[]
    arle=d.arle.to_numpy();uid=d.uid.to_numpy();n=len(unit)
    for r in range(N_PERM):
        sim=arle.copy()
        for idx in groups: sim[idx]=sim[idx][rng.permutation(len(idx))]
        years=np.bincount(uid,weights=sim>0,minlength=n);cum=np.bincount(uid,weights=sim,minlength=n);flag=years>=11
        rows.append({"permutation":r,"recurrent_units":int(flag.sum()),"recurrent_arle_share":cum[flag].sum()/cum.sum()})
    null=pd.DataFrame(rows);summary=pd.DataFrame([{"observed_recurrent_units":obs_n,"observed_recurrent_arle_share":obs_share,
        "null_units_mean":null.recurrent_units.mean(),"null_units_q975":null.recurrent_units.quantile(.975),"p_units_upper":(1+(null.recurrent_units>=obs_n).sum())/(N_PERM+1),
        "null_share_mean":null.recurrent_arle_share.mean(),"null_share_q975":null.recurrent_arle_share.quantile(.975),"p_share_upper":(1+(null.recurrent_arle_share>=obs_share).sum())/(N_PERM+1)}])
    return null,summary


def temporal_validation(panel: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    d=panel[panel.zone.isin(["periurban_4p8_25km","extended_25_50km"])].copy()
    early=d[d.year<=2012].groupby(["city_id","city_name","country","region","zone","pathway"],as_index=False).agg(early_years=("above_reference","sum"),early_arle=("arle","sum"))
    late=d[d.year>=2013].groupby(["city_id","zone"],as_index=False).agg(late_years=("above_reference","sum"),late_arle=("arle","sum"))
    q=early.merge(late,on=["city_id","zone"]);q["early_recurrent"]=q.early_years>=6;q["late_recurrent"]=q.late_years>=6
    auc=roc_auc_score(q.late_recurrent,q.early_years);rho=spearmanr(q.early_years,q.late_years).statistic
    rate1=q.loc[q.early_recurrent,"late_years"].sum()/(q.early_recurrent.sum()*11);rate0=q.loc[~q.early_recurrent,"late_years"].sum()/((~q.early_recurrent).sum()*11);rr=rate1/rate0
    base_features=["region","pathway","zone"];pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),base_features)],remainder="drop")
    full_pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),base_features),("num",StandardScaler(),["early_years"])])
    cv=StratifiedKFold(10,shuffle=True,random_state=SEED);y=q.late_recurrent.astype(int)
    base=make_pipeline(pre,LogisticRegression(max_iter=2000));full=make_pipeline(full_pre,LogisticRegression(max_iter=2000))
    pb=cross_val_predict(base,q,y,cv=cv,method="predict_proba")[:,1];pf=cross_val_predict(full,q,y,cv=cv,method="predict_proba")[:,1]
    summary=pd.DataFrame([{"n_units":len(q),"early_late_spearman":rho,"auc_early_years":auc,"late_occurrence_rate_early_recurrent":rate1,
        "late_occurrence_rate_other":rate0,"late_occurrence_risk_ratio":rr,"late_arle_share_early_recurrent":q.loc[q.early_recurrent,"late_arle"].sum()/q.late_arle.sum(),
        "cv_auc_context_only":roc_auc_score(y,pb),"cv_auc_context_plus_early_recurrence":roc_auc_score(y,pf),"cv_auc_increment":roc_auc_score(y,pf)-roc_auc_score(y,pb)}])
    return q,summary


def plot(metrics: pd.DataFrame, spatial: pd.DataFrame, null: pd.DataFrame, null_summary: pd.DataFrame, validation: pd.DataFrame, val_summary: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],"font.size":7,"axes.titlesize":7.8,"axes.labelsize":7,"svg.fonttype":"none","pdf.fonttype":42,"savefig.transparent":True,"savefig.facecolor":"none"})
    fig,axes=plt.subplots(2,2,figsize=(7.4,5.9));a,b,c,d=axes.ravel();s=null_summary.iloc[0]
    a.hist(null.recurrent_units,bins=25,color="#C7D2DB",edgecolor="white");a.axvline(s.observed_recurrent_units,color="#D48670",lw=1.8,label=f"Observed: {int(s.observed_recurrent_units)}");a.set_xlabel("Recurrent outer city-zones under matched null");a.set_ylabel("Permutations");a.legend(frameon=False)
    b.hexbin(validation.early_years,validation.late_years,gridsize=12,cmap="Blues",mincnt=1);b.plot([0,11],[0,11],color="#9BA3AA",ls=":",lw=.8);b.set_xlabel("Years above reference, 2002-2012");b.set_ylabel("Years above reference, 2013-2023")
    c.hist((spatial.observed_repeated_arle_share-spatial.null_mean)*100,bins=28,color="#78AAA0",edgecolor="white");c.axvline(0,color="#D48670",lw=1.2);c.set_xlabel("Observed minus randomized repeated-cell ARLE share (percentage points)");c.set_ylabel("City-zones")
    city=pd.read_csv(CITY)[["city_id","lon","lat"]];m=metrics[metrics.scale_m==5000].groupby("city_id",as_index=False).apply(lambda x:pd.Series({"jacc":np.average(x.early_late_cell_jaccard,weights=x.cumulative_arle)}),include_groups=False).reset_index(drop=True).merge(city,on="city_id")
    land=gpd.read_file(LAND).to_crs(4326);land.plot(ax=d,color="#F5F5EF",edgecolor="#D4D2C8",lw=.22);sc=d.scatter(m.lon,m.lat,c=m.jacc,cmap="YlGnBu",vmin=0,vmax=1,s=18,edgecolor="white",lw=.3);d.set_xlim(-180,180);d.set_ylim(-56,82);d.set_xticks([-120,-60,0,60,120]);d.set_yticks([-40,0,40,80]);d.set_xlabel("Longitude");d.set_ylabel("Latitude");cb=fig.colorbar(sc,ax=d,orientation="horizontal",fraction=.05,pad=.20);cb.set_label("Early-late 5 km fire-footprint Jaccard")
    titles=["Observed regional recurrence exceeds matched expectation","Early recurrence predicts later recurrence","Fine-scale pressure is less fixed than random mixing","Source-location retention is spatially heterogeneous"]
    for ax,title,label in zip(axes.ravel(),titles,"abcd"):
        ax.set_title(title,loc="left",fontweight="bold");ax.grid(axis="y",color="#EDF0F2",lw=.4);ax.set_axisbelow(True)
        for sp in ax.spines.values():sp.set_visible(True);sp.set_linewidth(.52);sp.set_color("#4B5563")
        ax.text(-.09,1.08,label,transform=ax.transAxes,fontweight="bold",fontsize=8.5)
    fig.suptitle("Regional recurrence is stable while fine-scale fire footprints form shifting mosaics",fontsize=9.2,fontweight="bold",y=.988);fig.subplots_adjust(left=.11,right=.98,top=.89,bottom=.11,wspace=.38,hspace=.48)
    for ext in ["png","pdf","svg","tiff"]:fig.savefig(FIG/ext/f"{STEM}.{ext}",dpi=600 if ext in {"png","tiff"} else None,bbox_inches="tight",transparent=True)
    plt.close(fig)


def main() -> None:
    ensure_dirs();links=load_links();foot=fire_grid_footprints(links);cells=cell_year_panel(links,foot);metrics=unit_metrics(cells);spatial=spatial_null(cells,metrics)
    panel=pd.read_csv(PANEL);null,ns=zone_matched_null(panel);validation,vs=temporal_validation(panel)
    metrics.to_csv(SOURCE/"figs31_multiscale_unit_metrics.csv",index=False);spatial.to_csv(SOURCE/"figs31_within_zone_spatial_null.csv",index=False);null.to_csv(SOURCE/"figs31_matched_recurrence_null.csv",index=False);ns.to_csv(SOURCE/"figs31_matched_recurrence_null_summary.csv",index=False);validation.to_csv(SOURCE/"figs31_early_late_validation_units.csv",index=False);vs.to_csv(SOURCE/"figs31_early_late_validation_summary.csv",index=False)
    plot(metrics,spatial,null,ns,validation,vs);s=ns.iloc[0];v=vs.iloc[0];m5=metrics[metrics.scale_m==5000]
    merged_spatial=spatial.merge(m5[["city_id","zone","cumulative_arle"]],on=["city_id","zone"]);obs_w=np.average(merged_spatial.observed_repeated_arle_share,weights=merged_spatial.cumulative_arle);null_w=np.average(merged_spatial.null_mean,weights=merged_spatial.cumulative_arle);lower=(merged_spatial.permutation_p_lower<=.05).mean();upper=(merged_spatial.permutation_p_upper<=.05).mean()
    REPORT.write_text(f"""# Spatiotemporal recurrence, null-model and time-out validation\n\nGFA fire perimeters were intersected with a fixed 2.5 km equal-area grid and aggregated to 5 and 10 km. Thus, fine-scale recurrence is based on burned footprints rather than ignition points alone.\n\nAt 5 km, the ARLE-weighted mean share carried by cells active in at least two years was {obs_w:.1%}, and the median early-late active-cell Jaccard overlap was {m5.early_late_cell_jaccard.median():.3f}. However, a within-zone random mixing null that preserved every year's active-cell count and ARLE values yielded a weighted expected repeated share of {null_w:.1%}. Observed repetition was significantly lower than random in {lower:.1%} of city-zones and significantly higher in only {upper:.1%}. The robust interpretation is therefore a recurrent regional pressure system with internally shifting fire mosaics, not universal same-cell reburning.\n\nThe full 1,048-unit matched randomization retained year, region, pathway and distance-band structure. The observed {int(s.observed_recurrent_units)} recurrent units compared with a null mean of {s.null_units_mean:.1f} (upper-tail p={s.p_units_upper:.4f}); their observed cumulative ARLE share was {s.observed_recurrent_arle_share:.1%} versus a null mean of {s.null_share_mean:.1%} (p={s.p_share_upper:.4f}).\n\nUsing only 2002-2012, early recurrence predicted 2013-2023 recurrence with Spearman rho={v.early_late_spearman:.3f} and AUC={v.auc_early_years:.3f}. Early-recurrent units had {v.late_occurrence_risk_ratio:.2f} times the later annual occurrence rate of other units and carried {v.late_arle_share_early_recurrent:.1%} of late-period ARLE. Adding early recurrence to region, pathway and distance context changed ten-fold cross-validated AUC from {v.cv_auc_context_only:.3f} to {v.cv_auc_context_plus_early_recurrence:.3f}.\n\nThese tests establish regional recurrence as a stable, non-random and forward-informative property while explicitly rejecting universal fixed-site persistence.\n""",encoding="utf-8")
    CAPTION.write_text("**Figure S31 | Regional recurrence and shifting fine-scale fire mosaics.** GFA fire perimeters were intersected with fixed equal-area grids. Panels compare observed city-zone recurrence with 999 matched randomizations, early and late recurrence, observed versus randomized same-cell repetition, and early-late fire-footprint overlap. City-zone recurrence, same-cell reburning and internally migrating pressure are reported as distinct properties.",encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))


if __name__=="__main__":main()
