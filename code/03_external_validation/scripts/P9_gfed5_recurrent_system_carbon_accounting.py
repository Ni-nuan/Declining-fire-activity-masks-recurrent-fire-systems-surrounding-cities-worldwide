from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from scipy.stats import spearmanr
from shapely.geometry import box
from shapely.ops import transform as shp_transform


ROOT=Path(__file__).resolve().parents[3];PKG=ROOT/"outputs"/"manuscript_ready_package"
PANEL=ROOT/"outputs"/"full_sample_reference_redesign_pop1m"/"full_sample_annual_panel_active_fire_median.csv.gz"
REC=ROOT/"outputs"/"outer_arle_dynamics_pop1m"/"outer_arle_city_zone_recurrence.csv"
GHSL=ROOT/"data"/"interim"/"ghsl"/"GHS_UCDB_GLOBE_R2024A.gpkg";LAYER="GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
GFED=ROOT/"data"/"raw"/"gfed5"/"GFED5.1_ecosystem.zip"
OUT=ROOT/"outputs"/"gfed5_recurrent_carbon_accounting_pop1m";SOURCE=PKG/"05_source_data"/"FigS32_gfed5_recurrent_carbon_accounting"
FIG=PKG/"03_figures";REPORT=PKG/"01_manuscript_text"/"125_gfed5_recurrent_carbon_accounting_results_v1.md";CAPTION=PKG/"04_captions"/"FigS32_gfed5_recurrent_carbon_accounting_caption.md";STEM="FigS32_gfed5_recurrent_carbon_accounting"
RADII={"periurban_4p8_25km":(4800,25000),"extended_25_50km":(25000,50000)}


def ensure_dirs():
    OUT.mkdir(parents=True,exist_ok=True);SOURCE.mkdir(parents=True,exist_ok=True);CAPTION.parent.mkdir(parents=True,exist_ok=True)
    for e in ["png","pdf","svg","tiff"]:(FIG/e).mkdir(parents=True,exist_ok=True)


def clean(df):
    df=df.copy();df.columns=[str(c).replace("\ufeff","") for c in df.columns];return df


def build_zones():
    meta=pd.read_csv(PANEL,usecols=["city_id","city_name","country","region","zone","pathway","zone_area_km2"]).drop_duplicates(["city_id","zone"])
    meta=meta[meta.zone.isin(RADII)].copy();rec=pd.read_csv(REC)[["city_id","zone","years_above_reference","recurrence_fraction","cumulative_arle"]]
    meta=meta.merge(rec,on=["city_id","zone"],how="left");meta["recurrent_full"]=meta.recurrence_fraction>=.5
    early=pd.read_csv(PANEL,usecols=["year","city_id","zone","above_reference","arle"]);early=early[(early.year<=2012)&early.zone.isin(RADII)].groupby(["city_id","zone"],as_index=False).agg(early_years=("above_reference","sum"),early_arle=("arle","sum"));meta=meta.merge(early,on=["city_id","zone"]);meta["early_recurrent"]=meta.early_years>=6
    gh=clean(gpd.read_file(GHSL,layer=LAYER));gh=gh.rename(columns={"ID_UC_G0":"city_id"});gh.city_id=pd.to_numeric(gh.city_id,errors="coerce");gh=gh.dropna(subset=["city_id"]);gh.city_id=gh.city_id.astype(int);gh=gh[gh.city_id.isin(meta.city_id.unique())][["city_id","geometry"]]
    rows=[]
    for _,m in meta.iterrows():
        geom=gh.loc[gh.city_id==m.city_id,"geometry"].iloc[0];inner,outer=RADII[m.zone];z=geom.buffer(outer).difference(geom.buffer(inner));rows.append({**m.to_dict(),"geometry":z})
    return gpd.GeoDataFrame(rows,geometry="geometry",crs=gh.crs)


def build_weights(zones):
    cache=OUT/"outer_zone_gfed025_area_weights.parquet"
    if cache.exists():return pd.read_parquet(cache)
    to_wgs=Transformer.from_crs(zones.crs,"EPSG:4326",always_xy=True).transform;to_eq=Transformer.from_crs("EPSG:4326",zones.crs,always_xy=True).transform;rows=[]
    for i,z in zones.iterrows():
        w=shp_transform(to_wgs,z.geometry);minx,miny,maxx,maxy=w.bounds
        lon_idx=range(max(0,int(np.floor((minx+180)/.25))),min(1439,int(np.floor((maxx+180)/.25)))+1);lat_idx=range(max(0,int(np.floor((miny+90)/.25))),min(719,int(np.floor((maxy+90)/.25)))+1)
        for yi in lat_idx:
            lat=-89.875+yi*.25
            for xi in lon_idx:
                lon=-179.875+xi*.25;cell=shp_transform(to_eq,box(lon-.125,lat-.125,lon+.125,lat+.125));inter=z.geometry.intersection(cell).area
                if inter>0:rows.append((int(z.city_id),z.zone,yi,xi,inter/cell.area,inter/1e6))
        if (i+1)%100==0:print(f"GFED weights: {i+1}/{len(zones)} zones",flush=True)
    out=pd.DataFrame(rows,columns=["city_id","zone","lat_idx","lon_idx","cell_fraction","intersection_km2"]);out.to_parquet(cache,index=False);return out


def extract_gfed(weights):
    cache=OUT/"outer_zone_gfed5_monthly_2002_2022.parquet"
    if cache.exists():return pd.read_parquet(cache)
    pairs=weights[["lat_idx","lon_idx"]].drop_duplicates();frames=[]
    with ZipFile(GFED) as z,TemporaryDirectory() as td:
        for year in range(2002,2023):
            name=f"GFED5.1_ecosystem_{year}.nc";p=Path(td)/name;p.write_bytes(z.read(name));ds=xr.open_dataset(p)
            carbon=ds.carbon_emissions.values;burn=ds.burned_area.values
            vals=[]
            for r in pairs.itertuples(index=False):
                for month in range(12):vals.append((year,month+1,r.lat_idx,r.lon_idx,float(carbon[month,r.lat_idx,r.lon_idx]),float(burn[month,r.lat_idx,r.lon_idx])))
            raw=pd.DataFrame(vals,columns=["year","month","lat_idx","lon_idx","cell_carbon_gC","cell_burned_area_m2"])
            q=weights.merge(raw,on=["lat_idx","lon_idx"]);q["carbon_gC"]=q.cell_carbon_gC*q.cell_fraction;q["burned_area_m2"]=q.cell_burned_area_m2*q.cell_fraction
            frames.append(q.groupby(["city_id","zone","year","month"],as_index=False).agg(carbon_gC=("carbon_gC","sum"),burned_area_m2=("burned_area_m2","sum")))
            ds.close();p.unlink();print(f"GFED5.1 {year} extracted",flush=True)
    out=pd.concat(frames,ignore_index=True);out.to_parquet(cache,index=False);return out


def analyze(zones,monthly):
    annual=monthly.groupby(["city_id","zone","year"],as_index=False).agg(carbon_gC=("carbon_gC","sum"),burned_area_m2=("burned_area_m2","sum"));meta=pd.DataFrame(zones.drop(columns="geometry"));annual=annual.merge(meta,on=["city_id","zone"]);annual["carbon_density_gC_km2"]=annual.carbon_gC/annual.zone_area_km2
    late=annual[annual.year>=2013].groupby(["city_id","zone"],as_index=False).agg(late_carbon_gC=("carbon_gC","sum"),late_burned_area_m2=("burned_area_m2","sum"),late_carbon_density=("carbon_density_gC_km2","mean"));late=late.merge(meta,on=["city_id","zone"])
    total_area=meta.zone_area_km2.sum();full=late[late.recurrent_full];early=late[late.early_recurrent]
    summary=pd.DataFrame([{"outer_units":len(meta),"full_recurrent_units":int(meta.recurrent_full.sum()),"full_recurrent_area_share":meta.loc[meta.recurrent_full,"zone_area_km2"].sum()/total_area,"full_recurrent_late_carbon_share":full.late_carbon_gC.sum()/late.late_carbon_gC.sum(),
        "early_recurrent_units":int(meta.early_recurrent.sum()),"early_recurrent_area_share":meta.loc[meta.early_recurrent,"zone_area_km2"].sum()/total_area,"early_recurrent_late_carbon_share":early.late_carbon_gC.sum()/late.late_carbon_gC.sum(),
        "early_recurrent_late_carbon_density":np.average(early.late_carbon_density,weights=early.zone_area_km2),"other_late_carbon_density":np.average(late.loc[~late.early_recurrent,"late_carbon_density"],weights=late.loc[~late.early_recurrent,"zone_area_km2"])}])
    summary["late_carbon_density_ratio"]=summary.early_recurrent_late_carbon_density/summary.other_late_carbon_density
    yearly=annual.groupby(["year","early_recurrent"],as_index=False).agg(carbon_gC=("carbon_gC","sum"),burned_area_m2=("burned_area_m2","sum"));tot=yearly.groupby("year").carbon_gC.transform("sum");yearly["carbon_share"]=yearly.carbon_gC/tot
    path=late.groupby(["pathway","early_recurrent"],as_index=False).agg(carbon_gC=("late_carbon_gC","sum"),area_km2=("zone_area_km2","sum"));path["carbon_density_gC_km2_yr"]=path.carbon_gC/path.area_km2/10
    return annual,late,summary,yearly,path


def plot(summary,yearly,path,late):
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],"font.size":7,"axes.titlesize":7.8,"axes.labelsize":7,"svg.fonttype":"none","pdf.fonttype":42,"savefig.transparent":True,"savefig.facecolor":"none"})
    fig,axes=plt.subplots(2,2,figsize=(7.4,5.9));a,b,c,d=axes.ravel();s=summary.iloc[0]
    labels=["Full-period\nrecurrent","Early-period\nrecurrent"];area=[s.full_recurrent_area_share*100,s.early_recurrent_area_share*100];carbon=[s.full_recurrent_late_carbon_share*100,s.early_recurrent_late_carbon_share*100];x=np.arange(2);w=.34
    a.bar(x-w/2,area,w,color="#BFC8CE",label="Outer-domain area");a.bar(x+w/2,carbon,w,color="#D48670",label="2013-2022 carbon emissions");a.set_xticks(x,labels);a.set_ylabel("Share (%)");a.legend(frameon=False,fontsize=5.7,loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2)
    for flag,color,label in [(False,"#BFC8CE","Other units"),(True,"#78AAA0","Early-recurrent units")]:
        q=yearly[yearly.early_recurrent==flag];b.plot(q.year,q.carbon_gC/1e12,color=color,lw=1.6,label=label)
    b.axvline(2012.5,color="#8C949B",ls=":",lw=.8);b.set_xticks([2002,2006,2010,2014,2018,2022]);b.set_ylabel("GFED5.1 carbon emissions (Tg C)");b.set_xlabel("Year");b.legend(frameon=False)
    piv=path.pivot(index="pathway",columns="early_recurrent",values="carbon_density_gC_km2_yr").fillna(0)/1e6;order=[x for x in ["Open vegetation","Cropland-managed","Forest","Other"] if x in piv.index];piv=piv.reindex(order);xx=np.arange(len(piv));c.bar(xx-w/2,piv.get(False,0),w,color="#BFC8CE",label="Other");c.bar(xx+w/2,piv.get(True,0),w,color="#D5A157",label="Early recurrent");c.set_xticks(xx,[x.replace("-managed","\nmanaged") for x in order]);c.set_ylabel("2013-2022 mean carbon density\n(Mg C km$^{-2}$ yr$^{-1}$)");c.legend(frameon=False)
    d.scatter(np.log1p(late.early_arle),np.log1p(late.late_carbon_gC),s=10,color="#799AC2",alpha=.55,edgecolor="white",lw=.2);rho=spearmanr(late.early_arle,late.late_carbon_gC).statistic;d.text(.04,.94,f"Spearman rho = {rho:.3f}",transform=d.transAxes,va="top");d.set_xlabel("2002-2012 log(1 + ARLE)");d.set_ylabel("2013-2022 log(1 + GFED carbon, g C)")
    titles=["Recurrent systems carry disproportionate carbon","Annual carbon remains concentrated after 2012","Carbon density differs by pathway","Early relative pressure predicts later carbon"]
    for ax,title,label in zip(axes.ravel(),titles,"abcd"):
        ax.set_title(title,loc="left",fontweight="bold");ax.grid(axis="y",color="#EDF0F2",lw=.4);ax.set_axisbelow(True)
        for sp in ax.spines.values():sp.set_visible(True);sp.set_linewidth(.52);sp.set_color("#4B5563")
        ax.text(-.105,1.08,label,transform=ax.transAxes,fontweight="bold",fontsize=8.5)
    fig.suptitle("Regional recurrence has a physically quantified carbon-emission consequence",fontsize=9.2,fontweight="bold",y=.988);fig.subplots_adjust(left=.12,right=.98,top=.89,bottom=.12,wspace=.42,hspace=.55)
    for e in ["png","pdf","svg","tiff"]:fig.savefig(FIG/e/f"{STEM}.{e}",dpi=600 if e in {"png","tiff"} else None,bbox_inches="tight",transparent=True)
    plt.close(fig)


def main():
    ensure_dirs();zones=build_zones();weights=build_weights(zones);monthly=extract_gfed(weights);annual,late,summary,yearly,path=analyze(zones,monthly)
    weights.to_csv(SOURCE/"figs32_zone_gfed_cell_weights.csv",index=False);annual.to_csv(SOURCE/"figs32_zone_annual_gfed_carbon.csv",index=False);late.to_csv(SOURCE/"figs32_late_carbon_by_unit.csv",index=False);summary.to_csv(SOURCE/"figs32_carbon_accounting_summary.csv",index=False);yearly.to_csv(SOURCE/"figs32_annual_carbon_by_early_recurrence.csv",index=False);path.to_csv(SOURCE/"figs32_pathway_carbon_density.csv",index=False);plot(summary,yearly,path,late);s=summary.iloc[0];rho=spearmanr(late.early_arle,late.late_carbon_gC).statistic
    REPORT.write_text(f"""# GFED5.1 carbon accounting for recurrent outer systems\n\nExact 4.8-25 and 25-50 km zone polygons were intersected with the 0.25-degree GFED5.1 grid. Grid-cell monthly carbon emissions and burned area were allocated by equal-area intersection fractions for 2002-2022.\n\nFull-period recurrent units occupied {s.full_recurrent_area_share:.1%} of the outer-domain area and carried {s.full_recurrent_late_carbon_share:.1%} of 2013-2022 GFED5.1 carbon emissions. Units identified as recurrent using only 2002-2012 occupied {s.early_recurrent_area_share:.1%} of area and carried {s.early_recurrent_late_carbon_share:.1%} of subsequent carbon emissions. Their area-weighted late carbon density was {s.late_carbon_density_ratio:.2f} times that of other units. Early ARLE and later absolute carbon emissions had Spearman rho={rho:.3f}.\n\nGFED5.1 shares the MODIS fire-observation lineage with GFA and is coarse relative to city rings. It supplies physical carbon units and time-out validation, but a second FRP-driven product remains necessary before claiming product-independent absolute emissions.\n""",encoding="utf-8")
    CAPTION.write_text("**Figure S32 | GFED5.1 carbon consequences of recurrent outer systems.** Exact outer-zone polygons were intersected with the 0.25-degree GFED5.1 grid. Panels compare area and subsequent carbon shares, annual carbon emissions, pathway-specific carbon density and the relation between 2002-2012 ARLE and 2013-2022 carbon emissions. GFED supplies physical carbon units but is not fully independent of the MODIS observation lineage.",encoding="utf-8");print(REPORT.read_text(encoding="utf-8"))


if __name__=="__main__":main()
