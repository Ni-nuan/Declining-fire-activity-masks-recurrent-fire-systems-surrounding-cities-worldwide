"""Display-only spatial v2: restrained palette and country-context basemap."""

import json
import sys

import fitz
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import box

from build_result2_spatial import OUT as SOURCE, ROOT, digest
from draw_result2_temporal_v2 import set_style

sys.path.insert(0, __import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
from visual_qa import audit_layout

OUT = SOURCE/"visual_v2"
BASEMAP = ROOT/"data/external/world_map/ne_50m_admin0_v5_1_1/extracted/ne_50m_admin_0_countries.shp"
WORLD, DETAIL = [-180,180,-58,82], [66,83,24,36]
BLUE, OTHER, OCEAN, LAND = "#0072B2", "#93A5B0", "#EEF4F6", "#F4F1E8"


def write_json(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def protect():
    old = SOURCE/"visual_v1"
    qa = json.loads((old/"figure_qa.json").read_text(encoding="utf-8"))
    files = dict(qa["protected_files"])
    for path in list(SOURCE.iterdir())+list(old.iterdir()):
        if path.is_file():
            files[str(path.relative_to(ROOT))] = digest(path)
    for name, sha in files.items():
        assert digest(ROOT/name) == sha, name
    return files


def draw(data, bounds, name, regional):
    fig, ax = plt.subplots(figsize=(90/25.4,75/25.4))
    fig.subplots_adjust(left=.12, right=.98, bottom=.24 if regional else .31, top=.81)
    ax.set_facecolor(OCEAN)
    countries = gpd.read_file(BASEMAP, engine="pyogrio")
    assert countries.crs.to_epsg()==4326 and countries.is_valid.all()
    countries = gpd.clip(countries, box(bounds[0],bounds[2],bounds[1],bounds[3]))
    colors = [({"India":"#E6EEE8", "Pakistan":"#EFE4CD"}.get(name, LAND) if regional else LAND) for name in countries.ADMIN]
    countries.plot(ax=ax, color=colors, edgecolor="#B6C0C3", linewidth=.4 if regional else .18, zorder=0)
    point_layers = []
    for kind, marker, color, alpha in [("Not retained","o",OTHER,.70),("HH","D",BLUE,1.)]:
        subset = data.loc[data.map_class.eq(kind)]
        artist = ax.scatter(subset.lon,subset.lat,s=8,marker=marker,color=color,alpha=alpha,
            linewidth=.3,edgecolor="white",zorder=3 if kind=="HH" else 2)
        point_layers.append(dict(map_class=kind, city_ids=subset.city_id.tolist(),
            offsets=np.asarray(artist.get_offsets()).tolist(), sizes=artist.get_sizes().tolist()))
    ax.set_xlim(bounds[:2]); ax.set_ylim(bounds[2:]); ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_color("#7E929A"); spine.set_linewidth(.5)
    ax.tick_params(labelsize=6,length=2,width=.5,color="#7E929A")
    ax.set_xlabel("Longitude (°)",fontsize=6.5); ax.set_ylabel("Latitude (°)",fontsize=6.5)
    if regional:
        ax.set_xticks([67,72,77,82]); ax.set_yticks([25,30,35])
        ax.text(68.1,26.6,"PAKISTAN",fontsize=7,color="#8C7958",ha="center")
        ax.text(80.5,24.9,"INDIA",fontsize=7,color="#718B79",ha="center")
        ax.text(67.0,24.4,"Arabian Sea",fontsize=6,color="#6A8FA1",style="italic")
        positions = {"Multan":(67.8,28.4,"left"),"Faisalabad":(67.0,32.3,"left"),
            "Lahore":(70.7,34.5,"left"),"Amritsar":(75.2,34.5,"left"),
            "Jalandhar":(78.6,33.2,"left"),"Ludhiana":(71.5,27.0,"left"),
            "Chandigarh":(75.2,25.5,"left"),"Saharanpur":(82.4,27.8,"right"),
            "Dehradun":(82.4,30.5,"right")}
        for row in data.loc[data.map_class.eq("HH")].itertuples():
            x,y,ha = positions[row.city_name]
            ax.annotate(row.city_name,xy=(row.lon,row.lat),xytext=(x,y),fontsize=6.1,ha=ha,color="#263C48",
                arrowprops={"arrowstyle":"-","color":"#6F8996","lw":.45},zorder=5)
        title, subtitle = "Northern India–Pakistan", "Country boundaries and all sampled cities in view"
    else:
        ax.set_xticks([-120,-60,0,60,120]); ax.set_yticks([-40,0,40,80])
        ax.add_patch(Rectangle((DETAIL[0],DETAIL[2]),DETAIL[1]-DETAIL[0],DETAIL[3]-DETAIL[2],
            facecolor="none",edgecolor=BLUE,linewidth=.7,zorder=5))
        havana = data.loc[data.city_name.eq("Havana")].iloc[0]
        ax.annotate("Havana",xy=(havana.lon,havana.lat),xytext=(-116,2),fontsize=6.1,
            color="#263C48",arrowprops={"arrowstyle":"-","lw":.5,"color":"#6F8996"},zorder=5)
        results = pd.read_csv(SOURCE/"global_results.csv")
        value = results.loc[(results.k==8)&(results.metric=="log_recurrent_mfad"),"observed_i"].iloc[0]
        fig.text(.12,.235,f"Global Moran's I = {value:.3f}",fontsize=7,color="#263C48")
        fig.text(.12,.18,"Local concentration: northern India–Pakistan",fontsize=6.3,color="#526A76")
        title, subtitle = "Spatial clustering of recurrent activity", "2003–2022 · 524 cities · BY-adjusted q ≤ 0.05"
    fig.text(.05,.94,title,fontsize=8,color="#263C48")
    fig.text(.05,.875,subtitle,fontsize=6,color="#637D89")
    handles = []
    for kind,marker,color,label in [("HH","D",BLUE,"High–high cities"),("Not retained","o",OTHER,"Other cities")]:
        count = int(data.map_class.eq(kind).sum())
        handles.append(Line2D([],[],linestyle="",marker=marker,color=color,markersize=3.0,label=f"{label} ({count})"))
    legend = fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.54,.055),ncol=2,
        fontsize=6.2,handlelength=.8,handletextpad=.5,columnspacing=1.5,frameon=False)
    issues = audit_layout(fig)
    assert not issues, issues
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    assert not legend.get_window_extent(renderer).overlaps(ax.get_window_extent(renderer))
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            bb=text.get_window_extent(renderer)
            assert bb.x0>=-.5 and bb.y0>=-.5 and bb.x1<=fig.bbox.width+.5 and bb.y1<=fig.bbox.height+.5,text.get_text()
    formats=["png","svg","pdf","tiff"] if "--export" in sys.argv else ["png"]
    for ext in formats:
        fig.savefig(OUT/f"{name}.{ext}",dpi=600)
    plt.close(fig)
    with Image.open(OUT/f"{name}.png") as im:
        assert im.size==(2125,1771)
        im.convert("L").save(OUT/f"{name}_grayscale.png")
    if "--export" in sys.argv:
        with fitz.open(OUT/f"{name}.pdf") as document:
            document[0].get_pixmap(matrix=fitz.Matrix(3,3)).save(OUT/f"{name}_pdf_preview.png")
    return dict(name=name,bounds=bounds,city_ids=data.city_id.tolist(),layers=point_layers,
        basemap_countries=countries.ADMIN.tolist(),layout_issues=issues,
        exports={ext:digest(OUT/f"{name}.{ext}") for ext in formats},visual_review="pending")


def main():
    contract=json.loads((OUT/"figure_contract.json").read_text(encoding="utf-8"))
    assert digest(SOURCE/"local_results.csv")==contract["local_results_sha256"]
    assert digest(BASEMAP.parent.parent/"ne_50m_admin_0_countries.zip")==contract["basemap_zip_sha256"]
    assert json.loads((SOURCE/"independent_verification.json").read_text())["status"]=="PASS"
    protected=protect()
    basefiles={str(p.relative_to(ROOT)):digest(p) for p in BASEMAP.parent.iterdir() if p.is_file()}
    assert (BASEMAP.parent/"ne_50m_admin_0_countries.VERSION.txt").read_text().strip()=="5.1.1"
    data=pd.read_csv(SOURCE/"local_results.csv")
    assert data.map_class.value_counts().to_dict()=={"Not retained":514,"HH":10}
    region=data.loc[data.lon.between(*DETAIL[:2])&data.lat.between(*DETAIL[2:])]
    assert region.map_class.eq("HH").sum()==9
    set_style(); plt.rcParams.update({"svg.fonttype":"none","pdf.fonttype":42})
    figures=[draw(data,WORLD,"R2_spatial_global_v2_DRAFT",False),
             draw(region,DETAIL,"R2_spatial_south_asia_v2_DRAFT",True)]
    for name,sha in protected.items():
        assert digest(ROOT/name)==sha,name
    write_json("figure_qa.json",dict(status="AWAITING_VISUAL_REVIEW_NOT_FROZEN",figures=figures,
        script_sha256=digest(__file__),contract_sha256=digest(OUT/"figure_contract.json"),
        protected_files=protected,basemap_files=basefiles,science_recomputed=False,
        previous_display_profile="visual_v1/display_profile.json reused; no new EDA or model"))
    print("Visual v2 previews ready; science and visual_v1 unchanged")


if __name__=="__main__":
    main()
