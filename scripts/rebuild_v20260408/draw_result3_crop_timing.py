"""Review-only harvest-calendar figures from independently checked saved tables."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import fitz
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"outputs/rebuild_v20260408/18_result3_crop_timing"
OUT=SOURCE/"visual_v1_original_style"
SKILL=Path(__import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment
sys.path.insert(0,__import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
from visual_qa import audit_layout

GROUPS=["recurrent_city","other_city","translated_control"]
COLORS=["#D9856A","#7D8791","#6FA79B"]
NAMES=["R3_crop_calendar_alignment_DRAFT","R3_crop_timing_effects_DRAFT","R3_crop_timing_sensitivity_DRAFT"]


def digest(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def write_json(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def color(value,gray):
    if not gray:return value
    level=float(np.dot(to_rgb(value),[.2126,.7152,.0722]))
    return (level,level,level)


def draw(kind,table,contrasts,gray=False):
    fig,ax=plt.subplots(figsize=(90/25.4,75/25.4))
    fig.subplots_adjust(left=.34 if kind!=2 else .41,right=.97,bottom=.22,top=.80 if kind==0 else .85)
    ax.set_axisbelow(True);ax.grid(axis="x",color="#E9EDF0",linewidth=.5)
    primary=table.loc[table.specification.eq("daily_all")&table.window_days.eq(60)&table.strength.eq("event_count")].set_index("sample")
    labels=[f"Recurrent cropland\n({int(primary.loc[GROUPS[0],'n_cities'])} cities)",
            f"Other cropland\n({int(primary.loc[GROUPS[1],'n_cities'])} cities)",
            f"Noncity cropland\n({int(primary.loc[GROUPS[2],'n_cities'])} pairs)"]
    if kind==0:
        for i,sample in enumerate(GROUPS):
            row=primary.loc[sample];y=2-i;c=color(COLORS[i],gray)
            ax.hlines(y,row.baseline_support*100,row.actual_support*100,color=c,linewidth=1.7)
            ax.scatter(row.baseline_support*100,y,s=27,facecolor="white",edgecolor=c,linewidth=.9,zorder=3)
            ax.scatter(row.actual_support*100,y,s=27,facecolor=c,edgecolor="white",linewidth=.4,zorder=4)
        ax.set_yticks([2,1,0],labels);ax.set_ylim(-.65,2.65)
        ax.set_xlim(0,60);ax.set_xticks([0,15,30,45,60])
        ax.set_xlabel("Harvest-calendar support (%)",labelpad=7)
        handles=[Line2D([],[],marker="o",linestyle="none",markerfacecolor="white",markeredgecolor="#46515B",markersize=4,label="Year-round"),
                 Line2D([],[],marker="o",linestyle="none",color="#46515B",markersize=4,label="At fire dates")]
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.64,.90),ncol=2,frameon=False,fontsize=6.2,columnspacing=1,handletextpad=.45)
        fig.suptitle("Fire dates and harvest timing",x=.64,y=.97,va="top",fontsize=7.8,fontweight="bold")
    elif kind==1:
        rows=[primary.loc[s] for s in GROUPS]
        delta=contrasts.loc[contrasts.specification.eq("daily_all")&contrasts.window_days.eq(60)&contrasts.strength.eq("event_count")].set_index("comparison")
        for other in GROUPS[1:]:rows.append(delta.loc["recurrent_city_minus_"+other])
        ys=[4,3,2,.6,-.4]
        for i,(row,y) in enumerate(zip(rows,ys)):
            point=row.calendar_enrichment if i<3 else row.difference
            c=color(COLORS[i] if i<3 else "#46515B",gray)
            ax.errorbar(point*100,y,xerr=[[100*(point-row.ci_low)],[100*(row.ci_high-point)]],
                fmt="D" if i>=3 else ["o","s","^"][i],color=c,ecolor="#78848C",capsize=2.1,
                markersize=4.8,markeredgecolor="white",markeredgewidth=.4,linewidth=.85,zorder=3)
        ax.axvline(0,color="#78848C",linewidth=.7)
        ax.axhline(1.3,color="#D4DADE",linewidth=.55)
        ax.set_yticks(ys,labels+["Recurrent − other","Recurrent − noncity"])
        ax.set_ylim(-1.1,4.8);ax.set_xlim(-21,29);ax.set_xticks([-20,-10,0,10,20])
        ax.set_xlabel("Calendar support above annual baseline\n(percentage points)",fontsize=6.5,labelpad=7)
        ax.set_title("Harvest-calendar alignment",fontweight="bold",pad=9)
    else:
        specs=["daily_all","daily_within500","daily_same_country"]
        prefixes=["All records","≤500 km","Same country"]
        ticks=[];labels=[]
        for group,spec in enumerate(specs):
            for offset,window in enumerate([30,60,90]):
                y=8-group*3.4-offset
                row=table.loc[table.specification.eq(spec)&table.window_days.eq(window)&table.strength.eq("event_count")&table["sample"].eq("recurrent_city")].iloc[0]
                point=row.calendar_enrichment
                c=color(["#D9856A","#6595BF","#6FA79B"][group],gray)
                ax.errorbar(point*100,y,xerr=[[100*(point-row.ci_low)],[100*(row.ci_high-point)]],
                    fmt=["o","s","^"][group],color=c,ecolor=c,capsize=1.8,markersize=3.8,
                    markeredgecolor="white",markeredgewidth=.35,linewidth=.75,zorder=3)
                ticks.append(y);labels.append(f"{prefixes[group]}: {window} days")
        ax.axvline(0,color="#78848C",linewidth=.7)
        ax.set_yticks(ticks,labels);ax.set_ylim(-1.4,8.7)
        ax.set_xlim(-5.5,23);ax.set_xticks([-5,0,5,10,15,20])
        ax.set_xlabel("Timing enrichment (percentage points)",fontsize=6.5,labelpad=7)
        ax.set_title("Window and calendar checks",fontweight="bold",pad=9)
    ax.tick_params(axis="y",length=0,pad=5);ax.tick_params(axis="x",width=.55,length=2.5)
    fig.canvas.draw()
    return fig


def run_audit(script,args,report):
    run=subprocess.run([sys.executable,"-X","utf8",str(SKILL/script),*args],capture_output=True,text=True,encoding="utf-8")
    (OUT/report).write_text(run.stdout+run.stderr,encoding="utf-8")
    assert run.returncode==0,run.stdout+run.stderr


def main():
    assert json.loads((SOURCE/"independent_verification.json").read_text())["status"]=="INDEPENDENT_CROP_TIMING_RECONSTRUCTION_PASS"
    provenance=json.loads((SOURCE/"provenance.json").read_text(encoding="utf-8"))
    for name in ["calendar_enrichment_summary.csv","calendar_enrichment_contrasts.csv"]:
        assert digest(SOURCE/name)==provenance["outputs"][name]
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"figure_freeze_manifest.json").exists()
    write_json("figure_contract.json",dict(status="AUTHOR_REVIEW_PENDING_NOT_FROZEN",
        claim="Recurrent cropland fires align with regional harvest calendars; the alignment is shared with other agricultural landscapes, not unique to recurrent city-side units.",
        roles={NAMES[0]:"Descriptive reading companion: observed-date support versus year-round baseline, not extra independent main evidence",
               NAMES[1]:"Primary60day pooled enrichment and direct descriptive between-group contrasts, main candidate",
               NAMES[2]:"Supplementary window/calendar-quality dependence, not invariant across all90day cases"},
        statistic="Saved pooled event-count weighted scores x100 exactly once; not percentage of fires known to occur after actual harvest",
        uncertainty="5000 shared whole-city percentile95% bootstrap intervals; nominal, no newPvalues/asterisks. Paired descriptive support endpoints in reading companion have no separateCI; inference belongs to the effect panel.",
        comparison="93recurrent/180other cities and28matched noncity pairs, overlapping city memberships; not a common-cohort causal city effect. Noncity uses paired-city regional calendar.",
        style="Original point-interval/white/fourspine style; same three sample-group palette as prior agricultural analysis, distinct from landscape-class colors in weather panels",
        chart_choice="162rows are aggregate estimates, not independent replicates; reject profiler generic boxplot/correlation suggestions; pointCIforinference, pairedpointforbaseline explanation, expandedchecks supplementary",
        export=dict(size_mm=[90,75],dpi=600,formats=["SVG","PDF","PNG","TIFF"],text="EditableArial,>=6.2pt",assembly="Separatecomponents,no finalFig3letters orSnumbering"),
        source_hashes={name:digest(SOURCE/name) for name in ["calendar_enrichment_summary.csv","calendar_enrichment_contrasts.csv","independent_verification.json"]}))
    table=pd.read_csv(SOURCE/"calendar_enrichment_summary.csv")
    contrasts=pd.read_csv(SOURCE/"calendar_enrichment_contrasts.csv")
    table.to_csv(OUT/"figure_source_summary.csv",index=False)
    contrasts.to_csv(OUT/"figure_source_contrasts.csv",index=False)
    plt.rcParams.update({"font.family":"Arial","font.size":7,"axes.titlesize":7.8,"axes.labelsize":7,
        "xtick.labelsize":6.2,"ytick.labelsize":6.2,"axes.linewidth":.55,"axes.edgecolor":"#46515B",
        "axes.labelcolor":"#26323B","text.color":"#26323B","xtick.color":"#46515B","ytick.color":"#46515B",
        "svg.fonttype":"none","pdf.fonttype":42,"savefig.facecolor":"white"})
    run_audit("validate_figure.py",[str(Path(__file__))],"source_preflight.txt")
    exports={};layout={}
    for kind,name in enumerate(NAMES):
        fig=draw(kind,table,contrasts)
        layout[name]=[str(x) for x in audit_layout(fig)]
        require_matplotlib_panel_alignment(fig,json_out=OUT/f"{name}.alignment.json",tolerance_pt=1.5,strict=True)
        fig.savefig(OUT/f"{name}.svg",facecolor="white")
        fig.savefig(OUT/f"{name}.pdf",facecolor="white")
        fig.savefig(OUT/f"{name}.png",dpi=600,facecolor="white")
        fig.savefig(OUT/f"{name}.tiff",dpi=600,facecolor="white")
        fig.savefig(OUT/f"{name}.reading_preview.png",dpi=300,facecolor="white")
        plt.close(fig)
        gray=draw(kind,table,contrasts,gray=True)
        gray.savefig(OUT/f"{name}.grayscale_preview.png",dpi=300,facecolor="white");plt.close(gray)
        run_audit("audit_pdf_text.py",[str(OUT/f"{name}.pdf"),"--min-pt","5","--json"],f"{name}.text-audit.json")
        run_audit("audit_figure_collisions.py",[str(OUT/f"{name}.pdf"),"--json-out",str(OUT/f"{name}.collision.json")],f"{name}.collision-audit.txt")
        with fitz.open(OUT/f"{name}.pdf") as doc:
            assert not doc[0].get_images()
            assert abs(doc[0].rect.width*25.4/72-90)<.01
            assert abs(doc[0].rect.height*25.4/72-75)<.01
        for suffix in ["svg","pdf","png","tiff","reading_preview.png","grayscale_preview.png"]:
            path=OUT/f"{name}.{suffix}";exports[path.name]=digest(path)
            if suffix in ["png","tiff"]:
                with Image.open(path) as im:assert im.size==(2125,1771)
    for name,expected in provenance["protected_files"].items():assert digest(ROOT/name)==expected,name
    write_json("figure_qa.json",dict(status="AUTOMATED_QA_PASS_ASSISTANT_VISUAL_AND_AUTHOR_REVIEW_PENDING",layout=layout,
        exports=exports,script_sha256=digest(Path(__file__)),protected_unchanged=len(provenance["protected_files"]),
        alignment="Three independent single-axis components: NOT APPLICABLE; no multi-panel assembly"))
    print("Three crop-timing figure components exported; automated PDF/source checks passed.")


if __name__=="__main__":main()
