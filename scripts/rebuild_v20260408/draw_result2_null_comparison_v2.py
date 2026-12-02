"""Display-only N1 footer cleanup; all v1 data and exports preserved."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

from draw_result2_temporal_v2 import set_style

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"outputs/rebuild_v20260408"
SOURCE = BASE/"09_result2_null_propensity/N1_matched_randomization"
OUT = SOURCE/"visual_v2"
NAME = "R2_random_allocation_comparison_v2_DRAFT"
sys.path.insert(0, __import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
from audit_panel_alignment import require_matplotlib_panel_alignment
sys.path.insert(0, __import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
from visual_qa import audit_layout


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def protect():
    previous = BASE/"11_result2_threshold_dependence"
    provenance = json.loads((previous/"provenance.json").read_text(encoding="utf-8"))
    files = dict(provenance["protected_files"])
    for name, sha in provenance["outputs"].items():
        assert digest(previous/name) == sha, name
    for path in previous.iterdir():
        if path.is_file():
            files[str(path.relative_to(ROOT))] = digest(path)
    previous_visual = SOURCE/"visual_v1"
    old_qa = json.loads((previous_visual/"figure_qa.json").read_text(encoding="utf-8"))
    for ext, sha in old_qa["exports"].items():
        assert digest(previous_visual/f"R2_random_allocation_comparison_DRAFT.{ext}") == sha
    for path in previous_visual.iterdir():
        if path.is_file():
            files[str(path.relative_to(ROOT))] = digest(path)
    for name in ["draw_result2_null_comparison.py", "verify_result2_null_comparison.py"]:
        path = ROOT/"scripts/rebuild_v20260408"/name
        files[str(path.relative_to(ROOT))] = digest(path)
    for name, sha in files.items():
        assert digest(ROOT/name) == sha, name
    return files


def source_values():
    provenance = json.loads((SOURCE/"provenance.json").read_text(encoding="utf-8"))
    assert json.loads((SOURCE/"independent_verification.json").read_text())["status"] == "PASS"
    for name in ["null_summary.csv", "null_distributions.csv"]:
        assert digest(SOURCE/name) == provenance["outputs"][name]
    summary = pd.read_csv(SOURCE/"null_summary.csv")
    assert len(summary) == 4 and not summary.isna().any().any()
    assert not summary.duplicated(["scheme", "metric"]).any()
    assert summary.replicates.eq(9999).all()
    assert summary.p_holm_four_tests.eq(.0004).all()
    assert summary.null_q025.le(summary.null_mean).all()
    assert summary.null_q975.ge(summary.null_mean).all()
    anchor = json.loads((BASE/"04_fig1c_development/summary.json").read_text())
    assert anchor["total_units"] == 1048 and anchor["recurrent_units"] == 323
    rows = []
    for metric, divisor in [("recurrent_units", 1048), ("recurrent_mfad_share", 1)]:
        subset = summary.loc[summary.metric.eq(metric)].set_index("scheme")
        assert len(subset) == 2 and subset.observed.nunique() == 1
        observed = float(subset.observed.iloc[0])
        expected = 323 if metric == "recurrent_units" else anchor["recurrent_mfad"]/anchor["total_mfad"]
        assert np.isclose(observed, expected, atol=1e-13, rtol=0)
        rows.append(dict(metric=metric, series="Observed", value=observed*100/divisor,
                         lower=None, upper=None, divisor=divisor, source_center=observed))
        for scheme, series in [("N1B_paired_city", "Paired-city"), ("N1A_separate_units", "Unit-wise")]:
            row = subset.loc[scheme]
            rows.append(dict(metric=metric, series=series, value=row.null_mean*100/divisor,
                             lower=row.null_q025*100/divisor, upper=row.null_q975*100/divisor,
                             divisor=divisor, source_center=row.null_mean))
    return pd.DataFrame(rows)


def main(export):
    protected = protect()
    values = source_values()
    OUT.mkdir(exist_ok=True)
    contract = dict(status="USER_REQUESTED_FOOTER_CLEANUP_NOT_FROZEN",
        core_conclusion="Recurrence and its MFAD concentration exceed matched random allocation",
        question="Does elevated fire activity repeatedly return to the same landscapes more than expected under N1?",
        archetype="quantitative grid; one axes, two complementary measurements",
        annotation_location="Statistical detail retained in contract/reading note for later caption and Methods, not the graphic footer",
        change="Remove two footer text lines only; expand plot area and lower horizontal legend; scientific mapping unchanged",
        role="Nonrandomness evidence; candidate for the existing Result2 evidence block, no final numbering",
        backend="Python/matplotlib in existing nx workflow",
        dimensions_mm=[90,75], raster_pixels=[2125,1771], dpi=600,
        inputs={name: digest(SOURCE/name) for name in ["null_summary.csv", "null_distributions.csv"]},
        source_anchor_sha256=digest(BASE/"04_fig1c_development/summary.json"),
        mapping="Counts /1048 *100; existing MFAD shares *100; original sources unchanged",
        source_rows=4, displayed_points=6, aggregation="Observed value duplicated across null schemes shown once per metric",
        excluded_observations=0, center="Observed or null mean",
        interval="2.5th–97.5th percentiles of 9999 randomizations; not a confidence interval",
        tests="Four existing one-sided Monte Carlo tests; Holm P=.0004 for each",
        display="0–100% common linear axis; blue diamonds observed; orange circles paired-city primary null; open slate squares unit-wise sensitivity null; horizontal legend",
        hierarchy="Observed salient; two nulls shown together without connecting categorical measurements",
        scope="Matched-allocation nonrandomness; N2 stable-propensity result is separate and retained",
        style_reuse="Style-only inheritance from existing project rcParams; new plot logic",
        journal="Retarget journal not confirmed; project review dimensions, no claim of submission compliance",
        preserve="No new randomization, MFAD/classifier change, raw/holdout reads, existing-figure edits or assembly")
    if (OUT/"figure_contract.json").exists():
        assert json.loads((OUT/"figure_contract.json").read_text(encoding="utf-8")) == contract
    else:
        write_json("figure_contract.json", contract)
    values.to_csv(OUT/"plot_source_values.csv", index=False)
    set_style()
    # Editable vector text and project-sized independent component.
    plt.rcParams.update({"font.family":"Arial", "svg.fonttype":"none", "pdf.fonttype":42})
    fig, ax = plt.subplots(figsize=(90/25.4,75/25.4))
    fig.subplots_adjust(left=.16, right=.97, bottom=.24, top=.80)
    fig.text(.055,.947,"Recurrence exceeds random allocation",fontsize=8.1)
    fig.text(.055,.879,"2003–2022 · 1,048 city–zone units",fontsize=6.8,color="#65717A")
    marks = [("Observed",-.18,"D","#0072B2",4.8),
             ("Paired-city",0,"o","#D89030",2.8),
             ("Unit-wise",.18,"s","#788B98",2.5)]
    geometry = []
    for center, metric in enumerate(["recurrent_units", "recurrent_mfad_share"]):
        for series, offset, marker, color, size in marks:
            row = values.loc[values.metric.eq(metric)&values.series.eq(series)].iloc[0]
            x, y = center+offset, float(row.value)
            if series != "Observed":
                ax.errorbar(x,y,yerr=[[y-row.lower],[row.upper-y]],fmt="none",
                            color=color,elinewidth=1.1,capsize=2.3,capthick=.9,zorder=2)
            ax.plot([x],[y],linestyle="none",marker=marker,markersize=size,
                    markerfacecolor="white" if series=="Unit-wise" else color,
                    markeredgecolor=color,markeredgewidth=.9,zorder=3)
            ax.annotate(f"{y:.1f}%",xy=(x,y),xytext=(0,-6 if series=="Unit-wise" else 7),
                        textcoords="offset points",ha="center",va="top" if series=="Unit-wise" else "bottom",
                        fontsize=6.5,color="#26323B")
            geometry.append(dict(metric=metric,series=series,x=x,y=y,
                                 lower=None if series=="Observed" else float(row.lower),
                                 upper=None if series=="Observed" else float(row.upper)))
    ax.set_xlim(-.48,1.48); ax.set_ylim(0,100)
    ax.set_yticks([0,20,40,60,80,100]); ax.set_ylabel("Share (%)",fontsize=7.2)
    ax.set_xticks([0,1],["Recurrent units\n(% of all units)",
                           "MFAD in recurrent units\n(% of total MFAD)"],fontsize=6.7)
    ax.tick_params(axis="x",length=0,pad=6)
    ax.tick_params(axis="y",length=2.5,width=.6,labelsize=6.5)
    ax.grid(False)
    handles = [Line2D([],[],linestyle="none",marker=m,markersize=4.3,
                      markerfacecolor="white" if n=="Unit-wise" else c,
                      markeredgecolor=c,label=n) for n,_,m,c,s in marks]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.54,.06),ncol=3,
               fontsize=6.4,handlelength=1,handletextpad=.4,columnspacing=1.3)
    fig.canvas.draw()
    layout = audit_layout(fig)
    assert not any(issue.severity == "FAIL" for issue in layout), layout
    fig.savefig(OUT/f"{NAME}.png",dpi=600)
    with Image.open(OUT/f"{NAME}.png") as im:
        assert im.size == (2125,1771)
        im.convert("L").save(OUT/f"{NAME}_grayscale.png",dpi=(600,600))
    exports = {}
    if export:
        require_matplotlib_panel_alignment(fig,json_out=OUT/f"{NAME}.alignment.json",
                                          tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
        fig.savefig(OUT/f"{NAME}.svg")
        fig.savefig(OUT/f"{NAME}.pdf")
        fig.savefig(OUT/f"{NAME}.tiff",dpi=600)
        with fitz.open(OUT/f"{NAME}.pdf") as doc:
            doc[0].get_pixmap(matrix=fitz.Matrix(2,2)).save(OUT/f"{NAME}_pdf_preview.png")
        exports = {ext: digest(OUT/f"{NAME}.{ext}") for ext in ["png","svg","pdf","tiff"]}
    for name, sha in protected.items():
        assert digest(ROOT/name) == sha, name
    write_json("figure_qa.json", dict(status="EXPORTED_AWAITING_FINAL_QA_AND_AUTHOR_REVIEW" if export else "PREVIEW_FOR_MODEL_VISUAL_REVIEW",
        contract_sha256=digest(OUT/"figure_contract.json"),script_sha256=digest(Path(__file__)),
        plot_source_sha256=digest(OUT/"plot_source_values.csv"),points=geometry,
        layout_issues=[dict(severity=i.severity,category=i.category,message=i.message) for i in layout],
        exports=exports,protected_files=protected,protected_files_unchanged=len(protected)))
    plt.close(fig)
    print(f"{'Export' if export else 'Preview'} complete; 6 points / 4 intervals; {len(protected)} protected files unchanged")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--export",action="store_true")
    main(parser.parse_args().export)
