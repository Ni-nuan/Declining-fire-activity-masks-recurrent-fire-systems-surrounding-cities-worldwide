"""Two supplementary candidates from verified recent-period estimates; style-only inheritance."""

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

from audit_fig1a_readiness import ROOT, digest

SKILL = Path(__import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

SOURCE = ROOT / "outputs/rebuild_v20260408/20_result2_recent_holdout"
OUT = SOURCE / "visual_v1_original_style"
SIZE_MM = (90, 75)
PERIODS = [("2023", "2023", "o", .19), ("2024", "2024", "s", 0),
           ("mean_2023_2024", "Two-year mean", "D", -.19)]


def style():
    plt.rcParams.update({"font.family": "Arial", "font.size": 7,
        "axes.labelsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
        "axes.edgecolor": "#46515B", "axes.labelcolor": "#26323B", "text.color": "#26323B",
        "xtick.color": "#46515B", "ytick.color": "#46515B", "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white"})


def canvas(title, subtitle, left):
    fig, ax = plt.subplots(figsize=(SIZE_MM[0]/25.4, SIZE_MM[1]/25.4))
    fig.subplots_adjust(left=left, right=.96, bottom=.27, top=.78)
    fig.text(.04, .94, title, fontsize=8)
    fig.text(.04, .865, subtitle, fontsize=6.3, color="#65717A")
    ax.tick_params(axis="x", length=2.5, width=.6)
    ax.tick_params(axis="y", length=0, pad=5)
    return fig, ax


def interval(ax, row, y, color, marker, scale=1, fill=True):
    values = np.array([row.estimate, row.ci_low, row.ci_high])*scale
    assert np.isfinite(values).all() and values[1] <= values[0] <= values[2]
    line, = ax.plot(values[1:], [y,y], color=color, linewidth=1.2, solid_capstyle="butt")
    point, = ax.plot(values[:1], [y], marker=marker, color=color, markersize=3.7,
                    markerfacecolor=color if fill else "white", markeredgewidth=.9, linestyle="none")
    np.testing.assert_array_equal(line.get_xdata(), values[1:])
    np.testing.assert_array_equal(point.get_xdata(), values[:1])


def export(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            assert box.x0 >= -.5 and box.y0 >= -.5 and box.x1 <= fig.bbox.width+.5 and box.y1 <= fig.bbox.height+.5, text.get_text()
    require_matplotlib_panel_alignment(fig, json_out=str(OUT/f"{name}.alignment.json"),
        overlay_svg=str(OUT/f"{name}.alignment.svg"), tolerance_pt=1.5, strict=True)
    for ext in ("svg", "pdf", "png", "tiff"):
        fig.savefig(OUT/f"{name}.{ext}", dpi=600)
    plt.close(fig)
    for ext in ("png", "tiff"):
        with Image.open(OUT/f"{name}.{ext}") as img:
            assert img.size == (2125, 1771)
    with fitz.open(OUT/f"{name}.pdf") as doc:
        page = doc[0]
        assert not page.get_images()
        assert all(len(doc.extract_font(font[0])[3]) for font in page.get_fonts(full=True))
        np.testing.assert_allclose([page.rect.width/72*25.4,page.rect.height/72*25.4], SIZE_MM, atol=.001)
        page.get_pixmap(dpi=300, alpha=False).save(OUT/f"{name}_preview.png")
        page.get_pixmap(dpi=300, colorspace=fitz.csGRAY, alpha=False).save(OUT/f"{name}_grayscale.png")
    assert "<text" in (OUT/f"{name}.svg").read_text(encoding="utf-8")
    return {"name": name, "exports": {ext: digest(OUT/f"{name}.{ext}") for ext in ("svg","pdf","png","tiff")},
        "editable_vector_text": True, "embedded_fonts": True, "size_mm": list(SIZE_MM), "raster_pixels": [2125,1771],
        "alignment": "NOT APPLICABLE: one axis per independent component", "assistant_visual_review": "pending"}


def main():
    verification = json.loads((SOURCE/"independent_verification.json").read_text(encoding="utf-8"))
    assert verification["status"] == "PASS"
    assert not (OUT/"figure_qa.json").exists(), "Existing exports require an explicit visual revision"
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(SOURCE/"recent_estimates.csv")
    contract = {"status": "SUPPLEMENTARY_CANDIDATES_NOT_FINAL_NUMBERING", "backend": "python/nx", "archetype": "quantitative grid",
        "question": "Does long-record identification retain recent-period persistence and information beyond historical fire amounts?",
        "components": {"R2_recent_elevation_DRAFT": "Fixed recurrent and other groups: recent annual relative elevation",
                       "R2_recent_added_information_DRAFT": "Paired AUC gain from adding recurrence to four historical measures"},
        "source_sha256": digest(SOURCE/"recent_estimates.csv"), "verification_sha256": digest(SOURCE/"independent_verification.json"),
        "periods": [p[0] for p in PERIODS], "size_mm": list(SIZE_MM), "raster_dpi": 600,
        "interval": "Nominal paired city-bootstrap percentile 95%, fixed models; two-year mean is arithmetic mean of annual statistics",
        "reuse_level": "Style-only inheritance of palette, Arial typography, marks and component dimensions; statistical mapping authored for this test",
        "not_claimed": ["absolute activity increased", "all 2025 seasons complete", "independent input product", "global calibrated forecast"],
        "source_mapping": "estimate -> point; ci_low/ci_high -> horizontal bar; period -> row or marker; model/group -> color; no new analysis"}
    (OUT/"figure_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    style()
    sources, figures = [], []
    fig, ax = canvas("Recent activity remained elevated", "Groups identified using 2003–2022 records", .22)
    groups = [("Recurrent", "Recurrent systems", "#347DA2", "o", .12),
              ("Other", "Other landscapes", "#C56A4C", "s", -.12)]
    for i, (period, label, _, _) in enumerate(PERIODS):
        for group, _, color, marker, shift in groups:
            row = table.loc[table.period.eq(period) & table.kind.eq("elevation_rate") & table.target.eq("annual") & table.name.eq(group)].iloc[0]
            interval(ax, row, 2-i+shift, color, marker, 100)
            sources.append({"component": "elevation", **row.to_dict(), "y": 2-i+shift, "scale": 100})
    ax.set_yticks([2,1,0], ["2023", "2024", "Two-year\nmean"])
    ax.set_ylim(-.55,2.55)
    ax.set_xlim(0,100)
    ax.set_xticks([0,25,50,75,100])
    ax.set_xlabel("Units with elevated annual activity (%)", labelpad=6)
    handles = [Line2D([],[], marker=m, color=c, linestyle="none", markersize=3.6, label=label) for _, label, c, m, _ in groups]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.07), ncol=2, fontsize=6.3, columnspacing=1.3, handlelength=1)
    figures.append(export(fig,"R2_recent_elevation_DRAFT"))
    fig, ax = canvas("Recurrence added recent information", "Beyond four historical fire measures", .33)
    families = [("logistic", "Logistic\nmodel", "#347DA2"), ("shallow_hgb", "Shallow\ntrees", "#C56A4C")]
    for i, (family, _, color) in enumerate(families):
        for period, _, marker, shift in PERIODS:
            row = table.loc[table.period.eq(period) & table.kind.eq("joint") & table.target.eq(family) & table.name.eq("M1-M0")].iloc[0]
            interval(ax, row, 1-i+shift, color, marker, fill=period.startswith("mean"))
            sources.append({"component": "added_information", **row.to_dict(), "y": 1-i+shift, "scale": 1})
    ax.axvline(0, color="#AEB6BD", linewidth=.8, linestyle=(0,(3,3)), zorder=0)
    ax.set_xlim(-.003,.04)
    ax.set_xticks([0,.01,.02,.03,.04], ["0","0.01","0.02","0.03","0.04"])
    ax.set_yticks([1,0], [f[1] for f in families])
    ax.set_ylim(-.5,1.5)
    ax.set_xlabel("AUC gain from adding recurrence", labelpad=6)
    handles = [Line2D([],[], marker=marker, color="#65717A", markerfacecolor="#65717A" if period.startswith("mean") else "white",
        linestyle="none", markersize=3.5, label=label) for period, label, marker, _ in PERIODS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.07), ncol=3, fontsize=6.3, columnspacing=1.1, handlelength=1)
    figures.append(export(fig,"R2_recent_added_information_DRAFT"))
    pd.DataFrame(sources).to_csv(OUT/"plot_source_values.csv", index=False)
    qa = {"status": "EXPORTED_PDF_QA_AND_AUTHOR_REVIEW_PENDING", "script_sha256": digest(Path(__file__)),
        "source_artist_values": "PASS: all12points and24intervalends checked", "figures": figures,
        "contract_sha256": digest(OUT/"figure_contract.json"), "plot_source_sha256": digest(OUT/"plot_source_values.csv"),
        "user_approval": "pending", "final_numbering": "deferred"}
    (OUT/"figure_qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(qa, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
