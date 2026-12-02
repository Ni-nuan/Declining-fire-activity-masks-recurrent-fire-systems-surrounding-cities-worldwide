"""Draw original-scale matched contrasts; never back-transform log1p effects."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import fitz

from audit_fig1a_readiness import ROOT, digest


OUT = ROOT / "outputs/rebuild_v20260408/05_fig1d_development"


def main():
    if (OUT / "figure_freeze_manifest.json").exists():
        raise ValueError("Frozen Fig.1D requires explicit authorization before redrawing")
    source = OUT / "original_scale_city_control_effects.csv"
    provenance = json.loads((OUT / "provenance.json").read_text(encoding="utf-8"))
    if provenance["years"] != list(range(2003, 2023)) or provenance["holdout_files_opened"] or digest(source) != provenance["effects_sha256"]:
        raise ValueError("Figure input differs from the development-only analysis")
    data = pd.read_csv(source)
    data = data.loc[data.assignment.eq("pair_local_symmetric")].copy()
    if len(data) != 6 or not np.isfinite(data[["percent_difference", "percent_ci_low", "percent_ci_high"]]).all().all():
        raise ValueError("Invalid six-contrast figure source")
    contract = {"status": "DRAFT_FOR_USER_REVIEW_NOT_FROZEN", "backend": "Python",
                "core_question": "How do original-scale mapped-event and event-area densities differ between matched city and control landscapes?",
                "archetype": "quantitative grid", "role": "Original P022/Fig.1D matched comparison",
                "size_mm": [90, 75], "target": "Manuscript review draft; target journal not fixed",
                "evidence": "Six descriptive original-scale ratios with pair-bootstrap intervals; not exponentiated log(1+density) coefficients",
                "source": "original_scale_city_control_effects.csv, pair_local_symmetric rows",
                "denominators": "All landscapes: geometric ring; two pathways: independently mapped pathway area, both sides >=25 km2",
                "statistics": "Ratio of equal-pair arithmetic means minus 1; 5000 whole-pair percentile bootstrap 95% intervals",
                "tests": "BH-adjusted paired-mean difference t tests in source table, separately for two all-landscape and four pathway tests; no significance stars",
                "reviewer_risks": ["Mapped events are not independent ignitions or 5-km/7-day activity units",
                                   "Event area is complete ignition-attributed area, not actual within-ring burning",
                                   "Matched spatial association is not a causal city effect",
                                   "Intervals assume pair clusters; spatial dependence not eliminated by matching"],
                "image_integrity": "Quantitative figure only, no image manipulation or automatic Fig.1 assembly"}
    (OUT / "figure_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 6.5,
                         "xtick.labelsize": 6, "ytick.labelsize": 6.3,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .65, "axes.edgecolor": "#46515B", "text.color": "#26323B",
                         "axes.labelcolor": "#26323B", "xtick.color": "#46515B", "ytick.color": "#46515B",
                         "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False,
                         "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(90 / 25.4, 75 / 25.4))
    fig.subplots_adjust(left=.29, right=.97, bottom=.32, top=.80)
    groups = ["All landscapes", "Cropland", "Open vegetation"]
    series = [("n_events_density", "Mapped-event density", "#79A7C5", "o", .15),
              ("event_area_km2_density", "Event-area density", "#D98C78", "s", -.15)]
    for metric, label, color, marker, offset in series:
        selected = data.loc[data.metric.eq(metric)].set_index("pathway").reindex(groups)
        for y, row in zip([2, 1, 0], selected.itertuples()):
            ax.errorbar(row.percent_difference, y + offset,
                        xerr=[[row.percent_difference - row.percent_ci_low], [row.percent_ci_high - row.percent_difference]],
                        fmt=marker, markersize=3.8, color=color, ecolor=color, elinewidth=1, capsize=2, capthick=.7)
    labels = []
    for group in groups:
        n = int(data.loc[data.pathway.eq(group), "n_pairs"].iloc[0])
        labels.append(f"{group}\n(n = {n} pairs)")
    ax.set_yticks([2, 1, 0], labels)
    ax.set_ylim(-.6, 2.6)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=2.5, width=.6)
    ax.axvline(0, color="#7C8791", linestyle="--", linewidth=.7, zorder=0)
    low = min(0., data.percent_ci_low.min())
    high = max(0., data.percent_ci_high.max())
    pad = max((high - low) * .09, 5.)
    ax.set_xlim(max(-100., low - pad), high + pad)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ticks = ax.get_xticks()
    ax.set_xticks(ticks[(ticks >= ax.get_xlim()[0]) & (ticks <= ax.get_xlim()[1])])
    ax.set_xlabel("City relative to matched control (%)", labelpad=5)
    fig.text(.025, .94, "d", fontsize=9, fontweight="bold")
    fig.text(.12, .94, "City–control contrasts on the original scale", fontsize=7.1)
    fig.text(.12, .875, "2003–2022  ·  4.8–50 km landscapes", fontsize=6.3, color="#68747D")
    handles = [Line2D([], [], color=color, marker=marker, linewidth=1, markersize=3.5, label=label)
               for _, label, color, marker, _ in series]
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.54, .065), ncol=2,
                        fontsize=5.8, handlelength=1.5, handletextpad=.5, columnspacing=1.)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    bounds = [t.get_window_extent(renderer) for t in texts]
    inside = all(b.x0 >= -.5 and b.x1 <= fig.bbox.width + .5 and b.y0 >= -.5 and b.y1 <= fig.bbox.height + .5 for b in bounds)
    legend_bounds = [t.get_window_extent(renderer) for t in legend.get_texts()]
    if not inside or legend_bounds[0].overlaps(legend_bounds[1]):
        clipped = [t.get_text() for t, b in zip(texts, bounds)
                   if b.x0 < -.5 or b.x1 > fig.bbox.width + .5 or b.y0 < -.5 or b.y1 > fig.bbox.height + .5]
        raise ValueError(f"Clipped text {clipped}; legend overlap={legend_bounds[0].overlaps(legend_bounds[1])}")
    stem = OUT / "Fig1D_development_DRAFT"
    for ext in ["png", "svg", "pdf", "tiff"]:
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=600)
    plt.close(fig)
    with fitz.open(stem.with_suffix(".pdf")) as pdf:
        pdf_text = pdf[0].get_text()
        dimensions = [pdf[0].rect.width / 72 * 25.4, pdf[0].rect.height / 72 * 25.4]
    qa = {"backend": "Python", "script_sha256": digest(Path(__file__)), "source_sha256": digest(source),
          "text_within_canvas": inside, "legend_columns": 2, "legend_text_nonoverlap": True,
          "pdf_dimensions_mm": dimensions, "pdf_extractable_text": "Mapped-event density" in pdf_text,
          "editable_svg_text": "<text" in stem.with_suffix(".svg").read_text(encoding="utf-8"),
          "exports": {ext: {"bytes": stem.with_suffix(f".{ext}").stat().st_size,
                            "sha256": digest(stem.with_suffix(f".{ext}"))} for ext in ["png", "svg", "pdf", "tiff"]},
          "visual_inspection": "pending_model_png_review", "user_approval": "pending; not frozen"}
    (OUT / "figure_qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(qa, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
