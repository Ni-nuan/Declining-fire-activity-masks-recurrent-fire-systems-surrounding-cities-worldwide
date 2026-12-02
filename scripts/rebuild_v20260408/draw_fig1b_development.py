"""Draw the original Fig.1B comparison with explicit, distinct denominators."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
import numpy as np
import pandas as pd
import fitz

from audit_fig1a_readiness import ROOT, digest


OUT = ROOT / "outputs/rebuild_v20260408/03_fig1b_development"


def main():
    if (OUT / "figure_freeze_manifest.json").exists():
        raise ValueError("Frozen Fig.1B requires explicit authorization before regeneration")
    source = OUT / "fire_extent_wui_concordance.csv"
    provenance = json.loads((OUT / "provenance.json").read_text(encoding="utf-8"))
    if provenance["years"] != list(range(2003, 2023)) or provenance["holdout_files_opened"]:
        raise ValueError("Figure input must be development-only")
    if provenance["summary_sha256"] != digest(source):
        raise ValueError("Figure source differs from analytical provenance")
    data = pd.read_csv(source)
    values = data[["formal_wui_extent_captured", "band_extent_from_formal_wui"]].to_numpy() * 100
    if values.shape != (3, 2) or not np.isfinite(values).all() or (values < 0).any() or (values > 100).any():
        raise ValueError("Invalid proportions")
    if not np.isclose(values[-1, 0], 100):
        raise ValueError("10-km capture must be exactly 100% by construction")
    contract = {
        "status": "DRAFT_FOR_USER_REVIEW_NOT_FROZEN", "backend": "Python",
        "core_conclusion": "The geometric near-edge bands and mapped WUI describe different fire-source footprints",
        "archetype": "quantitative grid", "role": "Original Result 1 P020 / Fig.1B comparison",
        "dimensions_mm": [90, 75], "target": "Manuscript review draft; target journal not yet fixed",
        "panel_map": "b: two area-weighted ratios for each of three nested bands",
        "evidence_hierarchy": "0–4.8 km comparison is the textual anchor; 0–2.4 and 0–10 show nested context",
        "statistics": "Pooled descriptive ratios, no sampling intervals or hypothesis test; 10-km capture=100% by definition",
        "n_definition": {"cities": 524, "development_fire_seasons": 20,
                         "city_event_links_within10km": int(data.iloc[-1].city_event_links),
                         "unique_events_within10km": int(data.iloc[-1].unique_events)},
        "source_data_sha256": digest(source), "axis": "Linear, zero baseline, 0–112% display headroom",
        "image_integrity": "Quantitative chart, no image processing or assembly",
        "reviewer_risks": ["Distinct denominators", "Full event area classified by ignition, not perimeter overlap",
                           "Static ca.2020 WUI map", "Unknown pixels reported, not silently classified as non-WUI",
                           "Does not establish WUI composition of the full 4.8–50 km recurrence domain"],
        "exports": ["svg", "pdf", "png", "tiff"], "editable_text": True,
    }
    (OUT / "figure_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .65, "axes.edgecolor": "#46515B", "text.color": "#26323B",
        "axes.labelcolor": "#26323B", "xtick.color": "#46515B", "ytick.color": "#46515B",
        "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False,
        "savefig.facecolor": "white", "hatch.linewidth": .45,
    })
    fig, ax = plt.subplots(figsize=(90 / 25.4, 75 / 25.4))
    fig.subplots_adjust(left=.17, right=.97, bottom=.34, top=.84)
    x, width = np.arange(3), .33
    blue = ax.bar(x - width / 2, values[:, 0], width, color="#79A7C5",
                  label="WUI-origin event area\ncaptured within band")
    green = ax.bar(x + width / 2, values[:, 1], width, color="#78A99B", edgecolor="white", hatch="///",
                   label="Band event area originating\nat WUI pixels")
    labels = []
    for bars in (blue, green):
        for bar in bars:
            labels.append(ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2,
                                  f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=6))
    ax.set_xticks(x, ["0–2.4", "0–4.8", "0–10"])
    ax.set_xlabel("Distance from urban-center boundary (km)")
    ax.set_ylabel("Event area (%)")
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(length=2.5, width=.6)
    ax.set_title("Near-edge distance differs from mapped WUI", loc="left", fontsize=7.1, pad=17)
    ax.text(0, 1.035, "2003–2022  ·  524 cities", transform=ax.transAxes, fontsize=6.2, color="#68747D")
    ax.text(-.16, 1.17, "b", transform=ax.transAxes, fontsize=9, fontweight="bold")
    legend = ax.legend(loc="lower center", bbox_to_anchor=(.54, .08), bbox_transform=fig.transFigure,
                       ncol=2, borderaxespad=0, fontsize=6, handlelength=1.6,
                       handletextpad=.5, columnspacing=1.0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    all_text = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    bounds = [t.get_window_extent(renderer) for t in all_text]
    inside = all(b.x0 >= 0 and b.x1 <= fig.bbox.width and b.y0 >= 0 and b.y1 <= fig.bbox.height for b in bounds)
    legend_bounds = [t.get_window_extent(renderer) for t in legend.get_texts()]
    legend_nonoverlap = legend_bounds[0].x1 < legend_bounds[1].x0
    value_bounds = [t.get_window_extent(renderer) for t in labels]
    value_nonoverlap = all(not a.overlaps(b) for i, a in enumerate(value_bounds) for b in value_bounds[i+1:])
    if not (inside and legend_nonoverlap and value_nonoverlap):
        raise ValueError("Text is clipped or labels overlap")
    stem = OUT / "Fig1B_development_DRAFT"
    for extension in ("png", "svg", "pdf", "tiff"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=600)
    plt.close(fig)
    with fitz.open(stem.with_suffix(".pdf")) as pdf:
        pdf_text = pdf[0].get_text()
        pdf_size_mm = [pdf[0].rect.width / 72 * 25.4, pdf[0].rect.height / 72 * 25.4]
    qa = {"backend": "Python", "source_data_sha256": digest(source), "script_sha256": digest(Path(__file__)),
          "plotted_percentages": values.tolist(), "axis_zero_baseline": True,
          "text_within_canvas": bool(inside), "legend_columns": 2, "legend_text_nonoverlap": bool(legend_nonoverlap),
          "bar_label_nonoverlap": bool(value_nonoverlap), "editable_svg_text": "<text" in stem.with_suffix(".svg").read_text(),
          "pdf_extractable_text": all(f"{value:.1f}%" in pdf_text for value in values.ravel()),
          "pdf_dimensions_mm": pdf_size_mm,
          "exports": {ext: {"bytes": stem.with_suffix(f".{ext}").stat().st_size,
                            "sha256": digest(stem.with_suffix(f".{ext}"))} for ext in ("png", "svg", "pdf", "tiff")},
          "visual_inspection": "pending_model_review_of_png"}
    (OUT / "figure_qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(qa, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
