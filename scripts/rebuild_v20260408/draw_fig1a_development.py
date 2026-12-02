"""Draw only the original Fig.1A time-series task from the rebuilt source table."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
import numpy as np
import pandas as pd

from audit_fig1a_readiness import ROOT, digest


OUT = ROOT / "outputs/rebuild_v20260408/02_fig1a_development"


def main():
    if (OUT / "figure_freeze_manifest.json").exists():
        raise ValueError("Fig.1A is frozen; an explicitly approved new revision is required before regeneration")
    provenance = json.loads((OUT / "provenance.json").read_text(encoding="utf-8"))
    if provenance["years"] != list(range(2003, 2023)) or provenance["holdout_files_opened"]:
        raise ValueError("Figure source must be development-only")
    data = pd.read_csv(OUT / "annual_fire_attributes.csv")
    if data["year"].tolist() != list(range(2003, 2023)):
        raise ValueError("Unexpected figure source years")
    columns = ["extent_index", "persistence_index", "activity_index"]
    if not np.allclose(data.loc[0, columns].to_numpy(dtype=float), 100):
        raise ValueError("Incorrect 2003 display baseline")
    y_limits = (70, 130)
    if ((data[columns] < y_limits[0]) | (data[columns] > y_limits[1])).any().any():
        raise ValueError("Figure limits would clip observations; review the display range")
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .65, "axes.edgecolor": "#46515B", "text.color": "#26323B",
        "axes.labelcolor": "#26323B", "xtick.color": "#46515B", "ytick.color": "#46515B",
        "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False,
        "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(90 / 25.4, 75 / 25.4))
    fig.subplots_adjust(left=.17, right=.97, bottom=.34, top=.87)
    series = [
        ("extent_index", "#D98C78", "Mapped fire extent", "o", "-"),
        ("persistence_index", "#79A7C5", "Cumulative duration", "s", "--"),
        ("activity_index", "#78A99B", "5 km × 7-day activity", "^", "-."),
    ]
    for column, color, label, marker, linestyle in series:
        ax.plot(data["year"], data[column], color=color, label=label,
                marker=marker, markersize=2.6, linewidth=1.2, linestyle=linestyle)
    ax.axhline(100, color="#7C8791", linewidth=.6, linestyle=":", zorder=0)
    ax.set_xlim(2002.5, 2022.5)
    ax.set_ylim(*y_limits)
    ax.set_yticks(np.arange(70, 131, 10))
    ax.set_xticks([2003, 2007, 2011, 2015, 2019, 2022])
    ax.tick_params(length=2.5, width=.6)
    ax.set_xlabel("Fire-season year")
    ax.set_ylabel("Index (2003 = 100)")
    ax.set_title("Annual fire activity around cities", loc="left", fontsize=7.5, pad=8)
    ax.text(-.16, 1.11, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")
    legend = ax.legend(loc="lower center", bbox_to_anchor=(.5, .10),
                       bbox_transform=fig.transFigure, ncol=3, borderaxespad=0,
                       fontsize=6, handlelength=1.6, handletextpad=.45, columnspacing=.8)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer)
    label_boxes = [label.get_window_extent(renderer) for label in legend.get_texts()]
    inside = (legend_box.x0 >= fig.bbox.x0 and legend_box.x1 <= fig.bbox.x1 and
              legend_box.y0 >= fig.bbox.y0 and legend_box.y1 <= fig.bbox.y1)
    single_row = np.ptp([box.y0 for box in label_boxes]) < 1
    nonoverlap = all(left.x1 < right.x0 for left, right in zip(label_boxes, label_boxes[1:]))
    if not (inside and single_row and nonoverlap):
        raise ValueError("Horizontal legend is clipped, wrapped or overlapping")
    stem = OUT / "Fig1A_development_DRAFT"
    for suffix in ("png", "svg", "pdf", "tiff"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=600)
    plt.close(fig)
    checks = {
        "data_rows": len(data), "first_year": int(data["year"].min()), "last_year": int(data["year"].max()),
        "y_limits": list(y_limits), "scale": "linear", "observations_clipped": False,
        "display_index_min": float(data[columns].min().min()),
        "display_index_max": float(data[columns].max().max()),
        "legend_columns": 3, "legend_single_row": bool(single_row),
        "legend_within_canvas": bool(inside), "legend_text_nonoverlap": bool(nonoverlap),
        "source_data_sha256": digest(OUT / "annual_fire_attributes.csv"),
        "script_sha256": digest(Path(__file__)), "backend": "Python",
        "editable_svg_text": "<text" in stem.with_suffix(".svg").read_text(encoding="utf-8"),
        "exports_present": {suffix: stem.with_suffix(f".{suffix}").stat().st_size > 0
                            for suffix in ("png", "svg", "pdf", "tiff")},
        "visual_inspection": "pending_model_review_of_png",
    }
    (OUT / "figure_qa.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
