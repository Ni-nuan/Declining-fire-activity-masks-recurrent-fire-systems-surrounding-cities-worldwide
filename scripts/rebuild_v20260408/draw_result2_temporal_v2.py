"""Visual-only temporal redesign from checked, unchanged summary tables."""

import argparse
import json
from pathlib import Path

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from audit_fig1a_readiness import ROOT, digest


BASE = ROOT / "outputs/rebuild_v20260408"
SOURCE = BASE / "04_fig1c_development/temporal_increment"
OUT = SOURCE / "visual_v2"
GROUPS = [("Early recurrent", "#347DA2", "o", 340), ("Other", "#C56A4C", "s", 708)]
METRICS = [("extent", "Event area", "km² per 1,000 km²"),
           ("persistence", "Combined event duration", "Event-days per 1,000 km²"),
           ("activity", "5-km × 7-day activity", "Activity units per 1,000 km²")]


def protected_files():
    files = {}
    manifest = ROOT / "docs/review_audit_20261016/result1_freeze_manifest_20261017.json"
    files.update({ROOT / name: value for name, value in json.loads(manifest.read_text())["files"].items()})
    for directory in (SOURCE, BASE / "06_recurrent_ignition_wui"):
        qa_name = "figure_qa.json" if directory == SOURCE else "figure_freeze_manifest.json"
        record = json.loads((directory / qa_name).read_text(encoding="utf-8"))
        if directory == SOURCE:
            for figure in record["figures"]:
                for extension, value in figure["exports"].items():
                    files[directory / f"C_temporal_{figure['component']}_DRAFT.{extension}"] = value
            provenance = json.loads((directory / "provenance.json").read_text())
            files.update({directory / name: value for name, value in provenance["outputs"].items()})
        else:
            for section in ("frozen_figure_exports", "supporting_data_fingerprints"):
                files.update({directory / name: value for name, value in record[section].items()})
    for path, expected in files.items():
        if digest(path) != expected:
            raise ValueError(f"Protected artifact changed: {path.name}")
    return files


def set_style():
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "font.size": 7,
        "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
        "axes.edgecolor": "#46515B", "axes.labelcolor": "#26323B", "text.color": "#26323B",
        "xtick.color": "#46515B", "ytick.color": "#46515B", "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white"})


def shared_layout(fig, axes, title):
    fig.text(.035, .94, title, fontsize=8.5)
    fig.text(.035, .87, "Groups defined in 2003–2012; followed in 2013–2022", fontsize=6.7, color="#65717A")
    for ax in axes:
        ax.set_xlim(2002.5, 2022.5)
        ax.set_xticks([2003, 2008, 2013, 2018, 2022])
        ax.axvline(2012.5, color="#AEB6BD", linewidth=.8, linestyle=":", zorder=0)
        ax.tick_params(length=2.5, width=.6)
    fig.supxlabel("Fire-season year", fontsize=6.7, y=.14)
    handles = [Line2D([], [], color=color, marker=marker, markersize=3, linewidth=1.25,
                     label=f"{group} (n={n})") for group, color, marker, n in GROUPS]
    return fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .035),
                      ncol=2, fontsize=6.5, columnspacing=2.2, handlelength=2.2)


def draw_series(ax, table, group, color, marker, n, value, records, panel, metric, reference):
    rows = table.loc[table.group.eq(group)].sort_values("year")
    if rows.year.tolist() != list(range(2003, 2023)) or not rows.n_units.eq(n).all():
        raise ValueError("Unexpected years or group membership")
    fixed = reference == "Fixed early"
    line, = ax.plot(rows.year, rows[value], color=color, marker=marker, markersize=2.5,
                    linewidth=1.25, linestyle=(0, (4, 2.2)) if fixed else "-",
                    markerfacecolor="white" if fixed else color, markeredgewidth=.85)
    if not (np.array_equal(line.get_xdata(), rows.year.to_numpy()) and
            np.array_equal(line.get_ydata(), rows[value].to_numpy())):
        raise ValueError("Artist/source values differ")
    records.extend({"panel": panel, "metric": metric, "reference": reference, "group": group,
                    "year": int(year), "value": float(number), "n_units": n}
                   for year, number in zip(rows.year, rows[value]))


def save(fig, axes, legend, name, export):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    for text in texts:
        box = text.get_window_extent(renderer)
        if box.x0 < -.5 or box.y0 < -.5 or box.x1 > fig.bbox.width+.5 or box.y1 > fig.bbox.height+.5:
            raise ValueError(f"Clipped text: {text.get_text()}")
    bounds = [t.get_window_extent(renderer) for t in legend.get_texts()]
    if any(a.overlaps(b) for i, a in enumerate(bounds) for b in bounds[i+1:]):
        raise ValueError("Legend labels overlap")
    if any(legend.get_window_extent(renderer).overlaps(ax.get_window_extent(renderer)) for ax in axes):
        raise ValueError("Legend overlaps data area")
    fig.savefig(OUT / f"{name}.png", dpi=600)
    row = {"name": name, "text_within_canvas": True, "legend_nonoverlap": True,
           "size_mm": [183, 75], "axes": len(axes), "visual_review": "pending"}
    if export:
        for extension in ("svg", "pdf", "tiff"):
            fig.savefig(OUT / f"{name}.{extension}", dpi=600)
        with fitz.open(OUT / f"{name}.pdf") as doc:
            row["pdf_size_mm"] = [doc[0].rect.width/72*25.4, doc[0].rect.height/72*25.4]
            row["pdf_text_extractable"] = "Fire-season year" in doc[0].get_text()
            fonts = doc[0].get_fonts(full=True)
            row["pdf_fonts_embedded"] = bool(fonts) and all(len(doc.extract_font(font[0])[3]) > 0 for font in fonts)
            for suffix, colorspace in (("pdf_preview", fitz.csRGB), ("grayscale", fitz.csGRAY)):
                doc[0].get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=colorspace, alpha=False).save(OUT / f"{name}_{suffix}.png")
        row["svg_text_editable"] = "<text" in (OUT / f"{name}.svg").read_text(encoding="utf-8")
        if not all(row[key] for key in ("pdf_text_extractable", "pdf_fonts_embedded", "svg_text_editable")):
            raise ValueError("Vector export failed QA")
    row["exports"] = {extension: digest(OUT / f"{name}.{extension}")
                      for extension in (("png", "svg", "pdf", "tiff") if export else ("png",))}
    plt.close(fig)
    return row


def main(export=False):
    if (OUT / "figure_freeze_manifest.json").exists():
        raise ValueError("v2 temporal visuals frozen; explicit authorization required")
    contract = json.loads((OUT / "figure_contract.json").read_text(encoding="utf-8"))
    for name, expected in contract["sources"].items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"Source changed: {name}")
    protected = protected_files()
    physical = pd.read_csv(SOURCE / "physical_density_trajectories.csv")
    reference = pd.read_csv(SOURCE / "exceedance_trajectories.csv")
    if len(physical) != 120 or len(reference) != 80:
        raise ValueError("Expected all 200 original source points")
    set_style()
    records, checks = [], []
    fig, axes = plt.subplots(1, 3, figsize=(183/25.4, 75/25.4), sharex=True)
    fig.subplots_adjust(left=.08, right=.98, top=.74, bottom=.29, wspace=.5)
    legend = shared_layout(fig, axes, "Three dimensions of fire activity")
    for ax, (metric, title, unit) in zip(axes, METRICS):
        data = physical.loc[physical.metric.eq(metric)]
        for group, color, marker, n in GROUPS:
            draw_series(ax, data, group, color, marker, n, "mean_density", records, "physical", metric, "Not applicable")
        ax.set_title(title, fontsize=7, pad=7, loc="left")
        ax.set_ylabel(unit, labelpad=4)
        ax.set_ylim(0, data.mean_density.max()*1.12)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    checks.append(save(fig, axes, legend, "R2_physical_dimensions_v2_DRAFT", export))
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 75/25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.98, top=.74, bottom=.29, wspace=.18)
    legend = shared_layout(fig, axes, "Activity above annual and fixed references")
    for ax, method, title in zip(axes, ("Annual peers", "Fixed early"), ("Updated each year", "Fixed from 2003–2012")):
        data = reference.loc[reference.reference.eq(method)]
        for group, color, marker, n in GROUPS:
            draw_series(ax, data, group, color, marker, n, "exceedance_percent", records, "reference", "two_of_three", method)
        ax.set_title(title, fontsize=7, pad=7, loc="left")
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Units above reference (%)", labelpad=4)
    checks.append(save(fig, axes, legend, "R2_reference_schemes_v2_DRAFT", export))
    if len(records) != 200:
        raise ValueError("Not all original points were plotted")
    pd.DataFrame(records).to_csv(OUT / "plot_source_values.csv", index=False)
    for path, expected in protected.items():
        if digest(path) != expected:
            raise ValueError(f"Protected artifact modified: {path.name}")
    qa = {"phase": "exported" if export else "preview", "status": "FOR_USER_REVIEW_NOT_FROZEN",
          "script_sha256": digest(Path(__file__)), "contract_sha256": digest(OUT / "figure_contract.json"),
          "source_sha256": contract["sources"], "artist_source_values_checked": 200,
          "source_counts": {"physical": 120, "reference": 80}, "no_data_offsets_or_normalization": True,
          "protected_artifacts_unchanged": len(protected), "figures": checks,
          "new_research_runs": 0, "raw_or_holdout_reads": [], "user_approval": "pending"}
    (OUT / "figure_qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": qa["phase"], "points_checked": 200,
                      "protected_artifacts": len(protected), "user_approval": "pending"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    main(parser.parse_args().export)
