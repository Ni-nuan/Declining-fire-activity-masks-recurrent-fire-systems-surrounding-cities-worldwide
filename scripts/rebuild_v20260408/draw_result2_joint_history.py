"""Visual-only 2B comparison and complete regional companion from verified tables."""

import json

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

from build_result2_history_baseline import ROOT, digest
from draw_result2_temporal_v2 import set_style


SOURCE = ROOT / "outputs/rebuild_v20260408/08_result2_joint_history"
OUT = SOURCE / "visual_v1"
MODELS = [("logistic", "Logistic model", "#347DA2", "o"),
          ("shallow_hgb", "Shallow trees", "#C56A4C", "s")]
REGIONS = [("Australia and New Zealand", "Australia & NZ"),
    ("Central and Southern Asia", "Central & S Asia"),
    ("Eastern and South-Eastern Asia", "E & SE Asia"), ("Europe", "Europe"),
    ("Latin America and the Caribbean", "Latin America & Carib."),
    ("Northern Africa and Western Asia", "N Africa & W Asia"),
    ("Northern America", "N America"), ("Sub-Saharan Africa", "Sub-Saharan Africa")]


def protect():
    provenance = json.loads((SOURCE / "provenance.json").read_text())
    assert json.loads((SOURCE / "independent_verification.json").read_text())["status"] == "PASS"
    files = {ROOT / name: sha for name, sha in provenance["protected_files"].items()}
    files.update({SOURCE / name: sha for name, sha in provenance["outputs"].items()})
    files.update({path: digest(path) for path in SOURCE.iterdir() if path.is_file()})
    for path, sha in files.items():
        assert digest(path) == sha, f"Protected file mismatch: {path}"
    return files


def layout(title, subtitle, left, bottom):
    fig, ax = plt.subplots(figsize=(90/25.4, 75/25.4))
    fig.subplots_adjust(left=left, right=.97, top=.77, bottom=bottom)
    fig.text(.04, .94, title, fontsize=8.1)
    fig.text(.04, .865, subtitle, fontsize=6.2, color="#65717A")
    ax.axvline(0, color="#AEB6BD", linestyle=(0, (3, 3)), linewidth=.8, zorder=0)
    ax.tick_params(axis="x", length=2.5, width=.6)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_xlabel("AUC gain from adding recurrence", fontsize=6.4, labelpad=5)
    return fig, ax


def save(fig, ax, legend, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            assert box.x0 >= -.5 and box.y0 >= -.5 and box.x1 <= fig.bbox.width+.5 and box.y1 <= fig.bbox.height+.5, text.get_text()
    box = legend.get_window_extent(renderer)
    assert not box.overlaps(ax.get_window_extent(renderer))
    label_boxes = [text.get_window_extent(renderer) for text in legend.get_texts()]
    assert not any(a.overlaps(b) for i, a in enumerate(label_boxes) for b in label_boxes[i+1:])
    for text in fig.texts:
        assert not text.get_window_extent(renderer).overlaps(box), text.get_text()
    for extension in ("png", "svg", "pdf", "tiff"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=600)
    plt.close(fig)
    for extension in ("png", "tiff"):
        with Image.open(OUT / f"{name}.{extension}") as raster:
            assert raster.size == (2125, 1771)
    with fitz.open(OUT / f"{name}.pdf") as doc:
        page = doc[0]
        assert "AUC gain from adding recurrence" in page.get_text()
        assert not page.get_images()
        fonts = page.get_fonts(full=True)
        assert fonts and all(len(doc.extract_font(font[0])[3]) > 0 for font in fonts)
        np.testing.assert_allclose([page.rect.width/72*25.4, page.rect.height/72*25.4], [90, 75], atol=.001)
        for suffix, colorspace in (("pdf_preview", fitz.csRGB), ("grayscale", fitz.csGRAY)):
            page.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=colorspace, alpha=False).save(OUT / f"{name}_{suffix}.png")
    assert "<text" in (OUT / f"{name}.svg").read_text()
    return {"name": name, "size_mm": [90, 75], "raster_pixels": [2125, 1771],
        "text_and_legend_bounds": "PASS", "vector_text_fonts_no_images": "PASS",
        "visual_review": "pending", "exports": {extension: digest(OUT / f"{name}.{extension}")
            for extension in ("png", "svg", "pdf", "tiff")}}


def main():
    assert not (OUT / "figure_freeze_manifest.json").exists()
    assert not (SOURCE / "figure_freeze_manifest.json").exists()
    contract = json.loads((OUT / "figure_contract.json").read_text())
    for name, sha in contract["sources"].items():
        assert digest(SOURCE / name) == sha
    protected = protect()
    aggregate = pd.read_csv(SOURCE / "aggregate_estimates.csv")
    folds = pd.read_csv(SOURCE / "fold_estimates.csv")
    assert len(aggregate) == 48 and len(folds) == 52
    regional = folds.loc[folds.scheme.eq("region8")].copy()
    assert len(regional) == 32
    regional.to_csv(OUT / "regional_companion.csv", index=False)
    set_style()
    records, figures = [], []
    fig, ax = layout("What does recurrence add?", "Added to four historical fire measures", .30, .32)
    for i, (family, label, color, marker) in enumerate(MODELS):
        for scheme, shift in (("city5", .13), ("region8", -.13)):
            rows = aggregate.loc[aggregate.outcome.eq("annual") & aggregate.family.eq(family)
                                 & aggregate.scheme.eq(scheme) & aggregate.metric.eq("delta_auc")]
            assert len(rows) == 1
            row = rows.iloc[0]
            y = 1-i+shift
            if scheme == "city5":
                line, = ax.plot([row.lower95, row.upper95], [y, y], color=color, linewidth=1.3)
                np.testing.assert_array_equal(line.get_xdata(), [row.lower95, row.upper95])
            else:
                assert np.isnan(row.lower95) and np.isnan(row.upper95)
            point, = ax.plot([row.estimate], [y], marker=marker, color=color, markersize=3.8,
                            markerfacecolor=color if scheme == "city5" else "white",
                            markeredgewidth=.95, linestyle="none")
            np.testing.assert_array_equal(point.get_xdata(), [row.estimate])
            records.append({"panel": "aggregate", "source_key": row.id, "outcome": "annual",
                "scheme": scheme, "family": family, "region": "all", "n_cities": 524,
                "value": row.estimate, "lower95": row.lower95, "upper95": row.upper95, "y": y})
    ax.set_xlim(*contract["encodings"]["aggregate_xlim"])
    ax.set_ylim(-.5, 1.5)
    ax.set_xticks([-.01, 0, .01, .02, .03, .04, .05])
    ax.set_yticks([1, 0], [model[1] for model in MODELS], fontsize=6.5)
    handles = [Line2D([], [], color="#65717A", marker="o", markerfacecolor=face,
                      linestyle="none", markersize=3.5, label=label)
        for face, label in (("#65717A", "Cities held out"), ("white", "Regions held out"))]
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .065),
                        ncol=2, fontsize=6.1, columnspacing=1.3, handlelength=1.2)
    fig.text(.04, .175, "1,048 units · 524 cities · 8 regions", fontsize=6.1)
    fig.text(.04, .022, "Bars: conditional 95% city intervals", fontsize=6, color="#65717A")
    figures.append(save(fig, ax, legend, "R2_joint_history_increment_DRAFT"))
    fig, ax = layout("Regional differences in added value", "Regions held out, one at a time", .47, .29)
    labels = []
    for i, (region, label) in enumerate(REGIONS):
        data = regional.loc[regional.test_region.eq(region) & regional.outcome.eq("annual")]
        assert len(data) == 2 and data.n_cities.nunique() == 1
        n = int(data.n_cities.iloc[0])
        labels.append(f"{label} ({n})")
        for j, (family, model_label, color, marker) in enumerate(MODELS):
            row = data.loc[data.family.eq(family)].iloc[0]
            y = 7-i+(.13 if j == 0 else -.13)
            point, = ax.plot([row.delta_auc], [y], marker=marker, color=color, markerfacecolor="white",
                            markeredgewidth=.95, markersize=3.2, linestyle="none")
            np.testing.assert_array_equal(point.get_xdata(), [row.delta_auc])
            records.append({"panel": "regional", "source_key": f"region8:{int(row.fold)}:annual:{family}",
                "outcome": "annual", "scheme": "region8", "family": family, "region": region,
                "n_cities": n, "value": row.delta_auc, "lower95": np.nan, "upper95": np.nan, "y": y})
    ax.set_xlim(*contract["encodings"]["regional_xlim"])
    ax.set_ylim(-.6, 7.6)
    ax.set_xticks([-.05, 0, .05, .10])
    ax.set_yticks(np.arange(8)[::-1], labels, fontsize=6)
    handles = [Line2D([], [], color=color, marker=marker, markerfacecolor="white", markersize=3.4,
                      linestyle="none", label=label) for _, label, color, marker in MODELS]
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .065),
                        ncol=2, fontsize=6.1, columnspacing=1.3, handlelength=1.2)
    fig.text(.04, .17, "Numbers in labels = held-out cities", fontsize=6.1)
    fig.text(.04, .022, "Regional estimates shown without intervals", fontsize=6, color="#65717A")
    figures.append(save(fig, ax, legend, "R2_joint_history_regions_DRAFT"))
    assert len(records) == 20
    pd.DataFrame(records).to_csv(OUT / "plot_source_values.csv", index=False)
    assert all(digest(path) == sha for path, sha in protected.items())
    qa = {"status": "EXPORTED_AWAITING_VISUAL_AND_USER_REVIEW_NOT_FROZEN",
        "script_sha256": digest(__file__), "contract_sha256": digest(OUT / "figure_contract.json"),
        "sources": contract["sources"], "artist_centers_checked": 20, "artist_interval_endpoints_checked": 4,
        "all_8_regions_retained": True, "regional_companion_rows_all_outcomes": 32,
        "no_new_model_or_bootstrap_runs": True, "raw_or_holdout_reads": [], "user_approval": "pending",
        "protected_files": {str(path.relative_to(ROOT)): sha for path, sha in protected.items()},
        "plot_source_sha256": digest(OUT / "plot_source_values.csv"),
        "regional_companion_sha256": digest(OUT / "regional_companion.csv"), "figures": figures}
    (OUT / "figure_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps({"status": qa["status"], "protected_files": len(protected), "centers_checked": 20}))


if __name__ == "__main__":
    main()
