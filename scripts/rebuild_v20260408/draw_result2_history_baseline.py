"""Single approved point-interval component; no scientific recomputation."""

import json

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from build_result2_history_baseline import ROOT, OUT, SCORES, digest
from draw_result2_temporal_v2 import set_style


def main():
    assert not (OUT / "figure_freeze_manifest.json").exists()
    verification = json.loads((OUT / "independent_verification.json").read_text())
    assert verification["status"] == "PASS"
    provenance = json.loads((OUT / "provenance.json").read_text())
    for name, sha in provenance["outputs"].items():
        assert digest(OUT / name) == sha
    contract = json.loads((OUT / "figure_contract.json").read_text())
    assert contract["size_mm"] == [90, 75]
    table = pd.read_csv(OUT / "estimates.csv")
    source = table.loc[table.kind.eq("auc") & table.outcome.eq("annual")].set_index("score").loc[SCORES].reset_index()
    source["label"] = ["Recurrence", "Mean area", "Mean event-days", "Mean activity", "Years with fire"]
    source["y"] = np.arange(5)[::-1]
    source.to_csv(OUT / "plot_source_values.csv", index=False)
    set_style()
    fig, ax = plt.subplots(figsize=(90/25.4, 75/25.4))
    fig.subplots_adjust(left=.34, right=.96, bottom=.24, top=.77)
    fig.text(.04, .94, "Identifying later recurrent landscapes", fontsize=7.8)
    fig.text(.04, .865, "2003–2012 scores → 2013–2022 recurrence", fontsize=6.2, color="#65717A")
    for row in source.itertuples():
        color = "#347DA2" if row.score == "R" else "#65717A"
        line, = ax.plot([row.lower95, row.upper95], [row.y, row.y], color=color, linewidth=1.3,
                        solid_capstyle="butt")
        point, = ax.plot([row.estimate], [row.y], marker="o" if row.score == "R" else "s",
                        color=color, markersize=3.4, linestyle="none")
        np.testing.assert_array_equal(line.get_xdata(), [row.lower95, row.upper95])
        np.testing.assert_array_equal(point.get_xdata(), [row.estimate])
    ax.axvline(.5, linestyle=(0, (3, 3)), color="#AEB6BD", linewidth=.75, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(-.6, 4.6)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks(source.y, source.label, fontsize=6.5)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=2.5, width=.6)
    ax.set_xlabel("Discrimination (AUC)", fontsize=6.5, labelpad=5)
    fig.text(.04, .105, "1,048 city-zone units · 524 cities", fontsize=6.1)
    fig.text(.04, .045, "Bars: 95% city-bootstrap intervals", fontsize=6.1, color="#65717A")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            assert box.x0 >= -.5 and box.y0 >= -.5 and box.x1 <= fig.bbox.width+.5 and box.y1 <= fig.bbox.height+.5, text.get_text()
    name = "R2_history_comparison_DRAFT"
    for extension in ("png", "svg", "pdf", "tiff"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=600)
    plt.close(fig)
    for extension in ("png", "tiff"):
        with Image.open(OUT / f"{name}.{extension}") as raster:
            assert raster.size == (2125, 1771)
    with fitz.open(OUT / f"{name}.pdf") as doc:
        page = doc[0]
        assert "Discrimination (AUC)" in page.get_text()
        assert not page.get_images()
        assert all(len(doc.extract_font(font[0])[3]) > 0 for font in page.get_fonts(full=True))
        np.testing.assert_allclose([page.rect.width/72*25.4, page.rect.height/72*25.4], [90, 75], atol=.001)
        for suffix, cs in (("pdf_preview", fitz.csRGB), ("grayscale", fitz.csGRAY)):
            page.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=cs, alpha=False).save(OUT / f"{name}_{suffix}.png")
    assert "<text" in (OUT / f"{name}.svg").read_text()
    assert all(digest(ROOT / path) == sha for path, sha in provenance["protected_files"].items())
    qa = {"status": "EXPORTED_AWAITING_VISUAL_AND_USER_REVIEW_NOT_FROZEN",
        "script_sha256": digest(__file__), "figure_contract_sha256": digest(OUT / "figure_contract.json"),
        "source_sha256": digest(OUT / "estimates.csv"), "plot_source_sha256": digest(OUT / "plot_source_values.csv"),
        "size_mm": [90, 75], "raster_pixels": [2125, 1771], "source_artist_values": "PASS, 5 centers and 10 endpoints",
        "canvas_bounds": "PASS", "pdf_editable_text_embedded_fonts_no_images": "PASS",
        "svg_editable_text": True, "zero_to_one_axis": True,
        "visual_review": "pending", "user_approval": "pending",
        "exports": {extension: digest(OUT / f"{name}.{extension}") for extension in ("png", "svg", "pdf", "tiff")}}
    (OUT / "figure_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps(qa))


if __name__ == "__main__":
    main()
