"""Rebuild the submitted composition-panel structure using approved new results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/rebuild_v20260408/12_result3_landscape_composition"
OUT = SOURCE / "visual_v2_original_style"
LEGACY = ROOT / "inputs/checkpoints/legacy_pathway_figure.py"
REFERENCE = ROOT / "inputs/checkpoints/legacy_pathway_style.png"
SOURCE_SHA = "3ae5255b37785ab16d99c10714698f3a0a6c791919fc2d7709e5461fd0fde765"
sys.path.insert(0, __import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
from visual_qa import audit_layout


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    assert digest(SOURCE / "pathway_summary.csv") == SOURCE_SHA
    assert json.loads((SOURCE / "independent_verification.json").read_text(encoding="utf-8"))["status"].startswith("INDEPENDENT_DECIMAL_RECOMPUTATION_PASS")
    protected = json.loads((SOURCE / "provenance.json").read_text(encoding="utf-8"))["protected_files"]
    for path in [*SOURCE.glob("*.*"), *list((SOURCE / "visual_v1").glob("*.*")), LEGACY, REFERENCE]:
        if path.is_file():
            protected[str(path.relative_to(ROOT))] = digest(path)
    for name, expected in protected.items():
        assert digest(ROOT / name) == expected, name
    OUT.mkdir(exist_ok=True)
    assert not (OUT / "figure_freeze_manifest.json").exists()
    with (SOURCE / "pathway_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["pathway"] for r in rows] == ["Cropland-managed", "Open vegetation", "Forest", "Other"]
    write_json("figure_contract.json", dict(status="AUTHOR_REVIEW_PENDING_NOT_FROZEN",
        core_conclusion="Cropland and open vegetation dominate recurrent MFAD",
        role="Main composition panel plus separately saved within-class recurrence companion",
        archetype="Single-axis vertical category bars, matching submitted manuscript Fig3A",
        reuse="Structural adaptation of P45 fig4a; old code not imported or executed",
        reference_sha256=digest(REFERENCE), legacy_script_sha256=digest(LEGACY),
        source_sha256=SOURCE_SHA, size_mm=[90,75], dpi=600,
        mapping={"main":"100 * share_of_recurrent_mfad; n = recurrent units",
                 "companion":"100 * recurrent_fraction_within_pathway; recurrent / all units"},
        exclusions="None; 59 no-event units retained in Other; no category relabeling",
        uncertainty="Fixed-cohort descriptive summaries, no CI or significance test",
        appearance="Original gold/green/blue/grey palette, four spines, light y grid, direct bar-top labels; white export background",
        assembly="Separate editable components; no final Fig3 letters or supplement numbers",
        scope="No new analysis, weather execution, prose or Methods edits; v1 retained but not selected"))
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({"font.family":"Arial", "font.size":7,
        "axes.titlesize":7.8, "axes.labelsize":7, "xtick.labelsize":6.2,
        "ytick.labelsize":6.2, "axes.linewidth":.55, "axes.edgecolor":"#46515B",
        "axes.labelcolor":"#26323B", "text.color":"#26323B", "xtick.color":"#46515B",
        "ytick.color":"#46515B", "svg.fonttype":"none", "pdf.fonttype":42,
        "savefig.facecolor":"white"})
    colors = ["#D6B36C", "#78A99B", "#79A7C5", "#C9CFD5"]
    specs = [
        ("R3_composition_original_style_DRAFT", "share_of_recurrent_mfad",
         "Share of recurrent MFAD (%)", "Cropland and open vegetation dominate"),
        ("R3_within_class_recurrence_companion_DRAFT", "recurrent_fraction_within_pathway",
         "Recurrent units within each class (%)", "Recurrence within landscape classes")]
    mapping = []
    exports = {}
    for name, field, ylabel, title in specs:
        fig, ax = plt.subplots(figsize=(90/25.4,75/25.4))
        fig.subplots_adjust(left=.18, right=.97, bottom=.19, top=.84)
        values = [float(row[field])*100 for row in rows]
        bars = ax.bar(range(4), values, color=colors, width=.62, zorder=3)
        ax.set_xticks(range(4), ["Cropland", "Open\nvegetation", "Forest", "Other"])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0,60)
        ax.set_yticks(range(0,61,10))
        ax.grid(axis="y", color="#E9EDF0", linewidth=.45)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontweight="bold", pad=8)
        for bar, value, row in zip(bars, values, rows):
            count = int(row["recurrent_units"])
            total = int(row["all_units"])
            detail = f"(n={count})" if field == "share_of_recurrent_mfad" else f"({count}/{total})"
            ax.text(bar.get_x()+bar.get_width()/2, value+1.6, f"{value:.1f}%\n{detail}",
                    ha="center", va="bottom", fontsize=6.3, linespacing=1.2)
            assert bar.get_height() == value
            mapping.append(dict(figure=name, pathway=row["pathway"], field=field,
                percent=value, recurrent_units=count, all_units=total))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Keep the two-line labels clear of the original horizontal grid.
        for label in ax.texts:
            for _ in range(3):
                bbox = label.get_window_extent(renderer)
                pad = fig.dpi/72
                crossed = [ax.transData.transform((0, level))[1] for level in range(10,61,10)
                           if bbox.y0-pad <= ax.transData.transform((0, level))[1] <= bbox.y1+pad]
                if not crossed:
                    break
                dy = (max(crossed)+2*pad-bbox.y0)/ax.bbox.height*60
                x, ypos = label.get_position()
                label.set_position((x, ypos+dy))
                fig.canvas.draw()
        for label in fig.findobj(matplotlib.text.Text):
            if label.get_visible() and label.get_text():
                bbox = label.get_window_extent(renderer)
                assert bbox.x0 >= -.5 and bbox.y0 >= -.5 and bbox.x1 <= fig.bbox.width+.5 and bbox.y1 <= fig.bbox.height+.5, label.get_text()
        write_json(f"{name}_layout.json", [str(issue) for issue in audit_layout(fig)])
        fig.savefig(OUT/f"{name}_preview.png", dpi=300)
        if args.export:
            fig.savefig(OUT/f"{name}.png", dpi=600)
            fig.savefig(OUT/f"{name}.svg", dpi=600)
            fig.savefig(OUT/f"{name}.pdf", dpi=600)
            fig.savefig(OUT/f"{name}.tiff", dpi=600)
            for extension in ["png", "tiff"]:
                with Image.open(OUT/f"{name}.{extension}") as image:
                    assert image.size == (2125,1771)
            with fitz.open(OUT/f"{name}.pdf") as document:
                assert not document[0].get_images()
                for font in document[0].get_fonts(full=True):
                    assert document.extract_font(font[0])[3]
                for suffix, colorspace in [("pdf_preview",fitz.csRGB),("grayscale",fitz.csGRAY)]:
                    document[0].get_pixmap(matrix=fitz.Matrix(3,3), colorspace=colorspace, alpha=False).save(OUT/f"{name}_{suffix}.png")
            exports[name] = {ext:digest(OUT/f"{name}.{ext}") for ext in ["png","svg","pdf","tiff"]}
        plt.close(fig)
    write_json("plot_source_values.json", mapping)
    for name, expected in protected.items():
        assert digest(ROOT/name) == expected, name
    write_json("figure_qa.json", dict(status="AWAITING_RENDERED_QA_AND_AUTHOR_REVIEW_NOT_FROZEN" if args.export else "PREVIEW_ONLY",
        script_sha256=digest(Path(__file__)), source_sha256=SOURCE_SHA,
        protected_files=protected, protected_files_unchanged=len(protected),
        exports=exports, mapped_bars=8, human_review="pending"))
    print("Original-style main and companion ready; all protected files unchanged")


if __name__ == "__main__":
    main()
