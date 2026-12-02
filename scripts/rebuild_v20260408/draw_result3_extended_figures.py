"""Review-only 22-season artwork; saved verified summaries, no analysis refits."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd
import fitz
from PIL import Image

from draw_result3_crop_timing import draw as draw_crop

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408"
OUT = BASE / "33_result3_extended_figures/visual_v1_original_style"
SKILL = Path(__import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment
sys.path.insert(0, __import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
from visual_qa import audit_layout

ORDER = ["Cropland-managed", "Open vegetation", "Forest", "Other"]
COLORS = ["#D6B36C", "#78A99B", "#79A7C5", "#C9CFD5", "#46515B"]
LABELS = ["Cropland", "Open vegetation", "Forest", "Other", "Cropland −\nopen vegetation"]
NAMES = ["R3_weather_annual_elevation_2003_2024_DRAFT",
         "R3_weather_mapped_extent_2003_2024_DRAFT",
         "R3_crop_timing_effects_2003_2024_DRAFT",
         "R3_crop_calendar_alignment_2003_2024_DRAFT",
         "R3_spatial_recurrence_spectrum_2003_2024_DRAFT",
         "R3_spatial_scale_checks_2003_2024_DRAFT"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def color(value, gray):
    if not gray:
        return value
    level = float(np.dot(to_rgb(value), [.2126, .7152, .0722]))
    return (level, level, level)


def axes(left=.20, bottom=.22, top=.86):
    fig, ax = plt.subplots(figsize=(90/25.4, 75/25.4))
    fig.subplots_adjust(left=left, right=.97, bottom=bottom, top=top)
    ax.set_axisbelow(True)
    ax.grid(color="#E9EDF0", linewidth=.5)
    ax.tick_params(width=.55, length=2.5)
    return fig, ax


def draw_weather(table, response, gray):
    fig, ax = axes(left=.32)
    ax.grid(False)
    ax.grid(axis="x", color="#E9EDF0", linewidth=.5)
    ax.axvline(0, color="#78848C", linewidth=.7)
    ax.axhline(.35, color="#D4DADE", linewidth=.55)
    for row in table.loc[table.response.eq(response)].itertuples(index=False):
        i = row.row
        y = [4, 3, 2, 1, -.3][i]
        ax.hlines(y, row.ci_envelope_low, row.ci_envelope_high, color="#78848C", linewidth=.8)
        ax.vlines([row.ci_envelope_low, row.ci_envelope_high], y-.065, y+.065, color="#78848C", linewidth=.8)
        ax.hlines(y, row.coefficient_min, row.coefficient_max, color=color(COLORS[i], gray), linewidth=3.4)
        ax.scatter(row.median_coefficient, y, s=23, color=color(COLORS[i], gray),
                   marker=["o", "s", "^", "v", "D"][i], edgecolor="white", linewidth=.4, zorder=4)
    ax.set_yticks([4, 3, 2, 1, -.3], LABELS)
    ax.set_ylim(-.95, 4.6)
    if response == "multi_exceed":
        limits, ticks = (-5.5, 8.5), [-4, -2, 0, 2, 4, 6, 8]
        xlabel = "Annual elevation probability (percentage points)\nper local fire-weather scale"
        title = "Annual fire-activity elevation"
    else:
        limits, ticks = (-.21, .28), [-.2, -.1, 0, .1, .2]
        xlabel = "Change in log(1 + extent / km²)\nper local fire-weather scale"
        title = "Mapped fire extent"
    selected = table.loc[table.response.eq(response)]
    assert selected.ci_envelope_low.min() > limits[0] and selected.ci_envelope_high.max() < limits[1]
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_xlabel(xlabel, fontsize=6.5, labelpad=6)
    ax.set_title(title, fontweight="bold", pad=9)
    ax.tick_params(axis="y", length=0, pad=5)
    return fig


def draw_spectrum(table, checks, gray):
    fig, ax = axes(bottom=.24, top=.78)
    if not checks:
        selected = table.loc[table["mode"].eq("full_source") & table.scale_m.eq(5000)].sort_values("minimum_years")
        for field, label, c, marker, style in [
            ("pooled_allocation_share", "Allocated fire extent", "#B77D3F", "o", "-"),
            ("pooled_cell_share", "Active grid cells", "#687985", "s", "--")]:
            ax.plot(selected.minimum_years, selected[field]*100, color=color(c, gray),
                    marker=marker, markevery=[0, 4, 9, 14, 21], markersize=3,
                    markeredgecolor="white", markeredgewidth=.3, linewidth=1.25, linestyle=style, label=label)
        tenth = selected.loc[selected.minimum_years.eq(10)].iloc[0]
        for field, c, offset in [("pooled_allocation_share", "#B77D3F", 6), ("pooled_cell_share", "#687985", 6)]:
            ax.annotate(f"{100*tenth[field]:.1f}%", (10, 100*tenth[field]), xytext=(7, offset),
                        textcoords="offset points", fontsize=6.5, color=color(c, gray))
        title = "Repeated use of fire-activity cores"
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.59, .90),
                   ncol=2, frameon=False, fontsize=6.2, columnspacing=1, handlelength=1.5)
    else:
        designs = [("full_source", 2500, "2.5 km", "#79A7C5", "s", "--"),
                   ("full_source", 5000, "5 km", "#B77D3F", "o", "-"),
                   ("full_source", 10000, "10 km", "#78A99B", "^", "-."),
                   ("strict_zone", 5000, "5 km, within zone", "#687985", "D", ":")]
        for mode, scale, label, c, marker, style in designs:
            group = table.loc[table["mode"].eq(mode) & table.scale_m.eq(scale)].sort_values("minimum_years")
            assert len(group) == 22, (mode, scale, len(group))
            ax.plot(group.minimum_years, group.pooled_allocation_share*100, label=label,
                    color=color(c, gray), marker=marker, markevery=[3, 8, 13, 18, 21], markersize=2.7,
                    linewidth=1.35 if scale == 5000 and mode == "full_source" else .9,
                    linestyle=style, markeredgecolor="white", markeredgewidth=.3)
        title = "Recurrence across spatial definitions"
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.59, .925),
                   ncol=2, frameon=False, fontsize=6.2, columnspacing=1.5, handlelength=1.8)
    ax.set_xlim(.5, 22.5)
    ax.set_ylim(0, 103)
    ax.set_xticks([1, 5, 10, 15, 20, 22])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Minimum number of fire seasons\nwith activity, 2003–2024", fontsize=6.5, labelpad=6)
    ax.set_ylabel("Share of total (%)", labelpad=5)
    fig.suptitle(title, x=.59, y=.97, va="top", fontsize=7.8, fontweight="bold")
    return fig


def audit(script, args, filename):
    run = subprocess.run([sys.executable, "-X", "utf8", str(SKILL/script), *args], capture_output=True, text=True, encoding="utf-8")
    (OUT/filename).write_text(run.stdout+run.stderr, encoding="utf-8")
    assert run.returncode == 0, run.stdout+run.stderr


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/"figure_freeze_manifest.json").exists()
    folders = ["28_result3_extended_spatial", "30_result3_extended_crop_timing", "32_result3_extended_weather_response"]
    protected = {}
    for folder in folders:
        doc = json.loads((BASE/folder/"delivery_addendum_manifest.json").read_text(encoding="utf-8"))
        protected.update(doc["files"])
        status = json.loads((BASE/folder/"independent_verification.json").read_text())["status"]
        assert status.endswith("INDEPENDENT_VERIFICATION_PASS"), status
    for folder, manifest in [("16_result3_weather_response/visual_v1_original_style", "figure_freeze_manifest.json"),
                             ("18_result3_crop_timing", "analysis_freeze_manifest.json")]:
        path = BASE/folder/manifest
        frozen = json.loads(path.read_text(encoding="utf-8"))
        protected.update(frozen["files"])
        protected[str(path.relative_to(ROOT))] = sha(path)
    for name, expected in protected.items():
        assert sha(ROOT/name) == expected, name
    save_json("figure_contract.json", dict(status="AUTHOR_REVIEW_PENDING_NOT_FROZEN", years=[2003, 2024],
        backend="Python/matplotlib only", size_mm=[90, 75], dpi=600,
        claim="Landscape pathways differ in weather association and harvest timing; prolonged spatial reuse concentrates activity without implying fixed identical burn locations.",
        roles=dict(zip(NAMES, ["Weather main candidate", "Physical corroboration/SI candidate", "Harvest timing main candidate",
            "Descriptive reading companion", "Spatial recurrence main candidate", "Spatial-definition sensitivity/SI candidate"])),
        adaptation="Weather/crop structural reuse of earlier approved plotting style; spatial ordered threshold curves use saved 1..22 summaries, no smoothing or new inference.",
        weather="All500calendar coefficients: median point, full coefficient range, union envelope of conditional95%CI (not pooled/jointCI); direct same-model crop-minus-open contrast. Saved percentage-point coefficients not multiplied again. Four class markers also distinguish grayscale.",
        harvest="Saved pooled event-count support/enrichment and shared5000city-bootstrap95%CI. Between-group contrasts descriptive, not causal. Window/calendar checks reserved for future SI table, not redrawn.",
        spatial="All22thresholds,321units/198cities; allocation is full-event extent allocated by overlap, not unique burned land. Cells denominator is historically active cells. Ordered threshold joins are guides, not continuous/smoothed estimates; no sampling CI or P claim.",
        field_mapping={"weather": "coefficient/ci_low/ci_high -> median,min,max,envelope, no refit",
            "crop": "daily_all/window60/event_count -> saved supports,enrichment,contrasts x100 once",
            "spatial": "period extended -> minimum_years vs pooled_allocation_share/pooled_cell_share x100; mainfull_source5000; SIall4definitions"},
        assembly="Independent components, no assigned Fig3 letters or final SI numbers; do not overwrite accepted artwork.",
        source_and_old_artwork_sha256=protected))
    weather_source = BASE/"32_result3_extended_weather_response"
    slopes = pd.read_csv(weather_source/"pathway_slopes.csv")
    contrasts = pd.read_csv(weather_source/"cropland_open_contrasts.csv")
    rows = []
    for response in ["multi_exceed", "log_extent"]:
        for i, label in enumerate(ORDER+["Cropland-managed minus Open vegetation"]):
            source, field = (slopes, "pathway") if i < 4 else (contrasts, "contrast")
            group = source.loc[source.specification.eq("primary_fwi98") & source.response.eq(response) & source[field].eq(label)]
            assert len(group) == 500 and set(group.scenario) == set(range(500))
            assert group.inference_status.eq("VALID_CONDITIONAL").all()
            rows.append(dict(response=response, row=i, group=label, scenarios=500,
                median_coefficient=group.coefficient.median(), coefficient_min=group.coefficient.min(),
                coefficient_max=group.coefficient.max(), ci_envelope_low=group.ci_low.min(), ci_envelope_high=group.ci_high.max()))
    weather = pd.DataFrame(rows)
    weather.to_csv(OUT/"weather_display_data.csv", index=False)
    crop = pd.read_csv(BASE/"30_result3_extended_crop_timing/calendar_enrichment_summary.csv")
    crop_contrasts = pd.read_csv(BASE/"30_result3_extended_crop_timing/calendar_enrichment_contrasts.csv")
    crop = crop.loc[crop.specification.eq("daily_all") & crop.window_days.eq(60) & crop.strength.eq("event_count")]
    crop_contrasts = crop_contrasts.loc[crop_contrasts.specification.eq("daily_all") & crop_contrasts.window_days.eq(60) & crop_contrasts.strength.eq("event_count")]
    assert len(crop) == 3 and len(crop_contrasts) == 2
    crop.to_csv(OUT/"crop_display_data.csv", index=False)
    crop_contrasts.to_csv(OUT/"crop_display_contrasts.csv", index=False)
    frequency = pd.read_csv(BASE/"28_result3_extended_spatial/frequency_summary.csv")
    frequency = frequency.loc[frequency.period.eq("extended")].copy()
    assert len(frequency) == 88 and frequency.units.eq(321).all() and frequency.seasons.eq(22).all()
    for _, group in frequency.groupby(["mode", "scale_m"]):
        assert set(group.minimum_years) == set(range(1, 23))
        for field in ["pooled_allocation_share", "pooled_cell_share"]:
            assert group[field].between(0, 1).all()
            assert (np.diff(group.sort_values("minimum_years")[field]) <= 1e-12).all()
    frequency.to_csv(OUT/"spatial_display_data.csv", index=False)
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 7.8, "axes.labelsize": 7,
        "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "axes.linewidth": .55, "axes.edgecolor": "#46515B",
        "axes.labelcolor": "#26323B", "text.color": "#26323B", "xtick.color": "#46515B", "ytick.color": "#46515B",
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white"})
    audit("validate_figure.py", [str(Path(__file__))], "source_preflight.txt")
    exports, layouts = {}, {}
    for i, name in enumerate(NAMES):
        def draw(gray=False):
            if i < 2:
                return draw_weather(weather, ["multi_exceed", "log_extent"][i], gray)
            if i < 4:
                return draw_crop([1, 0][i-2], crop, crop_contrasts, gray=gray)
            return draw_spectrum(frequency, checks=i == 5, gray=gray)
        fig = draw()
        fig.canvas.draw()
        ax = fig.axes[0]
        geometry = dict(lines=[dict(x=np.asarray(line.get_xdata(), dtype=float).tolist(),
                                    y=np.asarray(line.get_ydata(), dtype=float).tolist()) for line in ax.lines],
            collections=[dict(kind=type(item).__name__,
                offsets=np.asarray(item.get_offsets(), dtype=float).tolist(),
                segments=[np.asarray(segment, dtype=float).tolist() for segment in item.get_segments()]
                    if hasattr(item, "get_segments") else []) for item in ax.collections])
        save_json(f"{name}.artist_geometry.json", geometry)
        layouts[name] = [str(x) for x in audit_layout(fig)]
        require_matplotlib_panel_alignment(fig, json_out=OUT/f"{name}.alignment.json", tolerance_pt=1.5, strict=True)
        fig.savefig(OUT/f"{name}.reading_preview.png", dpi=300, facecolor="white")
        fig.savefig(OUT/f"{name}.svg", facecolor="white")
        fig.savefig(OUT/f"{name}.pdf", facecolor="white")
        fig.savefig(OUT/f"{name}.png", dpi=600, facecolor="white")
        fig.savefig(OUT/f"{name}.tiff", dpi=600, facecolor="white")
        plt.close(fig)
        gray = draw(gray=True)
        gray.savefig(OUT/f"{name}.grayscale_preview.png", dpi=300, facecolor="white")
        plt.close(gray)
        audit("audit_pdf_text.py", [str(OUT/f"{name}.pdf"), "--min-pt", "6", "--json"], f"{name}.text-audit.json")
        audit("audit_figure_collisions.py", [str(OUT/f"{name}.pdf"), "--json-out", str(OUT/f"{name}.collision.json")], f"{name}.collision-audit.txt")
        with fitz.open(OUT/f"{name}.pdf") as doc:
            assert len(doc) == 1 and not doc[0].get_images()
            assert abs(doc[0].rect.width*25.4/72-90) < .01 and abs(doc[0].rect.height*25.4/72-75) < .01
        for suffix in ["svg", "pdf", "png", "tiff", "reading_preview.png", "grayscale_preview.png"]:
            path = OUT/f"{name}.{suffix}"
            exports[path.name] = sha(path)
            if suffix in ["png", "tiff"]:
                with Image.open(path) as im:
                    assert im.size == (2125, 1771)
        print(f"Rendered and PDF-audited {name}", flush=True)
    for name, expected in protected.items():
        assert sha(ROOT/name) == expected, name
    save_json("figure_qa.json", dict(status="AUTOMATED_CHECKS_PASS_VISUAL_AND_AUTHOR_REVIEW_PENDING",
        exports=exports, layout=layouts, protected_files_unchanged=len(protected), script_sha256=sha(Path(__file__)),
        alignment="Independent single-axis components; NOT APPLICABLE, no final assembly"))


if __name__ == "__main__":
    main()
