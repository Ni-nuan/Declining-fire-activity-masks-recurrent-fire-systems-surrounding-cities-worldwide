"""Export a standalone discovery map and optional concentration graphic."""

import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.font_manager as font_manager
import numpy as np
import pandas as pd
from shapely.geometry import box
import fitz

from audit_fig1a_readiness import ROOT, digest


OUT = ROOT / "outputs/rebuild_v20260408/04_fig1c_development"
LAND = ROOT / "data/external/world_map/ne_10m_land.shp"
GREEN, GREY, TEXT = "#78A99B", "#C9CFD5", "#26323B"
SIZE_SCALE = .3


def save_figure(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [item for item in fig.findobj(matplotlib.text.Text) if item.get_visible() and item.get_text()]
    bounds = [item.get_window_extent(renderer) for item in texts]
    inside = all(b.x0 >= -.5 and b.x1 <= fig.bbox.width + .5 and b.y0 >= -.5 and b.y1 <= fig.bbox.height + .5 for b in bounds)
    if not inside:
        clipped = [item.get_text() for item, b in zip(texts, bounds)
                   if b.x0 < -.5 or b.x1 > fig.bbox.width + .5 or b.y0 < -.5 or b.y1 > fig.bbox.height + .5]
        raise ValueError(f"Clipped text: {clipped}")
    stem = OUT / name
    for ext in ["png", "svg", "pdf", "tiff"]:
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=600)
    plt.close(fig)
    with fitz.open(stem.with_suffix(".pdf")) as pdf:
        text = pdf[0].get_text()
        dimensions = [pdf[0].rect.width / 72 * 25.4, pdf[0].rect.height / 72 * 25.4]
    return {"text_within_canvas": inside, "dimensions_mm": dimensions, "pdf_text_extractable": bool(text.strip()),
            "editable_svg_text": "<text" in stem.with_suffix(".svg").read_text(encoding="utf-8"),
            "visual_inspection": "pending_model_png_review",
            "exports": {ext: {"bytes": stem.with_suffix(f".{ext}").stat().st_size,
                              "sha256": digest(stem.with_suffix(f".{ext}"))} for ext in ["png", "svg", "pdf", "tiff"]}}


def main():
    if (OUT / "figure_freeze_manifest.json").exists():
        raise ValueError("Fig.1C is frozen; explicit authorization is required before redrawing")
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    provenance = json.loads((OUT / "provenance.json").read_text(encoding="utf-8"))
    if summary["development_years"] != list(range(2003, 2023)) or summary["holdout_files_opened"]:
        raise ValueError("Development-only figure contract violated")
    if digest(OUT / "development_recurrent_city_map.csv") != provenance["city_map_sha256"]:
        raise ValueError("Map source hash mismatch")
    data = pd.read_csv(OUT / "development_recurrent_city_map.csv")
    recurrent = data.loc[data.is_recurrent_system].copy()
    other = data.loc[~data.is_recurrent_system].copy()
    if len(data) != 524 or len(recurrent) != summary["recurrent_cities"]:
        raise ValueError("Unexpected mapped city count")
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 6.5,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "text.color": TEXT,
                         "axes.edgecolor": "#46515B", "axes.labelcolor": TEXT,
                         "xtick.color": "#46515B", "ytick.color": "#46515B", "axes.linewidth": .6,
                         "svg.fonttype": "none", "pdf.fonttype": 42,
                         "legend.frameon": False, "savefig.facecolor": "white"})
    contract = {"status": "DRAFT_FOR_USER_REVIEW_NOT_FROZEN", "backend": "Python",
                "core_conclusion": "A minority of city-zone units repeatedly exceeded contemporaneous peers and carried most cumulative relative deviation",
                "archetype": "asymmetric mixed-modality figure", "target": "Manuscript review draft; target journal not fixed",
                "panel_map": {"c": "Standalone global city map, 90x75 mm",
                              "optional_companion": "Concentration comparison, 90x50 mm; separate asset, not automatically inserted or numbered"},
                "evidence": {"map": "199 of 524 cities, green markers scaled by MFAD of recurrent zones only",
                             "companion": "Recurrent-unit proportion versus share of total cumulative MFAD"},
                "statistics": "Descriptive development-period classification and accounting; no spatial permutation or predictive validation in this module",
                "marker_area_pt2": "0.3 times cumulative MFAD in recurrent zones, no clipping or square-root transform",
                "source_data": ["development_recurrence_units.csv", "development_recurrent_city_map.csv", "summary.json"],
                "image_integrity": "Vector basemap with quantitative point overlays; geographic crop -180..180,-58..82 degrees",
                "reviewer_risks": ["Relative elevation is not nondeclining absolute fire activity",
                                   "MFAD is a unitless ranking, not emissions, risk or area",
                                   "MFAD concentration alone does not establish added predictive value",
                                   "Map does not assert statistically significant clusters; these tests belong to Result 2"],
                "exports": ["png", "svg", "pdf", "tiff"], "assembly": "Separate assets for user manual arrangement"}
    (OUT / "figure_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    land = gpd.read_file(LAND, engine="pyogrio")
    if land.crs != "EPSG:4326":
        land = land.to_crs("EPSG:4326")
    land = gpd.clip(land, box(-180, -58, 180, 82))
    if not (data.lon.between(-180, 180) & data.lat.between(-58, 82)).all():
        raise ValueError("Map crop would omit cohort cities")
    fig, ax = plt.subplots(figsize=(90 / 25.4, 75 / 25.4))
    fig.subplots_adjust(left=.12, right=.985, bottom=.34, top=.82)
    land.plot(ax=ax, color="#F3F5F3", edgecolor="#BFC6C8", linewidth=.22, zorder=0)
    ax.scatter(other.lon, other.lat, s=2.8, color=GREY, alpha=.7, linewidth=0, zorder=1)
    recurrent = recurrent.sort_values("recurrent_zone_cumulative_mfad", ascending=False)
    ax.scatter(recurrent.lon, recurrent.lat, s=recurrent.recurrent_zone_cumulative_mfad * SIZE_SCALE,
               color=GREEN, edgecolor="white", linewidth=.2, alpha=.88, zorder=2)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-58, 82)
    ax.set_aspect("equal")
    ax.set_xticks([-120, -60, 0, 60, 120])
    ax.set_yticks([-40, 0, 40, 80])
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.tick_params(length=2, width=.5)
    fig.text(.025, .94, "c", fontsize=9, fontweight="bold")
    fig.text(.12, .94, "Recurrent fire activity around cities", fontsize=7.5)
    fig.text(.12, .885, f"2003–2022  ·  {summary['recurrent_units']} units in {summary['recurrent_cities']} cities", fontsize=6.4, color="#68747D")
    categories = [Line2D([], [], marker="o", linestyle="", color=GREY, markersize=3,
                         label=f"Other sampled cities ({len(other)})"),
                  Line2D([], [], marker="o", linestyle="", color=GREEN, markersize=3,
                         label=f"Cities with recurrent units ({len(recurrent)})")]
    fig.legend(handles=categories, loc="lower center", bbox_to_anchor=(.54, .16), ncol=2,
               fontsize=5.6, handlelength=.7, columnspacing=1.1, handletextpad=.4)
    size_handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor=GREEN,
                           markeredgecolor="white", markeredgewidth=.2,
                           markersize=np.sqrt(value * SIZE_SCALE), label=str(value)) for value in [25, 75, 150]]
    fig.legend(handles=size_handles, title="Cumulative MFAD in recurrent units", title_fontsize=5.8,
               loc="lower center", bbox_to_anchor=(.54, .015), ncol=3, fontsize=5.8,
               handlelength=1.2, columnspacing=1.8, handletextpad=.6)
    map_qa = save_figure(fig, "Fig1C_development_DRAFT")
    source = pd.DataFrame({"metric": ["City-zone units", "Cumulative MFAD"],
                           "recurrent_share_percent": [summary["recurrent_unit_share"] * 100, summary["recurrent_mfad_share"] * 100]})
    source["other_share_percent"] = 100 - source.recurrent_share_percent
    source.to_csv(OUT / "concentration_source.csv", index=False)
    fig, ax = plt.subplots(figsize=(90 / 25.4, 50 / 25.4))
    fig.subplots_adjust(left=.12, right=.97, bottom=.33, top=.69)
    y = np.array([1, 0])
    ax.barh(y, source.recurrent_share_percent, color=GREEN, height=.44)
    ax.barh(y, source.other_share_percent, left=source.recurrent_share_percent, color=GREY, height=.44)
    for pos, row in zip(y, source.itertuples()):
        ax.text(row.recurrent_share_percent / 2, pos, f"{row.recurrent_share_percent:.1f}%", ha="center", va="center", fontsize=7)
        ax.text(0, pos + .31, row.metric, ha="left", va="bottom", fontsize=6.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(-.45, 1.85)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of development-period total (%)")
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=2, width=.5)
    fig.text(.12, .91, "Recurrent units carry most relative deviation", fontsize=7.1)
    fig.text(.12, .82, f"{summary['recurrent_units']} of {summary['total_units']:,} units  ·  2003–2022", fontsize=6.4, color="#68747D")
    fig.legend(handles=[Patch(color=GREEN, label="Recurrent units"), Patch(color=GREY, label="Other units")],
               loc="lower center", bbox_to_anchor=(.54, .025), ncol=2, fontsize=6, handlelength=1.2, columnspacing=1.3)
    concentration_qa = save_figure(fig, "Fig1C_concentration_companion_DRAFT")
    qa = {"backend": "Python", "script_sha256": digest(Path(__file__)), "map": map_qa,
          "concentration_companion": concentration_qa,
          "mapped_cities": len(data), "recurrent_cities": len(recurrent), "other_cities": len(other),
          "cohort_cities_clipped": False,
          "source_hashes": {name: digest(OUT / name) for name in ["summary.json", "development_recurrent_city_map.csv", "concentration_source.csv"]},
          "basemap_sha256": digest(LAND), "no_statistical_cluster_labels": True,
          "user_approval": "pending; both assets are drafts"}
    (OUT / "figure_qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"mapped_cities": len(data), "recurrent_cities": len(recurrent),
                      "map_text_inside": map_qa["text_within_canvas"], "companion_text_inside": concentration_qa["text_within_canvas"]}, indent=2))


if __name__ == "__main__":
    main()
