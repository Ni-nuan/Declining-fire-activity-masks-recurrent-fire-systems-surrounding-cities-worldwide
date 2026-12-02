"""Supplementary spatial distributions from verified 22-season unit summaries."""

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

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"outputs/rebuild_v20260408"
SOURCE = BASE/"28_result3_extended_spatial"
OUT = BASE/"34_result3_spatial_dynamics_figures/visual_v1_original_style"
SKILL = Path(__import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment
sys.path.insert(0, __import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
from visual_qa import audit_layout

FIELDS = ["early_late_jaccard", "fixed_length_early_late_jaccard", "extent_weighted_longest_run", "median_consecutive_geodesic_km"]
NAMES = ["R3_spatial_early_late_overlap_2003_2024_DRAFT", "R3_spatial_consecutive_activity_2003_2024_DRAFT",
         "R3_spatial_centroid_shift_2003_2024_DRAFT"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def ecdf(values, end):
    ordered, counts = np.unique(values, return_counts=True)
    assert len(values) == 321 and np.isfinite(values).all() and ordered[0] > 0 and ordered[-1] < end
    return np.r_[0, ordered, end], np.r_[0, counts.cumsum()/len(values)*100, 100]


def draw(table, kind, gray=False):
    fig, ax = plt.subplots(figsize=(90/25.4, 75/25.4))
    fig.subplots_adjust(left=.21, right=.97, bottom=.23, top=.81 if kind == 0 else .86)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E9EDF0", linewidth=.5)
    columns = FIELDS[:2] if kind == 0 else [FIELDS[kind+1]]
    end = 100 if kind == 0 else 22 if kind == 1 else float(10*np.ceil(table[columns[0]].max()/10))
    for i, field in enumerate(columns):
        values = table[field].to_numpy()*(100 if kind == 0 else 1)
        x, y = ecdf(values, end)
        c = ["#B77D3F", "#6B96B5"][i]
        if gray:
            level = float(np.dot(to_rgb(c), [.2126, .7152, .0722]))
            c = (level, level, level)
        ax.step(x, y, where="post", color=c, linewidth=1.3 if i == 0 else 1.,
                linestyle="-" if i == 0 else "--", label=["11 + 11 seasons", "10 + 10 seasons"][i])
        middle = float(np.median(values))
        yy = float(np.mean(values <= middle)*100)
        ax.scatter(middle, yy, marker="o" if i == 0 else "s", s=20, color=c,
                   edgecolor="white", linewidth=.4, zorder=4)
        if i == 0:
            label = f"Median {middle:.1f}%" if kind == 0 else f"Median {middle:.2f} seasons" if kind == 1 else f"Median {middle:.2f} km"
            ax.annotate(label, (middle, yy), xytext=(8, -16), textcoords="offset points", fontsize=6.5, color=c)
    if kind == 0:
        title, xlabel = "Overlap of early and late activity", "Early–late active-cell overlap (%)"
        ax.set_xticks([0, 25, 50, 75, 100])
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.59, .925), ncol=2,
                   frameon=False, fontsize=6.2, handlelength=1.8, columnspacing=1.2)
        fig.suptitle(title, x=.59, y=.97, va="top", fontsize=7.8, fontweight="bold")
    elif kind == 1:
        title, xlabel = "Consecutive activity within landscapes", "Extent-weighted longest run\n(consecutive fire seasons)"
        ax.set_xticks([0, 5, 10, 15, 20, 22])
        ax.set_title(title, fontsize=7.8, fontweight="bold", pad=9)
    else:
        title, xlabel = "Year-to-year activity-center shifts", "Median shift between consecutive fire seasons\n(km)"
        ax.set_xticks(np.arange(0, end+1, 20))
        ax.set_title(title, fontsize=7.8, fontweight="bold", pad=9)
    ax.set_xlim(0, end)
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel(xlabel, fontsize=6.5, labelpad=6)
    ax.set_ylabel("Landscapes at or below value (%)", fontsize=6.5, labelpad=5)
    ax.tick_params(width=.55, length=2.5)
    fig.canvas.draw()
    return fig


def audit(script, args, report):
    run = subprocess.run([sys.executable, "-X", "utf8", str(SKILL/script), *args], capture_output=True, text=True, encoding="utf-8")
    (OUT/report).write_text(run.stdout+run.stderr, encoding="utf-8")
    assert run.returncode == 0, run.stdout+run.stderr


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/"figure_freeze_manifest.json").exists()
    protected = {}
    for path in [SOURCE/"delivery_addendum_manifest.json", BASE/"33_result3_extended_figures/delivery_manifest.json"]:
        doc = json.loads(path.read_text(encoding="utf-8"))
        protected.update(doc["files"])
        protected[str(path.relative_to(ROOT))] = sha(path)
    assert json.loads((SOURCE/"independent_verification.json").read_text())["status"] == "EXTENDED_SPATIAL_INDEPENDENT_VERIFICATION_PASS"
    for rel, expected in protected.items():
        assert sha(ROOT/rel) == expected, rel
    save("figure_contract.json", dict(status="AUTHOR_REVIEW_PENDING_NOT_FROZEN", backend="Python/matplotlib", size_mm=[90, 75], dpi=600,
        claim="Recurrent landscapes contain repeatedly used local activity cores alongside incomplete early-late overlap and year-to-year redistribution.",
        roles=dict(zip(NAMES, ["Supplementary overlap distribution and equal-length-window companion", "Supplementary consecutive-run distribution", "Supplementary activity-center displacement distribution"])),
        data="Fixed321units/198cities; primaryfull_source5km,2003–2024. Allunitsretained, equal-unit ECDF; no newgeometry/events/models/null-tests.",
        ecdf="x=saved unit metric; y=100*number of units <=x /321; exact steps, no smoothing, no inferential CI. Median dot at empirical cumulative fraction, not forced50%.",
        field_mapping={FIELDS[0]: "100*intersection/union of early2003–13 andlate2014–24 activecellsets",
            FIELDS[1]: "100*intersection/union,2003–12 vs2015–24; middle2013–14 not used in this equal10+10window companion",
            FIELDS[2]: "Per-cell maximum consecutive run, then withinunit cumulative-allocation-weighted mean; fractional season units, not one cell's run or continuous burning",
            FIELDS[3]: "Withinunit median WGS84 geodesic distance between allocation-weighted grid-center centroids in consecutive active fire seasons; gapped-year pairs excluded from this metric by original definition"},
        caveats="Incomplete overlap is not relocation fraction or causation. Activity-center shift is not tracking individual fire travel. No greater-concentration-than-nonrecurrent claim. Higher repeat threshold remains descriptive.",
        style="Style-only inheritance from prior approved components; independent90x75mm assets, no finalletters/Snumbers/composite",
        source_and_prior_artwork_sha256=protected))
    data = pd.read_csv(SOURCE/"unit_metrics.csv")
    assert len(data) == 2568
    extended = data.loc[data.period.eq("extended")]
    assert len(extended) == 1284
    main = extended.loc[extended["mode"].eq("full_source") & extended.scale_m.eq(5000)].sort_values(["city_id", "zone"]).reset_index(drop=True)
    assert len(main) == 321 and main.city_id.nunique() == 198 and not main.duplicated(["city_id", "zone"]).any()
    assert np.isfinite(main[FIELDS]).all().all() and main.consecutive_pairs.gt(0).all()
    main.to_csv(OUT/"figure_source_unit_metrics.csv", index=False)
    rows = []
    for key, group in extended.groupby(["mode", "scale_m"], sort=True):
        assert len(group) == 321
        for field in FIELDS:
            values = group[field].to_numpy()*(100 if "jaccard" in field else 1)
            assert np.isfinite(values).all()
            rows.append(dict(mode=key[0], scale_m=int(key[1]), metric=field, units=len(values), cities=group.city_id.nunique(),
                minimum=float(values.min()), q25=float(np.quantile(values, .25)), median=float(np.median(values)),
                q75=float(np.quantile(values, .75)), maximum=float(values.max())))
    pd.DataFrame(rows).to_csv(OUT/"spatial_summary_for_supplementary_table.csv", index=False)
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.8,
        "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "axes.linewidth": .55, "axes.edgecolor": "#46515B",
        "axes.labelcolor": "#26323B", "text.color": "#26323B", "xtick.color": "#46515B", "ytick.color": "#46515B",
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white"})
    audit("validate_figure.py", [str(Path(__file__))], "source_preflight.txt")
    layouts = {}
    for kind, name in enumerate(NAMES):
        fig = draw(main, kind)
        ax = fig.axes[0]
        save(f"{name}.artist_geometry.json", dict(lines=[dict(x=np.asarray(line.get_xdata()).tolist(), y=np.asarray(line.get_ydata()).tolist()) for line in ax.lines],
            medians=[np.asarray(item.get_offsets()).tolist() for item in ax.collections]))
        layouts[name] = [str(item) for item in audit_layout(fig)]
        require_matplotlib_panel_alignment(fig, json_out=OUT/f"{name}.alignment.json", tolerance_pt=1.5, strict=True)
        fig.savefig(OUT/f"{name}.reading_preview.png", dpi=300, facecolor="white")
        fig.savefig(OUT/f"{name}.svg", facecolor="white")
        fig.savefig(OUT/f"{name}.pdf", facecolor="white")
        fig.savefig(OUT/f"{name}.png", dpi=600, facecolor="white")
        fig.savefig(OUT/f"{name}.tiff", dpi=600, facecolor="white")
        plt.close(fig)
        gray = draw(main, kind, gray=True)
        gray.savefig(OUT/f"{name}.grayscale_preview.png", dpi=300, facecolor="white")
        plt.close(gray)
        audit("audit_pdf_text.py", [str(OUT/f"{name}.pdf"), "--min-pt", "6", "--json"], f"{name}.text-audit.json")
        audit("audit_figure_collisions.py", [str(OUT/f"{name}.pdf"), "--json-out", str(OUT/f"{name}.collision.json")], f"{name}.collision-audit.txt")
        print(f"Spatial supplementary component rendered: {name}", flush=True)
    for rel, expected in protected.items():
        assert sha(ROOT/rel) == expected, rel
    save("figure_qa.json", dict(status="AUTOMATED_QA_PASS_VISUAL_AUTHOR_REVIEW_PENDING", layouts=layouts,
        protected_unchanged=len(protected), script_sha256=sha(Path(__file__)), alignment="Independent singleaxes: NOT APPLICABLE"))


if __name__ == "__main__":
    main()
