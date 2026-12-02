"""Draw Figure 4 from the sealed administrative tables."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/rebuild_v20260408/41_result4_recent_administrative"
OUT = ROOT / "outputs/manuscript_assets/result4/figure4"
SKILL = Path(__import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

COLORS = {"accent": "#277D72", "neutral": "#5E707D", "light": "#DCE4E8", "ink": "#23323A"}
GRAY = {"accent": "#555555", "neutral": "#737373", "light": "#E4E4E4", "ink": "#262626"}
CORE_NAME = "full_2003_2024_core_sources.csv"
RANK_NAME = "full_2003_2024_adm2_rank_DESCRIPTIVE_ONLY.csv"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_tables():
    files = json.loads((BASE / "verified_output_seal.json").read_text(encoding="utf-8"))["files"]
    for name in [CORE_NAME, RANK_NAME]:
        path = BASE / name
        assert sha(path) == files[str(path.relative_to(ROOT))]
        shutil.copyfile(path, OUT / "source_data" / name)
    core = pd.read_csv(BASE / CORE_NAME)
    city = core.loc[core["level"].eq("ADM2") & core["core_comparison_defined"]]
    assert len(city) == city["city_id"].nunique() == 163
    known = city["known_total_km2"].sum()
    outside = 100 * city["known_outside_km2"].sum() / known
    inside = 100 * city["known_inside_km2"].sum() / known
    assert np.isclose(outside + inside, 100) and round(outside, 2) == 90.13
    a = pd.DataFrame({"city_count": [len(city)], "known_source_area_km2": [known],
                      "outside_pct": [outside], "inside_pct": [inside]})

    rank = pd.read_csv(BASE / RANK_NAME)
    total = rank.groupby("city_id")["rank"].max().rename("all_source_jurisdictions")
    reaches = rank.loc[rank["cumulative_known_fraction"].ge(.80)]
    minimum = reaches.groupby("city_id")["rank"].min().rename("jurisdictions_for_80_percent")
    b = pd.concat([total, minimum], axis=1).reset_index()
    assert len(b) == 166 and b.notna().all().all()
    assert b[minimum.name].between(1, b[total.name]).all()
    assert b[[total.name, minimum.name]].median().to_list() == [11., 4.]
    a.to_csv(OUT / "source_data/fig4A_plot_values.csv", index=False)
    b.to_csv(OUT / "source_data/fig4B_city_counts.csv", index=False)
    return a.iloc[0], b


def format_panel(ax, title, palette, letter):
    ax.set_title(title, loc="left", fontweight="bold", pad=23, color=palette["ink"])
    if letter:
        label = ax.text(-0.14, 1.20, letter, transform=ax.transAxes, fontsize=10,
                        fontweight="bold", color=palette["ink"], va="center", ha="left")
        label.set_gid("panel-label")
    ax.tick_params(length=2.8, width=.55, color=palette["ink"], labelcolor=palette["ink"])


def panel_a(ax, data, palette, letter=None):
    format_panel(ax, "Where the fires started", palette, letter)
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 100)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_position(("axes", .33))
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of known source extent (%)", labelpad=6)
    ax.barh(.51, float(data.inside_pct), height=.20, color=palette["light"])
    ax.barh(.51, float(data.outside_pct), left=float(data.inside_pct), height=.20,
            color=palette["accent"])
    center = float(data.inside_pct + data.outside_pct / 2)
    ax.text(center, .51, f"{data.outside_pct:.1f}%", color="white", fontsize=14,
            fontweight="bold", va="center", ha="center")
    ax.annotate("Inside core\njurisdiction", (float(data.inside_pct / 2), .62),
                xytext=(0, 6), textcoords="offset points", fontsize=6.2,
                ha="center", va="bottom", linespacing=1.22, color=palette["ink"])
    ax.text(center, .69, "Outside core jurisdiction", ha="center", va="bottom",
            color=palette["ink"], fontsize=7.0)
    ax.text(0, .96, "163 cities with an identified core jurisdiction", ha="left", va="center",
            transform=ax.transAxes, fontsize=6.4, color=palette["ink"])


def panel_b(ax, data, palette, letter=None):
    format_panel(ax, "How many jurisdictions contributed", palette, letter)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.45, color="#E2E7E9")
    designs = [
        ("all_source_jurisdictions", "All source jurisdictions", "neutral", "--", "s"),
        ("jurisdictions_for_80_percent", "Minimum for 80% of source extent", "accent", "-", "o"),
    ]
    for column, label, color, style, marker in designs:
        values = data[column]
        freq = values.value_counts().sort_index()
        x = np.r_[.92, freq.index.to_numpy(), 200]
        if np.any(x <= 0):
            raise ValueError("Log-scaled jurisdiction counts must be strictly positive")
        y = np.r_[0, 100 * freq.cumsum().to_numpy() / len(values), 100]
        median = int(values.median())
        ax.step(x, y, where="post", color=palette[color], linewidth=1.4, linestyle=style,
                label=f"{label} (median {median})")
        pct = 100 * values.le(median).mean()
        ax.plot(median, pct, marker=marker, markersize=4.6, color=palette[color],
                markeredgecolor="white", markeredgewidth=.55)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.003), frameon=False, ncol=1,
              handlelength=2.15, handletextpad=.65, borderaxespad=0, labelspacing=.28, fontsize=6.25)
    ax.set_xscale("log", base=2)
    ax.set_xlim(.92, 200)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128], ["1", "2", "4", "8", "16", "32", "64", "128"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Number of source jurisdictions (log scale)", labelpad=6)
    ax.set_ylabel("Cities at or below count (%)", labelpad=5)


def save_asset(fig, stem):
    require_matplotlib_panel_alignment(fig, json_out=OUT / "qa" / f"{stem}_alignment.json", strict=True)
    png = OUT / f"{stem}.png"
    tiff = OUT / f"{stem}.tiff"
    pdf = OUT / f"{stem}.pdf"
    svg = OUT / f"{stem}.svg"
    fig.savefig(png, dpi=600)
    fig.savefig(tiff, dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(svg, metadata={"Date": None})
    plt.close(fig)


def combined(a, b, palette):
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 75 / 25.4))
    fig.subplots_adjust(left=.095, right=.97, bottom=.20, top=.76, wspace=.30)
    panel_a(axes[0], a, palette, "A")
    panel_b(axes[1], b, palette, "B")
    return fig


def main():
    for folder in ["source_data", "qa"]:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "svg.fonttype": "none", "svg.hashsalt": "result4-figure4", "pdf.fonttype": 42,
                         "font.size": 7.0, "axes.labelsize": 7, "axes.titlesize": 8.3,
                         "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .55,
                         "axes.labelcolor": COLORS["ink"], "savefig.facecolor": "white"})
    a, b = load_tables()
    for stem, drawer, data in [("fig4A", panel_a, a), ("fig4B", panel_b, b)]:
        fig, ax = plt.subplots(figsize=(90 / 25.4, 75 / 25.4))
        fig.subplots_adjust(left=.16, right=.965, bottom=.20, top=.76)
        drawer(ax, data, COLORS)
        save_asset(fig, stem)
    save_asset(combined(a, b, COLORS), "fig4_review")
    for mode, palette in [("color", COLORS), ("grayscale", GRAY)]:
        fig = combined(a, b, palette)
        fig.savefig(OUT / "qa" / f"fig4_{mode}_preview.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
