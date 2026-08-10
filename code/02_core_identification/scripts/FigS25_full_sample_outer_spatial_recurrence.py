from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "outputs" / "manuscript_ready_package"
RECURRENCE = ROOT / "outputs" / "outer_arle_dynamics_pop1m" / "outer_arle_city_zone_recurrence.csv"
COORDS = PACKAGE / "05_source_data" / "Fig2_fig2_spatial_clustering" / "fig2_source_all_city_zones.csv"
WORLD = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
OUT = ROOT / "outputs" / "full_sample_outer_spatial_recurrence_pop1m"
SOURCE = PACKAGE / "05_source_data" / "FigS25_full_sample_outer_spatial_recurrence"
FIG = PACKAGE / "03_figures"
TEXT = PACKAGE / "01_manuscript_text"
CAPTION = PACKAGE / "04_captions"
STEM = "FigS25_full_sample_outer_spatial_recurrence"

COLORS = {
    "land": "#F5F5EF", "edge": "#D4D2C8", "axis": "#4B5563", "grid": "#EEF0F3",
    "background": "#C6CBD1", "recurrent": "#5B9B8C", "hh": "#D88972", "null": "#B7BDC5",
}


def ensure_dirs() -> None:
    for p in [OUT, SOURCE, TEXT, CAPTION]:
        p.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg", "tiff"]:
        (FIG / ext).mkdir(parents=True, exist_ok=True)


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 7, "axes.titlesize": 7.8, "axes.labelsize": 7, "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2, "axes.linewidth": 0.52, "axes.edgecolor": COLORS["axis"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.transparent": True,
        "savefig.facecolor": "none", "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
    })


def frame(ax: plt.Axes, grid: str | None = "both") -> None:
    for side in ["left", "right", "top", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(COLORS["axis"])
        ax.spines[side].set_linewidth(0.52)
    if grid:
        ax.grid(axis=grid, color=COLORS["grid"], linewidth=0.42)
        ax.set_axisbelow(True)


def label(ax: plt.Axes, value: str) -> None:
    ax.text(-0.08, 1.10, value, transform=ax.transAxes, fontsize=8.4, fontweight="bold", va="bottom")


def load_city_panel() -> pd.DataFrame:
    recurrence = pd.read_csv(RECURRENCE)
    coords = pd.read_csv(COORDS)[["city_id", "city_name", "country", "lon", "lat"]].drop_duplicates("city_id")
    city = recurrence.groupby(["city_id", "city_name", "country"], as_index=False).agg(
        cumulative_outer_arle=("cumulative_arle", "sum"),
        max_recurrence_fraction=("recurrence_fraction", "max"),
        mean_recurrence_fraction=("recurrence_fraction", "mean"),
        recurrent_outer_zones=("recurrence_fraction", lambda x: int((x >= 0.5).sum())),
    )
    city = city.merge(coords, on=["city_id", "city_name", "country"], how="left", validate="one_to_one")
    if city[["lon", "lat"]].isna().any().any() or len(city) != 524:
        raise ValueError("Expected coordinates for 524 population-threshold cities.")
    city["log_outer_arle"] = np.log1p(city["cumulative_outer_arle"])
    city["is_recurrent_system"] = city["recurrent_outer_zones"].gt(0)
    return city


def knn_weights(coords: np.ndarray, k: int) -> np.ndarray:
    lon = np.deg2rad(coords[:, 0])
    lat = np.deg2rad(coords[:, 1])
    xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    _, idx = cKDTree(xyz).query(xyz, k=k + 1)
    w = np.zeros((len(coords), len(coords)), dtype=float)
    rows = np.repeat(np.arange(len(coords)), k)
    w[rows, idx[:, 1:].ravel()] = 1.0 / k
    return w


def moran_i(x: np.ndarray, w: np.ndarray) -> float:
    z = x - x.mean()
    return float(len(x) / w.sum() * (z @ w @ z) / (z @ z))


def permutation_test(x: np.ndarray, w: np.ndarray, n_perm: int, rng: np.random.Generator) -> tuple[float, float, np.ndarray]:
    observed = moran_i(x, w)
    null = np.array([moran_i(rng.permutation(x), w) for _ in range(n_perm)])
    p = (1 + np.sum(np.abs(null - null.mean()) >= abs(observed - null.mean()))) / (n_perm + 1)
    return observed, float(p), null


def local_moran(x: np.ndarray, w: np.ndarray, n_perm: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = (x - x.mean()) / x.std(ddof=0)
    lag = w @ z
    observed = z * lag
    null = np.empty((n_perm, len(x)))
    for i in range(n_perm):
        zp = rng.permutation(z)
        null[i] = zp * (w @ zp)
    p = (1 + (np.abs(null) >= np.abs(observed)).sum(axis=0)) / (n_perm + 1)
    return observed, p, lag


def bh_fdr(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.minimum.accumulate((ranked * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def analyse(city: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(20260711)
    rows = []
    null8 = None
    for k in [4, 8, 12, 16]:
        w = knn_weights(city[["lon", "lat"]].to_numpy(), k)
        for metric in ["log_outer_arle", "is_recurrent_system"]:
            x = city[metric].astype(float).to_numpy()
            observed, p, null = permutation_test(x, w, 999, rng)
            rows.append({"k_neighbors": k, "metric": metric, "moran_i": observed, "permutation_p": p})
            if k == 8 and metric == "log_outer_arle":
                null8 = null
    w8 = knn_weights(city[["lon", "lat"]].to_numpy(), 8)
    local_i, local_p, lag = local_moran(city["log_outer_arle"].to_numpy(), w8, 999, rng)
    local = city.copy()
    local["local_moran_i"] = local_i
    local["local_permutation_p"] = local_p
    local["local_fdr_p"] = bh_fdr(local_p)
    centered = city["log_outer_arle"] - city["log_outer_arle"].mean()
    local["spatial_lag_standardized"] = lag
    local["is_high_high_p05"] = centered.gt(0) & (lag > 0) & (local_p < 0.05)
    local["is_high_high_fdr05"] = centered.gt(0) & (lag > 0) & (local["local_fdr_p"] < 0.05)
    return pd.DataFrame(rows), local, null8


def draw(city: pd.DataFrame, moran: pd.DataFrame, local: pd.DataFrame, null: np.ndarray) -> None:
    land = gpd.read_file(WORLD).to_crs("EPSG:4326")
    fig = plt.figure(figsize=(11.3, 8.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.95], hspace=0.42, wspace=0.30)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for ax in [axes[0], axes[1]]:
        land.plot(ax=ax, color=COLORS["land"], edgecolor=COLORS["edge"], linewidth=0.22)
        ax.set_xlim(-180, 180); ax.set_ylim(-56, 82)
        ax.set_xticks([-120, -60, 0, 60, 120]); ax.set_yticks([-40, 0, 40, 80])
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); frame(ax)
    sizes = 8 + 80 * np.sqrt(city["cumulative_outer_arle"] / city["cumulative_outer_arle"].quantile(.98)).clip(0, 1)
    axes[0].scatter(city["lon"], city["lat"], s=sizes, c=np.where(city["is_recurrent_system"], COLORS["recurrent"], COLORS["background"]), alpha=.85, edgecolor="white", linewidth=.35)
    axes[0].set_title("Recurrent pressure systems across the full city sample")
    label(axes[0], "a")
    axes[1].scatter(city["lon"], city["lat"], s=7, color=COLORS["background"], alpha=.45, linewidth=0)
    hh = local[local["is_high_high_p05"]]
    hhs = 16 + 90 * np.sqrt(hh["cumulative_outer_arle"] / city["cumulative_outer_arle"].quantile(.98)).clip(0, 1)
    axes[1].scatter(hh["lon"], hh["lat"], s=hhs, color=COLORS["hh"], edgecolor="white", linewidth=.5)
    axes[1].set_title("Local high-high clusters of cumulative outer-band ARLE")
    label(axes[1], "b")
    obs = moran.query("k_neighbors == 8 and metric == 'log_outer_arle'")["moran_i"].iloc[0]
    axes[2].hist(null, bins=32, color=COLORS["null"], edgecolor="white", linewidth=.35)
    axes[2].axvline(obs, color=COLORS["hh"], linewidth=1.5)
    axes[2].set_xlabel("Moran's I under spatial permutation"); axes[2].set_ylabel("Frequency")
    axes[2].set_title("Observed global clustering exceeds the permutation null")
    frame(axes[2], "y"); label(axes[2], "c")
    table = moran.pivot(index="k_neighbors", columns="metric", values="moran_i")
    axes[3].plot(table.index, table["log_outer_arle"], marker="o", color=COLORS["hh"], label="Cumulative ARLE")
    axes[3].plot(table.index, table["is_recurrent_system"], marker="o", color=COLORS["recurrent"], label="Recurrent-system indicator")
    axes[3].set_xticks([4, 8, 12, 16]); axes[3].set_xlabel("Nearest neighbours (k)"); axes[3].set_ylabel("Global Moran's I")
    axes[3].set_title("Clustering is robust to neighbourhood definition")
    axes[3].legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2, frameon=False)
    frame(axes[3], "y"); label(axes[3], "d")
    fig.suptitle("Persistent 4.8-50 km pressure forms geographically clustered regional systems", fontsize=12, fontweight="bold", y=.995)
    for ext in ["png", "pdf", "svg", "tiff"]:
        kwargs = {"dpi": 600} if ext in ["png", "tiff"] else {}
        fig.savefig(FIG / ext / f"{STEM}.{ext}", **kwargs)
    plt.close(fig)


def write_text(city: pd.DataFrame, moran: pd.DataFrame, local: pd.DataFrame) -> None:
    recurrent = city[city["is_recurrent_system"]]
    hh = local[local["is_high_high_p05"]]
    total = city["cumulative_outer_arle"].sum()
    k8 = moran[(moran["k_neighbors"] == 8) & (moran["metric"] == "log_outer_arle")].iloc[0]
    lines = [
        "# Full-sample spatial recurrence results",
        "",
        f"The analysis used all {len(city):,} population-threshold cities and aggregated the two 4.8-50 km bands before spatial testing.",
        f"At least one recurrent outer zone occurred in {len(recurrent):,} cities and carried {recurrent.cumulative_outer_arle.sum()/total:.1%} of cumulative outer-band ARLE.",
        f"Using eight nearest neighbours, global Moran's I for log cumulative ARLE was {k8.moran_i:.3f} (permutation p={k8.permutation_p:.3g}).",
        f"There were {len(hh)} local high-high cities at unadjusted p<0.05, carrying {hh.cumulative_outer_arle.sum()/total:.1%} of cumulative outer ARLE; {int(local.is_high_high_fdr05.sum())} remained after Benjamini-Hochberg correction.",
        "",
        "Interpretation: recurrent pressure is geographically organized rather than randomly scattered. Local clusters identify regional systems for coordination, not causal policy effects or smoke exposure.",
    ]
    (TEXT / "111_full_sample_outer_spatial_recurrence_results_v1.md").write_text("\n".join(lines), encoding="utf-8")
    caption = "**Figure S25 | Full-sample spatial recurrence of 4.8-50 km above-reference fire pressure.** (a) All 524 cities, with recurrent systems defined before spatial testing as at least one outer city-zone above its outcome-blind annual fire-active median reference in at least 50% of study years. (b) Local high-high clusters from a row-standardized eight-nearest-neighbour matrix and 999 permutations. (c) Global Moran permutation null for log cumulative ARLE. (d) Sensitivity to 4, 8, 12 and 16 neighbours. Local p-values are descriptive; false-discovery-rate results are reported in source data."
    (CAPTION / f"{STEM}_caption.md").write_text(caption, encoding="utf-8")


def main() -> None:
    ensure_dirs(); style()
    city = load_city_panel()
    moran, local, null = analyse(city)
    city.to_csv(OUT / "full_sample_outer_city_recurrence.csv", index=False)
    moran.to_csv(OUT / "global_moran_sensitivity.csv", index=False)
    local.to_csv(OUT / "local_moran_city_results.csv", index=False)
    pd.DataFrame({"permuted_moran_i": null}).to_csv(OUT / "global_moran_k8_permutation_null.csv", index=False)
    for name in ["full_sample_outer_city_recurrence.csv", "global_moran_sensitivity.csv", "local_moran_city_results.csv", "global_moran_k8_permutation_null.csv"]:
        pd.read_csv(OUT / name).to_csv(SOURCE / name, index=False)
    draw(city, moran, local, null)
    write_text(city, moran, local)
    print(moran.to_string(index=False))


if __name__ == "__main__":
    main()
