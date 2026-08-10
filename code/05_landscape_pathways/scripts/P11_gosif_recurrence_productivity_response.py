from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
CELLS = ROOT / "outputs" / "spatiotemporal_recurrence_validation_pop1m" / "recurrent_zone_cell_year_multiscale.parquet"
GPP = ROOT / "data" / "raw" / "gosif_gpp_annual"
CITY = PKG / "05_source_data" / "FigS25_full_sample_outer_spatial_recurrence" / "local_moran_city_results.csv"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
OUT = ROOT / "outputs" / "gosif_recurrence_productivity_pop1m"
SOURCE = PKG / "05_source_data" / "FigS33_gosif_recurrence_productivity"
FIG = PKG / "03_figures"
REPORT = PKG / "01_manuscript_text" / "126_gosif_recurrence_productivity_results_v1.md"
CAPTION = PKG / "04_captions" / "FigS33_gosif_recurrence_productivity_caption.md"
STEM = "FigS33_gosif_recurrence_productivity"
YEARS = np.arange(2001, 2025)
FIRE_YEARS = np.arange(2002, 2024)


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    CAPTION.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg", "tiff"]:
        (FIG / ext).mkdir(parents=True, exist_ok=True)


def map_fire_cells() -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = pd.read_parquet(CELLS)
    cells = cells.loc[cells.scale_m.eq(5000)].copy()
    transformer = Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True)
    xy = cells[["gx", "gy"]].drop_duplicates().copy()
    lon, lat = transformer.transform((xy.gx.to_numpy() + 0.5) * 5000, (xy.gy.to_numpy() + 0.5) * 5000)
    xy["lon"] = lon
    xy["lat"] = lat
    xy["gpp_col"] = np.floor((xy.lon + 180) / 0.05).astype(int).clip(0, 7199)
    xy["gpp_row"] = np.floor((90 - xy.lat) / 0.05).astype(int).clip(0, 3599)
    cells = cells.merge(xy, on=["gx", "gy"], validate="many_to_one")

    owner = (
        cells.groupby(["gpp_row", "gpp_col", "city_id", "city_name", "country", "region"], as_index=False)
        .arle.sum()
        .sort_values("arle", ascending=False)
        .drop_duplicates(["gpp_row", "gpp_col"])
        .drop(columns="arle")
    )
    owner["region"] = owner.region.astype(str).str.lstrip("\ufeff")
    fire = cells.groupby(["gpp_row", "gpp_col", "year"], as_index=False).agg(
        arle=("arle", "sum"), repi=("repi", "sum"), fire_size=("fire_size", "sum"), n_fires=("n_fires", "sum")
    )
    pathway = (
        cells.groupby(["gpp_row", "gpp_col", "year", "pathway"], as_index=False).arle.sum()
        .sort_values("arle", ascending=False)
        .drop_duplicates(["gpp_row", "gpp_col", "year"])
        .drop(columns="arle")
    )
    fire = fire.merge(pathway, on=["gpp_row", "gpp_col", "year"], validate="one_to_one")
    fire = fire.merge(owner, on=["gpp_row", "gpp_col"], validate="many_to_one")
    return fire, owner


def load_gpp(owner: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    pixels = owner[["gpp_row", "gpp_col"]].drop_duplicates().sort_values(["gpp_row", "gpp_col"]).reset_index(drop=True)
    values = np.full((len(pixels), len(YEARS)), np.nan, dtype=np.float32)
    rows = pixels.gpp_row.to_numpy()
    cols = pixels.gpp_col.to_numpy()
    for j, year in enumerate(YEARS):
        path = GPP / f"GOSIF_GPP_{year}_Mean.tif"
        with rasterio.open(path) as dataset:
            array = dataset.read(1)
        sampled = array[rows, cols].astype(np.float32)
        sampled[sampled >= 65534] = np.nan
        values[:, j] = sampled * 0.1
    return values, pixels


def build_events(fire: pd.DataFrame, owner: pd.DataFrame, gpp: np.ndarray, pixels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pixel_index = pixels.reset_index(names="pixel_id")
    fire = fire.merge(pixel_index, on=["gpp_row", "gpp_col"], validate="many_to_one")
    pathway_lookup = fire.set_index(["pixel_id", "year"]).pathway
    n = len(pixels)
    fire_flag = np.zeros((n, len(FIRE_YEARS)), dtype=bool)
    arle = np.zeros((n, len(FIRE_YEARS)), dtype=np.float32)
    fi = fire.year.to_numpy() - FIRE_YEARS[0]
    pi = fire.pixel_id.to_numpy()
    fire_flag[pi, fi] = True
    np.add.at(arle, (pi, fi), fire.arle.to_numpy())

    log_gpp = np.log(np.where(gpp > 0, gpp, np.nan))
    pixel_mean = np.nanmean(log_gpp, axis=1, keepdims=True)
    year_mean = np.nanmean(log_gpp, axis=0, keepdims=True)
    residual = log_gpp - pixel_mean - year_mean + np.nanmean(log_gpp)

    event_rows = []
    trajectories = []
    for year in range(2004, 2022):
        fidx = year - FIRE_YEARS[0]
        gidx = year - YEARS[0]
        ids = np.flatnonzero(fire_flag[:, fidx])
        if not len(ids):
            continue
        baseline_values = gpp[ids, gidx - 3:gidx]
        baseline = np.nanmedian(baseline_values, axis=1)
        clean_pre = ~fire_flag[ids, fidx - 3:fidx].any(axis=1)
        valid = clean_pre & np.isfinite(baseline) & (baseline > 0) & (np.isfinite(baseline_values).sum(axis=1) == 3)
        ids = ids[valid]
        baseline = baseline[valid]
        if not len(ids):
            continue
        collision = fire_flag[ids, fidx + 1:fidx + 3].any(axis=1)
        post = gpp[ids, gidx + 1:gidx + 3]
        post_resid = residual[ids, gidx + 1:gidx + 3]
        pre_resid = residual[ids, gidx - 3:gidx]
        complete = np.isfinite(post).all(axis=1) & np.isfinite(post_resid).all(axis=1) & np.isfinite(pre_resid).all(axis=1)
        ids = ids[complete]
        baseline = baseline[complete]
        collision = collision[complete]
        post = post[complete]
        delta_log = post_resid[complete].mean(axis=1) - pre_resid[complete].mean(axis=1)
        return90 = np.nanmax(post, axis=1) >= 0.9 * baseline
        for p, c, base, delta, recovered in zip(ids, collision, baseline, delta_log, return90):
            event_rows.append((p, year, pathway_lookup.loc[(p, year)], bool(c), float(arle[p, fidx]), float(base), float(delta), bool(recovered)))
            for offset in range(-3, 3):
                trajectories.append((p, year, bool(c), offset, float(gpp[p, gidx + offset] / base)))

    events = pd.DataFrame(event_rows, columns=["pixel_id", "year", "pathway", "collision_2yr", "arle", "baseline_gpp", "post_minus_pre_log_gpp_residual", "returned_to_90pct_within_2yr"])
    trajectory = pd.DataFrame(trajectories, columns=["pixel_id", "year", "collision_2yr", "event_time", "gpp_baseline_ratio"])
    owner_indexed = pixel_index.merge(owner, on=["gpp_row", "gpp_col"], validate="one_to_one")
    events = events.merge(owner_indexed.drop(columns=["gpp_row", "gpp_col"]), on="pixel_id", validate="many_to_one")

    gaps = []
    for p in range(n):
        years = FIRE_YEARS[fire_flag[p]]
        gaps.extend((p, int(gap)) for gap in np.diff(years))
    intervals = pd.DataFrame(gaps, columns=["pixel_id", "interfire_interval_years"])
    return events, trajectory, intervals


def within_pixel_model(events: pd.DataFrame, outcome: str) -> dict[str, float]:
    data = events.dropna(subset=[outcome, "arle"]).copy()
    year_dummies = pd.get_dummies(data.year, prefix="year", drop_first=True, dtype=float)
    x = pd.concat(
        [data.collision_2yr.astype(float).rename("collision_2yr"), np.log1p(data.arle).rename("log1p_arle"), year_dummies],
        axis=1,
    )
    groups = data.pixel_id
    y = data[outcome].astype(float)
    y = y - y.groupby(groups).transform("mean")
    x = x - x.groupby(groups).transform("mean")
    keep = x.std().gt(1e-10)
    x = x.loc[:, keep]
    matrix = x.to_numpy(dtype=float)
    target = y.to_numpy(dtype=float)
    beta = np.linalg.lstsq(matrix, target, rcond=None)[0]
    residual = target - matrix @ beta
    bread = np.linalg.pinv(matrix.T @ matrix)
    codes, unique = pd.factorize(groups)
    score = np.zeros((len(unique), matrix.shape[1]), dtype=float)
    np.add.at(score, codes, matrix * residual[:, None])
    correction = len(unique) / (len(unique) - 1) * (len(data) - 1) / (len(data) - matrix.shape[1])
    covariance = correction * bread @ (score.T @ score) @ bread
    names = list(x.columns)
    j = names.index("collision_2yr")
    se = float(np.sqrt(covariance[j, j]))
    return {
        "outcome": outcome,
        "coefficient": float(beta[j]),
        "se_cluster_pixel": se,
        "ci_low": float(beta[j] - 1.96 * se),
        "ci_high": float(beta[j] + 1.96 * se),
        "n_events": len(data),
        "n_pixels": data.pixel_id.nunique(),
    }


def summarize(events: pd.DataFrame, trajectory: pd.DataFrame, intervals: pd.DataFrame, fire: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    collision_lookup = events[["pixel_id", "year", "collision_2yr"]]
    pixel_keys = fire[["gpp_row", "gpp_col"]].drop_duplicates().sort_values(["gpp_row", "gpp_col"]).reset_index(drop=True).reset_index(names="pixel_id")
    fire_events = fire.merge(pixel_keys, on=["gpp_row", "gpp_col"], validate="many_to_one")
    fire_events = fire_events.loc[fire_events.year.between(2004, 2021)].merge(collision_lookup, on=["pixel_id", "year"], how="left")
    overall = pd.DataFrame([{
        "eligible_clean_baseline_events": len(events),
        "eligible_pixels": events.pixel_id.nunique(),
        "collision_event_share": events.collision_2yr.mean(),
        "collision_arle_share": events.loc[events.collision_2yr, "arle"].sum() / events.arle.sum(),
        "interfire_intervals_le2_share": intervals.interfire_interval_years.le(2).mean(),
    }])
    event_summary = events.groupby("collision_2yr", as_index=False).agg(
        events=("year", "size"), pixels=("pixel_id", "nunique"), mean_post_log_delta=("post_minus_pre_log_gpp_residual", "mean"),
        returned_to_90pct_share=("returned_to_90pct_within_2yr", "mean")
    )
    pathway_summary = events.groupby(["pathway", "collision_2yr"], as_index=False).agg(
        events=("year", "size"), pixels=("pixel_id", "nunique"), mean_post_log_delta=("post_minus_pre_log_gpp_residual", "mean"),
        returned_to_90pct_share=("returned_to_90pct_within_2yr", "mean")
    )
    traj_summary = (
        trajectory.groupby(["pixel_id", "collision_2yr", "event_time"], as_index=False).gpp_baseline_ratio.mean()
        .groupby(["collision_2yr", "event_time"], as_index=False)
        .agg(mean_ratio=("gpp_baseline_ratio", "mean"), se=("gpp_baseline_ratio", "sem"), n_pixels=("pixel_id", "nunique"))
    )
    traj_summary["ci_low"] = traj_summary.mean_ratio - 1.96 * traj_summary.se
    traj_summary["ci_high"] = traj_summary.mean_ratio + 1.96 * traj_summary.se
    city = events.groupby(["city_id", "city_name", "country"], as_index=False).apply(
        lambda q: pd.Series({"collision_arle_share": q.loc[q.collision_2yr, "arle"].sum() / q.arle.sum(), "events": len(q)}), include_groups=False
    ).reset_index(drop=True)
    coordinates = pd.read_csv(CITY)[["city_id", "lon", "lat"]]
    city = city.merge(coordinates, on="city_id", validate="one_to_one")
    model_rows = []
    strata = [("All", events)] + [(name, group) for name, group in events.groupby("pathway") if len(group) >= 500]
    for label, group in strata:
        for outcome in ["post_minus_pre_log_gpp_residual", "returned_to_90pct_within_2yr"]:
            result = within_pixel_model(group, outcome)
            result["stratum"] = label
            model_rows.append(result)
    models = pd.DataFrame(model_rows)
    return overall, event_summary, pathway_summary, traj_summary, city, models


def plot(overall: pd.DataFrame, trajectory: pd.DataFrame, city: pd.DataFrame, intervals: pd.DataFrame, models: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.8, "axes.labelsize": 7, "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.transparent": True, "savefig.facecolor": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9)); a, b, c, d = axes.ravel()
    land = gpd.read_file(LAND).to_crs(4326)
    land.plot(ax=a, color="#F2F3F2", edgecolor="#AEB6BA", linewidth=0.25)
    points = a.scatter(city.lon, city.lat, c=city.collision_arle_share * 100, s=np.clip(np.sqrt(city.events) * 3, 7, 28), cmap="YlOrRd", vmin=0, vmax=100, edgecolor="white", linewidth=0.25)
    a.set_xlim(-180, 180); a.set_ylim(-60, 85); a.set_xlabel("Longitude"); a.set_ylabel("Latitude")
    cb = fig.colorbar(points, ax=a, orientation="horizontal", fraction=0.055, pad=0.12); cb.set_label("ARLE followed by fire within 2 years (%)")

    counts = intervals.interfire_interval_years.value_counts().sort_index()
    cumulative = counts.cumsum() / counts.sum() * 100
    b.step(cumulative.index, cumulative.values, where="post", color="#799AC2", lw=1.6)
    b.axvline(2, color="#D48670", ls="--", lw=1.0)
    b.text(2.2, 8, f"{overall.iloc[0].interfire_intervals_le2_share:.1%} within 2 years", color="#A35F4D")
    b.set_xlim(1, min(20, cumulative.index.max())); b.set_ylim(0, 102); b.set_xlabel("Inter-fire interval in the same GPP pixel (years)"); b.set_ylabel("Cumulative share (%)")

    for flag, color, label in [(False, "#799AC2", "No repeat fire within 2 years"), (True, "#D48670", "Repeat fire within 2 years")]:
        q = trajectory.loc[trajectory.collision_2yr.eq(flag)]
        c.plot(q.event_time, q.mean_ratio, marker="o", ms=3, lw=1.5, color=color, label=label)
        c.fill_between(q.event_time, q.ci_low, q.ci_high, color=color, alpha=0.16, linewidth=0)
    c.axvline(0, color="#8C949B", ls=":", lw=0.8); c.axhline(1, color="#8C949B", ls="--", lw=0.8)
    c.set_xticks(range(-3, 3)); c.set_xlabel("Years relative to fire"); c.set_ylabel("GPP / pre-fire median"); c.legend(frameon=False, fontsize=5.8, loc="lower left")

    q = models.loc[models.outcome.eq("post_minus_pre_log_gpp_residual")].copy()
    order = [x for x in ["All", "Cropland-managed", "Open vegetation", "Forest", "Other"] if x in set(q.stratum)]
    q = q.set_index("stratum").reindex(order).reset_index()
    q["effect"] = (np.exp(q.coefficient) - 1) * 100
    q["low"] = (np.exp(q.ci_low) - 1) * 100
    q["high"] = (np.exp(q.ci_high) - 1) * 100
    yy = np.arange(len(q))
    d.errorbar(q.effect, yy, xerr=[q.effect - q.low, q.high - q.effect], fmt="o", color="#5F86B3", ecolor="#9CB3CB", capsize=2.5, ms=4)
    d.axvline(0, color="#8C949B", ls="--", lw=0.8)
    d.set_yticks(yy, [x.replace("-managed", " managed") for x in q.stratum]); d.invert_yaxis()
    d.set_xlabel("Adjusted post-minus-pre annual GPP contrast (%)"); d.set_ylabel("")

    titles = ["Two-year fire return varies among city regions", "Short return intervals are common within recurrent systems", "Annual GPP remains high despite repeated fire", "The maintained-GPP pattern is pathway dependent"]
    for ax, title, label in zip(axes.ravel(), titles, "abcd"):
        ax.set_title(title, loc="left", fontweight="bold")
        for spine in ax.spines.values(): spine.set_visible(True); spine.set_linewidth(0.52); spine.set_color("#4B5563")
        ax.text(-0.105, 1.08, label, transform=ax.transAxes, fontweight="bold", fontsize=8.5)
    for ax in [b, c, d]: ax.grid(axis="y", color="#EDF0F2", lw=0.4); ax.set_axisbelow(True)
    fig.suptitle("Frequent fire return does not imply persistent annual-productivity collapse", fontsize=9.2, fontweight="bold", y=0.988)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.89, bottom=0.11, wspace=0.32, hspace=0.50)
    for ext in ["png", "pdf", "svg", "tiff"]:
        fig.savefig(FIG / ext / f"{STEM}.{ext}", dpi=600 if ext in {"png", "tiff"} else None, bbox_inches="tight", transparent=True)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    fire, owner = map_fire_cells()
    gpp, pixels = load_gpp(owner)
    mapped_pixels_total = len(pixels)
    valid = np.isfinite(gpp).all(axis=1) & (gpp > 0).all(axis=1)
    gpp = gpp[valid]
    pixels = pixels.loc[valid].reset_index(drop=True)
    valid_keys = pixels[["gpp_row", "gpp_col"]]
    owner = owner.merge(valid_keys, on=["gpp_row", "gpp_col"], validate="one_to_one")
    fire = fire.merge(valid_keys, on=["gpp_row", "gpp_col"], validate="many_to_one")
    fire_pixel_years_2004_2021 = fire.year.between(2004, 2021).sum()
    events, trajectory, intervals = build_events(fire, owner, gpp, pixels)
    overall, event_summary, pathway_summary, traj_summary, city, models = summarize(events, trajectory, intervals, fire)
    overall["mapped_gpp_pixels_total"] = mapped_pixels_total
    overall["complete_positive_gpp_pixels"] = len(pixels)
    overall["complete_positive_gpp_pixel_share"] = len(pixels) / mapped_pixels_total
    overall["fire_pixel_years_2004_2021"] = fire_pixel_years_2004_2021
    overall["eligible_event_share"] = len(events) / fire_pixel_years_2004_2021
    panel = pd.DataFrame(gpp, columns=YEARS)
    panel.insert(0, "gpp_col", pixels.gpp_col.to_numpy())
    panel.insert(0, "gpp_row", pixels.gpp_row.to_numpy())
    panel = panel.melt(id_vars=["gpp_row", "gpp_col"], var_name="year", value_name="gpp_gC_m2_yr")
    panel.to_parquet(OUT / "gosif_pixel_annual_panel.parquet", index=False)
    events.to_parquet(OUT / "clean_baseline_fire_event_productivity.parquet", index=False)
    intervals.to_csv(OUT / "interfire_intervals.csv", index=False)
    for name, table in [("figs33_overall_summary.csv", overall), ("figs33_event_summary.csv", event_summary), ("figs33_pathway_event_summary.csv", pathway_summary), ("figs33_trajectory.csv", traj_summary), ("figs33_city_collision_summary.csv", city), ("figs33_adjusted_associations.csv", models)]:
        table.to_csv(SOURCE / name, index=False)
    plot(overall, traj_summary, city, intervals, models)
    s = overall.iloc[0]
    m = models.set_index(["stratum", "outcome"])
    gpp_model = m.loc[("All", "post_minus_pre_log_gpp_residual")]
    return_model = m.loc[("All", "returned_to_90pct_within_2yr")]
    pathway_text = "; ".join(
        f"{row.stratum}: {100 * (np.exp(row.coefficient) - 1):.1f}% ({100 * (np.exp(row.ci_low) - 1):.1f}% to {100 * (np.exp(row.ci_high) - 1):.1f}%)"
        for row in models.itertuples() if row.outcome == "post_minus_pre_log_gpp_residual" and row.stratum != "All"
    )
    REPORT.write_text(
        f"""# GOSIF-GPP annual productivity response in recurrent fire systems

The 5 km equal-area fire-footprint cells were mapped to unique 0.05-degree GOSIF-GPP pixels. Cells mapping to the same satellite pixel were aggregated before analysis. Annual GPP was decoded with the official 0.1 scale factor; 65534 and 65535 were treated as fill values.

Of {int(s.mapped_gpp_pixels_total):,} mapped GOSIF pixels, {int(s.complete_positive_gpp_pixels):,} ({s.complete_positive_gpp_pixel_share:.1%}) had complete positive annual GPP for 2001-2024. A two-year fire-return benchmark was defined before analysis as another mapped fire footprint in the same GPP pixel within two years. Productivity comparisons retained {int(s.eligible_clean_baseline_events):,} of {int(s.fire_pixel_years_2004_2021):,} fire-pixel-years ({s.eligible_event_share:.1%}) across {int(s.eligible_pixels):,} pixels after requiring a complete, fire-free three-year baseline. Among these events, {s.collision_event_share:.1%} were followed by another fire within two years and they carried {s.collision_arle_share:.1%} of eligible-event ARLE. Across all consecutive fire-year intervals in recurrent systems, {s.interfire_intervals_le2_share:.1%} were two years or shorter.

In within-pixel models controlling event year and log ARLE, two-year fire return was associated with a small {100 * (np.exp(gpp_model.coefficient) - 1):.1f}% change in the post-minus-pre annual GPP contrast (95% CI {100 * (np.exp(gpp_model.ci_low) - 1):.1f}% to {100 * (np.exp(gpp_model.ci_high) - 1):.1f}%). The adjusted difference in the probability of returning to at least 90% of the pre-fire annual GPP baseline within two years was {100 * return_model.coefficient:.1f} percentage points (95% CI {100 * return_model.ci_low:.1f} to {100 * return_model.ci_high:.1f}). Pathway-specific annual GPP contrasts were {pathway_text}.

The annual product therefore does not support a general claim of persistent productivity suppression. Instead, recurrent fire and physical carbon emissions coexist with maintained annual productivity, especially in managed or rapidly regenerating landscapes. This is a descriptive functional-persistence analysis, not a causal estimate or a monthly recovery-time reconstruction. Fire timing within a year, climate anomalies and management can affect annual GPP. The GOSIF fair-use policy requests that the data producers be informed before manuscript submission.
""",
        encoding="utf-8",
    )
    CAPTION.write_text("**Figure S33 | Annual productivity persistence under short fire-return intervals.** GFA fire footprints were aggregated to unique 0.05-degree GOSIF-GPP pixels. Two-year fire return denotes another fire footprint in the same pixel within two years. Annual GPP trajectories use events with a complete fire-free three-year baseline. Adjusted pathway comparisons control pixel fixed effects, event year and log ARLE; they are descriptive rather than causal and do not reconstruct monthly recovery time.", encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
