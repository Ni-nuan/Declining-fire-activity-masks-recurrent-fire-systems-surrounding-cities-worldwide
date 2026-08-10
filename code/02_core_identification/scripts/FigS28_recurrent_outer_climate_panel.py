from __future__ import annotations

import importlib.util
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from linearmodels.panel import PanelOLS


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "outputs" / "manuscript_ready_package"
RECURRENCE = ROOT / "outputs" / "outer_arle_dynamics_pop1m" / "outer_arle_city_zone_recurrence.csv"
ANNUAL = ROOT / "outputs" / "full_sample_reference_redesign_pop1m" / "full_sample_annual_panel_active_fire_median.csv.gz"
COORDS = PACKAGE / "05_source_data" / "Fig2_fig2_spatial_clustering" / "fig2_source_all_city_zones.csv"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
S24_SCRIPT = (
    ROOT / "code" / "06_governance" / "scripts" / "FigS24_outer_coordination_demand.py"
)
S20_SCRIPT = Path(__file__).with_name("FigS20_climate_crop_management_annual_panel.py")
OUT = ROOT / "outputs" / "recurrent_outer_climate_panel_pop1m"
SOURCE = PACKAGE / "05_source_data" / "FigS28_recurrent_outer_climate_panel"
FIG = PACKAGE / "03_figures"
TEXT = PACKAGE / "01_manuscript_text"
CAPTION = PACKAGE / "04_captions"
EVENT_CACHE = OUT / "recurrent_outer_fire_event_climate.csv.gz"
RAW_EVENT_CACHE = OUT / "recurrent_outer_fire_event_links.csv.gz"
COORDINATION_EVENT_CACHE = ROOT / "outputs" / "outer_coordination_demand_pop1m" / "recurrent_outer_fire_event_administrative_assignment.csv.gz"
STEM = "FigS28_recurrent_outer_climate_panel"

COLORS = {"all": "#7899C2", "crop": "#D6A15B", "open": "#75AA9F", "axis": "#4B5563", "grid": "#EDF0F2"}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def build_raw_events() -> pd.DataFrame:
    s24 = load_module("s24_base", S24_SCRIPT)
    keys = pd.read_csv(RECURRENCE)
    keys = keys[keys["recurrence_fraction"] >= 0.5].copy()
    events, annual = s24.load_event_links(keys)
    events = s24.add_ignition_coordinates(events)
    events = s24.allocate_arle(events, annual)
    RAW_EVENT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(RAW_EVENT_CACHE, index=False, compression="gzip")
    return events


def add_climate(events: pd.DataFrame) -> pd.DataFrame:
    events = events.copy()
    events["date"] = pd.to_datetime(events["start_date"], errors="coerce")
    events["calendar_year"] = events["date"].dt.year.astype(int)
    events["calendar_month"] = events["date"].dt.month.astype(int)
    events["grid_lat"] = (events["fire_lat"] * 4).round() / 4
    events["grid_lon"] = ((np.mod(events["fire_lon"], 360) * 4).round() / 4) % 360
    lookup = fast_climate_grid_lookup(events)
    events = events.merge(
        lookup[["grid_lat", "grid_lon", "calendar_year", "calendar_month", "hot_anomaly_z", "dry_anomaly_z"]],
        on=["grid_lat", "grid_lon", "calendar_year", "calendar_month"], how="left", validate="many_to_one"
    )
    events.to_csv(EVENT_CACHE, index=False, compression="gzip")
    return events


def fast_climate_grid_lookup(events: pd.DataFrame) -> pd.DataFrame:
    points = events[["grid_lat", "grid_lon"]].drop_duplicates().sort_values(["grid_lat", "grid_lon"]).reset_index(drop=True)
    frames = []
    lat_idx = lon_idx = None
    for year in range(2001, 2025):
        path = ROOT / "data" / "raw" / "era5_monthly_climate" / f"era5_monthly_temperature_precipitation_{year}.nc"
        with xr.open_dataset(path) as ds:
            if lat_idx is None:
                lat_values = ds["latitude"].to_numpy()
                lon_values = ds["longitude"].to_numpy()
                lat_idx = np.abs(lat_values[:, None] - points["grid_lat"].to_numpy()[None, :]).argmin(axis=0)
                lon_idx = np.abs(lon_values[:, None] - points["grid_lon"].to_numpy()[None, :]).argmin(axis=0)
            t2m = ds["t2m"].to_numpy()[:, lat_idx, lon_idx]
            tp = ds["tp"].to_numpy()[:, lat_idx, lon_idx]
            times = pd.to_datetime(ds["valid_time"].to_numpy())
            for month_index, timestamp in enumerate(times):
                frames.append(pd.DataFrame({
                    "grid_lat": points["grid_lat"], "grid_lon": points["grid_lon"],
                    "calendar_year": int(timestamp.year), "calendar_month": int(timestamp.month),
                    "t2m_k": t2m[month_index], "tp_m_day": tp[month_index],
                }))
        print(f"sampled climate grid {year}: {len(points):,} cells", flush=True)
    lookup = pd.concat(frames, ignore_index=True)
    for variable in ["t2m_k", "tp_m_day"]:
        grouped = lookup.groupby(["grid_lat", "grid_lon", "calendar_month"])[variable]
        mean = grouped.transform("mean")
        std = grouped.transform("std").replace(0, np.nan)
        lookup[f"{variable}_anomaly_z"] = (lookup[variable] - mean) / std
    lookup["hot_anomaly_z"] = lookup["t2m_k_anomaly_z"]
    lookup["dry_anomaly_z"] = -lookup["tp_m_day_anomaly_z"]
    return lookup


def weighted_mean(frame: pd.DataFrame, value: str, weight: str) -> float:
    valid = frame[value].notna() & frame[weight].gt(0)
    return float(np.average(frame.loc[valid, value], weights=frame.loc[valid, weight])) if valid.any() else np.nan


def annual_panel(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in events.groupby(["year", "city_id", "zone"], sort=True):
        rows.append({
            "year": int(keys[0]), "city_id": int(keys[1]), "zone": keys[2],
            "hot_anomaly_z": weighted_mean(group, "hot_anomaly_z", "event_repi_weight"),
            "dry_anomaly_z": weighted_mean(group, "dry_anomaly_z", "event_repi_weight"),
            "hot_anomaly_unweighted_z": float(group["hot_anomaly_z"].mean()),
            "dry_anomaly_unweighted_z": float(group["dry_anomaly_z"].mean()),
            "n_event_links": len(group),
        })
    climate = pd.DataFrame(rows)
    recurrent = pd.read_csv(RECURRENCE)
    recurrent = recurrent[recurrent["recurrence_fraction"] >= .5][["city_id", "zone", "pathway", "recurrence_fraction"]]
    panel = pd.read_csv(ANNUAL).merge(recurrent, on=["city_id", "zone"], how="inner", suffixes=("", "_recurrent"))
    panel = panel.merge(climate, on=["year", "city_id", "zone"], how="left", validate="one_to_one")
    coords = pd.read_csv(COORDS)[["city_id", "lon", "lat"]].drop_duplicates("city_id")
    panel = panel.merge(coords, on="city_id", how="left", validate="many_to_one")
    panel["pathway"] = panel["pathway_recurrent"]
    panel["unit_id"] = panel["city_id"].astype(str) + "__" + panel["zone"]
    panel["arle_density"] = panel["arle"] / panel["zone_area_km2"] * 1000
    panel["log1p_arle_density"] = np.log1p(panel["arle_density"].clip(lower=0))
    for prefix in ["", "_unweighted"]:
        hot = f"hot_anomaly{prefix}_z" if prefix else "hot_anomaly_z"
        dry = f"dry_anomaly{prefix}_z" if prefix else "dry_anomaly_z"
        interaction = f"hot_dry{prefix}_interaction"
        panel[interaction] = panel[hot] * panel[dry]
        for col in [hot, dry, interaction]:
            scale = panel[col].std(ddof=1)
            panel[f"std_{col}"] = (panel[col] - panel[col].mean()) / scale
    return panel


def fit(panel: pd.DataFrame, sample: str, aggregation: str) -> pd.DataFrame:
    suffix = "" if aggregation == "REPI-weighted" else "_unweighted"
    predictors = [f"std_hot_anomaly{suffix}_z" if suffix else "std_hot_anomaly_z",
                  f"std_dry_anomaly{suffix}_z" if suffix else "std_dry_anomaly_z",
                  f"std_hot_dry{suffix}_interaction" if suffix else "std_hot_dry_interaction"]
    frame = panel.copy()
    if sample != "All":
        frame = frame[frame["pathway"].eq(sample)]
    frame = frame.dropna(subset=["log1p_arle_density"] + predictors).set_index(["unit_id", "year"]).sort_index()
    result = PanelOLS(frame["log1p_arle_density"], frame[predictors], entity_effects=True, time_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
    rows = []
    for predictor in result.params.index:
        rows.append({"sample": sample, "aggregation": aggregation, "predictor": predictor,
                     "coefficient": result.params[predictor], "standard_error": result.std_errors[predictor],
                     "ci_low": result.params[predictor] - 1.96 * result.std_errors[predictor],
                     "ci_high": result.params[predictor] + 1.96 * result.std_errors[predictor],
                     "p_value": result.pvalues[predictor], "n_observations": result.nobs,
                     "n_units": frame.index.get_level_values("unit_id").nunique(), "r_squared_within": result.rsquared_within})
    return pd.DataFrame(rows)


def demean(frame: pd.DataFrame, col: str) -> pd.Series:
    return frame[col] - frame.groupby("unit_id")[col].transform("mean") - frame.groupby("year")[col].transform("mean") + frame[col].mean()


def draw(panel: pd.DataFrame, estimates: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
                         "axes.titlesize": 7.8, "axes.labelsize": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "savefig.transparent": True, "savefig.facecolor": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), gridspec_kw={"hspace": .48, "wspace": .34})
    order = ["hot", "dry", "interaction"]
    labels = ["Hot anomaly", "Dry anomaly", "Hot x dry"]
    primary = estimates[estimates["aggregation"].eq("REPI-weighted")]
    for offset, sample, color in [(-.16, "All", COLORS["all"]), (0, "Cropland-managed", COLORS["crop"]), (.16, "Open vegetation", COLORS["open"])]:
        sub = primary[primary["sample"].eq(sample)].copy()
        sub["key"] = sub["predictor"].map(lambda x: "interaction" if "interaction" in x else ("hot" if "hot" in x else "dry"))
        sub = sub.set_index("key").reindex(order)
        axes[0,0].errorbar(sub["coefficient"], np.arange(3)+offset,
                           xerr=[sub["coefficient"]-sub["ci_low"], sub["ci_high"]-sub["coefficient"]],
                           fmt="o", color=color, capsize=2.5, label=sample)
    axes[0,0].axvline(0, color=COLORS["axis"], linewidth=.7)
    axes[0,0].set_yticks(range(3), labels); axes[0,0].invert_yaxis(); axes[0,0].set_xlabel("Coefficient for log(1 + ARLE density), 95% CI")
    axes[0,0].legend(loc="upper center", bbox_to_anchor=(.5,-.20), ncol=3, frameon=False)
    analysis = panel.dropna(subset=["log1p_arle_density", "std_hot_anomaly_z", "std_dry_anomaly_z"]).copy()
    analysis["pressure_within"] = demean(analysis, "log1p_arle_density")
    analysis["hot_dry_score"] = (analysis["std_hot_anomaly_z"] + analysis["std_dry_anomaly_z"]) / 2
    analysis["climate_within"] = demean(analysis, "hot_dry_score")
    analysis["bin"] = pd.qcut(analysis["climate_within"], 10, labels=False, duplicates="drop")
    bins = analysis.groupby("bin", as_index=False).agg(x=("climate_within","mean"), y=("pressure_within","mean"), se=("pressure_within",lambda x:x.std()/np.sqrt(len(x))))
    axes[0,1].errorbar(bins["x"], bins["y"], yerr=1.96*bins["se"], fmt="o-", color=COLORS["all"], capsize=2)
    axes[0,1].axhline(0,color=COLORS["axis"],linewidth=.7); axes[0,1].set_xlabel("Within-unit hot-dry score"); axes[0,1].set_ylabel("Within-unit log(1 + ARLE density)")
    sensitivity = analysis.groupby(["city_id","city_name","country","lon","lat"], as_index=False).apply(lambda g: pd.Series({"climate_pressure_correlation":g["climate_within"].corr(g["pressure_within"])}), include_groups=False).reset_index(drop=True)
    land = gpd.read_file(LAND).to_crs(4326); land.plot(ax=axes[1,0], color="#F5F5EF", edgecolor="#D4D2C8", linewidth=.22)
    pts=axes[1,0].scatter(sensitivity["lon"],sensitivity["lat"],c=sensitivity["climate_pressure_correlation"],cmap="RdBu_r",vmin=-.65,vmax=.65,s=22,edgecolor="white",linewidth=.35)
    axes[1,0].set_xlim(-180,180);axes[1,0].set_ylim(-56,82);axes[1,0].set_xticks([-120,-60,0,60,120]);axes[1,0].set_yticks([-40,0,40,80]);axes[1,0].set_xlabel("Longitude");axes[1,0].set_ylabel("Latitude")
    cb=fig.colorbar(pts,ax=axes[1,0],orientation="horizontal",fraction=.05,pad=.19);cb.set_label("City-level climate-pressure correlation")
    comparison = estimates.copy(); comparison["key"] = comparison["predictor"].map(lambda x:"Hot x dry" if "interaction" in x else ("Hot" if "hot" in x else "Dry"))
    pivot=comparison[comparison["sample"].eq("All")].pivot(index="key",columns="aggregation",values="coefficient").reindex(["Hot","Dry","Hot x dry"])
    x=np.arange(3); width=.34
    axes[1,1].bar(x-width/2,pivot["REPI-weighted"],width,color=COLORS["all"],label="REPI-weighted")
    axes[1,1].bar(x+width/2,pivot["Event-unweighted"],width,color="#AEBBC9",label="Event-unweighted")
    axes[1,1].axhline(0,color=COLORS["axis"],linewidth=.7);axes[1,1].set_xticks(x,["Hot","Dry","Hot x dry"]);axes[1,1].set_ylabel("Two-way fixed-effects coefficient");axes[1,1].legend(frameon=False)
    titles=["a  Annual climate associations by pathway","b  Demeaned hot-dry relation","c  Spatial heterogeneity","d  Aggregation sensitivity"]
    for ax,title in zip(axes.ravel(),titles):
        ax.set_title(title,loc="left",fontweight="bold");ax.grid(axis="y",color=COLORS["grid"],linewidth=.4);ax.set_axisbelow(True)
        for spine in ax.spines.values(): spine.set_linewidth(.52);spine.set_color(COLORS["axis"])
    fig.suptitle("Climate anomalies modulate the intensity of recurrent 4.8-50 km fire pressure",fontsize=11,fontweight="bold",y=.99)
    for ext in ["png","pdf","svg","tiff"]:
        (FIG/ext).mkdir(parents=True,exist_ok=True); fig.savefig(FIG/ext/f"{STEM}.{ext}",dpi=600 if ext in ["png","tiff"] else None,bbox_inches="tight",transparent=True)
    plt.close(fig)
    sensitivity.to_csv(SOURCE/"figs28_city_climate_pressure_correlations.csv",index=False)


def write_text(panel: pd.DataFrame, estimates: pd.DataFrame) -> None:
    primary=estimates[estimates["aggregation"].eq("REPI-weighted")]
    def result(sample: str, key: str) -> pd.Series:
        sub=primary[primary["sample"].eq(sample)]
        return sub[sub["predictor"].str.contains(key)].iloc[0]
    covered_units = panel.loc[panel["hot_anomaly_z"].notna(), ["city_id", "zone"]].drop_duplicates().shape[0]
    covered_cities = panel.loc[panel["hot_anomaly_z"].notna(), "city_id"].nunique()
    lines=["# Recurrent outer pressure: annual climate context","",
           f"The analysis uses all {covered_units} recurrent outer city-zones in {covered_cities} cities, with {int(panel.dropna(subset=['hot_anomaly_z']).shape[0]):,} fire-active city-zone-years and event-month ERA5 anomalies.",
           "Two-way fixed-effects models absorb time-invariant city-zone differences and common annual shocks; standard errors are clustered by city-zone.",""]
    for sample in ["All","Cropland-managed","Open vegetation"]:
        for key,label in [("hot_anomaly","hot"),("dry_anomaly","dry"),("interaction","hot-by-dry interaction")]:
            row=result(sample,key)
            lines.append(f"- {sample}, {label}: beta={row.coefficient:.3f}, 95% CI [{row.ci_low:.3f}, {row.ci_high:.3f}], p={row.p_value:.3g}.")
    lines += ["", "These are conditional associations during observed fire months, not exogenous climate effects. The model does not establish smoke transport, exposure or policy causality."]
    (TEXT/"114_recurrent_outer_climate_panel_results_v1.md").write_text("\n".join(lines),encoding="utf-8")
    caption="**Figure S28 | Annual climate context of recurrent 4.8-50 km pressure systems.** Event-month ERA5 temperature and precipitation anomalies were aggregated to city-zone-years using event REPI weights. Two-way fixed-effects models include city-zone and year effects with city-zone-clustered standard errors. Panels show pathway-specific coefficients, a demeaned relation, spatial heterogeneity and event-unweighted sensitivity. Associations are conditional on observed fire months and are not causal climate or exposure estimates."
    (CAPTION/f"{STEM}_caption.md").write_text(caption,encoding="utf-8")


def main() -> None:
    for p in [OUT,SOURCE,TEXT,CAPTION]: p.mkdir(parents=True,exist_ok=True)
    if EVENT_CACHE.exists():
        events = pd.read_csv(EVENT_CACHE)
    else:
        raw = pd.read_csv(RAW_EVENT_CACHE) if RAW_EVENT_CACHE.exists() else pd.read_csv(COORDINATION_EVENT_CACHE)
        events = add_climate(raw)
    panel=annual_panel(events)
    estimates=pd.concat([fit(panel,sample,aggregation) for aggregation in ["REPI-weighted","Event-unweighted"] for sample in ["All","Cropland-managed","Open vegetation"]],ignore_index=True)
    panel.to_csv(OUT/"recurrent_outer_annual_climate_panel.csv.gz",index=False,compression="gzip")
    estimates.to_csv(OUT/"recurrent_outer_climate_fixed_effect_estimates.csv",index=False)
    panel.to_csv(SOURCE/"figs28_recurrent_outer_annual_climate_panel.csv.gz",index=False,compression="gzip")
    estimates.to_csv(SOURCE/"figs28_recurrent_outer_climate_fixed_effect_estimates.csv",index=False)
    draw(panel,estimates);write_text(panel,estimates);print(estimates.to_string(index=False))


if __name__=="__main__": main()
