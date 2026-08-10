from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import STRtree, points


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "viirs_snpp_c2_monthly"
P31_PATH = Path(__file__).with_name("P31_independent_viirs_validation.py")
CLASSIFICATION = (
    ROOT
    / "outputs"
    / "multidimensional_fire_activity_validation_pop1m"
    / "multidimensional_viirs_classification.csv"
)
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "07_upgrade_experiments"
    / "02_viirs_active_days"
)
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

SEED = 20260727
N_BOOT = 5_000
FRP_THRESHOLDS_MW = (50.0, 100.0, 200.0)
PRIMARY_FRP_THRESHOLD_MW = 100.0
METRIC_LABELS = {
    "detections_high": "High-confidence detections",
    "frp_high_mw": "Cumulative FRP",
    "active_days_high": "Active-fire days",
    "high_frp_days_100": "High-intensity days (FRP >=100 MW)",
}
COLORS = {
    "coral": "#D9856A",
    "teal": "#6FA79B",
    "blue": "#6595BF",
    "gold": "#D5A94F",
    "gray": "#7D8791",
}


def load_p31():
    spec = importlib.util.spec_from_file_location("p31_viirs", P31_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {P31_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg", "tiff"):
        (FIGURES / extension).mkdir(parents=True, exist_ok=True)


def source_files() -> list[Path]:
    files = sorted(RAW.glob("VNP14IMGML.20*.C2.*.csv.gz"))
    files = [
        path
        for path in files
        if 201201 <= int(re.search(r"\.(\d{6})\.", path.name).group(1)) <= 202312
    ]
    if len(files) != 144:
        raise ValueError(f"Expected 144 VIIRS files; found {len(files)}")
    return files


def prepare_spatial_index() -> tuple[gpd.GeoDataFrame, np.ndarray, Transformer, STRtree]:
    p31 = load_p31()
    zones = p31.build_zones()
    zone_wgs = zones.to_crs(4326)
    allowed_keys = np.array(sorted(p31.tile_keys(zone_wgs)), dtype=np.int32)
    transformer = Transformer.from_crs(4326, zones.crs, always_xy=True)
    tree = STRtree(zones.geometry.to_numpy())
    return zones, allowed_keys, transformer, tree


def extract_daily_metrics(
    zones: gpd.GeoDataFrame,
    allowed_keys: np.ndarray,
    transformer: Transformer,
    tree: STRtree,
) -> pd.DataFrame:
    cache = TABLES / "viirs_city_zone_annual_active_day_panel.parquet"
    if cache.exists():
        print(f"Using cached annual panel: {cache}", flush=True)
        return pd.read_parquet(cache)

    files = source_files()
    zone_lookup = (
        pd.DataFrame(zones.drop(columns="geometry"))
        .reset_index(names="zone_index")
        [["zone_index", "city_id", "city_name", "country", "region", "zone", "zone_area_km2"]]
    )
    base = zone_lookup.drop(columns="zone_index")
    usecols = ["YYYYMMDD", "Lat", "Lon", "FRP", "Confidence", "Type"]
    monthly_rows: list[pd.DataFrame] = []
    audit_rows: list[dict[str, int | str]] = []

    for file_index, path in enumerate(files, 1):
        day_parts: list[pd.DataFrame] = []
        raw_rows = vegetation_rows = candidate_rows = linked_rows = 0
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=500_000):
            raw_rows += len(chunk)
            chunk = chunk[chunk["Type"].eq(0)].copy()
            vegetation_rows += len(chunk)
            if chunk.empty:
                continue

            lat_tile = np.floor(chunk["Lat"]).clip(-90, 89).astype(np.int16)
            lon_tile = np.floor(chunk["Lon"]).clip(-180, 179).astype(np.int16)
            keys = (lat_tile.astype(np.int32) + 90) * 360 + (lon_tile.astype(np.int32) + 180)
            chunk = chunk[np.isin(keys, allowed_keys)].reset_index(drop=True)
            candidate_rows += len(chunk)
            if chunk.empty:
                continue

            x, y = transformer.transform(chunk["Lon"].to_numpy(), chunk["Lat"].to_numpy())
            point_index, zone_index = tree.query(points(x, y), predicate="within")
            if len(point_index) == 0:
                continue
            linked = chunk.iloc[point_index].reset_index(drop=True)
            linked["zone_index"] = zone_index
            linked = linked.merge(zone_lookup, on="zone_index", how="left", validate="many_to_one")
            linked_rows += len(linked)

            linked["date"] = pd.to_datetime(linked["YYYYMMDD"].astype(str), format="%Y%m%d")
            linked["high"] = linked["Confidence"].eq("H")
            linked["nominal_high"] = linked["Confidence"].isin(["N", "H"])
            linked["frp_high"] = linked["FRP"].where(linked["high"], 0.0)
            for threshold in FRP_THRESHOLDS_MW:
                linked[f"high_frp_{int(threshold)}"] = linked["high"] & linked["FRP"].ge(threshold)

            grouped = linked.groupby(["city_id", "zone", "date"], as_index=False).agg(
                detections_high=("high", "sum"),
                detections_nominal_high=("nominal_high", "sum"),
                frp_high_mw=("frp_high", "sum"),
                active_day_high=("high", "max"),
                active_day_nominal_high=("nominal_high", "max"),
                high_frp_day_50=("high_frp_50", "max"),
                high_frp_day_100=("high_frp_100", "max"),
                high_frp_day_200=("high_frp_200", "max"),
            )
            day_parts.append(grouped)

        month = int(re.search(r"\.(\d{6})\.", path.name).group(1))
        if day_parts:
            daily = pd.concat(day_parts, ignore_index=True)
            daily = daily.groupby(["city_id", "zone", "date"], as_index=False).agg(
                detections_high=("detections_high", "sum"),
                detections_nominal_high=("detections_nominal_high", "sum"),
                frp_high_mw=("frp_high_mw", "sum"),
                active_day_high=("active_day_high", "max"),
                active_day_nominal_high=("active_day_nominal_high", "max"),
                high_frp_day_50=("high_frp_day_50", "max"),
                high_frp_day_100=("high_frp_day_100", "max"),
                high_frp_day_200=("high_frp_day_200", "max"),
            )
            monthly = daily.groupby(["city_id", "zone"], as_index=False).agg(
                detections_high=("detections_high", "sum"),
                detections_nominal_high=("detections_nominal_high", "sum"),
                frp_high_mw=("frp_high_mw", "sum"),
                active_days_high=("active_day_high", "sum"),
                active_days_nominal_high=("active_day_nominal_high", "sum"),
                high_frp_days_50=("high_frp_day_50", "sum"),
                high_frp_days_100=("high_frp_day_100", "sum"),
                high_frp_days_200=("high_frp_day_200", "sum"),
            )
        else:
            monthly = pd.DataFrame(columns=["city_id", "zone"])

        monthly = base[["city_id", "zone"]].merge(monthly, on=["city_id", "zone"], how="left")
        metric_columns = [
            "detections_high",
            "detections_nominal_high",
            "frp_high_mw",
            "active_days_high",
            "active_days_nominal_high",
            "high_frp_days_50",
            "high_frp_days_100",
            "high_frp_days_200",
        ]
        monthly[metric_columns] = monthly[metric_columns].fillna(0)
        monthly["year"] = month // 100
        monthly["month"] = month % 100
        monthly_rows.append(monthly)
        audit_rows.append(
            {
                "source_file": path.name,
                "year_month": month,
                "raw_rows": raw_rows,
                "vegetation_rows": vegetation_rows,
                "coarse_candidate_rows": candidate_rows,
                "linked_rows": linked_rows,
            }
        )
        print(
            f"[{file_index:03d}/144] {month}: raw={raw_rows:,}, type0={vegetation_rows:,}, "
            f"coarse={candidate_rows:,}, links={linked_rows:,}",
            flush=True,
        )

    monthly_all = pd.concat(monthly_rows, ignore_index=True)
    metrics = [
        "detections_high",
        "detections_nominal_high",
        "frp_high_mw",
        "active_days_high",
        "active_days_nominal_high",
        "high_frp_days_50",
        "high_frp_days_100",
        "high_frp_days_200",
    ]
    annual = monthly_all.groupby(["city_id", "zone", "year"], as_index=False)[metrics].sum()
    annual = annual.merge(base, on=["city_id", "zone"], how="left", validate="many_to_one")
    annual["observation_fraction"] = 1.0
    annual.loc[annual["year"].eq(2012), "observation_fraction"] = 347 / 366
    for metric in metrics:
        annual[f"{metric}_annualized"] = annual[metric] / annual["observation_fraction"]
        annual[f"{metric}_density"] = (
            annual[f"{metric}_annualized"] / annual["zone_area_km2"] * 1_000
        )
    annual.to_parquet(cache, index=False)
    monthly_all.to_parquet(TABLES / "viirs_city_zone_monthly_active_day_panel.parquet", index=False)
    pd.DataFrame(audit_rows).to_csv(TABLES / "viirs_active_day_extraction_audit.csv", index=False)
    return annual


def add_outcome_blind_classification(annual: pd.DataFrame) -> pd.DataFrame:
    classification = pd.read_csv(CLASSIFICATION)
    classification["early_recurrent"] = classification["early_recurrent"].astype(bool)
    merged = annual.merge(
        classification,
        on=["city_id", "zone"],
        how="left",
        validate="many_to_one",
    )
    if merged["early_recurrent"].isna().any():
        raise ValueError("VIIRS rows missing early GFA classification")
    return merged


def aggregate_units(data: pd.DataFrame, metric: str) -> pd.DataFrame:
    return (
        data.groupby(
            [
                "city_id",
                "city_name",
                "country",
                "region",
                "zone",
                "zone_area_km2",
                "early_recurrent",
            ],
            as_index=False,
        )
        .agg(total=(metric, "sum"), exposure_years=("year", "nunique"))
    )


def density_ratio(unit: pd.DataFrame) -> float:
    grouped = unit.groupby("early_recurrent").agg(
        total=("total", "sum"),
        exposure=("zone_area_km2", lambda values: float(values.sum())),
    )
    if set(grouped.index) != {False, True}:
        return np.nan
    density = grouped["total"] / grouped["exposure"]
    return float(density.loc[True] / density.loc[False])


def city_bootstrap(unit: pd.DataFrame, draws: int = N_BOOT) -> np.ndarray:
    city_group = (
        unit.groupby(["city_id", "early_recurrent"], as_index=False)
        .agg(total=("total", "sum"), exposure=("zone_area_km2", "sum"))
    )
    cities = city_group["city_id"].drop_duplicates().to_numpy()
    totals = (
        city_group.pivot(index="city_id", columns="early_recurrent", values="total")
        .reindex(index=cities, columns=[False, True], fill_value=0)
        .fillna(0)
        .to_numpy()
    )
    exposure = (
        city_group.pivot(index="city_id", columns="early_recurrent", values="exposure")
        .reindex(index=cities, columns=[False, True], fill_value=0)
        .fillna(0)
        .to_numpy()
    )
    rng = np.random.default_rng(SEED)
    frequencies = rng.multinomial(len(cities), np.full(len(cities), 1 / len(cities)), size=draws)
    sampled_total = frequencies @ totals
    sampled_exposure = frequencies @ exposure
    with np.errstate(divide="ignore", invalid="ignore"):
        sampled_density = sampled_total / sampled_exposure
        ratios = sampled_density[:, 1] / sampled_density[:, 0]
    return ratios[np.isfinite(ratios)]


def summarize_contracts(annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    contracts = [
        ("High-confidence detections", "detections_high_annualized", 2012),
        ("Cumulative FRP", "frp_high_mw_annualized", 2012),
        ("Active-fire days", "active_days_high_annualized", 2012),
        ("High-intensity days (FRP >=50 MW)", "high_frp_days_50_annualized", 2012),
        ("High-intensity days (FRP >=100 MW)", "high_frp_days_100_annualized", 2012),
        ("High-intensity days (FRP >=200 MW)", "high_frp_days_200_annualized", 2012),
        ("Active-fire days, complete years", "active_days_high", 2013),
        ("Cumulative FRP, complete years", "frp_high_mw", 2013),
        ("Nominal + high active days", "active_days_nominal_high_annualized", 2012),
    ]
    rows: list[dict[str, float | int | str]] = []
    boot_rows: list[pd.DataFrame] = []
    for label, metric, start_year in contracts:
        data = annual[annual["year"].between(start_year, 2023)]
        unit = aggregate_units(data, metric)
        estimate = density_ratio(unit)
        bootstrap = city_bootstrap(unit)
        rows.append(
            {
                "contract": label,
                "metric": metric,
                "start_year": start_year,
                "density_ratio": estimate,
                "ci_low": np.quantile(bootstrap, 0.025),
                "ci_high": np.quantile(bootstrap, 0.975),
                "n_units": len(unit),
                "n_cities": unit["city_id"].nunique(),
            }
        )
        boot_rows.append(pd.DataFrame({"contract": label, "density_ratio": bootstrap}))
    return pd.DataFrame(rows), pd.concat(boot_rows, ignore_index=True)


def stability_audit(annual: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        ("Cumulative FRP", "frp_high_mw_annualized"),
        ("Active-fire days", "active_days_high_annualized"),
        ("High-intensity days", "high_frp_days_100_annualized"),
    ]
    rows: list[dict[str, float | str | int]] = []
    for label, metric in metrics:
        for zone, data in annual.groupby("zone"):
            unit = aggregate_units(data, metric)
            rows.append(
                {
                    "audit": "zone",
                    "omitted_region": "",
                    "stratum": zone,
                    "metric": label,
                    "density_ratio": density_ratio(unit),
                    "n_cities": unit["city_id"].nunique(),
                }
            )
        for region in sorted(annual["region"].dropna().unique()):
            data = annual[annual["region"].ne(region)]
            unit = aggregate_units(data, metric)
            rows.append(
                {
                    "audit": "leave_region_out",
                    "omitted_region": region,
                    "stratum": "all",
                    "metric": label,
                    "density_ratio": density_ratio(unit),
                    "n_cities": unit["city_id"].nunique(),
                }
            )
    return pd.DataFrame(rows)


def annual_series(annual: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        annual.groupby(["year", "early_recurrent"], as_index=False)
        .agg(total=("active_days_high_annualized", "sum"), area=("zone_area_km2", "sum"))
    )
    grouped["density"] = grouped["total"] / grouped["area"] * 1_000
    return grouped


def save_figure(fig: plt.Figure, stem: str) -> None:
    for extension in ("png", "pdf", "svg", "tiff"):
        kwargs = {"transparent": True, "bbox_inches": "tight"}
        if extension in {"png", "tiff"}:
            kwargs["dpi"] = 400
        fig.savefig(FIGURES / extension / f"{stem}.{extension}", **kwargs)


def panel_label(
    ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.06
) -> None:
    ax.text(
        x,
        y,
        label.upper(),
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        ha="left",
        color="#34434D",
        clip_on=False,
    )


def draw_figures(
    annual: pd.DataFrame,
    contracts: pd.DataFrame,
    stability: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "axes.labelweight": "normal",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6), constrained_layout=True)

    primary_names = [
        "High-confidence detections",
        "Cumulative FRP",
        "Active-fire days",
        "High-intensity days (FRP >=100 MW)",
    ]
    primary = contracts.set_index("contract").loc[primary_names].reset_index()
    positions = np.arange(len(primary))[::-1]
    axes[0, 0].errorbar(
        primary["density_ratio"],
        positions,
        xerr=[
            primary["density_ratio"] - primary["ci_low"],
            primary["ci_high"] - primary["density_ratio"],
        ],
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["blue"],
        capsize=3,
    )
    axes[0, 0].axvline(1, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[0, 0].set_yticks(positions, primary["contract"])
    axes[0, 0].set_xlabel("Early-recurrent / other-unit density ratio")
    axes[0, 0].set_title("Independent VIIRS dimensions", loc="left", fontweight="bold")

    series = annual_series(annual)
    for recurrent, color, label in (
        (False, COLORS["gray"], "Other units"),
        (True, COLORS["coral"], "Early-recurrent units"),
    ):
        data = series[series["early_recurrent"].eq(recurrent)]
        axes[0, 1].plot(data["year"], data["density"], marker="o", ms=3, color=color, label=label)
    axes[0, 1].set_xlabel("Year")
    axes[0, 1].set_ylabel("Active-fire days per 1,000 km²")
    axes[0, 1].set_title("Annual active-fire-day density", loc="left", fontweight="bold")
    axes[0, 1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)

    zone = stability[stability["audit"].eq("zone")].copy()
    zone["label"] = zone["metric"] + " | " + zone["stratum"].map(
        {
            "periurban_4p8_25km": "4.8-25 km",
            "extended_25_50km": "25-50 km",
        }
    )
    positions = np.arange(len(zone))[::-1]
    axes[1, 0].scatter(zone["density_ratio"], positions, color=COLORS["teal"], s=32)
    axes[1, 0].axvline(1, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[1, 0].set_yticks(positions, zone["label"])
    axes[1, 0].set_xlabel("Density ratio")
    axes[1, 0].set_title("Zone-specific stability", loc="left", fontweight="bold")

    threshold_names = [
        "High-intensity days (FRP >=50 MW)",
        "High-intensity days (FRP >=100 MW)",
        "High-intensity days (FRP >=200 MW)",
    ]
    threshold = contracts.set_index("contract").loc[threshold_names].reset_index()
    x = np.array([50, 100, 200])
    axes[1, 1].errorbar(
        x,
        threshold["density_ratio"],
        yerr=[
            threshold["density_ratio"] - threshold["ci_low"],
            threshold["ci_high"] - threshold["density_ratio"],
        ],
        fmt="o-",
        color=COLORS["gold"],
        ecolor=COLORS["gold"],
        capsize=3,
    )
    axes[1, 1].axhline(1, color="#8A8A8A", linestyle="--", linewidth=0.9)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xlabel("Detection-level FRP threshold (MW)")
    axes[1, 1].set_ylabel("High-intensity-day density ratio")
    axes[1, 1].set_title("Intensity-threshold sensitivity", loc="left", fontweight="bold")

    for axis, letter in zip(axes.flat, "abcd"):
        panel_label(axis, letter)
        axis.spines[["top", "right"]].set_visible(True)
        axis.grid(False)
    save_figure(fig, "FigS10_viirs_active_day_intensity_validation_v1")
    plt.close(fig)


def write_report(
    annual: pd.DataFrame,
    contracts: pd.DataFrame,
    stability: pd.DataFrame,
) -> pd.DataFrame:
    by_contract = contracts.set_index("contract")
    frp = by_contract.loc["Cumulative FRP"]
    active = by_contract.loc["Active-fire days"]
    intense = by_contract.loc["High-intensity days (FRP >=100 MW)"]
    complete_active = by_contract.loc["Active-fire days, complete years"]
    leave = stability[stability["audit"].eq("leave_region_out")]
    zone = stability[stability["audit"].eq("zone")]

    full = bool(frp["ci_low"] > 1 and active["ci_low"] > 1)
    directional = bool(frp["density_ratio"] > 1 and active["density_ratio"] > 1)
    status = "full" if full else "directional" if directional else "fail"
    gate = pd.DataFrame(
        [
            {
                "gate": "A2_viirs_multidimensional_activity",
                "status": status,
                "frp_ci_low": frp["ci_low"],
                "active_day_ci_low": active["ci_low"],
                "decision_rule": (
                    "Full when high-confidence cumulative-FRP and active-fire-day "
                    "density-ratio 95% whole-city bootstrap intervals are both above one."
                ),
            }
        ]
    )
    gate.to_csv(TABLES / "A2_gate_decision.csv", index=False)

    text = f"""# A2 VIIRS active-day and fire-intensity validation

## Frozen design

The validation used all 144 monthly S-NPP/VIIRS VNP14IMGML Collection 2 version 04 files from 20 January 2012 through December 2023. Only presumed vegetation fires (Type=0) entered analysis. A city-zone active-fire day was counted once when at least one high-confidence detection occurred, regardless of the number of same-day pixels. A high-intensity day required at least one high-confidence detection with detection-level FRP at or above 100 MW; 50 and 200 MW were prespecified sensitivity thresholds.

The exposure classification was fixed from 2002-2011 GFA observations and therefore preceded every VIIRS outcome. Density ratios compare early-recurrent with other city-zones using whole-city bootstrap resampling. The partial 2012 record was annualized and separately tested by exclusion.

## Results

- High-confidence cumulative-FRP density ratio: {frp.density_ratio:.3f} (95% whole-city bootstrap CI {frp.ci_low:.3f} to {frp.ci_high:.3f}).
- High-confidence active-fire-day density ratio: {active.density_ratio:.3f} (95% CI {active.ci_low:.3f} to {active.ci_high:.3f}).
- High-intensity-day density ratio at 100 MW: {intense.density_ratio:.3f} (95% CI {intense.ci_low:.3f} to {intense.ci_high:.3f}).
- Excluding incomplete 2012, the active-fire-day ratio was {complete_active.density_ratio:.3f} (95% CI {complete_active.ci_low:.3f} to {complete_active.ci_high:.3f}).
- Zone-specific FRP, active-day and high-intensity-day ratios ranged from {zone.density_ratio.min():.3f} to {zone.density_ratio.max():.3f}.
- Leave-one-region-out ratios ranged from {leave.density_ratio.min():.3f} to {leave.density_ratio.max():.3f}.

## Gate

**A2 status: {status.upper()}.**

A full result requires both cumulative FRP and active-fire-day bootstrap intervals to remain above one. VIIRS validates later active-fire occurrence, duration in days and radiative intensity; it does not by itself establish burned area, smoke dose, ecological damage or causal policy effects.
"""
    (OUT / "A2_viirs_active_day_intensity_results.md").write_text(text, encoding="utf-8")
    return gate


def main() -> None:
    ensure_dirs()
    zones, allowed_keys, transformer, tree = prepare_spatial_index()
    annual = extract_daily_metrics(zones, allowed_keys, transformer, tree)
    annual = add_outcome_blind_classification(annual)
    annual.to_parquet(TABLES / "viirs_city_zone_annual_active_day_analysis_panel.parquet", index=False)

    contracts, bootstrap = summarize_contracts(annual)
    stability = stability_audit(annual)
    contracts.to_csv(TABLES / "viirs_active_day_contracts.csv", index=False)
    bootstrap.to_csv(
        TABLES / "viirs_active_day_city_bootstrap.csv.gz",
        index=False,
        compression="gzip",
    )
    stability.to_csv(TABLES / "viirs_active_day_stability_audit.csv", index=False)
    draw_figures(annual, contracts, stability)
    gate = write_report(annual, contracts, stability)

    print(gate.to_string(index=False), flush=True)
    print(
        contracts[
            contracts["contract"].isin(
                [
                    "High-confidence detections",
                    "Cumulative FRP",
                    "Active-fire days",
                    "High-intensity days (FRP >=100 MW)",
                ]
            )
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
