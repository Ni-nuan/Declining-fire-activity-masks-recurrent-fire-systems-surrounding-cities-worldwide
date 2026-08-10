from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import kendalltau


ROOT = Path(__file__).resolve().parents[1]
GHSL = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
GFA_IGNITIONS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_ignitions"
CITY_LAYER = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
YEARS = list(range(2002, 2024))

BANDS = [
    ("urban_core", 0, 0),
    ("wui_0_2p4km", 0, 2_400),
    ("wui_2p4_4p8km", 2_400, 4_800),
    ("periurban_4p8_10km", 4_800, 10_000),
    ("periurban_10_25km", 10_000, 25_000),
    ("extended_25_50km", 25_000, 50_000),
]

ZONE_MAP = {
    "wui_0_2p4km": "near_edge_0_4p8km",
    "wui_2p4_4p8km": "near_edge_0_4p8km",
    "periurban_4p8_10km": "periurban_4p8_25km",
    "periurban_10_25km": "periurban_4p8_25km",
    "extended_25_50km": "extended_25_50km",
}

TREND_METRICS = [
    "n_fire_city_matches",
    "unique_fire_ids",
    "total_fire_size",
    "fire_matches_per_1000km2",
    "fire_size_per_1000km2",
    "cities_with_fire",
]


def clean_columns(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    frame = frame.copy()
    frame.columns = [str(col).replace("\ufeff", "") for col in frame.columns]
    for col in frame.select_dtypes(include="object").columns:
        frame[col] = frame[col].map(lambda x: x.replace("\ufeff", "") if isinstance(x, str) else x)
    return frame


def load_cities(min_pop: float | None, top_n: int | None) -> gpd.GeoDataFrame:
    cities = gpd.read_file(GHSL, layer=CITY_LAYER)
    cities = clean_columns(cities)
    cities = cities[
        [
            "ID_UC_G0",
            "GC_UCN_MAI_2025",
            "GC_CNT_GAD_2025",
            "GC_POP_TOT_2025",
            "GC_UCA_KM2_2025",
            "geometry",
        ]
    ].rename(
        columns={
            "ID_UC_G0": "city_id",
            "GC_UCN_MAI_2025": "city_name",
            "GC_CNT_GAD_2025": "country",
            "GC_POP_TOT_2025": "pop_2025",
            "GC_UCA_KM2_2025": "area_km2_2025",
        }
    )
    cities = cities.sort_values("pop_2025", ascending=False).reset_index(drop=True)
    if min_pop is not None:
        cities = cities[cities["pop_2025"] >= min_pop].copy()
    if top_n is not None:
        cities = cities.head(top_n).copy()
    cities = cities.reset_index(drop=True)
    cities["rank_pop"] = np.arange(1, len(cities) + 1)
    cities["geometry"] = cities.geometry.buffer(0)
    return cities


def make_city_bands(cities: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    records = []
    for _, row in cities.iterrows():
        core = row.geometry
        for label, inner, outer in BANDS:
            if label == "urban_core":
                geom = core
            else:
                geom = core.buffer(outer).difference(core.buffer(inner))
            records.append(
                {
                    "city_id": row.city_id,
                    "city_name": row.city_name,
                    "country": row.country,
                    "rank_pop": row.rank_pop,
                    "pop_2025": row.pop_2025,
                    "area_km2_2025": row.area_km2_2025,
                    "band": label,
                    "inner_m": inner,
                    "outer_m": outer,
                    "band_area_km2": geom.area / 1_000_000,
                    "geometry": geom,
                }
            )
    return gpd.GeoDataFrame(records, crs=cities.crs).to_crs("EPSG:4326")


def read_ignitions(year: int) -> gpd.GeoDataFrame:
    path = GFA_IGNITIONS / f"GFA_v20240409_ignitions_{year}.shp"
    cols = ["fire_ID", "size", "duration", "speed", "start_date", "landcover", "geometry"]
    fires = gpd.read_file(path, columns=cols, engine="pyogrio").to_crs("EPSG:4326")
    fires["year"] = year
    fires["year_fire_id"] = fires["year"].astype(str) + "_" + fires["fire_ID"].astype(str)
    return fires


def complete_city_year_band(city_year: pd.DataFrame, bands: pd.DataFrame) -> pd.DataFrame:
    city_cols = [
        "city_id",
        "city_name",
        "country",
        "rank_pop",
        "pop_2025",
        "area_km2_2025",
        "band",
        "inner_m",
        "outer_m",
        "band_area_km2",
    ]
    base = bands[city_cols].copy()
    years = pd.DataFrame({"year": YEARS})
    full = years.merge(base, how="cross")
    merged = full.merge(
        city_year,
        on=["year", "city_id", "city_name", "country", "rank_pop", "band", "inner_m", "outer_m"],
        how="left",
        suffixes=("", "_obs"),
    )
    for col in ["n_fires", "unique_fire_ids", "total_fire_size"]:
        merged[col] = merged[col].fillna(0)
    for col in ["mean_duration", "mean_speed"]:
        merged[col] = merged[col].where(merged["n_fires"] > 0)
    merged["fire_matches_per_1000km2"] = merged["n_fires"] / merged["band_area_km2"] * 1000
    merged["fire_size_per_1000km2"] = merged["total_fire_size"] / merged["band_area_km2"] * 1000
    keep_cols = city_cols[:4] + ["year"] + city_cols[4:] + [
        "n_fires",
        "unique_fire_ids",
        "total_fire_size",
        "mean_duration",
        "mean_speed",
        "fire_matches_per_1000km2",
        "fire_size_per_1000km2",
    ]
    return merged[keep_cols].sort_values(["year", "rank_pop", "inner_m", "outer_m"])


def summarize_year(year: int, bands: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fires = read_ignitions(year)
    joined = gpd.sjoin(
        fires,
        bands[
            [
                "city_id",
                "city_name",
                "country",
                "rank_pop",
                "band",
                "inner_m",
                "outer_m",
                "band_area_km2",
                "geometry",
            ]
        ],
        how="inner",
        predicate="within",
    )
    joined = pd.DataFrame(joined.drop(columns=["geometry", "index_right"]))
    joined["year"] = year

    city_year = (
        joined.groupby(["year", "city_id", "city_name", "country", "rank_pop", "band", "inner_m", "outer_m"], as_index=False)
        .agg(
            n_fires=("year_fire_id", "count"),
            unique_fire_ids=("year_fire_id", "nunique"),
            total_fire_size=("size", "sum"),
            mean_duration=("duration", "mean"),
            mean_speed=("speed", "mean"),
        )
    )
    landcover = (
        joined.groupby(["year", "band", "landcover"], as_index=False)
        .agg(n_fire_city_matches=("year_fire_id", "count"), total_fire_size=("size", "sum"))
        .sort_values(["year", "band", "n_fire_city_matches"], ascending=[True, True, False])
    )
    return city_year, landcover


def annual_from_city_year(city_year: pd.DataFrame) -> pd.DataFrame:
    annual = (
        city_year.groupby(["year", "band", "inner_m", "outer_m"], as_index=False)
        .agg(
            n_fire_city_matches=("n_fires", "sum"),
            unique_fire_ids=("unique_fire_ids", "sum"),
            total_fire_size=("total_fire_size", "sum"),
            cities_with_fire=("n_fires", lambda x: int((x > 0).sum())),
            sum_band_area_km2=("band_area_km2", "sum"),
            mean_band_area_km2=("band_area_km2", "mean"),
        )
        .sort_values(["year", "inner_m", "outer_m"])
    )
    annual["fire_matches_per_1000km2"] = annual["n_fire_city_matches"] / annual["sum_band_area_km2"] * 1000
    annual["fire_size_per_1000km2"] = annual["total_fire_size"] / annual["sum_band_area_km2"] * 1000
    return annual


def sen_slope(x: np.ndarray, y: np.ndarray) -> float:
    slopes = []
    for i in range(len(x) - 1):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        mask = dx != 0
        slopes.extend((dy[mask] / dx[mask]).tolist())
    return float(np.median(slopes)) if slopes else np.nan


def mk_sen_for_series(frame: pd.DataFrame, metric: str) -> dict:
    data = frame[["year", metric]].dropna().sort_values("year")
    if len(data) < 4:
        return {
            "n_years": len(data),
            "sen_slope_per_year": np.nan,
            "kendall_tau": np.nan,
            "mk_p_value": np.nan,
            "trend_direction": "insufficient",
        }
    x = data["year"].to_numpy(dtype=float)
    y = data[metric].to_numpy(dtype=float)
    slope = sen_slope(x, y)
    tau, pvalue = kendalltau(x, y, nan_policy="omit")
    if pd.isna(slope) or pd.isna(pvalue) or pvalue >= 0.05:
        direction = "not_significant"
    elif slope > 0:
        direction = "increasing"
    elif slope < 0:
        direction = "decreasing"
    else:
        direction = "not_significant"
    return {
        "n_years": len(data),
        "sen_slope_per_year": slope,
        "kendall_tau": float(tau) if not pd.isna(tau) else np.nan,
        "mk_p_value": float(pvalue) if not pd.isna(pvalue) else np.nan,
        "trend_direction": direction,
    }


def annual_band_trends(annual: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for band, group in annual.groupby("band"):
        for metric in TREND_METRICS:
            row = {"scale": "band", "band": band, "metric": metric}
            row.update(mk_sen_for_series(group, metric))
            rows.append(row)
    out = pd.DataFrame(rows)
    out["band_order"] = out["band"].map({band: i for i, (band, _, _) in enumerate(BANDS)})
    return out.sort_values(["band_order", "metric"]).drop(columns="band_order")


def make_zone_city_year(city_year: pd.DataFrame) -> pd.DataFrame:
    noncore = city_year[city_year["band"] != "urban_core"].copy()
    noncore["zone"] = noncore["band"].map(ZONE_MAP)
    zone_year = (
        noncore.groupby(["year", "city_id", "city_name", "country", "rank_pop", "pop_2025", "zone"], as_index=False)
        .agg(
            n_fires=("n_fires", "sum"),
            unique_fire_ids=("unique_fire_ids", "sum"),
            total_fire_size=("total_fire_size", "sum"),
            zone_area_km2=("band_area_km2", "sum"),
            mean_duration=("mean_duration", "mean"),
            mean_speed=("mean_speed", "mean"),
        )
    )
    zone_year["fire_density_per_1000km2"] = zone_year["n_fires"] / zone_year["zone_area_km2"] * 1000
    zone_year["fire_size_density_per_1000km2"] = zone_year["total_fire_size"] / zone_year["zone_area_km2"] * 1000
    return zone_year.sort_values(["year", "rank_pop", "zone"])


def city_zone_trends(zone_year: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = ["n_fires", "total_fire_size", "fire_density_per_1000km2", "fire_size_density_per_1000km2"]
    group_cols = ["city_id", "city_name", "country", "rank_pop", "pop_2025", "zone"]
    for keys, group in zone_year.groupby(group_cols):
        values = dict(zip(group_cols, keys))
        for metric in metrics:
            row = {**values, "metric": metric}
            row.update(mk_sen_for_series(group.rename(columns={metric: "value"}), "value"))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["metric", "zone", "mk_p_value", "rank_pop"])


def window_summary(zone_year: pd.DataFrame) -> pd.DataFrame:
    windows = [
        ("w3", 2002, 2004, 2021, 2023),
        ("w5", 2002, 2006, 2019, 2023),
        ("w7", 2002, 2008, 2017, 2023),
    ]
    rows = []
    group_cols = ["city_id", "city_name", "country", "rank_pop", "pop_2025", "zone"]
    for label, e0, e1, r0, r1 in windows:
        for keys, group in zone_year.groupby(group_cols):
            values = dict(zip(group_cols, keys))
            early = group[group["year"].between(e0, e1)]
            recent = group[group["year"].between(r0, r1)]
            rows.append(
                {
                    **values,
                    "window": label,
                    "early_years": f"{e0}-{e1}",
                    "recent_years": f"{r0}-{r1}",
                    "early_mean_fires": early["n_fires"].mean(),
                    "recent_mean_fires": recent["n_fires"].mean(),
                    "fire_change_mean": recent["n_fires"].mean() - early["n_fires"].mean(),
                    "early_mean_density": early["fire_density_per_1000km2"].mean(),
                    "recent_mean_density": recent["fire_density_per_1000km2"].mean(),
                    "density_change_mean": recent["fire_density_per_1000km2"].mean()
                    - early["fire_density_per_1000km2"].mean(),
                }
            )
    return pd.DataFrame(rows)


def agreement_summary(windows: pd.DataFrame) -> pd.DataFrame:
    wide = windows.pivot_table(
        index=["city_id", "city_name", "country", "rank_pop", "pop_2025", "zone"],
        columns="window",
        values="density_change_mean",
        aggfunc="first",
    ).reset_index()
    for win in ["w3", "w5", "w7"]:
        wide[f"{win}_sign"] = np.sign(wide[win]).replace({-1.0: "decrease", 0.0: "zero", 1.0: "increase"})
    wide["all_windows_same_sign"] = (wide["w3_sign"] == wide["w5_sign"]) & (wide["w5_sign"] == wide["w7_sign"])
    wide["all_windows_increase"] = wide["all_windows_same_sign"] & (wide["w5_sign"] == "increase")
    wide["all_windows_decrease"] = wide["all_windows_same_sign"] & (wide["w5_sign"] == "decrease")
    return wide


def md_table(frame: pd.DataFrame) -> str:
    text = frame.copy()
    for col in text.columns:
        if pd.api.types.is_float_dtype(text[col]):
            text[col] = text[col].map(lambda x: "" if pd.isna(x) else f"{x:.4g}")
    rows = ["| " + " | ".join(text.columns) + " |", "| " + " | ".join(["---"] * len(text.columns)) + " |"]
    for _, row in text.iterrows():
        rows.append("| " + " | ".join(str(row[col]) for col in text.columns) + " |")
    return "\n".join(rows)


def write_report(
    out_dir: Path,
    sample_label: str,
    cities: pd.DataFrame,
    annual: pd.DataFrame,
    band_trends: pd.DataFrame,
    city_trends: pd.DataFrame,
    agreement: pd.DataFrame,
) -> None:
    latest = (
        annual[annual["year"].between(2019, 2023)]
        .groupby(["band", "inner_m", "outer_m"], as_index=False)
        .agg(
            mean_annual_matches=("n_fire_city_matches", "mean"),
            mean_unique_fires=("unique_fire_ids", "mean"),
            mean_size=("total_fire_size", "mean"),
            mean_density=("fire_matches_per_1000km2", "mean"),
            mean_cities_with_fire=("cities_with_fire", "mean"),
        )
        .sort_values(["inner_m", "outer_m"])
    )
    key_trends = band_trends[
        band_trends["metric"].isin(["n_fire_city_matches", "fire_matches_per_1000km2", "total_fire_size"])
    ]
    city_density = city_trends[city_trends["metric"] == "fire_density_per_1000km2"].copy()
    sig_city = city_density[city_density["trend_direction"].isin(["increasing", "decreasing"])]
    sig_counts = (
        sig_city.groupby(["zone", "trend_direction"], as_index=False)
        .agg(n_cities=("city_id", "nunique"))
        .sort_values(["zone", "trend_direction"])
    )
    top_increase = city_density[city_density["trend_direction"] == "increasing"].sort_values(
        ["sen_slope_per_year", "mk_p_value"], ascending=[False, True]
    ).head(15)
    robust_counts = pd.DataFrame(
        [
            {"class": "all_windows_increase", "n_city_zones": int(agreement["all_windows_increase"].sum())},
            {"class": "all_windows_decrease", "n_city_zones": int(agreement["all_windows_decrease"].sum())},
            {"class": "same_sign_any_direction", "n_city_zones": int(agreement["all_windows_same_sign"].sum())},
        ]
    )
    lines = [
        f"# Main Distance-Gradient Analysis: {sample_label}",
        "",
        f"Cities sampled: {len(cities)}",
        f"Population range: {cities['pop_2025'].min():.0f}-{cities['pop_2025'].max():.0f}",
        "Years used: 2002-2023",
        "",
        "Zero-fire city-year-band combinations are retained as zeros for city-level trend analysis.",
        "",
        "## Mean Annual Signal, 2019-2023",
        "",
        md_table(latest),
        "",
        "## Band-Level MK/Sen Trends",
        "",
        md_table(key_trends[["band", "metric", "sen_slope_per_year", "kendall_tau", "mk_p_value", "trend_direction"]]),
        "",
        "## Significant City-Zone Density Trend Counts",
        "",
        md_table(sig_counts),
        "",
        "## Window Sensitivity Agreement",
        "",
        md_table(robust_counts),
        "",
        "## Top Significant City-Zone Density Increases",
        "",
        md_table(top_increase[["rank_pop", "city_name", "country", "zone", "sen_slope_per_year", "kendall_tau", "mk_p_value"]]),
    ]
    (out_dir / "main_distance_gradient_report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Main distance-gradient fire analysis for GHSL urban centres.")
    parser.add_argument("--sample-label", default="pop1m")
    parser.add_argument("--min-pop", type=float, default=1_000_000)
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "main_analysis_pop1m")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cities = load_cities(min_pop=args.min_pop, top_n=args.top_n)
    bands = make_city_bands(cities)
    cities.drop(columns="geometry").to_csv(args.out / "selected_cities.csv", index=False, encoding="utf-8-sig")
    bands.drop(columns="geometry").to_csv(args.out / "city_bands.csv", index=False, encoding="utf-8-sig")

    city_parts = []
    landcover_parts = []
    for year in YEARS:
        print(f"Processing {year} for {len(cities)} cities...")
        city_year, landcover = summarize_year(year, bands)
        city_parts.append(city_year)
        landcover_parts.append(landcover)

    observed_city_year = pd.concat(city_parts, ignore_index=True)
    city_year = complete_city_year_band(observed_city_year, bands.drop(columns="geometry"))
    annual = annual_from_city_year(city_year)
    landcover = pd.concat(landcover_parts, ignore_index=True)
    band_trends = annual_band_trends(annual)
    zone_year = make_zone_city_year(city_year)
    city_trends = city_zone_trends(zone_year)
    windows = window_summary(zone_year)
    agreement = agreement_summary(windows)

    observed_city_year.to_csv(args.out / "observed_city_year_band_summary.csv", index=False, encoding="utf-8-sig")
    city_year.to_csv(args.out / "city_year_band_summary.csv", index=False, encoding="utf-8-sig")
    annual.to_csv(args.out / "annual_band_summary.csv", index=False, encoding="utf-8-sig")
    landcover.to_csv(args.out / "landcover_band_year_summary.csv", index=False, encoding="utf-8-sig")
    band_trends.to_csv(args.out / "mk_sen_band_trends.csv", index=False, encoding="utf-8-sig")
    zone_year.to_csv(args.out / "city_zone_year_summary.csv", index=False, encoding="utf-8-sig")
    city_trends.to_csv(args.out / "mk_sen_city_zone_trends.csv", index=False, encoding="utf-8-sig")
    windows.to_csv(args.out / "window_sensitivity_city_zone.csv", index=False, encoding="utf-8-sig")
    agreement.to_csv(args.out / "window_sensitivity_agreement.csv", index=False, encoding="utf-8-sig")
    write_report(args.out, args.sample_label, cities.drop(columns="geometry"), annual, band_trends, city_trends, agreement)
    print(f"Wrote outputs to {args.out}")


if __name__ == "__main__":
    main()
