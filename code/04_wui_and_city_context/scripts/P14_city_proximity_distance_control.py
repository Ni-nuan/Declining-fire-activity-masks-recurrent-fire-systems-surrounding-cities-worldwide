from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, wilcoxon


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from main_distance_gradient_analysis import YEARS, load_cities, read_ignitions  # noqa: E402


OUT = ROOT / "outputs" / "city_proximity_distance_control_pop1m"
EXISTING_MATCHES = (
    ROOT
    / "outputs"
    / "robustness_unique_assignment_pop1m_annual"
    / "fire_city_band_matches_pop1m.csv.gz"
)
PRIMARY_PANEL = (
    ROOT
    / "outputs"
    / "full_sample_reference_redesign_pop1m"
    / "full_sample_annual_panel_active_fire_median.csv.gz"
)

YEARS = list(YEARS)
MIN_REFERENCE_UNITS = 10
RECURRENCE_YEARS = 11
EARLY_YEARS = list(range(2002, 2013))
LATE_YEARS = list(range(2013, 2024))

ZONE_ORDER = ["periurban_4p8_25km", "extended_25_50km", "distant_50_100km"]
ZONE_LABELS = {
    "periurban_4p8_25km": "4.8-25 km",
    "extended_25_50km": "25-50 km",
    "distant_50_100km": "50-100 km distance control",
}

LANDCOVER_WEIGHTS = {
    "Evergreen Broadleaf forest": 1.60,
    "Deciduous Broadleaf forest": 1.40,
    "Mixed forest": 1.40,
    "Evergreen Needleleaf forest": 1.30,
    "Deciduous Needleleaf forest": 1.30,
    "Woody savannas": 1.15,
    "Savannas": 1.00,
    "Closed shrublands": 0.95,
    "Open shrublands": 0.85,
    "Grasslands": 0.75,
    "Croplands": 0.65,
    "Urban and built-up": 0.30,
    "Water": 0.00,
}


def make_distant_bands(cities: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    projected = cities.to_crs("ESRI:54009")
    records = []
    for row in projected.itertuples():
        geometry = row.geometry.buffer(100_000).difference(row.geometry.buffer(50_000))
        records.append(
            {
                "city_id": int(row.city_id),
                "city_name": row.city_name,
                "country": row.country,
                "rank_pop": int(row.rank_pop),
                "pop_2025": float(row.pop_2025),
                "band": "distant_50_100km",
                "zone": "distant_50_100km",
                "inner_m": 50_000,
                "outer_m": 100_000,
                "band_area_km2": geometry.area / 1_000_000,
                "geometry": geometry,
            }
        )
    return gpd.GeoDataFrame(records, crs="ESRI:54009").to_crs("EPSG:4326")


def build_distant_matches(bands: gpd.GeoDataFrame) -> pd.DataFrame:
    cache = OUT / "distant_50_100km_multi_matches.csv.gz"
    if cache.exists():
        print(f"Using cached {cache}")
        return pd.read_csv(cache)

    keep_band = [
        "city_id",
        "city_name",
        "country",
        "rank_pop",
        "pop_2025",
        "band",
        "zone",
        "inner_m",
        "outer_m",
        "band_area_km2",
        "geometry",
    ]
    core_lookup = (
        load_cities(min_pop=1_000_000, top_n=None)
        .to_crs("ESRI:54009")
        .set_index("city_id")
        .geometry.to_dict()
    )
    records = []
    for year in YEARS:
        print(f"Spatial join for 50-100 km distance control: {year}", flush=True)
        fires = read_ignitions(year)
        joined = gpd.sjoin(fires, bands[keep_band], how="inner", predicate="within")
        if joined.empty:
            continue
        joined = joined.drop(columns=["index_right"])
        # Every retained point is already within the exact 50-100 km polygon.
        # The lower-bound distance is sufficient for joint nearest-city ranking;
        # exact distances are calculated below in projected coordinates by city.
        projected = joined.to_crs("ESRI:54009")
        projected["distance_to_core_m"] = np.nan
        for city_id, index in projected.groupby("city_id", sort=False).groups.items():
            projected.loc[index, "distance_to_core_m"] = projected.loc[index].geometry.distance(
                core_lookup[int(city_id)]
            )
        keep = [
            "year",
            "year_fire_id",
            "fire_ID",
            "size",
            "duration",
            "speed",
            "landcover",
            "city_id",
            "city_name",
            "country",
            "rank_pop",
            "pop_2025",
            "band",
            "zone",
            "inner_m",
            "outer_m",
            "band_area_km2",
            "distance_to_core_m",
        ]
        records.append(pd.DataFrame(projected[keep]))
    matches = pd.concat(records, ignore_index=True)
    matches.to_csv(cache, index=False, compression="gzip", encoding="utf-8-sig")
    return matches


def nearest_assignment(distant: pd.DataFrame) -> pd.DataFrame:
    existing = pd.read_csv(EXISTING_MATCHES)
    existing = existing[existing["zone"].isin(ZONE_ORDER[:2])].copy()
    candidates = pd.concat([existing, distant], ignore_index=True)
    nearest = (
        candidates.sort_values(["year_fire_id", "distance_to_core_m", "rank_pop"])
        .drop_duplicates("year_fire_id")
        .copy()
    )
    nearest["landcover_weight"] = nearest["landcover"].map(LANDCOVER_WEIGHTS)
    nearest = nearest[nearest["landcover_weight"].notna()].copy()
    nearest["repi"] = nearest["size"].clip(lower=0) * nearest["landcover_weight"]
    return nearest


def pathway(landcover: str) -> str:
    if landcover == "Croplands":
        return "Cropland-managed"
    if landcover in {
        "Savannas",
        "Grasslands",
        "Woody savannas",
        "Closed shrublands",
        "Open shrublands",
        "Shrublands",
    }:
        return "Open vegetation"
    if "forest" in str(landcover).lower():
        return "Forest"
    return "Other"


def build_complete_panel(nearest: pd.DataFrame, bands: gpd.GeoDataFrame) -> pd.DataFrame:
    primary = pd.read_csv(PRIMARY_PANEL)
    city = (
        primary[["city_id", "city_name", "country", "rank_pop", "pop_2025", "region"]]
        .drop_duplicates("city_id")
        .sort_values("rank_pop")
    )
    existing_area = (
        primary.loc[primary["zone"].isin(ZONE_ORDER[:2]), ["city_id", "zone", "zone_area_km2"]]
        .drop_duplicates(["city_id", "zone"])
    )
    distant_area = bands[["city_id", "band_area_km2"]].rename(
        columns={"band_area_km2": "zone_area_km2"}
    )
    distant_area["zone"] = "distant_50_100km"
    area = pd.concat([existing_area, distant_area], ignore_index=True)
    base = city.merge(pd.DataFrame({"zone": ZONE_ORDER}), how="cross").merge(
        area, on=["city_id", "zone"], how="left", validate="one_to_one"
    )

    dominant = (
        nearest.groupby(["city_id", "zone", "landcover"], as_index=False)["repi"]
        .sum()
        .sort_values(["city_id", "zone", "repi", "landcover"], ascending=[True, True, False, True])
        .drop_duplicates(["city_id", "zone"])
        [["city_id", "zone", "landcover"]]
        .rename(columns={"landcover": "dominant_landcover"})
    )
    base = base.merge(dominant, on=["city_id", "zone"], how="left")
    base["dominant_landcover"] = base["dominant_landcover"].fillna("Other")
    base["pathway"] = base["dominant_landcover"].map(pathway)

    annual = (
        nearest.groupby(["year", "city_id", "zone"], as_index=False)
        .agg(n_fires=("year_fire_id", "nunique"), fire_size=("size", "sum"), repi=("repi", "sum"))
    )
    full = base.merge(pd.DataFrame({"year": YEARS}), how="cross").merge(
        annual, on=["year", "city_id", "zone"], how="left", validate="one_to_one"
    )
    for column in ["n_fires", "fire_size", "repi"]:
        full[column] = full[column].fillna(0)
    full["density"] = full["repi"] / full["zone_area_km2"] * 1000
    return full.sort_values(["year", "rank_pop", "zone"]).reset_index(drop=True)


def loo_reference(
    panel: pd.DataFrame, group_columns: list[str]
) -> tuple[pd.Series, pd.Series]:
    reference = pd.Series(np.nan, index=panel.index, dtype=float)
    counts = pd.Series(0, index=panel.index, dtype=int)
    for _, group in panel.groupby(group_columns, sort=False, dropna=False):
        values = group["density"].to_numpy(dtype=float)
        indices = group.index.to_numpy()
        active = values > 0
        for position, index in enumerate(indices):
            mask = active.copy()
            mask[position] = False
            pool = values[mask]
            if len(pool) >= MIN_REFERENCE_UNITS:
                reference.at[index] = float(np.median(pool))
                counts.at[index] = len(pool)
    return reference, counts


def add_reference(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    out["reference_density"] = np.nan
    out["n_reference_units"] = 0
    out["reference_scope"] = ""
    hierarchy = [
        (["year", "region", "zone", "pathway"], "region_zone_pathway"),
        (["year", "region", "zone"], "region_zone_fallback"),
        (["year", "zone", "pathway"], "global_zone_pathway_fallback"),
        (["year", "zone"], "global_zone_fallback"),
    ]
    for columns, scope in hierarchy:
        candidate, counts = loo_reference(out, columns)
        fill = out["reference_density"].isna() & candidate.notna()
        out.loc[fill, "reference_density"] = candidate.loc[fill]
        out.loc[fill, "n_reference_units"] = counts.loc[fill]
        out.loc[fill, "reference_scope"] = scope
    if out["reference_density"].isna().any():
        raise ValueError(f"Unresolved references: {out['reference_density'].isna().sum()}")
    out["sarl"] = out["reference_density"] * out["zone_area_km2"] / 1000
    out["arle"] = (out["repi"] - out["sarl"]).clip(lower=0)
    out["above_reference"] = out["arle"] > 0
    return out


def sen_slope(years: np.ndarray, values: np.ndarray) -> float:
    slopes = []
    for index in range(len(years) - 1):
        dx = years[index + 1 :] - years[index]
        dy = values[index + 1 :] - values[index]
        slopes.extend((dy[dx != 0] / dx[dx != 0]).tolist())
    return float(np.median(slopes)) if slopes else np.nan


def trend_rows(annual: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for zone, group in annual.groupby("zone"):
        years = group["year"].to_numpy(dtype=float)
        for metric in ["repi_density", "arle_density", "positive_share"]:
            values = group[metric].to_numpy(dtype=float)
            tau, p_value = kendalltau(years, values)
            rows.append(
                {
                    "zone": zone,
                    "metric": metric,
                    "sen_slope_per_year": sen_slope(years, values),
                    "kendall_tau": tau,
                    "mk_p_value": p_value,
                }
            )
    return pd.DataFrame(rows)


def summarize(panel: pd.DataFrame, nearest: pd.DataFrame) -> dict[str, pd.DataFrame]:
    annual = (
        panel.groupby(["year", "zone"], as_index=False)
        .agg(
            total_repi=("repi", "sum"),
            total_arle=("arle", "sum"),
            total_area_km2=("zone_area_km2", "sum"),
            positive_city_zones=("above_reference", "sum"),
            n_city_zones=("city_id", "size"),
        )
    )
    annual["repi_density"] = annual["total_repi"] / annual["total_area_km2"] * 1000
    annual["arle_density"] = annual["total_arle"] / annual["total_area_km2"] * 1000
    annual["positive_share"] = annual["positive_city_zones"] / annual["n_city_zones"]

    recurrence = (
        panel.groupby(["city_id", "city_name", "country", "region", "zone", "pathway"], as_index=False)
        .agg(
            years_above_reference=("above_reference", "sum"),
            cumulative_repi=("repi", "sum"),
            cumulative_arle=("arle", "sum"),
            zone_area_km2=("zone_area_km2", "first"),
        )
    )
    recurrence["recurrent"] = recurrence["years_above_reference"] >= RECURRENCE_YEARS
    recurrence["cumulative_repi_density"] = recurrence["cumulative_repi"] / recurrence["zone_area_km2"] * 1000
    recurrence["cumulative_arle_density"] = recurrence["cumulative_arle"] / recurrence["zone_area_km2"] * 1000

    period = (
        panel.assign(period=np.where(panel["year"].isin(EARLY_YEARS), "early", "late"))
        .groupby(["city_id", "zone", "period"], as_index=False)["above_reference"]
        .sum()
        .pivot(index=["city_id", "zone"], columns="period", values="above_reference")
        .reset_index()
    )
    period["early_recurrent"] = period["early"] >= 6
    period["late_recurrent"] = period["late"] >= 6
    temporal_rows = []
    for zone, group in period.groupby("zone"):
        rho, p_value = spearmanr(group["early"], group["late"])
        late_rate_early = group.loc[group["early_recurrent"], "late_recurrent"].mean()
        late_rate_other = group.loc[~group["early_recurrent"], "late_recurrent"].mean()
        temporal_rows.append(
            {
                "zone": zone,
                "spearman_rho_early_vs_late": rho,
                "spearman_p_value": p_value,
                "late_recurrence_rate_if_early_recurrent": late_rate_early,
                "late_recurrence_rate_if_not_early_recurrent": late_rate_other,
                "late_recurrence_rate_ratio": late_rate_early / late_rate_other if late_rate_other > 0 else np.nan,
            }
        )
    temporal = pd.DataFrame(temporal_rows)

    outer = (
        panel.loc[panel["zone"].isin(ZONE_ORDER[:2])]
        .groupby(["year", "city_id"], as_index=False)
        .agg(outer_repi=("repi", "sum"), outer_area=("zone_area_km2", "sum"))
    )
    outer["outer_density"] = outer["outer_repi"] / outer["outer_area"] * 1000
    distant = panel.loc[panel["zone"].eq(ZONE_ORDER[2]), ["year", "city_id", "density"]].rename(
        columns={"density": "distant_density"}
    )
    paired_annual = outer.merge(distant, on=["year", "city_id"], validate="one_to_one")
    paired_annual["outer_minus_distant_density"] = paired_annual["outer_density"] - paired_annual["distant_density"]
    paired_annual["outer_exceeds_distant"] = paired_annual["outer_minus_distant_density"] > 0
    paired_city = (
        paired_annual.groupby("city_id", as_index=False)
        .agg(
            mean_outer_density=("outer_density", "mean"),
            mean_distant_density=("distant_density", "mean"),
            mean_density_difference=("outer_minus_distant_density", "mean"),
            years_outer_exceeds_distant=("outer_exceeds_distant", "sum"),
        )
    )
    paired_city["recurrent_outer_excess"] = paired_city["years_outer_exceeds_distant"] >= RECURRENCE_YEARS

    statistic, p_value = wilcoxon(
        paired_city["mean_outer_density"], paired_city["mean_distant_density"], alternative="two-sided"
    )
    rng = np.random.default_rng(20260717)
    differences = paired_city["mean_density_difference"].to_numpy()
    bootstrap = np.array(
        [np.mean(rng.choice(differences, size=len(differences), replace=True)) for _ in range(5000)]
    )
    paired_summary = pd.DataFrame(
        [
            {
                "n_cities": len(paired_city),
                "mean_outer_density": paired_city["mean_outer_density"].mean(),
                "mean_distant_density": paired_city["mean_distant_density"].mean(),
                "mean_paired_difference": differences.mean(),
                "mean_difference_ci_low": np.quantile(bootstrap, 0.025),
                "mean_difference_ci_high": np.quantile(bootstrap, 0.975),
                "median_paired_difference": np.median(differences),
                "cities_outer_greater_share": (differences > 0).mean(),
                "cities_recurrent_outer_excess_share": paired_city["recurrent_outer_excess"].mean(),
                "wilcoxon_statistic": statistic,
                "wilcoxon_p_value": p_value,
            }
        ]
    )

    event_pathway = nearest.assign(pathway=nearest["landcover"].map(pathway))
    composition = (
        event_pathway.groupby(["zone", "pathway"], as_index=False)["repi"]
        .sum()
        .rename(columns={"repi": "cumulative_repi"})
    )
    composition["within_zone_share"] = composition["cumulative_repi"] / composition.groupby("zone")[
        "cumulative_repi"
    ].transform("sum")

    return {
        "annual": annual,
        "trends": trend_rows(annual),
        "recurrence": recurrence,
        "period": period,
        "temporal": temporal,
        "paired_annual": paired_annual,
        "paired_city": paired_city,
        "paired_summary": paired_summary,
        "composition": composition,
    }


def write_report(tables: dict[str, pd.DataFrame], assignment_counts: pd.DataFrame) -> None:
    summary = tables["paired_summary"].iloc[0]
    recurrence = (
        tables["recurrence"].groupby("zone", as_index=False)["recurrent"].mean().set_index("zone")["recurrent"]
    )
    annual_mean = tables["annual"].groupby("zone")["repi_density"].mean()
    composition = tables["composition"]
    outer_composition = composition[composition["zone"].isin(ZONE_ORDER[:2])]
    managed_share = outer_composition.loc[
        outer_composition["pathway"].isin(["Cropland-managed", "Open vegetation"]), "cumulative_repi"
    ].sum() / outer_composition["cumulative_repi"].sum()
    lines = [
        "# City-proximity distance-control audit",
        "",
        "## Design",
        "",
        "The analysis adds an exact 50-100 km ring around the same 524 GHSL urban centres. "
        "All GFA events within 0-100 km are assigned once to the nearest eligible city, eliminating "
        "cross-city buffer duplication. The 4.8-50 km source-screening domain is compared annually "
        "with the same city's 50-100 km ring. This is a distance negative control, not a non-urban "
        "counterfactual and not an exposure boundary.",
        "",
        "## Main results",
        "",
        f"- Candidate matches by zone after nearest-city assignment: {assignment_counts.to_dict(orient='records')}.",
        f"- Mean annual REPI density was {annual_mean[ZONE_ORDER[0]]:.3f} in 4.8-25 km, "
        f"{annual_mean[ZONE_ORDER[1]]:.3f} in 25-50 km, and {annual_mean[ZONE_ORDER[2]]:.3f} "
        "in the 50-100 km distance control.",
        f"- The city-paired 4.8-50 minus 50-100 km density difference was {summary['mean_paired_difference']:.3f} "
        f"(city bootstrap 95% CI {summary['mean_difference_ci_low']:.3f} to "
        f"{summary['mean_difference_ci_high']:.3f}; Wilcoxon p={summary['wilcoxon_p_value']:.3g}).",
        f"- {summary['cities_outer_greater_share']:.1%} of cities had a higher 22-year mean density in "
        "4.8-50 km than in 50-100 km; the annual difference was positive in at least 11 of 22 years "
        f"for {summary['cities_recurrent_outer_excess_share']:.1%} of cities.",
        f"- Same-type reference recurrence prevalence was {recurrence[ZONE_ORDER[0]]:.1%}, "
        f"{recurrence[ZONE_ORDER[1]]:.1%}, and {recurrence[ZONE_ORDER[2]]:.1%}, respectively.",
        f"- Cropland-managed and open-vegetation events supplied {managed_share:.1%} of cumulative "
        "4.8-50 km REPI under unique nearest-city assignment.",
        "",
        "## Interpretation boundary",
        "",
        "A positive within-city distance contrast supports a specifically city-proximate spatial signal. "
        "A null or negative contrast would indicate that the 4.8-50 km pattern mainly reflects broader "
        "regional fire geography. Neither outcome by itself demonstrates smoke transport, population "
        "exposure, ecological damage, or policy causation.",
    ]
    (OUT / "city_proximity_distance_control_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cities = load_cities(min_pop=1_000_000, top_n=None)
    distant_bands = make_distant_bands(cities)
    distant_bands.drop(columns="geometry").to_csv(
        OUT / "distant_50_100km_zone_areas.csv", index=False, encoding="utf-8-sig"
    )
    distant = build_distant_matches(distant_bands)
    nearest = nearest_assignment(distant)
    assignment_counts = (
        nearest.groupby("zone", as_index=False)
        .agg(assigned_events=("year_fire_id", "nunique"), assigned_repi=("repi", "sum"))
    )
    assignment_counts.to_csv(OUT / "nearest_assignment_counts.csv", index=False, encoding="utf-8-sig")
    panel = add_reference(build_complete_panel(nearest, distant_bands))
    panel.to_csv(
        OUT / "city_zone_annual_reference_panel.csv.gz", index=False, compression="gzip", encoding="utf-8-sig"
    )
    tables = summarize(panel, nearest)
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    write_report(tables, assignment_counts)
    print((OUT / "city_proximity_distance_control_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
