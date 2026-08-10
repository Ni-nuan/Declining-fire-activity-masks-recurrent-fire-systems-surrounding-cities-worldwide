from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from main_distance_gradient_analysis import YEARS, clean_columns, load_cities  # noqa: E402


OUT = ROOT / "outputs" / "outer_boundary_sensitivity_pop1m"
SOURCE_OUT = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "Outer_boundary_sensitivity"
)
EXISTING_MATCHES = (
    ROOT
    / "outputs"
    / "robustness_unique_assignment_pop1m_annual"
    / "fire_city_band_matches_pop1m.csv.gz"
)
PRIMARY_EVENT_MATCHES = (
    ROOT / "outputs" / "terrain_slope_fire_pop1m" / "fire_city_band_slope_matches.csv.gz"
)
PRIMARY_PANEL = (
    ROOT
    / "outputs"
    / "full_sample_reference_redesign_pop1m"
    / "full_sample_annual_panel_active_fire_median.csv.gz"
)
DISTANT_MATCHES = (
    ROOT
    / "outputs"
    / "city_proximity_distance_control_pop1m"
    / "distant_50_100km_multi_matches.csv.gz"
)
GHSL = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
GHSL_LAYER = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"

OUTER_LIMITS_KM = [30, 40, 50, 75]
INNER_LIMIT_M = 4_800
SPLIT_LIMIT_M = 25_000
MIN_REFERENCE_UNITS = 10
RECURRENCE_YEARS = 11
EARLY_YEARS = list(range(2002, 2013))
LATE_YEARS = list(range(2013, 2024))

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


def harmonize_landcover(landcover: pd.Series) -> pd.Series:
    return landcover.replace(
        {"Open shrublands": "Shrublands", "Closed shrublands": "Shrublands"}
    )


def region_lookup() -> pd.DataFrame:
    regions = clean_columns(gpd.read_file(GHSL, layer=GHSL_LAYER, ignore_geometry=True))
    regions = regions[["ID_UC_G0", "GC_DEV_USR_2025"]].rename(
        columns={"ID_UC_G0": "city_id", "GC_DEV_USR_2025": "region"}
    )
    regions["city_id"] = pd.to_numeric(regions["city_id"], errors="coerce")
    regions = regions.dropna(subset=["city_id"]).drop_duplicates("city_id")
    regions["city_id"] = regions["city_id"].astype(int)
    return regions


def zone_areas(cities: gpd.GeoDataFrame, outer_limit_km: int) -> pd.DataFrame:
    projected = cities.to_crs("ESRI:54009")
    records: list[dict[str, float | int | str]] = []
    outer_limit_m = outer_limit_km * 1_000
    for row in projected.itertuples():
        geometries = {
            "inner_4p8_25km": row.geometry.buffer(SPLIT_LIMIT_M).difference(
                row.geometry.buffer(INNER_LIMIT_M)
            ),
            "outer_25_limit": row.geometry.buffer(outer_limit_m).difference(
                row.geometry.buffer(SPLIT_LIMIT_M)
            ),
        }
        for zone, geometry in geometries.items():
            records.append(
                {
                    "city_id": int(row.city_id),
                    "city_name": row.city_name,
                    "country": row.country,
                    "rank_pop": int(row.rank_pop),
                    "pop_2025": float(row.pop_2025),
                    "zone": zone,
                    "zone_area_km2": geometry.area / 1_000_000,
                }
            )
    return pd.DataFrame(records)


def event_pool() -> pd.DataFrame:
    primary = pd.read_csv(PRIMARY_EVENT_MATCHES)
    primary = primary[
        primary["band"].isin(
            ["periurban_4p8_10km", "periurban_10_25km", "extended_25_50km"]
        )
    ].copy()
    primary["source_zone"] = primary["band"].map(
        {
            "periurban_4p8_10km": "periurban_4p8_25km",
            "periurban_10_25km": "periurban_4p8_25km",
            "extended_25_50km": "extended_25_50km",
        }
    )
    distances = pd.read_csv(
        EXISTING_MATCHES,
        usecols=["year_fire_id", "city_id", "band", "distance_to_core_m"],
    ).drop_duplicates(["year_fire_id", "city_id", "band"])
    primary = primary.merge(
        distances,
        on=["year_fire_id", "city_id", "band"],
        how="left",
        validate="many_to_one",
    )
    if primary["distance_to_core_m"].isna().any():
        raise ValueError("Primary event matches are missing exact city-boundary distances")
    distant = pd.read_csv(DISTANT_MATCHES)
    keep = [
        "year",
        "year_fire_id",
        "size",
        "landcover",
        "city_id",
        "zone",
        "distance_to_core_m",
    ]
    primary_keep = [column for column in keep if column != "zone"] + ["source_zone"]
    events = pd.concat(
        [
            primary[primary_keep],
            distant[keep].rename(columns={"zone": "source_zone"}),
        ],
        ignore_index=True,
    )
    events["landcover_weight"] = events["landcover"].map(LANDCOVER_WEIGHTS)
    events = events[events["landcover_weight"].notna()].copy()
    events["repi"] = events["size"].clip(lower=0) * events["landcover_weight"]
    events["dominant_landcover_class"] = harmonize_landcover(events["landcover"])
    return events


def panel_for_limit(
    events: pd.DataFrame,
    cities: gpd.GeoDataFrame,
    regions: pd.DataFrame,
    primary_labels: pd.DataFrame,
    outer_limit_km: int,
) -> pd.DataFrame:
    outer_limit_m = outer_limit_km * 1_000
    inner = events[events["source_zone"].eq("periurban_4p8_25km")].copy()
    inner["zone"] = "inner_4p8_25km"
    if outer_limit_km < 50:
        outer = events[
            events["source_zone"].eq("extended_25_50km")
            & (events["distance_to_core_m"] <= outer_limit_m)
        ].copy()
    elif outer_limit_km == 50:
        # Preserve the exact main-analysis polygon membership at the primary limit.
        outer = events[events["source_zone"].eq("extended_25_50km")].copy()
    else:
        outer = events[
            events["source_zone"].eq("extended_25_50km")
            | (
                events["source_zone"].eq("distant_50_100km")
                & (events["distance_to_core_m"] <= outer_limit_m)
            )
        ].copy()
    outer["zone"] = "outer_25_limit"
    selected = pd.concat([inner, outer], ignore_index=True)

    annual = (
        selected.groupby(["year", "city_id", "zone"], as_index=False)
        .agg(
            n_fires=("year_fire_id", "nunique"),
            fire_size=("size", "sum"),
            repi=("repi", "sum"),
        )
    )
    dominant = (
        selected.groupby(["city_id", "zone", "dominant_landcover_class"], as_index=False)["repi"]
        .sum()
        .sort_values(
            ["city_id", "zone", "repi", "dominant_landcover_class"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates(["city_id", "zone"])
        .rename(columns={"dominant_landcover_class": "dominant_landcover"})
        [["city_id", "zone", "dominant_landcover"]]
    )
    base = zone_areas(cities, outer_limit_km).merge(
        dominant, on=["city_id", "zone"], how="left", validate="one_to_one"
    )
    base["dominant_landcover"] = base["dominant_landcover"].fillna("Other")
    base["pathway"] = base["dominant_landcover"].map(pathway)
    preserve = primary_labels[primary_labels["zone"].eq("inner_4p8_25km")].copy()
    if outer_limit_km == 50:
        preserve = primary_labels.copy()
    base = base.merge(
        preserve.rename(
            columns={
                "dominant_landcover": "primary_dominant_landcover",
                "pathway": "primary_pathway",
            }
        ),
        on=["city_id", "zone"],
        how="left",
        validate="one_to_one",
    )
    has_primary = base["primary_pathway"].notna()
    base.loc[has_primary, "dominant_landcover"] = base.loc[
        has_primary, "primary_dominant_landcover"
    ]
    base.loc[has_primary, "pathway"] = base.loc[has_primary, "primary_pathway"]
    base = base.drop(columns=["primary_dominant_landcover", "primary_pathway"])
    base = base.merge(regions, on="city_id", validate="many_to_one")
    panel = base.merge(pd.DataFrame({"year": YEARS}), how="cross").merge(
        annual, on=["year", "city_id", "zone"], how="left", validate="one_to_one"
    )
    for column in ["n_fires", "fire_size", "repi"]:
        panel[column] = panel[column].fillna(0)
    panel["density"] = panel["repi"] / panel["zone_area_km2"] * 1_000
    panel["outer_limit_km"] = outer_limit_km
    return panel.sort_values(["year", "rank_pop", "zone"]).reset_index(drop=True)


def leave_one_out_reference(
    panel: pd.DataFrame, columns: list[str]
) -> tuple[pd.Series, pd.Series]:
    reference = pd.Series(np.nan, index=panel.index, dtype=float)
    counts = pd.Series(0, index=panel.index, dtype=int)
    for _, group in panel.groupby(columns, sort=False, dropna=False):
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
    result = panel.reset_index(drop=True).copy()
    result["reference_density"] = np.nan
    result["n_reference_units"] = 0
    result["reference_scope"] = ""
    hierarchy = [
        (["year", "region", "zone", "pathway"], "region_zone_pathway"),
        (["year", "region", "zone"], "region_zone_fallback"),
        (["year", "zone", "pathway"], "global_zone_pathway_fallback"),
        (["year", "zone"], "global_zone_fallback"),
    ]
    for columns, scope in hierarchy:
        candidate, counts = leave_one_out_reference(result, columns)
        fill = result["reference_density"].isna() & candidate.notna()
        result.loc[fill, "reference_density"] = candidate.loc[fill]
        result.loc[fill, "n_reference_units"] = counts.loc[fill]
        result.loc[fill, "reference_scope"] = scope
    if result["reference_density"].isna().any():
        raise ValueError(
            f"Unresolved references: {int(result['reference_density'].isna().sum())}"
        )
    result["sarl"] = result["reference_density"] * result["zone_area_km2"] / 1_000
    result["arle"] = (result["repi"] - result["sarl"]).clip(lower=0)
    result["above_reference"] = result["arle"] > 0
    return result


def sen_slope(year: np.ndarray, value: np.ndarray) -> float:
    slopes: list[float] = []
    for index in range(len(year) - 1):
        dx = year[index + 1 :] - year[index]
        dy = value[index + 1 :] - value[index]
        slopes.extend((dy[dx != 0] / dx[dx != 0]).tolist())
    return float(np.median(slopes))


def recurrence_table(panel: pd.DataFrame) -> pd.DataFrame:
    recurrence = (
        panel.groupby(["city_id", "city_name", "zone", "pathway"], as_index=False)
        .agg(
            years_above_reference=("above_reference", "sum"),
            cumulative_arle=("arle", "sum"),
        )
    )
    recurrence["recurrent"] = recurrence["years_above_reference"] >= RECURRENCE_YEARS
    return recurrence


def temporal_portability(panel: pd.DataFrame) -> tuple[float, float]:
    early = (
        panel[panel["year"].isin(EARLY_YEARS)]
        .groupby(["city_id", "zone"], as_index=False)["above_reference"]
        .sum()
        .rename(columns={"above_reference": "early_years"})
    )
    late = (
        panel[panel["year"].isin(LATE_YEARS)]
        .groupby(["city_id", "zone"], as_index=False)["above_reference"]
        .sum()
        .rename(columns={"above_reference": "late_years"})
    )
    merged = early.merge(late, on=["city_id", "zone"], validate="one_to_one")
    label = merged["late_years"] >= 6
    return (
        float(spearmanr(merged["early_years"], merged["late_years"]).statistic),
        float(roc_auc_score(label, merged["early_years"])),
    )


def summarize(panel: pd.DataFrame, recurrence: pd.DataFrame) -> dict[str, float | int]:
    outer_limit_km = int(panel["outer_limit_km"].iloc[0])
    annual = panel.groupby("year", as_index=False).agg(
        total_repi=("repi", "sum"), total_arle=("arle", "sum")
    )
    slope = sen_slope(
        annual["year"].to_numpy(dtype=float), annual["total_repi"].to_numpy(dtype=float)
    )
    tau, p_value = kendalltau(annual["year"], annual["total_repi"])
    early_late_rho, early_late_auc = temporal_portability(panel)
    total_arle = recurrence["cumulative_arle"].sum()
    recurrent_arle = recurrence.loc[recurrence["recurrent"], "cumulative_arle"].sum()
    managed_arle = recurrence.loc[
        recurrence["pathway"].isin(["Cropland-managed", "Open vegetation"]),
        "cumulative_arle",
    ].sum()
    return {
        "outer_limit_km": outer_limit_km,
        "n_cities": panel["city_id"].nunique(),
        "n_city_zones": len(recurrence),
        "sen_slope_repi_per_year": slope,
        "sen_slope_percent_of_mean_per_year": slope / annual["total_repi"].mean() * 100,
        "repi_kendall_tau": float(tau),
        "repi_mk_p_value": float(p_value),
        "recurrent_unit_share": recurrence["recurrent"].mean(),
        "recurrent_units_arle_share": recurrent_arle / total_arle,
        "cropland_open_vegetation_arle_share": managed_arle / total_arle,
        "early_late_spearman": early_late_rho,
        "early_recurrence_auc": early_late_auc,
    }


def overlap_with_primary(recurrences: dict[int, pd.DataFrame]) -> pd.DataFrame:
    primary = recurrences[50].copy()
    primary["unit_id"] = primary["city_id"].astype(str) + "|" + primary["zone"]
    primary_status = primary.set_index("unit_id")["recurrent"]
    primary_city = primary.groupby("city_id", as_index=False)["cumulative_arle"].sum()
    primary_top = set(
        primary_city.nlargest(max(1, int(np.ceil(len(primary_city) * 0.20))), "cumulative_arle")[
            "city_id"
        ]
    )
    records = []
    for limit, table in sorted(recurrences.items()):
        current = table.copy()
        current["unit_id"] = current["city_id"].astype(str) + "|" + current["zone"]
        status = current.set_index("unit_id")["recurrent"].reindex(primary_status.index)
        union = (status | primary_status).sum()
        intersection = (status & primary_status).sum()
        city = current.groupby("city_id", as_index=False)["cumulative_arle"].sum()
        paired = primary_city.merge(
            city, on="city_id", suffixes=("_50km", "_current"), validate="one_to_one"
        )
        top = set(
            city.nlargest(max(1, int(np.ceil(len(city) * 0.20))), "cumulative_arle")["city_id"]
        )
        records.append(
            {
                "outer_limit_km": limit,
                "recurrent_status_jaccard_vs_50km": intersection / union if union else 1.0,
                "city_cumulative_arle_spearman_vs_50km": spearmanr(
                    paired["cumulative_arle_50km"], paired["cumulative_arle_current"]
                ).statistic,
                "top20pct_city_jaccard_vs_50km": len(primary_top & top) / len(primary_top | top),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE_OUT.mkdir(parents=True, exist_ok=True)
    cities = load_cities(min_pop=1_000_000, top_n=None)
    regions = region_lookup()
    events = event_pool()
    primary_labels = pd.read_csv(
        PRIMARY_PANEL,
        usecols=["city_id", "zone", "dominant_landcover", "pathway"],
    ).drop_duplicates(["city_id", "zone"])
    primary_labels = primary_labels[primary_labels["zone"].isin(
        ["periurban_4p8_25km", "extended_25_50km"]
    )].copy()
    primary_labels["zone"] = primary_labels["zone"].map(
        {
            "periurban_4p8_25km": "inner_4p8_25km",
            "extended_25_50km": "outer_25_limit",
        }
    )
    summaries: list[dict[str, float | int]] = []
    annual_tables = []
    recurrences: dict[int, pd.DataFrame] = {}

    for outer_limit_km in OUTER_LIMITS_KM:
        print(f"Rebuilding annual reference for 4.8-{outer_limit_km} km", flush=True)
        panel = add_reference(
            panel_for_limit(events, cities, regions, primary_labels, outer_limit_km)
        )
        recurrence = recurrence_table(panel)
        recurrences[outer_limit_km] = recurrence
        summaries.append(summarize(panel, recurrence))
        annual_tables.append(
            panel.groupby("year", as_index=False)
            .agg(total_repi=("repi", "sum"), total_arle=("arle", "sum"))
            .assign(outer_limit_km=outer_limit_km)
        )
        panel.to_csv(
            OUT / f"annual_reference_panel_outer_{outer_limit_km}km.csv.gz",
            index=False,
            compression="gzip",
            encoding="utf-8-sig",
        )
        recurrence.assign(outer_limit_km=outer_limit_km).to_csv(
            OUT / f"recurrence_outer_{outer_limit_km}km.csv",
            index=False,
            encoding="utf-8-sig",
        )

    summary = pd.DataFrame(summaries).merge(
        overlap_with_primary(recurrences), on="outer_limit_km", validate="one_to_one"
    )
    annual = pd.concat(annual_tables, ignore_index=True)
    summary.to_csv(OUT / "outer_boundary_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    annual.to_csv(OUT / "outer_boundary_annual_series.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(SOURCE_OUT / "Source_Data_outer_boundary_sensitivity.csv", index=False, encoding="utf-8-sig")
    annual.to_csv(SOURCE_OUT / "Source_Data_outer_boundary_annual_series.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Outer-boundary sensitivity",
        "",
        "The urban-centre boundary and 4.8 km inner limit were fixed. The first outer zone remained "
        "4.8-25 km, while the second zone ended at 30, 40, 50 or 75 km. Every limit used the same "
        "continuous 2002-2023 annual record and rebuilt the outcome-blind annual same-type reference. "
        "The analysis tests boundary dependence; it does not treat any limit as a transport or exposure threshold.",
        "",
        "| Outer limit | REPI Sen slope (% mean yr-1) | MK p | Recurrent units | ARLE in recurrent units | Early-late AUC | Cropland + open-vegetation ARLE | Recurrent-status Jaccard vs 50 km | City ARLE rank rho vs 50 km |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.outer_limit_km} km | {row.sen_slope_percent_of_mean_per_year:.2f} | "
            f"{row.repi_mk_p_value:.4f} | {row.recurrent_unit_share:.1%} | "
            f"{row.recurrent_units_arle_share:.1%} | {row.early_recurrence_auc:.3f} | "
            f"{row.cropland_open_vegetation_arle_share:.1%} | "
            f"{row.recurrent_status_jaccard_vs_50km:.3f} | "
            f"{row.city_cumulative_arle_spearman_vs_50km:.3f} |"
        )
    lines.extend(
        [
            "",
            "Interpretation is based on the range and continuity of estimates across limits, not on exact "
            "numerical equality or selection of the limit yielding the strongest result.",
        ]
    )
    (OUT / "outer_boundary_sensitivity_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
