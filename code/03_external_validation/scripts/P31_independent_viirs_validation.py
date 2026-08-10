from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from pyproj import Transformer
from shapely import STRtree, points


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
RAW = ROOT / "data" / "raw" / "viirs_snpp_c2_monthly"
GHSL = ROOT / "data" / "interim" / "ghsl" / "GHS_UCDB_GLOBE_R2024A.gpkg"
GHSL_LAYER = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
GFA_EVENTS = ROOT / "outputs" / "terrain_slope_fire_pop1m" / "fire_city_band_slope_matches.csv.gz"
GFA_ANNUAL = ROOT / "outputs" / "emission_burden_proxy_pop1m" / "city_zone_year_emission_proxy.csv"

OUT = ROOT / "outputs" / "independent_viirs_validation_pop1m"
SOURCE = PKG / "05_source_data" / "Independent_viirs_validation"
FIG = PKG / "03_figures"
REPORT = PKG / "01_manuscript_text" / "162_independent_viirs_validation_results_v1.md"
CAPTION = PKG / "04_captions" / "FigS20_independent_viirs_validation_caption_v1.md"
STEM = "FigS38_independent_viirs_validation"

RADII = {"periurban_4p8_25km": (4_800, 25_000), "extended_25_50km": (25_000, 50_000)}
ZONE_MAP = {
    "periurban_4p8_10km": "periurban_4p8_25km",
    "periurban_10_25km": "periurban_4p8_25km",
    "extended_25_50km": "extended_25_50km",
}
WEIGHTS = {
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
EARLY_YEARS = range(2002, 2012)
LATE_YEARS = range(2012, 2024)
MIN_REFERENCE_UNITS = 10
SEED = 20260723


def clean_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(column).replace("\ufeff", "") for column in frame.columns]
    return frame


def pathway(landcover: str) -> str:
    if landcover == "Croplands":
        return "Cropland-managed"
    if landcover in {"Savannas", "Grasslands", "Woody savannas", "Closed shrublands", "Open shrublands"}:
        return "Open vegetation"
    if "forest" in str(landcover).lower():
        return "Forest"
    return "Other"


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    CAPTION.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg", "tiff"):
        (FIG / extension).mkdir(parents=True, exist_ok=True)


def ghsl_cities() -> gpd.GeoDataFrame:
    cities = clean_columns(gpd.read_file(GHSL, layer=GHSL_LAYER))
    cities = cities.rename(
        columns={
            "ID_UC_G0": "city_id",
            "GC_UCN_MAI_2025": "city_name",
            "GC_CNT_GAD_2025": "country",
            "GC_POP_TOT_2025": "pop_2025",
            "GC_DEV_USR_2025": "region",
        }
    )
    cities["city_id"] = pd.to_numeric(cities["city_id"], errors="coerce")
    cities["pop_2025"] = pd.to_numeric(cities["pop_2025"], errors="coerce")
    for column in ("city_name", "country", "region"):
        cities[column] = cities[column].astype("string").str.replace("\ufeff", "", regex=False).str.strip()
    cities = cities.dropna(subset=["city_id", "pop_2025"])
    cities["city_id"] = cities["city_id"].astype(int)
    cities = cities[cities["pop_2025"] >= 1_000_000].copy()
    if len(cities) != 524:
        raise ValueError(f"Expected 524 population-threshold cities; found {len(cities)}")
    return cities[["city_id", "city_name", "country", "region", "pop_2025", "geometry"]]


def build_zones() -> gpd.GeoDataFrame:
    cities = ghsl_cities()
    rows = []
    for city in cities.itertuples(index=False):
        for zone, (inner, outer) in RADII.items():
            geometry = city.geometry.buffer(outer).difference(city.geometry.buffer(inner))
            rows.append(
                {
                    "city_id": city.city_id,
                    "city_name": city.city_name,
                    "country": city.country,
                    "region": city.region,
                    "pop_2025": city.pop_2025,
                    "zone": zone,
                    "zone_area_km2": geometry.area / 1_000_000,
                    "geometry": geometry,
                }
            )
    zones = gpd.GeoDataFrame(rows, geometry="geometry", crs=cities.crs)
    if len(zones) != 1_048:
        raise ValueError("Unexpected outer-zone count")
    return zones


def early_pathways(zones: gpd.GeoDataFrame) -> pd.DataFrame:
    columns = ["year", "city_id", "band", "landcover", "size"]
    events = pd.read_csv(GFA_EVENTS, usecols=columns)
    events = events[events["year"].isin(EARLY_YEARS)].copy()
    events["zone"] = events["band"].map(ZONE_MAP)
    events = events.dropna(subset=["zone"])
    events["weight"] = events["landcover"].map(WEIGHTS)
    events["repi"] = events["size"] * events["weight"]
    events["pathway"] = events["landcover"].map(pathway)
    pathway_sum = (
        events.groupby(["city_id", "zone", "pathway"], as_index=False)
        .agg(pathway_repi=("repi", "sum"))
        .sort_values(["city_id", "zone", "pathway_repi"], ascending=[True, True, False])
    )
    dominant = pathway_sum.drop_duplicates(["city_id", "zone"])[["city_id", "zone", "pathway"]]
    base = pd.DataFrame(zones.drop(columns="geometry"))
    dominant = base.merge(dominant, on=["city_id", "zone"], how="left", validate="one_to_one")
    dominant["pathway"] = dominant["pathway"].fillna("Other")
    return dominant


def leave_one_out_reference(group: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    reference = pd.Series(np.nan, index=group.index, dtype=float)
    counts = pd.Series(0, index=group.index, dtype=int)
    values = group["density"].to_numpy(dtype=float)
    indices = group.index.to_numpy()
    active = values > 0
    for position, index in enumerate(indices):
        pool = values[active & (np.arange(len(values)) != position)]
        if len(pool) >= MIN_REFERENCE_UNITS:
            reference.at[index] = float(np.median(pool))
            counts.at[index] = len(pool)
    return reference, counts


def build_early_classification(zones: gpd.GeoDataFrame) -> pd.DataFrame:
    cache = OUT / "gfa_2002_2011_outcome_blind_classification.csv"
    if cache.exists():
        classification = pd.read_csv(cache)
        classification["region"] = classification["region"].str.replace("\ufeff", "", regex=False).str.strip()
        return classification
    annual = pd.read_csv(GFA_ANNUAL)
    annual = annual[annual["year"].isin(EARLY_YEARS) & annual["zone"].isin(RADII)].copy()
    annual = annual.merge(
        early_pathways(zones)[["city_id", "zone", "region", "pathway"]],
        on=["city_id", "zone"],
        how="left",
        validate="many_to_one",
    )
    annual["density"] = annual["emission_proxy_density_per_1000km2"].fillna(0).clip(lower=0)
    annual["reference_density"] = np.nan
    annual["n_reference_units"] = 0
    annual["reference_scope"] = ""
    hierarchy = [
        (["year", "region", "zone", "pathway"], "region_zone_pathway"),
        (["year", "region", "zone"], "region_zone"),
        (["year", "zone", "pathway"], "global_zone_pathway"),
        (["year", "zone"], "global_zone"),
    ]
    for columns, label in hierarchy:
        unresolved = annual["reference_density"].isna()
        if not unresolved.any():
            break
        for _, group in annual.groupby(columns, sort=False, dropna=False):
            reference, counts = leave_one_out_reference(group)
            fill = unresolved.loc[group.index] & reference.notna()
            selected = group.index[fill]
            annual.loc[selected, "reference_density"] = reference.loc[selected]
            annual.loc[selected, "n_reference_units"] = counts.loc[selected]
            annual.loc[selected, "reference_scope"] = label
    if annual["reference_density"].isna().any():
        raise ValueError("At least one early GFA reference remained unresolved")
    annual["sarl"] = annual["reference_density"] * annual["zone_area_km2"] / 1_000
    annual["arle"] = (annual["emission_proxy"] - annual["sarl"]).clip(lower=0)
    annual["above_reference"] = annual["arle"] > 0
    classification = (
        annual.groupby(["city_id", "city_name", "country", "region", "zone", "pathway", "zone_area_km2"], as_index=False)
        .agg(
            early_years_above=("above_reference", "sum"),
            early_cumulative_arle=("arle", "sum"),
            early_cumulative_repi=("emission_proxy", "sum"),
        )
    )
    classification["early_recurrent"] = classification["early_years_above"] >= 5
    classification.to_csv(cache, index=False, encoding="utf-8-sig")
    annual.to_csv(OUT / "gfa_2002_2011_annual_reference_panel.csv.gz", index=False, compression="gzip")
    return classification


def tile_keys(zones_wgs84: gpd.GeoDataFrame) -> set[int]:
    keys: set[int] = set()
    for geometry in zones_wgs84.geometry:
        minx, miny, maxx, maxy = geometry.bounds
        for latitude in range(max(-90, int(np.floor(miny))), min(89, int(np.floor(maxy))) + 1):
            for longitude in range(max(-180, int(np.floor(minx))), min(179, int(np.floor(maxx))) + 1):
                keys.add((latitude + 90) * 360 + (longitude + 180))
    return keys


def extract_viirs(zones: gpd.GeoDataFrame) -> pd.DataFrame:
    cache = OUT / "viirs_city_zone_monthly_2012_2023.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    files = sorted(RAW.glob("VNP14IMGML.20*.C2.*.csv.gz"))
    files = [path for path in files if 201201 <= int(re.search(r"\.(\d{6})\.", path.name).group(1)) <= 202312]
    if len(files) != 144:
        raise ValueError(f"Expected 144 VIIRS monthly files; found {len(files)}")

    zone_wgs = zones.to_crs(4326)
    allowed_keys = np.array(sorted(tile_keys(zone_wgs)), dtype=np.int32)
    transformer = Transformer.from_crs(4326, zones.crs, always_xy=True)
    tree = STRtree(zones.geometry.to_numpy())
    usecols = ["YYYYMMDD", "HHMM", "Line", "Sample", "Lat", "Lon", "FRP", "Confidence", "DNFlag", "Type"]
    rows = []
    for file_index, path in enumerate(files, 1):
        month_rows = []
        raw_rows = vegetation_rows = candidate_rows = matched_rows = 0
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
            point_array = points(x, y)
            point_index, zone_index = tree.query(point_array, predicate="within")
            if len(point_index) == 0:
                continue
            linked = chunk.iloc[point_index].reset_index(drop=True)
            linked["zone_index"] = zone_index
            linked = linked.merge(
                pd.DataFrame(zones.drop(columns="geometry")).reset_index(names="zone_index"),
                on="zone_index",
                how="left",
                validate="many_to_one",
            )
            linked["date"] = pd.to_datetime(linked["YYYYMMDD"].astype(str), format="%Y%m%d")
            linked["high"] = linked["Confidence"].eq("H")
            linked["nominal_high"] = linked["Confidence"].isin(["N", "H"])
            linked["high_night"] = linked["high"] & linked["DNFlag"].eq("N")
            linked["high_day"] = linked["high"] & linked["DNFlag"].eq("D")
            linked["frp_high"] = linked["FRP"].where(linked["high"], 0.0)
            linked["frp_nominal_high"] = linked["FRP"].where(linked["nominal_high"], 0.0)
            group = linked.groupby(["city_id", "zone"], as_index=False).agg(
                detections_high=("high", "sum"),
                detections_nominal_high=("nominal_high", "sum"),
                detections_high_night=("high_night", "sum"),
                detections_high_day=("high_day", "sum"),
                frp_high_mw=("frp_high", "sum"),
                frp_nominal_high_mw=("frp_nominal_high", "sum"),
                matched_type0_pixels=("Type", "size"),
            )
            month_rows.append(group)
            matched_rows += len(linked)
        month = int(re.search(r"\.(\d{6})\.", path.name).group(1))
        if month_rows:
            aggregate = pd.concat(month_rows).groupby(["city_id", "zone"], as_index=False).sum()
        else:
            aggregate = pd.DataFrame(columns=["city_id", "zone"])
        base = pd.DataFrame(zones.drop(columns="geometry"))[["city_id", "zone"]]
        aggregate = base.merge(aggregate, on=["city_id", "zone"], how="left")
        metrics = [
            "detections_high",
            "detections_nominal_high",
            "detections_high_night",
            "detections_high_day",
            "frp_high_mw",
            "frp_nominal_high_mw",
            "matched_type0_pixels",
        ]
        aggregate[metrics] = aggregate[metrics].fillna(0)
        aggregate["year"] = month // 100
        aggregate["month"] = month % 100
        aggregate["source_file"] = path.name
        aggregate["raw_rows"] = raw_rows
        aggregate["vegetation_rows"] = vegetation_rows
        aggregate["coarse_candidate_rows"] = candidate_rows
        aggregate["linked_rows"] = matched_rows
        rows.append(aggregate)
        print(
            f"[{file_index:03d}/144] {month}: raw={raw_rows:,}, type0={vegetation_rows:,}, "
            f"coarse={candidate_rows:,}, links={matched_rows:,}",
            flush=True,
        )
    monthly = pd.concat(rows, ignore_index=True)
    monthly.to_parquet(cache, index=False)
    return monthly


def annual_panel(
    zones: gpd.GeoDataFrame, classification: pd.DataFrame, monthly: pd.DataFrame
) -> pd.DataFrame:
    metrics = [
        "detections_high",
        "detections_nominal_high",
        "detections_high_night",
        "detections_high_day",
        "frp_high_mw",
        "frp_nominal_high_mw",
    ]
    annual = monthly.groupby(["city_id", "zone", "year"], as_index=False)[metrics].sum()
    annual = annual.merge(classification, on=["city_id", "zone"], how="left", validate="many_to_one")
    annual["observation_fraction"] = 1.0
    annual.loc[annual["year"].eq(2012), "observation_fraction"] = 347 / 366
    for metric in metrics:
        annual[f"{metric}_annualized"] = annual[metric] / annual["observation_fraction"]
        annual[f"{metric}_density"] = annual[f"{metric}_annualized"] / annual["zone_area_km2"] * 1_000
    annual.to_parquet(OUT / "viirs_city_zone_annual_analysis_panel.parquet", index=False)
    annual.to_csv(SOURCE / "viirs_city_zone_annual_analysis_panel.csv.gz", index=False, compression="gzip")
    return annual


def density_ratio(unit: pd.DataFrame, metric: str) -> float:
    group = unit.groupby("early_recurrent").agg(total=(metric, "sum"), area=("zone_area_km2", "sum"))
    if set(group.index) != {False, True}:
        return np.nan
    return float((group.loc[True, "total"] / group.loc[True, "area"]) / (group.loc[False, "total"] / group.loc[False, "area"]))


def city_bootstrap(unit: pd.DataFrame, metric: str, draws: int = 3_000) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    city_group = (
        unit.groupby(["city_id", "early_recurrent"], as_index=False)
        .agg(total=(metric, "sum"), area=("zone_area_km2", "sum"))
    )
    cities = city_group["city_id"].drop_duplicates().to_numpy()
    totals = (
        city_group.pivot(index="city_id", columns="early_recurrent", values="total")
        .reindex(index=cities, columns=[False, True], fill_value=0)
        .fillna(0)
        .to_numpy()
    )
    areas = (
        city_group.pivot(index="city_id", columns="early_recurrent", values="area")
        .reindex(index=cities, columns=[False, True], fill_value=0)
        .fillna(0)
        .to_numpy()
    )
    # Multinomial city frequencies are exactly equivalent to resampling whole
    # cities with replacement, without repeatedly concatenating data frames.
    frequencies = rng.multinomial(len(cities), np.full(len(cities), 1 / len(cities)), size=draws)
    sampled_totals = frequencies @ totals
    sampled_areas = frequencies @ areas
    with np.errstate(divide="ignore", invalid="ignore"):
        density = sampled_totals / sampled_areas
        output = density[:, 1] / density[:, 0]
    return output[np.isfinite(output)]


def contract_summary(annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    contracts = [
        ("High confidence, 2012-2023", "detections_high_annualized", 2012),
        ("High confidence, 2013-2023", "detections_high", 2013),
        ("Nominal + high, 2012-2023", "detections_nominal_high_annualized", 2012),
        ("High confidence, night", "detections_high_night_annualized", 2012),
        ("High-confidence FRP", "frp_high_mw_annualized", 2012),
    ]
    rows = []
    boot_rows = []
    for label, metric, start_year in contracts:
        data = annual[annual["year"].between(start_year, 2023)]
        unit = data.groupby(
            ["city_id", "zone", "region", "early_recurrent", "early_years_above", "zone_area_km2"], as_index=False
        )[metric].sum()
        bootstrap = city_bootstrap(unit, metric)
        estimate = density_ratio(unit, metric)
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

    complete = annual[annual["year"].between(2013, 2023)].copy()
    region_rows = []
    for region, data in complete.groupby("region"):
        unit = data.groupby(
            ["city_id", "zone", "early_recurrent", "early_years_above", "zone_area_km2"], as_index=False
        ).agg(detections_high=("detections_high", "sum"))
        if unit["early_recurrent"].nunique() < 2 or unit["early_recurrent"].sum() < 5:
            continue
        bootstrap = city_bootstrap(unit, "detections_high", draws=2_000)
        region_rows.append(
            {
                "region": region,
                "density_ratio": density_ratio(unit, "detections_high"),
                "ci_low": np.quantile(bootstrap, 0.025),
                "ci_high": np.quantile(bootstrap, 0.975),
                "n_units": len(unit),
                "n_recurrent": int(unit["early_recurrent"].sum()),
            }
        )
    return pd.DataFrame(rows), pd.concat(boot_rows, ignore_index=True), pd.DataFrame(region_rows)


def fixed_effect_model(annual: pd.DataFrame) -> pd.DataFrame:
    data = annual.copy()
    data["log_density"] = np.log1p(data["detections_high_density"])
    model = smf.ols("log_density ~ early_recurrent + C(region) + C(zone) + C(year)", data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["city_id"]}
    )
    coefficient = model.params["early_recurrent[T.True]"]
    return pd.DataFrame(
        [
            {
                "term": "early_recurrent",
                "coefficient_log1p_density": coefficient,
                "cluster_se": model.bse["early_recurrent[T.True]"],
                "p_value": model.pvalues["early_recurrent[T.True]"],
                "percent_contrast_exp_beta": (np.exp(coefficient) - 1) * 100,
                "n_observations": int(model.nobs),
                "n_cities": data["city_id"].nunique(),
            }
        ]
    )


def stability_audit(annual: pd.DataFrame) -> pd.DataFrame:
    data = annual[annual["year"].between(2013, 2023)]
    rows = []
    for zone, group in data.groupby("zone"):
        unit = group.groupby(["city_id", "early_recurrent", "zone_area_km2"], as_index=False).agg(
            detections_high=("detections_high", "sum")
        )
        rows.append({"audit": "zone", "left_out_or_stratum": zone, "density_ratio": density_ratio(unit, "detections_high")})
    for region in sorted(data["region"].unique()):
        group = data[~data["region"].eq(region)]
        unit = group.groupby(["city_id", "zone", "early_recurrent", "zone_area_km2"], as_index=False).agg(
            detections_high=("detections_high", "sum")
        )
        rows.append({"audit": "leave_region_out", "left_out_or_stratum": region, "density_ratio": density_ratio(unit, "detections_high")})
    return pd.DataFrame(rows)


def plot_results(
    annual: pd.DataFrame, contracts: pd.DataFrame, regions: pd.DataFrame, stability: pd.DataFrame
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.transparent": True,
            "savefig.facecolor": "none",
        }
    )
    colors = {"recurrent": "#C77B66", "other": "#7F9DB9", "accent": "#5F9E92", "axis": "#4B5563"}
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.1))
    a, b, c, d = axes.ravel()

    order = contracts.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(order))
    a.errorbar(
        order["density_ratio"],
        y,
        xerr=[order["density_ratio"] - order["ci_low"], order["ci_high"] - order["density_ratio"]],
        fmt="o",
        color=colors["accent"],
        ecolor="#94A3B8",
        capsize=2.5,
    )
    a.axvline(1, color="#9CA3AF", linestyle=":", linewidth=1)
    a.set_yticks(y, order["contract"])
    a.set_xlabel("Early-recurrent / other density ratio")

    yearly = annual.groupby(["year", "early_recurrent"], as_index=False).agg(
        detections=("detections_high_annualized", "sum"), area=("zone_area_km2", "sum")
    )
    yearly["density"] = yearly["detections"] / yearly["area"] * 1_000
    for flag, label, color in [
        (True, "Early-recurrent", colors["recurrent"]),
        (False, "Other", colors["other"]),
    ]:
        frame = yearly[yearly["early_recurrent"].eq(flag)]
        b.plot(frame["year"], frame["density"], marker="o", markersize=2.8, linewidth=1.2, label=label, color=color)
    b.set_xlabel("VIIRS calendar year")
    b.set_ylabel(r"High-confidence detections per 1,000 km$^2$")
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    regions = regions.sort_values("density_ratio")
    y = np.arange(len(regions))
    c.errorbar(
        regions["density_ratio"],
        y,
        xerr=[regions["density_ratio"] - regions["ci_low"], regions["ci_high"] - regions["density_ratio"]],
        fmt="o",
        color=colors["recurrent"],
        ecolor="#B7C1CA",
        capsize=2,
    )
    c.axvline(1, color="#9CA3AF", linestyle=":", linewidth=1)
    c.set_xscale("log")
    c.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    c.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
    c.set_yticks(y, regions["region"])
    c.set_xlabel("2013-2023 detection-density ratio (log scale)")

    complete = annual[annual["year"].between(2013, 2023)]
    unit = complete.groupby(["city_id", "zone", "early_years_above", "zone_area_km2"], as_index=False).agg(
        detections=("detections_high", "sum")
    )
    binned = unit.groupby("early_years_above", as_index=False).agg(
        detections=("detections", "sum"), area=("zone_area_km2", "sum"), n_units=("city_id", "size")
    )
    binned["density"] = binned["detections"] / binned["area"] * 1_000 / 11
    d.plot(binned["early_years_above"], binned["density"], marker="o", color=colors["accent"], linewidth=1.3)
    d.axvline(4.5, color="#9CA3AF", linestyle=":", linewidth=1)
    d.set_xlabel("GFA years above reference, 2002-2011")
    d.set_ylabel(r"Mean annual VIIRS detections per 1,000 km$^2$")

    titles = [
        "Independent-sensor contrasts are stable across contracts",
        "The later VIIRS signal persists year by year",
        "Magnitude varies among world regions",
        "Later activity rises across the early recurrence gradient",
    ]
    for axis, title, label in zip(axes.ravel(), titles, "abcd"):
        axis.set_title(title, loc="left", fontweight="bold")
        axis.grid(axis="y", color="#ECEFF2", linewidth=0.45)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.55)
            spine.set_color(colors["axis"])
        axis.text(-0.11, 1.07, label, transform=axis.transAxes, fontweight="bold", fontsize=8.5)
    fig.suptitle(
        "Early GFA recurrence predicts later S-NPP/VIIRS active-fire concentration",
        fontsize=9.4,
        fontweight="bold",
        y=0.992,
    )
    fig.subplots_adjust(left=0.22, right=0.98, top=0.91, bottom=0.11, wspace=0.48, hspace=0.48)
    for extension in ("png", "pdf", "svg", "tiff"):
        fig.savefig(
            FIG / extension / f"{STEM}.{extension}",
            dpi=600 if extension in {"png", "tiff"} else None,
            bbox_inches="tight",
            transparent=True,
        )
    plt.close(fig)


def write_report(
    classification: pd.DataFrame,
    monthly: pd.DataFrame,
    contracts: pd.DataFrame,
    regions: pd.DataFrame,
    fixed_effect: pd.DataFrame,
    stability: pd.DataFrame,
) -> None:
    primary = contracts.iloc[0]
    exclude_2012 = contracts.iloc[1]
    fixed = fixed_effect.iloc[0]
    zone = stability[stability["audit"].eq("zone")]
    leave = stability[stability["audit"].eq("leave_region_out")]
    passed = (
        primary["density_ratio"] > 1
        and primary["ci_low"] > 1
        and exclude_2012["density_ratio"] > 1
        and zone["density_ratio"].gt(1).all()
        and leave["density_ratio"].gt(1).all()
        and contracts.loc[contracts["contract"].isin(["Nominal + high, 2012-2023", "High confidence, night"]), "density_ratio"].gt(1).all()
    )
    text = f"""# Independent S-NPP/VIIRS active-fire validation

## Frozen design

The validation classification was reconstructed using only 2002-2011 GFA observations. Each of the 1,048 outer city-zones received an early-period pathway from its own 2002-2011 GFA fire composition, an annual leave-one-out fire-active reference, and an early recurrence label when ARLE was positive in at least five of ten years. No 2012-2023 GFA or VIIRS outcome was used to choose cities, regions or thresholds.

The independent outcome used all 144 standard-quality Collection 2 version 04 S-NPP/VIIRS VNP14IMGML monthly files from January 2012 through December 2023. Only type-0 presumed vegetation fires entered analysis. The primary outcome was high-confidence active-fire detections per 1,000 km2; nominal-plus-high detections, nighttime detections and FRP were prespecified sensitivities. The 20 January 2012 record start was represented by an observation fraction of 347/366 and exclusion of 2012 was a separate sensitivity.

## Result

- Early-recurrent units: {int(classification.early_recurrent.sum())} of {len(classification)}.
- VIIRS source rows read: {int(monthly[['source_file', 'raw_rows']].drop_duplicates().raw_rows.sum()):,}; type-0 rows: {int(monthly[['source_file', 'vegetation_rows']].drop_duplicates().vegetation_rows.sum()):,}.
- Primary high-confidence density ratio: {primary.density_ratio:.3f} (city-cluster bootstrap 95% CI {primary.ci_low:.3f}-{primary.ci_high:.3f}).
- Excluding incomplete 2012: {exclude_2012.density_ratio:.3f} (95% CI {exclude_2012.ci_low:.3f}-{exclude_2012.ci_high:.3f}).
- Region-, zone- and year-adjusted coefficient on log(1 + density): beta={fixed.coefficient_log1p_density:.3f}, exp(beta)={np.exp(fixed.coefficient_log1p_density):.3f} (clustered p={fixed.p_value:.3g}).
- Zone-specific ratios ranged from {zone.density_ratio.min():.3f} to {zone.density_ratio.max():.3f}; leave-one-region-out ratios ranged from {leave.density_ratio.min():.3f} to {leave.density_ratio.max():.3f}.
- Region-specific point estimates were above one in {int(regions.density_ratio.gt(1).sum())} of {len(regions)} estimable regions.

Admission status: **{'PASS' if passed else 'FAIL'}**. A pass means that early MODIS/GFA recurrence identifies later concentration in an independent VIIRS active-fire signal. It does not validate burned area, carbon emissions, smoke exposure, ecological damage or policy effects. A fail is retained as a sensor-specific non-replication boundary without changing the sample, years or confidence threshold.
"""
    REPORT.write_text(text, encoding="utf-8")
    CAPTION.write_text(
        "**Figure S20 | Early GFA recurrence predicts later S-NPP/VIIRS active-fire concentration.** "
        "(a) Ratios of active-fire density in early-recurrent versus other city-zones under the prespecified "
        "confidence, observation-period, nighttime and fire-radiative-power contracts. Points show observed ratios "
        "and error bars show 95% confidence intervals from whole-city bootstrap resampling. (b) Annual "
        "high-confidence type-0 vegetation-fire detection density from 2012 to 2023. The partial 2012 record was "
        "annualized; its exclusion is shown separately in panel a. (c) Region-specific 2013-2023 high-confidence "
        "density ratios on a logarithmic axis. (d) Mean later VIIRS density across the number of 2002-2011 GFA years "
        "above the annual same-pathway reference. Early recurrence, pathways and thresholds were fixed using only "
        "2002-2011 GFA data before any 2012-2023 VIIRS outcome was used. VIIRS active-fire detections validate later "
        "fire activity, not burned area, carbon emissions, smoke exposure, ecological damage or policy effects.",
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    zones = build_zones()
    classification = build_early_classification(zones)
    monthly = extract_viirs(zones)
    annual = annual_panel(zones, classification, monthly)
    contracts, bootstrap, regions = contract_summary(annual)
    fixed_effect = fixed_effect_model(annual)
    stability = stability_audit(annual)

    contracts.to_csv(SOURCE / "viirs_validation_contract_summary.csv", index=False)
    bootstrap.to_csv(OUT / "viirs_validation_city_bootstrap.csv.gz", index=False, compression="gzip")
    regions.to_csv(SOURCE / "viirs_validation_region_summary.csv", index=False)
    fixed_effect.to_csv(SOURCE / "viirs_validation_fixed_effect_model.csv", index=False)
    stability.to_csv(SOURCE / "viirs_validation_stability_audit.csv", index=False)
    classification.to_csv(SOURCE / "gfa_2002_2011_outcome_blind_classification.csv", index=False)
    plot_results(annual, contracts, regions, stability)
    write_report(classification, monthly, contracts, regions, fixed_effect, stability)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
