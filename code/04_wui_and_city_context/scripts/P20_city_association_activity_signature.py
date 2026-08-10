from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[3]
MATCHED = ROOT / "outputs" / "city_association_matched_controls_v3_pop1m"
LAND = ROOT / "data" / "external" / "world_map" / "ne_10m_land.shp"
OUT = ROOT / "outputs" / "city_association_activity_signature_pop1m"
SOURCE = ROOT / "outputs" / "manuscript_ready_package" / "05_source_data" / "City_association_activity_signature"
FIGURE = ROOT / "outputs" / "manuscript_ready_package" / "03_figures"

COLORS = {
    "ink": "#334155",
    "muted": "#64748B",
    "grid": "#E7E9ED",
    "land": "#F4F4F0",
    "land_edge": "#CED1D4",
    "blue": "#7198B5",
    "red": "#D07B70",
    "green": "#72A58E",
    "gold": "#D2A65A",
}
ZONE_LABELS = {"periurban_4p8_25km": "4.8-25 km", "extended_25_50km": "25-50 km"}
PATHWAY_MAP = {
    "Croplands": "Cropland",
    "Grasslands": "Open vegetation",
    "Savannas": "Open vegetation",
    "Woody savannas": "Open vegetation",
    "Closed shrublands": "Open vegetation",
    "Open shrublands": "Open vegetation",
}


def setup() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "pdf", "svg"]:
        (FIGURE / extension).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": 7.2,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.edgecolor": COLORS["ink"],
            "axes.linewidth": 0.55,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.transparent": True,
        }
    )


def frame(ax: plt.Axes, grid_axis: str | None = "x") -> None:
    for side in ["left", "right", "top", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(COLORS["ink"])
        ax.spines[side].set_linewidth(0.55)
    if grid_axis:
        ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.45)
        ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.09, 1.08, label, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")


def fit_effect(data: pd.DataFrame, outcome: str) -> dict[str, float]:
    model = smf.ols(f"{outcome} ~ is_city + C(pair_id) + C(year)", data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["pair_id"]}
    )
    coefficient = float(model.params["is_city"])
    interval = model.conf_int().loc["is_city"]
    return {
        "coefficient": coefficient,
        "ci_low": float(interval.iloc[0]),
        "ci_high": float(interval.iloc[1]),
        "p_value": float(model.pvalues["is_city"]),
        "percent_difference": float(np.expm1(coefficient) * 100),
        "percent_ci_low": float(np.expm1(interval.iloc[0]) * 100),
        "percent_ci_high": float(np.expm1(interval.iloc[1]) * 100),
        "n_pairs": int(data["pair_id"].nunique()),
        "n_pair_year_objects": int(len(data)),
    }


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    controls = pd.read_csv(MATCHED / "matched_control_locations.csv")
    panel = pd.read_csv(MATCHED / "city_control_annual_panel.csv.gz")
    combined = pd.read_csv(MATCHED / "combined_outer_city_control_panel.csv.gz")
    primary = set(controls.loc[controls["primary_eligible"], "city_id"].astype(int))
    panel = panel[panel["pair_id"].isin(primary)].copy()
    combined = combined[combined["pair_id"].isin(primary)].copy()
    panel["is_city"] = panel["object_type"].eq("city").astype(int)
    return controls, panel, combined


def global_and_zone_effects(panel: pd.DataFrame, combined: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    metrics = {
        "n_fires_density": "Fire-event density",
        "fire_size_density": "Fire-size density",
        "repi_density": "REPI density",
    }
    for scope, data in [("4.8-50 km", combined)]:
        for metric, label in metrics.items():
            result = fit_effect(data, f"log1p_{metric}")
            rows.append({"scope": scope, "metric": metric, "metric_label": label, **result})
    for zone, label_zone in ZONE_LABELS.items():
        data = panel[panel["zone"].eq(zone)].copy()
        for metric, label in metrics.items():
            source_metric = "fire_density" if metric == "n_fires_density" else metric
            data[f"log1p_{metric}"] = np.log1p(data[source_metric])
            result = fit_effect(data, f"log1p_{metric}")
            rows.append({"scope": label_zone, "metric": metric, "metric_label": label, **result})
    output = pd.DataFrame(rows)
    output["p_bh_within_scope"] = output.groupby("scope")["p_value"].transform(
        lambda values: multipletests(values, method="fdr_bh")[1]
    )
    return output


def region_effects(combined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, data in combined.groupby("region"):
        if data["pair_id"].nunique() < 15:
            continue
        result = fit_effect(data, "log1p_n_fires_density")
        rows.append({"region": region, **result})
    output = pd.DataFrame(rows)
    output["p_bh"] = multipletests(output["p_value"], method="fdr_bh")[1]
    return output.sort_values("percent_difference")


def pathway_panel(controls: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    city = pd.read_csv(
        ROOT / "outputs" / "robustness_unique_assignment_pop1m_annual" / "fire_city_band_matches_pop1m.csv.gz"
    )
    city = city[city["zone"].isin(ZONE_LABELS)].rename(columns={"city_id": "pair_id"})
    city["object_type"] = "city"
    control = pd.read_csv(MATCHED / "translated_control_fire_matches.csv.gz")
    control["object_type"] = "control"
    events = pd.concat([city, control], ignore_index=True, sort=False)
    events["pathway"] = events["landcover"].map(PATHWAY_MAP).fillna("Other")
    weights = {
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
    events["repi"] = events["size"] * events["landcover"].map(weights)
    all_panel = pd.read_csv(MATCHED / "city_control_annual_panel.csv.gz")
    subsets = {
        "primary_common_support": set(controls.loc[controls["primary_eligible"], "city_id"].astype(int)),
        "secondary_common_support": set(controls.loc[controls["secondary_eligible"], "city_id"].astype(int)),
        "all_matched": set(controls["city_id"].astype(int)),
    }
    pathway_frames = []
    rows = []
    for subset_name, pair_ids in subsets.items():
        subset_events = events[events["pair_id"].isin(pair_ids)]
        grouped = subset_events.groupby(["pair_id", "year", "object_type", "pathway"], as_index=False).agg(
            n_fires=("year_fire_id", "nunique"), fire_size=("size", "sum"), repi=("repi", "sum")
        )
        areas = (
            all_panel[all_panel["pair_id"].isin(pair_ids)]
            .groupby(["pair_id", "year", "object_type"], as_index=False)["zone_area_km2"]
            .sum()
        )
        pathways = pd.DataFrame({"pathway": ["Cropland", "Open vegetation", "Other"]})
        base = areas.merge(pathways, how="cross")
        pathway = base.merge(grouped, on=["pair_id", "year", "object_type", "pathway"], how="left")
        for metric in ["n_fires", "fire_size", "repi"]:
            pathway[metric] = pathway[metric].fillna(0)
            pathway[f"{metric}_density"] = pathway[metric] / pathway["zone_area_km2"] * 1000
            pathway[f"log1p_{metric}_density"] = np.log1p(pathway[f"{metric}_density"])
        pathway["is_city"] = pathway["object_type"].eq("city").astype(int)
        pathway["analysis_subset"] = subset_name
        pathway_frames.append(pathway)
        for pathway_name, data in pathway.groupby("pathway"):
            for metric in ["n_fires_density", "fire_size_density", "repi_density"]:
                result = fit_effect(data, f"log1p_{metric}")
                rows.append(
                    {"analysis_subset": subset_name, "pathway": pathway_name, "metric": metric, **result}
                )
    effects = pd.DataFrame(rows)
    effects["p_bh"] = effects.groupby("analysis_subset")["p_value"].transform(
        lambda values: multipletests(values, method="fdr_bh")[1]
    )
    return pd.concat(pathway_frames, ignore_index=True), effects


def pair_signatures(combined: pd.DataFrame, controls: pd.DataFrame) -> pd.DataFrame:
    keys = ["pair_id", "city_name", "country", "region", "year"]
    flat = combined[keys].drop_duplicates().copy()
    for metric in ["n_fires_density", "fire_size_density", "repi_density"]:
        pivot = combined.pivot(index=keys, columns="object_type", values=metric).reset_index()
        pivot[f"log_difference_{metric}"] = np.log1p(pivot["city"]) - np.log1p(pivot["control"])
        flat = flat.merge(pivot[keys + [f"log_difference_{metric}"]], on=keys, how="left", validate="one_to_one")
    pair = flat.groupby(["pair_id", "city_name", "country", "region"], as_index=False).agg(
        mean_log_event_density_difference=("log_difference_n_fires_density", "mean"),
        mean_log_fire_size_density_difference=("log_difference_fire_size_density", "mean"),
        mean_log_repi_density_difference=("log_difference_repi_density", "mean"),
        years_event_density_higher=("log_difference_n_fires_density", lambda x: int((x > 0).sum())),
    )
    points = gpd.GeoSeries(
        gpd.points_from_xy(controls["source_x"], controls["source_y"]), crs="ESRI:54009"
    ).to_crs("EPSG:4326")
    coordinates = controls[["city_id", "pop_2025"]].copy()
    coordinates["longitude"] = points.x
    coordinates["latitude"] = points.y
    return pair.merge(coordinates, left_on="pair_id", right_on="city_id", how="left").drop(columns="city_id")


def annual_contrast(combined: pd.DataFrame) -> pd.DataFrame:
    pivot = combined.pivot(index=["pair_id", "year"], columns="object_type", values="n_fires_density").dropna()
    pivot["log_difference"] = np.log1p(pivot["city"]) - np.log1p(pivot["control"])
    pivot = pivot.reset_index()
    rng = np.random.default_rng(20260717)
    pairs = pivot["pair_id"].unique()
    rows = []
    for year, data in pivot.groupby("year"):
        lookup = data.set_index("pair_id")["log_difference"]
        estimates = np.empty(3000)
        for index in range(len(estimates)):
            estimates[index] = lookup.reindex(rng.choice(pairs, len(pairs), replace=True)).mean()
        rows.append(
            {
                "year": int(year),
                "mean_log_difference": float(data["log_difference"].mean()),
                "ci_low": float(np.quantile(estimates, 0.025)),
                "ci_high": float(np.quantile(estimates, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def cumulative_per_event_contrasts(combined: pd.DataFrame) -> pd.DataFrame:
    cumulative = combined.groupby(["pair_id", "object_type"], as_index=False).agg(
        n_fires=("n_fires", "sum"), fire_size=("fire_size", "sum"), repi=("repi", "sum")
    )
    cumulative["fire_size_per_event"] = cumulative["fire_size"] / cumulative["n_fires"].replace(0, np.nan)
    cumulative["repi_per_event"] = cumulative["repi"] / cumulative["n_fires"].replace(0, np.nan)
    rng = np.random.default_rng(20260717)
    rows = []
    for metric, label in [
        ("fire_size_per_event", "Mean fire size per event"),
        ("repi_per_event", "Mean REPI per event"),
    ]:
        pivot = cumulative.pivot(index="pair_id", columns="object_type", values=metric).dropna()
        pivot = pivot[(pivot["city"] > 0) & (pivot["control"] > 0)]
        log_ratio = np.log(pivot["city"] / pivot["control"])
        estimates = np.empty(5000)
        for index in range(len(estimates)):
            estimates[index] = np.expm1(rng.choice(log_ratio, len(log_ratio), replace=True).mean()) * 100
        rows.append(
            {
                "metric": metric,
                "metric_label": label,
                "n_pairs": len(pivot),
                "percent_difference": np.expm1(log_ratio.mean()) * 100,
                "percent_ci_low": np.quantile(estimates, 0.025),
                "percent_ci_high": np.quantile(estimates, 0.975),
                "median_city_control_ratio": np.median(pivot["city"] / pivot["control"]),
            }
        )
    return pd.DataFrame(rows)


def pathway_composition_summary(pathway: pd.DataFrame) -> pd.DataFrame:
    data = pathway[pathway["analysis_subset"].eq("primary_common_support")]
    cumulative = data.groupby(["pair_id", "object_type", "pathway"], as_index=False)[
        ["n_fires", "fire_size", "repi"]
    ].sum()
    rng = np.random.default_rng(20260717)
    rows = []
    for metric in ["n_fires", "fire_size", "repi"]:
        cumulative[f"{metric}_share"] = cumulative[metric] / cumulative.groupby(
            ["pair_id", "object_type"]
        )[metric].transform("sum")
        for pathway_name in ["Cropland", "Open vegetation", "Other"]:
            pivot = cumulative[cumulative["pathway"].eq(pathway_name)].pivot(
                index="pair_id", columns="object_type", values=f"{metric}_share"
            ).dropna()
            difference = (pivot["city"] - pivot["control"]) * 100
            estimates = np.empty(5000)
            for index in range(len(estimates)):
                estimates[index] = rng.choice(difference, len(difference), replace=True).mean()
            rows.append(
                {
                    "metric": metric,
                    "pathway": pathway_name,
                    "n_pairs": len(pivot),
                    "mean_city_share_percent": pivot["city"].mean() * 100,
                    "mean_control_share_percent": pivot["control"].mean() * 100,
                    "paired_difference_percentage_points": difference.mean(),
                    "bootstrap_ci_low": np.quantile(estimates, 0.025),
                    "bootstrap_ci_high": np.quantile(estimates, 0.975),
                }
            )
    return pd.DataFrame(rows)


def plot_figure(
    balance: pd.DataFrame,
    effects: pd.DataFrame,
    region: pd.DataFrame,
    pathway_effects: pd.DataFrame,
    pair: pd.DataFrame,
    per_event: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=(7.2, 6.7))
    grid = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.08], hspace=0.55, wspace=0.36)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    primary_balance = balance[balance["analysis_subset"].eq("primary_common_support")].copy()
    labels = {
        "mean_temperature_c": "Mean temperature",
        "temperature_seasonality_c": "Temperature seasonality",
        "annual_precipitation": "Annual precipitation",
        "precipitation_seasonality": "Precipitation seasonality",
        "land_fraction": "Land fraction",
    }
    primary_balance["label"] = primary_balance["covariate"].map(labels)
    y = np.arange(len(primary_balance))[::-1]
    ax_a.axvspan(-0.1, 0.1, color="#EDF4F1", zorder=0)
    ax_a.axvline(0, color=COLORS["ink"], linewidth=0.55)
    ax_a.scatter(primary_balance["standardized_mean_difference"], y, s=28, color=COLORS["green"], edgecolor="white", linewidth=0.5)
    ax_a.set_yticks(y, primary_balance["label"])
    ax_a.set_xlim(-0.12, 0.12)
    ax_a.set_xlabel("Standardized mean difference")
    ax_a.set_title("Outcome-blind matching achieved balance", pad=7)
    frame(ax_a)
    panel_label(ax_a, "a")

    display = effects[effects["scope"].eq("4.8-50 km")].copy()
    display = pd.concat(
        [
            display,
            per_event.assign(scope="4.8-50 km", metric="per_event", p_value=np.nan, p_bh_within_scope=np.nan),
        ],
        ignore_index=True,
        sort=False,
    )
    order = [
        "Fire-event density",
        "Fire-size density",
        "REPI density",
        "Mean fire size per event",
        "Mean REPI per event",
    ]
    display["metric_label"] = pd.Categorical(display["metric_label"], order, ordered=True)
    display = display.sort_values("metric_label", ascending=False)
    y = np.arange(len(display))
    ax_b.axvline(0, color=COLORS["ink"], linewidth=0.65)
    ax_b.errorbar(
        display["percent_difference"], y,
        xerr=[display["percent_difference"] - display["percent_ci_low"], display["percent_ci_high"] - display["percent_difference"]],
        fmt="o", color=COLORS["blue"], ecolor=COLORS["blue"], capsize=2.5, markersize=5,
    )
    ax_b.set_yticks(y, display["metric_label"].astype(str))
    ax_b.set_xlabel("City versus control difference (%)")
    ax_b.set_title("More events, not higher total pressure", pad=7)
    frame(ax_b)
    panel_label(ax_b, "b")

    path = pathway_effects[
        pathway_effects["metric"].eq("n_fires_density")
        & pathway_effects["analysis_subset"].eq("primary_common_support")
    ].copy()
    path = path.sort_values("percent_difference")
    y = np.arange(len(path))
    ax_c.axvline(0, color=COLORS["ink"], linewidth=0.65)
    ax_c.errorbar(
        path["percent_difference"], y,
        xerr=[path["percent_difference"] - path["percent_ci_low"], path["percent_ci_high"] - path["percent_difference"]],
        fmt="o", color=COLORS["gold"], ecolor=COLORS["gold"], capsize=2.5, markersize=5,
    )
    ax_c.set_yticks(y, path["pathway"])
    ax_c.set_xlabel("Fire-event density difference (%)")
    ax_c.set_title("Activity signature by landscape pathway", pad=7)
    frame(ax_c)
    panel_label(ax_c, "c")

    land = gpd.read_file(LAND).to_crs("EPSG:4326")
    land.plot(ax=ax_d, color=COLORS["land"], edgecolor=COLORS["land_edge"], linewidth=0.22)
    values = np.expm1(pair["mean_log_event_density_difference"]) * 100
    limit = 100.0
    scatter = ax_d.scatter(
        pair["longitude"], pair["latitude"], c=values.clip(-limit, limit), cmap="RdBu_r", vmin=-limit, vmax=limit,
        s=10 + 24 * np.sqrt(pair["pop_2025"] / pair["pop_2025"].max()), edgecolor="white", linewidth=0.28,
    )
    ax_d.set_xlim(-180, 180)
    ax_d.set_ylim(-58, 82)
    ax_d.set_xticks([-120, -60, 0, 60, 120])
    ax_d.set_yticks([-40, 0, 40, 80])
    ax_d.set_xlabel("Longitude")
    ax_d.set_ylabel("Latitude")
    ax_d.set_title("City-specific event-frequency contrast", pad=7)
    frame(ax_d, None)
    colorbar = fig.colorbar(scatter, ax=ax_d, orientation="horizontal", fraction=0.06, pad=0.19, aspect=28)
    colorbar.set_label("Mean city-control difference (%, clipped at +/-100)")
    panel_label(ax_d, "d")

    fig.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.09)
    stem = "FigS13_city_association_matched_activity_signature"
    fig.savefig(FIGURE / "png" / f"{stem}.png", dpi=500, bbox_inches="tight", transparent=True)
    fig.savefig(FIGURE / "pdf" / f"{stem}.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(FIGURE / "svg" / f"{stem}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)


def write_report(
    effects: pd.DataFrame,
    region: pd.DataFrame,
    pathway: pd.DataFrame,
    balance: pd.DataFrame,
    per_event: pd.DataFrame,
    composition: pd.DataFrame,
) -> None:
    global_rows = effects[effects["scope"].eq("4.8-50 km")].set_index("metric")
    event = global_rows.loc["n_fires_density"]
    size = global_rows.loc["fire_size_density"]
    repi = global_rows.loc["repi_density"]
    event_size = per_event.set_index("metric").loc["fire_size_per_event"]
    event_repi = per_event.set_index("metric").loc["repi_per_event"]
    cropland_repi = composition[
        composition["metric"].eq("repi") & composition["pathway"].eq("Cropland")
    ].iloc[0]
    significant_regions = region[region["p_bh"] < 0.05]
    report = [
        "# Matched-control city-association activity signature",
        "",
        "## Primary result",
        "",
        f"The primary common-support sample contained {int(event.n_pairs)} city-control pairs. "
        f"The maximum absolute covariate standardized mean difference was "
        f"{balance.loc[balance.analysis_subset.eq('primary_common_support'), 'standardized_mean_difference'].abs().max():.3f}.",
        "",
        f"Fire-event density was {event.percent_difference:.1f}% higher around cities "
        f"(95% CI {event.percent_ci_low:.1f}% to {event.percent_ci_high:.1f}%; p={event.p_value:.4g}; "
        f"BH-adjusted p={event.p_bh_within_scope:.4g}). Fire-size density differed by "
        f"{size.percent_difference:.1f}% (95% CI {size.percent_ci_low:.1f}% to {size.percent_ci_high:.1f}%), "
        f"whereas REPI density differed by {repi.percent_difference:.1f}% "
        f"(95% CI {repi.percent_ci_low:.1f}% to {repi.percent_ci_high:.1f}%).",
        "",
        f"Across the complete 22-year record, mean mapped fire size per event was {event_size.percent_difference:.1f}% lower "
        f"(city-bootstrap 95% CI {event_size.percent_ci_low:.1f}% to {event_size.percent_ci_high:.1f}%), and mean REPI per event was "
        f"{event_repi.percent_difference:.1f}% lower (95% CI {event_repi.percent_ci_low:.1f}% to {event_repi.percent_ci_high:.1f}%).",
        "",
        "This pattern supports a city-associated fire-activity signature, not a city-associated increase in total burned-area or emission pressure. More mapped events with lower per-event size is consistent with smaller or more fragmented mapped fires near cities.",
        "",
        f"At equal pair weight, cropland contributed {cropland_repi.mean_city_share_percent:.1f}% of city-side REPI and "
        f"{cropland_repi.mean_control_share_percent:.1f}% of control-side REPI, a paired difference of "
        f"{cropland_repi.paired_difference_percentage_points:.1f} percentage points "
        f"(95% CI {cropland_repi.bootstrap_ci_low:.1f} to {cropland_repi.bootstrap_ci_high:.1f}). "
        "The matched contrast therefore reveals a robust land-use substitution: more cropland fire activity near cities is offset globally by less open-vegetation and other fire pressure.",
        "",
        "## Heterogeneity",
        "",
        f"After false-discovery-rate correction, {len(significant_regions)} of {len(region)} eligible GHSL regions had a non-zero event-density contrast. "
        "Regional estimates and pathway-specific estimates are reported in the accompanying tables and must not be generalized as causal urbanization effects.",
        "",
        "## Interpretation boundary",
        "",
        "The translated controls test whether centring the same geometry on a major city changes observed fire activity relative to climate-, coast- and region-matched non-city locations. The design does not identify why event frequency differs, cannot distinguish ignition from perimeter segmentation, and does not establish smoke exposure or policy causality.",
    ]
    (OUT / "city_association_activity_signature_report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    setup()
    controls, panel, combined = load_data()
    effects = global_and_zone_effects(panel, combined)
    region = region_effects(combined)
    pathway_panel_data, pathway_effects = pathway_panel(controls, panel)
    pair = pair_signatures(combined, controls)
    annual = annual_contrast(combined)
    per_event = cumulative_per_event_contrasts(combined)
    composition = pathway_composition_summary(pathway_panel_data)
    balance = pd.read_csv(MATCHED / "matched_covariate_balance.csv")

    outputs = {
        "global_zone_effects.csv": effects,
        "regional_event_density_effects.csv": region,
        "pathway_effects.csv": pathway_effects,
        "pair_activity_signatures.csv": pair,
        "annual_event_density_contrast.csv": annual,
        "cumulative_per_event_contrasts.csv": per_event,
        "pathway_composition_summary.csv": composition,
    }
    for name, data in outputs.items():
        data.to_csv(OUT / name, index=False, encoding="utf-8-sig")
        data.to_csv(SOURCE / name, index=False, encoding="utf-8-sig")
    pathway_panel_data.to_csv(OUT / "pathway_city_control_annual_panel.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")
    balance.to_csv(SOURCE / "matched_covariate_balance.csv", index=False, encoding="utf-8-sig")
    plot_figure(balance, effects, region, pathway_effects, pair, per_event)
    write_report(effects, region, pathway_effects, balance, per_event, composition)
    print((OUT / "city_association_activity_signature_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
