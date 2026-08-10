from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
import statsmodels.formula.api as smf
from pyproj import Transformer
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
MATCHED = ROOT / "outputs" / "city_association_matched_controls_v3_pop1m"
CITY_EVENTS = ROOT / "outputs" / "robustness_unique_assignment_pop1m_annual" / "fire_city_band_matches_pop1m.csv.gz"
CONTROL_EVENTS = MATCHED / "translated_control_fire_matches.csv.gz"
IGNITIONS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_ignitions"
OUT = ROOT / "outputs" / "gfa_event_segmentation_sensitivity_pop1m"
SOURCE = PKG / "05_source_data" / "GFA_event_segmentation_sensitivity"
FIG = PKG / "03_figures"
REPORT = PKG / "01_manuscript_text" / "153_gfa_event_segmentation_sensitivity_results_v1.md"
CAPTION = PKG / "04_captions" / "FigS36_gfa_event_segmentation_sensitivity_caption.md"
STEM = "FigS36_gfa_event_segmentation_sensitivity"

ZONE_MAP = {"periurban_4p8_25km", "extended_25_50km"}
PATHWAY_MAP = {
    "Croplands": "Cropland",
    "Grasslands": "Open vegetation",
    "Savannas": "Open vegetation",
    "Woody savannas": "Open vegetation",
    "Closed shrublands": "Open vegetation",
    "Open shrublands": "Open vegetation",
}
SCENARIOS = {
    "Original mapped events": None,
    "5 km / 7 d": (5_000, 7, 0.0),
    "5 km / 7 d shifted": (5_000, 7, 0.5),
    "10 km / 14 d": (10_000, 14, 0.0),
    "10 km / 14 d shifted": (10_000, 14, 0.5),
}


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    CAPTION.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg", "tiff"):
        (FIG / ext).mkdir(parents=True, exist_ok=True)


def load_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    controls = pd.read_csv(MATCHED / "matched_control_locations.csv")
    eligible = set(controls.loc[controls["primary_eligible"], "city_id"].astype(int))
    city = pd.read_csv(CITY_EVENTS)
    city = city[city["zone"].isin(ZONE_MAP) & city["city_id"].isin(eligible)].copy()
    city = city.rename(columns={"city_id": "pair_id"})
    city["object_type"] = "city"
    control = pd.read_csv(CONTROL_EVENTS)
    control = control[control["zone"].isin(ZONE_MAP) & control["pair_id"].isin(eligible)].copy()
    control["object_type"] = "control"
    keep = ["year", "fire_ID", "year_fire_id", "pair_id", "object_type", "landcover"]
    events = pd.concat([city[keep], control[keep]], ignore_index=True)
    events["pathway"] = events["landcover"].map(PATHWAY_MAP).fillna("Other")
    events = events.drop_duplicates(["year", "fire_ID", "pair_id", "object_type", "pathway"])

    area = pd.read_csv(MATCHED / "city_control_annual_panel.csv.gz")
    area = area[area["pair_id"].isin(eligible)]
    area = area.groupby(["pair_id", "year", "object_type"], as_index=False)["zone_area_km2"].sum()
    pathways = pd.DataFrame({"pathway": ["Cropland", "Open vegetation", "Other"]})
    base = area.merge(pathways, how="cross")
    return events, base


def attach_coordinates(events: pd.DataFrame) -> pd.DataFrame:
    cache = OUT / "selected_event_ignition_attributes.csv.gz"
    if cache.exists():
        attributes = pd.read_csv(cache)
    else:
        frames = []
        for year, group in events.groupby("year", sort=True):
            ids = set(group["fire_ID"].astype(int).unique())
            path = IGNITIONS / f"GFA_v20240409_ignitions_{int(year)}.shp"
            attrs = pyogrio.read_dataframe(
                path,
                columns=["fire_ID", "lat", "lon", "start_date"],
                read_geometry=False,
            )
            attrs = attrs[attrs["fire_ID"].isin(ids)].copy()
            attrs["year"] = int(year)
            frames.append(attrs)
            print(f"{year}: retained {len(attrs):,} selected GFA events", flush=True)
        attributes = pd.concat(frames, ignore_index=True)
        attributes.to_csv(cache, index=False, compression="gzip", encoding="utf-8-sig")
    attributes["start_date"] = pd.to_datetime(attributes["start_date"], errors="coerce")
    attributes = attributes.dropna(subset=["lat", "lon", "start_date"])
    duplicate_rows = int(attributes.duplicated(["year", "fire_ID"], keep=False).sum())
    duplicate_keys = int(
        attributes.loc[attributes.duplicated(["year", "fire_ID"], keep=False), ["year", "fire_ID"]]
        .drop_duplicates()
        .shape[0]
    )
    consistency = attributes.groupby(["year", "fire_ID"], as_index=False).agg(
        n_lat=("lat", "nunique"), n_lon=("lon", "nunique"), n_date=("start_date", "nunique")
    )
    if ((consistency["n_lat"] > 1) | (consistency["n_lon"] > 1) | (consistency["n_date"] > 1)).any():
        raise ValueError("Duplicate year-fire_ID keys have inconsistent coordinates or dates")
    attributes = attributes.drop_duplicates(["year", "fire_ID"]).copy()
    pd.DataFrame(
        [{"duplicate_rows": duplicate_rows, "duplicate_keys": duplicate_keys, "inconsistent_keys": 0}]
    ).to_csv(OUT / "ignition_attribute_duplicate_audit.csv", index=False, encoding="utf-8-sig")
    transformer = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
    x, y = transformer.transform(attributes["lon"].to_numpy(), attributes["lat"].to_numpy())
    attributes["x"] = x
    attributes["y"] = y
    attributes["day_index"] = (attributes["start_date"] - pd.Timestamp("2000-01-01")).dt.days
    return events.merge(
        attributes[["year", "fire_ID", "x", "y", "day_index"]],
        on=["year", "fire_ID"],
        how="inner",
        validate="many_to_one",
    )


def scenario_counts(events: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    frames = []
    keys = ["pair_id", "year", "object_type", "pathway"]
    for name, specification in SCENARIOS.items():
        data = events.copy()
        if specification is None:
            grouped = data.groupby(keys, as_index=False).agg(activity_units=("year_fire_id", "nunique"))
        else:
            cell_m, days, shift = specification
            data["grid_x"] = np.floor((data["x"] + shift * cell_m) / cell_m).astype(int)
            data["grid_y"] = np.floor((data["y"] + shift * cell_m) / cell_m).astype(int)
            data["time_bin"] = np.floor((data["day_index"] + shift * days) / days).astype(int)
            data["activity_id"] = (
                data["grid_x"].astype(str)
                + "_"
                + data["grid_y"].astype(str)
                + "_"
                + data["time_bin"].astype(str)
            )
            grouped = data.groupby(keys, as_index=False).agg(activity_units=("activity_id", "nunique"))
        panel = base.merge(grouped, on=keys, how="left")
        panel["activity_units"] = panel["activity_units"].fillna(0)
        panel["activity_density"] = panel["activity_units"] / panel["zone_area_km2"] * 1000
        panel["log1p_activity_density"] = np.log1p(panel["activity_density"])
        panel["is_city"] = panel["object_type"].eq("city").astype(int)
        panel["scenario"] = name
        frames.append(panel)
    return pd.concat(frames, ignore_index=True)


def fixed_effects(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, pathway), data in panel.groupby(["scenario", "pathway"], sort=False):
        model = smf.ols(
            "log1p_activity_density ~ is_city + C(pair_id) + C(year)", data=data
        ).fit(cov_type="cluster", cov_kwds={"groups": data["pair_id"]})
        interval = model.conf_int().loc["is_city"]
        coefficient = float(model.params["is_city"])
        rows.append(
            {
                "scenario": scenario,
                "pathway": pathway,
                "coefficient": coefficient,
                "ci_low": float(interval.iloc[0]),
                "ci_high": float(interval.iloc[1]),
                "percent_difference": float(np.expm1(coefficient) * 100),
                "percent_ci_low": float(np.expm1(interval.iloc[0]) * 100),
                "percent_ci_high": float(np.expm1(interval.iloc[1]) * 100),
                "p_value": float(model.pvalues["is_city"]),
                "n_pairs": int(data["pair_id"].nunique()),
                "n_pair_year_objects": int(len(data)),
            }
        )
    result = pd.DataFrame(rows)
    result["p_fdr"] = result.groupby("scenario")["p_value"].transform(
        lambda values: multipletests(values, method="fdr_bh")[1]
    )
    return result


def retention(panel: pd.DataFrame) -> pd.DataFrame:
    totals = panel.groupby(["scenario", "object_type"], as_index=False)["activity_units"].sum()
    original = totals[totals["scenario"].eq("Original mapped events")].set_index("object_type")["activity_units"]
    totals["retained_share_of_original"] = totals.apply(
        lambda row: row.activity_units / original.loc[row.object_type], axis=1
    )
    return totals


def plot_results(effects: pd.DataFrame, retained: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 7.8,
            "axes.labelsize": 7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.transparent": True,
        }
    )
    colors = {"Cropland": "#D58B76", "Open vegetation": "#78A99A", "Other": "#91A0AD"}
    order = list(SCENARIOS)
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 3.0))
    y_base = np.arange(len(order))[::-1]
    offsets = {"Cropland": 0.20, "Open vegetation": 0.0, "Other": -0.20}
    for pathway in ("Cropland", "Open vegetation", "Other"):
        data = effects[effects.pathway.eq(pathway)].set_index("scenario").loc[order]
        y = y_base + offsets[pathway]
        axes[0].hlines(y, data.percent_ci_low, data.percent_ci_high, color=colors[pathway], linewidth=1.1)
        axes[0].scatter(data.percent_difference, y, color=colors[pathway], s=28, edgecolor="white", linewidth=0.45, label=pathway, zorder=3)
    axes[0].axvline(0, color="#5F6870", linewidth=0.6)
    axes[0].set_yticks(y_base, order)
    axes[0].set_xlabel("City-control activity-unit difference (%)")
    axes[0].set_title("Cropland contrast survives event coarsening", loc="left", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False, ncol=3, fontsize=6.2)

    pivot = retained.pivot(index="scenario", columns="object_type", values="retained_share_of_original").loc[order]
    x = np.arange(len(order))
    width = 0.34
    axes[1].bar(x - width / 2, pivot["city"] * 100, width, color="#7EA6B8", label="City-indexed")
    axes[1].bar(x + width / 2, pivot["control"] * 100, width, color="#C5CDD2", label="Matched control")
    short_labels = ["Original", "5 km / 7 d", "5 km / 7 d\nshifted", "10 km / 14 d", "10 km / 14 d\nshifted"]
    axes[1].set_xticks(x, short_labels, rotation=0)
    axes[1].tick_params(axis="x", labelsize=6.0)
    axes[1].set_ylabel("Activity units retained (%)")
    axes[1].set_title("Coarsening removes split-event multiplicity", loc="left", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False, ncol=2, fontsize=6.2)
    for label, axis in zip("ab", axes):
        axis.text(-0.10, 1.08, label, transform=axis.transAxes, fontweight="bold", fontsize=8.5)
        axis.grid(axis="x" if axis is axes[0] else "y", color="#E9EDF0", linewidth=0.45)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.52)
            spine.set_color("#59636B")
    fig.subplots_adjust(left=0.16, right=0.99, top=0.86, bottom=0.27, wspace=0.35)
    for ext in ("png", "pdf", "svg", "tiff"):
        fig.savefig(FIG / ext / f"{STEM}.{ext}", dpi=600 if ext in {"png", "tiff"} else None, bbox_inches="tight", transparent=True)
    plt.close(fig)


def write_report(events: pd.DataFrame, effects: pd.DataFrame, retained: pd.DataFrame) -> None:
    cropland = effects[effects.pathway.eq("Cropland")].set_index("scenario").loc[list(SCENARIOS)]
    rows = [
        "| Event representation | Cropland city-control difference | 95% CI | FDR p |",
        "|---|---:|---:|---:|",
    ]
    for scenario, row in cropland.iterrows():
        rows.append(
            f"| {scenario} | {row.percent_difference:.1f}% | {row.percent_ci_low:.1f}% to {row.percent_ci_high:.1f}% | {row.p_fdr:.4g} |"
        )
    duplicate_audit = pd.read_csv(OUT / "ignition_attribute_duplicate_audit.csv").iloc[0]
    REPORT.write_text(
        "\n".join(
            [
                "# GFA event-segmentation sensitivity",
                "",
                "## Question and design",
                "",
                "The Updated Global Fire Atlas can split adjacent burned patches into more than one mapped event. "
                "This sensitivity therefore replaces the original event count with deterministic spatiotemporal activity units: "
                "unique equal-area grid cells crossed with fixed ignition-date bins. The 5 km/7 day and 10 km/14 day settings, "
                "each with an unshifted and half-cell/half-window shifted origin, deliberately coarsen nearby mapped events. "
                "They are sensitivity representations, not estimates of independent ignition episodes.",
                "",
                f"The audit uses {len(events):,} linked city/control event records from 302 matched pairs and retains the locked "
                "4.8-50 km geometry, broad landscape pathways, pair and year fixed effects, and pair-clustered standard errors.",
                f"The selected ignition attributes contained {int(duplicate_audit.duplicate_keys):,} duplicated year-fire_ID keys "
                f"({int(duplicate_audit.duplicate_rows):,} rows). All duplicate copies had identical coordinates and dates and were "
                "deterministically collapsed before event-to-bin assignment.",
                "",
                "## Cropland result",
                "",
                *rows,
                "",
                "## Coarsening strength",
                "",
                retained.to_csv(index=False, float_format="%.6g").strip(),
                "",
                "## Interpretation boundary",
                "",
                "The main recurrence and pressure claims do not use event count as their outcome; they use REPI, annual reference-level "
                "excess and GFA burned footprints. This audit only tests whether the auxiliary city-control event-frequency signature is "
                "an artefact of mapped-event segmentation. A stable cropland contrast across coarsened representations supports the "
                "activity-signature interpretation, but the units must not be relabelled as independent ignitions.",
            ]
        ),
        encoding="utf-8",
    )
    CAPTION.write_text(
        "**Figure S36 | City-associated cropland activity is robust to coarsening of mapped GFA events.** Original mapped-event counts were replaced by unique 5 or 10 km equal-area cells crossed with 7 or 14 day ignition windows, with shifted-origin sensitivities. Panel a reports pair- and year-adjusted city-control contrasts; panel b shows the degree of count coarsening. These representations test segmentation sensitivity and are not interpreted as independent ignition counts.",
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    events, base = load_events()
    events = attach_coordinates(events)
    panel = scenario_counts(events, base)
    effects = fixed_effects(panel)
    retained = retention(panel)
    panel.to_csv(OUT / "segmentation_sensitivity_panel.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")
    effects.to_csv(OUT / "segmentation_sensitivity_fixed_effects.csv", index=False, encoding="utf-8-sig")
    retained.to_csv(OUT / "segmentation_sensitivity_retention.csv", index=False, encoding="utf-8-sig")
    effects.to_csv(SOURCE / "segmentation_sensitivity_fixed_effects.csv", index=False, encoding="utf-8-sig")
    retained.to_csv(SOURCE / "segmentation_sensitivity_retention.csv", index=False, encoding="utf-8-sig")
    plot_results(effects, retained)
    write_report(events, effects, retained)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
