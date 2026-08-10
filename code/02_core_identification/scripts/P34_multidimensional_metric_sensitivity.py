from pathlib import Path
import importlib.util

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).with_name("P33_multidimensional_fire_activity_validation.py")
OUT = ROOT / "outputs" / "multidimensional_fire_activity_validation_pop1m"
SOURCE = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "Multidimensional_fire_activity_validation"
)
REPORT = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "01_manuscript_text"
    / "171_multidimensional_metric_sensitivity_results_v1.md"
)


def load_primary_module():
    spec = importlib.util.spec_from_file_location("primary_metric", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def membership_jaccard(left, right):
    left_set = set(
        map(
            tuple,
            left.loc[left["recurrent_multi"], ["city_id", "zone"]].to_numpy(),
        )
    )
    right_set = set(
        map(
            tuple,
            right.loc[right["recurrent_multi"], ["city_id", "zone"]].to_numpy(),
        )
    )
    return len(left_set & right_set) / len(left_set | right_set)


def run_contract(module, name, components, events, base, primary_units):
    full = module.add_multidimensional_references(
        components, events, list(range(2002, 2024)), name
    )
    early11 = module.add_multidimensional_references(
        components, events, list(range(2002, 2013)), name + "_early11"
    )
    late11 = module.add_multidimensional_references(
        components, events, list(range(2013, 2024)), name + "_late11"
    )
    early10 = module.add_multidimensional_references(
        components, events, list(range(2002, 2012)), name + "_early10"
    )
    full_units = module.recurrence_units(full, 11)
    early11_units = module.recurrence_units(early11, 6)
    early10_units = module.recurrence_units(early10, 5)
    _, temporal, temporal_regions = module.temporal_validation(early11, late11)
    viirs, viirs_regions, _ = module.viirs_validation(early10_units)
    gfed, gfed_regions, _ = module.gfed_validation(early11_units, base)
    t = temporal.iloc[0]
    v = viirs.iloc[0]
    g = gfed.iloc[0]
    pathway = (
        full_units[full_units["recurrent_multi"]]
        .groupby("pathway", as_index=False)
        .agg(mfad=("cumulative_mfad", "sum"))
    )
    pathway["share"] = pathway["mfad"] / pathway["mfad"].sum()
    shares = pathway.set_index("pathway")["share"].to_dict()
    return {
        "contract": name,
        "recurrent_units": int(full_units["recurrent_multi"].sum()),
        "jaccard_with_primary": membership_jaccard(full_units, primary_units),
        "temporal_auc": t["auc"],
        "temporal_auc_ci_low": t["auc_ci_low"],
        "temporal_auc_ci_high": t["auc_ci_high"],
        "temporal_leave_region_min_auc": temporal_regions["auc"].min(),
        "viirs_density_ratio": v["density_ratio"],
        "viirs_ci_low": v["ci_low"],
        "viirs_ci_high": v["ci_high"],
        "viirs_leave_region_min_ratio": viirs_regions["density_ratio"].min(),
        "gfed_area_share": g["area_share"],
        "gfed_carbon_share": g["carbon_share"],
        "gfed_density_ratio": g["carbon_density_ratio"],
        "gfed_ci_low": g["ci_low"],
        "gfed_ci_high": g["ci_high"],
        "gfed_leave_region_min_share": gfed_regions["carbon_share"].min(),
        "cropland_mfad_share": shares.get("Cropland-managed", 0),
        "open_vegetation_mfad_share": shares.get("Open vegetation", 0),
        "forest_mfad_share": shares.get("Forest", 0),
    }


def main():
    module = load_primary_module()
    events = module.load_events()
    base = module.load_base()
    components = pd.read_csv(OUT / "multidimensional_component_annual_panel.csv.gz")
    primary_units = pd.read_csv(OUT / "multidimensional_full_recurrence_units.csv")
    contracts = []

    raw = components.copy()
    raw["activity_density"] = raw["raw_event_density"]
    contracts.append(
        run_contract(
            module,
            "raw_event_frequency",
            raw,
            events,
            base,
            primary_units,
        )
    )

    coarse = components.copy()
    coarse["activity_density"] = coarse["activity_density_10km_14d"]
    contracts.append(
        run_contract(
            module,
            "coarse_10km_14d_activity",
            coarse,
            events,
            base,
            primary_units,
        )
    )

    median_duration = components.copy()
    median_duration["persistence_density"] = median_duration[
        "median_duration"
    ].fillna(0)
    contracts.append(
        run_contract(
            module,
            "median_event_duration",
            median_duration,
            events,
            base,
            primary_units,
        )
    )

    result = pd.DataFrame(contracts)
    result.to_csv(OUT / "multidimensional_metric_sensitivity_summary.csv", index=False)
    result.to_csv(
        SOURCE / "multidimensional_metric_sensitivity_summary.csv", index=False
    )
    lower_jaccard = result["jaccard_with_primary"].min()
    auc_range = (result["temporal_auc"].min(), result["temporal_auc"].max())
    viirs_range = (
        result["viirs_density_ratio"].min(),
        result["viirs_density_ratio"].max(),
    )
    carbon_range = (
        result["gfed_carbon_share"].min(),
        result["gfed_carbon_share"].max(),
    )
    cropland_range = (
        result["cropland_mfad_share"].min(),
        result["cropland_mfad_share"].max(),
    )
    open_range = (
        result["open_vegetation_mfad_share"].min(),
        result["open_vegetation_mfad_share"].max(),
    )
    rows = "\n".join(
        f"- {row.contract}: recurrent n={int(row.recurrent_units)}, "
        f"Jaccard={row.jaccard_with_primary:.3f}, AUC={row.temporal_auc:.3f}, "
        f"VIIRS ratio={row.viirs_density_ratio:.3f}, GFED carbon share={row.gfed_carbon_share:.1%}, "
        f"cropland/open-vegetation MFAD={row.cropland_mfad_share:.1%}/{row.open_vegetation_mfad_share:.1%}."
        for row in result.itertuples()
    )
    report = f"""# Multidimensional metric representation sensitivity

## Contracts

The frozen primary uses cumulative event-duration density and unique 5 km x 7-day activity units. Three alternatives changed one component at a time: raw GFA event frequency, 10 km x 14-day activity units, and median event duration.

## Results

{rows}

Across alternatives, membership Jaccard with the primary definition was at least {lower_jaccard:.3f}; temporal AUC ranged from {auc_range[0]:.3f} to {auc_range[1]:.3f}; later VIIRS density ratios ranged from {viirs_range[0]:.3f} to {viirs_range[1]:.3f}; and later GFED carbon shares ranged from {carbon_range[0]:.1%} to {carbon_range[1]:.1%}. Cropland MFAD shares ranged from {cropland_range[0]:.1%} to {cropland_range[1]:.1%}, and open-vegetation shares from {open_range[0]:.1%} to {open_range[1]:.1%}.

## Interpretation

The sensitivity family tests whether the multidimensional result is created by one event-segmentation or persistence representation. Admission requires every contract to retain AUC above 0.75 and VIIRS and GFED density-ratio confidence intervals above one. Pathway shares are treated as stable only if their ranges do not reverse the dominant interpretation.
"""
    REPORT.write_text(report, encoding="utf-8")
    (SOURCE / "multidimensional_metric_sensitivity_report.md").write_text(
        report, encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
