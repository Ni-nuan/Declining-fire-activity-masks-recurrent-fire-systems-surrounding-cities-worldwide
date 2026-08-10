from pathlib import Path
import importlib.util

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PRIMARY_SCRIPT = Path(__file__).with_name(
    "P33_multidimensional_fire_activity_validation.py"
)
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
    / "172_multidimensional_metric_component_ablation_v1.md"
)


def load_primary_module():
    spec = importlib.util.spec_from_file_location(
        "primary_metric", PRIMARY_SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def set_single_dimension(panel, dimension):
    data = panel.copy()
    data["multi_exceed"] = data[f"{dimension}_flag"]
    data["mfad"] = data[f"{dimension}_deviation"]
    data["dimension_count"] = data["multi_exceed"].astype(int)
    return data


def jaccard(left, right):
    left_set = set(
        map(
            tuple,
            left.loc[left["recurrent_multi"], ["city_id", "zone"]].to_numpy(),
        )
    )
    right_set = set(
        map(
            tuple,
            right.loc[
                right["recurrent_multi"], ["city_id", "zone"]
            ].to_numpy(),
        )
    )
    return len(left_set & right_set) / len(left_set | right_set)


def evaluate_dimension(
    module,
    dimension,
    full,
    early11,
    late11,
    early10,
    base,
    primary_units,
):
    full_single = set_single_dimension(full, dimension)
    early11_single = set_single_dimension(early11, dimension)
    late11_single = set_single_dimension(late11, dimension)
    early10_single = set_single_dimension(early10, dimension)

    full_units = module.recurrence_units(full_single, 11)
    early11_units = module.recurrence_units(early11_single, 6)
    early10_units = module.recurrence_units(early10_single, 5)
    _, temporal, temporal_regions = module.temporal_validation(
        early11_single, late11_single
    )
    viirs, viirs_regions, _ = module.viirs_validation(early10_units)
    gfed, gfed_regions, _ = module.gfed_validation(early11_units, base)

    recurrent = full_units[full_units["recurrent_multi"]]
    pathway = (
        recurrent.groupby("pathway", as_index=False)
        .agg(deviation=(f"cumulative_mfad", "sum"))
    )
    pathway["share"] = pathway["deviation"] / pathway["deviation"].sum()
    shares = pathway.set_index("pathway")["share"].to_dict()

    t = temporal.iloc[0]
    v = viirs.iloc[0]
    g = gfed.iloc[0]
    return {
        "dimension": dimension,
        "full_recurrent_units": int(full_units["recurrent_multi"].sum()),
        "jaccard_with_primary": jaccard(full_units, primary_units),
        "temporal_auc": t["auc"],
        "temporal_auc_ci_low": t["auc_ci_low"],
        "temporal_auc_ci_high": t["auc_ci_high"],
        "temporal_leave_region_min_auc": temporal_regions["auc"].min(),
        "viirs_density_ratio": v["density_ratio"],
        "viirs_ci_low": v["ci_low"],
        "viirs_ci_high": v["ci_high"],
        "viirs_leave_region_min_ratio": viirs_regions[
            "density_ratio"
        ].min(),
        "gfed_area_share": g["area_share"],
        "gfed_carbon_share": g["carbon_share"],
        "gfed_density_ratio": g["carbon_density_ratio"],
        "gfed_ci_low": g["ci_low"],
        "gfed_ci_high": g["ci_high"],
        "gfed_leave_region_min_share": gfed_regions["carbon_share"].min(),
        "cropland_deviation_share": shares.get("Cropland-managed", 0),
        "open_vegetation_deviation_share": shares.get(
            "Open vegetation", 0
        ),
    }


def main():
    module = load_primary_module()
    events = module.load_events()
    base = module.load_base()
    components = pd.read_csv(
        OUT / "multidimensional_component_annual_panel.csv.gz"
    )
    primary_units = pd.read_csv(
        OUT / "multidimensional_full_recurrence_units.csv"
    )

    full = module.add_multidimensional_references(
        components, events, list(range(2002, 2024)), "ablation_full"
    )
    early11 = module.add_multidimensional_references(
        components, events, list(range(2002, 2013)), "ablation_early11"
    )
    late11 = module.add_multidimensional_references(
        components, events, list(range(2013, 2024)), "ablation_late11"
    )
    early10 = module.add_multidimensional_references(
        components, events, list(range(2002, 2012)), "ablation_early10"
    )

    rows = [
        evaluate_dimension(
            module,
            dimension,
            full,
            early11,
            late11,
            early10,
            base,
            primary_units,
        )
        for dimension in ["extent", "persistence", "activity"]
    ]
    result = pd.DataFrame(rows)
    result.to_csv(
        OUT / "multidimensional_metric_component_ablation.csv", index=False
    )
    result.to_csv(
        SOURCE / "multidimensional_metric_component_ablation.csv",
        index=False,
    )

    detail = "\n".join(
        f"- {row.dimension}: recurrent n={int(row.full_recurrent_units)}, "
        f"Jaccard with the concordance rule={row.jaccard_with_primary:.3f}, "
        f"temporal AUC={row.temporal_auc:.3f}, "
        f"later VIIRS density ratio={row.viirs_density_ratio:.3f} "
        f"(95% CI {row.viirs_ci_low:.3f}-{row.viirs_ci_high:.3f}), "
        f"later GFED carbon-density ratio={row.gfed_density_ratio:.3f} "
        f"(95% CI {row.gfed_ci_low:.3f}-{row.gfed_ci_high:.3f})."
        for row in result.itertuples()
    )
    report = f"""# Multidimensional fire-activity component ablation

## Purpose

This ablation asks whether the concordance-based classification merely renames
fire extent. Each annual component was used alone, with the same leave-one-out
same-type reference, recurrence thresholds and out-of-period validation
contracts as the primary two-of-three rule.

## Results

{detail}

## Interpretation boundary

The ablation is not a model-selection contest. Similar external validity across
single components is expected because extent, persistence and activity density
describe coupled properties of the same fire system. The primary contribution
of the two-of-three rule is interpretive discipline: a city-zone-year is not
called concordantly elevated when only one fire attribute is above its annual
peer reference. MFAD remains a secondary unitless ranking summary and is not a
physical emission, exposure, damage or policy-effect metric.
"""
    REPORT.write_text(report, encoding="utf-8")
    (SOURCE / "multidimensional_metric_component_ablation_report.md").write_text(
        report, encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
