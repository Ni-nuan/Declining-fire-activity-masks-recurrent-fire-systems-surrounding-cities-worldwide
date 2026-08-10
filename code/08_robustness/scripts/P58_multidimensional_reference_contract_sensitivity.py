from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PRIMARY_SCRIPT = (
    ROOT
    / "code"
    / "02_core_identification"
    / "scripts"
    / "P33_multidimensional_fire_activity_validation.py"
)
PRIMARY_RESULTS = ROOT / "outputs" / "multidimensional_fire_activity_validation_pop1m"
OUT = (
    ROOT
    / "outputs"
    / "pnas_submission_package"
    / "05_analysis_results"
    / "02_reference_contracts"
)
SOURCE = (
    ROOT
    / "outputs"
    / "manuscript_ready_package"
    / "05_source_data"
    / "PNAS_identification_robustness"
    / "02_reference_contracts"
)

METRICS = ["extent_density", "persistence_density", "activity_density"]
PRIMARY_HIERARCHY = [
    (["year", "region", "zone", "pathway"], "region_zone_pathway"),
    (["year", "region", "zone"], "region_zone"),
    (["year", "zone", "pathway"], "global_zone_pathway"),
    (["year", "zone"], "global_zone"),
]
CONTRACTS = [
    {
        "name": "primary_active_median",
        "active_only": True,
        "statistic": "median",
        "hierarchy": PRIMARY_HIERARCHY,
    },
    {
        "name": "active_p60",
        "active_only": True,
        "statistic": "p60",
        "hierarchy": PRIMARY_HIERARCHY,
    },
    {
        "name": "active_geometric_mean",
        "active_only": True,
        "statistic": "geometric_mean",
        "hierarchy": PRIMARY_HIERARCHY,
    },
    {
        "name": "all_peer_median",
        "active_only": False,
        "statistic": "median",
        "hierarchy": PRIMARY_HIERARCHY,
    },
    {
        "name": "strict_region_zone_pathway",
        "active_only": True,
        "statistic": "median",
        "hierarchy": [PRIMARY_HIERARCHY[0]],
    },
]


def load_primary_module():
    spec = importlib.util.spec_from_file_location("p33_primary", PRIMARY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def statistic(values: np.ndarray, name: str) -> float:
    if name == "median":
        return float(np.median(values))
    if name == "p60":
        return float(np.quantile(values, 0.60))
    if name == "geometric_mean":
        return float(np.expm1(np.mean(np.log1p(values))))
    raise ValueError(f"Unknown reference statistic: {name}")


def loo_reference(
    panel: pd.DataFrame,
    metric: str,
    group_columns: list[str],
    active_only: bool,
    statistic_name: str,
    min_peers: int = 10,
) -> tuple[pd.Series, pd.Series]:
    reference = pd.Series(np.nan, index=panel.index, dtype=float)
    counts = pd.Series(0, index=panel.index, dtype=int)
    for _, group in panel.groupby(group_columns, sort=False, dropna=False):
        values = group[metric].to_numpy(dtype=float)
        eligible = (
            group["extent_density"].to_numpy(dtype=float) > 0
            if active_only
            else np.ones(len(group), dtype=bool)
        )
        indices = group.index.to_numpy()
        for position, index in enumerate(indices):
            mask = eligible.copy()
            mask[position] = False
            pool = values[mask]
            if len(pool) >= min_peers:
                reference.at[index] = statistic(pool, statistic_name)
                counts.at[index] = len(pool)
    return reference, counts


def build_panel(
    primary,
    components: pd.DataFrame,
    events: pd.DataFrame,
    years: list[int],
    contract: dict,
    label: str,
) -> tuple[pd.DataFrame, int]:
    data = components[components["year"].isin(years)].copy().reset_index(drop=True)
    period = primary.period_pathways(events, components, years)
    data = data.drop(columns=["pathway"]).merge(
        period, on=["city_id", "zone"], how="left", validate="many_to_one"
    )
    data = data.rename(columns={"period_pathway": "pathway"})

    unresolved_any = pd.Series(False, index=data.index)
    for metric in METRICS:
        reference = pd.Series(np.nan, index=data.index, dtype=float)
        reference_n = pd.Series(0, index=data.index, dtype=int)
        reference_scope = pd.Series("", index=data.index, dtype=object)
        for columns, scope_name in contract["hierarchy"]:
            candidate, counts = loo_reference(
                data,
                metric,
                columns,
                contract["active_only"],
                contract["statistic"],
            )
            fill = reference.isna() & candidate.notna()
            reference.loc[fill] = candidate.loc[fill]
            reference_n.loc[fill] = counts.loc[fill]
            reference_scope.loc[fill] = scope_name
        short = metric.replace("_density", "")
        data[f"{short}_reference"] = reference
        data[f"{short}_reference_n"] = reference_n
        data[f"{short}_reference_scope"] = reference_scope
        unresolved_any |= reference.isna()

    incomplete_units = (
        data.loc[unresolved_any, ["city_id", "zone"]].drop_duplicates()
    )
    if len(incomplete_units):
        keys = pd.MultiIndex.from_frame(incomplete_units)
        data_keys = pd.MultiIndex.from_frame(data[["city_id", "zone"]])
        data = data[~data_keys.isin(keys)].copy().reset_index(drop=True)

    deviations = []
    flags = []
    for metric in METRICS:
        short = metric.replace("_density", "")
        reference = data[f"{short}_reference"].to_numpy(dtype=float)
        observed = data[metric].to_numpy(dtype=float)
        flag = observed > reference
        deviation = np.maximum(0, np.log1p(observed) - np.log1p(reference))
        data[f"{short}_flag"] = flag
        data[f"{short}_deviation"] = deviation
        flags.append(f"{short}_flag")
        deviations.append(f"{short}_deviation")
    data["dimension_count"] = data[flags].sum(axis=1)
    data["multi_exceed"] = data["dimension_count"] >= 2
    data["mfad_unconditional"] = data[deviations].mean(axis=1)
    data["mfad"] = (
        data["mfad_unconditional"] * data["multi_exceed"].astype(int)
    )
    data["classification_period"] = label
    data["reference_contract"] = contract["name"]
    return data, len(incomplete_units)


def membership_jaccard(
    primary_units: pd.DataFrame, alternative_units: pd.DataFrame
) -> float:
    primary_set = set(
        map(
            tuple,
            primary_units.loc[
                primary_units["recurrent_multi"], ["city_id", "zone"]
            ].to_numpy(),
        )
    )
    alternative_set = set(
        map(
            tuple,
            alternative_units.loc[
                alternative_units["recurrent_multi"], ["city_id", "zone"]
            ].to_numpy(),
        )
    )
    return len(primary_set & alternative_set) / len(primary_set | alternative_set)


def summary_markdown(summary: pd.DataFrame) -> str:
    columns = [
        "reference_contract",
        "full_units",
        "recurrent_units",
        "recurrent_prevalence",
        "membership_jaccard_vs_primary",
        "early_late_auc",
        "leave_region_out_auc_min",
    ]
    lines = [
        "| Contract | Units | Recurrent | Prevalence | Jaccard | AUC | Min leave-region-out AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary[columns].itertuples(index=False):
        lines.append(
            f"| {row.reference_contract} | {int(row.full_units)} | "
            f"{int(row.recurrent_units)} | {row.recurrent_prevalence:.3f} | "
            f"{row.membership_jaccard_vs_primary:.3f} | "
            f"{row.early_late_auc:.3f} | "
            f"{row.leave_region_out_auc_min:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    primary = load_primary_module()
    events = primary.load_events()
    base = primary.load_base()
    components = primary.aggregate_components(events, base)
    primary_units = pd.read_csv(
        PRIMARY_RESULTS / "multidimensional_full_recurrence_units.csv"
    )

    summaries = []
    scope_rows = []
    unit_frames = []
    for contract in CONTRACTS:
        full, incomplete_full = build_panel(
            primary,
            components,
            events,
            list(range(2002, 2024)),
            contract,
            "2002-2023",
        )
        early, incomplete_early = build_panel(
            primary,
            components,
            events,
            list(range(2002, 2013)),
            contract,
            "2002-2012",
        )
        late, incomplete_late = build_panel(
            primary,
            components,
            events,
            list(range(2013, 2024)),
            contract,
            "2013-2023",
        )
        common_keys = (
            early[["city_id", "zone"]]
            .drop_duplicates()
            .merge(late[["city_id", "zone"]].drop_duplicates())
        )
        early = early.merge(common_keys, on=["city_id", "zone"], how="inner")
        late = late.merge(common_keys, on=["city_id", "zone"], how="inner")

        full_units = primary.recurrence_units(full, 11)
        temporal_units, temporal, temporal_regions = primary.temporal_validation(
            early, late
        )
        recurrent = full_units["recurrent_multi"]
        mfad_total = full_units["cumulative_mfad"].sum()
        recurrent_share = (
            full_units.loc[recurrent, "cumulative_mfad"].sum() / mfad_total
            if mfad_total > 0
            else np.nan
        )
        row = temporal.iloc[0]
        summaries.append(
            {
                "reference_contract": contract["name"],
                "full_units": len(full_units),
                "incomplete_full_units_removed": incomplete_full,
                "incomplete_early_units_removed": incomplete_early,
                "incomplete_late_units_removed": incomplete_late,
                "recurrent_units": int(recurrent.sum()),
                "recurrent_prevalence": float(recurrent.mean()),
                "recurrent_mfad_share": recurrent_share,
                "membership_jaccard_vs_primary": membership_jaccard(
                    primary_units, full_units
                ),
                "early_late_auc": float(row["auc"]),
                "auc_ci_low": float(row["auc_ci_low"]),
                "auc_ci_high": float(row["auc_ci_high"]),
                "leave_region_out_auc_min": float(
                    temporal_regions["auc"].min()
                ),
            }
        )
        full_units["reference_contract"] = contract["name"]
        unit_frames.append(full_units)
        for attribute in [
            "extent_reference_scope",
            "persistence_reference_scope",
            "activity_reference_scope",
        ]:
            counts = full[attribute].value_counts()
            for scope, count in counts.items():
                scope_rows.append(
                    {
                        "reference_contract": contract["name"],
                        "attribute": attribute,
                        "reference_scope": scope,
                        "n_observations": int(count),
                        "share": float(count / len(full)),
                    }
                )

    summary = pd.DataFrame(summaries)
    scopes = pd.DataFrame(scope_rows)
    units = pd.concat(unit_frames, ignore_index=True)
    summary.to_csv(OUT / "reference_contract_summary.csv", index=False)
    summary.to_csv(SOURCE / "reference_contract_summary.csv", index=False)
    scopes.to_csv(OUT / "reference_scope_usage.csv", index=False)
    scopes.to_csv(SOURCE / "reference_scope_usage.csv", index=False)
    units.to_csv(
        OUT / "reference_contract_recurrence_units.csv.gz",
        index=False,
        compression="gzip",
    )

    primary_row = summary.loc[
        summary["reference_contract"].eq("primary_active_median")
    ].iloc[0]
    minimum_auc = summary["early_late_auc"].min()
    minimum_jaccard = summary["membership_jaccard_vs_primary"].min()
    report = f"""# PNAS robustness 2: annual peer-reference contracts

## Purpose

The primary multidimensional screen compares each city-zone-year with fire-active peers using a leave-one-out median and a prespecified hierarchy. This audit rebuilds the complete classification under alternative peer pools and reference statistics.

## Primary hierarchy usage

Under the reproduced primary contract, {len(primary.load_base()):,} city-zone-years entered the outer panel. The detailed share of observations using each reference tier is saved in `reference_scope_usage.csv`.

## Contract results

{summary_markdown(summary)}

## Interpretation

- The minimum early-later AUC across contracts was {minimum_auc:.3f}.
- The minimum recurrent-membership Jaccard against the primary classification was {minimum_jaccard:.3f}.
- The primary contract reproduced {int(primary_row.recurrent_units)} recurrent units and an early-later AUC of {primary_row.early_late_auc:.3f}.
- The all-peer contract is a boundary analysis because it changes the estimand from persistence among fire-active peer landscapes toward the occurrence of activity relative to all peers.
- The strict contract removes every city-zone lacking complete first-tier references; its result applies to a reduced common-support population rather than the full global sample.
"""
    (OUT / "reference_contract_results.md").write_text(report, encoding="utf-8")
    (SOURCE / "reference_contract_results.md").write_text(
        report, encoding="utf-8"
    )

    if minimum_auc <= 0.75:
        raise RuntimeError("A reference contract produced temporal AUC <= 0.75")
    print(report)


if __name__ == "__main__":
    main()
