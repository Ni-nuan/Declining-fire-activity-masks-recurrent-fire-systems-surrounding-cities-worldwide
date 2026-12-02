"""Five approved single-factor checks using frozen development flags only."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/rebuild_v20260408/04_fig1c_development"
OUT = ROOT / "outputs/rebuild_v20260408/11_result2_threshold_dependence"
SPEC = ROOT / "inputs/checkpoints/result2_support_scope_and_threshold_spec_20261018.md"
KEY = ["city_id", "zone"]
FLAGS = ["extent_flag", "persistence_flag", "activity_flag"]
RULES = [("primary", 2, 10), ("years_relaxed", 2, 8),
         ("years_strict", 2, 12), ("attributes_relaxed", 1, 10),
         ("attributes_strict", 3, 10)]
INPUTS = {
    "development_referenced_panel.csv.gz": "fe8d7a8da2aa2801fe8d12917afde42db2bdb6a8589b085d4140d125af6245c3",
    "development_recurrence_units.csv": "f7ed25d8c84f6708de1989585e530d4b47fa27f2d29fc641d0bec49eb0b48b67",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def validate_panel(panel, expected_units=1048):
    assert not panel.duplicated(KEY + ["year"]).any(), "Duplicate unit-year"
    assert panel[KEY + ["year"] + FLAGS + ["dimension_count", "multi_exceed"]].notna().all().all()
    assert set(panel.year) == set(range(2003, 2023)), "Development years only"
    grouped = panel.groupby(KEY)
    assert len(grouped) == expected_units and grouped.size().eq(20).all()
    for flag in FLAGS + ["multi_exceed"]:
        assert pd.api.types.is_bool_dtype(panel[flag]), f"Non-boolean {flag}"
    counts = panel[FLAGS].astype(int).sum(axis=1)
    assert panel.dimension_count.eq(counts).all(), "Flag/count mismatch"
    assert panel.multi_exceed.eq(counts.ge(2)).all(), "Primary annual mismatch"
    for column in ["city_name", "country", "region"]:
        assert panel[column].notna().all() and grouped[column].nunique().eq(1).all()


def count_years(panel, attributes):
    return panel.assign(hit=panel.dimension_count.ge(attributes)).groupby(KEY).hit.sum().astype(int)


def overlap(selected, baseline):
    intersection = len(selected & baseline)
    union = len(selected | baseline)
    assert union > 0
    return dict(intersection_units=intersection, added_units=len(selected-baseline),
                removed_units=len(baseline-selected), union_units=union,
                jaccard=intersection/union, primary_retained_fraction=intersection/len(baseline))


def protect():
    previous = ROOT / "outputs/rebuild_v20260408/10_result2_spatial_organization/visual_v2"
    qa = json.loads((previous / "figure_qa.json").read_text(encoding="utf-8"))
    files = dict(qa["protected_files"])
    for figure in qa["figures"]:
        for extension, sha in figure["exports"].items():
            assert digest(previous / f"{figure['name']}.{extension}") == sha
    for path in previous.iterdir():
        if path.is_file():
            files[str(path.relative_to(ROOT))] = digest(path)
    for name, sha in files.items():
        assert digest(ROOT / name) == sha, name
    return files


def main():
    assert not OUT.exists(), "Preserve earlier attempt/results; inspect before retry"
    for name, sha in INPUTS.items():
        assert digest(SOURCE/name) == sha, name
    protected = protect()
    OUT.mkdir()
    contract = dict(
        status="USER_APPROVED_PROSPECTIVE_CONTRACT",
        authorization="2026-10-18 user: 可以执行; approved five rules only",
        specification=str(SPEC.relative_to(ROOT)), specification_sha256=digest(SPEC),
        inputs=INPUTS, primary_years=list(range(2003, 2023)), units=1048, cities=524,
        rules=[dict(rule=name, min_attributes=a, min_years=y) for name, a, y in RULES],
        scientific_input="Frozen annual flags; units CSV is an unchanged anchor check only",
        no_reestimation="No references, MFAD, spatial tests, nulls, AUC, raw/holdout reads or selection",
        role="Supplementary tables for author review, not threshold optimization or classifier replacement")
    write_json(OUT/"analysis_contract.json", contract)
    panel = pd.read_csv(SOURCE/"development_referenced_panel.csv.gz",
                        usecols=KEY+["year", "city_name", "country", "region",
                                     "dimension_count", "multi_exceed"]+FLAGS)
    validate_panel(panel)
    assert panel.city_id.nunique() == 524
    metadata = panel.sort_values(KEY+["year"]).groupby(KEY)[["city_name", "country", "region"]].first()
    counts = {a: count_years(panel, a) for a in [1, 2, 3]}
    anchor = pd.read_csv(SOURCE/"development_recurrence_units.csv").set_index(KEY).sort_index()
    assert anchor.index.is_unique and len(anchor) == 1048 and anchor.index.equals(metadata.index)
    np.testing.assert_array_equal(counts[2], anchor.years_multi)
    np.testing.assert_array_equal(counts[2].ge(10), anchor.recurrent_multi)
    primary = set(anchor.index[anchor.recurrent_multi])
    assert len(primary) == 323 and len({key[0] for key in primary}) == 199
    rows, summaries, regional, sets = [], [], [], {}
    for name, attributes, years in RULES:
        table = metadata.copy()
        table["rule"], table["min_attributes"], table["min_years"] = name, attributes, years
        table["qualifying_years"] = counts[attributes]
        table["selected"] = table.qualifying_years.ge(years)
        table["primary_selected"] = table.index.isin(primary)
        table["membership_change"] = np.select(
            [table.selected & table.primary_selected, table.selected & ~table.primary_selected,
             ~table.selected & table.primary_selected], ["retained", "added", "removed"],
            default="not_selected")
        selected = set(table.index[table.selected])
        sets[name] = selected
        cities = {key[0] for key in selected}
        summaries.append(dict(rule=name, min_attributes=attributes, min_years=years,
                              selected_units=len(selected), total_units=1048,
                              unit_fraction=len(selected)/1048, selected_cities=len(cities),
                              total_cities=524, city_fraction=len(cities)/524,
                              **overlap(selected, primary)))
        for region, group in table.reset_index().groupby("region", sort=True):
            chosen = group.loc[group.selected]
            regional.append(dict(rule=name, region=region, selected_units=len(chosen),
                                 total_units=len(group), unit_fraction=len(chosen)/len(group),
                                 selected_cities=chosen.city_id.nunique(), total_cities=group.city_id.nunique(),
                                 city_fraction=chosen.city_id.nunique()/group.city_id.nunique()))
        rows.append(table.reset_index())
    assert sets["years_strict"] <= primary <= sets["years_relaxed"]
    assert sets["attributes_strict"] <= primary <= sets["attributes_relaxed"]
    pd.concat(rows, ignore_index=True).to_csv(OUT/"unit_membership.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT/"rule_summary.csv", index=False)
    pd.DataFrame(regional).to_csv(OUT/"regional_summary.csv", index=False)
    for name, sha in protected.items():
        assert digest(ROOT/name) == sha, name
    write_json(OUT/"provenance.json", dict(
        status="COMPUTATION_COMPLETE_AWAITING_INDEPENDENT_VERIFICATION_AND_AUTHOR_REVIEW",
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        script_sha256=digest(Path(__file__)), contract_sha256=digest(OUT/"analysis_contract.json"),
        inputs=INPUTS, panel_rows=len(panel), unique_units=1048, cities=524,
        outputs={name: digest(OUT/name) for name in
                 ["unit_membership.csv", "rule_summary.csv", "regional_summary.csv"]},
        protected_files=protected, protected_files_unchanged=len(protected),
        raw_or_holdout_reads=[], new_figures=[], frozen_classifier_modified=False))
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"Protected files unchanged: {len(protected)}")


if __name__ == "__main__":
    main()
