"""Approved descriptive composition from frozen C unit tables; no classifier rerun."""

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/rebuild_v20260408/04_fig1c_development"
OUT = ROOT / "outputs/rebuild_v20260408/12_result3_landscape_composition"
PATHWAYS = ["Cropland-managed", "Open vegetation", "Forest", "Other"]
INPUTS = {
    "development_recurrence_units.csv": "f7ed25d8c84f6708de1989585e530d4b47fa27f2d29fc641d0bec49eb0b48b67",
    "development_dominant_fire_pathway.csv": "058e924b5dfba124fb649194bd6cb344437c85187f496bb2c329a0eb4a9aea22",
    "summary.json": "a6bb7000d985d438c4a7e030a41695d2844ff0fad7bd3e328cdd8e45395c6a82",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def boolean(value):
    assert value in ["True", "False"], f"Unexpected boolean {value!r}"
    return value == "True"


def keyed(records):
    result = {}
    for row in records:
        key = (int(row["city_id"]), row["zone"])
        assert key not in result, f"Duplicate unit {key}"
        result[key] = row
    return result


def assemble(units, dominant):
    left, right = keyed(units), keyed(dominant)
    assert left.keys() == right.keys(), "Incomplete or extra dominant-class joins"
    records = []
    for key, unit in sorted(left.items()):
        label = right[key]
        pathway = unit["pathway"]
        assert pathway in PATHWAYS and pathway == label["dominant_fire_pathway"], "Pathway mismatch"
        recurrent = boolean(unit["recurrent_multi"])
        no_events = boolean(label["no_development_events"])
        mfad = float(unit["cumulative_mfad"])
        years = int(unit["years_multi"])
        assert math.isfinite(mfad) and mfad >= 0
        assert 0 <= years <= 20 and recurrent == (years >= 10), "Frozen flag inconsistent with frozen years"
        if no_events:
            assert pathway == "Other" and not recurrent and mfad == 0 and years == 0
        else:
            share = float(label["dominant_extent_share"])
            assert math.isfinite(share) and 0 < share <= 1
        records.append(dict(city_id=key[0], zone=key[1], pathway=pathway,
                            recurrent_multi=recurrent, cumulative_mfad=mfad,
                            no_development_events=no_events,
                            dominant_extent_share=label["dominant_extent_share"]))
    return records


def summarize(records):
    recurrent_total = sum(r["recurrent_multi"] for r in records)
    mfad_total = math.fsum(r["cumulative_mfad"] for r in records if r["recurrent_multi"])
    ratio = lambda numerator, denominator: numerator / denominator if denominator else None
    result = []
    for pathway in PATHWAYS:
        group = [r for r in records if r["pathway"] == pathway]
        recurrent = [r for r in group if r["recurrent_multi"]]
        no_events = sum(r["no_development_events"] for r in group)
        mfad = math.fsum(r["cumulative_mfad"] for r in recurrent)
        result.append(dict(pathway=pathway, all_units=len(group),
            no_development_event_units=no_events, event_observed_units=len(group)-no_events,
            recurrent_units=len(recurrent), recurrent_fraction_within_pathway=ratio(len(recurrent), len(group)),
            share_of_all_recurrent_units=ratio(len(recurrent), recurrent_total),
            recurrent_cumulative_mfad=mfad, share_of_recurrent_mfad=ratio(mfad, mfad_total)))
    return result


def protected_files():
    archive = ROOT / "outputs/manuscript_assets"
    baseline = json.loads((archive / "archive_manifest.json").read_text(encoding="utf-8"))
    paths = {str((archive / r["path"]).relative_to(ROOT)): r["sha256"] for r in baseline["archive_files"]}
    for filename in ["fig2_caption_frozen.md", "fig2_caption_freeze.json"]:
        path = archive / "result2" / filename
        paths[str(path.relative_to(ROOT))] = digest(path)
    r1 = json.loads((ROOT / "docs/review_audit_20261016/result1_freeze_manifest_20261017.json").read_text(encoding="utf-8"))
    paths.update(r1["files"])
    wui = ROOT / "outputs/rebuild_v20260408/06_recurrent_ignition_wui"
    freeze = json.loads((wui / "figure_freeze_manifest.json").read_text(encoding="utf-8"))
    paths.update({str((wui / name).relative_to(ROOT)): value for name, value in freeze["frozen_figure_exports"].items()})
    for name, value in paths.items():
        assert digest(ROOT / name) == value, name
    return paths


def main():
    assert not OUT.exists(), "Preserve existing attempts; inspect before retry"
    for name, value in INPUTS.items():
        assert digest(SOURCE / name) == value, name
    protected = protected_files()
    OUT.mkdir()
    contract = dict(status="PROSPECTIVE_CONTRACT_AUTHORIZED_FIRST_ITEM",
        authorization="2026-10-18 user: 现在可以逐项推进; first composition item only",
        period=[2003, 2022], input_sha256=INPUTS, categories=PATHWAYS,
        population="All frozen C 1048 city-zone units; fixed 323 recurrent units; no exclusions",
        classification="Reuse existing unit-dominant GFA fire pathway; Other retains no-event units",
        metrics=dict(recurrent_fraction_within_pathway="recurrent count / all count in that pathway",
            share_of_all_recurrent_units="pathway recurrent count / 323",
            share_of_recurrent_mfad="MFAD summed over pathway recurrent units / all recurrent-unit MFAD"),
        zero_denominator="undefined/null, not zero", uncertainty="Descriptive fixed-cohort summaries; no inference",
        not_permitted=["reclassification", "raw/holdout event reads", "scientific model fitting", "figure generation", "formal prose edit"],
        stop="Review source summaries before figure design or next experiment")
    write_json(OUT / "analysis_contract.json", contract)
    units = assemble(read_csv(SOURCE / "development_recurrence_units.csv"),
                     read_csv(SOURCE / "development_dominant_fire_pathway.csv"))
    anchor = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
    table = summarize(units)
    recurrent = [r for r in units if r["recurrent_multi"]]
    assert len(units) == anchor["total_units"] == 1048
    assert len(recurrent) == anchor["recurrent_units"] == 323
    assert len({r["city_id"] for r in units}) == anchor["total_cities"] == 524
    assert len({r["city_id"] for r in recurrent}) == anchor["recurrent_cities"] == 199
    assert sum(r["no_development_events"] for r in units) == anchor["no_development_event_units"] == 59
    assert math.isclose(math.fsum(r["recurrent_cumulative_mfad"] for r in table), anchor["recurrent_mfad"], rel_tol=0, abs_tol=1e-8)
    assert math.isclose(math.fsum(r["share_of_recurrent_mfad"] for r in table), 1, abs_tol=1e-12)
    write_csv(OUT / "pathway_summary.csv", table)
    write_csv(OUT / "unit_composition.csv", units)
    write_csv(OUT / "no_event_units.csv", [r for r in units if r["no_development_events"]])
    no_event_summary = [dict(pathway=r["pathway"], no_event_units=r["no_development_event_units"],
                             retained_in_primary_denominator=True) for r in table]
    write_json(OUT / "cohort_checks.json", dict(status="PASS_FOR_INDEPENDENT_VERIFICATION",
        total_units=len(units), recurrent_units=len(recurrent), recurrent_cities=199,
        recurrent_mfad=math.fsum(r["recurrent_cumulative_mfad"] for r in table), no_event_by_pathway=no_event_summary))
    for name, value in protected.items():
        assert digest(ROOT / name) == value, name
    for name, value in INPUTS.items():
        assert digest(SOURCE / name) == value, name
    write_json(OUT / "provenance.json", dict(script_sha256=digest(Path(__file__)),
        input_sha256=INPUTS, protected_files=protected, protected_files_unchanged=len(protected),
        outputs={p.name: digest(p) for p in OUT.iterdir() if p.is_file()},
        raw_or_holdout_event_reads=[], legacy_main_executed=False, classification_changed=False))
    print(json.dumps(table, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
