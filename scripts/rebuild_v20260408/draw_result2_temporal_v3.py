"""Approved single-axis display trial; no scientific recomputation."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_fig1a_readiness import digest
import draw_result2_temporal_v2 as common


SOURCE = common.SOURCE
OUT = SOURCE / "visual_v3"
METRICS = [("extent", "Event area", "#347DA2", "o"),
           ("persistence", "Duration", "#C56A4C", "s"),
           ("activity", "Activity", "#3E9278", "^")]
GROUPS = [("Early recurrent", 340), ("Other", 708)]
REFERENCES = [
    ("Early recurrent", "Annual peers", "#2774A2", "o", 0),
    ("Early recurrent", "Fixed early", "#9963A5", "^", 1),
    ("Other", "Annual peers", "#CB703E", "s", 0),
    ("Other", "Fixed early", "#3A8A73", "D", 1)]


def layout(title, subtitle):
    fig, ax = plt.subplots(figsize=(183/25.4, 75/25.4))
    fig.subplots_adjust(left=.09, right=.98, top=.74, bottom=.31)
    fig.text(.035, .94, title, fontsize=8.5)
    fig.text(.035, .87, subtitle, fontsize=6.7, color="#65717A")
    fig.text(.035, .81, "Early recurrent n=340; other n=708; groups defined in 2003–2012", fontsize=6.3, color="#65717A")
    ax.set_xlim(2002.5, 2022.5)
    ax.set_xticks([2003, 2008, 2013, 2018, 2022])
    ax.axvline(2012.5, color="#AEB6BD", linestyle=":", linewidth=.8, zorder=0)
    ax.tick_params(length=2.5, width=.6)
    fig.supxlabel("Fire-season year", fontsize=6.7, y=.185)
    return fig, ax


def plot(ax, rows, values, color, marker, fixed, phase, label):
    if rows.year.tolist() != list(range(2003, 2023)):
        raise ValueError("Unexpected year coordinates")
    line, = ax.plot(rows.year, values, color=color, marker=marker, markersize=3,
                    markevery=(phase, 3 if " / " in label else 2),
                    markerfacecolor="white" if fixed else color, markeredgewidth=.85,
                    linestyle=(0, (5, 2.5)) if fixed else "-", linewidth=1.25, label=label)
    np.testing.assert_array_equal(line.get_xdata(), rows.year.to_numpy())
    np.testing.assert_array_equal(line.get_ydata(), values)
    return line


def main(export=False):
    if (OUT / "figure_freeze_manifest.json").exists():
        raise ValueError("v3 visuals frozen; explicit authorization required")
    contract = json.loads((OUT / "figure_contract.json").read_text(encoding="utf-8"))
    for name, expected in contract["sources"].items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"Source changed: {name}")
    protected = common.protected_files()
    prior = SOURCE / "visual_v2"
    v2qa = json.loads((prior / "figure_qa.json").read_text())
    for figure in v2qa["figures"]:
        protected.update({prior / (figure["name"] + "." + extension): expected
                          for extension, expected in figure["exports"].items()})
    for name in ("figure_contract.json", "figure_qa.json", "plot_source_values.csv", "verification.json", "review_note.md"):
        protected[prior / name] = digest(prior / name)
    if not all(digest(path) == expected for path, expected in protected.items()):
        raise ValueError("Existing visual versions changed")
    physical = pd.read_csv(SOURCE / "physical_density_trajectories.csv")
    reference = pd.read_csv(SOURCE / "exceedance_trajectories.csv")
    if len(physical) != 120 or len(reference) != 80:
        raise ValueError("Expected all existing summary rows")
    common.set_style()
    common.OUT = OUT
    records, baselines, checks = [], [], []
    fig, ax = layout("Three fire measures on one scale", "For each measure: full-cohort mean density in 2003 = 100")
    ax.axhline(100, color="#C3C9CD", linestyle=":", linewidth=.7, zorder=0)
    handles = []
    for phase, (metric, name, color, marker) in enumerate(METRICS):
        year0 = physical.loc[physical.metric.eq(metric) & physical.year.eq(2003)]
        if len(year0) != 2 or year0.n_units.sum() != 1048:
            raise ValueError("Incomplete cohort baseline")
        baseline = float(np.average(year0.mean_density, weights=year0.n_units))
        if baseline <= 0:
            raise ValueError("Nonpositive plotting baseline")
        baseline_index_mean = np.average(100*year0.mean_density/baseline, weights=year0.n_units)
        np.testing.assert_allclose(baseline_index_mean, 100, rtol=1e-14)
        baselines.append({"metric": metric, "baseline_year": 2003, "cohort_units": 1048,
                          "cohort_mean_density": baseline})
        for group, n in GROUPS:
            rows = physical.loc[physical.metric.eq(metric) & physical.group.eq(group)].sort_values("year")
            if not rows.n_units.eq(n).all():
                raise ValueError("Group size changed")
            values = 100*rows.mean_density.to_numpy()/baseline
            np.testing.assert_allclose(values*baseline/100, rows.mean_density, rtol=1e-14)
            other = group == "Other"
            label = name + " / " + ("other" if other else "early recurrent")
            handles.append(plot(ax, rows, values, color, marker, other, phase, label))
            records.extend({"panel": "indexed_physical", "metric": metric, "group": group,
                            "reference": "Not applicable", "year": int(year), "n_units": n,
                            "original_value": float(raw), "plot_value": float(value), "baseline": baseline}
                           for year, raw, value in zip(rows.year, rows.mean_density, values))
    upper = 100*np.ceil(max(row["plot_value"] for row in records)*1.1/100)
    ax.set_ylim(0, upper)
    ax.set_yticks(np.arange(0, upper+1, 100))
    ax.set_ylabel("Relative density index", labelpad=5)
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .025),
                        ncol=3, fontsize=6.1, columnspacing=1.3, handlelength=2.8)
    checks.append(common.save(fig, [ax], legend, "R2_physical_single_axis_v3_DRAFT", export))
    fig, ax = layout("Activity above annual and fixed references", "Annual references: solid / filled; fixed early references: dashed / hollow")
    handles = []
    for group, method, color, marker, phase in REFERENCES:
        n = dict(GROUPS)[group]
        rows = reference.loc[reference.group.eq(group) & reference.reference.eq(method)].sort_values("year")
        if not rows.n_units.eq(n).all():
            raise ValueError("Reference group size changed")
        fixed = method == "Fixed early"
        label = group + ": " + ("fixed" if fixed else "annual")
        handles.append(plot(ax, rows, rows.exceedance_percent.to_numpy(), color, marker, fixed, phase, label))
        records.extend({"panel": "reference", "metric": "two_of_three", "group": group,
                        "reference": method, "year": int(year), "n_units": n,
                        "original_value": float(value), "plot_value": float(value), "baseline": None}
                       for year, value in zip(rows.year, rows.exceedance_percent))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Units above reference (%)", labelpad=5)
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .025),
                        ncol=2, fontsize=6.2, columnspacing=2, handlelength=2.8)
    checks.append(common.save(fig, [ax], legend, "R2_reference_single_axis_v3_DRAFT", export))
    if len(records) != 200:
        raise ValueError("Incomplete plot points")
    pd.DataFrame(records).to_csv(OUT / "plot_source_values.csv", index=False)
    pd.DataFrame(baselines).to_csv(OUT / "index_baselines.csv", index=False)
    if not all(digest(path) == expected for path, expected in protected.items()):
        raise ValueError("Protected artifacts changed during visual revision")
    qa = {"phase": "exported" if export else "preview", "status": "TRIAL_FOR_USER_REVIEW_NOT_FROZEN",
          "script_sha256": digest(Path(__file__)), "reused_helper_sha256": digest(Path(common.__file__)),
          "contract_sha256": digest(OUT / "figure_contract.json"), "source_sha256": contract["sources"],
          "plotted_points_checked": 200, "common_baseline_checks": 3, "inverse_index_checks": 120,
          "no_offsets_or_smoothing": True, "protected_artifacts_unchanged": len(protected),
          "figures": checks, "new_research_runs": 0, "raw_or_holdout_reads": [], "user_approval": "pending"}
    (OUT / "figure_qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": qa["phase"], "baseline_densities": baselines,
                      "points": len(records), "protected_files": len(protected), "approval": "pending"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    main(parser.parse_args().export)
