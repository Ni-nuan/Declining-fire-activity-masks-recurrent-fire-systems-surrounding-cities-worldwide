"""Standard 90x75 mm components using unchanged temporal drawing logic."""

import argparse
import json
from pathlib import Path

from matplotlib.lines import Line2D
import pandas as pd
from PIL import Image

import draw_result2_temporal_v3 as core
from audit_fig1a_readiness import digest


OUT = core.SOURCE / "visual_v5"
original_layout, original_plot, original_save = core.layout, core.plot, core.common.save


def standard_layout(title, subtitle):
    if title.startswith("Three fire"):
        title = "Three fire measures"
        subtitle = "Each measure: 2003 cohort mean density = 100"
    else:
        title = "Activity above the reference"
        subtitle = "Annual: solid/filled; fixed early: dashed/hollow"
    fig, ax = original_layout(title, subtitle)
    fig.set_size_inches(90/25.4, 75/25.4)
    fig.subplots_adjust(left=.17, right=.97)
    fig.texts[2].set_text("2003–2012 groups: recurrent 340; other 708")
    return fig, ax


def standard_plot(ax, rows, values, color, marker, fixed, phase, label):
    label = label.replace("Event area", "Area").replace("early recurrent", "recurrent")
    label = label.replace("Early recurrent", "Recurrent")
    return original_plot(ax, rows, values, color, marker, fixed, phase, label)


def standard_save(fig, axes, legend, name, export):
    if "physical" in name:
        legend.remove()
        metrics = [Line2D([], [], color=color, marker=marker, markersize=3,
                          linewidth=1.25, label="Area" if metric == "extent" else label)
                   for metric, label, color, marker in core.METRICS]
        legend = fig.legend(handles=metrics, loc="lower center", bbox_to_anchor=(.54, .075),
                            ncol=3, fontsize=6.1, columnspacing=1.1, handlelength=2.2)
        groups = [Line2D([], [], color="#46515B", linewidth=1.25, label="Early recurrent"),
                  Line2D([], [], color="#46515B", linewidth=1.25,
                         linestyle=(0, (5, 2.5)), label="Other")]
        fig.legend(handles=groups, loc="lower center", bbox_to_anchor=(.54, .02),
                   ncol=2, fontsize=6.1, columnspacing=1.5, handlelength=2.8)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = [item.get_window_extent(renderer) for item in fig.legends]
    if any(a.overlaps(b) for i, a in enumerate(bounds) for b in bounds[i+1:]):
        raise ValueError("Legend rows overlap")
    if any(box.overlaps(ax.get_window_extent(renderer)) for box in bounds for ax in axes):
        raise ValueError("Legend overlaps data")
    name = name.replace("_v3_", "_v5_")
    row = original_save(fig, axes, legend, name, export)
    row["size_mm"] = [90, 75]
    with Image.open(OUT / (name + ".png")) as img:
        if img.size != (2125, 1771):
            raise ValueError(f"Unexpected raster size: {img.size}")
        row["raster_pixels"] = list(img.size)
    row["all_legend_rows_nonoverlap"] = True
    return row


def main(export=False):
    if (OUT / "figure_freeze_manifest.json").exists():
        raise ValueError("Standard components frozen; explicit authorization required")
    protected = {}
    for version in ("visual_v3", "visual_v4"):
        protected.update({path: digest(path) for path in (core.SOURCE / version).iterdir() if path.is_file()})
    for path in (Path(core.__file__), Path(core.common.__file__), Path(__file__).with_name("draw_result2_temporal_v4.py")):
        protected[path] = digest(path)
    core.OUT, core.layout, core.plot, core.common.save = OUT, standard_layout, standard_plot, standard_save
    core.main(export)
    for name in ("plot_source_values.csv", "index_baselines.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(OUT / name), pd.read_csv(core.SOURCE / "visual_v3" / name), check_exact=True)
    if not all(digest(path) == expected for path, expected in protected.items()):
        raise ValueError("Previous version changed")
    qa_path = OUT / "figure_qa.json"
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    qa["rendering_core_sha256"], qa["script_sha256"] = qa["script_sha256"], digest(Path(__file__))
    qa["points_identical_to_v3"] = 200
    qa["baselines_identical_to_v3"] = 3
    qa["additional_protected_sha256"] = {str(path): expected for path, expected in protected.items()}
    qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    main(parser.parse_args().export)
