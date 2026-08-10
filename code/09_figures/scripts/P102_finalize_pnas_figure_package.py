from __future__ import annotations

import base64
import copy
import csv
import io
import math
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "outputs" / "pnas_submission_package"
FIGURES = PACKAGE / "03_figures"
PANELS = FIGURES / "independent_panels"
SOURCE_COMPOSITES = FIGURES / "source_composites_pre_layout"
QA = PACKAGE / "05_quality_checks"
MANIFEST = PANELS / "independent_panel_manifest.csv"
REPORT = QA / "figure_layout_and_panel_export_qa_final.md"
SHARP_RENDERER = Path(__file__).with_name("P102_render_svg_with_sharp.js")
NODE = os.environ.get("NODE_BINARY") or shutil.which("node") or "node"
NODE_MODULES = os.environ.get("NODE_PATH")

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


@dataclass(frozen=True)
class FigureSpec:
    figure_id: str
    group: str
    stem: str
    rows: int
    cols: int
    descriptions: tuple[str, ...]
    extra_axis_overrides: tuple[tuple[int, int], ...] = ()

    @property
    def panel_count(self) -> int:
        return len(self.descriptions)


SPECS = (
    FigureSpec(
        "Fig1",
        "main",
        "Fig1_multidimensional_scope_discovery_v1",
        2,
        2,
        (
            "annual_fire_attributes",
            "formal_wui_concordance",
            "recurrent_city_map",
            "city_control_contrasts",
        ),
    ),
    FigureSpec(
        "Fig2",
        "main",
        "Fig2_multidimensional_recurrence_validation_v1",
        2,
        2,
        (
            "matched_recurrence_null",
            "temporal_portability",
            "spatial_clustering_sensitivity",
            "population_threshold_sensitivity",
        ),
        ((5, 3),),
    ),
    FigureSpec(
        "Fig3",
        "main",
        "Fig3_multidimensional_external_validation_v1",
        2,
        2,
        (
            "viirs_annual_validation",
            "viirs_detection_contracts",
            "gfed_annual_carbon_share",
            "gfed_allocation_sensitivity",
        ),
    ),
    FigureSpec(
        "Fig4",
        "main",
        "Fig4_multidimensional_pathway_context_v1",
        2,
        2,
        (
            "pathway_contributions",
            "fire_weather_pathway_slopes",
            "spatial_mobility",
            "wui_fua_context",
        ),
    ),
    FigureSpec(
        "Fig5",
        "main",
        "Fig5_event_day_source_receptor_boundary_v1",
        2,
        2,
        (
            "mechanism_sample_map",
            "event_time_pm25_change",
            "date_falsification",
            "supported_signal_placebo",
        ),
    ),
    FigureSpec(
        "FigS1",
        "si",
        "FigS1_multidimensional_metric_robustness_v1",
        1,
        2,
        ("representation_sensitivity", "component_ablation"),
    ),
    FigureSpec(
        "FigS2",
        "si",
        "FigS2_leave_region_out_validation_v1",
        1,
        2,
        ("temporal_leave_region_out", "external_leave_region_out"),
    ),
    FigureSpec(
        "FigS3",
        "si",
        "FigS3_fwi_annual_robustness_v1",
        2,
        2,
        (
            "fwi_metric_sensitivity",
            "fwi_pathway_interactions",
            "fwi_coverage_sensitivity",
            "fwi_inference_sensitivity",
        ),
    ),
    FigureSpec(
        "FigS4",
        "si",
        "FigS4_spatial_mobility_robustness_v1",
        1,
        2,
        ("grid_scale_sensitivity", "fixed_cell_repetition_null"),
    ),
    FigureSpec(
        "FigS5",
        "si",
        "FigS5_dual_wui_fua_context_sensitivity_v2",
        1,
        3,
        ("nature_wui_context", "dual_wui_sensitivity", "fua_sensitivity"),
    ),
    FigureSpec(
        "FigS6",
        "si",
        "FigS6_policy_case_support_diagnostics_v1",
        1,
        2,
        ("synthetic_control_prefit", "outcome_support_direction"),
    ),
    FigureSpec(
        "FigS7",
        "si",
        "FigS7_gpp_selection_resolution_audit_v1",
        1,
        2,
        ("gpp_sample_retention", "gpp_contract_sensitivity"),
    ),
    FigureSpec(
        "FigS8",
        "si",
        "FigS8_governance_policy_context_v1",
        2,
        2,
        (
            "administrative_span_map",
            "adm2_coverage_curves",
            "cross_boundary_extent",
            "policy_outcome_support",
        ),
    ),
    FigureSpec(
        "FigS9",
        "si",
        "FigS9_distance_gradient_negative_controls_v2",
        2,
        2,
        (
            "cropland_distance_contrasts",
            "open_vegetation_distance_contrasts",
            "global_distance_control_ratios",
            "matched_noncity_controls",
        ),
    ),
    FigureSpec(
        "FigS10",
        "si",
        "FigS10_threshold_independent_persistence_v2",
        2,
        2,
        (
            "continuous_score_separation",
            "continuous_score_transfer",
            "later_outcome_prediction",
            "top_quartile_outcomes",
        ),
    ),
    FigureSpec(
        "FigS11",
        "si",
        "FigS11_viirs_active_day_intensity_validation_v2",
        2,
        2,
        (
            "viirs_dimensions",
            "annual_active_fire_days",
            "zone_stability",
            "intensity_threshold_sensitivity",
        ),
    ),
    FigureSpec(
        "FigS12",
        "si",
        "FigS12_crop_calendar_fire_weather_pathways_v2",
        2,
        2,
        (
            "harvest_window_enrichment",
            "recurrent_system_contrasts",
            "calendar_window_sensitivity",
            "pathway_fwi_slopes",
        ),
    ),
    FigureSpec(
        "FigS13",
        "si",
        "FigS13_event_day_source_receptor_diagnostics_v3",
        2,
        2,
        (
            "lag_adjusted_model",
            "positive_day_contrast",
            "date_null_limits",
            "leave_city_out_influence",
        ),
    ),
    FigureSpec(
        "FigS14",
        "si",
        "FigS14_policy_case_admission_audit_v2",
        2,
        2,
        (
            "northeast_china_trajectory",
            "north_india_trajectory",
            "quasi_experiment_admission",
            "implementation_evidence",
        ),
    ),
)


COLOR_REPLACEMENTS = {
    "#de8d5d": "#D98972",
    "#d98c78": "#D98972",
    "#e0856d": "#D98972",
    "#5f9483": "#75A596",
    "#78a99b": "#75A596",
    "#69a58f": "#75A596",
    "#7893b3": "#78A4C2",
    "#79a7c5": "#78A4C2",
    "#4f81a7": "#5D8EAF",
    "#d7b467": "#D4B267",
    "#d6b36c": "#D4B267",
    "#e0a43a": "#D4B267",
    "#b7b7b7": "#C6CDD2",
    "#c9cfd5": "#C6CDD2",
    "#c8d0d3": "#C6CDD2",
    "#777777": "#76818A",
    "#7c8791": "#76818A",
}


def svg_path(spec: FigureSpec) -> Path:
    return FIGURES / spec.group / "svg" / f"{spec.stem}.svg"


def editable_source_path(spec: FigureSpec) -> Path:
    archived = (
        SOURCE_COMPOSITES / spec.group / f"{spec.stem}.svg"
    )
    if not archived.exists():
        current = svg_path(spec)
        if not current.exists():
            return current
        archived.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(current, archived)
    return archived


def parse_viewbox(root: ET.Element) -> tuple[float, float, float, float]:
    values = [float(value) for value in root.attrib["viewBox"].split()]
    if len(values) != 4:
        raise ValueError(f"Invalid SVG viewBox: {root.attrib.get('viewBox')}")
    return values[0], values[1], values[2], values[3]


def path_bbox(group: ET.Element) -> tuple[float, float, float, float] | None:
    for child in group:
        if not child.attrib.get("id", "").startswith("patch_"):
            continue
        for path in child.iter():
            definition = path.attrib.get("d")
            if not definition:
                continue
            numbers = [
                float(value)
                for value in re.findall(
                    r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", definition
                )
            ]
            if len(numbers) < 4:
                continue
            xs = numbers[0::2]
            ys = numbers[1::2]
            return min(xs), min(ys), max(xs), max(ys)
    return None


def figure_group(root: ET.Element) -> ET.Element:
    for child in root:
        if child.attrib.get("id") == "figure_1":
            return child
    raise ValueError("SVG does not contain figure_1")


def add_full_axes_frame(group: ET.Element) -> None:
    bbox = path_bbox(group)
    if not bbox:
        return
    left, top, right, bottom = bbox
    frame = ET.Element(
        f"{{{SVG_NS}}}rect",
        {
            "x": f"{left:.6f}",
            "y": f"{top:.6f}",
            "width": f"{right-left:.6f}",
            "height": f"{bottom-top:.6f}",
            "fill": "none",
            "stroke": "#34434D",
            "stroke-width": "0.6",
            "vector-effect": "non-scaling-stroke",
        },
    )
    group.append(frame)


def decode_path_text(group: ET.Element) -> tuple[str, float, str] | None:
    transform_group = next(
        (
            element
            for element in group.iter()
            if "translate(" in element.attrib.get("transform", "")
            and "scale(" in element.attrib.get("transform", "")
        ),
        None,
    )
    if transform_group is None:
        return None
    match = re.search(
        r"translate\(\s*(-?[\d.]+)[ ,]+(-?[\d.]+)\s*\)"
        r"\s*scale\(\s*(-?[\d.]+)(?:[ ,]+(-?[\d.]+))?\s*\)",
        transform_group.attrib["transform"],
    )
    if not match:
        return None
    characters: list[str] = []
    bold = False
    for element in transform_group.iter():
        reference = element.attrib.get(f"{{{XLINK_NS}}}href", "")
        glyph = re.search(r"-([0-9A-Fa-f]{2,6})$", reference)
        if not glyph:
            continue
        characters.append(chr(int(glyph.group(1), 16)))
        bold = bold or "Bold" in reference
    if not characters:
        return None
    scale = abs(float(match.group(4) or match.group(3)))
    weight = "700" if bold else "400"
    return "".join(characters), scale * 100, weight


def text_position(group: ET.Element) -> tuple[float, float] | None:
    text_element = next(group.iter(f"{{{SVG_NS}}}text"), None)
    if (
        text_element is not None
        and text_element.attrib.get("x")
        and text_element.attrib.get("y")
    ):
        return float(text_element.attrib["x"]), float(text_element.attrib["y"])
    transform_group = next(
        (
            element
            for element in group.iter()
            if "translate(" in element.attrib.get("transform", "")
        ),
        None,
    )
    if transform_group is None:
        return None
    match = re.search(
        r"translate\(\s*(-?[\d.]+)[ ,]+(-?[\d.]+)\s*\)",
        transform_group.attrib["transform"],
    )
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def text_content(group: ET.Element) -> str:
    text_element = next(group.iter(f"{{{SVG_NS}}}text"), None)
    if text_element is not None:
        return "".join(text_element.itertext()).strip()
    decoded = decode_path_text(group)
    return decoded[0].strip() if decoded else ""


def editable_header_text(
    axis: ET.Element,
    group: ET.Element,
    content: str,
    x: float,
    y: float,
    anchor: str,
    default_size: float,
    default_weight: str,
    max_width: float | None = None,
) -> None:
    def fitted_size(size: float) -> float:
        if max_width is None:
            return size
        text_units = sum(
            0.30
            if character in " il.,:;|'!"
            else 0.75
            if character in "MW@#"
            else 0.52
            for character in content
        )
        estimated_width = max(text_units * size, 1.0)
        return min(size, max(4.6, size * max_width / estimated_width))

    text_element = next(group.iter(f"{{{SVG_NS}}}text"), None)
    if text_element is not None:
        text_element.text = content
        text_element.set("x", f"{x:.6f}")
        text_element.set("y", f"{y:.6f}")
        text_element.attrib.pop("transform", None)
        style = text_element.attrib.get("style", "")
        size_match = re.search(r"font-size:\s*([\d.]+)px", style)
        size = fitted_size(
            float(size_match.group(1)) if size_match else default_size
        )
        if size_match:
            style = re.sub(
                r"font-size:\s*[\d.]+px",
                f"font-size: {size:.3f}px",
                style,
            )
        else:
            style = f"{style.rstrip('; ')}; font-size: {size:.3f}px"
        style = re.sub(r"text-anchor:\s*[^;]+;?", "", style)
        text_element.set(
            "style",
            f"{style.rstrip('; ')}; text-anchor: {anchor}",
        )
        return

    decoded = decode_path_text(group)
    size = fitted_size(decoded[1] if decoded else default_size)
    weight = decoded[2] if decoded else default_weight
    replacement = ET.Element(
        f"{{{SVG_NS}}}text",
        {
            "id": group.attrib.get("id", ""),
            "x": f"{x:.6f}",
            "y": f"{y:.6f}",
            "style": (
                f"font-weight: {weight}; font-size: {size:.3f}px; "
                "font-family: 'Arial', sans-serif; "
                f"text-anchor: {anchor}; fill: #34434D"
            ),
        },
    )
    replacement.text = content
    children = list(axis)
    axis.insert(children.index(group), replacement)
    axis.remove(group)


def align_panel_header(
    axis: ET.Element,
    panel_letter: str,
) -> None:
    bbox = path_bbox(axis)
    if not bbox:
        return
    left, top, right, bottom = bbox
    width = right - left
    height = bottom - top
    candidates = []
    for child in list(axis):
        if not child.attrib.get("id", "").startswith("text_"):
            continue
        position = text_position(child)
        content = text_content(child)
        if position and content:
            candidates.append((child, content, position[0], position[1]))

    letter = next(
        (
            item
            for item in candidates
            if item[1].strip().upper() == panel_letter
            and len(item[1].strip()) == 1
        ),
        None,
    )
    title_candidates = [
        item
        for item in candidates
        if item is not letter
        and item[3] <= top + 0.03 * height
        and item[2] >= left - 0.03 * width
    ]
    if not letter or not title_candidates:
        return
    title = min(
        title_candidates,
        key=lambda item: abs(item[3] - top),
    )
    title_y = title[3]
    editable_header_text(
        axis,
        title[0],
        title[1],
        (left + right) / 2,
        title_y,
        "middle",
        7.8,
        "700",
        max_width=0.88 * width,
    )
    editable_header_text(
        axis,
        letter[0],
        panel_letter,
        left - 0.10 * width,
        title_y,
        "start",
        8.5,
        "700",
    )


def locate_axes(
    root: ET.Element, spec: FigureSpec
) -> tuple[list[tuple[float, float, float, float]], dict[int, int]]:
    root_x, root_y, root_w, root_h = parse_viewbox(root)
    axes: dict[int, tuple[float, float, float, float]] = {}
    for child in figure_group(root):
        match = re.fullmatch(r"axes_(\d+)", child.attrib.get("id", ""))
        if match:
            bbox = path_bbox(child)
            if bbox:
                axes[int(match.group(1))] = bbox
    if len(axes) < spec.panel_count:
        raise ValueError(
            f"{spec.figure_id}: found {len(axes)} axes, expected {spec.panel_count}"
        )

    primary_ids = sorted(axes)[: spec.panel_count]
    primary = [axes[index] for index in primary_ids]
    column_bounds = [root_x]
    for column in range(spec.cols - 1):
        left_axes = [
            primary[row * spec.cols + column] for row in range(spec.rows)
        ]
        right_axes = [
            primary[row * spec.cols + column + 1] for row in range(spec.rows)
        ]
        column_bounds.append(
            (
                max(item[2] for item in left_axes)
                + min(item[0] for item in right_axes)
            )
            / 2
        )
    column_bounds.append(root_x + root_w)

    row_bounds = [root_y]
    for row in range(spec.rows - 1):
        upper = [
            primary[row * spec.cols + column] for column in range(spec.cols)
        ]
        lower = [
            primary[(row + 1) * spec.cols + column]
            for column in range(spec.cols)
        ]
        row_bounds.append(
            (
                max(item[3] for item in upper)
                + min(item[1] for item in lower)
            )
            / 2
        )
    row_bounds.append(root_y + root_h)

    rectangles = [
        (
            column_bounds[column],
            row_bounds[row],
            column_bounds[column + 1],
            row_bounds[row + 1],
        )
        for row in range(spec.rows)
        for column in range(spec.cols)
    ]
    assignment = {
        axis_id: panel_index
        for panel_index, axis_id in enumerate(primary_ids)
    }
    for axis_id, bbox in axes.items():
        if axis_id in assignment:
            continue
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        distances = []
        for rectangle in rectangles:
            panel_x = (rectangle[0] + rectangle[2]) / 2
            panel_y = (rectangle[1] + rectangle[3]) / 2
            distances.append((center_x - panel_x) ** 2 + (center_y - panel_y) ** 2)
        assignment[axis_id] = min(
            range(len(distances)), key=distances.__getitem__
        )
    assignment.update(dict(spec.extra_axis_overrides))
    return rectangles, assignment


def normalize_svg_text(svg: str) -> str:
    svg = re.sub(
        r"(DejaVu Sans|Liberation Sans|Nimbus Sans|Arial Unicode MS)",
        "Arial",
        svg,
        flags=re.IGNORECASE,
    )
    for source, target in COLOR_REPLACEMENTS.items():
        svg = re.sub(re.escape(source), target, svg, flags=re.IGNORECASE)
    svg = re.sub(
        r"<clipPath(?![^>]*clipPathUnits=)",
        '<clipPath clipPathUnits="userSpaceOnUse"',
        svg,
    )
    return svg


def isolate_panel(
    source: Path,
    target: Path,
    panel_index: int,
    rectangle: tuple[float, float, float, float],
    assignment: dict[int, int],
) -> None:
    tree = ET.parse(source)
    root = tree.getroot()
    global_defs = next(
        (
            child
            for child in list(root)
            if child.tag == f"{{{SVG_NS}}}defs"
        ),
        None,
    )
    if global_defs is None:
        global_defs = ET.Element(f"{{{SVG_NS}}}defs")
        root.insert(0, global_defs)
    defined_ids = {
        element.attrib["id"]
        for element in global_defs.iter()
        if "id" in element.attrib
    }
    for definitions in list(root.iter(f"{{{SVG_NS}}}defs")):
        if definitions is global_defs:
            continue
        for element in list(definitions):
            element_id = element.attrib.get("id")
            if element_id and element_id not in defined_ids:
                global_defs.append(copy.deepcopy(element))
                defined_ids.add(element_id)

    figure = figure_group(root)
    for child in list(figure):
        match = re.fullmatch(r"axes_(\d+)", child.attrib.get("id", ""))
        selected = (
            child.tag == f"{{{SVG_NS}}}defs"
            or bool(
                match
                and assignment.get(int(match.group(1))) == panel_index
            )
        )
        if not selected:
            figure.remove(child)

    primary_axis = next(
        (
            child
            for child in figure
            if child.attrib.get("id") == f"axes_{panel_index + 1}"
        ),
        None,
    )
    if primary_axis is not None:
        add_full_axes_frame(primary_axis)
        align_panel_header(
            primary_axis,
            chr(ord("A") + panel_index),
        )

    left, top, right, bottom = rectangle
    width = right - left
    height = bottom - top
    generous = (
        left - 0.90 * width,
        top - 0.42 * height,
        width * 2.40,
        height * 2.15,
    )
    root.set("viewBox", " ".join(f"{value:.6f}" for value in generous))
    root.set("width", f"{generous[2]:.6f}pt")
    root.set("height", f"{generous[3]:.6f}pt")

    raw = ET.tostring(root, encoding="unicode")
    raw = normalize_svg_text(raw)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(raw, encoding="utf-8")
    tighten_svg(target, padding_pt=5.5)


def sharp_render(svg: Path, png: Path, width: int) -> tuple[int, int]:
    environment = dict(os.environ)
    if NODE_MODULES:
        environment["NODE_PATH"] = NODE_MODULES
    cache = PACKAGE / "05_quality_checks" / ".fontconfig-cache"
    cache.mkdir(parents=True, exist_ok=True)
    environment["XDG_CACHE_HOME"] = str(cache)
    completed = subprocess.run(
        [
            str(NODE),
            str(SHARP_RENDERER),
            str(svg),
            str(png),
            str(width),
        ],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(
            f"Sharp SVG render failed for {svg}:\n{completed.stderr}"
        )
    with Image.open(png) as image:
        return image.width, image.height


def tighten_svg(path: Path, padding_pt: float) -> None:
    root = ET.parse(path).getroot()
    old_x, old_y, old_w, old_h = parse_viewbox(root)
    with tempfile.TemporaryDirectory() as directory:
        preview = Path(directory) / "preview.png"
        sharp_render(path, preview, width=2400)
        with Image.open(preview).convert("RGBA") as image:
            bbox = image.getchannel("A").getbbox()
            image_width, image_height = image.size
    if not bbox:
        raise ValueError(f"Blank panel SVG: {path}")
    left = old_x + bbox[0] / image_width * old_w - padding_pt
    top = old_y + bbox[1] / image_height * old_h - padding_pt
    right = old_x + bbox[2] / image_width * old_w + padding_pt
    bottom = old_y + bbox[3] / image_height * old_h + padding_pt
    root.set(
        "viewBox",
        f"{left:.6f} {top:.6f} {right-left:.6f} {bottom-top:.6f}",
    )
    root.set("width", f"{right-left:.6f}pt")
    root.set("height", f"{bottom-top:.6f}pt")
    path.write_text(
        normalize_svg_text(ET.tostring(root, encoding="unicode")),
        encoding="utf-8",
    )


def render_svg(svg: Path, png: Path, dpi: int = 600) -> tuple[int, int]:
    png.parent.mkdir(parents=True, exist_ok=True)
    width, height = sharp_render(svg, png, width=3000)
    with Image.open(png).convert("RGBA") as image:
        image.save(png, dpi=(dpi, dpi), optimize=True)
    return width, height


def embedded_png_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def compose_figure(
    spec: FigureSpec,
    panel_svgs: list[Path],
    panel_pngs: list[Path],
    output_svg: Path,
) -> tuple[float, float, list[tuple[float, float, float, float]]]:
    canvas_width = 518.4
    gutter_x = 12.0
    gutter_y = 10.0
    cell_width = (
        canvas_width - gutter_x * (spec.cols - 1)
    ) / spec.cols

    aspects = []
    for panel in panel_svgs:
        _, _, width, height = parse_viewbox(ET.parse(panel).getroot())
        aspects.append(width / height)
    row_heights = []
    for row in range(spec.rows):
        row_aspects = aspects[row * spec.cols : (row + 1) * spec.cols]
        row_heights.append(max(cell_width / aspect for aspect in row_aspects))
    canvas_height = sum(row_heights) + gutter_y * (spec.rows - 1)

    root = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "version": "1.1",
            "width": f"{canvas_width:.3f}pt",
            "height": f"{canvas_height:.3f}pt",
            "viewBox": f"0 0 {canvas_width:.3f} {canvas_height:.3f}",
        },
    )
    placements: list[tuple[float, float, float, float]] = []
    y = 0.0
    for row in range(spec.rows):
        for column in range(spec.cols):
            index = row * spec.cols + column
            x = column * (cell_width + gutter_x)
            image = ET.SubElement(
                root,
                f"{{{SVG_NS}}}image",
                {
                    "x": f"{x:.3f}",
                    "y": f"{y:.3f}",
                    "width": f"{cell_width:.3f}",
                    "height": f"{row_heights[row]:.3f}",
                    "preserveAspectRatio": "xMidYMid meet",
                },
            )
            image.set(f"{{{XLINK_NS}}}href", embedded_png_uri(panel_pngs[index]))
            placements.append((x, y, cell_width, row_heights[row]))
        y += row_heights[row] + gutter_y
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(
        output_svg, encoding="utf-8", xml_declaration=True
    )
    return canvas_width, canvas_height, placements


def fitted_rectangle(
    target: tuple[float, float, float, float],
    source_aspect: float,
) -> fitz.Rect:
    x, y, width, height = target
    target_aspect = width / height
    if source_aspect >= target_aspect:
        fitted_width = width
        fitted_height = width / source_aspect
        return fitz.Rect(
            x,
            y + (height - fitted_height) / 2,
            x + fitted_width,
            y + (height + fitted_height) / 2,
        )
    fitted_height = height
    fitted_width = height * source_aspect
    return fitz.Rect(
        x + (width - fitted_width) / 2,
        y,
        x + (width + fitted_width) / 2,
        y + fitted_height,
    )


def prepare_aligned_composite(
    spec: FigureSpec,
    source: Path,
    output_svg: Path,
) -> tuple[float, float]:
    tree = ET.parse(source)
    root = tree.getroot()
    figure = figure_group(root)
    for child in list(figure):
        is_axes = re.fullmatch(
            r"axes_(\d+)", child.attrib.get("id", "")
        )
        if child.tag != f"{{{SVG_NS}}}defs" and not is_axes:
            figure.remove(child)

    primary_axes = {
        f"axes_{index}" for index in range(1, spec.panel_count + 1)
    }
    for child in figure:
        if child.attrib.get("id") in primary_axes:
            add_full_axes_frame(child)
            match = re.fullmatch(
                r"axes_(\d+)",
                child.attrib.get("id", ""),
            )
            if match:
                align_panel_header(
                    child,
                    chr(ord("A") + int(match.group(1)) - 1),
                )

    _, _, source_width, source_height = parse_viewbox(root)
    canvas_width = 518.4
    canvas_height = canvas_width * source_height / source_width
    root.set("width", f"{canvas_width:.3f}pt")
    root.set("height", f"{canvas_height:.3f}pt")

    output_svg.parent.mkdir(parents=True, exist_ok=True)
    output_svg.write_text(
        normalize_svg_text(ET.tostring(root, encoding="unicode")),
        encoding="utf-8",
    )
    return canvas_width, canvas_height


def render_composite(
    spec: FigureSpec,
    svg: Path,
) -> tuple[int, int]:
    destinations = {
        extension: FIGURES / spec.group / extension / f"{spec.stem}.{extension}"
        for extension in ("png", "pdf", "tiff")
    }
    for path in destinations.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    document = fitz.open("svg", svg.read_bytes())
    page = document[0]
    png_pixmap = page.get_pixmap(
        matrix=fitz.Matrix(600 / 72, 600 / 72), alpha=True
    )
    png_image = Image.frombytes(
        "RGBA",
        (png_pixmap.width, png_pixmap.height),
        png_pixmap.samples,
    )
    png_image.save(destinations["png"], dpi=(600, 600), optimize=True)
    png_image.save(
        destinations["tiff"],
        dpi=(600, 600),
        compression="tiff_lzw",
    )
    destinations["pdf"].write_bytes(document.convert_to_pdf())
    document.close()
    return png_image.width, png_image.height


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    name = "arialbd.ttf" if bold else "arial.ttf"
    path = Path("C:/Windows/Fonts") / name
    return (
        ImageFont.truetype(str(path), size)
        if path.exists()
        else ImageFont.load_default()
    )


def make_contact_sheet(
    items: list[tuple[str, Path]],
    target: Path,
    columns: int,
    tile_width: int = 1400,
    tile_height: int = 1020,
) -> None:
    header = 62
    gutter = 28
    rows = math.ceil(len(items) / columns)
    sheet = Image.new(
        "RGB",
        (
            columns * tile_width + (columns + 1) * gutter,
            rows * (tile_height + header) + (rows + 1) * gutter,
        ),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for index, (label, path) in enumerate(items):
        row, column = divmod(index, columns)
        x = gutter + column * (tile_width + gutter)
        y = gutter + row * (tile_height + header + gutter)
        image = Image.open(path).convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        background.alpha_composite(image)
        preview = ImageOps.contain(
            background.convert("RGB"), (tile_width - 12, tile_height - 12)
        )
        px = x + (tile_width - preview.width) // 2
        py = y + header + (tile_height - preview.height) // 2
        sheet.paste(preview, (px, py))
        draw.text((x + 4, y + 10), label, fill="#26323B", font=font(27, True))
        draw.rectangle(
            (x, y + header, x + tile_width, y + header + tile_height),
            outline="#C6CDD2",
            width=2,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, quality=94)


def alpha_margin(image: Image.Image) -> tuple[int, int, int, int]:
    bbox = image.getchannel("A").getbbox()
    if not bbox:
        return 0, 0, 0, 0
    return (
        bbox[0],
        bbox[1],
        image.width - bbox[2],
        image.height - bbox[3],
    )


def main() -> None:
    rows: list[dict[str, object]] = []
    issues: list[str] = []
    composite_items: dict[str, list[tuple[str, Path]]] = {
        "main": [],
        "si": [],
    }
    panel_items: dict[str, list[tuple[str, Path]]] = {
        "main": [],
        "si": [],
    }

    for spec in SPECS:
        source = editable_source_path(spec)
        if not source.exists():
            issues.append(f"{spec.figure_id}: missing source SVG {source.name}")
            continue
        root = ET.parse(source).getroot()
        rectangles, assignment = locate_axes(root, spec)
        panel_svgs: list[Path] = []
        panel_pngs: list[Path] = []
        for index, (rectangle, description) in enumerate(
            zip(rectangles, spec.descriptions, strict=True)
        ):
            letter = chr(ord("A") + index)
            panel_id = f"{spec.figure_id}{letter}"
            filename = f"{panel_id}_{description}"
            panel_svg = PANELS / spec.group / "svg" / f"{filename}.svg"
            panel_png = PANELS / spec.group / "png" / f"{filename}.png"
            isolate_panel(
                source, panel_svg, index, rectangle, assignment
            )
            width, height = render_svg(panel_svg, panel_png)
            panel_svgs.append(panel_svg)
            panel_pngs.append(panel_png)
            panel_items[spec.group].append((panel_id, panel_png))

            with Image.open(panel_png).convert("RGBA") as image:
                spread = max(
                    high - low
                    for low, high in ImageStat.Stat(image).extrema[:3]
                )
                margins = alpha_margin(image)
            if min(width, height) < 450:
                issues.append(
                    f"{panel_id}: independent PNG is small ({width} x {height})"
                )
            if spread < 8:
                issues.append(f"{panel_id}: independent PNG may be blank")
            if min(margins) < 8:
                issues.append(
                    f"{panel_id}: rendered content approaches an image edge {margins}"
                )
            rows.append(
                {
                    "figure_id": spec.figure_id,
                    "panel_id": panel_id,
                    "group": spec.group,
                    "description": description,
                    "png": panel_png.relative_to(PACKAGE).as_posix(),
                    "svg": panel_svg.relative_to(PACKAGE).as_posix(),
                    "width_px_600dpi": width,
                    "height_px_600dpi": height,
                    "alpha_margins_px": "/".join(map(str, margins)),
                    "source_composite": source.relative_to(PACKAGE).as_posix(),
                }
            )

        final_svg = svg_path(spec)
        canvas_width, canvas_height = prepare_aligned_composite(
            spec, source, final_svg
        )
        composite_width, composite_height = render_composite(
            spec,
            final_svg,
        )
        composite_png = (
            FIGURES / spec.group / "png" / f"{spec.stem}.png"
        )
        composite_items[spec.group].append((spec.figure_id, composite_png))
        minimum_height = 1500 if spec.rows > 1 else 700
        if composite_width < 2500 or composite_height < minimum_height:
            issues.append(
                f"{spec.figure_id}: composite dimensions are unexpectedly small "
                f"({composite_width} x {composite_height})"
            )

    PANELS.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    make_contact_sheet(
        composite_items["main"],
        QA / "figure_contact_sheet_main_final.png",
        columns=2,
    )
    make_contact_sheet(
        composite_items["si"],
        QA / "figure_contact_sheet_si_final.png",
        columns=2,
    )
    make_contact_sheet(
        panel_items["main"],
        QA / "independent_panels_main_final.png",
        columns=4,
        tile_width=700,
        tile_height=520,
    )
    for start in range(0, len(panel_items["si"]), 24):
        make_contact_sheet(
            panel_items["si"][start : start + 24],
            QA / f"independent_panels_si_final_{start // 24 + 1}.png",
            columns=4,
            tile_width=700,
            tile_height=520,
        )

    expected = sum(spec.panel_count for spec in SPECS)
    status = "PASS" if not issues and len(rows) == expected else "REVIEW"
    report = [
        "# Final PNAS figure layout and independent-panel QA",
        "",
        f"Overall automated status: **{status}**",
        "",
        "## Figure contract",
        "",
        "- 183-mm-equivalent composite width for all figures.",
        "- Arial-first editable SVG text.",
        "- Low-saturation, colorblind-aware blue/coral/green/gold palette.",
        "- Uppercase bold panel letters outside the upper-left of each plotting axes.",
        "- Transparent backgrounds and full four-sided plotting frames.",
        "- Source GridSpec coordinates retained so plot-body borders align by row and column.",
        "- Composite-level narrative titles removed; panel titles and captions carry interpretation.",
        "- Every panel exported independently as 600-dpi PNG and editable SVG.",
        "",
        "## Asset counts",
        "",
        f"- Composite figures: {len(composite_items['main']) + len(composite_items['si'])}.",
        f"- Main-text panels: {len(panel_items['main'])}.",
        f"- Supplementary panels: {len(panel_items['si'])}.",
        f"- Total independent panels: {len(rows)} of {expected} expected.",
        "",
        "## Automated review flags",
        "",
        *(
            [f"- {issue}" for issue in issues]
            if issues
            else ["- No missing, blank, clipped, or undersized assets detected."]
        ),
        "",
        "## Visual-review files",
        "",
        "- `figure_contact_sheet_main_final.png`",
        "- `figure_contact_sheet_si_final.png`",
        "- `independent_panels_main_final.png`",
        "- `independent_panels_si_final_*.png`",
        "",
        "The CSV manifest records the exact PNG/SVG path, dimensions, and source "
        "composite for every independent panel.",
    ]
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(status)
    print(f"Independent panels: {len(rows)}")
    print(MANIFEST)
    print(REPORT)


if __name__ == "__main__":
    main()
