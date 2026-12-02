"""Reuse the established D forest-plot renderer in a separate origin-class version."""

import json
from pathlib import Path

import fitz

from audit_fig1a_readiness import ROOT, digest
from build_fig1d_c3s_origin import OUT
import draw_fig1d_development as renderer


def main():
    if (ROOT / "docs/review_audit_20261016/result1_freeze_manifest_20261017.json").exists():
        raise ValueError("Result 1 is frozen; explicit authorization required to redraw D v2")
    analysis = json.loads((OUT / "analysis_contract.json").read_text(encoding="utf-8"))
    contract = {
        "backend": "Python", "size_mm": [90, 75], "archetype": "quantitative grid",
        "role": "Matched city/noncity comparison by ignition landscape",
        "core_question": analysis["purpose"], "classification": analysis["classification"],
        "denominators": analysis["denominators"], "metrics": analysis["metrics"],
        "center": analysis["estimand"], "intervals": analysis["uncertainty"],
        "tests": analysis["tests"], "limits": analysis["limits"],
        "style": "Preserve the established D layout, two distinct markers, horizontal legend and zero reference",
        "exports": ["svg", "pdf", "png", "tiff"], "status": "USER_REVIEW_PENDING_NOT_FROZEN"
    }
    # Save the specific visual/statistical contract before the reused renderer runs.
    (OUT / "origin_figure_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    renderer.OUT = OUT
    renderer.main()
    path = OUT / "figure_contract.json"
    merged = json.loads(path.read_text(encoding="utf-8"))
    merged.update(contract)
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    pdf_path = OUT / "Fig1D_development_DRAFT.pdf"
    with fitz.open(pdf_path) as pdf:
        for name, colorspace in [("pdf_preview", fitz.csRGB), ("grayscale_preview", fitz.csGRAY)]:
            pdf[0].get_pixmap(matrix=fitz.Matrix(3, 3), colorspace=colorspace, alpha=False).save(OUT / f"{name}.png")
    qa_path = OUT / "figure_qa.json"
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    qa.update({"v2_wrapper_sha256": digest(Path(__file__)),
               "reused_renderer_sha256": digest(Path(renderer.__file__)),
               "origin_contract_sha256": digest(OUT / "origin_figure_contract.json"),
               "point_classification": analysis["classification"],
               "preview_files": ["pdf_preview.png", "grayscale_preview.png"],
               "visual_inspection": "pending PNG/PDF/grayscale inspection", "user_approval": "pending"})
    qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
