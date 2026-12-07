"""End-to-end CAD2Real inspection pipeline."""

from __future__ import annotations

import time
from pathlib import Path

from cad2real.aligner import align_cad_to_real
from cad2real.config import PipelineConfig
from cad2real.loader import LoadedCase, discover_cases, load_case_from_paths
from cad2real.schemas import InspectionReport, InspectionSummary
from cad2real.verifier import verify_parts
from cad2real.visualizer import render_annotated_views, save_outputs


def run_inspection_on_loaded(loaded: LoadedCase, cfg: PipelineConfig) -> InspectionReport:
    """Execute geometric alignment, multi-signal verification, and visual export."""
    t0 = time.perf_counter()

    real_aligned, alignment = align_cad_to_real(
        loaded.cad_bgr,
        loaded.real_bgr,
        loaded.stencil_map > 0,
        cfg,
    )

    parts = verify_parts(
        loaded.cad_bgr,
        real_aligned,
        loaded.stencil_map,
        loaded.visible_parts,
        cfg,
    )

    present_count = sum(1 for p in parts if p.status == "present")
    shifted_count = sum(1 for p in parts if p.status == "shifted")
    absent_count = sum(1 for p in parts if p.status == "absent")
    inspectable = len(parts)
    completeness = ((present_count + shifted_count) / inspectable * 100.0) if inspectable > 0 else 0.0

    summary = InspectionSummary(
        total_in_json=loaded.total_in_json,
        inspectable_parts=inspectable,
        present_count=present_count,
        shifted_count=shifted_count,
        absent_count=absent_count,
        occluded_count=len(loaded.occluded_parts),
        completeness_pct=round(completeness, 2),
    )

    views = render_annotated_views(
        loaded.cad_bgr,
        real_aligned,
        loaded.stencil_map,
        loaded.visible_parts,
        parts,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    report = InspectionReport(
        case_id=loaded.case_id,
        case_title=loaded.case_title,
        image_width=int(loaded.cad_bgr.shape[1]),
        image_height=int(loaded.cad_bgr.shape[0]),
        alignment=alignment,
        summary=summary,
        parts=parts,
        occluded_parts=loaded.occluded_parts,
        elapsed_ms=elapsed_ms,
    )

    report.artifacts = save_outputs(cfg.output_dir, loaded.case_id, report, views)
    return report


def run_case_by_id(case_id: str, cfg: PipelineConfig) -> InspectionReport:
    """Discover and run a preloaded dataset case by ID."""
    cases = {c.case_id: c for c in discover_cases(cfg.data_dir)}
    if case_id not in cases:
        raise KeyError(f"Unknown case_id '{case_id}'. Available: {list(cases.keys())}")
    c = cases[case_id]
    loaded = load_case_from_paths(
        case_id=c.case_id,
        case_title=c.title,
        cad_path=Path(c.cad_image),
        real_path=Path(c.real_image),
        mask_path=Path(c.mask_image),
        json_path=Path(c.json_file),
        cfg=cfg,
    )
    return run_inspection_on_loaded(loaded, cfg)
