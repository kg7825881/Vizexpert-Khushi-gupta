"""Visual rendering engine for Present/Absent highlights and submission composites."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from cad2real.loader import VisiblePartMask
from cad2real.schemas import InspectionReport, PartInspection


# BGR colors matching a crisp high-contrast industrial inspection palette
GREEN_FILL = (120, 230, 80)
GREEN_EDGE = (60, 245, 110)
AMBER_FILL = (35, 185, 250)
AMBER_EDGE = (20, 175, 255)
RED_FILL = (70, 70, 245)
RED_EDGE = (60, 60, 255)


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 4,
    dash: int = 18,
) -> None:
    """Draw a dashed rectangle for clearly distinguishing absent parts."""
    x0, y0 = pt1
    x1, y1 = pt2
    for (ax, ay), (bx, by) in [
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ]:
        dist = int(np.hypot(bx - ax, by - ay))
        if dist == 0:
            continue
        for s in range(0, dist, dash * 2):
            t0 = s / dist
            t1 = min(1.0, (s + dash) / dist)
            p_start = (int(ax + (bx - ax) * t0), int(ay + (by - ay) * t0))
            p_end = (int(ax + (bx - ax) * t1), int(ay + (by - ay) * t1))
            cv2.line(img, p_start, p_end, color, thickness, cv2.LINE_AA)


def _draw_pill_label(
    img: np.ndarray,
    text: str,
    anchor_xy: tuple[int, int],
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.78,
    placed_boxes: list[tuple[int, int, int, int]] | None = None,
) -> None:
    """Draw a compact pill badge near a part, nudging vertically to avoid overlaps."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    h, w = img.shape[:2]
    pad_x, pad_y = 10, 7
    bw = tw + 2 * pad_x
    bh = th + 2 * pad_y
    bx0 = max(8, min(w - bw - 8, anchor_xy[0]))
    by0 = max(bh + 8, min(h - 8, anchor_xy[1]))

    if placed_boxes is not None:
        for _ in range(12):
            cand = (bx0, by0 - bh, bx0 + bw, by0)
            overlaps = any(
                not (cand[2] < b[0] or cand[0] > b[2] or cand[3] < b[1] or cand[1] > b[3])
                for b in placed_boxes
            )
            if not overlaps:
                break
            if by0 - bh - 6 > bh + 8:
                by0 -= bh + 6
            else:
                by0 = min(h - 8, by0 + bh + 6)
        placed_boxes.append((bx0, by0 - bh, bx0 + bw, by0))

    cv2.rectangle(img, (bx0, by0 - bh), (bx0 + bw, by0), bg_color, -1)
    cv2.rectangle(img, (bx0, by0 - bh), (bx0 + bw, by0), (255, 255, 255), 1)
    cv2.putText(
        img,
        text,
        (bx0 + pad_x, by0 - pad_y),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def render_annotated_views(
    cad_bgr: np.ndarray,
    real_aligned_bgr: np.ndarray,
    stencil_map: np.ndarray,
    visible_parts: list[VisiblePartMask],
    inspections: list[PartInspection],
) -> dict[str, np.ndarray]:
    """Render annotated CAD view, Real view, Stencil Mask preview, and Composite Figure."""
    cad_vis = cad_bgr.copy()
    real_vis = real_aligned_bgr.copy()
    h, w = cad_bgr.shape[:2]

    # Build colorful stencil visualization
    mask_vis = np.zeros((h, w, 3), dtype=np.uint8)
    rng = np.random.default_rng(42)
    palette = rng.integers(55, 245, size=(256, 3), dtype=np.uint8)
    palette[0] = [18, 22, 30]
    mask_vis = palette[stencil_map]

    scale_factor = max(0.55, w / 2800.0)

    # Draw largest structures first (contours only so hardware overlays remain crystal clear)
    by_val = {p.stencil_value: p for p in visible_parts}
    ordered = sorted(zip(visible_parts, inspections), key=lambda pair: -pair[0].area_px)

    for part, insp in ordered:
        st = insp.status
        if st == "present":
            fill_col, edge_col = GREEN_FILL, GREEN_EDGE
        elif st == "shifted":
            fill_col, edge_col = AMBER_FILL, AMBER_EDGE
        else:
            fill_col, edge_col = RED_FILL, RED_EDGE
        is_large = part.area_px >= 100_000

        contours, _ = cv2.findContours(part.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if is_large:
            # Subtle perimeter outline for large box / cover plates
            for target in (cad_vis, real_vis):
                cv2.drawContours(
                    target,
                    contours,
                    -1,
                    edge_col,
                    max(3, int(4 * scale_factor)),
                    cv2.LINE_AA,
                )
        else:
            alpha = 0.24 if st == "present" else (0.36 if st == "shifted" else 0.42)
            m_bool = part.mask > 0
            for target in (cad_vis, real_vis):
                overlay = target.copy()
                overlay[m_bool] = fill_col
                cv2.addWeighted(overlay, alpha, target, 1.0 - alpha, 0, dst=target)
                cv2.drawContours(
                    target,
                    contours,
                    -1,
                    edge_col,
                    max(3, int(4 * scale_factor)),
                    cv2.LINE_AA,
                )
            x0, y0, x1, y1 = part.bbox_xyxy
            if st in ("absent", "shifted"):
                for target in (cad_vis, real_vis):
                    _draw_dashed_rect(
                        target,
                        (max(0, x0 - 12), max(0, y0 - 12)),
                        (min(w - 1, x1 + 12), min(h - 1, y1 + 12)),
                        edge_col,
                        thickness=max(3, int(4 * scale_factor)),
                    )

    # Second pass: draw crisp non-overlapping labels (absent & shifted prioritized first)
    real_boxes: list[tuple[int, int, int, int]] = []
    cad_boxes: list[tuple[int, int, int, int]] = []
    priority = {"absent": 0, "shifted": 1, "present": 2, "occluded": 3}
    label_order = sorted(ordered, key=lambda pair: (priority.get(pair[1].status, 2), -pair[0].area_px))
    for part, insp in label_order:
        x0, y0, x1, y1 = part.bbox_xyxy
        st = insp.status
        is_large = part.area_px >= 100_000
        if st == "absent":
            tag = f"MISSING: {part.name}"
            badge_col = (30, 35, 210)
        elif st == "shifted":
            tag = f"SHIFTED/ALTERED: {part.name}"
            badge_col = (15, 125, 215)
        else:
            tag = f"OK: {part.name}"
            badge_col = (24, 128, 62)

        if is_large and st == "present":
            anchor = (x0 + 20, y0 + 55)
            _draw_pill_label(real_vis, tag, anchor, badge_col, font_scale=0.85 * scale_factor, placed_boxes=real_boxes)
            _draw_pill_label(cad_vis, tag, anchor, badge_col, font_scale=0.85 * scale_factor, placed_boxes=cad_boxes)
        elif st in ("absent", "shifted"):
            anchor = (x0, max(50, y0 - 16))
            _draw_pill_label(real_vis, tag, anchor, badge_col, font_scale=0.92 * scale_factor, placed_boxes=real_boxes)
            _draw_pill_label(cad_vis, tag, anchor, badge_col, font_scale=0.92 * scale_factor, placed_boxes=cad_boxes)
        else:
            short_name = part.name if len(part.name) <= 18 else part.name[:16] + ".."
            anchor = (x0, max(45, y0 - 10))
            _draw_pill_label(
                real_vis,
                f"[{part.stencil_value}] {short_name}",
                anchor,
                badge_col,
                font_scale=0.68 * scale_factor,
                placed_boxes=real_boxes,
            )

    # Also highlight CAD-only view with Present vs Absent legend
    return {
        "cad_overlay": cad_vis,
        "real_overlay": real_vis,
        "mask_preview": mask_vis,
    }


def build_submission_composite(
    report: InspectionReport,
    cad_overlay: np.ndarray,
    real_overlay: np.ndarray,
    mask_preview: np.ndarray,
) -> np.ndarray:
    """Create a publication-grade 3-panel composite + audit summary banner for upload."""
    panel_w = 880
    h0, w0 = cad_overlay.shape[:2]
    panel_h = int(panel_w * (h0 / float(w0)))

    p_cad = cv2.resize(cad_overlay, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    p_mask = cv2.resize(mask_preview, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    p_real = cv2.resize(real_overlay, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    gap = 20
    pad = 28
    header_h = 110
    footer_h = 250
    total_w = pad * 2 + panel_w * 3 + gap * 2
    total_h = header_h + panel_h + footer_h + pad

    canvas = np.full((total_h, total_w, 3), (18, 22, 30), dtype=np.uint8)

    # Header Banner
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        canvas,
        f"CAD2Real Inspector  |  {report.case_title}",
        (pad, 48),
        font,
        1.05,
        (242, 246, 252),
        2,
        cv2.LINE_AA,
    )
    s = report.summary
    sub = (
        f"Completeness: {s.completeness_pct:.1f}%   |   "
        f"Nominal: {s.present_count}   |   "
        f"Shifted/Altered: {s.shifted_count}   |   "
        f"Absent: {s.absent_count}   |   "
        f"Occluded: {s.occluded_count}   |   "
        f"Alignment: {report.alignment.method} ({report.alignment.edge_recall_before:.2f} -> {report.alignment.edge_recall_after:.2f})"
    )
    cv2.putText(canvas, sub, (pad, 85), font, 0.62, (165, 185, 210), 1, cv2.LINE_AA)

    # Panel Labels & Images
    y_img = header_h + 30
    titles = [
        ("1. Digital CAD Model (FG) + Part Status", p_cad),
        ("2. CAD Stencil Mask (Mask_00_00.bmp)", p_mask),
        ("3. Real Image — Green=OK | Amber=Shifted | Red=Absent", p_real),
    ]
    for idx, (title, im) in enumerate(titles):
        x = pad + idx * (panel_w + gap)
        cv2.putText(canvas, title, (x, header_h + 18), font, 0.66, (210, 222, 238), 2, cv2.LINE_AA)
        # Recompute resized panel safely if y_img shifts
        canvas[y_img : y_img + panel_h, x : x + panel_w] = im
        cv2.rectangle(canvas, (x, y_img), (x + panel_w, y_img + panel_h), (60, 72, 92), 2)

    # Footer Part Inventory Grid
    y_foot = y_img + panel_h + 36
    cv2.putText(
        canvas,
        "Part Audit (Green = Nominal  |  Amber = Shifted/Altered  |  Red = Absent):",
        (pad, y_foot),
        font,
        0.68,
        (230, 236, 245),
        2,
        cv2.LINE_AA,
    )

    cols = 3
    col_w = (total_w - pad * 2) // cols
    row_h = 30
    prio = {"absent": 0, "shifted": 1, "present": 2, "occluded": 3}
    ordered_parts = sorted(report.parts, key=lambda p: (prio.get(p.status, 2), p.stencil_value))
    for i, part in enumerate(ordered_parts[:18]):
        col = i // 6
        row = i % 6
        px = pad + col * col_w
        py = y_foot + 34 + row * row_h
        if part.status == "present":
            dot_col, status_lbl, txt_col = (80, 225, 120), "PRESENT", (210, 235, 220)
        elif part.status == "shifted":
            dot_col, status_lbl, txt_col = (35, 185, 250), "SHIFTED", (175, 225, 255)
        else:
            dot_col, status_lbl, txt_col = (75, 80, 250), "ABSENT ", (180, 185, 255)
        cv2.circle(canvas, (px + 8, py - 6), 7, dot_col, -1, cv2.LINE_AA)
        line = f"[{part.stencil_value:02d}] {status_lbl} ({part.presence_score*100:4.0f}%) - {part.name[:34]}"
        cv2.putText(canvas, line, (px + 24, py), font, 0.52, txt_col, 1, cv2.LINE_AA)

    return canvas


def save_outputs(
    out_dir: Path,
    case_id: str,
    report: InspectionReport,
    views: dict[str, np.ndarray],
) -> dict[str, str]:
    """Save rendered overlays and composite screenshot to `out_dir/<case_id>/`."""
    case_out = out_dir / case_id
    case_out.mkdir(parents=True, exist_ok=True)

    composite = build_submission_composite(
        report,
        views["cad_overlay"],
        views["real_overlay"],
        views["mask_preview"],
    )

    files = {
        "composite": ("submission_composite.png", composite),
        "real_overlay": ("real_overlay.png", views["real_overlay"]),
        "cad_overlay": ("cad_overlay.png", views["cad_overlay"]),
        "mask_preview": ("mask_preview.png", views["mask_preview"]),
    }

    paths: dict[str, str] = {}
    for key, (fname, img) in files.items():
        fpath = case_out / fname
        cv2.imwrite(str(fpath), img)
        paths[key] = f"/outputs/{case_id}/{fname}"

    return paths
