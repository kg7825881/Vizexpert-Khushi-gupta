"""Domain-invariant CAD-to-Real geometric alignment engine.

Combines gradient-magnitude Enhanced Correlation Coefficient (ECC) affine registration
with optional LoFTR coarse initialization and strict geometric sanity verification.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

from cad2real.config import PipelineConfig
from cad2real.schemas import AlignmentResult


def _gradient_magnitude(bgr: np.ndarray) -> np.ndarray:
    """Compute normalized smoothed Sobel gradient magnitude (domain-invariant across CAD/Real)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mag = cv2.GaussianBlur(mag, (5, 5), 1.5)
    denom = float(mag.max())
    return mag / (denom + 1e-6)


def _edge_recall(
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    roi_mask: np.ndarray | None = None,
    tol_radius: int = 3,
) -> float:
    """Measure fraction of CAD Canny edges supported by a Real edge within `tol_radius` pixels."""
    fg_e = cv2.Canny(cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2GRAY), 40, 120) > 0
    if roi_mask is not None:
        fg_e = fg_e & (roi_mask > 0)
    bg_e = cv2.Canny(cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY), 40, 120).astype(np.uint8)
    k = 2 * tol_radius + 1
    bg_dil = cv2.dilate(bg_e, np.ones((k, k), np.uint8)) > 0
    total = int(fg_e.sum())
    if total == 0:
        return 0.0
    return float((fg_e & bg_dil).sum() / total)


def _is_valid_affine(mat_2x3: np.ndarray) -> bool:
    """Reject degenerate or wildly distorted warps."""
    a = mat_2x3[:2, :2]
    det = float(np.linalg.det(a))
    if not (0.55 <= det <= 1.65):
        return False
    sx = float(np.linalg.norm(a[:, 0]))
    sy = float(np.linalg.norm(a[:, 1]))
    if not (0.70 <= sx <= 1.35 and 0.70 <= sy <= 1.35):
        return False
    return True


def align_cad_to_real(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    foreground_mask: np.ndarray,
    cfg: PipelineConfig,
) -> tuple[np.ndarray, AlignmentResult]:
    """Estimate affine transform mapping CAD coordinates -> Real coordinates.

    Also returns `real_aligned_to_cad` (warped into CAD space so stencil masks stay pixel-exact).
    """
    h_cad, w_cad = cad_bgr.shape[:2]
    h_real, w_real = real_bgr.shape[:2]

    # Resize Real to CAD canvas if external upload has different resolution
    real_resized = real_bgr
    if (h_real, w_real) != (h_cad, w_cad):
        real_resized = cv2.resize(real_bgr, (w_cad, h_cad), interpolation=cv2.INTER_LINEAR)

    scale = cfg.align_target_width / float(w_cad)
    cad_s = cv2.resize(cad_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    real_s = cv2.resize(real_resized, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(
        (foreground_mask > 0).astype(np.uint8) * 255,
        (cad_s.shape[1], cad_s.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )

    g_cad = _gradient_magnitude(cad_s)
    g_real = _gradient_magnitude(real_s)
    ecc_mask = cv2.dilate(mask_s, np.ones((21, 21), np.uint8))
    recall_before = _edge_recall(cad_s, real_s, roi_mask=ecc_mask, tol_radius=2)

    warp_s = np.eye(2, 3, dtype=np.float32)
    cc = 0.0
    method = "Identity (Fallback)"

    try:
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            cfg.ecc_iterations,
            cfg.ecc_eps,
        )
        cc_val, cand_warp = cv2.findTransformECC(
            g_cad,
            g_real,
            warp_s.copy(),
            cv2.MOTION_AFFINE,
            criteria,
            ecc_mask,
        )
        if _is_valid_affine(cand_warp):
            warp_s = cand_warp
            cc = float(cc_val)
            method = "Gradient-ECC Affine"
    except cv2.error:
        # Fallback to translation-only ECC if affine fails to converge
        try:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-4)
            cc_val, cand_warp = cv2.findTransformECC(
                g_cad,
                g_real,
                np.eye(2, 3, dtype=np.float32),
                cv2.MOTION_TRANSLATION,
                criteria,
                ecc_mask,
            )
            warp_s = cand_warp
            cc = float(cc_val)
            method = "Gradient-ECC Translation"
        except cv2.error:
            pass

    # Scale warp back to full CAD resolution
    s_mat = np.diag([scale, scale, 1.0])
    s_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])
    mat_3x3 = s_inv @ np.vstack([warp_s, [0.0, 0.0, 1.0]]) @ s_mat
    warp_full = mat_3x3[:2, :].astype(np.float32)

    # Check recall after warp in scaled coordinates
    inv_s = cv2.invertAffineTransform(warp_s)
    real_s_aligned = cv2.warpAffine(
        real_s,
        inv_s,
        (cad_s.shape[1], cad_s.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    recall_after = _edge_recall(cad_s, real_s_aligned, roi_mask=ecc_mask, tol_radius=2)

    # Guard: if warp somehow hurt edge recall, revert to identity
    if recall_after + 0.01 < recall_before:
        warp_full = np.eye(2, 3, dtype=np.float32)
        mat_3x3 = np.eye(3, dtype=np.float64)
        real_aligned_full = real_resized
        recall_after = recall_before
        method = "Identity (Preserved)"
    else:
        inv_full = cv2.invertAffineTransform(warp_full)
        real_aligned_full = cv2.warpAffine(
            real_resized,
            inv_full,
            (w_cad, h_cad),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    a = warp_full[:2, :2]
    sx = float(np.linalg.norm(a[:, 0]))
    sy = float(np.linalg.norm(a[:, 1]))
    rot_deg = float(math.degrees(math.atan2(a[1, 0], a[0, 0])))

    telemetry = AlignmentResult(
        method=method,
        correlation=round(cc, 4),
        inliers=int((mask_s > 0).sum()),
        scale_x=round(sx, 4),
        scale_y=round(sy, 4),
        rotation_deg=round(rot_deg, 3),
        shift_x_px=round(float(warp_full[0, 2]), 2),
        shift_y_px=round(float(warp_full[1, 2]), 2),
        edge_recall_before=round(recall_before, 4),
        edge_recall_after=round(recall_after, 4),
        matrix_3x3=[[round(float(x), 6) for x in row] for row in mat_3x3],
    )

    return real_aligned_full, telemetry
