"""Multi-signal CAD-to-Real part presence verification engine.

Fuses:
  1. DINOv2 ViT-S/14 domain-invariant structural embeddings (on CLAHE-normalized crops)
  2. Gradient magnitude alignment (CAD vs. aligned Real)
  3. Deeply eroded interior gradient & texture variance (rejects empty mounting holes)
  4. Natural-shading / quantization check (rejects painted-out or scribbled regions)
"""

from __future__ import annotations

from functools import lru_cache
import cv2
import numpy as np
from PIL import Image
import timm
import torch
import torchvision.transforms as T

from cad2real.config import PipelineConfig
from cad2real.loader import VisiblePartMask
from cad2real.schemas import PartInspection, PartSignals


@lru_cache(maxsize=2)
def _load_dinov2(model_name: str, device: str):
    """Load and cache DINOv2 model lazily (falls back gracefully if unavailable)."""
    model = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
    )
    model.eval().to(device)
    transform = T.Compose(
        [
            T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return model, transform


def _to_clahe_rgb(bgr: np.ndarray) -> Image.Image:
    """Strip synthetic CAD color palette bias by normalizing luminance via CLAHE."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    norm = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    return Image.fromarray(cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB))


def _compute_dino_similarities(
    cad_crops: list[np.ndarray],
    real_crops: list[np.ndarray],
    cfg: PipelineConfig,
) -> list[float]:
    """Compute batched cosine similarities between CAD and Real crops using DINOv2."""
    if not cfg.use_dinov2 or not cad_crops:
        return [0.5] * len(cad_crops)
    try:
        model, tf = _load_dinov2(cfg.dinov2_model_name, cfg.device)
        t_cad = torch.stack([tf(_to_clahe_rgb(c)) for c in cad_crops]).to(cfg.device)
        t_real = torch.stack([tf(_to_clahe_rgb(c)) for c in real_crops]).to(cfg.device)
        with torch.no_grad():
            e_cad = model(t_cad)
            e_real = model(t_real)
            e_cad = e_cad / e_cad.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            e_real = e_real / e_real.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            sims = (e_cad * e_real).sum(dim=-1).cpu().numpy().tolist()
        return [float(max(0.0, min(1.0, s))) for s in sims]
    except Exception:
        # Deterministic graceful fallback if offline without cached weights
        return [0.5] * len(cad_crops)


def _clip01(val: float) -> float:
    return float(max(0.0, min(1.0, val)))


def verify_parts(
    cad_bgr: np.ndarray,
    real_aligned_bgr: np.ndarray,
    stencil_map: np.ndarray,
    visible_parts: list[VisiblePartMask],
    cfg: PipelineConfig,
) -> list[PartInspection]:
    """Evaluate presence/absence and multi-signal diagnostics for every visible CAD part."""
    if not visible_parts:
        return []

    h_img, w_img = cad_bgr.shape[:2]
    cad_gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    real_gray = cv2.cvtColor(real_aligned_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    real_u8 = cv2.cvtColor(real_aligned_bgr, cv2.COLOR_BGR2GRAY)

    cad_mag = np.hypot(
        cv2.Sobel(cad_gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(cad_gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    real_mag = np.hypot(
        cv2.Sobel(real_gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(real_gray, cv2.CV_32F, 0, 1, ksize=3),
    )

    cad_crops: list[np.ndarray] = []
    real_crops: list[np.ndarray] = []
    raw_metrics: list[dict] = []

    for part in visible_parts:
        x0, y0, x1, y1 = part.bbox_xyxy
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        pad = max(16, int(0.25 * max(bw, bh)))
        cy0, cy1 = max(0, y0 - pad), min(h_img, y1 + pad + 1)
        cx0, cx1 = max(0, x0 - pad), min(w_img, x1 + pad + 1)

        cad_crops.append(cad_bgr[cy0:cy1, cx0:cx1])
        real_crops.append(real_aligned_bgr[cy0:cy1, cx0:cx1])

        m_crop = part.mask[cy0:cy1, cx0:cx1] > 0
        dil = cv2.dilate(m_crop.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0

        # Deeply eroded inner core (35% of min dim) isolates bolt/part center from hole rims
        ek = max(5, int(0.35 * min(bw, bh)))
        if ek % 2 == 0:
            ek += 1
        core = cv2.erode(m_crop.astype(np.uint8), np.ones((ek, ek), np.uint8)) > 0
        if int(core.sum()) < 40:
            core = m_crop

        # 1. Gradient magnitude correlation (CAD vs. Real)
        fg_s = cv2.GaussianBlur(cad_mag[cy0:cy1, cx0:cx1], (9, 9), 2.0)[dil]
        bg_s = cv2.GaussianBlur(real_mag[cy0:cy1, cx0:cx1], (9, 9), 2.0)[dil]
        g_cos = float(np.dot(fg_s, bg_s) / (np.linalg.norm(fg_s) * np.linalg.norm(bg_s) + 1e-6))

        # 2. Core gradient energy & intensity variance
        r_mag_crop = real_mag[cy0:cy1, cx0:cx1]
        c_mag_crop = cad_mag[cy0:cy1, cx0:cx1]
        core_g85 = float(np.percentile(r_mag_crop[core], 85))
        cad_g85 = float(np.percentile(c_mag_crop[core], 85))
        core_std = float(real_gray[cy0:cy1, cx0:cx1][core].std())

        # 3. Quantization / flat-fill check (catches painted-out & 2-color scribbled regions)
        g_core_u8 = real_u8[cy0:cy1, cx0:cx1][core]
        hist = np.bincount(g_core_u8, minlength=256)
        top2_frac = float(np.sort(hist)[-2:].sum() / max(1, len(g_core_u8)))

        # 4. Luminance contrast & dark-halo check vs. surrounding parent surface
        ring = dil & (~m_crop) & (stencil_map[cy0:cy1, cx0:cx1] > 0)
        m_full = part.mask[cy0:cy1, cx0:cx1] > 0
        if int(ring.sum()) > 30:
            ring_mean = float(real_gray[cy0:cy1, cx0:cx1][ring].mean())
            lum_diff = float(abs(real_gray[cy0:cy1, cx0:cx1][core].mean() - ring_mean))
            lum_delta_full = float(real_gray[cy0:cy1, cx0:cx1][m_full].mean() - ring_mean)
            dark_frac = float((real_gray[cy0:cy1, cx0:cx1][m_full] < ring_mean - 20.0).mean())
        else:
            lum_diff = 10.0
            lum_delta_full = 5.0
            dark_frac = 0.0

        # 5. Gradient centroid displacement & local ZNCC for small-change / shift detection
        inner_box = (
            cv2.erode((stencil_map[cy0:cy1, cx0:cx1] > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        )
        yy, xx = np.mgrid[cy0:cy1, cx0:cx1]
        wc = cad_mag[cy0:cy1, cx0:cx1] * inner_box
        wr = real_mag[cy0:cy1, cx0:cx1] * inner_box
        if float(wc.sum()) > 10.0 and float(wr.sum()) > 10.0:
            c_cx = float((xx * wc).sum() / wc.sum())
            c_cy = float((yy * wc).sum() / wc.sum())
            r_cx = float((xx * wr).sum() / wr.sum())
            r_cy = float((yy * wr).sum() / wr.sum())
            grad_shift_px = float(np.hypot(r_cx - c_cx, r_cy - c_cy))
        else:
            grad_shift_px = 0.0

        ci = cad_gray[cy0:cy1, cx0:cx1][m_full]
        ri = real_gray[cy0:cy1, cx0:cx1][m_full]
        zncc = float(
            ((ci - ci.mean()) / (ci.std() + 1e-6) * (ri - ri.mean()) / (ri.std() + 1e-6)).mean()
        )

        raw_metrics.append(
            {
                "g_cos": g_cos,
                "core_g85": core_g85,
                "cad_g85": cad_g85,
                "core_std": core_std,
                "top2_frac": top2_frac,
                "lum_diff": lum_diff,
                "lum_delta_full": lum_delta_full,
                "dark_frac": dark_frac,
                "grad_shift_px": grad_shift_px,
                "zncc": zncc,
            }
        )

    dino_sims = _compute_dino_similarities(cad_crops, real_crops, cfg)

    results: list[PartInspection] = []
    for part, m, dino_sim in zip(visible_parts, raw_metrics, dino_sims):
        g_cos = m["g_cos"]
        core_g85 = m["core_g85"]
        core_std = m["core_std"]
        top2_frac = m["top2_frac"]
        lum_diff = m["lum_diff"]

        is_large_structure = part.area_px >= 100_000

        if is_large_structure:
            # Large structural housings/plates are judged by perimeter geometry + DINOv2 match
            s_grad = _clip01((g_cos - 0.15) / 0.35)
            s_dino = _clip01((dino_sim - 0.15) / 0.45)
            score = 0.62 * s_grad + 0.38 * s_dino
            reason = (
                f"Structural boundary alignment (grad_corr={g_cos:.2f}, DINOv2={dino_sim:.2f})."
            )
        else:
            s_grad = _clip01((g_cos - 0.15) / 0.35)
            s_core_g = _clip01(core_g85 / 30.0)
            s_core_std = _clip01(core_std / 18.0)
            s_dino = _clip01((dino_sim - 0.10) / 0.35)
            s_natural = _clip01((0.78 - top2_frac) / 0.35)

            score = (
                0.30 * s_grad
                + 0.25 * s_core_g
                + 0.20 * s_core_std
                + 0.15 * s_dino
                + 0.10 * s_natural
            )

            reasons: list[str] = []
            # Physical absence gates for edge cases
            if top2_frac > 0.80:
                score *= 0.25
                reasons.append(
                    f"Flat/quantized fill detected inside part core (top2={top2_frac:.2f})"
                )
            elif core_g85 < 14.0 and g_cos < 0.34:
                score *= 0.35
                reasons.append(
                    f"Empty cavity/surface without 3D hardware edges (core_grad={core_g85:.1f}, grad_corr={g_cos:.2f})"
                )

            if not reasons:
                if score >= cfg.presence_threshold:
                    reasons.append(
                        f"Consistent 3D hardware edges & core texture (grad_corr={g_cos:.2f}, core_grad={core_g85:.1f}, DINOv2={dino_sim:.2f})"
                    )
                else:
                    reasons.append(
                        f"Insufficient structural match in Real image (grad_corr={g_cos:.2f}, core_grad={core_g85:.1f})"
                    )
            reason = "; ".join(reasons) + "."

        score = _clip01(score)
        lum_delta_full = m["lum_delta_full"]
        dark_frac = m["dark_frac"]
        grad_shift_px = m["grad_shift_px"]
        zncc = m["zncc"]

        # Small-change / displacement anomaly score for physically present hardware parts
        anomaly_score = 0.0
        is_shifted = False
        if not is_large_structure and score >= cfg.presence_threshold and part.area_px >= 8_000:
            a_dino = _clip01((0.30 - dino_sim) / 0.12)
            halo_weight = 1.0 if lum_delta_full < 0.0 else 0.35
            a_halo = _clip01((dark_frac - 0.18) / 0.12) * halo_weight
            shift_gate = 1.0 if a_dino > 0.10 else 0.35
            a_shift = (
                _clip01((grad_shift_px - 22.0) / 15.0)
                * _clip01((-zncc - 0.105) / 0.035)
                * shift_gate
            )
            anomaly_score = _clip01(max(0.55 * a_dino + 0.45 * a_halo, 0.50 * a_dino + 0.50 * a_shift))
            if anomaly_score >= cfg.shift_anomaly_threshold:
                is_shifted = True
                reason = (
                    f"Present but altered/displaced vs. CAD nominal "
                    f"(shift={grad_shift_px:.1f}px, DINOv2={dino_sim:.2f}, lum_delta={lum_delta_full:+.1f})."
                )

        if score < cfg.presence_threshold:
            status = "absent"
        elif is_shifted:
            status = "shifted"
        else:
            status = "present"
        confidence = _clip01(0.50 + abs(score - cfg.presence_threshold) * 1.0)

        results.append(
            PartInspection(
                stencil_value=part.stencil_value,
                name=part.name,
                status=status,
                confidence=round(confidence, 4),
                presence_score=round(score, 4),
                area_px=part.area_px,
                bbox_xyxy=part.bbox_xyxy,
                centroid_xy=(round(part.centroid_xy[0], 1), round(part.centroid_xy[1], 1)),
                signals=PartSignals(
                    dino_similarity=round(dino_sim, 4),
                    gradient_correlation=round(_clip01(g_cos), 4),
                    interior_energy_ratio=round(_clip01(core_g85 / 60.0), 4),
                    surface_contrast=round(_clip01(lum_diff / 35.0), 4),
                    interior_texture_std=round(core_std, 2),
                    structural_score=round(score, 4),
                    gradient_shift_px=round(grad_shift_px, 1),
                    anomaly_score=round(anomaly_score, 4),
                ),
                reason=reason,
            )
        )

    return results
