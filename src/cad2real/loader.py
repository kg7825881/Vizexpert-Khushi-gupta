"""Dataset discovery, mask extraction, and Z-fighting visibility filtering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

from cad2real.config import PipelineConfig
from cad2real.schemas import CaseInfo, OccludedPart


@dataclass(slots=True)
class VisiblePartMask:
    """Cleaned binary mask and geometry for a single visible CAD part."""

    stencil_value: int
    name: str
    mask: np.ndarray  # uint8 binary (0/1) full-resolution mask
    area_px: int
    bbox_xyxy: tuple[int, int, int, int]
    centroid_xy: tuple[float, float]


@dataclass(slots=True)
class LoadedCase:
    """All images and parsed part masks for an inspection run."""

    case_id: str
    case_title: str
    cad_bgr: np.ndarray
    real_bgr: np.ndarray
    stencil_map: np.ndarray
    total_in_json: int
    visible_parts: list[VisiblePartMask]
    occluded_parts: list[OccludedPart]


def extract_stencil_channel(mask_raw: np.ndarray) -> np.ndarray:
    """Extract the 2D stencil ID array regardless of grayscale or BGR channel encoding.

    Many CAD stencil renderers encode StencilValue solely in the Red channel (ch=2 in BGR)
    while leaving Blue/Green zeroed; standard masks encode identical values across channels.
    """
    if mask_raw.ndim == 2:
        return mask_raw
    # Check if channels differ; pick the channel carrying the richest stencil encoding.
    best_ch = 2
    best_unique = -1
    for ch in (2, 1, 0):
        u = int(np.unique(mask_raw[:, :, ch]).size)
        if u > best_unique:
            best_unique = u
            best_ch = ch
    return mask_raw[:, :, best_ch]


def parse_part_map(json_path: Path) -> dict[int, str]:
    """Parse `<name>_PartNamesToPixelMap.json` / `0000.json` into {stencil_val: name}."""
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict):
        # Supports {"Mask_00_00.bmp": [{"Name": ..., "StencilValue": ...}, ...]}
        first_val = next(iter(payload.values()), [])
        if isinstance(first_val, list):
            return {
                int(item["StencilValue"]): str(item["Name"])
                for item in first_val
                if "StencilValue" in item and "Name" in item
            }
        # Also supports flat {"part_name": 1} or {"1": "part_name"}
        out: dict[int, str] = {}
        for k, v in payload.items():
            if isinstance(v, int):
                out[v] = str(k)
            elif str(k).isdigit():
                out[int(k)] = str(v)
        return out

    if isinstance(payload, list):
        return {
            int(item["StencilValue"]): str(item["Name"])
            for item in payload
            if "StencilValue" in item and "Name" in item
        }
    raise ValueError(f"Unsupported JSON part map schema in {json_path}")


def extract_visible_and_occluded_parts(
    stencil_map: np.ndarray,
    part_map: dict[int, str],
    cfg: PipelineConfig,
) -> tuple[list[VisiblePartMask], list[OccludedPart]]:
    """Separate contiguous visible CAD parts from occluded / Z-fighting sliver artifacts."""
    visible: list[VisiblePartMask] = []
    occluded: list[OccludedPart] = []

    for stencil_val, name in sorted(part_map.items(), key=lambda kv: kv[0]):
        raw_bin = (stencil_map == stencil_val).astype(np.uint8)
        raw_px = int(raw_bin.sum())
        if raw_px == 0:
            occluded.append(
                OccludedPart(
                    stencil_value=stencil_val,
                    name=name,
                    raw_pixels=0,
                    largest_cc_pixels=0,
                    reason="Zero visible pixels in CAD stencil mask (back-facing or fully occluded).",
                )
            )
            continue

        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(raw_bin)
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max()) if len(areas) > 0 else 0
        ratio = max_area / max(1, raw_px)

        if max_area < cfg.min_largest_cc_area or ratio < cfg.min_largest_cc_ratio:
            occluded.append(
                OccludedPart(
                    stencil_value=stencil_val,
                    name=name,
                    raw_pixels=raw_px,
                    largest_cc_pixels=max_area,
                    reason=(
                        f"Sub-pixel/fragmented Z-fighting bleed behind occluding geometry "
                        f"(largest CC={max_area}px, cohesion={ratio:.2f})."
                    ),
                )
            )
            continue

        # Keep only coherent components to strip stray 1px edge bleed
        clean_mask = np.zeros_like(raw_bin)
        keep_thresh = max(cfg.min_component_area, int(cfg.component_keep_ratio * max_area))
        for cc_idx in range(1, n_cc):
            if int(stats[cc_idx, cv2.CC_STAT_AREA]) >= keep_thresh:
                clean_mask[labels == cc_idx] = 1

        ys, xs = np.where(clean_mask > 0)
        area_px = int(ys.size)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        centroid = (float(xs.mean()), float(ys.mean()))

        visible.append(
            VisiblePartMask(
                stencil_value=stencil_val,
                name=name,
                mask=clean_mask,
                area_px=area_px,
                bbox_xyxy=bbox,
                centroid_xy=centroid,
            )
        )

    return visible, occluded


def discover_cases(data_dir: Path) -> list[CaseInfo]:
    """Return all built-in benchmark cases found under `data_dir`."""
    cases: list[CaseInfo] = []
    if (data_dir / "FG_00.png").exists():
        variants = [
            ("case1_clean", "Case 1 — Full Assembly (Baseline)", "All front bolts, washers, and box hardware present.", "BG_00.png"),
            ("case1_test1", "Case 1 — TestImage (Missing Top-Right Bolt & Washer)", "Top-right M10 bolt and washer removed from physical assembly.", "BG_00_TestImage.png"),
            ("case1_test2", "Case 1 — TestImage2 (Displaced Top-Right Bolt & Washer)", "Top-right bolt/washer shifted from nominal CAD coordinates.", "BG_00_TestImage2.png"),
            ("case1_test3", "Case 1 — TestImage3 (Occluded/Damaged Top-Left Bolt Head)", "Top-left bolt head degraded/masked while washer remains.", "BG_00_TestImage3.png"),
        ]
        for cid, title, desc, real_name in variants:
            if (data_dir / real_name).exists():
                cases.append(
                    CaseInfo(
                        case_id=cid,
                        title=title,
                        description=desc,
                        real_image=str(data_dir / real_name),
                        cad_image=str(data_dir / "FG_00.png"),
                        mask_image=str(data_dir / "Mask_00_00.bmp"),
                        json_file=str(data_dir / "0000.json"),
                    )
                )

    tc2 = data_dir / "TestCase2"
    if (tc2 / "FG_00.png").exists() and (tc2 / "BG_00.png").exists():
        cases.append(
            CaseInfo(
                case_id="case2_sidecover",
                title="Case 2 — Side Cover (Missing Top 2 M8 Bolts)",
                description="Pink/grey side cover sub-assembly with top two M8 bolts absent (empty mounting holes).",
                real_image=str(tc2 / "BG_00.png"),
                cad_image=str(tc2 / "FG_00.png"),
                mask_image=str(tc2 / "Mask_00_00.bmp"),
                json_file=str(tc2 / "0000.json"),
            )
        )
    return cases


def load_case_from_paths(
    case_id: str,
    case_title: str,
    cad_path: Path,
    real_path: Path,
    mask_path: Path,
    json_path: Path,
    cfg: PipelineConfig,
) -> LoadedCase:
    """Load images, decode stencil masks, and filter visible vs. occluded parts."""
    cad_bgr = cv2.imread(str(cad_path), cv2.IMREAD_COLOR)
    real_bgr = cv2.imread(str(real_path), cv2.IMREAD_COLOR)
    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if cad_bgr is None:
        raise FileNotFoundError(f"Failed to read CAD image: {cad_path}")
    if real_bgr is None:
        raise FileNotFoundError(f"Failed to read Real image: {real_path}")
    if mask_raw is None:
        raise FileNotFoundError(f"Failed to read Mask image: {mask_path}")

    # Ensure Mask matches CAD spatial resolution
    if mask_raw.shape[:2] != cad_bgr.shape[:2]:
        mask_raw = cv2.resize(
            mask_raw,
            (cad_bgr.shape[1], cad_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    stencil_map = extract_stencil_channel(mask_raw)
    part_map = parse_part_map(json_path)
    visible, occluded = extract_visible_and_occluded_parts(stencil_map, part_map, cfg)

    return LoadedCase(
        case_id=case_id,
        case_title=case_title,
        cad_bgr=cad_bgr,
        real_bgr=real_bgr,
        stencil_map=stencil_map,
        total_in_json=len(part_map),
        visible_parts=visible,
        occluded_parts=occluded,
    )
