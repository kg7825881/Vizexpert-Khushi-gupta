"""Typed Pydantic schemas for inspection requests, reports, and API responses."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


PartStatus = Literal["present", "shifted", "absent", "occluded"]


class PartSignals(BaseModel):
    """Multi-signal diagnostic scores used to decide presence vs. shift vs. absence."""

    dino_similarity: float = Field(..., description="Cosine similarity of DINOv2 structural embeddings (0-1).")
    gradient_correlation: float = Field(..., description="CAD vs. Real gradient magnitude alignment (0-1).")
    interior_energy_ratio: float = Field(..., description="Interior gradient energy relative to local CAD reference.")
    surface_contrast: float = Field(..., description="LAB color/luminance contrast vs. surrounding parent plate.")
    interior_texture_std: float = Field(..., description="Intensity std-dev inside eroded part core.")
    structural_score: float = Field(..., description="Fused calibrated presence score (0-1).")
    gradient_shift_px: float = Field(0.0, description="CAD vs. Real gradient centroid displacement in pixels.")
    anomaly_score: float = Field(0.0, description="Displacement/alteration anomaly score for small-change detection (0-1).")


class PartInspection(BaseModel):
    """Inspection result for a single visible CAD part."""

    stencil_value: int
    name: str
    status: PartStatus
    confidence: float = Field(..., ge=0.0, le=1.0)
    presence_score: float = Field(..., ge=0.0, le=1.0)
    area_px: int
    bbox_xyxy: tuple[int, int, int, int]
    centroid_xy: tuple[float, float]
    signals: PartSignals
    reason: str


class OccludedPart(BaseModel):
    """Part listed in JSON that is occluded or only appears as sub-pixel Z-fighting bleed."""

    stencil_value: int
    name: str
    raw_pixels: int
    largest_cc_pixels: int
    reason: str


class AlignmentResult(BaseModel):
    """Geometric CAD-to-Real registration telemetry."""

    method: str
    correlation: float
    inliers: int
    scale_x: float
    scale_y: float
    rotation_deg: float
    shift_x_px: float
    shift_y_px: float
    edge_recall_before: float
    edge_recall_after: float
    matrix_3x3: list[list[float]]


class InspectionSummary(BaseModel):
    """High-level assembly completeness summary."""

    total_in_json: int
    inspectable_parts: int
    present_count: int
    shifted_count: int = 0
    absent_count: int
    occluded_count: int
    completeness_pct: float


class InspectionReport(BaseModel):
    """Complete output report for a CAD-to-Real inspection run."""

    case_id: str
    case_title: str
    image_width: int
    image_height: int
    alignment: AlignmentResult
    summary: InspectionSummary
    parts: list[PartInspection]
    occluded_parts: list[OccludedPart]
    elapsed_ms: float
    artifacts: dict[str, str] = Field(default_factory=dict)


class CaseInfo(BaseModel):
    """Metadata describing a preloaded dataset sample."""

    case_id: str
    title: str
    description: str
    real_image: str
    cad_image: str
    mask_image: str
    json_file: str
