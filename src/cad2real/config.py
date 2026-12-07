"""Configuration settings for CAD2Real Inspector."""

from dataclasses import dataclass, field
from pathlib import Path
import torch


def get_default_device() -> str:
    """Return the fastest available PyTorch device."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass(slots=True)
class PipelineConfig:
    """Tunable parameters for CAD-to-Real alignment and part presence scoring."""

    # Mask visibility filtering (separates real visible parts from 1px Z-fighting bleed)
    min_largest_cc_area: int = 500
    min_largest_cc_ratio: float = 0.35
    component_keep_ratio: float = 0.10
    min_component_area: int = 200

    # Alignment parameters
    align_target_width: int = 768
    loftr_target_width: int = 640
    ecc_iterations: int = 300
    ecc_eps: float = 1e-5
    use_loftr: bool = True

    # Foundation feature model
    use_dinov2: bool = True
    dinov2_model_name: str = "vit_small_patch14_dinov2.lvd142m"
    device: str = field(default_factory=get_default_device)

    # Decision thresholds on calibrated [0, 1] scores
    presence_threshold: float = 0.50
    shift_anomaly_threshold: float = 0.55

    # Paths
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
