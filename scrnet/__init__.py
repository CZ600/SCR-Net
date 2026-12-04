"""SCR-Net: Scale-Conditioned Refinement Network for topology-preserving road extraction.

    from scrnet import RoadPredictor

    predictor = RoadPredictor("outputs/scrnet/checkpoints/best.pth", dinov3_path="/weights/dinov3_vitl16.pth")
    probability, mask = predictor.predict(image_rgb)
"""

from .models import (
    BoundaryGuidedRegionRefinement,
    DoRALinear,
    HybridDoRAAdapter,
    ScaleConditionedProjection,
    SCRNet,
    SCRNetConfig,
    Segmenter,
    UNetDecoder,
    build_scrnet,
)
from .weights import load_scrnet, load_weights, read_checkpoint, save_checkpoint
from .inference import RoadPredictor, read_image_rgb, write_image

__version__ = "1.0.0"

__all__ = [
    "BoundaryGuidedRegionRefinement",
    "DoRALinear",
    "HybridDoRAAdapter",
    "RoadPredictor",
    "ScaleConditionedProjection",
    "SCRNet",
    "SCRNetConfig",
    "Segmenter",
    "UNetDecoder",
    "build_scrnet",
    "load_scrnet",
    "load_weights",
    "read_checkpoint",
    "read_image_rgb",
    "save_checkpoint",
    "write_image",
    "__version__",
]
