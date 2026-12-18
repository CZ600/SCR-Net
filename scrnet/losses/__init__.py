"""Loss functions of SCR-Net."""

from .cldice import SoftClDiceLoss, soft_skeletonize
from .compound import SCRNetV2Loss

__all__ = ["SoftClDiceLoss", "soft_skeletonize", "SCRNetV2Loss"]
