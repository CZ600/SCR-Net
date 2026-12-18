"""SCR-Net: Scale-Conditioned Refinement Network for topology-preserving road extraction.

    from scrnet import SCRNetV2Predictor

    predictor = SCRNetV2Predictor.from_checkpoint("outputs/deepglobe/checkpoints/best.pth")
    probability, mask = predictor.predict_mask(image_rgb)   # native-size numpy arrays

Configuration: :class:`ExperimentConfig` (``load_config`` / ``save_config``).
Model: :func:`build_model` builds :class:`SCRNetV2` from a ``ModelConfig``.
Training: :class:`~scrnet.engine.trainer.SCRNetV2Trainer`, driven by ``train.py``.
"""

from .config import ExperimentConfig, load_config, save_config
from .engine.predictor import SCRNetV2Predictor
from .models import SCRNetV2, build_model

__version__ = "2.0.0"

__all__ = [
    "ExperimentConfig",
    "SCRNetV2",
    "SCRNetV2Predictor",
    "build_model",
    "load_config",
    "save_config",
    "__version__",
]
