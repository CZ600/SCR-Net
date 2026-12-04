"""Checkpoint I/O for SCR-Net.

A training checkpoint stores everything that is *trained* — the DoRA tensors, the
spatial prior, the interaction blocks, SCP, the decoder and BRR — plus the
buffers (BatchNorm statistics, RoPE periods, …). The frozen DINOv3 backbone is
never written: it is restored from the DINOv3 release weights whenever the model
is built, which keeps a checkpoint at roughly the size of the trainable part.

Checkpoints written by the original research code base use different tensor
names (``dinounet.encoder.dinov3_adapter.*``, ``postprocessor.*``, …). They are
accepted as they are: :func:`remap_legacy_key` translates them on the fly.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn

from .models import SCRNet, SCRNetConfig, build_scrnet

logger = logging.getLogger("scrnet")

CHECKPOINT_FORMAT = "scrnet"

# Tensor names that only the research code base produced. The two context adapters
# keep their names in both formats, so they are no evidence of a legacy file.
_LEGACY_PREFIXES = ("dinounet.", "postprocessor.", "encoder.", "decoder.")


# --------------------------------------------------------------------------- saving
def trainable_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Trained parameters plus persistent buffers, i.e. the model state without the
    frozen DINOv3 tensors."""
    frozen = {name for name, parameter in model.named_parameters() if not parameter.requires_grad}
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if key not in frozen
    }


def save_checkpoint(path: str, model: SCRNet, model_config: SCRNetConfig, **metadata: Any) -> None:
    """Write a checkpoint: trained weights, the model config and free ``metadata``
    (epoch, optimizer/scheduler state, metrics, …)."""
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model_config": model_config.to_dict(),
        "model_state_dict": trainable_state_dict(model),
        **metadata,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(payload, path)


# -------------------------------------------------------------------------- loading
def remap_legacy_key(key: str) -> Optional[str]:
    """Translate a tensor name of the research code base to the SCR-Net name.

    Returns ``None`` for redundant tensors that no longer exist: the decoder of the
    old code registered the encoder (and each of its blocks) a second time, which
    duplicated whole parameter groups under ``decoder.encoder.*`` and
    ``*.all_modules.*`` in full state dicts.
    """
    key = key.replace("_orig_mod.", "")  # torch.compile wrapper

    if key.startswith("postprocessor."):
        key = "brr." + key[len("postprocessor."):]
        return key.replace("brr.region_growing.conv3.", "brr.region_growing.update.")
    if key.startswith(("decoder_context_adapter.", "skip_context_adapter.")):
        return key

    # The segmenter sat at the top level without the refinement wrapper and under
    # `dinounet.` with it.
    if key.startswith("dinounet."):
        key = key[len("dinounet."):]
    if key.startswith("decoder.encoder."):
        return None
    key = "segmenter." + key
    if key.startswith("segmenter.decoder.seg_layers."):
        # The old decoder built one classifier per stage (deep supervision) and only
        # ever used the last one, which is the single classifier kept here.
        if key.startswith("segmenter.decoder.seg_layers.2."):
            return "segmenter.decoder.seg_layer." + key[len("segmenter.decoder.seg_layers.2."):]
        return None
    for old, new in (
        ("segmenter.encoder.dinov3_adapter.", "segmenter.encoder.adapter."),
        ("segmenter.encoder.scp_v2.", "segmenter.encoder.scp."),
        ("segmenter.encoder.projs.", "segmenter.encoder.projection."),
    ):
        if key.startswith(old):
            key = new + key[len(old):]
            break
    key = key.replace(".learnable_query_", ".query_")
    if ".all_modules." in key:
        return None
    return key


def is_legacy_state_dict(state_dict: Iterable[str]) -> bool:
    return any(key.startswith(_LEGACY_PREFIXES) for key in state_dict)


def remap_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Bring any supported state dict to SCR-Net tensor names."""
    if not is_legacy_state_dict(state_dict):
        return state_dict
    remapped = {}
    for key, value in state_dict.items():
        new_key = remap_legacy_key(key)
        if new_key is None:
            continue
        if new_key in remapped and remapped[new_key].data_ptr() != value.data_ptr():
            raise RuntimeError(f"Legacy key {key!r} collides with an already mapped tensor {new_key!r}")
        remapped[new_key] = value
    return remapped


def load_weights(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> Dict[str, List[str]]:
    """Load ``state_dict`` into ``model``.

    Tensors of the frozen DINOv3 backbone may be absent (they come from the
    release weights). Any other missing tensor, or a shape mismatch, is an error.

    Returns:
        A dict with the lists ``loaded``, ``restored_from_dinov3`` (absent from the
        checkpoint and taken from the release weights) and ``ignored`` (present in
        the checkpoint but not in the model, e.g. unused classifiers).
    """
    model_state = model.state_dict()
    frozen = {name for name, parameter in model.named_parameters() if not parameter.requires_grad}

    matched: Dict[str, torch.Tensor] = {}
    ignored: List[str] = []
    mismatched: List[str] = []
    for key, value in state_dict.items():
        value = value.cpu()
        if key not in model_state:
            ignored.append(key)
        elif tuple(model_state[key].shape) != tuple(value.shape):
            mismatched.append(f"{key}: checkpoint {tuple(value.shape)} vs model {tuple(model_state[key].shape)}")
        else:
            matched[key] = value

    missing = sorted(set(model_state) - set(matched))
    broken = [key for key in missing if key not in frozen]
    if mismatched or broken:
        details = [f"shape mismatch: {m}" for m in mismatched[:5]] + [f"missing: {m}" for m in broken[:5]]
        raise RuntimeError(
            "The checkpoint does not fit the model configuration:\n  " + "\n  ".join(details)
        )

    model.load_state_dict(matched, strict=False)
    report = {
        "loaded": sorted(matched),
        "restored_from_dinov3": missing,
        "ignored": sorted(ignored),
    }
    logger.info(
        "Loaded %d tensors from the checkpoint (%d frozen DINOv3 tensors come from the release weights, %d ignored).",
        len(matched),
        len(missing),
        len(ignored),
    )
    return report


def read_checkpoint(path: str) -> Dict[str, Any]:
    """Read a checkpoint file (or a bare state dict) from disk."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Checkpoints holding non-tensor Python objects need the unrestricted loader.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint {path} is not a dictionary")
    return checkpoint


def state_dict_of(checkpoint: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    for key in ("model_state_dict", "state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict) and value and all(isinstance(v, torch.Tensor) for v in value.values()):
            return value
    if all(isinstance(v, torch.Tensor) for v in checkpoint.values()) and checkpoint:
        return checkpoint  # bare state dict
    raise KeyError(f"Checkpoint has no model weights (looked for 'model_state_dict', 'state_dict', 'model')")


def restore_from_checkpoint(model: nn.Module, checkpoint: Dict[str, Any]) -> Dict[str, List[str]]:
    """Load the weights stored in ``checkpoint`` into ``model`` (see :func:`load_weights`)."""
    return load_weights(model, remap_state_dict(state_dict_of(checkpoint)))


def model_config_from_checkpoint(checkpoint: Dict[str, Any]) -> SCRNetConfig:
    """Recover the model configuration stored in a checkpoint."""
    if isinstance(checkpoint.get("model_config"), dict):
        return SCRNetConfig.from_dict(checkpoint["model_config"])
    if isinstance(checkpoint.get("model_info"), dict):
        return SCRNetConfig.from_legacy_model_info(checkpoint["model_info"])
    raise ValueError(
        "The checkpoint carries no model configuration ('model_config' / 'model_info'). "
        "Build the model yourself with scrnet.build_scrnet and call scrnet.load_weights."
    )


def load_scrnet(
    checkpoint_path: str,
    dinov3_path: Optional[str] = None,
    *,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[SCRNet, Dict[str, Any]]:
    """Build SCR-Net and restore a checkpoint.

    Args:
        checkpoint_path: checkpoint written by :func:`save_checkpoint` or by the
            original research code base.
        dinov3_path: local DINOv3 release weights for the frozen backbone. Falls
            back to the path recorded in the checkpoint when it still exists.
        config_overrides: optional ``SCRNetConfig`` fields to override (e.g.
            ``morph_iterations``); use deliberately, inference then differs from
            the trained configuration.

    Returns:
        ``(model, checkpoint)`` with the model in eval mode and BRR active.
    """
    checkpoint = read_checkpoint(checkpoint_path)
    config = model_config_from_checkpoint(checkpoint)
    if config_overrides:
        config = SCRNetConfig.from_dict({**config.to_dict(), **config_overrides})

    recorded = checkpoint.get("dinov3_path") or checkpoint.get("model_path")
    weights_path = dinov3_path or (recorded if recorded and os.path.isfile(recorded) else None)
    if weights_path is None:
        raise ValueError(
            "The DINOv3 backbone weights are required to rebuild the model (they are not part of the "
            f"checkpoint). Recorded path {recorded!r} is not readable here; pass dinov3_path."
        )

    model = build_scrnet(config, weights_path)
    restore_from_checkpoint(model, checkpoint)
    model.set_refinement_active(config.use_refinement)
    model.eval()
    return model, checkpoint
