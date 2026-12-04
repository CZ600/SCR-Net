"""Training loop of SCR-Net.

Two-stage schedule: epochs ``0 .. refinement_start_epoch - 1`` optimise the coarse
segmenter only; from ``refinement_start_epoch`` on, BRR joins the objective and
gradients flow through the whole network while the DINOv3 backbone stays frozen.
"""

from __future__ import annotations

import contextlib
import logging
import os
import random
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn, optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .. import __version__
from ..data import DataLoaders, create_dataloaders
from ..metrics import compute_topology_metrics_batch
from ..models import SCRNet, build_scrnet
from ..weights import read_checkpoint, restore_from_checkpoint, save_checkpoint
from .config import TrainConfig

WARMUP_START_FACTOR = 0.1  # the warm-up starts at 0.1 x learning_rate
MAX_GRAD_NORM = 1.0
TENSORBOARD_KEYS = ("dice", "iou", "precision", "accuracy", "connectivity", "apls", "topo_f1", "betti0_error")


def foreground_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    """Road Dice / IoU / precision and pixel accuracy of the arg-max prediction of one batch."""
    pred = logits.argmax(dim=1) > 0
    gt = labels.squeeze(1) > 0
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    return {
        "dice": 1.0 if tp + fp + fn == 0 else 2.0 * tp / (2 * tp + fp + fn),
        "iou": 1.0 if tp + fp + fn == 0 else tp / (tp + fp + fn),
        "precision": 1.0 if tp + fp == 0 else tp / (tp + fp),
        "accuracy": float((pred == gt).float().mean()),
    }


def setup_logging(log_file: str) -> logging.Logger:
    """Log to the console and to ``log_file``; silence the verbose DINOv3 logger."""
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger("scrnet")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    for handler in (logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    logging.getLogger("dinov3").setLevel(logging.WARNING)
    return logger


class Trainer:
    """Trains one :class:`~scrnet.SCRNet` according to a :class:`TrainConfig`."""

    def __init__(self, config: TrainConfig):
        self.config = config
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else torch.device(config.device)
        )
        self.checkpoint_dir = os.path.join(config.output_dir, "checkpoints")
        self.log_root = config.log_dir or os.path.join(config.output_dir, "logs")
        self.logger = setup_logging(os.path.join(self.log_root, "train.log"))
        self.amp_dtype = self._resolve_amp_dtype()

        self.model: Optional[SCRNet] = None
        self.data: Optional[DataLoaders] = None
        self.optimizer: Optional[optim.AdamW] = None
        self.scheduler = None
        self.scaler: Optional[torch.amp.GradScaler] = None
        self.seg_criterion: Optional[nn.Module] = None
        self.writer: Optional[SummaryWriter] = None
        self.best: Dict[str, float] = {"iou": 0.0, "dice": 0.0, "loss": float("inf"), "epoch": -1}
        self._nonfinite_steps = 0

        self.logger.info("SCR-Net %s | device: %s | mixed precision: %s", __version__, self.device, config.amp)

    # ------------------------------------------------------------------ setup
    def _resolve_amp_dtype(self) -> Optional[torch.dtype]:
        if self.config.amp == "fp32":
            return None
        if self.device.type != "cuda":
            self.logger.warning("Mixed precision needs CUDA; training in float32.")
            return None
        if self.config.amp == "bf16":
            if not torch.cuda.is_bf16_supported():
                self.logger.warning("This GPU does not support bf16; training in float32.")
                return None
            return torch.bfloat16
        return torch.float16

    def _autocast(self):
        if self.amp_dtype is not None:
            return torch.autocast(device_type="cuda", dtype=self.amp_dtype)
        return contextlib.nullcontext()

    def _seed(self) -> None:
        if self.config.seed is not None:
            random.seed(self.config.seed)
            np.random.seed(self.config.seed)
            torch.manual_seed(self.config.seed)
            torch.cuda.manual_seed_all(self.config.seed)

    def _build_model(self) -> None:
        config = self.config
        torch.backends.cudnn.benchmark = config.cudnn_benchmark and self.device.type == "cuda"
        if self.amp_dtype is not None:  # TF32 speeds up the float32 parts of the autocast regions
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.model = build_scrnet(config.model, config.dinov3_path)
        self.model.refinement_loss_weight = config.refinement_loss_weight
        self.model.seg_dice_weight = config.seg_dice_weight
        self.model.to(self.device)
        self.focal_alpha = torch.tensor(config.brr_focal_alpha, device=self.device)

    def _build_optimizer(self) -> None:
        config = self.config
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("The model has no trainable parameters.")
        self.optimizer = optim.AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay, betas=(0.9, 0.999))
        self.seg_criterion = nn.CrossEntropyLoss(weight=self.data.class_weights.to(self.device))
        self.scaler = torch.amp.GradScaler("cuda") if self.amp_dtype == torch.float16 else None

        warmup = config.warmup_epochs
        if warmup >= config.num_epochs:  # only happens on very short runs
            self.logger.warning(
                "warmup_epochs (%d) leaves no room for the cosine decay; clipped to %d (%d epochs in total).",
                warmup, max(0, config.num_epochs - 1), config.num_epochs,
            )
            warmup = max(0, config.num_epochs - 1)
        cosine = CosineAnnealingLR(self.optimizer, T_max=max(1, config.num_epochs - warmup), eta_min=config.min_learning_rate)
        if warmup > 0:
            linear = LinearLR(self.optimizer, start_factor=WARMUP_START_FACTOR, end_factor=1.0, total_iters=warmup)
            self.scheduler = SequentialLR(self.optimizer, schedulers=[linear, cosine], milestones=[warmup])
        else:
            self.scheduler = cosine

    # --------------------------------------------------------------- resume
    def _first_epoch(self) -> int:
        """Return the first epoch to run, resuming from ``latest.pth`` when configured to."""
        latest = os.path.join(self.checkpoint_dir, "latest.pth")
        if self.config.resume != "auto" or not os.path.isfile(latest):
            return 0

        checkpoint = read_checkpoint(latest)
        stored = checkpoint.get("model_config")
        if stored is not None and stored != self.config.model.to_dict():
            raise RuntimeError(
                f"{latest} was trained with a different model configuration ({stored}); "
                "use resume: none or another output_dir."
            )
        restore_from_checkpoint(self.model, checkpoint)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        try:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            # The schedule was changed between the two runs: replay the configured one.
            self.logger.warning(
                "Scheduler state not restored (%s: %s); replaying the configured schedule up to epoch %d.",
                type(error).__name__, error, start_epoch,
            )
            for _ in range(start_epoch):
                self.scheduler.step()
        if self.scaler is not None and checkpoint.get("scaler_state_dict"):
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.best = checkpoint.get("best", self.best)
        self.logger.info(
            "Resumed from %s: %d/%d epochs done, best validation road IoU %.4f, learning rate %.2e",
            latest, start_epoch, self.config.num_epochs, self.best["iou"], self.scheduler.get_last_lr()[0],
        )
        return start_epoch

    # ---------------------------------------------------------------- epochs
    def _backward(self, loss: torch.Tensor, step: int) -> None:
        """Accumulate gradients; step the optimiser every ``gradient_accumulation_steps`` batches."""
        scaled_loss = loss / self.config.gradient_accumulation_steps
        if self.scaler is not None:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        if (step + 1) % self.config.gradient_accumulation_steps:
            return

        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), MAX_GRAD_NORM)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif torch.isfinite(grad_norm):
            self.optimizer.step()
        else:
            # Without a GradScaler nothing repairs NaN/Inf gradients: skip the step.
            self._nonfinite_steps += 1
            if self._nonfinite_steps <= 20:
                self.logger.warning("Non-finite gradient norm %.4g; optimiser step skipped.", grad_norm)
        self.optimizer.zero_grad(set_to_none=True)

    def _run_epoch(self, epoch: int, train: bool) -> Dict[str, float]:
        """One pass over the training or validation split; returns the mean of every metric."""
        loader = self.data.train if train else self.data.val
        self.model.train(train)
        self.model.set_refinement_active(epoch >= self.config.refinement_start_epoch)
        with_topology = not train and self.config.val_topology_interval > 0 and (epoch + 1) % self.config.val_topology_interval == 0

        sums: Dict[str, float] = {}
        pred_masks: List[np.ndarray] = []
        gt_masks: List[np.ndarray] = []
        if train:
            self.optimizer.zero_grad(set_to_none=True)

        progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{self.config.num_epochs}" if train else "Validation", dynamic_ncols=True, mininterval=0.2)
        for step, batch in enumerate(progress):
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            with torch.set_grad_enabled(train), self._autocast():
                config = self.config
                loss, parts, logits = self.model.compute_loss(
                    images,
                    labels,
                    self.seg_criterion,
                    brr_focal_alpha=self.focal_alpha,
                    brr_focal_gamma=config.brr_focal_gamma,
                    brr_weight_focal=config.brr_weight_focal,
                    brr_weight_dice=config.brr_weight_dice,
                    brr_weight_boundary=config.brr_weight_boundary,
                )
            if train:
                self._backward(loss, step)

            # Metrics run outside autocast on detached float32 logits.
            batch_metrics = foreground_metrics(logits, labels)
            batch_metrics.update({f"loss_{key}": value for key, value in parts.items()})
            for key, value in batch_metrics.items():
                sums[key] = sums.get(key, 0.0) + value

            if train and step % self.config.log_interval == 0:
                global_step = epoch * len(loader) + step
                for key in ("loss_total", "dice", "iou"):
                    self.writer.add_scalar(f"Train/step_{key[5:] if key.startswith('loss_') else key}", batch_metrics[key], global_step)
                self.writer.add_scalar("Train/step_learning_rate", self.scheduler.get_last_lr()[0], global_step)
            if with_topology:
                pred_masks.extend(logits.argmax(dim=1).to(torch.uint8).cpu().numpy())
                gt_masks.extend(labels.squeeze(1).to(torch.uint8).cpu().numpy())
            progress.set_postfix(loss=f"{parts['total']:.4f}", dice=f"{batch_metrics['dice']:.3f}", iou=f"{batch_metrics['iou']:.3f}")

        metrics = {(key[len("loss_"):] if key.startswith("loss_") else key): value / len(loader) for key, value in sums.items()}
        if with_topology and pred_masks:
            self.logger.info("Validation topology metrics on %d tiles...", len(pred_masks))
            metrics.update(compute_topology_metrics_batch(pred_masks, gt_masks, compute_apls_flag=True))
        return metrics

    def _save_checkpoint(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float], is_best: bool) -> None:
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        base = dict(
            epoch=epoch,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            best=self.best,
            scrnet_version=__version__,
            train_config={key: value for key, value in self.config.to_dict().items() if key != "model"},
            dinov3_path=self.config.dinov3_path,
        )
        resume_state = dict(
            optimizer_state_dict=self.optimizer.state_dict(),
            scheduler_state_dict=self.scheduler.state_dict(),
            scaler_state_dict=self.scaler.state_dict() if self.scaler is not None else None,
        )
        save_checkpoint(os.path.join(self.checkpoint_dir, "latest.pth"), self.model, self.config.model, **base, **resume_state)
        if is_best:
            save_checkpoint(os.path.join(self.checkpoint_dir, "best.pth"), self.model, self.config.model, **base)  # inference copy
        if self.config.save_interval > 0 and (epoch + 1) % self.config.save_interval == 0:
            save_checkpoint(os.path.join(self.checkpoint_dir, f"epoch_{epoch + 1:03d}.pth"), self.model, self.config.model, **base)

    # ------------------------------------------------------------------- fit
    def fit(self) -> Dict[str, float]:
        """Train (or resume) the model; returns the best validation metrics."""
        self._seed()
        self._build_model()
        self.data = create_dataloaders(
            self.config.dataset_root,
            self.config.batch_size,
            self.config.image_size,
            self.config.num_workers,
            foreground_sampler=self.config.foreground_sampler,
            foreground_cache=os.path.join(self.config.output_dir, "foreground_ratios_cache.json"),
            max_train_samples=self.config.max_train_samples,
        )
        self.logger.info(
            "Tiles: train %d, val %d, test %d | batch %d | %s",
            self.data.sizes["train"], self.data.sizes["val"], self.data.sizes["test"],
            self.config.batch_size, "x".join(map(str, self.config.image_size)),
        )
        self._build_optimizer()
        run_name = f"{self.config.name}_{datetime.now():%Y%m%d_%H%M%S}"
        self.writer = SummaryWriter(log_dir=os.path.join(self.log_root, "tb", run_name))
        start_epoch = self._first_epoch()

        try:
            for epoch in range(start_epoch, self.config.num_epochs):
                if epoch == self.config.refinement_start_epoch and self.model.use_refinement:
                    self.logger.info("Refinement head (BRR) joins the objective from this epoch on.")
                train_metrics = self._run_epoch(epoch, train=True)
                val_metrics = self._run_epoch(epoch, train=False)
                self.scheduler.step()

                is_best = val_metrics["iou"] > self.best["iou"]
                if is_best:
                    self.best = {"iou": val_metrics["iou"], "dice": val_metrics["dice"], "loss": val_metrics["total"], "epoch": epoch}
                self._save_checkpoint(epoch, train_metrics, val_metrics, is_best)

                self.writer.add_scalar("Val/loss", val_metrics["total"], epoch)
                self.writer.add_scalar("Learning_Rate", self.scheduler.get_last_lr()[0], epoch)
                for key in TENSORBOARD_KEYS:
                    if key in val_metrics:
                        self.writer.add_scalar(f"Val/{key}", val_metrics[key], epoch)
                        if key in train_metrics:
                            self.writer.add_scalar(f"Train/{key}", train_metrics[key], epoch)

                topology = (
                    f" | val APLS {val_metrics['apls']:.4f} TOPO-F1 {val_metrics['topo_f1']:.3f} Betti-0 err {val_metrics['betti0_error']:.2f}"
                    if "apls" in val_metrics
                    else ""
                )
                self.logger.info(
                    "Epoch [%d/%d] train loss %.4f dice %.4f IoU %.4f | val loss %.4f dice %.4f IoU %.4f precision %.4f | lr %.2e%s%s",
                    epoch + 1, self.config.num_epochs,
                    train_metrics["total"], train_metrics["dice"], train_metrics["iou"],
                    val_metrics["total"], val_metrics["dice"], val_metrics["iou"], val_metrics["precision"],
                    self.scheduler.get_last_lr()[0], topology, " | best" if is_best else "",
                )
        finally:
            self.writer.close()

        self.logger.info(
            "Training done. Best validation road IoU %.4f (Dice %.4f) at epoch %d; weights: %s",
            self.best["iou"], self.best["dice"], self.best["epoch"] + 1, os.path.join(self.checkpoint_dir, "best.pth"),
        )
        return self.best
