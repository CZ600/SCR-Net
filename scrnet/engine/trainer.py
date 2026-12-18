"""Training and validation loop of SCR-Net.

* deterministic seeding (:func:`seed_everything`);
* AdamW with three parameter groups (DoRA, the rest of the network, BRR), a
  ``dora_lr_scale`` learning rate for DoRA and no weight decay on norms, biases and
  one-dimensional parameters;
* a step-level linear warm-up followed by cosine annealing, with a separate
  schedule for BRR when a staged start (``brr_start_epoch > 0``) is used;
* a linear ramp of the BRR loss weight from 0 to 1 over ``brr_ramp_epochs``;
* validation on the EMA weights with one global confusion matrix and a
  multi-threshold sweep; ``best.pth`` keeps the epoch with the best road IoU at 0.5;
* checkpoints that embed the full :class:`~scrnet.config.ExperimentConfig`.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ExperimentConfig, save_config
from ..data.dataset import build_dataloaders
from ..losses.compound import SCRNetV2Loss
from ..models.scrnet import SCRNetV2, build_model
from .ema import ModelEMA
from .metrics import ThresholdSweepTracker


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _is_no_decay(name: str, param: torch.Tensor) -> bool:
    if param.ndim <= 1:
        return True
    lower = name.lower()
    return any(
        key in lower
        for key in (
            "bias",
            "norm",
            "bn",
            "gn",
            "level_embed",
            "scale_embed",
            "se_logits",
            "res_scale",
            "fpn_gates",
            "fusion_alpha",
            "magnitude",
        )
    )


class SCRNetV2Trainer:
    """Training and validation loop, resumed from the checkpoint requested by the config."""

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        seed_everything(cfg.train.seed)

        self.device = resolve_device(cfg.train.device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if cfg.train.cudnn_benchmark:
                torch.backends.cudnn.benchmark = True

        # Output directories
        self.output_dir = Path(cfg.train.output_dir)
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, self.output_dir / "config_resolved.yaml")

        self.logger = self._setup_logger()
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.writer = self._setup_tensorboard()

        # Data
        if cfg.data.foreground_cache_path is None:
            cfg.data.foreground_cache_path = str(self.output_dir / "foreground_ratios_cache.json")
        data_bundle = build_dataloaders(cfg.data, seed=cfg.train.seed)
        self.train_loader = data_bundle["train"]
        self.val_loader = data_bundle["val"]
        self.test_loader = data_bundle["test"]
        self.mean_fg_ratio = data_bundle["mean_foreground_ratio"]
        self.logger.info(
            f"Data loaded: train={len(data_bundle['train_dataset'])}, "
            f"val={len(data_bundle['val_dataset'])}, "
            f"mean_fg_ratio={self.mean_fg_ratio:.4%}" if self.mean_fg_ratio is not None else
            f"Data loaded: train={len(data_bundle['train_dataset'])}, val={len(data_bundle['val_dataset'])}"
        )

        # Model & Loss
        self.model: SCRNetV2 = build_model(cfg.model).to(self.device)
        summary = self.model.parameter_summary()
        self.logger.info(
            f"Model ready | total={summary['total_all']:,} | "
            f"trainable={summary['trainable']:,} (DoRA={summary['dora_trainable']:,}, "
            f"BRR={summary['brr_trainable']:,})"
        )
        self.criterion = SCRNetV2Loss(cfg.loss).to(self.device)

        # AMP settings
        self.use_amp = bool(cfg.train.amp and self.device.type == "cuda")
        self.amp_dtype = torch.bfloat16 if cfg.train.amp_dtype == "bf16" else torch.float16
        use_scaler = self.use_amp and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler(device=self.device.type, enabled=use_scaler)

        # Optimizer & Scheduler
        # The scheduler advances once per OPTIMIZER step, not once per micro-batch.
        # With gradient accumulation one optimizer step consumes `accum` batches (plus
        # the partial trailing group), so dividing here keeps total_steps / warmup /
        # the BRR schedule in units of scheduler.step() calls. Using len(loader)
        # directly would halve the cosine progress and double the warmup length
        # whenever accum > 1.
        accum = max(1, int(cfg.train.grad_accum_steps))
        self.steps_per_epoch = max(1, math.ceil(len(self.train_loader) / accum))
        self.optimizer, self.scheduler = self._build_optimizer_and_scheduler()

        # EMA
        self.ema: Optional[ModelEMA] = (
            ModelEMA(self.model, decay=cfg.train.ema_decay, warmup_steps=cfg.train.ema_warmup_steps)
            if cfg.train.use_ema
            else None
        )

        # Training state
        self.start_epoch = 0
        self.global_step = 0
        self.best_val_road_iou = -1.0
        self._brr_stage_activated = False

        # Auto-resume if requested
        self._maybe_resume()

        # torch.compile for the training forward only. The raw module is kept for
        # validation, EMA, checkpointing, and checkpoint compatibility (compiled
        # wrappers prefix state_dict keys with "_orig_mod.").
        self.train_model = self.model
        if bool(getattr(cfg.train, "compile", False)) and self.device.type == "cuda":
            mode = str(getattr(cfg.train, "compile_mode", "default") or "default")
            self.logger.info(
                f"torch.compile enabled (mode={mode}); first training step includes "
                f"~2-3 min compilation"
            )
            self.train_model = torch.compile(self.model, mode=mode)

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"scrnet.{self.cfg.name}")
        logger.setLevel(logging.INFO)
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        fh = logging.FileHandler(self.output_dir / "train.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        return logger

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        for h in list(self.logger.handlers):
            h.close()
            self.logger.removeHandler(h)

    def _setup_tensorboard(self):
        if not self.cfg.train.log_dir:
            return None
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir = Path(self.cfg.train.log_dir) / self.cfg.name
            tb_dir.mkdir(parents=True, exist_ok=True)
            return SummaryWriter(log_dir=str(tb_dir))
        except Exception:
            return None

    def _build_optimizer_and_scheduler(self):
        tcfg = self.cfg.train
        groups: Dict[str, List[nn.Parameter]] = {
            "dora_decay": [],
            "dora_no_decay": [],
            "main_decay": [],
            "main_no_decay": [],
            "brr_decay": [],
            "brr_no_decay": [],
        }

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            no_decay = _is_no_decay(name, param)
            if any(k in name for k in ("lora_A", "lora_B", "magnitude")):
                key = "dora_no_decay" if no_decay else "dora_decay"
            elif name.startswith("brr."):
                key = "brr_no_decay" if no_decay else "brr_decay"
            else:
                key = "main_no_decay" if no_decay else "main_decay"
            groups[key].append(param)

        param_groups: List[Dict[str, Any]] = []
        group_roles: List[str] = []
        spec = [
            ("dora_decay", tcfg.base_lr * tcfg.dora_lr_scale, tcfg.weight_decay, "main"),
            ("dora_no_decay", tcfg.base_lr * tcfg.dora_lr_scale, 0.0, "main"),
            ("main_decay", tcfg.base_lr, tcfg.weight_decay, "main"),
            ("main_no_decay", tcfg.base_lr, 0.0, "main"),
            ("brr_decay", tcfg.base_lr, tcfg.weight_decay, "brr"),
            ("brr_no_decay", tcfg.base_lr, 0.0, "brr"),
        ]
        for key, lr, wd, role in spec:
            if groups[key]:
                param_groups.append({"params": groups[key], "lr": lr, "weight_decay": wd, "name": key})
                group_roles.append(role)

        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999))

        total_steps = max(1, tcfg.num_epochs * self.steps_per_epoch)
        warmup_steps = max(1, tcfg.warmup_epochs * self.steps_per_epoch)
        brr_start_step = max(0, tcfg.brr_start_epoch * self.steps_per_epoch)
        brr_warmup_steps = max(1, max(tcfg.warmup_epochs, tcfg.brr_ramp_epochs) * self.steps_per_epoch)
        min_ratio = tcfg.min_lr / max(tcfg.base_lr, 1e-12)

        def _make_lr_lambda(role: str):
            def _fn(step: int) -> float:
                if role == "brr" and brr_start_step > 0:
                    if step < brr_start_step:
                        return 0.0
                    local = step - brr_start_step
                    rem = max(1, total_steps - brr_start_step)
                    w = min(brr_warmup_steps, rem)
                    if local < w:
                        return float(local + 1) / float(w)
                    progress = min(1.0, float(local - w) / float(max(1, rem - w)))
                    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

                if step < warmup_steps:
                    return float(step + 1) / float(warmup_steps)
                progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

            return _fn

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=[_make_lr_lambda(r) for r in group_roles]
        )
        return optimizer, scheduler

    def _compute_brr_schedule(self, epoch: int) -> Tuple[bool, float]:
        if not self.model.has_brr:
            return False, 0.0
        start = int(self.cfg.train.brr_start_epoch)
        ramp = max(1, int(self.cfg.train.brr_ramp_epochs))
        if epoch < start:
            return False, 0.0
        scale = min(1.0, float(epoch - start + 1) / float(ramp))
        return True, scale

    def _maybe_resume(self) -> None:
        resume = str(self.cfg.train.resume or "none")
        if resume.lower() == "none":
            return
        ckpt_path = self.ckpt_dir / "latest.pth" if resume.lower() == "auto" else Path(resume)
        if not ckpt_path.exists():
            return
        self.logger.info(f"Resuming training from checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and self.scaler.is_enabled():
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        if self.ema is not None and ckpt.get("ema_state_dict") is not None:
            self.ema.load_state_dict(ckpt["ema_state_dict"], device=self.device)
        self.start_epoch = int(ckpt.get("epoch", -1)) + 1
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_val_road_iou = float(ckpt.get("best_val_road_iou", -1.0))
        self._brr_stage_activated = bool(ckpt.get("brr_active", False))
        self.logger.info(
            f"Resumed at epoch {self.start_epoch}, global_step={self.global_step}, "
            f"best_val_road_iou={self.best_val_road_iou:.4f}"
        )

    def _save_checkpoint(self, filename: str, epoch: int, val_summary: Optional[Dict[str, Any]] = None) -> Path:
        path = self.ckpt_dir / filename
        payload = {
            "version": "scrnet",
            "config": self.cfg.to_dict(),
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "best_val_road_iou": float(self.best_val_road_iou),
            "brr_active": bool(self.model.brr_active),
            "val_summary": val_summary,
            "model_state_dict": self.model.state_dict(),
            "ema_state_dict": self.ema.state_dict() if self.ema is not None else None,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.scaler.is_enabled() else None,
        }
        tmp_path = path.with_suffix(".pth.tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
        return path

    def train_one_epoch(self, epoch: int, brr_weight_scale: float) -> Dict[str, float]:
        self.model.train()
        accum = max(1, int(self.cfg.train.grad_accum_steps))
        self.optimizer.zero_grad(set_to_none=True)

        running: Dict[str, float] = {}
        valid_steps = 0
        skipped_nonfinite = 0

        for step_idx, batch in enumerate(self.train_loader):
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                model_out = self.train_model(images, return_dict=True)
                loss, loss_logs = self.criterion(
                    model_out, labels, epoch=epoch, brr_weight_scale=brr_weight_scale
                )
                scaled_loss = loss / float(accum)

            if not torch.isfinite(scaled_loss):
                skipped_nonfinite += 1
                self.optimizer.zero_grad(set_to_none=True)
                self.logger.warning(f"Non-finite loss at epoch {epoch + 1} step {step_idx + 1}; skipped.")
                continue

            if self.scaler.is_enabled():
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            should_step = ((step_idx + 1) % accum == 0) or (step_idx + 1 == len(self.train_loader))
            if should_step:
                if self.scaler.is_enabled():
                    self.scaler.unscale_(self.optimizer)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    max_norm=float(self.cfg.train.grad_clip_norm),
                )
                if not torch.isfinite(grad_norm):
                    skipped_nonfinite += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.scaler.is_enabled():
                        self.scaler.update()
                    self.logger.warning(f"Non-finite grad norm at epoch {epoch + 1} step {step_idx + 1}; skipped.")
                    continue

                if self.scaler.is_enabled():
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.global_step += 1

                if self.ema is not None:
                    self.ema.update(self.model)

            valid_steps += 1
            for k, v in loss_logs.items():
                running[k] = running.get(k, 0.0) + v

            if (step_idx + 1) % self.cfg.train.log_interval == 0:
                lr_now = self.optimizer.param_groups[0]["lr"]
                self.logger.info(
                    f"Epoch {epoch + 1}/{self.cfg.train.num_epochs} "
                    f"[{step_idx + 1}/{len(self.train_loader)}] "
                    f"loss={loss_logs['total']:.4f} ce={loss_logs['ce']:.4f} "
                    f"dice={loss_logs['dice']:.4f} cldice={loss_logs['cldice']:.4f} "
                    f"brr={loss_logs['brr']:.4f} lr={lr_now:.2e}"
                )

        avg_logs = {k: v / max(1, valid_steps) for k, v in running.items()}
        avg_logs["skipped_nonfinite"] = float(skipped_nonfinite)
        return avg_logs

    @torch.no_grad()
    def _predict_val_tiled_prob(self, images: torch.Tensor) -> torch.Tensor:
        """Exact native-scale sliding-window probability map when val images exceed train crop size."""
        b, _, h, w = images.shape
        wh, ww = int(self.cfg.data.image_size[0]), int(self.cfg.data.image_size[1])
        pad_h = max(0, wh - h)
        pad_w = max(0, ww - w)
        x_pad = F.pad(images, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else images
        ph, pw = x_pad.shape[-2:]

        ys = list(range(0, max(1, ph - wh + 1), wh))
        if ys[-1] != ph - wh:
            ys.append(ph - wh)
        xs = list(range(0, max(1, pw - ww + 1), ww))
        if xs[-1] != pw - ww:
            xs.append(pw - ww)

        acc = images.new_zeros((b, 1, ph, pw), dtype=torch.float32)
        cnt = images.new_zeros((1, 1, ph, pw), dtype=torch.float32)
        for y in ys:
            for x in xs:
                patch = x_pad[:, :, y : y + wh, x : x + ww]
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    out = self.model(patch, return_dict=True)
                prob = F.softmax(out["logits"].float(), dim=1)[:, 1:2]
                acc[:, :, y : y + wh, x : x + ww] += prob
                cnt[:, :, y : y + wh, x : x + ww] += 1.0
        return (acc / cnt.clamp(min=1.0))[:, :, :h, :w]

    @torch.no_grad()
    def validate(self, epoch: int, brr_weight_scale: float, use_ema: bool = False) -> Dict[str, Any]:
        self.model.eval()
        tracker = ThresholdSweepTracker(thresholds=self.cfg.train.threshold_sweep)
        loss_sums: Dict[str, float] = {}
        n_batches = 0
        target_hw = (int(self.cfg.data.image_size[0]), int(self.cfg.data.image_size[1]))

        def _run_loop() -> None:
            nonlocal n_batches
            for batch in self.val_loader:
                images = batch["image"].to(self.device, non_blocking=True)
                labels = batch["label"].to(self.device, non_blocking=True)
                if self.cfg.data.crop_mode == "random_crop" and tuple(images.shape[-2:]) != target_hw:
                    prob_fg = self._predict_val_tiled_prob(images)
                    loss_logs = {"total": 0.0}
                else:
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        model_out = self.model(images, return_dict=True)
                        _, loss_logs = self.criterion(
                            model_out, labels, epoch=epoch, brr_weight_scale=brr_weight_scale
                        )
                    prob_fg = F.softmax(model_out["logits"].float(), dim=1)[:, 1:2]
                tracker.update(prob_fg, labels)
                for k, v in loss_logs.items():
                    loss_sums[k] = loss_sums.get(k, 0.0) + v
                n_batches += 1

        if use_ema and self.ema is not None:
            with self.ema.apply_to(self.model):
                _run_loop()
        else:
            _run_loop()

        summary = tracker.summarize()
        summary["losses"] = {k: v / max(1, n_batches) for k, v in loss_sums.items()}
        return summary

    def fit(self) -> Dict[str, Any]:
        """Run full training loop and return final summary dictionary."""
        self.logger.info(f"Starting SCR-Net training: {self.cfg.name} on {self.device}")
        last_val: Optional[Dict[str, Any]] = None

        for epoch in range(self.start_epoch, self.cfg.train.num_epochs):
            t0 = time.time()
            brr_active, brr_scale = self._compute_brr_schedule(epoch)

            # Staged schedule: when BRR turns on, keep the best checkpoint of the
            # first stage and start the best-epoch selection anew.
            if brr_active and not self._brr_stage_activated:
                if epoch > 0 and self.cfg.train.brr_start_epoch > 0:
                    best_path = self.ckpt_dir / "best.pth"
                    if best_path.exists():
                        shutil.copy2(best_path, self.ckpt_dir / "best_stage1.pth")
                    self.best_val_road_iou = -1.0
                    self.logger.info(
                        f"BRR activated at epoch {epoch + 1}: best_stage1.pth preserved, best tracker reset."
                    )
                self._brr_stage_activated = True

            self.model.set_brr_active(brr_active)
            train_logs = self.train_one_epoch(epoch, brr_weight_scale=brr_scale)

            val_summary = None
            if (epoch + 1) % self.cfg.train.val_interval == 0 or (epoch + 1) == self.cfg.train.num_epochs:
                val_summary = self.validate(
                    epoch, brr_weight_scale=brr_scale, use_ema=(self.ema is not None)
                )
                last_val = val_summary
                at05 = val_summary["at_0.5"]
                road_iou_05 = at05["road_iou"]
                is_best = road_iou_05 > self.best_val_road_iou
                if is_best:
                    self.best_val_road_iou = road_iou_05
                    self._save_checkpoint("best.pth", epoch, val_summary)

                elapsed = time.time() - t0
                self.logger.info(
                    f"Epoch {epoch + 1}/{self.cfg.train.num_epochs} ({elapsed:.1f}s) | "
                    f"train_loss={train_logs.get('total', 0.0):.4f} | "
                    f"val@0.5: RoadIoU={road_iou_05:.4f} mIoU={at05['miou']:.4f} "
                    f"F1={at05['f1']:.4f} P={at05['precision']:.4f} R={at05['recall']:.4f} | "
                    f"cal_best_thr={val_summary['best_threshold']:.2f} "
                    f"(RoadIoU={val_summary['best_road_iou']:.4f})"
                    + (" [NEW BEST]" if is_best else "")
                )

                record = {
                    "epoch": epoch + 1,
                    "brr_active": brr_active,
                    "brr_scale": brr_scale,
                    "train": train_logs,
                    "val_at_0.5": at05,
                    "val_best_threshold": val_summary["best_threshold"],
                    "val_best_road_iou": val_summary["best_road_iou"],
                    "val_losses": val_summary["losses"],
                }
                with self.metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

                if self.writer is not None:
                    self.writer.add_scalar("loss/train_total", train_logs.get("total", 0.0), epoch + 1)
                    self.writer.add_scalar("loss/val_total", val_summary["losses"].get("total", 0.0), epoch + 1)
                    self.writer.add_scalar("val/road_iou_0.5", road_iou_05, epoch + 1)
                    self.writer.add_scalar("val/miou_0.5", at05["miou"], epoch + 1)
                    self.writer.add_scalar("val/f1_0.5", at05["f1"], epoch + 1)
                    self.writer.add_scalar("val/precision_0.5", at05["precision"], epoch + 1)
                    self.writer.add_scalar("val/recall_0.5", at05["recall"], epoch + 1)
                    self.writer.add_scalar("val/best_threshold", val_summary["best_threshold"], epoch + 1)

            self._save_checkpoint("latest.pth", epoch, val_summary)

            # Archived periodic snapshot, independent from the rolling latest/best pair.
            save_interval = int(getattr(self.cfg.train, "save_interval", 0) or 0)
            if save_interval > 0 and (epoch + 1) % save_interval == 0:
                snap_name = f"epoch_{epoch + 1:03d}.pth"
                self._save_checkpoint(snap_name, epoch, val_summary)
                self.logger.info(f"Saved periodic checkpoint: {self.ckpt_dir / snap_name}")

        self.close()

        return {
            "best_val_road_iou": self.best_val_road_iou,
            "last_val": last_val,
            "best_checkpoint": str(self.ckpt_dir / "best.pth"),
            "latest_checkpoint": str(self.ckpt_dir / "latest.pth"),
        }
