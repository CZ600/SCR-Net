"""Boundary-guided Region Refinement (BRR) module — stage 4 of SCR-Net.

Conventional road post-processing applies a fixed threshold, a morphological
closing and region growing *after* inference, with hand-set parameters that never
see a gradient. BRR reformulates that decision chain as differentiable operators
and trains it jointly with the segmenter::

    P_f  = softmax(L)[:, road]                 coarse road probability
    M0   = sigmoid((P_f - tau) / eta)          per-pixel adaptive soft threshold
    M_R  = erode(dilate(M0))                   learnable soft morphological closing
    M_{t+1} = clip(M_t + G_t * U_t * (1 - B))  boundary-gated region growing
    L_BRR = R(concat(M_N, P_f, B, E))          context-assisted logits reconstruction

Every part is trainable end to end: the threshold map, the structuring element,
the boundary estimator, the shared growing cell and the reconstruction head.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

_EPS = 1e-8


class LearnableSoftMorphology(nn.Module):
    """Soft morphological operators with a learnable structuring element.

    Grounded in fuzzy mathematical morphology (Bloch, 2000; Nachtegael & Kerre,
    2001). With ``w(y) = sigmoid(theta_y) in [0, 1]`` the structuring-element
    weights, the product t-norm / probabilistic-sum t-conorm give::

        dilation  D_B(f)(x) = 1 - prod_y (1 - f(x + y)) ** w(y)
        erosion   E_B(f)(x) = prod_y f(x + y) ** w(y)

    A weight of 0 switches an offset off (neutral element of the product), a
    weight of 1 gives the full contribution, and on binary inputs the operators
    reduce to the classical max / min. ``closing = erosion(dilation(.))``.

    Args:
        kernel_size: odd side length of the structuring element.
    """

    def __init__(self, kernel_size: int = 5):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.se_logits = nn.Parameter(torch.zeros(kernel_size * kernel_size))
        self._init_disk_se()

    def _init_disk_se(self):
        """Start from a disk: high logit (weight ~1) inside the disk, low (~0) outside."""
        k = self.kernel_size
        center = k // 2
        with torch.no_grad():
            for i in range(k):
                for j in range(k):
                    dist = ((i - center) ** 2 + (j - center) ** 2) ** 0.5
                    self.se_logits[i * k + j] = 4.0 if dist <= center else -4.0

    @property
    def se_weights(self) -> torch.Tensor:
        return torch.sigmoid(self.se_logits)

    def _extract_patches(self, x, pad_value):
        B, C, H, W = x.shape
        k = self.kernel_size
        x_padded = F.pad(x, [self.padding] * 4, mode="constant", value=pad_value)
        patches = F.unfold(x_padded, kernel_size=k, padding=0)
        return patches.view(B, C, k * k, H, W)

    def soft_dilate(self, x):
        """``D_B(f)(x) = 1 - prod_y (1 - f(x + y)) ** w(y)`` (zero padding)."""
        w = self.se_weights.view(1, 1, -1, 1, 1)
        complement = 1 - self._extract_patches(x, pad_value=0.0)
        weighted = torch.clamp(complement, min=_EPS) ** w
        return 1 - weighted.prod(dim=2)

    def soft_erode(self, x):
        """``E_B(f)(x) = prod_y f(x + y) ** w(y)`` (one padding)."""
        w = self.se_weights.view(1, 1, -1, 1, 1)
        weighted = torch.clamp(self._extract_patches(x, pad_value=1.0), min=_EPS) ** w
        return weighted.prod(dim=2)

    def soft_close(self, x, iterations: int = 1):
        """Dilation followed by erosion, repeated ``iterations`` times."""
        for _ in range(iterations):
            x = self.soft_dilate(x)
            x = self.soft_erode(x)
        return x


class AdaptiveThreshold(nn.Module):
    """Predicts a per-pixel threshold map ``tau`` from the class probabilities."""

    def __init__(self, hidden_channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, hidden_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden_channels, 1, 1)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)

    def forward(self, prob_map: torch.Tensor) -> torch.Tensor:
        prob = prob_map[:, 1:2] if prob_map.shape[1] > 1 else prob_map
        x = F.relu(self.bn1(self.conv1(prob)))
        x = F.relu(self.bn2(self.conv2(x)))
        return torch.sigmoid(self.conv3(x))


class MultiScaleBoundaryDetector(nn.Module):
    """Estimates a boundary confidence map ``B`` (1 = sure boundary) from multi-scale
    gradient cues of the road probability (3x3, 5x5 and 7x7 convolutions)."""

    def __init__(self, out_channels: int = 16):
        super().__init__()
        self.grad_conv1 = nn.Conv2d(1, out_channels, 3, padding=1)
        self.grad_conv2 = nn.Conv2d(1, out_channels, 5, padding=2)
        self.grad_conv3 = nn.Conv2d(1, out_channels, 7, padding=3)
        self.fusion = nn.Conv2d(out_channels * 3, out_channels, 1)
        self.boundary_score = nn.Conv2d(out_channels, 1, 1)
        self.bn_fusion = nn.BatchNorm2d(out_channels)

    def forward(self, prob_map: torch.Tensor) -> torch.Tensor:
        prob = prob_map[:, 1:2] if prob_map.shape[1] > 1 else prob_map
        g3 = F.relu(self.grad_conv1(prob))
        g5 = F.relu(self.grad_conv2(prob))
        g7 = F.relu(self.grad_conv3(prob))
        features = F.relu(self.bn_fusion(self.fusion(torch.cat([g3, g5, g7], dim=1))))
        return torch.sigmoid(self.boundary_score(features))


class GatedRegionGrowing(nn.Module):
    """One weight-shared region-growing step::

        M' = clip(M + sigmoid(f_g(.)) * sigmoid(f_u(.)) * (1 - B), 0, 1)

    with ``f_u`` / ``f_g`` two heads on a common trunk that sees the current mask,
    the road probability and the boundary map. The factor ``(1 - B)`` stops the
    mask from spilling over confident road boundaries.
    """

    def __init__(self, hidden_channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(3, hidden_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.update = nn.Conv2d(hidden_channels, 1, 1)
        self.gate = nn.Conv2d(hidden_channels, 1, 1)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)

    def forward(self, mask: torch.Tensor, prob_map: torch.Tensor, boundary_map: torch.Tensor) -> torch.Tensor:
        x = torch.cat([mask, prob_map, boundary_map], dim=1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        update = torch.sigmoid(self.update(x))
        gate = torch.sigmoid(self.gate(x))
        return torch.clamp(mask + gate * update * (1 - boundary_map), 0, 1)


class BoundaryGuidedRegionRefinement(nn.Module):
    """Differentiable refinement head turning coarse segmentation logits into refined ones.

    Args:
        num_classes: number of segmentation classes (road = class 1).
        morph_kernel_size: structuring-element size of the soft closing.
        morph_iterations: number of soft closings applied to the thresholded mask.
        hidden_channels: width of every convolutional block.
        soft_threshold_temperature: ``eta`` of the soft threshold; the sigmoid
            gradient concentrates in a band of roughly ``+-0.3`` around ``tau``.
        extra_feature_channels: width of the optional context features ``E``
            supplied by the host decoder (0 to disable).
        region_growing_iterations: number of weight-shared growing steps.
    """

    def __init__(
        self,
        num_classes: int = 2,
        morph_kernel_size: int = 5,
        morph_iterations: int = 1,
        hidden_channels: int = 32,
        soft_threshold_temperature: float = 0.1,
        extra_feature_channels: int = 0,
        region_growing_iterations: int = 3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.morph_iterations = int(morph_iterations)
        self.soft_threshold_temperature = max(float(soft_threshold_temperature), 1e-4)
        self.extra_feature_channels = max(0, int(extra_feature_channels))
        self.region_growing_iterations = int(region_growing_iterations)

        self.adaptive_threshold = AdaptiveThreshold(hidden_channels)
        self.soft_morph = LearnableSoftMorphology(morph_kernel_size)
        self.boundary_detector = MultiScaleBoundaryDetector(hidden_channels)
        self.region_growing = GatedRegionGrowing(hidden_channels)

        self.refine = nn.Sequential(
            nn.Conv2d(3 + self.extra_feature_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, num_classes, 1),
        )
        nn.init.kaiming_normal_(self.refine[-1].weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.refine[-1].bias)

    def forward(
        self, logits: torch.Tensor, extra_features: Optional[torch.Tensor] = None, return_intermediates: bool = False
    ):
        """Refine ``logits`` ``(B, num_classes, H, W)``.

        ``extra_features`` carries the decoder context ``E``
        ``(B, extra_feature_channels, H, W)``; zeros are used when it is omitted.
        With ``return_intermediates`` the intermediate maps are returned as well.
        """
        prob_map = F.softmax(logits, dim=1)
        fg_prob = prob_map[:, 1:2] if self.num_classes > 1 else prob_map

        # 1. per-pixel adaptive soft threshold
        threshold = self.adaptive_threshold(prob_map)
        mask = torch.sigmoid((fg_prob - threshold) / self.soft_threshold_temperature)
        seed_mask = mask

        # 2. learnable soft closing: bridge pixel-scale gaps, drop isolated seeds
        mask = self.soft_morph.soft_close(mask, iterations=self.morph_iterations)
        closed_mask = mask

        # 3. multi-scale boundary estimation
        boundary = self.boundary_detector(prob_map)

        # 4. boundary-gated region growing (weight-shared cell)
        grown_masks = []
        for _ in range(self.region_growing_iterations):
            mask = self.region_growing(mask, fg_prob, boundary)
            grown_masks.append(mask)

        # 5. context-assisted reconstruction of the logits
        inputs = [mask, fg_prob, boundary]
        if self.extra_feature_channels > 0:
            if extra_features is None:
                extra_features = logits.new_zeros(
                    (logits.shape[0], self.extra_feature_channels, logits.shape[2], logits.shape[3])
                )
            inputs.append(extra_features)
        refined_logits = self.refine(torch.cat(inputs, dim=1))

        if return_intermediates:
            intermediates = {
                "prob": fg_prob,
                "threshold": threshold,
                "seed_mask": seed_mask,
                "closed_mask": closed_mask,
                "boundary": boundary,
                "grown_masks": grown_masks,
                "context": extra_features,
            }
            return refined_logits, intermediates
        return refined_logits

    # ------------------------------------------------------------------ losses
    def compute_loss(
        self,
        refined_logits: torch.Tensor,
        target: torch.Tensor,
        weight_focal: float = 1.0,
        weight_dice: float = 1.2,
        weight_boundary: float = 0.6,
        focal_alpha=None,
        focal_gamma: float = 2.5,
    ):
        """Structural loss of the refined output::

            L_BRR = w_focal * Focal + w_dice * SoftDice + w_bnd * Boundary

        Args:
            refined_logits: output of :meth:`forward`.
            target: integer labels ``(B, H, W)`` or ``(B, 1, H, W)``.
            focal_alpha: per-class focal weights, e.g. ``(alpha_background, alpha_road)``.
            focal_gamma: focusing parameter of the focal loss.

        Returns:
            ``(loss, parts)`` with ``parts`` a dict of the three detached terms.
        """
        if target.dim() == 3:
            target = target.unsqueeze(1)
        if target.shape[1] == 1:
            target_one_hot = (
                F.one_hot(target.squeeze(1).long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()
            )
        else:
            target_one_hot = target.float()

        focal = focal_loss(refined_logits, target, focal_alpha, focal_gamma)
        dice = soft_dice_loss(refined_logits, target_one_hot)
        boundary = boundary_loss(refined_logits, target_one_hot)
        loss = weight_focal * focal + weight_dice * dice + weight_boundary * boundary
        return loss, {"focal": focal.item(), "dice": dice.item(), "boundary": boundary.item()}


def focal_loss(pred_logits: torch.Tensor, target: torch.Tensor, alpha=None, gamma: float = 2.0) -> torch.Tensor:
    """Class-weighted focal loss on integer labels ``target`` ``(B, H, W)`` / ``(B, 1, H, W)``."""
    pred_prob = F.softmax(pred_logits, dim=1)
    if target.dim() == 3:
        target = target.unsqueeze(1)
    if target.shape[1] == 1:
        target = target.squeeze(1).long()
    num_classes = pred_prob.shape[1]
    target_one_hot = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    pt = (pred_prob * target_one_hot).sum(dim=1)
    log_pt = torch.log(torch.clamp(pt, min=1e-8))
    if alpha is None:
        alpha = torch.ones(num_classes, device=pred_logits.device)
    elif not isinstance(alpha, torch.Tensor):
        alpha = torch.tensor(alpha, device=pred_logits.device)
    alpha_t = alpha[target]
    return (-alpha_t * (1 - pt) ** gamma * log_pt).mean()


def soft_dice_loss(pred_logits: torch.Tensor, target_one_hot: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss averaged over the classes (background included)."""
    pred_prob = F.softmax(pred_logits, dim=1)
    pred_flat = pred_prob.contiguous().view(pred_prob.shape[0], pred_prob.shape[1], -1)
    target_flat = target_one_hot.contiguous().view(target_one_hot.shape[0], target_one_hot.shape[1], -1)
    intersection = (pred_flat * target_flat).sum(dim=2)
    union = pred_flat.sum(dim=2) + target_flat.sum(dim=2)
    dice_per_class = (2.0 * intersection + smooth) / (union + smooth + 1e-6)
    return 1 - dice_per_class.mean()


def boundary_loss(pred_logits: torch.Tensor, target_one_hot: torch.Tensor) -> torch.Tensor:
    """L1 distance between the Sobel gradient magnitudes of the predicted road
    probability and of the binary target."""
    pred_prob = F.softmax(pred_logits, dim=1)
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=pred_logits.device)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=pred_logits.device)
    sobel_x = sobel_x.view(1, 1, 3, 3)
    sobel_y = sobel_y.view(1, 1, 3, 3)
    if pred_prob.shape[1] > 1:
        pred_fg, target_fg = pred_prob[:, 1:2], target_one_hot[:, 1:2]
    else:
        pred_fg, target_fg = pred_prob, target_one_hot

    def _gradient_magnitude(image):
        grad_x = F.conv2d(image, sobel_x, padding=1)
        grad_y = F.conv2d(image, sobel_y, padding=1)
        return torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)

    return F.l1_loss(_gradient_magnitude(pred_fg), _gradient_magnitude(target_fg))
