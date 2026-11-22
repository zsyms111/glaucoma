"""Auxiliary disc-localisation head (W5a single-conv).

Predicts the disc centre (cx, cy) from ConvStem feature maps via a
single 3x3 conv heatmap + spatial soft-argmax. This is the architecture
that produced the W5a best_model.pth (best=0.7427); it remained the
final aux design after the v1/v2 (Gaussian-KL supervision) and v3
(multi-scale capacity) attempts all regressed.

Architecture:
    feat (B, in_channels, Hf, Wf)
      -> Conv 3x3 (in -> 32, no bias) + BN + GELU + Conv 1x1 (32 -> 1)
      -> spatial softmax + soft-argmax
      -> ((cx, cy), heatmap_prob)

Supervision:
    L_aux = SmoothL1(pred_centre, gt_centre / stem_stride)

The Gaussian-heatmap-CE loss is kept in this module for ablation
reproducibility (v1+KL, v2 data points); production training keeps
--aux-heatmap-weight 0 (W5a final config).

Usage in PolarMambaUNet:
    feat = self.stem(x)                              # (B, C0, Hf, Wf)
    if self.aux_head is not None:
        pred_c_feat, heatmap = self.aux_head(feat)   # (B, 2), (B, 1, Hf, Wf)
        # Train: supervise with gt_centre (rescaled to feat).
        # Eval:  use pred_c_feat as the polar warp centre.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscLocalisationHead(nn.Module):
    """Single-conv heatmap + spatial soft-argmax head (W5a).

    Args:
        in_channels: input feature channels (matches ConvStem output).
        hidden_channels: width of the 3x3 conv before the 1x1 logit head.
            32 keeps the head ~18.5K params.

    Returns:
        ((B, 2), (B, 1, Hf, Wf)):
            * (cx, cy) in feature-pixel coords, bounded in
              [0, Wf-1] x [0, Hf-1] by soft-argmax construction.
            * spatial-softmax heatmap, sums to 1 per image.
    """

    def __init__(self, in_channels: int, hidden_channels: int = 32):
        super().__init__()
        # Sequential indices align with the W5a checkpoint state_dict keys
        # (heatmap.0 = conv3x3, heatmap.1 = bn, heatmap.2 = gelu, heatmap.3 = conv1x1).
        self.heatmap = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor):
        # feat: (B, C, Hf, Wf)
        Hf, Wf = feat.shape[-2:]
        logits = self.heatmap(feat)                                   # (B, 1, Hf, Wf)
        B = logits.shape[0]

        # Spatial softmax — fp32 for numerical stability under autocast.
        logits_flat = logits.view(B, 1, Hf * Wf).float()
        prob = logits_flat.softmax(dim=-1).view(B, 1, Hf, Wf)        # sums to 1 per image

        # Soft-argmax: sum(prob * coord) gives expected location.
        device = feat.device
        ys = torch.arange(Hf, device=device, dtype=prob.dtype).view(1, 1, Hf, 1)
        xs = torch.arange(Wf, device=device, dtype=prob.dtype).view(1, 1, 1, Wf)
        cx = (prob * xs).sum(dim=[2, 3]).squeeze(1)                  # (B,)
        cy = (prob * ys).sum(dim=[2, 3]).squeeze(1)                  # (B,)
        centres = torch.stack([cx, cy], dim=1)                       # (B, 2)
        return centres, prob                                          # (B, 2), (B, 1, Hf, Wf)


def aux_centre_loss(pred_centre_feat: torch.Tensor,
                    gt_centre_input: torch.Tensor,
                    stem_stride: int,
                    beta: float = 1.0) -> torch.Tensor:
    """Smooth-L1 between predicted and GT centre, both in feature pixels.

    Args:
        pred_centre_feat: (B, 2) predicted centre in feature-pixel coords.
        gt_centre_input: (B, 2) GT centre in input-pixel coords.
        stem_stride: factor between input and feature scales (e.g. 4).
        beta: SmoothL1 transition point. 1.0 = standard.

    Returns:
        Scalar loss.
    """
    gt_feat = gt_centre_input.float() / float(stem_stride)
    return F.smooth_l1_loss(pred_centre_feat, gt_feat, beta=beta)


def gaussian_heatmap_loss(pred_prob: torch.Tensor,
                          gt_centre_input: torch.Tensor,
                          stem_stride: int,
                          sigma: float = 1.5,
                          eps: float = 1e-12) -> torch.Tensor:
    """Cross-entropy of pred heatmap against a Gaussian target at GT centre.

    Equivalent to KL(target || pred) up to the (constant) entropy of the
    target, so the gradient is identical. Forces the heatmap to be a
    single sharp peak instead of a multi-modal distribution that
    soft-argmax would still average into a coordinate; this is the W5b
    fix for the "L1 OK but pred-centre dice drops" pathology.

    Args:
        pred_prob: (B, 1, Hf, Wf), spatial-softmax output (sums to 1).
        gt_centre_input: (B, 2) GT centre in *input-pixel* coords (cx, cy).
        stem_stride: factor between input and feature scales (e.g. 4).
        sigma: target Gaussian sigma in *feature pixels*. 1.5 ~ 6 input
            pixels FWHM at stride 4, tight enough to localise but wide
            enough to give gradient at ~3 px init error.

    Returns:
        Scalar loss, mean over batch.
    """
    B, _, Hf, Wf = pred_prob.shape
    device = pred_prob.device

    gt_feat = gt_centre_input.float() / float(stem_stride)            # (B, 2) (cx, cy)
    cx = gt_feat[:, 0].view(B, 1, 1)
    cy = gt_feat[:, 1].view(B, 1, 1)

    ys = torch.arange(Hf, device=device, dtype=torch.float32).view(1, Hf, 1)
    xs = torch.arange(Wf, device=device, dtype=torch.float32).view(1, 1, Wf)
    sq_dist = (xs - cx) ** 2 + (ys - cy) ** 2                         # (B, Hf, Wf)
    target = torch.exp(-sq_dist / (2.0 * sigma * sigma))
    target = target / (target.sum(dim=[1, 2], keepdim=True) + eps)
    target = target.unsqueeze(1)                                      # (B, 1, Hf, Wf)

    pred_log = torch.log(pred_prob.float() + eps)
    return -(target * pred_log).sum(dim=[1, 2, 3]).mean()
