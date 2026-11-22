"""Polar-Mamba U-Net — W2 architecture.

Pipeline (for input ``(B, 3, H, W)`` and oracle centre ``(B, 2)`` at input
resolution):

    1. ConvStem in Cartesian coords           -> (B, C0, H/4, W/4)
    2. polar_warp feature map around centre   -> (B, C0, Prho, Ptheta)
    3. 4 PASSStages (encoder)                 -> multi-scale polar feats
    4. 3 DecoderBlocks (decoder, still polar) -> (B, C0, Prho, Ptheta)
    5. inverse_polar_warp FEATURES to Cart.   -> (B, C0, H/4, W/4)
    6. seg_head in Cartesian                  -> (B, K, H/4, W/4)
    7. bilinear upsample                      -> (B, K, H, W)

Why seg_head in Cartesian (not polar):
  * Logits, unlike features, must be spatially crisp for CE/Dice loss.
    Inverse-warping logits applies bilinear interpolation to per-class
    scores, smoothing boundaries and smearing the gradient signal that
    pushes the network away from "predict all background".
  * Features can tolerate bilinear smoothing — the seg_head's 3x3 conv
    then refines boundaries in Cartesian where the target mask lives.

Why feature-space polar warp instead of input-space:
  * ConvStem learns standard local texture features (no "polar conv"
    receptive-field weirdness).
  * The warp kernel runs at H/4 x W/4 = 64 x 64 instead of 256 x 256 —
    much cheaper and the Mamba body sees cleaner features.
  * grid_sample is differentiable end-to-end so gradients flow back to
    the stem normally.

Centres:
  * During training/val we feed the GT centre (``disc_center_from_mask``)
    — this is the "Oracle PASS" setting for the W2 PoC.
  * W5+ will swap in an aux localisation head for inference-time use.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba_unet import ConvStem, DecoderBlock
from .pass_block import PASSStage
from .polar import polar_warp_batch, inverse_polar_warp_batch, default_max_radius
from .aux_localisation import DiscLocalisationHead


class PolarMambaUNet(nn.Module):
    """Polar-Mamba U-Net with PASS blocks.

    Args:
        num_classes: output segmentation classes.
        in_channels: input image channels.
        dims: channel widths at the 4 encoder stages.
        depths: PASSBlock counts per stage.
        d_state: SSM state dimension.
        drop_path_rate: stochastic depth, linearly scaled across blocks.
        image_size: expected input spatial size (square).
        polar_rho: polar radial-axis resolution at feature scale
            (default matches stem output, so no downsample/upsample wrt H/4).
        polar_theta: polar angular-axis resolution at feature scale.
            2x rho is a reasonable default — circumference > radius at
            any non-zero rho.
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = 3,
        dims: tuple[int, ...] = (64, 128, 256, 512),
        depths: tuple[int, ...] = (1, 2, 2, 1),
        d_state: int = 16,
        drop_path_rate: float = 0.1,
        image_size: int = 256,
        polar_rho: int = 64,
        polar_theta: int = 128,
        use_fsf: bool = False,
        use_aux_centre: bool = False,
    ):
        super().__init__()
        assert len(dims) == 4 and len(depths) == 4
        assert image_size % 4 == 0
        self.image_size = image_size
        self.num_classes = num_classes
        self.polar_rho = polar_rho
        self.polar_theta = polar_theta
        self.use_fsf = use_fsf
        self.use_aux_centre = use_aux_centre
        self.stem_stride = 4
        self.feat_size = image_size // self.stem_stride

        self.stem = ConvStem(in_channels, dims[0])           # /4
        self.aux_head = DiscLocalisationHead(dims[0]) if use_aux_centre else None

        # Drop-path linear schedule.
        total = sum(depths)
        dpr = torch.linspace(0, drop_path_rate, total).tolist()

        self.stages = nn.ModuleList()
        cursor = 0
        for i, (dim, depth) in enumerate(zip(dims, depths)):
            block_dprs = dpr[cursor:cursor + depth]
            cursor += depth
            # Per-stage polar-feature resolution (halves after each
            # PatchMerging). FSFBlock needs these to size its FFT filter.
            stage_H = polar_rho // (2 ** i)
            stage_W = polar_theta // (2 ** i)
            self.stages.append(PASSStage(
                dim=dim,
                depth=depth,
                d_state=d_state,
                drop_path=block_dprs,
                downsample=(i < 3),
                use_fsf=use_fsf,
                H=stage_H,
                W=stage_W,
            ))

        self.dec3 = DecoderBlock(in_dim=dims[3], skip_dim=dims[2], out_dim=dims[2])
        self.dec2 = DecoderBlock(in_dim=dims[2], skip_dim=dims[1], out_dim=dims[1])
        self.dec1 = DecoderBlock(in_dim=dims[1], skip_dim=dims[0], out_dim=dims[0])

        self.seg_head = nn.Sequential(
            nn.Conv2d(dims[0], dims[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.GELU(),
            nn.Conv2d(dims[0], num_classes, 1),
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _centres_to_feature_scale(self, centres: torch.Tensor, h_in: int, w_in: int,
                                  h_feat: int, w_feat: int) -> torch.Tensor:
        sx = (w_feat - 1) / max(w_in - 1, 1)
        sy = (h_feat - 1) / max(h_in - 1, 1)
        scale = torch.tensor([sx, sy], device=centres.device, dtype=centres.dtype)
        return centres * scale

    def forward(
        self,
        x: torch.Tensor,
        gt_centres: torch.Tensor = None,
        centre_source: str = "auto",
    ):
        """Forward pass.

        Args:
            x: ``(B, in_channels, H, W)`` image.
            gt_centres: ``(B, 2)`` GT disc centres in input-pixel (cx, cy).
                Required during training (for stable polar warp); optional
                at eval if `use_aux_centre=True`.
            centre_source: which centre to use for the polar warp.
                * 'gt'   - always use gt_centres (must be provided).
                * 'pred' - always use the aux head's prediction
                           (use_aux_centre must be True).
                * 'auto' - GT in train mode (matches W2-4 behaviour),
                           pred in eval mode (no oracle leak). Defaults
                           to GT when no aux head exists.

        Returns:
            * If ``use_aux_centre=False``: tensor ``(B, num_classes, H, W)``.
            * If ``use_aux_centre=True``: tuple ``(logits, pred_centres_feat,
              pred_heatmap)`` where pred_centres_feat is (B, 2) in
              *feature-pixel* coords and pred_heatmap is (B, 1, Hf, Wf)
              spatial-softmax probability map. Caller multiplies centres
              by stem_stride (=4) to get input-pixel coords for the
              SmoothL1 supervision; the heatmap feeds the Gaussian-KL
              auxiliary supervision (W5a-fix).
        """
        input_hw = x.shape[-2:]
        H_in, W_in = int(input_hw[0]), int(input_hw[1])

        feat = self.stem(x)                                  # (B, C0, H/4, W/4)
        B, C0, Hf, Wf = feat.shape

        # Always run aux head if it exists; the prediction is needed for
        # supervision (training) and centre selection (eval).
        if self.aux_head is not None:
            pred_centres_feat, pred_heatmap = self.aux_head(feat)
        else:
            pred_centres_feat = None
            pred_heatmap = None

        # Pick which centre drives the polar warp.
        if centre_source == "gt":
            if gt_centres is None:
                raise ValueError("centre_source='gt' but gt_centres is None")
            c_feat = self._centres_to_feature_scale(gt_centres, H_in, W_in, Hf, Wf)
        elif centre_source == "pred":
            if pred_centres_feat is None:
                raise ValueError("centre_source='pred' but use_aux_centre=False")
            c_feat = pred_centres_feat
        elif centre_source == "auto":
            if self.training and gt_centres is not None:
                c_feat = self._centres_to_feature_scale(gt_centres, H_in, W_in, Hf, Wf)
            elif pred_centres_feat is not None:
                c_feat = pred_centres_feat
            elif gt_centres is not None:
                c_feat = self._centres_to_feature_scale(gt_centres, H_in, W_in, Hf, Wf)
            else:
                raise ValueError(
                    "centre_source='auto' requires gt_centres or use_aux_centre=True"
                )
        else:
            raise ValueError(f"unknown centre_source={centre_source!r}")

        r_feat = default_max_radius(Hf, Wf, c_feat)          # (B,)

        # Polar warp: (B, C, Hf, Wf) -> (B, C, Prho, Ptheta)
        polar = polar_warp_batch(feat, c_feat, r_feat, self.polar_rho, self.polar_theta)

        # Encoder — stages run on (B, H, W, C) layout.
        skips: list[torch.Tensor] = []
        y_hwc = polar.permute(0, 2, 3, 1).contiguous()       # (B, Prho, Ptheta, C)
        for i, stage in enumerate(self.stages):
            for blk in stage.blocks:
                y_hwc = blk(y_hwc)
            skips.append(y_hwc.permute(0, 3, 1, 2).contiguous())  # pre-downsample skip
            if stage.downsample is not None:
                y_hwc = stage.downsample(y_hwc)
        y = y_hwc.permute(0, 3, 1, 2).contiguous()           # (B, C3, Prho/8, Ptheta/8)

        # Decoder (still polar).
        s0, s1, s2, _s3 = skips
        y = self.dec3(y, s2)
        y = self.dec2(y, s1)
        y = self.dec1(y, s0)                                 # (B, C0, Prho, Ptheta)

        # Guard against any rounding mismatch before the inverse warp.
        if y.shape[-2:] != (self.polar_rho, self.polar_theta):
            y = F.interpolate(y, size=(self.polar_rho, self.polar_theta),
                              mode="bilinear", align_corners=False)

        # Inverse-warp FEATURES (not logits) back to Cartesian, then segment.
        cart_feat = inverse_polar_warp_batch(
            y, c_feat, r_feat, Hf, Wf,
        )                                                    # (B, C0, Hf, Wf)

        cart_logits = self.seg_head(cart_feat)               # (B, K, Hf, Wf)

        logits = F.interpolate(cart_logits, size=input_hw,
                               mode="bilinear", align_corners=False)
        if pred_centres_feat is not None:
            return logits, pred_centres_feat, pred_heatmap
        return logits


def build_polar_mamba_unet(
    num_classes: int = 3,
    image_size: int = 256,
    model_size: str = "small",
    polar_rho: int = 64,
    polar_theta: int = 128,
    use_fsf: bool = False,
    use_aux_centre: bool = False,
) -> PolarMambaUNet:
    """Factory mirroring ``build_mamba_unet`` — three size presets."""
    presets = {
        "tiny":  dict(dims=(48, 96, 192, 384),  depths=(1, 2, 2, 1)),
        "small": dict(dims=(64, 128, 256, 512), depths=(1, 2, 2, 1)),
        "base":  dict(dims=(96, 192, 384, 768), depths=(2, 2, 4, 2)),
    }
    if model_size not in presets:
        raise ValueError(f"unknown model_size={model_size!r}; pick from {list(presets)}")
    cfg = presets[model_size]
    return PolarMambaUNet(
        num_classes=num_classes,
        image_size=image_size,
        dims=cfg["dims"],
        depths=cfg["depths"],
        polar_rho=polar_rho,
        polar_theta=polar_theta,
        use_fsf=use_fsf,
        use_aux_centre=use_aux_centre,
    )
