"""Mamba-UNet backbone — W1 PoC architecture.

Design principles for the laptop 8 GB GPU budget:

  - Hybrid stem: two strided 3x3 convs take the image from 256x256 to 64x64
    before any SSM touches it. This avoids the ~16k-token sequences that
    make pure-Python selective scan impractical.
  - Four VSS stages at resolutions 64 / 32 / 16 / 8 with channel widths
    64 / 128 / 256 / 512. Only the coarsest three stages use heavy
    ``depth >= 2`` stacks; stage1 keeps a single block.
  - Decoder: symmetric ``PatchExpanding`` path with skip-connection fusion
    via 1x1 conv, mirroring Swin-UNet. Output logits at input resolution.

The backbone is intentionally a drop-in replacement for ``build_model()``
in ``pytorch_segmentation.py`` (it accepts a tensor and returns logits of
the same spatial shape), so the existing training / eval scripts can
consume it with a thin adapter.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vss_block import VSSStage, PatchExpanding
from .fsf_block import FSFBlock


class ConvStem(nn.Module):
    """Standard 4x downsampling stem (3x3 stride-2 x2)."""

    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()
        mid = out_channels // 2
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, 2, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, out_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)                                  # (B, C, H/4, W/4)


class SkipFuse(nn.Module):
    """Lightweight skip fusion: concat then 1x1 conv back to ``dim``."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # x, skip: (B, C, H, W)
        return self.proj(torch.cat([x, skip], dim=1))


class DecoderBlock(nn.Module):
    """Patch-expanding upsample + skip fuse + 3x3 conv refinement."""

    def __init__(self, in_dim: int, skip_dim: int, out_dim: int):
        super().__init__()
        # PatchExpanding halves the channel count; map to ``out_dim`` after.
        self.expand = PatchExpanding(in_dim)                 # in_dim -> in_dim//2, 2x spatial
        expanded_dim = in_dim // 2
        self.pre_fuse = nn.Conv2d(expanded_dim, skip_dim, 1, bias=False)
        self.fuse = SkipFuse(skip_dim)
        self.refine = nn.Sequential(
            nn.Conv2d(skip_dim, out_dim, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> switch to (B, H, W, C) for PatchExpanding
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.expand(x)                                   # (B, 2H, 2W, C/2)
        x = x.permute(0, 3, 1, 2).contiguous()               # (B, C/2, 2H, 2W)
        x = self.pre_fuse(x)                                 # (B, skip_dim, 2H, 2W)
        # Match skip spatial size if there is rounding mismatch.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse(x, skip)
        return self.refine(x)


class MambaUNet(nn.Module):
    """Mamba-UNet.

    Args:
        num_classes: output channel count.
        dims: channel widths at the four encoder stages (coarsest last).
        depths: VSS block counts per stage.
        d_state: SSM state dimension (``N`` in the Mamba paper).
        directions: which scan directions per VSS block.
        drop_path_rate: stochastic depth, linearly scaled across blocks.
        image_size: expected input spatial size for sanity-checking.
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = 3,
        dims: tuple[int, ...] = (64, 128, 256, 512),
        depths: tuple[int, ...] = (1, 2, 2, 1),
        d_state: int = 16,
        directions: tuple[str, ...] = ("h_fwd", "w_fwd"),
        drop_path_rate: float = 0.1,
        image_size: int = 256,
        use_fsf: bool = False,
    ):
        super().__init__()
        assert len(dims) == 4 and len(depths) == 4
        self.image_size = image_size
        self.num_classes = num_classes
        self.use_fsf = use_fsf

        self.stem = ConvStem(in_channels, dims[0])           # /4

        # Drop-path schedule.
        total = sum(depths)
        dpr = torch.linspace(0, drop_path_rate, total).tolist()

        self.stages = nn.ModuleList()
        cursor = 0
        for i, (dim, depth) in enumerate(zip(dims, depths)):
            block_dprs = dpr[cursor:cursor + depth]
            cursor += depth
            stage = VSSStage(
                dim=dim,
                depth=depth,
                d_state=d_state,
                directions=directions,
                drop_path=block_dprs,
                downsample=(i < 3),                          # last stage keeps resolution
            )
            self.stages.append(stage)

        # Optional FSF tail per stage (W3 v2 design ported to Cartesian).
        # Each stage's FSF sits between blocks-output and downsample, mirroring
        # PASSStage(use_fsf=True). Identity-init so use_fsf=False vs True at
        # epoch 0 is a strict no-op ablation.
        if use_fsf:
            stem_size = image_size // 4                      # after ConvStem (/4)
            stage_sizes = [stem_size // (2 ** i) for i in range(4)]  # 64, 32, 16, 8 for img=256
            self.fsf_blocks = nn.ModuleList([
                FSFBlock(dim=d, H=s, W=s, drop_path=0.0)
                for d, s in zip(dims, stage_sizes)
            ])
        else:
            self.fsf_blocks = None

        # Decoder mirrors the encoder.
        # Encoder produces skip features at stage-outputs *before* downsampling:
        #   s0: dims[0] at H/4
        #   s1: dims[1] at H/8
        #   s2: dims[2] at H/16
        #   bottom: dims[3] at H/32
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

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return per-stage feature maps in (B, C, H, W) order."""
        feats: list[torch.Tensor] = []
        x = self.stem(x)                                     # (B, C0, H/4, W/4)
        # Run each stage, capturing pre-downsample features.
        for i, stage in enumerate(self.stages):
            x_hwc = x.permute(0, 2, 3, 1).contiguous()       # (B, H, W, C)
            # Run blocks, then downsample separately so we can grab the skip.
            for blk in stage.blocks:
                x_hwc = blk(x_hwc)
            # Optional FSF tail (between blocks and downsample/skip-grab).
            # Mirrors PASSStage(use_fsf=True): skip features inherit FSF
            # output, so the decoder gets frequency-filtered features too.
            if self.fsf_blocks is not None:
                x_hwc = self.fsf_blocks[i](x_hwc)
            feat = x_hwc.permute(0, 3, 1, 2).contiguous()    # (B, C, H, W) pre-downsample
            feats.append(feat)
            if stage.downsample is not None:
                x_hwc = stage.downsample(x_hwc)
            x = x_hwc.permute(0, 3, 1, 2).contiguous()
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_hw = x.shape[-2:]
        feats = self.forward_features(x)                     # [s0, s1, s2, s3]
        s0, s1, s2, s3 = feats
        y = self.dec3(s3, s2)                                # back to H/16
        y = self.dec2(y, s1)                                 # back to H/8
        y = self.dec1(y, s0)                                 # back to H/4
        y = self.seg_head(y)                                 # (B, K, H/4, W/4)
        y = F.interpolate(y, size=input_hw, mode="bilinear", align_corners=False)
        return y


def build_mamba_unet(
    num_classes: int = 3,
    image_size: int = 256,
    model_size: str = "tiny",
    use_fsf: bool = False,
) -> MambaUNet:
    """Factory matching the naming convention of ``pytorch_segmentation.build_model``.

    Three presets sized to fit an RTX 4060 Laptop (8 GB):
      - 'tiny'   : dims (48, 96, 192, 384), depths (1, 2, 2, 1)   ~4M params
      - 'small'  : dims (64, 128, 256, 512), depths (2, 2, 4, 2)  ~15M params  (default for W1)
      - 'base'   : dims (96, 192, 384, 768), depths (2, 2, 8, 2)  ~45M params  (probably OOM at L=4096)
    """
    presets = {
        "tiny":  dict(dims=(48, 96, 192, 384),  depths=(1, 2, 2, 1)),
        "small": dict(dims=(64, 128, 256, 512), depths=(1, 2, 2, 1)),
        "base":  dict(dims=(96, 192, 384, 768), depths=(2, 2, 4, 2)),
    }
    if model_size not in presets:
        raise ValueError(f"unknown model_size={model_size!r}; pick from {list(presets)}")
    cfg = presets[model_size]
    return MambaUNet(
        num_classes=num_classes,
        image_size=image_size,
        dims=cfg["dims"],
        depths=cfg["depths"],
        use_fsf=use_fsf,
    )
