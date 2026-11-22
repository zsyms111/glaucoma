"""Polar-Aligned Selective Scanning (PASS) block — the W2 contribution.

PASSBlock replaces the VSSBlock inside the encoder/decoder when the feature
map is already in polar coordinates ``(B, H=rho, W=theta, C)``. It scans in
two directions:

  - ``rho``: inside-out sweep along the radial axis (same as ``h_fwd`` in
    VSSBlock, but semantically it is "from disc centre outward").
  - ``theta (circular)``: sweep along the angular axis with full 2*pi
    context. Implemented by concatenating two copies of the W axis before
    the SSM pass and cropping the first copy afterwards, so every theta
    position has seen a full 2*pi of left-context state.

Design choices (vs. just reusing VSSBlock with 2-way scan in polar coords):
  * Only the theta branch pays the 2x-length tax; rho scans the native
    length. Total compute is ~1.5x VSSBlock, not 2x.
  * Two independent SSMBlocks (one per axis) so the network can learn
    different dynamics for radial vs. angular context — angular context
    is periodic and symmetric, radial is strongly asymmetric (centre vs.
    periphery).
  * Per-branch softmax weight is learnable, matching VSSBlock.

This block is a drop-in for VSSBlock at the same tensor layout, so the
downstream ``VSSStage`` / ``PatchMerging`` / ``PatchExpanding`` chain
works unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .ssm import SSMBlock
from .vss_block import PatchMerging, _DropPath
from .fsf_block import FSFBlock


class PASSBlock(nn.Module):
    """Polar-Aligned Selective Scan block.

    Input / output: ``(B, H=rho, W=theta, C)``.
    """

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        expand: int = 2,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-4,
    ):
        super().__init__()
        # All biases dropped and LayerNorms made non-affine to kill the
        # DC-offset-over-positions gradient spike. With class-imbalanced CE
        # ([1, 4, 6] weights), grad_output at each pixel has a strong non-zero
        # mean; bias params sum that mean over all H*W positions, producing
        # per-param grads ~O(HW) while weight grads stay O(sqrt(HW)) via
        # decorrelation. At stage0 (16384 positions) this concentrated 193/196
        # of clip_grad_norm in one bias param and froze the rest of the net.
        # Bias-free MLP + non-affine LN matches PaLM/LLaMA and fixes it cleanly.
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.rho_ssm = SSMBlock(dim, d_state=d_state, expand=expand)
        self.theta_ssm = SSMBlock(dim, d_state=d_state, expand=expand)
        # Learnable 2-way fusion; softmax at forward time.
        self.branch_weight = nn.Parameter(torch.tensor([0.5, 0.5]))

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, dim, bias=False),
        )
        self.drop_path = _DropPath(drop_path) if drop_path > 0 else nn.Identity()

        # LayerScale: per-channel learnable residual gate, init near zero so
        # the block acts as identity at the start. Also damps the PASS block's
        # internal backward-grad amplification enough for deep stacks to train.
        # 1e-4 is the CaiT-small value; 1e-6 kills SSM learning (per-param
        # grads fall to ~1e-8 and the optimiser cannot escape init).
        self.ls1 = nn.Parameter(torch.full((dim,), layer_scale_init))
        self.ls2 = nn.Parameter(torch.full((dim,), layer_scale_init))
        self.ls1._no_weight_decay = True
        self.ls2._no_weight_decay = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        normed = self.norm1(x)

        # ---- rho branch: scan along the radial axis (per theta column).
        # (B, H, W, C) -> (B*W, H, C)
        rho_in = normed.permute(0, 2, 1, 3).reshape(B * W, H, C)
        rho_out = self.rho_ssm(rho_in)                       # (B*W, H, C)
        rho_out = rho_out.reshape(B, W, H, C).permute(0, 2, 1, 3).contiguous()

        # ---- theta branch: circular scan along the angular axis.
        # Concat the W dimension with itself so every theta position has seen
        # a full 2*pi of left-context state after the scan, then drop the
        # first copy.
        theta_pad = torch.cat([normed, normed], dim=2)       # (B, H, 2W, C)
        theta_in = theta_pad.reshape(B * H, 2 * W, C)
        theta_full = self.theta_ssm(theta_in)                # (B*H, 2W, C)
        theta_out = theta_full.reshape(B, H, 2 * W, C)[:, :, W:, :].contiguous()

        w = torch.softmax(self.branch_weight, dim=0)
        ssm_out = w[0] * rho_out + w[1] * theta_out

        # ls1 / ls2 broadcast over (B, H, W, C) on the last dim.
        x = x + self.drop_path(self.ls1 * ssm_out)
        x = x + self.drop_path(self.ls2 * self.mlp(self.norm2(x)))
        return x


class PASSStage(nn.Module):
    """Stack of PASSBlocks + optional PatchMerging downsample.

    Same contract as ``VSSStage`` — feature layout ``(B, H, W, C)``.
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        d_state: int = 16,
        expand: int = 2,
        mlp_ratio: float = 4.0,
        drop_path: float | list[float] = 0.0,
        downsample: bool = False,
        use_fsf: bool = False,
        H: int | None = None,
        W: int | None = None,
    ):
        super().__init__()
        if isinstance(drop_path, (int, float)):
            drop_paths = [float(drop_path)] * depth
        else:
            drop_paths = list(drop_path)
            assert len(drop_paths) == depth
        self.blocks = nn.ModuleList([
            PASSBlock(
                dim=dim,
                d_state=d_state,
                expand=expand,
                mlp_ratio=mlp_ratio,
                drop_path=dp,
            )
            for dp in drop_paths
        ])
        # Append one FSFBlock at the stage tail when use_fsf=True. Kept
        # at drop_path=0 so the linear dpr schedule over PASSBlocks stays
        # unchanged between W2 and W3 (clean ablation: disabling use_fsf
        # removes exactly these blocks).
        if use_fsf:
            if H is None or W is None:
                raise ValueError(
                    "PASSStage(use_fsf=True) requires H and W "
                    "(polar-feature resolution at this stage)."
                )
            self.blocks.append(FSFBlock(
                dim=dim,
                H=H,
                W=W,
                drop_path=0.0,
            ))
        self.downsample = PatchMerging(dim) if downsample else None
        self.out_dim = dim * 2 if downsample else dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x
