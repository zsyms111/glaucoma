"""2D Visual State-Space (VSS) block — the spatial wrapper around ``SSMBlock``.

Flattens an ``(B, H, W, C)`` feature map to a 1D sequence in four
directions (H-forward, H-backward, W-forward, W-backward), runs one
``SSMBlock`` per direction, and fuses the outputs by sum-then-LayerNorm.

Four-direction scan gives the network full non-causal spatial context,
which is what makes VM-UNet-style Mamba backbones competitive with
Transformers on dense-prediction tasks. In W1 PoC we use 2 directions
(H-forward + W-forward) to cut sequence work roughly in half; we can
flip to 4-direction once we move off the pure-Python scan.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .ssm import SSMBlock


class VSSBlock(nn.Module):
    """Single VSS block: LayerNorm -> multi-direction SSM -> residual + MLP."""

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        expand: int = 2,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        directions: tuple[str, ...] = ("h_fwd", "w_fwd"),
    ):
        super().__init__()
        for d in directions:
            if d not in {"h_fwd", "h_bwd", "w_fwd", "w_bwd"}:
                raise ValueError(f"unknown scan direction: {d}")
        self.directions = directions
        self.norm1 = nn.LayerNorm(dim)
        self.ssm_branches = nn.ModuleList([
            SSMBlock(dim, d_state=d_state, expand=expand) for _ in directions
        ])
        self.branch_weight = nn.Parameter(torch.ones(len(directions)) / len(directions))

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.drop_path = _DropPath(drop_path) if drop_path > 0 else nn.Identity()

    @staticmethod
    def _to_seq(x: torch.Tensor, direction: str) -> torch.Tensor:
        """(B, H, W, C) -> (B, L, C) in the specified scan order."""
        B, H, W, C = x.shape
        if direction == "h_fwd":
            seq = x.reshape(B, H * W, C)
        elif direction == "h_bwd":
            seq = x.flip(dims=(1,)).reshape(B, H * W, C)
        elif direction == "w_fwd":
            seq = x.transpose(1, 2).reshape(B, H * W, C)
        elif direction == "w_bwd":
            seq = x.transpose(1, 2).flip(dims=(1,)).reshape(B, H * W, C)
        else:
            raise ValueError(direction)
        return seq

    @staticmethod
    def _from_seq(seq: torch.Tensor, shape_hwc: tuple[int, int, int], direction: str) -> torch.Tensor:
        """Inverse of ``_to_seq`` - reshape ``(B, L, C)`` back to ``(B, H, W, C)``."""
        B = seq.size(0)
        H, W, C = shape_hwc
        if direction == "h_fwd":
            return seq.reshape(B, H, W, C)
        if direction == "h_bwd":
            return seq.reshape(B, H, W, C).flip(dims=(1,))
        if direction == "w_fwd":
            return seq.reshape(B, W, H, C).transpose(1, 2)
        if direction == "w_bwd":
            return seq.reshape(B, W, H, C).flip(dims=(1,)).transpose(1, 2)
        raise ValueError(direction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, H, W, C) -> (B, H, W, C)."""
        B, H, W, C = x.shape
        shape_hwc = (H, W, C)

        # ---- SSM branch (residual with normalisation pre-scan).
        normed = self.norm1(x)
        branch_outs = []
        w = torch.softmax(self.branch_weight, dim=0)
        for wi, direction, ssm in zip(w, self.directions, self.ssm_branches):
            seq = self._to_seq(normed, direction)           # (B, L, C)
            seq = ssm(seq)                                  # (B, L, C)
            branch_outs.append(wi * self._from_seq(seq, shape_hwc, direction))
        ssm_out = torch.stack(branch_outs, dim=0).sum(0)    # (B, H, W, C)

        x = x + self.drop_path(ssm_out)

        # ---- MLP branch.
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class _DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x.div(keep) * mask


class VSSStage(nn.Module):
    """Stack of VSS blocks at a fixed resolution, with optional patch-merging downsample."""

    def __init__(
        self,
        dim: int,
        depth: int,
        d_state: int = 16,
        expand: int = 2,
        mlp_ratio: float = 4.0,
        drop_path: float | list[float] = 0.0,
        directions: tuple[str, ...] = ("h_fwd", "w_fwd"),
        downsample: bool = False,
    ):
        super().__init__()
        if isinstance(drop_path, (int, float)):
            drop_paths = [float(drop_path)] * depth
        else:
            drop_paths = list(drop_path)
            assert len(drop_paths) == depth
        self.blocks = nn.ModuleList([
            VSSBlock(
                dim=dim,
                d_state=d_state,
                expand=expand,
                mlp_ratio=mlp_ratio,
                drop_path=dp,
                directions=directions,
            )
            for dp in drop_paths
        ])
        if downsample:
            self.downsample = PatchMerging(dim)
        else:
            self.downsample = None
        self.out_dim = dim * 2 if downsample else dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class PatchMerging(nn.Module):
    """2x downsample + 2x channel expand, operating on (B, H, W, C)."""

    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        # elementwise_affine=False: drop gamma/beta. The LN bias in particular
        # accumulates CE-gradient DC-offset over all spatial positions (~O(HW))
        # — at stage0 this dominated clip_grad_norm (6e3 vs ~1 everywhere else)
        # and froze the optimiser. The following Linear handles any needed
        # affine transform.
        self.norm = nn.LayerNorm(4 * dim, elementwise_affine=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        # Pad to even H, W if needed.
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad_w, 0, pad_h))
            H += pad_h
            W += pad_w
        x0 = x[:, 0::2, 0::2, :]                            # (B, H/2, W/2, C)
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)             # (B, H/2, W/2, 4C)
        x = self.norm(x)
        return self.reduction(x)                            # (B, H/2, W/2, 2C)


class PatchExpanding(nn.Module):
    """Inverse of PatchMerging: 2x upsample, halve channel."""

    def __init__(self, dim: int):
        super().__init__()
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(dim // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        x = self.expand(x)                                  # (B, H, W, 2C)
        x = x.reshape(B, H, W, 2, 2, C // 2)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, H * 2, W * 2, C // 2)
        return self.norm(x)
