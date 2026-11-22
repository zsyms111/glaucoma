"""Frequency-Spatial Fusion (FSF) block — the W3 contribution.

Applies a learnable complex filter to the theta-axis DFT of the polar
feature map. The theta axis is periodic (0 -> 2*pi), so rFFT along it
decomposes the signal into angular harmonics; a learnable filter can
emphasise or suppress specific harmonics per (rho, channel). This is
complementary to PASS: PASS captures local radial/circular context via
SSM scan, FSF captures global angular spectral structure.

Design — "pure spectral residual" (post W3 v1 ablation):

  Earlier version wrapped filter + an MLP branch in a GFNet-style block.
  W3 v1 trained with that design was -0.0073 vs W2 (0.8571 vs 0.8644);
  diagnosis showed ~2.8M of the 3.8M new params were MLP, redundant with
  the PASSBlock MLP sitting right before it, so capacity leaked into a
  sibling pathway rather than the spectral one. v2 drops the MLP branch
  so FSF does exactly one job: an additive complex-filter residual on
  the theta-axis FFT. Parameter count collapses ~3x (1M instead of 3.8M)
  and the ablation "W2 vs W2+FSF" now isolates the frequency filter
  contribution cleanly.

  Filter initialisation: real=ones, imag=zeros, so H(omega)=1 for all
  omega — identity passthrough at epoch 0. This means FSF starts
  strictly equal to the W2 model; training can only move metrics up
  from there. (v1 used randn*0.02 which zeroes out spectra and needs
  the LayerScale to mask noise; equivalent but more fragile.)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .vss_block import _DropPath


class FSFBlock(nn.Module):
    """Frequency-Spatial Fusion block (pure spectral residual).

    Input / output: ``(B, H=rho, W=theta, C)``.

    Args:
        dim: channel width.
        H: rho resolution at this stage.
        W: theta resolution at this stage. rFFT output length = W // 2 + 1.
        drop_path: stochastic depth prob.
        layer_scale_init: LayerScale gamma init (matches PASSBlock).
    """

    def __init__(
        self,
        dim: int,
        H: int,
        W: int,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-4,
    ):
        super().__init__()
        self.H = H
        self.W = W
        W_fft = W // 2 + 1

        # Non-affine LayerNorm: bias+weight both dropped to avoid the
        # DC-over-positions grad spike (same fix as in PASSBlock).
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)

        # Identity filter at init: H(omega) = 1 + 0j for every bin, so
        # irfft(filter * rfft(x)) == x at epoch 0 and FSF starts as an
        # exact no-op. Training can then push filter away from identity
        # wherever spectral emphasis helps. Tag _no_weight_decay so
        # AdamW does not drag the identity toward zero during warmup
        # (matches the LayerScale tag in PASSBlock).
        self.filter_real = nn.Parameter(torch.ones(H, W_fft, dim))
        self.filter_imag = nn.Parameter(torch.zeros(H, W_fft, dim))
        self.filter_real._no_weight_decay = True
        self.filter_imag._no_weight_decay = True

        self.drop_path = _DropPath(drop_path) if drop_path > 0 else nn.Identity()

        # LayerScale per channel, init near-identity so the block starts
        # as a near-no-op and gamma grows under training.
        self.ls1 = nn.Parameter(torch.full((dim,), layer_scale_init))
        self.ls1._no_weight_decay = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        if H != self.H or W != self.W:
            raise ValueError(
                f"FSFBlock expects (H, W)=({self.H}, {self.W}), got ({H}, {W})"
            )

        # FFT is numerically sensitive; promote to fp32 even under
        # autocast so the filter multiply + iFFT round-trip stays
        # well-conditioned.
        normed = self.norm1(x)
        normed32 = normed.float()
        x_fft = torch.fft.rfft(normed32, dim=2, norm="ortho")      # complex64
        filt = torch.complex(self.filter_real, self.filter_imag)   # (H, W_fft, C)
        x_fft = x_fft * filt                                       # broadcast over B
        freq = torch.fft.irfft(x_fft, n=W, dim=2, norm="ortho")    # (B, H, W, C)
        freq = freq.to(x.dtype)

        x = x + self.drop_path(self.ls1 * freq)
        return x
