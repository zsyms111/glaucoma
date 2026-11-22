"""Pure-PyTorch selective scan (Mamba / S6) kernel.

Implements ``y_t = C_t h_t + D u_t`` with ``h_t = exp(delta_t * A) h_{t-1} + (delta_t * B_t) u_t``,
matching the reference implementation in ``mamba_ssm/ops/selective_scan_interface.py``
but without any CUDA-kernel dependency.

The scan is sequential in the time dimension (Python for-loop). It is
correct, differentiable, and works on any device, but noticeably slower
than the fused CUDA kernel — keep sequence lengths modest (``L <= 2048``
works comfortably for 8 GB laptop GPUs at ``batch=4`` + AMP).

The forward signature mirrors ``selective_scan_fn`` so that later we can
flip to the CUDA path with minimal edits.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def selective_scan(
    u: torch.Tensor,           # (B, D, L) input sequence
    delta: torch.Tensor,       # (B, D, L) positive step sizes (post-softplus)
    A: torch.Tensor,           # (D, N)   log-magnitude of the diagonal state matrix
    B: torch.Tensor,           # (B, N, L) data-dependent state-input mixing
    C: torch.Tensor,           # (B, N, L) data-dependent state-output mixing
    D: torch.Tensor | None = None,   # (D,)  skip connection weights
    z: torch.Tensor | None = None,   # (B, D, L) optional SiLU gate
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
) -> torch.Tensor:
    """Sequential selective scan.

    Returns ``y`` of shape ``(B, D, L)``. Kept deliberately simple for
    clarity; callers that care about throughput should process the batch
    and heads dimensions in bulk (this function already does).
    """
    if delta_bias is not None:
        delta = delta + delta_bias.view(1, -1, 1)
    if delta_softplus:
        delta = F.softplus(delta)

    Bsz, Dim, L = u.shape
    N = A.shape[-1]

    # A is parameterised in log space so the diagonal stays stable & negative.
    A_neg = -torch.exp(A.float())                         # (D, N)

    # Broadcast-friendly shapes.
    delta_ = delta.unsqueeze(-2)                          # (B, D, 1, L)
    A_ = A_neg.to(delta_.dtype).view(1, Dim, N, 1)        # (1, D, N, 1)
    B_ = B.unsqueeze(1)                                   # (B, 1, N, L)
    C_ = C.unsqueeze(1)                                   # (B, 1, N, L)
    u_ = u.unsqueeze(-2)                                  # (B, D, 1, L)

    dA = torch.exp(delta_ * A_)                           # (B, D, N, L)
    dB = delta_ * B_                                      # (B, D, N, L)
    dBu = dB * u_                                         # (B, D, N, L)

    h = u.new_zeros(Bsz, Dim, N)
    ys = []
    for t in range(L):
        h = dA[..., t] * h + dBu[..., t]
        # y_t = sum over state dimension of C_t * h
        y_t = (C_[..., t] * h).sum(-1)                    # (B, D)
        ys.append(y_t)
    y = torch.stack(ys, dim=-1)                           # (B, D, L)

    if D is not None:
        y = y + D.to(u.dtype).view(1, -1, 1) * u
    if z is not None:
        y = y * F.silu(z)
    return y


class SSMBlock(nn.Module):
    """A single selective SSM block — the 1D building block of Mamba.

    Takes ``(B, L, d_model)``, produces ``(B, L, d_model)``.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        bias: bool = False,
        conv_bias: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.d_conv = d_conv

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=conv_bias,
        )
        self.act = nn.SiLU()
        # delta / B / C are all data-dependent low-rank projections from x.
        self.x_proj = nn.Linear(
            self.d_inner, d_state * 2 + self.d_inner // 8, bias=False,
        )
        self.dt_proj = nn.Linear(self.d_inner // 8, self.d_inner, bias=True)

        # Initialise dt so that softplus(dt_proj.bias) ~ log-uniform in [dt_min, dt_max].
        dt_init_std = (self.d_inner // 8) ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise ValueError(dt_init)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log1p(-torch.exp(-dt)).neg()  # inverse softplus
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True  # flag so weight_init routines skip this

        # A is initialised as S4D real: -1, -2, ..., -N replicated over channels (log space).
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))            # (d_inner, d_state)
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model) -> (B, L, d_model)."""
        B, L, _ = x.shape
        xz = self.in_proj(x)                                # (B, L, 2*d_inner)
        x_, z_ = xz.chunk(2, dim=-1)                        # each (B, L, d_inner)

        # Depthwise conv on the sequence dimension.
        x_c = x_.transpose(1, 2)                            # (B, d_inner, L)
        x_c = self.conv1d(x_c)[..., :L]
        x_c = self.act(x_c)                                 # (B, d_inner, L)

        # Data-dependent Δ, B, C.
        x_dbl = self.x_proj(x_c.transpose(1, 2))            # (B, L, 2N + d_inner//8)
        dt, Bp, Cp = torch.split(
            x_dbl,
            [self.d_inner // 8, self.d_state, self.d_state],
            dim=-1,
        )
        dt = self.dt_proj(dt)                               # (B, L, d_inner)
        dt = dt.transpose(1, 2)                             # (B, d_inner, L)
        Bp = Bp.transpose(1, 2)                             # (B, N, L)
        Cp = Cp.transpose(1, 2)                             # (B, N, L)

        y = selective_scan(
            u=x_c, delta=dt,
            A=self.A_log, B=Bp, C=Cp, D=self.D,
            z=z_.transpose(1, 2),
            delta_softplus=True,
        )                                                   # (B, d_inner, L)
        y = y.transpose(1, 2)                               # (B, L, d_inner)
        return self.out_proj(y)                             # (B, L, d_model)
