"""Polar-coordinate utilities.

W2 ships three pieces on top of W1's stub warps:

  - ``polar_warp_batch`` / ``inverse_polar_warp_batch`` — differentiable
    forward/inverse re-sampling (already present in W1).
  - ``disc_center_from_mask`` — oracle centre from a GT segmentation,
    used during training AND validation for the W2 PoC (a disc-
    localisation head is deferred to W5).
  - ``default_max_radius`` — picks a safe sampling radius that covers
    the whole feature map so the Cartesian inverse warp has no holes.
"""
from __future__ import annotations

import numpy as np
import torch


def polar_warp_batch(
    images: torch.Tensor,
    centres: torch.Tensor,
    max_radius: float | torch.Tensor,
    out_h: int,
    out_w: int,
) -> torch.Tensor:
    """Differentiable polar warp for a batch of 2D tensors.

    Args:
        images: (B, C, H, W) input (feature map or image).
        centres: (B, 2) with (cx, cy) in pixel coordinates.
        max_radius: scalar or (B,) maximum radius to sample.
        out_h: output height (radial samples).
        out_w: output width (angular samples).

    Returns:
        (B, C, out_h, out_w) polar-sampled tensor. Axis 2 = rho (0 = centre,
        out_h-1 = max_radius), axis 3 = theta (0 = 0 rad, out_w-1 ~= 2*pi).
    """
    B, C, H, W = images.shape
    device = images.device
    dtype = images.dtype

    if torch.is_tensor(max_radius):
        r = max_radius.to(device=device, dtype=dtype).view(B, 1, 1)
    else:
        r = torch.full((B, 1, 1), float(max_radius), device=device, dtype=dtype)

    rho = torch.linspace(0.0, 1.0, out_h, device=device, dtype=dtype).view(1, out_h, 1)
    theta = torch.linspace(0.0, 2 * np.pi, out_w + 1, device=device, dtype=dtype)[:-1].view(1, 1, out_w)

    rho_px = rho * r                                         # (B, out_h, 1)
    cx = centres[:, 0].view(B, 1, 1).to(dtype)
    cy = centres[:, 1].view(B, 1, 1).to(dtype)

    x = cx + rho_px * torch.cos(theta)
    y = cy + rho_px * torch.sin(theta)

    # Normalise to grid_sample convention: [-1, 1].
    x_n = 2.0 * x / max(W - 1, 1) - 1.0
    y_n = 2.0 * y / max(H - 1, 1) - 1.0
    grid = torch.stack([x_n, y_n], dim=-1)                   # (B, out_h, out_w, 2)

    return torch.nn.functional.grid_sample(
        images, grid, mode="bilinear", padding_mode="zeros", align_corners=True,
    )


def inverse_polar_warp_batch(
    polar_maps: torch.Tensor,
    centres: torch.Tensor,
    max_radius: float | torch.Tensor,
    out_h: int,
    out_w: int,
) -> torch.Tensor:
    """Inverse warp: polar map ``(B, C, R, T)`` -> Cartesian ``(B, C, out_h, out_w)``."""
    B, C, R, T = polar_maps.shape
    device = polar_maps.device
    dtype = polar_maps.dtype

    if torch.is_tensor(max_radius):
        radius = max_radius.to(device=device, dtype=dtype).view(B, 1, 1)
    else:
        radius = torch.full((B, 1, 1), float(max_radius), device=device, dtype=dtype)

    ys, xs = torch.meshgrid(
        torch.arange(out_h, device=device, dtype=dtype),
        torch.arange(out_w, device=device, dtype=dtype),
        indexing="ij",
    )
    cx = centres[:, 0].view(B, 1, 1).to(dtype)
    cy = centres[:, 1].view(B, 1, 1).to(dtype)
    dx = xs.unsqueeze(0) - cx
    dy = ys.unsqueeze(0) - cy
    rho = torch.sqrt(dx ** 2 + dy ** 2)                      # (B, out_h, out_w)
    theta = torch.atan2(dy, dx) % (2 * np.pi)                # (B, out_h, out_w)

    rho_n = 2.0 * (rho / radius).clamp(0.0, 1.0) - 1.0
    theta_n = 2.0 * theta / (2 * np.pi) - 1.0
    grid = torch.stack([theta_n, rho_n], dim=-1)             # (B, out_h, out_w, 2)

    out = torch.nn.functional.grid_sample(
        polar_maps, grid, mode="bilinear",
        padding_mode="zeros", align_corners=True,
    )
    return out


def disc_center_from_mask(
    masks: torch.Tensor,
    disc_class_min: int = 1,
) -> torch.Tensor:
    """Oracle disc centre = centroid of all pixels with class >= ``disc_class_min``.

    Args:
        masks: (B, H, W) integer class maps (0=bg, 1=disc_rim, 2=cup for our task).
        disc_class_min: any class >= this counts as disc (default 1, union of rim+cup).

    Returns:
        (B, 2) tensor of (cx, cy) in pixel coordinates. Falls back to the
        image centre for any sample with no disc pixels.
    """
    if masks.dim() != 3:
        raise ValueError(f"masks must be (B, H, W), got shape {tuple(masks.shape)}")
    B, H, W = masks.shape
    device = masks.device

    fg = (masks >= disc_class_min).float()                   # (B, H, W)
    ys = torch.arange(H, device=device, dtype=torch.float32).view(1, H, 1)
    xs = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, W)

    total = fg.sum(dim=(1, 2))                               # (B,)
    cx = (fg * xs).sum(dim=(1, 2)) / total.clamp(min=1.0)
    cy = (fg * ys).sum(dim=(1, 2)) / total.clamp(min=1.0)

    # Fallback to image centre if a mask is empty.
    empty = total < 1.0
    if empty.any():
        cx = torch.where(empty, torch.full_like(cx, (W - 1) / 2.0), cx)
        cy = torch.where(empty, torch.full_like(cy, (H - 1) / 2.0), cy)

    return torch.stack([cx, cy], dim=-1)                     # (B, 2)


def default_max_radius(h: int, w: int, centres: torch.Tensor) -> torch.Tensor:
    """Conservative ``max_radius`` that covers every pixel of the feature map.

    Picks ``max over the four corners of the Euclidean distance from the centre``.
    This guarantees the Cartesian inverse warp has no out-of-polar holes.
    """
    device = centres.device
    dtype = centres.dtype
    cx = centres[:, 0]
    cy = centres[:, 1]
    corners_x = torch.tensor([0.0, float(w - 1), 0.0, float(w - 1)], device=device, dtype=dtype)
    corners_y = torch.tensor([0.0, 0.0, float(h - 1), float(h - 1)], device=device, dtype=dtype)
    dx = corners_x.view(1, 4) - cx.view(-1, 1)
    dy = corners_y.view(1, 4) - cy.view(-1, 1)
    d = torch.sqrt(dx ** 2 + dy ** 2).max(dim=1).values      # (B,)
    return d
