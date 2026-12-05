"""Pure-PyTorch D65 sRGB <-> CIE Lab color conversion for Task 2 colorization."""
from __future__ import annotations

import torch

# Standard CIE Lab threshold constants (where the cube-root curve switches to linear)
_LAB_EPSILON = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0

# D65 standard daylight white point (X_n, Y_n, Z_n)
_WHITE_X, _WHITE_Y, _WHITE_Z = 0.95047, 1.00000, 1.08883


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert an sRGB tensor in [0, 1] with shape [..., 3, H, W] to CIE Lab.

    Returns a tensor of the same shape where:
      - channel 0 is L* (lightness, in [0, 100])
      - channel 1 is a* (green to red, roughly [-86, +98])
      - channel 2 is b* (blue to yellow, roughly [-108, +95])
    """
    if rgb.ndim < 3 or rgb.shape[-3] != 3:
        raise ValueError("rgb must have shape [..., 3, H, W]")

    # 1. Undo sRGB gamma curve to get physically linear light values
    rgb = rgb.clamp(0.0, 1.0)
    linear = torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        torch.pow((rgb + 0.055) / 1.055, 2.4),
    )

    # 2. Convert linear RGB -> CIE XYZ (using standard D65 matrix)
    r = linear[..., 0, :, :]
    g = linear[..., 1, :, :]
    b = linear[..., 2, :, :]

    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    # 3. Divide by daylight white point, then apply Lab nonlinear compression
    xyz = torch.stack((x / _WHITE_X, y / _WHITE_Y, z / _WHITE_Z), dim=-3)
    f_xyz = torch.where(
        xyz > _LAB_EPSILON,
        torch.pow(xyz.clamp(min=_LAB_EPSILON), 1.0 / 3.0),
        (_LAB_KAPPA * xyz + 16.0) / 116.0,
    )

    fx = f_xyz[..., 0, :, :]
    fy = f_xyz[..., 1, :, :]
    fz = f_xyz[..., 2, :, :]

    # 4. Compute L*, a*, b*
    l_chan = 116.0 * fy - 16.0
    a_chan = 500.0 * (fx - fy)
    b_chan = 200.0 * (fy - fz)
    return torch.stack((l_chan, a_chan, b_chan), dim=-3)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert a CIE Lab tensor with shape [..., 3, H, W] back to sRGB in [0, 1]."""
    if lab.ndim < 3 or lab.shape[-3] != 3:
        raise ValueError("lab must have shape [..., 3, H, W]")

    l_chan = lab[..., 0, :, :]
    a_chan = lab[..., 1, :, :]
    b_chan = lab[..., 2, :, :]

    # 1. Reverse Lab equations back to normalized XYZ
    fy = (l_chan + 16.0) / 116.0
    fx = fy + a_chan / 500.0
    fz = fy - b_chan / 200.0
    f_xyz = torch.stack((fx, fy, fz), dim=-3)

    xyz = torch.where(
        f_xyz > (6.0 / 29.0),
        torch.pow(f_xyz, 3.0),
        (116.0 * f_xyz - 16.0) / _LAB_KAPPA,
    )

    x = xyz[..., 0, :, :] * _WHITE_X
    y = xyz[..., 1, :, :] * _WHITE_Y
    z = xyz[..., 2, :, :] * _WHITE_Z

    # 2. Convert CIE XYZ -> linear RGB (inverse D65 matrix)
    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    linear = torch.stack((r_lin, g_lin, b_lin), dim=-3).clamp(min=0.0)

    # 3. Re-apply sRGB gamma curve and clamp to [0, 1]
    srgb = torch.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * torch.pow(linear, 1.0 / 2.4) - 0.055,
    )
    return srgb.clamp(0.0, 1.0)
