"""Pure-PyTorch D65 sRGB <-> CIE Lab conversion and sample prep for colorization."""
from __future__ import annotations

import numpy as np
from PIL import Image
import torch

# From src/models/contracts.py (Ahmed): resizes/centers an image onto a white square
# and returns (canvas_pil, boolean_content_mask, content_box) matching M1 geometry.
from src.models.contracts import fit_and_pad_with_mask

# From src/data/transforms.py (M1): pinned ImageNet RGB mean and std ((R,G,B), (R,G,B)).
from .transforms import IMAGENET_NORMALIZATION

# Standard CIE Lab threshold constants (where the cube-root curve switches to linear)
_LAB_EPSILON = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0

# D65 standard daylight white point (X_n, Y_n, Z_n)
_WHITE_X, _WHITE_Y, _WHITE_Z = 0.95047, 1.00000, 1.08883

# Reshape ImageNet mean/std from [3] -> [3, 1, 1] so they broadcast over [3, H, W]
_IMAGENET_MEAN = torch.tensor(IMAGENET_NORMALIZATION[0], dtype=torch.float32).view(3, 1, 1)
_IMAGENET_STD = torch.tensor(IMAGENET_NORMALIZATION[1], dtype=torch.float32).view(3, 1, 1)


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


def prepare_colorization_sample(
    img: Image.Image, *, image_size: int = 224, horizontal_flip: bool = False
) -> dict[str, torch.Tensor]:
    """Turn one RGB PIL image into model inputs, Lab ab targets, and content mask.

    Returns a dict with:
      - encoder_input: [3, H, W] ImageNet-normalized grayscale for ConvNeXtBackbone
      - l_norm:        [1, H, W] grayscale lightness in [0, 1] for High-Res L skip
      - ab_target:     [2, H, W] scaled (a*, b*) / 128.0 strictly inside (-1, 1)
      - content_mask:  [1, H, W] 1.0 on real photo pixels, 0.0 on white padding
    """
    # Called from src/models/contracts.py:
    # Pads the image to (image_size x image_size) over white and gives mask_np (True on photo, False on white border).
    canvas, mask_np, _ = fit_and_pad_with_mask(img, size=image_size)

    # Flip both the image and its mask left-to-right together so they stay aligned
    if horizontal_flip:
        canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask_np = np.ascontiguousarray(mask_np[:, ::-1])

    # Convert PIL uint8 (H, W, 3) in [0, 255] -> float32 PyTorch tensor (3, H, W) in [0, 1]
    rgb_np = np.asarray(canvas, dtype=np.float32) / 255.0
    rgb = torch.from_numpy(rgb_np).permute(2, 0, 1).contiguous()

    # Called from this file (above): splits [3, H, W] sRGB into [L*, a*, b*]
    lab = rgb_to_lab(rgb)
    l_norm = (lab[0:1] / 100.0).clamp(0.0, 1.0)
    ab_target = lab[1:3] / 128.0

    # Replicate L to 3 channels and normalize with _IMAGENET_MEAN / _IMAGENET_STD (from src/data/transforms.py)
    encoder_input = (l_norm.repeat(3, 1, 1) - _IMAGENET_MEAN) / _IMAGENET_STD
    content_mask = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0)

    return {
        "encoder_input": encoder_input,
        "l_norm": l_norm,
        "ab_target": ab_target,
        "content_mask": content_mask,
    }

