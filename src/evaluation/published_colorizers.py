"""Published colorizers (Zhang et al. ECCV 2016 and SIGGRAPH 2017) as Task 2 benchmarks.

The two networks are re-implemented here layer for layer from the authors' BSD-2
release (https://github.com/richzhang/colorization), so their released weights
load with ``strict=True`` and no extra package is needed. The weights are fetched
once by :func:`torch.hub.load_state_dict_from_url` from the authors' S3 bucket and
pinned by SHA-256 (the hash prefix is in the file name).

:class:`PublishedColorizer` wraps either network in the Task 2 model contract,
``forward(encoder_input, l_norm) -> ab / 128``, so it is scored by
:func:`src.evaluation.colorization_metrics.evaluate_colorization_model` with the
same rows, padding, masks and metrics as our trained colorizer. Following the
authors' demo, ``L`` is resized to 256x256, colorized, and the predicted ``ab`` is
resized back to the canvas size and paired with the original ``L``. SIGGRAPH17 is
run without user hints (automatic mode).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["ECCV16Generator", "PUBLISHED_WEIGHTS", "PublishedColorizer", "SIGGRAPH17Generator"]

PUBLISHED_WEIGHTS = {
    "eccv16": "https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth",
    "siggraph17": "https://colorizers.s3.us-east-2.amazonaws.com/siggraph17-df00044c.pth",
}

_L_CENT, _L_NORM, _AB_NORM = 50.0, 100.0, 110.0


def _convs(channels: list[tuple[int, int]], *, stride_last: int = 1, dilation: int = 1,
           norm: bool = True) -> list[nn.Module]:
    layers: list[nn.Module] = []
    for index, (cin, cout) in enumerate(channels):
        stride = stride_last if index == len(channels) - 1 else 1
        layers += [nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=True),
                   nn.ReLU(True)]
    if norm:
        layers.append(nn.BatchNorm2d(channels[-1][1]))
    return layers


class ECCV16Generator(nn.Module):
    """Zhang, Isola, Efros. Colorful Image Colorization. ECCV 2016."""

    def __init__(self) -> None:
        super().__init__()
        self.model1 = nn.Sequential(*_convs([(1, 64), (64, 64)], stride_last=2))
        self.model2 = nn.Sequential(*_convs([(64, 128), (128, 128)], stride_last=2))
        self.model3 = nn.Sequential(*_convs([(128, 256), (256, 256), (256, 256)], stride_last=2))
        self.model4 = nn.Sequential(*_convs([(256, 512), (512, 512), (512, 512)]))
        self.model5 = nn.Sequential(*_convs([(512, 512)] * 3, dilation=2))
        self.model6 = nn.Sequential(*_convs([(512, 512)] * 3, dilation=2))
        self.model7 = nn.Sequential(*_convs([(512, 512)] * 3))
        self.model8 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1, bias=True), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1, bias=True), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1, bias=True), nn.ReLU(True),
            nn.Conv2d(256, 313, 1, bias=True),
        )
        self.softmax = nn.Softmax(dim=1)
        self.model_out = nn.Conv2d(313, 2, 1, bias=False)
        self.upsample4 = nn.Upsample(scale_factor=4, mode="bilinear")

    def forward(self, lightness: torch.Tensor) -> torch.Tensor:
        """``lightness`` is CIE L in [0, 100]; returns ab in Lab units at the input size."""
        x = (lightness - _L_CENT) / _L_NORM
        for block in (self.model1, self.model2, self.model3, self.model4, self.model5, self.model6,
                      self.model7, self.model8):
            x = block(x)
        return self.upsample4(self.model_out(self.softmax(x))) * _AB_NORM


class SIGGRAPH17Generator(nn.Module):
    """Zhang et al. Real-Time User-Guided Image Colorization with Learned Deep Priors. SIGGRAPH 2017."""

    def __init__(self) -> None:
        super().__init__()
        self.model1 = nn.Sequential(*_convs([(4, 64), (64, 64)]))
        self.model2 = nn.Sequential(*_convs([(64, 128), (128, 128)]))
        self.model3 = nn.Sequential(*_convs([(128, 256), (256, 256), (256, 256)]))
        self.model4 = nn.Sequential(*_convs([(256, 512), (512, 512), (512, 512)]))
        self.model5 = nn.Sequential(*_convs([(512, 512)] * 3, dilation=2))
        self.model6 = nn.Sequential(*_convs([(512, 512)] * 3, dilation=2))
        self.model7 = nn.Sequential(*_convs([(512, 512)] * 3))
        self.model8up = nn.Sequential(nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1, bias=True))
        self.model3short8 = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1, bias=True))
        self.model8 = nn.Sequential(nn.ReLU(True), *_convs([(256, 256), (256, 256)]))
        self.model9up = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1, bias=True))
        self.model2short9 = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1, bias=True))
        self.model9 = nn.Sequential(nn.ReLU(True), nn.Conv2d(128, 128, 3, padding=1, bias=True), nn.ReLU(True),
                                    nn.BatchNorm2d(128))
        self.model10up = nn.Sequential(nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1, bias=True))
        self.model1short10 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1, bias=True))
        self.model10 = nn.Sequential(nn.ReLU(True), nn.Conv2d(128, 128, 3, padding=1, bias=True),
                                     nn.LeakyReLU(negative_slope=0.2))
        self.model_class = nn.Sequential(nn.Conv2d(256, 529, 1, bias=True))
        self.model_out = nn.Sequential(nn.Conv2d(128, 2, 1, bias=True), nn.Tanh())

    def forward(self, lightness: torch.Tensor) -> torch.Tensor:
        """Automatic mode (no hints): ``lightness`` is CIE L in [0, 100]; returns ab in Lab units."""
        # Same as the authors' release (colorizers/siggraph17.py): with no user hints the ab
        # hint channels and the hint mask are all zero. Shifting the mask to -0.5 (as the
        # older interactive code did) tells the network "no information" in a way these
        # weights were not released for and drops it ~5 dB below the grayscale input.
        zeros = torch.zeros_like(lightness)
        x = torch.cat(((lightness - _L_CENT) / _L_NORM, zeros, zeros, zeros), dim=1)
        conv1_2 = self.model1(x)
        conv2_2 = self.model2(conv1_2[:, :, ::2, ::2])
        conv3_3 = self.model3(conv2_2[:, :, ::2, ::2])
        conv4_3 = self.model4(conv3_3[:, :, ::2, ::2])
        conv7_3 = self.model7(self.model6(self.model5(conv4_3)))
        conv8_3 = self.model8(self.model8up(conv7_3) + self.model3short8(conv3_3))
        conv9_3 = self.model9(self.model9up(conv8_3) + self.model2short9(conv2_2))
        conv10_2 = self.model10(self.model10up(conv9_3) + self.model1short10(conv1_2))
        return self.model_out(conv10_2) * _AB_NORM


_GENERATORS = {"eccv16": ECCV16Generator, "siggraph17": SIGGRAPH17Generator}


class PublishedColorizer(nn.Module):
    """Task 2 contract wrapper: ``forward(encoder_input, l_norm)`` returns ``ab / 128`` in (-1, 1)."""

    def __init__(self, name: str, *, pretrained: bool = True, work_size: int = 256) -> None:
        super().__init__()
        if name not in _GENERATORS:
            raise ValueError(f"unknown published colorizer {name!r}; choose from {sorted(_GENERATORS)}")
        self.name = name
        self.work_size = work_size
        self.generator = _GENERATORS[name]()
        if pretrained:
            state = torch.hub.load_state_dict_from_url(PUBLISHED_WEIGHTS[name], map_location="cpu",
                                                       check_hash=True, progress=False)
            self.generator.load_state_dict(state, strict=True)
        self.generator.eval()

    def forward(self, encoder_input: torch.Tensor, l_norm: torch.Tensor) -> torch.Tensor:
        # The released weights were trained in float32 and their unnormalised conv
        # activations overflow float16, so the masked-loss pass that the evaluator runs
        # under CUDA autocast would turn into inf/NaN. Always run them in float32.
        size = l_norm.shape[-2:]
        with torch.autocast(device_type=l_norm.device.type, enabled=False):
            lightness = F.interpolate(l_norm.float() * 100.0, size=(self.work_size, self.work_size),
                                      mode="bilinear", align_corners=False)
            ab = self.generator(lightness)
            ab = F.interpolate(ab, size=size, mode="bilinear", align_corners=False)
            return (ab / 128.0).clamp(-0.999, 0.999)
