"""ConvNeXt segmenter and the pinned PolypGen DeepLabV3+ baseline."""

import sys
from importlib import import_module
from pathlib import Path
from subprocess import check_output

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.transforms import Normalize


BENCHMARK_COMMIT = "b79106f6a65bac5cd25937e048901550dd45961c"
PARAMETERS = {"convnext": 28_034_305, "deeplab": 58_748_833}

ENCODER_WEIGHTS = ConvNeXt_Tiny_Weights.IMAGENET1K_V1


def conv_norm_gelu(in_channels, out_channels, kernel_size, *, stride=1, padding=0):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, bias=False,
        ),
        nn.GroupNorm(8, out_channels, eps=1e-5, affine=True),
        nn.GELU(),
    )


def separable_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, in_channels, 3,
            padding=1, groups=in_channels, bias=False,
        ),
        conv_norm_gelu(in_channels, out_channels, 1),
    )


def upsample_2x(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class PolypNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ENCODER_WEIGHTS if pretrained else None
        features = convnext_tiny(weights=weights, progress=False).features
        self.encoder = nn.ModuleList([
            features[:2], features[2:4], features[4:6], features[6:8],
        ])
        imagenet = ENCODER_WEIGHTS.transforms()
        self.normalize = Normalize(imagenet.mean, imagenet.std)
        self.projections = nn.ModuleList([
            conv_norm_gelu(96, 48, 1),
            conv_norm_gelu(192, 64, 1),
            conv_norm_gelu(384, 96, 1),
            conv_norm_gelu(768, 128, 1),
        ])
        self.rgb_skip = conv_norm_gelu(3, 16, 3, stride=2, padding=1)
        self.d4 = separable_conv(128, 128)
        self.d3 = separable_conv(224, 96)
        self.d2 = separable_conv(160, 64)
        self.d1 = separable_conv(112, 48)
        self.d0 = separable_conv(64, 32)
        self.mask_head = nn.Conv2d(32, 1, 1, bias=True)

    def decode(self, rgb):
        rgb = self.normalize(rgb)
        features = rgb
        projected = []
        for stage, projection in zip(self.encoder, self.projections):
            features = stage(features)
            projected.append(projection(features))
        p1, p2, p3, p4 = projected

        d4 = self.d4(p4)
        d3 = self.d3(torch.cat((upsample_2x(d4), p3), dim=1))
        d2 = self.d2(torch.cat((upsample_2x(d3), p2), dim=1))
        d1 = self.d1(torch.cat((upsample_2x(d2), p1), dim=1))
        return self.d0(torch.cat((upsample_2x(d1), self.rgb_skip(rgb)), dim=1))

    def forward(self, rgb):
        return upsample_2x(self.mask_head(self.decode(rgb)))


class DeepLabBaseline(nn.Module):
    def __init__(self, benchmark_network, pretrained=True):
        super().__init__()
        self.segmenter = benchmark_network.deeplabv3plus_resnet101(
            num_classes=1,
            output_stride=16,
            pretrained_backbone=pretrained,
        )
        self.normalize = Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        for layer in self.encoder.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.momentum = 0.01

    @property
    def encoder(self):
        return self.segmenter.backbone

    def forward(self, rgb):
        return self.segmenter(self.normalize(rgb))


def load_benchmark(path):
    if path is None or not path.is_dir():
        raise ValueError("DeepLabV3+ requires --benchmark-dir pointing to the pinned checkout")
    git = ["git", "-C", str(path)]
    commit = check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if commit != BENCHMARK_COMMIT:
        raise ValueError(f"Expected benchmark revision {BENCHMARK_COMMIT}, found {commit}")
    if check_output([*git, "status", "--porcelain", "--", "network"], text=True).strip():
        raise ValueError("Use a clean benchmark checkout. The runner applies the import fix in memory.")

    old_import = "torchvision.models.utils"
    added_alias = old_import not in sys.modules
    if added_alias:
        sys.modules[old_import] = torch.hub
    sys.path.insert(0, str(path))
    try:
        network = import_module("network")
    finally:
        sys.path.pop(0)
        if added_alias:
            del sys.modules[old_import]
    if Path(network.__file__).resolve().parent != (path / "network").resolve():
        raise RuntimeError("Python loaded a different network package")
    return network


def build_model(architecture, benchmark_dir=None, *, pretrained=True):
    if architecture == "convnext":
        model = PolypNet(pretrained=pretrained)
    else:
        model = DeepLabBaseline(load_benchmark(benchmark_dir), pretrained=pretrained)
    if sum(parameter.numel() for parameter in model.parameters()) != PARAMETERS[architecture]:
        raise RuntimeError(f"Unexpected parameter count for {architecture}")
    return model
