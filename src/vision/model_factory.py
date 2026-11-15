from __future__ import annotations

from typing import Optional

from src.vision.model_registry import (
    VisionModelRegistry,
    VisionModelSpec,
)


class _ConvBlock:
    """Lazy namespace marker; actual module is defined inside the factory."""


def _build_tiny_unet(torch, num_classes: int):
    nn = torch.nn

    class ConvBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.layers(x)

    class TinyUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1 = ConvBlock(3, 16)
            self.enc2 = ConvBlock(16, 32)
            self.bottleneck = ConvBlock(32, 64)

            self.pool = nn.MaxPool2d(2)

            self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec2 = ConvBlock(64, 32)

            self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.dec1 = ConvBlock(32, 16)

            self.head = nn.Conv2d(16, num_classes, 1)

        def forward(self, x):
            enc1 = self.enc1(x)
            enc2 = self.enc2(self.pool(enc1))
            bottleneck = self.bottleneck(self.pool(enc2))

            dec2 = self.up2(bottleneck)
            if dec2.shape[-2:] != enc2.shape[-2:]:
                dec2 = torch.nn.functional.interpolate(
                    dec2,
                    size=enc2.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            dec2 = self.dec2(torch.cat([dec2, enc2], dim=1))

            dec1 = self.up1(dec2)
            if dec1.shape[-2:] != enc1.shape[-2:]:
                dec1 = torch.nn.functional.interpolate(
                    dec1,
                    size=enc1.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            dec1 = self.dec1(torch.cat([dec1, enc1], dim=1))

            return self.head(dec1)

    return TinyUNet()


class VisionModelFactory:
    """
    Constructs registered vision architectures.

    This version only supports random initialization. It never downloads
    pretrained weights or loads model checkpoints.
    """

    def __init__(self, registry: Optional[VisionModelRegistry] = None):
        self.registry = registry or VisionModelRegistry()

    def get_spec(self, model_id: str) -> VisionModelSpec:
        return self.registry.get(model_id)

    def create(
        self,
        model_id: str,
        num_classes: int,
        device: Optional[str] = "auto",
        pretrained: bool = False,
    ):
        if not isinstance(num_classes, int) or isinstance(num_classes, bool):
            raise TypeError("num_classes must be an integer.")

        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        if not isinstance(pretrained, bool):
            raise TypeError("pretrained must be a boolean.")

        if pretrained:
            raise ValueError(
                "Pretrained weights are disabled. "
                "Verify competition policy before enabling them."
            )

        spec = self.registry.get(model_id)

        try:
            import torch
            from torchvision import models
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch and TorchVision are required to create vision models."
            ) from exc

        if device is None or str(device).strip().lower() == "auto":
            target_device = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu"
            )
        else:
            try:
                target_device = torch.device(device)
            except (TypeError, RuntimeError) as exc:
                raise ValueError(f"Invalid device: {device}") from exc

        if target_device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA device requested, but CUDA is not available."
                )
            try:
                torch.cuda.get_device_properties(target_device)
            except Exception as exc:
                raise ValueError(
                    f"CUDA device is unavailable: {target_device}"
                ) from exc

        if spec.model_id == "mobilenet_v3_small":
            model = models.mobilenet_v3_small(
                weights=None,
                num_classes=num_classes,
            )

        elif spec.model_id == "resnet18":
            model = models.resnet18(
                weights=None,
                num_classes=num_classes,
            )

        elif spec.model_id == "fasterrcnn_mobilenet_v3_large_320_fpn":
            model = models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
                weights=None,
                weights_backbone=None,
                num_classes=num_classes,
            )

        elif spec.model_id == "deeplabv3_mobilenet_v3_large":
            model = models.segmentation.deeplabv3_mobilenet_v3_large(
                weights=None,
                weights_backbone=None,
                num_classes=num_classes,
                aux_loss=False,
            )

        elif spec.model_id == "tiny_unet":
            model = _build_tiny_unet(torch, num_classes)

        else:
            raise NotImplementedError(
                f"No factory implementation for model: {spec.model_id}"
            )

        model = model.to(target_device)
        model.train()
        return model
