from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class VisionModelSpec:
    model_id: str
    display_name: str
    task_type: str
    architecture: str
    framework: str
    input_size: tuple[int, int]
    compatible_annotation_formats: tuple[str, ...]
    output_contract: str
    supports_pretrained: bool = False
    num_classes_includes_background: bool = False
    description: str = ""


DEFAULT_MODEL_SPECS = (
    VisionModelSpec(
        model_id="mobilenet_v3_small",
        display_name="MobileNetV3-Small",
        task_type="classification",
        architecture="mobilenet_v3_small",
        framework="torchvision",
        input_size=(224, 224),
        compatible_annotation_formats=("imagefolder", "class_index"),
        output_contract="logits: Tensor[B, num_classes]",
        description="Lightweight image classification model.",
    ),
    VisionModelSpec(
        model_id="resnet18",
        display_name="ResNet18",
        task_type="classification",
        architecture="resnet18",
        framework="torchvision",
        input_size=(224, 224),
        compatible_annotation_formats=("imagefolder", "class_index"),
        output_contract="logits: Tensor[B, num_classes]",
        description="Residual convolutional image classification baseline.",
    ),
    VisionModelSpec(
        model_id="fasterrcnn_mobilenet_v3_large_320_fpn",
        display_name="Faster R-CNN MobileNetV3-320",
        task_type="detection",
        architecture="fasterrcnn_mobilenet_v3_large_320_fpn",
        framework="torchvision",
        input_size=(320, 320),
        compatible_annotation_formats=(
            "yolo",
            "coco_detection",
            "pascal_voc",
        ),
        output_contract=(
            "training: loss dictionary; evaluation: list of boxes, labels, scores"
        ),
        num_classes_includes_background=True,
        description=(
            "Two-stage object detector. num_classes includes background class 0."
        ),
    ),
    VisionModelSpec(
        model_id="deeplabv3_mobilenet_v3_large",
        display_name="DeepLabV3 MobileNetV3",
        task_type="segmentation",
        architecture="deeplabv3_mobilenet_v3_large",
        framework="torchvision",
        input_size=(256, 256),
        compatible_annotation_formats=("semantic_mask",),
        output_contract="dict with out: Tensor[B, num_classes, H, W]",
        description="Semantic segmentation model.",
    ),
    VisionModelSpec(
        model_id="tiny_unet",
        display_name="Tiny U-Net",
        task_type="segmentation",
        architecture="tiny_unet",
        framework="pytorch",
        input_size=(256, 256),
        compatible_annotation_formats=("semantic_mask",),
        output_contract="logits: Tensor[B, num_classes, H, W]",
        description=(
            "Small U-Net implementation for baseline experiments. "
            "Not equivalent to a validated production architecture."
        ),
    ),
)


class VisionModelRegistry:
    """Metadata registry for explicitly supported vision architectures."""

    VALID_TASKS = {"classification", "detection", "segmentation"}

    def __init__(
        self,
        specs: Optional[tuple[VisionModelSpec, ...] | list[VisionModelSpec]] = None,
    ):
        self._specs: dict[str, VisionModelSpec] = {}

        initial_specs = DEFAULT_MODEL_SPECS if specs is None else specs
        for spec in initial_specs:
            self.register(spec)

    def register(self, spec: VisionModelSpec) -> None:
        if not isinstance(spec, VisionModelSpec):
            raise TypeError("spec must be a VisionModelSpec.")

        model_id = spec.model_id.strip().lower()
        if not model_id:
            raise ValueError("model_id cannot be empty.")

        if model_id != spec.model_id:
            raise ValueError("model_id must already be lowercase and normalized.")

        if model_id in self._specs:
            raise ValueError(f"Model already registered: {model_id}")

        if spec.task_type not in self.VALID_TASKS:
            raise ValueError(f"Unsupported task_type: {spec.task_type}")

        if (
            not isinstance(spec.input_size, tuple)
            or len(spec.input_size) != 2
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
                for value in spec.input_size
            )
        ):
            raise ValueError("input_size must contain two positive integers.")

        if spec.supports_pretrained:
            raise ValueError(
                "Pretrained support is disabled in this registry version."
            )

        self._specs[model_id] = spec

    def get(self, model_id: str) -> VisionModelSpec:
        if not isinstance(model_id, str):
            raise TypeError("model_id must be a string.")

        key = model_id.strip().lower()
        try:
            return self._specs[key]
        except KeyError:
            available = ", ".join(self._specs) or "(empty)"
            raise KeyError(
                f"Unknown vision model '{key}'. Available models: {available}"
            ) from None

    def list_models(
        self,
        task_type: Optional[str] = None,
    ) -> tuple[VisionModelSpec, ...]:
        if task_type is None:
            return tuple(self._specs.values())

        task = str(task_type).strip().lower()
        if task not in self.VALID_TASKS:
            raise ValueError(f"Unsupported task_type: {task}")

        return tuple(
            spec
            for spec in self._specs.values()
            if spec.task_type == task
        )

    def for_task(self, task_type: str) -> tuple[VisionModelSpec, ...]:
        return self.list_models(task_type)

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, model_id: str) -> bool:
        return isinstance(model_id, str) and model_id.strip().lower() in self._specs
