from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.util import find_spec
from typing import Mapping, Optional
import platform
import subprocess
import sys


@dataclass(frozen=True)
class VisionRuntime:
    python_version: str
    platform_name: str
    cpu_logical_cores: Optional[int]
    gpu_name: Optional[str]
    gpu_vram_mb: Optional[int]
    installed_packages: tuple[str, ...]
    cuda_available: Optional[bool] = None

    def has_package(self, package: str) -> bool:
        return package.lower() in self.installed_packages

    @classmethod
    def from_mapping(cls, data: Mapping) -> "VisionRuntime":
        packages = data.get("installed_packages", ())
        if isinstance(packages, Mapping):
            packages = tuple(
                str(name).lower()
                for name, installed in packages.items()
                if installed
            )
        else:
            packages = tuple(str(item).lower() for item in packages)

        return cls(
            python_version=str(data.get("python_version", sys.version.split()[0])),
            platform_name=str(data.get("platform_name", platform.platform())),
            cpu_logical_cores=data.get("cpu_logical_cores"),
            gpu_name=data.get("gpu_name"),
            gpu_vram_mb=data.get("gpu_vram_mb"),
            installed_packages=packages,
            cuda_available=data.get("cuda_available"),
        )

    @classmethod
    def detect(cls) -> "VisionRuntime":
        package_names = (
            "torch",
            "torchvision",
            "ultralytics",
            "timm",
            "tensorflow",
            "keras",
            "onnxruntime",
            "cv2",
            "albumentations",
            "pycocotools",
        )

        installed = []
        for name in package_names:
            try:
                if find_spec(name) is not None:
                    installed.append(name)
            except (ImportError, ValueError, ModuleNotFoundError):
                pass

        cuda_available = None
        if "torch" in installed:
            try:
                import torch
                cuda_available = bool(torch.cuda.is_available())
            except Exception:
                cuda_available = False

        gpu_name = None
        gpu_vram_mb = None
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                first_line = result.stdout.strip().splitlines()[0]
                parts = [part.strip() for part in first_line.split(",")]
                if parts:
                    gpu_name = parts[0]
                if len(parts) > 1:
                    digits = "".join(ch for ch in parts[1] if ch.isdigit())
                    if digits:
                        gpu_vram_mb = int(digits)
        except (OSError, subprocess.SubprocessError):
            pass

        return cls(
            python_version=sys.version.split()[0],
            platform_name=platform.platform(),
            cpu_logical_cores=__import__("os").cpu_count(),
            gpu_name=gpu_name,
            gpu_vram_mb=gpu_vram_mb,
            installed_packages=tuple(installed),
            cuda_available=cuda_available,
        )


@dataclass(frozen=True)
class ModelCandidate:
    name: str
    family: str
    task_type: str
    training_mode: str
    framework: str
    required_packages: tuple[str, ...]
    runnable_now: bool
    pretrained: bool
    policy_status: str
    memory_profile: str
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ModelRecommendation:
    task_type: str
    annotation_format: Optional[str]
    status: str
    pretrained_policy: str
    runtime: VisionRuntime
    recommendations: tuple[ModelCandidate, ...]
    warnings: tuple[str, ...]
    blockers: tuple[str, ...]

    @property
    def primary_candidate(self) -> Optional[ModelCandidate]:
        if not self.recommendations:
            return None

        for candidate in self.recommendations:
            if candidate.runnable_now:
                return candidate

        return self.recommendations[0]

    def to_dict(self) -> dict:
        return {
            "task_type": self.task_type,
            "annotation_format": self.annotation_format,
            "status": self.status,
            "pretrained_policy": self.pretrained_policy,
            "runtime": asdict(self.runtime),
            "recommendations": [
                item.to_dict() for item in self.recommendations
            ],
            "warnings": list(self.warnings),
            "blockers": list(self.blockers),
        }


class VisionModelRecommendationEngine:
    """Rule-based vision model recommender. It does not install or download models."""

    TASK_ALIASES = {
        "classification": "classification",
        "image_classification": "classification",
        "detection": "detection",
        "object_detection": "detection",
        "segmentation": "segmentation",
        "semantic_segmentation": "segmentation",
        "instance_segmentation": "segmentation",
    }

    POLICIES = {"allowed", "forbidden", "unknown"}

    def recommend(
        self,
        task_type: str,
        annotation_format: Optional[str] = None,
        dataset_profile: Optional[Mapping] = None,
        runtime: Optional[VisionRuntime | Mapping] = None,
        pretrained_policy: str = "unknown",
    ) -> ModelRecommendation:
        task_key = str(task_type).strip().lower()
        normalized_task = self.TASK_ALIASES.get(task_key)
        if normalized_task is None:
            raise ValueError("Unsupported vision task_type: " + task_key)

        policy = str(pretrained_policy).strip().lower()
        if policy not in self.POLICIES:
            raise ValueError(
                "pretrained_policy must be allowed, forbidden, or unknown"
            )

        if runtime is None:
            detected_runtime = VisionRuntime.detect()
        elif isinstance(runtime, VisionRuntime):
            detected_runtime = runtime
        elif isinstance(runtime, Mapping):
            detected_runtime = VisionRuntime.from_mapping(runtime)
        else:
            raise TypeError("runtime must be VisionRuntime, mapping, or None")

        profile = dataset_profile or {}
        if not isinstance(profile, Mapping):
            raise TypeError("dataset_profile must be a mapping")

        fmt = (
            str(annotation_format).strip().lower().replace("-", "_")
            if annotation_format else None
        )

        warnings = []
        blockers = []
        candidates = []

        readiness = str(
            profile.get("training_readiness", profile.get("readiness", ""))
        ).strip().upper()

        if readiness == "BLOCKED":
            blockers.append(
                "Dataset readiness berstatus BLOCKED. Perbaiki dataset sebelum training."
            )
        elif readiness in {"NEEDS_REVIEW", "NOT_ASSESSED"}:
            warnings.append(
                "Dataset belum dinyatakan siap untuk training: " + readiness
            )

        if policy == "unknown":
            warnings.append(
                "Kebijakan pretrained belum diverifikasi. Rekomendasi default "
                "hanya menggunakan from-scratch; jangan memakai bobot pretrained "
                "sebelum memeriksa aturan resmi."
            )
        elif policy == "forbidden":
            warnings.append(
                "Pretrained dilarang berdasarkan konfigurasi. Hanya kandidat "
                "from-scratch yang akan direkomendasikan."
            )

        if detected_runtime.gpu_name:
            if detected_runtime.gpu_vram_mb and detected_runtime.gpu_vram_mb <= 8192:
                warnings.append(
                    "GPU memiliki VRAM 8 GB atau kurang. Prioritaskan arsitektur "
                    "ringan dan evaluasi ukuran input serta batch saat implementasi."
                )
            if detected_runtime.cuda_available is None:
                warnings.append(
                    "GPU terdeteksi, tetapi ketersediaan CUDA belum dapat "
                    "diverifikasi karena runtime PyTorch belum tersedia."
                )
            elif detected_runtime.cuda_available is False:
                warnings.append(
                    "GPU terdeteksi, tetapi CUDA tidak tersedia pada runtime PyTorch."
                )
        else:
            warnings.append(
                "GPU NVIDIA tidak terdeteksi melalui nvidia-smi. "
                "Pertimbangkan baseline CPU atau verifikasi perangkat secara manual."
            )

        def add_candidate(
            name,
            family,
            mode,
            framework,
            packages,
            memory,
            rationale,
            pretrained=False,
        ):
            missing = [
                package for package in packages
                if not detected_runtime.has_package(package)
            ]
            candidates.append(
                ModelCandidate(
                    name=name,
                    family=family,
                    task_type=normalized_task,
                    training_mode=mode,
                    framework=framework,
                    required_packages=tuple(packages),
                    runnable_now=not missing,
                    pretrained=pretrained,
                    policy_status=(
                        "allowed" if pretrained else "not_required"
                    ),
                    memory_profile=memory,
                    rationale=(
                        rationale if not missing
                        else rationale + " Dependensi belum tersedia: "
                        + ", ".join(missing) + "."
                    ),
                )
            )

        def add_pretrained(name, family, framework, packages, memory, rationale):
            if policy == "allowed":
                add_candidate(
                    name=name,
                    family=family,
                    mode="pretrained_finetuning",
                    framework=framework,
                    packages=packages,
                    memory=memory,
                    rationale=rationale,
                    pretrained=True,
                )

        if normalized_task == "classification":
            add_candidate(
                "Small CNN baseline (from scratch)",
                "custom_cnn",
                "from_scratch",
                "PyTorch",
                ("torch",),
                "low",
                "Baseline sederhana untuk membangun pembanding awal "
                "tanpa bobot pretrained.",
            )
            add_candidate(
                "MobileNetV3-Small (from scratch)",
                "mobilenet_v3_small",
                "from_scratch",
                "PyTorch + TorchVision",
                ("torch", "torchvision"),
                "low",
                "Arsitektur ringan yang layak dievaluasi untuk perangkat "
                "dengan kapasitas GPU terbatas.",
            )
            add_candidate(
                "ResNet18 (from scratch)",
                "resnet18",
                "from_scratch",
                "PyTorch + TorchVision",
                ("torch", "torchvision"),
                "moderate",
                "Baseline CNN residual yang umum digunakan untuk eksperimen "
                "klasifikasi gambar.",
            )
            add_pretrained(
                "MobileNetV3-Small (pretrained)",
                "mobilenet_v3_small",
                "PyTorch + TorchVision",
                ("torch", "torchvision"),
                "low",
                "Opsi fine-tuning yang hanya boleh digunakan setelah "
                "kebijakan pretrained mengizinkan.",
            )
            add_pretrained(
                "ResNet18 (pretrained)",
                "resnet18",
                "PyTorch + TorchVision",
                ("torch", "torchvision"),
                "moderate",
                "Opsi fine-tuning sebagai pembanding jika pretrained diizinkan.",
            )

        elif normalized_task == "detection":
            add_candidate(
                "YOLO-Nano / Small (from scratch)",
                "yolo",
                "from_scratch",
                "Ultralytics + PyTorch",
                ("ultralytics", "torch"),
                "low_to_moderate",
                "Kandidat deteksi objek berukuran ringan. Pastikan konfigurasi "
                "arsitektur tidak memuat bobot pretrained.",
            )
            add_candidate(
                "SSD MobileNet (from scratch)",
                "ssd_mobilenet",
                "from_scratch",
                "PyTorch + TorchVision",
                ("torch", "torchvision"),
                "moderate",
                "Alternatif deteksi objek berbasis TorchVision.",
            )
            add_candidate(
                "Faster R-CNN (from scratch)",
                "faster_rcnn",
                "from_scratch",
                "PyTorch + TorchVision",
                ("torch", "torchvision"),
                "high",
                "Kandidat pembanding two-stage detector. Beban memorinya "
                "perlu diperhatikan pada GPU dengan VRAM terbatas.",
            )
            add_pretrained(
                "YOLO-Nano / Small (pretrained)",
                "yolo",
                "Ultralytics + PyTorch",
                ("ultralytics", "torch"),
                "low_to_moderate",
                "Fine-tuning YOLO hanya jika penggunaan bobot pretrained "
                "diizinkan oleh aturan kompetisi.",
            )
            add_pretrained(
                "Faster R-CNN (pretrained)",
                "faster_rcnn",
                "PyTorch + TorchVision",
                ("torch", "torchvision"),
                "high",
                "Fine-tuning detector TorchVision jika pretrained diizinkan.",
            )

        else:
            semantic_formats = {
                "semantic_mask",
                "semantic_segmentation",
                "mask",
            }
            instance_formats = {
                "yolo_segmentation",
                "coco_segmentation",
                "instance_segmentation",
            }

            if fmt in semantic_formats:
                add_candidate(
                    "U-Net (from scratch)",
                    "unet",
                    "from_scratch",
                    "PyTorch",
                    ("torch",),
                    "low_to_moderate",
                    "Kandidat baseline semantic segmentation untuk mask "
                    "kelas per piksel.",
                )
                add_candidate(
                    "DeepLabV3 (from scratch)",
                    "deeplabv3",
                    "from_scratch",
                    "PyTorch + TorchVision",
                    ("torch", "torchvision"),
                    "moderate_to_high",
                    "Alternatif semantic segmentation untuk pembanding U-Net.",
                )
                add_pretrained(
                    "DeepLabV3 (pretrained)",
                    "deeplabv3",
                    "PyTorch + TorchVision",
                    ("torch", "torchvision"),
                    "moderate_to_high",
                    "Fine-tuning semantic segmentation hanya jika pretrained diizinkan.",
                )

            elif fmt in instance_formats:
                add_candidate(
                    "YOLO Segmentation (from scratch)",
                    "yolo_segmentation",
                    "from_scratch",
                    "Ultralytics + PyTorch",
                    ("ultralytics", "torch"),
                    "moderate",
                    "Kandidat instance segmentation dengan anotasi poligon "
                    "yang kompatibel. Pastikan format label sesuai implementasi.",
                )
                add_candidate(
                    "Mask R-CNN (from scratch)",
                    "mask_rcnn",
                    "from_scratch",
                    "PyTorch + TorchVision",
                    ("torch", "torchvision"),
                    "high",
                    "Alternatif instance segmentation; beban komputasinya "
                    "lebih tinggi dan perlu diuji terhadap kapasitas GPU.",
                )
                add_pretrained(
                    "YOLO Segmentation (pretrained)",
                    "yolo_segmentation",
                    "Ultralytics + PyTorch",
                    ("ultralytics", "torch"),
                    "moderate",
                    "Fine-tuning model segmentasi hanya jika pretrained diizinkan.",
                )

                if fmt == "coco_segmentation":
                    warnings.append(
                        "COCO segmentation dapat merepresentasikan anotasi "
                        "instance. Verifikasi kategori dan struktur anotasinya "
                        "sebelum menentukan arsitektur final."
                    )
            else:
                warnings.append(
                    "Format segmentation belum cukup spesifik. Tentukan apakah "
                    "dataset merupakan semantic mask atau instance segmentation."
                )
                add_candidate(
                    "U-Net (from scratch; semantic candidate)",
                    "unet",
                    "from_scratch",
                    "PyTorch",
                    ("torch",),
                    "low_to_moderate",
                    "Kandidat hanya untuk semantic segmentation dengan mask kelas per piksel.",
                )
                add_candidate(
                    "YOLO Segmentation (from scratch; instance candidate)",
                    "yolo_segmentation",
                    "from_scratch",
                    "Ultralytics + PyTorch",
                    ("ultralytics", "torch"),
                    "moderate",
                    "Kandidat hanya untuk instance segmentation dengan anotasi poligon.",
                )

        if not candidates:
            warnings.append(
                "Tidak ada kandidat yang memenuhi kebijakan pretrained yang diberikan."
            )

        if blockers:
            status = "DATASET_BLOCKED"
        elif readiness in {"NEEDS_REVIEW", "NOT_ASSESSED"}:
            status = "NEEDS_REVIEW"
        elif normalized_task == "segmentation" and fmt not in {
            "semantic_mask",
            "semantic_segmentation",
            "mask",
            "yolo_segmentation",
            "coco_segmentation",
            "instance_segmentation",
        }:
            status = "NEEDS_REVIEW"
        elif any(item.runnable_now for item in candidates):
            status = "READY_TO_RUN"
        else:
            status = "NEEDS_SETUP"

        return ModelRecommendation(
            task_type=normalized_task,
            annotation_format=fmt,
            status=status,
            pretrained_policy=policy,
            runtime=detected_runtime,
            recommendations=tuple(candidates),
            warnings=tuple(warnings),
            blockers=tuple(blockers),
        )
