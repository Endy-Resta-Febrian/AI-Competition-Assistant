from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional
import math
import os


@dataclass(frozen=True)
class VisionTrainingConfig:
    task_type: str
    epochs: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "auto"
    gradient_clip_norm: Optional[float] = 1.0
    ignore_index: Optional[int] = None
    early_stopping_patience: Optional[int] = None
    lr_schedule: str = "constant"          # or "cosine" (per epoch)
    warmup_epochs: int = 0
    label_smoothing: float = 0.0           # classification only
    restore_best: bool = True              # return the best epoch, not the last

    def __post_init__(self):
        if not isinstance(self.task_type, str) or not self.task_type.strip():
            raise ValueError("task_type must be a non-empty string.")

        if (
            not isinstance(self.epochs, int)
            or isinstance(self.epochs, bool)
            or self.epochs < 1
        ):
            raise ValueError("epochs must be a positive integer.")

        if (
            not isinstance(self.learning_rate, (int, float))
            or isinstance(self.learning_rate, bool)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive.")

        if (
            not isinstance(self.weight_decay, (int, float))
            or isinstance(self.weight_decay, bool)
            or not math.isfinite(self.weight_decay)
            or self.weight_decay < 0
        ):
            raise ValueError("weight_decay must be finite and non-negative.")

        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string.")

        if self.gradient_clip_norm is not None:
            if (
                not isinstance(self.gradient_clip_norm, (int, float))
                or isinstance(self.gradient_clip_norm, bool)
                or not math.isfinite(self.gradient_clip_norm)
                or self.gradient_clip_norm <= 0
            ):
                raise ValueError(
                    "gradient_clip_norm must be positive or None."
                )

        if self.early_stopping_patience is not None:
            if (
                not isinstance(self.early_stopping_patience, int)
                or isinstance(self.early_stopping_patience, bool)
                or self.early_stopping_patience < 1
            ):
                raise ValueError(
                    "early_stopping_patience must be a positive integer or None."
                )

        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule must be 'constant' or 'cosine'.")

        if (
            not isinstance(self.warmup_epochs, int)
            or isinstance(self.warmup_epochs, bool)
            or self.warmup_epochs < 0
        ):
            raise ValueError("warmup_epochs must be a non-negative integer.")

        if (
            not isinstance(self.label_smoothing, (int, float))
            or isinstance(self.label_smoothing, bool)
            or not 0 <= self.label_smoothing < 1
        ):
            raise ValueError("label_smoothing must be in [0, 1).")

        if not isinstance(self.restore_best, bool):
            raise ValueError("restore_best must be a boolean.")

    def learning_rate_factor(self, epoch: int) -> float:
        """Multiplier of learning_rate for a 1-based epoch."""
        if epoch <= self.warmup_epochs:
            return epoch / (self.warmup_epochs + 1)
        if self.lr_schedule == "constant":
            return 1.0
        done = epoch - self.warmup_epochs - 1
        total = max(1, self.epochs - self.warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done / total))


@dataclass
class VisionTrainingResult:
    model: Any
    task_type: str
    model_id: str
    history: list[dict]
    epochs_completed: int
    best_epoch: Optional[int]
    best_validation_metric: Optional[float]
    checkpoint_path: Optional[str]
    warnings: tuple[str, ...]


class VisionTrainingPipeline:
    """
    Task-aware training pipeline.

    Batch contracts:
      classification / segmentation:
        (images: Tensor[B,C,H,W], labels: Tensor)

      detection:
        (images: list[Tensor[C,H,W]], targets: list[dict])
        targets require boxes [N,4] and labels [N].

    Detection validation metrics must be supplied through validation_fn.
    For the other tasks validation_fn is optional and replaces the
    validation loss (lower is better, e.g. 1 - macro F1).
    """

    TASK_ALIASES = {
        "classification": "classification",
        "image_classification": "classification",
        "detection": "detection",
        "object_detection": "detection",
        "segmentation": "segmentation",
        "semantic_segmentation": "segmentation",
    }

    def __init__(self, factory=None):
        if factory is None:
            from src.vision.model_factory import VisionModelFactory
            factory = VisionModelFactory()
        self.factory = factory

    @classmethod
    def normalize_task(cls, task_type: str) -> str:
        task = str(task_type).strip().lower()
        normalized = cls.TASK_ALIASES.get(task)
        if normalized is None:
            raise ValueError(f"Unsupported vision task: {task}")
        return normalized

    @staticmethod
    def _resolve_device(torch, requested: str):
        if requested.strip().lower() == "auto":
            return torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu"
            )

        try:
            device = torch.device(requested)
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"Invalid device: {requested}") from exc

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        return device

    @staticmethod
    def _unpack_batch(batch):
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError(
                "Each batch must contain exactly (images, labels_or_targets)."
            )
        return batch[0], batch[1]

    @staticmethod
    def _validate_integer_labels(torch, labels):
        allowed = {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }
        if labels.dtype not in allowed:
            raise TypeError(
                "Classification and segmentation labels must use an integer dtype."
            )
        return labels.long()

    @staticmethod
    def _extract_segmentation_logits(output):
        if isinstance(output, dict):
            if "out" not in output:
                raise ValueError(
                    "Segmentation model output dictionary must contain 'out'."
                )
            output = output["out"]

        return output

    def _compute_loss(
        self,
        torch,
        model,
        batch,
        task_type,
        device,
        ignore_index=None,
        label_smoothing=0.0,
    ):
        import torch.nn.functional as F

        images, labels_or_targets = self._unpack_batch(batch)

        if task_type == "detection":
            if not isinstance(images, (list, tuple)) or not images:
                raise ValueError(
                    "Detection images must be a non-empty list or tuple."
                )

            if not isinstance(labels_or_targets, (list, tuple)):
                raise ValueError("Detection targets must be a list or tuple.")

            if len(images) != len(labels_or_targets):
                raise ValueError(
                    "Detection image and target counts must match."
                )

            moved_images = []
            moved_targets = []

            for image, target in zip(images, labels_or_targets):
                if not torch.is_tensor(image) or image.ndim != 3:
                    raise ValueError(
                        "Each detection image must have shape [C,H,W]."
                    )

                if not torch.is_floating_point(image):
                    raise TypeError("Detection images must use floating-point dtype.")

                if not isinstance(target, dict):
                    raise TypeError("Each detection target must be a dictionary.")

                if "boxes" not in target or "labels" not in target:
                    raise ValueError(
                        "Detection targets require 'boxes' and 'labels'."
                    )

                boxes = target["boxes"]
                labels = target["labels"]

                if not torch.is_tensor(boxes) or boxes.ndim != 2 or boxes.shape[1] != 4:
                    raise ValueError("Detection boxes must have shape [N,4].")

                if not torch.is_tensor(labels) or labels.ndim != 1:
                    raise ValueError("Detection labels must have shape [N].")

                if len(boxes) != len(labels):
                    raise ValueError(
                        "Detection box and label counts must match."
                    )

                if not torch.is_floating_point(boxes):
                    raise TypeError("Detection boxes must use floating-point dtype.")

                labels = self._validate_integer_labels(torch, labels)

                if labels.numel() and (labels < 1).any().item():
                    raise ValueError(
                        "Detection foreground labels must start at 1. "
                        "Class 0 is reserved for background."
                    )

                moved_images.append(image.to(device))
                moved_targets.append({
                    key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in {**target, "labels": labels}.items()
                })

            loss_dict = model(moved_images, moved_targets)

            if not isinstance(loss_dict, dict) or not loss_dict:
                raise TypeError(
                    "Detection training model must return a non-empty loss dictionary."
                )

            if not all(torch.is_tensor(value) for value in loss_dict.values()):
                raise TypeError("All detection loss values must be tensors.")

            loss = sum(loss_dict.values())
            sample_count = len(moved_images)

        else:
            if not torch.is_tensor(images) or images.ndim != 4:
                raise ValueError(
                    "Classification and segmentation images must have shape [B,C,H,W]."
                )

            if not torch.is_floating_point(images):
                raise TypeError("Images must use floating-point dtype.")

            if not torch.is_tensor(labels_or_targets):
                raise TypeError("Classification/segmentation labels must be tensors.")

            images = images.to(device)
            labels = self._validate_integer_labels(
                torch, labels_or_targets
            ).to(device)

            output = model(images)
            sample_count = int(images.shape[0])

            if task_type == "classification":
                if isinstance(output, dict) or not torch.is_tensor(output):
                    raise TypeError(
                        "Classification model must return a logits tensor."
                    )

                if output.ndim != 2:
                    raise ValueError(
                        "Classification logits must have shape [B,num_classes]."
                    )

                if labels.ndim == 2 and labels.shape[1] == 1:
                    labels = labels.squeeze(1)

                if labels.ndim != 1 or labels.shape[0] != output.shape[0]:
                    raise ValueError(
                        "Classification labels must have shape [B]."
                    )

                loss = F.cross_entropy(
                    output, labels, label_smoothing=label_smoothing)

            else:
                logits = self._extract_segmentation_logits(output)

                if not torch.is_tensor(logits) or logits.ndim != 4:
                    raise ValueError(
                        "Segmentation logits must have shape [B,C,H,W]."
                    )

                if labels.ndim == 4 and labels.shape[1] == 1:
                    labels = labels.squeeze(1)

                if labels.ndim != 3:
                    raise ValueError(
                        "Segmentation labels must have shape [B,H,W]."
                    )

                if labels.shape[0] != logits.shape[0]:
                    raise ValueError(
                        "Segmentation image and mask batch sizes must match."
                    )

                if labels.shape[-2:] != logits.shape[-2:]:
                    raise ValueError(
                        "Segmentation masks and logits must have matching spatial dimensions."
                    )

                if ignore_index is None:
                    loss = F.cross_entropy(logits, labels)
                else:
                    loss = F.cross_entropy(
                        logits,
                        labels,
                        ignore_index=ignore_index,
                    )

        if not torch.is_tensor(loss) or loss.ndim != 0:
            raise ValueError("Training loss must be a scalar tensor.")

        if not torch.isfinite(loss).item():
            raise FloatingPointError("Loss contains NaN or Inf.")

        if sample_count <= 0:
            raise ValueError("Empty batch is not supported.")

        return loss, sample_count

    @staticmethod
    def _validate_gradients(torch, model):
        gradient_count = 0

        for parameter in model.parameters():
            if parameter.grad is None:
                continue

            gradient_count += 1

            if not torch.isfinite(parameter.grad).all().item():
                raise FloatingPointError(
                    "Model gradient contains NaN or Inf."
                )

        if gradient_count == 0:
            raise RuntimeError(
                "No gradients were produced during backward."
            )

        return gradient_count

    def _train_epoch(
        self,
        torch,
        model,
        optimizer,
        loader,
        task_type,
        device,
        config,
    ):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for batch in loader:
            optimizer.zero_grad(set_to_none=True)

            loss, sample_count = self._compute_loss(
                torch,
                model,
                batch,
                task_type,
                device,
                config.ignore_index,
                config.label_smoothing,
            )

            loss.backward()
            self._validate_gradients(torch, model)

            if config.gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=config.gradient_clip_norm,
                    error_if_nonfinite=True,
                )

            optimizer.step()

            total_loss += float(loss.detach().item()) * sample_count
            total_samples += sample_count

        if total_samples == 0:
            raise ValueError("Training loader produced no samples.")

        return total_loss / total_samples, total_samples

    def _evaluate_loss(
        self,
        torch,
        model,
        loader,
        task_type,
        device,
        config,
    ):
        model.eval()
        total_loss = 0.0
        total_samples = 0

        with torch.no_grad():
            for batch in loader:
                loss, sample_count = self._compute_loss(
                    torch,
                    model,
                    batch,
                    task_type,
                    device,
                    config.ignore_index,
                )
                total_loss += float(loss.item()) * sample_count
                total_samples += sample_count

        if total_samples == 0:
            raise ValueError("Validation loader produced no samples.")

        return total_loss / total_samples

    @staticmethod
    def _save_checkpoint(
        torch,
        path,
        model,
        optimizer,
        model_id,
        task_type,
        num_classes,
        epoch,
        metric,
        config,
    ):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary = path.with_name(path.name + ".tmp")

        payload = {
            "format_version": 1,
            "model_id": model_id,
            "task_type": task_type,
            "num_classes": num_classes,
            "epoch": epoch,
            "validation_metric": metric,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_config": asdict(config),
        }

        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def fit(
        self,
        model_id: str,
        num_classes: int,
        train_loader,
        val_loader=None,
        config: Optional[VisionTrainingConfig] = None,
        checkpoint_path=None,
        validation_fn: Optional[Callable] = None,
        pretrained: bool = False,
        describe_metric: Optional[Callable[[float], str]] = None,  # text for the epoch line
    ) -> VisionTrainingResult:
        import torch

        if config is None:
            raise ValueError("A VisionTrainingConfig is required.")

        if not isinstance(config, VisionTrainingConfig):
            raise TypeError("config must be a VisionTrainingConfig.")

        if train_loader is None:
            raise ValueError("train_loader cannot be None.")

        if validation_fn is not None and not callable(validation_fn):
            raise TypeError("validation_fn must be callable.")

        task_type = self.normalize_task(config.task_type)

        if task_type == "detection" and val_loader is not None and validation_fn is None:
            detection_validation_warning = (
                "Detection validation loader was supplied without validation_fn. "
                "Validation metrics and early stopping are unavailable."
            )
        else:
            detection_validation_warning = None

        if validation_fn is not None and val_loader is None:
            raise ValueError(
                "val_loader is required when validation_fn is provided."
            )

        device = self._resolve_device(torch, config.device)

        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")

        if (
            not isinstance(num_classes, int)
            or isinstance(num_classes, bool)
            or num_classes < 2
        ):
            raise ValueError("num_classes must be an integer >= 2.")

        model = self.factory.create(
            model_id=model_id,
            num_classes=num_classes,
            device=str(device),
            pretrained=pretrained,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config.learning_rate),
            weight_decay=float(config.weight_decay),
        )

        history = []
        warnings = []

        if detection_validation_warning:
            warnings.append(detection_validation_warning)

        if config.early_stopping_patience is not None and val_loader is None:
            warnings.append(
                "Early stopping is disabled because no validation loader was supplied."
            )

        if task_type == "detection" and config.early_stopping_patience is not None and validation_fn is None:
            warnings.append(
                "Detection early stopping requires a lower-is-better validation_fn."
            )

        best_metric = None
        best_epoch = None
        best_state = None
        epochs_completed = 0
        patience_counter = 0

        for epoch in range(1, config.epochs + 1):
            learning_rate = (
                config.learning_rate * config.learning_rate_factor(epoch)
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            train_loss, train_samples = self._train_epoch(
                torch,
                model,
                optimizer,
                train_loader,
                task_type,
                device,
                config,
            )

            validation_metric = None
            validation_samples = 0

            if val_loader is not None:
                if validation_fn is not None:
                    model.eval()
                    with torch.no_grad():
                        value = validation_fn(model, val_loader, device)

                    if (
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(value)
                    ):
                        raise ValueError(
                            "validation_fn must return a finite lower-is-better number."
                        )

                    validation_metric = float(value)

                elif task_type != "detection":
                    validation_metric = self._evaluate_loss(
                        torch,
                        model,
                        val_loader,
                        task_type,
                        device,
                        config,
                    )

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_metric": validation_metric,
                "train_samples": train_samples,
                "learning_rate": learning_rate,
            })

            epochs_completed = epoch

            is_improved = (
                validation_metric is not None
                and (
                    best_metric is None
                    or validation_metric < best_metric
                )
            )

            if is_improved:
                best_metric = validation_metric
                best_epoch = epoch
                patience_counter = 0
                if config.restore_best:
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
            elif validation_metric is not None:
                patience_counter += 1

            should_save = (
                checkpoint_path is not None
                and (
                    validation_metric is None
                    or is_improved
                )
            )

            if should_save:
                self._save_checkpoint(
                    torch,
                    checkpoint_path,
                    model,
                    optimizer,
                    model_id,
                    task_type,
                    num_classes,
                    epoch,
                    validation_metric,
                    config,
                )
                if validation_metric is None:
                    best_epoch = epoch

            print(
                f"Epoch {epoch}/{config.epochs} | "
                f"train_loss={train_loss:.6f} | "
                + (
                    f"validation_metric={validation_metric}"
                    if describe_metric is None or validation_metric is None
                    else describe_metric(validation_metric)
                )
            )

            if (
                validation_metric is not None
                and config.early_stopping_patience is not None
                and patience_counter >= config.early_stopping_patience
            ):
                print("Early stopping triggered.")
                break

        if best_state is not None and best_epoch != epochs_completed:
            model.load_state_dict(best_state)

        return VisionTrainingResult(
            model=model,
            task_type=task_type,
            model_id=model_id,
            history=history,
            epochs_completed=epochs_completed,
            best_epoch=best_epoch,
            best_validation_metric=best_metric,
            checkpoint_path=(
                str(Path(checkpoint_path))
                if checkpoint_path is not None
                else None
            ),
            warnings=tuple(warnings),
        )
