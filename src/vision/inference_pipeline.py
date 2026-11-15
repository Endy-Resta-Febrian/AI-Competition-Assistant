from __future__ import annotations

from typing import Optional


class VisionInferencePipeline:
    """Inference utilities for classification, detection, and segmentation."""

    TASK_ALIASES = {
        "classification": "classification",
        "image_classification": "classification",
        "detection": "detection",
        "object_detection": "detection",
        "segmentation": "segmentation",
        "semantic_segmentation": "segmentation",
    }

    @classmethod
    def normalize_task(cls, task_type):
        task = str(task_type).strip().lower()
        normalized = cls.TASK_ALIASES.get(task)
        if normalized is None:
            raise ValueError(f"Unsupported vision task: {task}")
        return normalized

    @staticmethod
    def _resolve_device(torch, requested):
        if requested is None or str(requested).strip().lower() == "auto":
            return torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu"
            )

        try:
            device = torch.device(requested)
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"Invalid inference device: {requested}") from exc

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")

        return device

    @staticmethod
    def _extract_images(batch):
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            return batch[0]
        return batch

    @staticmethod
    def _cpu(tensor):
        return tensor.detach().cpu()

    def predict_batch(
        self,
        model,
        batch,
        task_type,
        device="auto",
        score_threshold: Optional[float] = None,
        max_detections: Optional[int] = None,
    ):
        import torch

        task = self.normalize_task(task_type)

        if score_threshold is not None:
            if (
                not isinstance(score_threshold, (int, float))
                or isinstance(score_threshold, bool)
                or not 0 <= score_threshold <= 1
            ):
                raise ValueError("score_threshold must be between 0 and 1.")

        if max_detections is not None:
            if (
                not isinstance(max_detections, int)
                or isinstance(max_detections, bool)
                or max_detections < 1
            ):
                raise ValueError("max_detections must be a positive integer.")

        if task != "detection" and (
            score_threshold is not None or max_detections is not None
        ):
            raise ValueError(
                "score_threshold and max_detections apply only to detection."
            )

        target_device = self._resolve_device(torch, device)
        images = self._extract_images(batch)

        if task == "detection":
            if torch.is_tensor(images):
                if images.ndim != 4:
                    raise ValueError(
                        "Detection tensor input must have shape [B,C,H,W]."
                    )
                image_list = [image.to(target_device) for image in images]
            elif isinstance(images, (list, tuple)) and images:
                if any(not torch.is_tensor(image) or image.ndim != 3 for image in images):
                    raise ValueError(
                        "Detection input must contain [C,H,W] image tensors."
                    )
                image_list = [
                    image.to(target_device) for image in images
                ]
            else:
                raise ValueError("Detection images must be a non-empty batch.")

        else:
            if not torch.is_tensor(images) or images.ndim != 4:
                raise ValueError(
                    "Classification/segmentation images must have shape [B,C,H,W]."
                )
            image_tensor = images.to(target_device)

        model.to(target_device)
        was_training = bool(model.training)
        model.eval()

        try:
            with torch.no_grad():
                if task == "classification":
                    logits = model(image_tensor)
                    if not torch.is_tensor(logits) or logits.ndim != 2:
                        raise ValueError(
                            "Classification model must return logits [B,C]."
                        )

                    probabilities = torch.softmax(logits, dim=1)
                    predictions = probabilities.argmax(dim=1)

                    return {
                        "logits": self._cpu(logits),
                        "probabilities": self._cpu(probabilities),
                        "predicted_classes": self._cpu(predictions),
                    }

                if task == "segmentation":
                    output = model(image_tensor)
                    if isinstance(output, dict):
                        if "out" not in output:
                            raise ValueError(
                                "Segmentation output dictionary requires 'out'."
                            )
                        output = output["out"]

                    if not torch.is_tensor(output) or output.ndim != 4:
                        raise ValueError(
                            "Segmentation output must have shape [B,C,H,W]."
                        )

                    masks = output.argmax(dim=1)
                    return {
                        "logits": self._cpu(output),
                        "predicted_masks": self._cpu(masks),
                    }

                predictions = model(image_list)

                if not isinstance(predictions, (list, tuple)):
                    raise TypeError(
                        "Detection model must return a list of prediction dictionaries."
                    )

                if len(predictions) != len(image_list):
                    raise ValueError(
                        "Detection prediction count must match image count."
                    )

                output_predictions = []

                for prediction in predictions:
                    if not isinstance(prediction, dict):
                        raise TypeError(
                            "Each detection prediction must be a dictionary."
                        )

                    if not all(
                        key in prediction
                        for key in ("boxes", "labels", "scores")
                    ):
                        raise ValueError(
                            "Detection predictions require boxes, labels, and scores."
                        )

                    scores = prediction["scores"]
                    if not torch.is_tensor(scores) or scores.ndim != 1:
                        raise ValueError("Detection scores must be a 1D tensor.")

                    keep = torch.ones(
                        scores.shape[0],
                        dtype=torch.bool,
                        device=scores.device,
                    )

                    if score_threshold is not None:
                        keep &= scores >= float(score_threshold)

                    indices = torch.where(keep)[0]

                    if max_detections is not None and indices.numel():
                        order = torch.argsort(
                            scores[indices],
                            descending=True,
                        )
                        indices = indices[order[:max_detections]]

                    filtered = {}
                    for key, value in prediction.items():
                        if torch.is_tensor(value) and value.ndim >= 1:
                            if value.shape[0] == scores.shape[0]:
                                filtered[key] = self._cpu(value[indices])
                            else:
                                filtered[key] = self._cpu(value)
                        else:
                            filtered[key] = value

                    output_predictions.append(filtered)

                return {"predictions": output_predictions}

        finally:
            model.train(was_training)

    def predict_loader(
        self,
        model,
        data_loader,
        task_type,
        device="auto",
        score_threshold: Optional[float] = None,
        max_detections: Optional[int] = None,
    ):
        if data_loader is None:
            raise ValueError("data_loader cannot be None.")

        results = []

        for batch in data_loader:
            results.append(
                self.predict_batch(
                    model=model,
                    batch=batch,
                    task_type=task_type,
                    device=device,
                    score_threshold=score_threshold,
                    max_detections=max_detections,
                )
            )

        if not results:
            raise ValueError("Inference loader produced no batches.")

        return results
