from __future__ import annotations

from collections.abc import Mapping, Sequence
import numpy as np


class DetectionMetrics:
    """
    Class-aware bounding-box metrics.

    Inputs:
      y_true: sequence of {"boxes": [N,4], "labels": [N]}
      y_pred: sequence of {
          "boxes": [M,4], "labels": [M], "scores": [M]
      }

    AP is all-point interpolated AP at one IoU threshold. It is not a
    complete COCO mAP@[.50:.95] implementation.
    """

    @staticmethod
    def _array(value, name):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()

        try:
            return np.asarray(value)
        except Exception as exc:
            raise ValueError(f"{name} cannot be converted to an array.") from exc

    @classmethod
    def _validate_boxes(cls, value, name):
        boxes = cls._array(value, name)

        if boxes.size == 0:
            if boxes.ndim == 1:
                boxes = boxes.reshape(0, 4)
            elif boxes.shape != (0, 4):
                raise ValueError(f"{name} empty boxes must have shape [0,4].")

        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError(f"{name} must have shape [N,4].")

        try:
            boxes = boxes.astype(float, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric coordinates.") from exc

        if not np.isfinite(boxes).all():
            raise ValueError(f"{name} contains non-finite coordinates.")

        if boxes.size and (
            (boxes[:, 2] <= boxes[:, 0]).any()
            or (boxes[:, 3] <= boxes[:, 1]).any()
        ):
            raise ValueError(
                f"{name} must use valid xyxy boxes with positive width and height."
            )

        return boxes

    @classmethod
    def _validate_labels(cls, value, expected_count, name):
        labels = cls._array(value, name)

        if labels.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional.")

        if len(labels) != expected_count:
            raise ValueError(f"{name} count must match its boxes.")

        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"{name} must contain integer class IDs.")

        labels = labels.astype(np.int64, copy=False)

        if labels.size and (labels < 1).any():
            raise ValueError(
                f"{name} must use positive foreground IDs; 0 is reserved for background."
            )

        return labels

    @classmethod
    def _validate_targets(cls, records):
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise TypeError("y_true must be a sequence of target dictionaries.")

        output = []
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise TypeError(f"Target at index {index} must be a dictionary.")

            if "boxes" not in record or "labels" not in record:
                raise ValueError(
                    f"Target at index {index} requires boxes and labels."
                )

            boxes = cls._validate_boxes(record["boxes"], f"target[{index}].boxes")
            labels = cls._validate_labels(
                record["labels"],
                len(boxes),
                f"target[{index}].labels",
            )
            output.append({"boxes": boxes, "labels": labels})

        return output

    @classmethod
    def _validate_predictions(cls, records, image_count):
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise TypeError("y_pred must be a sequence of prediction dictionaries.")

        if len(records) != image_count:
            raise ValueError("Prediction and target image counts must match.")

        output = []
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise TypeError(f"Prediction at index {index} must be a dictionary.")

            if not all(key in record for key in ("boxes", "labels", "scores")):
                raise ValueError(
                    f"Prediction at index {index} requires boxes, labels, and scores."
                )

            boxes = cls._validate_boxes(record["boxes"], f"prediction[{index}].boxes")
            labels = cls._validate_labels(
                record["labels"],
                len(boxes),
                f"prediction[{index}].labels",
            )

            scores = cls._array(
                record["scores"],
                f"prediction[{index}].scores",
            )
            if scores.ndim != 1 or len(scores) != len(boxes):
                raise ValueError(
                    f"Prediction scores at index {index} must have shape [N]."
                )

            try:
                scores = scores.astype(float, copy=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("Prediction scores must be numeric.") from exc

            if not np.isfinite(scores).all():
                raise ValueError("Prediction scores must be finite.")

            if scores.size and ((scores < 0).any() or (scores > 1).any()):
                raise ValueError("Prediction scores must be between 0 and 1.")

            output.append({
                "boxes": boxes,
                "labels": labels,
                "scores": scores,
            })

        return output

    @staticmethod
    def _iou(box, candidates):
        if len(candidates) == 0:
            return np.empty(0, dtype=float)

        left = np.maximum(box[0], candidates[:, 0])
        top = np.maximum(box[1], candidates[:, 1])
        right = np.minimum(box[2], candidates[:, 2])
        bottom = np.minimum(box[3], candidates[:, 3])

        width = np.maximum(0.0, right - left)
        height = np.maximum(0.0, bottom - top)
        intersection = width * height

        box_area = (box[2] - box[0]) * (box[3] - box[1])
        candidate_area = (
            (candidates[:, 2] - candidates[:, 0])
            * (candidates[:, 3] - candidates[:, 1])
        )
        union = box_area + candidate_area - intersection

        return np.divide(
            intersection,
            union,
            out=np.zeros_like(intersection, dtype=float),
            where=union > 0,
        )

    @classmethod
    def _class_predictions(cls, predictions, class_id, score_threshold=None):
        items = []

        for image_index, record in enumerate(predictions):
            for box_index, label in enumerate(record["labels"]):
                if int(label) != int(class_id):
                    continue

                score = float(record["scores"][box_index])
                if score_threshold is not None and score < score_threshold:
                    continue

                items.append({
                    "image_index": image_index,
                    "box": record["boxes"][box_index],
                    "score": score,
                    "box_index": box_index,
                })

        items.sort(
            key=lambda item: (
                -item["score"],
                item["image_index"],
                item["box_index"],
            )
        )
        return items

    @classmethod
    def _match(cls, targets, predictions, class_id, iou_threshold, score_threshold=None):
        gt_by_image = {}
        total_gt = 0

        for image_index, record in enumerate(targets):
            selected = record["boxes"][record["labels"] == class_id]
            gt_by_image[image_index] = selected
            total_gt += len(selected)

        matched = {
            image_index: np.zeros(len(boxes), dtype=bool)
            for image_index, boxes in gt_by_image.items()
        }

        candidates = cls._class_predictions(
            predictions,
            class_id,
            score_threshold=score_threshold,
        )

        true_positives = []
        false_positives = []
        matched_ious = []

        for candidate in candidates:
            image_index = candidate["image_index"]
            gt_boxes = gt_by_image[image_index]
            unmatched_indices = np.flatnonzero(~matched[image_index])

            if len(unmatched_indices) == 0:
                true_positives.append(0)
                false_positives.append(1)
                continue

            ious = cls._iou(
                candidate["box"],
                gt_boxes[unmatched_indices],
            )
            best_position = int(np.argmax(ious))
            best_iou = float(ious[best_position])

            if best_iou >= iou_threshold:
                matched_index = int(unmatched_indices[best_position])
                matched[image_index][matched_index] = True
                true_positives.append(1)
                false_positives.append(0)
                matched_ious.append(best_iou)
            else:
                true_positives.append(0)
                false_positives.append(1)

        return (
            total_gt,
            candidates,
            np.asarray(true_positives, dtype=float),
            np.asarray(false_positives, dtype=float),
            matched_ious,
        )

    @staticmethod
    def _average_precision(total_gt, true_positives, false_positives):
        if total_gt == 0 or len(true_positives) == 0:
            return 0.0

        cumulative_tp = np.cumsum(true_positives)
        cumulative_fp = np.cumsum(false_positives)

        recall = cumulative_tp / total_gt
        precision = cumulative_tp / np.maximum(
            cumulative_tp + cumulative_fp,
            np.finfo(float).eps,
        )

        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([0.0], precision, [0.0]))

        for index in range(len(mpre) - 2, -1, -1):
            mpre[index] = max(mpre[index], mpre[index + 1])

        changes = np.where(mrec[1:] != mrec[:-1])[0]
        return float(
            np.sum(
                (mrec[changes + 1] - mrec[changes])
                * mpre[changes + 1]
            )
        )

    @classmethod
    def calculate(
        cls,
        y_true,
        y_pred,
        iou_threshold=0.5,
        score_threshold=0.5,
        class_ids=None,
    ):
        for name, value in (
            ("iou_threshold", iou_threshold),
            ("score_threshold", score_threshold),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number.")

        if not 0 < iou_threshold <= 1:
            raise ValueError("iou_threshold must be in (0,1].")

        if not 0 <= score_threshold <= 1:
            raise ValueError("score_threshold must be in [0,1].")

        targets = cls._validate_targets(y_true)
        predictions = cls._validate_predictions(y_pred, len(targets))

        if class_ids is None:
            found = set()
            for record in targets + predictions:
                found.update(int(item) for item in record["labels"])
            class_ids = sorted(found)
        else:
            try:
                class_ids = list(class_ids)
            except TypeError as exc:
                raise TypeError("class_ids must be iterable.") from exc

            if not class_ids:
                raise ValueError("class_ids cannot be empty.")

            if any(
                not isinstance(item, (int, np.integer))
                or isinstance(item, (bool, np.bool_))
                or int(item) < 1
                for item in class_ids
            ):
                raise ValueError("class_ids must contain positive integer IDs.")

            class_ids = [int(item) for item in class_ids]
            if len(set(class_ids)) != len(class_ids):
                raise ValueError("class_ids must be unique.")

            allowed = set(class_ids)
            for record in targets + predictions:
                unknown = set(int(item) for item in record["labels"]) - allowed
                if unknown:
                    raise ValueError(
                        f"Found class IDs outside class_ids: {sorted(unknown)}"
                    )

        if not class_ids:
            raise ValueError(
                "No foreground classes found. Supply class_ids to evaluate empty inputs."
            )

        per_class = {}
        total_tp = 0
        total_fp = 0
        total_gt = 0
        all_matched_ious = []
        prediction_count = 0
        classes_with_ground_truth = []

        for class_id in class_ids:
            gt_count, _, tp_ap, fp_ap, _ = cls._match(
                targets,
                predictions,
                class_id,
                iou_threshold,
                score_threshold=None,
            )

            _, threshold_candidates, tp, fp, matched_ious = cls._match(
                targets,
                predictions,
                class_id,
                iou_threshold,
                score_threshold=score_threshold,
            )

            tp_count = int(tp.sum())
            fp_count = int(fp.sum())
            fn_count = int(gt_count - tp_count)

            precision = (
                tp_count / (tp_count + fp_count)
                if tp_count + fp_count else 0.0
            )
            recall = tp_count / gt_count if gt_count else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            )

            ap = cls._average_precision(gt_count, tp_ap, fp_ap)

            per_class[str(class_id)] = {
                "average_precision_at_iou": float(ap),
                "precision_at_iou": float(precision),
                "recall_at_iou": float(recall),
                "f1_at_iou": float(f1),
                "ground_truth_count": int(gt_count),
                "prediction_count": int(len(threshold_candidates)),
                "true_positives": tp_count,
                "false_positives": fp_count,
                "false_negatives": fn_count,
            }

            if gt_count > 0:
                classes_with_ground_truth.append(class_id)

            total_gt += gt_count
            total_tp += tp_count
            total_fp += fp_count
            prediction_count += len(threshold_candidates)
            all_matched_ious.extend(matched_ious)

        total_fn = total_gt - total_tp
        aggregate_precision = (
            total_tp / (total_tp + total_fp)
            if total_tp + total_fp else 0.0
        )
        aggregate_recall = total_tp / total_gt if total_gt else 0.0
        aggregate_f1 = (
            2 * aggregate_precision * aggregate_recall
            / (aggregate_precision + aggregate_recall)
            if aggregate_precision + aggregate_recall else 0.0
        )

        map_value = (
            float(np.mean([
                per_class[str(class_id)]["average_precision_at_iou"]
                for class_id in classes_with_ground_truth
            ]))
            if classes_with_ground_truth else 0.0
        )

        return {
            "mean_average_precision_at_iou": map_value,
            "precision_at_iou": float(aggregate_precision),
            "recall_at_iou": float(aggregate_recall),
            "f1_at_iou": float(aggregate_f1),
            "mean_matched_iou": (
                float(np.mean(all_matched_ious))
                if all_matched_ious else 0.0
            ),
            "iou_threshold": float(iou_threshold),
            "score_threshold": float(score_threshold),
            "classes": [int(item) for item in class_ids],
            "evaluated_classes": [
                int(item) for item in classes_with_ground_truth
            ],
            "total_ground_truth": int(total_gt),
            "total_predictions": int(prediction_count),
            "true_positives": int(total_tp),
            "false_positives": int(total_fp),
            "false_negatives": int(total_fn),
            "per_class_metrics": per_class,
            "ap_method": "all_point_interpolated_at_single_iou_threshold",
            "coco_map_equivalent": False,
        }
