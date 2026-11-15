import numpy as np


class SegmentationMetrics:
    """Evaluation metrics for integer segmentation label masks."""

    @staticmethod
    def calculate(y_true, y_pred, ignore_index=None):
        true = np.asarray(y_true)
        pred = np.asarray(y_pred)

        if true.shape != pred.shape:
            raise ValueError("Mask shapes must match.")

        if true.ndim not in (2, 3):
            raise ValueError("Masks must be 2D or 3D.")

        if true.size == 0:
            raise ValueError("Masks must not be empty.")

        if not np.issubdtype(true.dtype, np.integer):
            raise ValueError("Target mask must contain integer labels.")

        if not np.issubdtype(pred.dtype, np.integer):
            raise ValueError("Prediction mask must contain integer labels.")

        valid = np.ones(true.shape, dtype=bool)

        if ignore_index is not None:
            valid = true != ignore_index

        if not np.any(valid):
            raise ValueError("No valid pixels to evaluate.")

        true_valid = true[valid]
        pred_valid = pred[valid]

        classes = np.union1d(true_valid, pred_valid)

        intersection = 0
        union = 0

        for label in classes:
            true_mask = true_valid == label
            pred_mask = pred_valid == label

            intersection += int(np.count_nonzero(true_mask & pred_mask))
            union += int(np.count_nonzero(true_mask | pred_mask))

        score = intersection / union if union else 1.0

        return {
            "micro_iou": float(score),
            "valid_pixels": int(true_valid.size),
            "ignored_pixels": int(true.size - true_valid.size),
        }