"""Configurable pixel-level image quality indicators."""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.vision.image_inspector import ImageInspector


class ImageQualityAnalyzer:
    """
    Calculate image quality indicators without modifying source images.

    Brightness and contrast thresholds are heuristics, not universal
    judgments of whether an image is suitable for a particular task.

    Sharpness is reported as Laplacian variance. A low-sharpness flag
    is only emitted when the caller explicitly configures its threshold.
    """

    def __init__(
        self,
        inspector=None,
        max_dimension=512,
        dark_pixel_threshold=20,
        bright_pixel_threshold=235,
        max_dark_fraction=0.80,
        max_bright_fraction=0.80,
        min_contrast_std=5.0,
        min_sharpness_variance=None,
    ):
        if isinstance(max_dimension, bool) or not isinstance(max_dimension, int):
            raise TypeError("max_dimension must be an integer.")

        if max_dimension < 3:
            raise ValueError("max_dimension must be at least 3.")

        for name, value in (
            ("dark_pixel_threshold", dark_pixel_threshold),
            ("bright_pixel_threshold", bright_pixel_threshold),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if not 0 <= value <= 255:
                raise ValueError(f"{name} must be between 0 and 255.")

        for name, value in (
            ("max_dark_fraction", max_dark_fraction),
            ("max_bright_fraction", max_bright_fraction),
        ):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be numeric.")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")

        if (
            not isinstance(min_contrast_std, (int, float))
            or isinstance(min_contrast_std, bool)
            or not math.isfinite(min_contrast_std)
            or min_contrast_std < 0
        ):
            raise ValueError("min_contrast_std must be a finite non-negative number.")

        if min_sharpness_variance is not None:
            if (
                not isinstance(min_sharpness_variance, (int, float))
                or isinstance(min_sharpness_variance, bool)
                or not math.isfinite(min_sharpness_variance)
                or min_sharpness_variance < 0
            ):
                raise ValueError(
                    "min_sharpness_variance must be None or a "
                    "finite non-negative number."
                )

        if dark_pixel_threshold >= bright_pixel_threshold:
            raise ValueError(
                "dark_pixel_threshold must be lower than bright_pixel_threshold."
            )

        self.inspector = inspector or ImageInspector()
        self.max_dimension = max_dimension
        self.dark_pixel_threshold = dark_pixel_threshold
        self.bright_pixel_threshold = bright_pixel_threshold
        self.max_dark_fraction = float(max_dark_fraction)
        self.max_bright_fraction = float(max_bright_fraction)
        self.min_contrast_std = float(min_contrast_std)
        self.min_sharpness_variance = (
            None if min_sharpness_variance is None
            else float(min_sharpness_variance)
        )

    @property
    def thresholds(self):
        return {
            "dark_pixel_threshold": self.dark_pixel_threshold,
            "bright_pixel_threshold": self.bright_pixel_threshold,
            "max_dark_fraction": self.max_dark_fraction,
            "max_bright_fraction": self.max_bright_fraction,
            "min_contrast_std": self.min_contrast_std,
            "min_sharpness_variance": self.min_sharpness_variance,
        }

    @staticmethod
    def _laplacian_variance(gray):
        """Return variance of a four-neighbor discrete Laplacian."""
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            return 0.0

        center = gray[1:-1, 1:-1]
        laplacian = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * center
        )

        return float(np.var(laplacian, dtype=np.float64))

    def _invalid_result(self, path, error):
        return {
            "path": str(path),
            "is_valid": False,
            "width": None,
            "height": None,
            "frame_count": None,
            "analyzed_frame_index": None,
            "analysis_width": None,
            "analysis_height": None,
            "analysis_scale": None,
            "metrics": None,
            "quality_flags": [],
            "thresholds": self.thresholds,
            "error": error,
        }

    def analyze(self, image_path):
        """Analyze the first frame of one image without changing the file."""
        path = Path(image_path).expanduser()

        inspection = self.inspector.inspect(path)

        if not inspection["is_valid"]:
            return self._invalid_result(path, inspection["error"])

        try:
            with Image.open(path) as source:
                frame_count = int(getattr(source, "n_frames", 1))
                source.seek(0)

                # Honor EXIF orientation for width, height, and pixel analysis.
                image = ImageOps.exif_transpose(source)
                original_width, original_height = image.size

                image.thumbnail(
                    (self.max_dimension, self.max_dimension),
                    Image.Resampling.BILINEAR,
                )

                analysis_width, analysis_height = image.size
                gray_image = image.convert("L")
                gray = np.asarray(gray_image, dtype=np.float32)

            if gray.size == 0:
                raise ValueError("Image contains no analyzable pixels.")

            mean_luminance = float(np.mean(gray, dtype=np.float64))
            contrast_std = float(np.std(gray, dtype=np.float64))

            dark_fraction = float(np.mean(
                gray <= self.dark_pixel_threshold
            ))

            bright_fraction = float(np.mean(
                gray >= self.bright_pixel_threshold
            ))

            sharpness_variance = self._laplacian_variance(gray)

            metrics = {
                "mean_luminance": round(mean_luminance, 4),
                "luminance_std": round(contrast_std, 4),
                "dark_pixel_fraction": round(dark_fraction, 6),
                "bright_pixel_fraction": round(bright_fraction, 6),
                "laplacian_variance": round(sharpness_variance, 6),
            }

            flags = []

            if dark_fraction > self.max_dark_fraction:
                flags.append("predominantly_dark")

            if bright_fraction > self.max_bright_fraction:
                flags.append("predominantly_bright")

            if contrast_std < self.min_contrast_std:
                flags.append("low_contrast")

            if (
                self.min_sharpness_variance is not None
                and sharpness_variance < self.min_sharpness_variance
            ):
                flags.append("low_sharpness_indicator")

            return {
                "path": str(path),
                "is_valid": True,
                "width": int(original_width),
                "height": int(original_height),
                "frame_count": frame_count,
                "analyzed_frame_index": 0,
                "analysis_width": int(analysis_width),
                "analysis_height": int(analysis_height),
                "analysis_scale": round(
                    analysis_width / original_width, 6
                ),
                "metrics": metrics,
                "quality_flags": flags,
                "thresholds": self.thresholds,
                "error": None,
            }

        except Exception as exc:
            return self._invalid_result(
                path,
                f"{type(exc).__name__}: {exc}",
            )
