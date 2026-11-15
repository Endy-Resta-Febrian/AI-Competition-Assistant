"""Task-specific readiness assessment for computer vision datasets."""

from collections import Counter
import math


class VisionTaskReadinessEngine:
    """
    Assess structural readiness for classification, detection, and segmentation.

    This engine evaluates evidence produced by VisionDatasetPipeline.
    It does not train models or claim that folder-derived labels are
    verified unless label_mapping_confirmed=True is supplied.
    """

    TASK_ALIASES = {
        "classification": "classification",
        "image_classification": "classification",
        "detection": "object_detection",
        "object_detection": "object_detection",
        "segmentation": "segmentation",
        "image_segmentation": "segmentation",
    }

    SPLIT_ALIASES = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
        "testing": "test",
    }

    DETECTION_FORMATS = {
        "yolo_detection",
        "coco_detection",
        "pascal_voc_detection",
    }

    def __init__(
        self,
        minimum_samples_per_class=2,
        severe_imbalance_ratio=10.0,
    ):
        if (
            isinstance(minimum_samples_per_class, bool)
            or not isinstance(minimum_samples_per_class, int)
            or minimum_samples_per_class < 1
        ):
            raise ValueError(
                "minimum_samples_per_class must be a positive integer."
            )

        if (
            isinstance(severe_imbalance_ratio, bool)
            or not isinstance(severe_imbalance_ratio, (int, float))
            or not math.isfinite(severe_imbalance_ratio)
            or severe_imbalance_ratio <= 1
        ):
            raise ValueError(
                "severe_imbalance_ratio must be a finite number greater than 1."
            )

        self.minimum_samples_per_class = minimum_samples_per_class
        self.severe_imbalance_ratio = float(severe_imbalance_ratio)

    @staticmethod
    def _check(checks, name, status, message, details=None):
        checks.append({
            "name": name,
            "status": status,
            "message": message,
            "details": details or {},
        })

    @classmethod
    def _normalize_task(cls, task_type):
        if not isinstance(task_type, str):
            raise TypeError("task_type must be a string.")

        normalized = cls.TASK_ALIASES.get(task_type.strip().lower())

        if normalized is None:
            raise ValueError(
                "Unsupported task_type. "
                "Use classification, object_detection, or segmentation."
            )

        return normalized

    @classmethod
    def _normalize_split(cls, value):
        if not isinstance(value, str):
            return None
        return cls.SPLIT_ALIASES.get(value.strip().lower())

    @staticmethod
    def _candidate_label(record):
        value = record.get("class_label_candidate")

        if not isinstance(value, str) or not value.strip():
            return None

        return value.strip()

    @staticmethod
    def _valid_integer(value):
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
        )

    def _finish(self, task, checks, summary):
        failures = [
            item for item in checks
            if item["status"] == "FAIL"
        ]

        warnings = [
            item for item in checks
            if item["status"] == "WARNING"
        ]

        if failures:
            status = "BLOCKED"
        elif warnings:
            status = "NEEDS_REVIEW"
        else:
            status = "READY"

        blocking_reasons = [
            item["message"] for item in failures
        ]

        review_reasons = [
            item["message"] for item in warnings
        ]

        recommendations = []

        for item in failures:
            recommendations.append(
                "Resolve blocking issue: " + item["message"]
            )

        for item in warnings:
            recommendations.append(
                "Review: " + item["message"]
            )

        if status == "READY":
            recommendations.append(
                "Structural readiness checks passed. "
                "Continue with model-specific validation and training configuration."
            )

        return {
            "schema_version": "1.0",
            "task_type": task,
            "status": status,
            "checks": checks,
            "summary": summary,
            "blocking_reasons": blocking_reasons,
            "review_reasons": review_reasons,
            "recommendations": recommendations,
            "training_readiness": status,
        }

    def _check_images(self, records, checks):
        valid_records = [
            item for item in records
            if item.get("is_valid") is True
        ]

        corrupt_count = len(records) - len(valid_records)

        if not valid_records:
            self._check(
                checks,
                "valid_images",
                "FAIL",
                "No valid image files are available.",
            )
        else:
            self._check(
                checks,
                "valid_images",
                "PASS",
                "At least one valid image is available.",
                {"valid_images": len(valid_records)},
            )

        if corrupt_count:
            self._check(
                checks,
                "corrupt_images",
                "WARNING",
                "Some image files could not be decoded.",
                {"corrupt_images": corrupt_count},
            )
        else:
            self._check(
                checks,
                "corrupt_images",
                "PASS",
                "No corrupt image files were reported.",
            )

        return valid_records, corrupt_count

    def _evaluate_classification(
        self,
        records,
        valid_records,
        checks,
        label_mapping_confirmed,
    ):
        labeled_records = [
            item for item in valid_records
            if self._candidate_label(item) is not None
        ]

        unlabeled_count = len(valid_records) - len(labeled_records)

        class_counts = Counter(
            self._candidate_label(item)
            for item in labeled_records
        )

        classes = set(class_counts)

        if not class_counts:
            self._check(
                checks,
                "class_labels",
                "FAIL",
                "No class-label candidates were found in the image directory structure.",
            )
        elif len(classes) < 2:
            self._check(
                checks,
                "class_labels",
                "FAIL",
                "At least two class-label candidates are required for ordinary classification.",
                {"classes": sorted(classes)},
            )
        else:
            self._check(
                checks,
                "class_labels",
                "PASS",
                "At least two class-label candidates were found.",
                {
                    "class_count": len(classes),
                    "class_counts": dict(sorted(class_counts.items())),
                },
            )

        if unlabeled_count:
            self._check(
                checks,
                "unlabeled_images",
                "WARNING" if class_counts else "FAIL",
                "Some valid images do not have a folder-derived class candidate.",
                {"unlabeled_images": unlabeled_count},
            )
        else:
            self._check(
                checks,
                "unlabeled_images",
                "PASS",
                "All valid images have a folder-derived class candidate.",
            )

        low_sample_classes = {
            label: count
            for label, count in class_counts.items()
            if count < self.minimum_samples_per_class
        }

        if low_sample_classes:
            self._check(
                checks,
                "minimum_class_samples",
                "WARNING",
                "Some classes have fewer than the configured minimum number of images.",
                {
                    "minimum": self.minimum_samples_per_class,
                    "class_counts": dict(sorted(low_sample_classes.items())),
                },
            )
        elif class_counts:
            self._check(
                checks,
                "minimum_class_samples",
                "PASS",
                "Every candidate class meets the configured sample minimum.",
            )

        if class_counts:
            minimum = min(class_counts.values())
            maximum = max(class_counts.values())
            ratio = maximum / minimum if minimum else None

            if ratio is not None and ratio >= self.severe_imbalance_ratio:
                self._check(
                    checks,
                    "class_imbalance",
                    "WARNING",
                    "Class distribution has a severe count imbalance.",
                    {
                        "minority_count": minimum,
                        "majority_count": maximum,
                        "imbalance_ratio": round(ratio, 4),
                        "threshold": self.severe_imbalance_ratio,
                    },
                )
            else:
                self._check(
                    checks,
                    "class_imbalance",
                    "PASS",
                    "No severe class-count imbalance was detected.",
                    {"imbalance_ratio": round(ratio, 4)},
                )

        if label_mapping_confirmed:
            self._check(
                checks,
                "label_mapping_confirmation",
                "PASS",
                "User has explicitly confirmed the class-label mapping.",
            )
        else:
            self._check(
                checks,
                "label_mapping_confirmation",
                "WARNING",
                "Folder-derived class labels are candidates and have not been explicitly confirmed.",
            )

        split_counts = Counter()
        split_classes = {}

        for record in valid_records:
            split = self._normalize_split(record.get("split_candidate"))

            if split is None:
                continue

            split_counts[split] += 1
            label = self._candidate_label(record)

            if label is not None:
                split_classes.setdefault(split, set()).add(label)

        if not split_counts:
            self._check(
                checks,
                "dataset_splits",
                "WARNING",
                "Train, validation, and test directory splits could not be inferred.",
            )
        elif split_counts.get("train", 0) == 0:
            self._check(
                checks,
                "dataset_splits",
                "FAIL",
                "Split directories exist, but no training split was identified.",
                {"split_counts": dict(sorted(split_counts.items()))},
            )
        else:
            self._check(
                checks,
                "dataset_splits",
                "PASS",
                "A training split was identified.",
                {"split_counts": dict(sorted(split_counts.items()))},
            )

            missing_train_classes = (
                classes - split_classes.get("train", set())
            )

            if missing_train_classes:
                self._check(
                    checks,
                    "training_class_coverage",
                    "FAIL",
                    "Some candidate classes are absent from the training split.",
                    {"missing_classes": sorted(missing_train_classes)},
                )
            else:
                self._check(
                    checks,
                    "training_class_coverage",
                    "PASS",
                    "All detected candidate classes appear in the training split.",
                )

            if split_counts.get("validation", 0) == 0:
                self._check(
                    checks,
                    "validation_split",
                    "WARNING",
                    "No validation split was identified.",
                )
            else:
                missing_validation_classes = (
                    classes - split_classes.get("validation", set())
                )

                if missing_validation_classes:
                    self._check(
                        checks,
                        "validation_class_coverage",
                        "WARNING",
                        "Some candidate classes are absent from the validation split.",
                        {
                            "missing_classes": sorted(
                                missing_validation_classes
                            )
                        },
                    )
                else:
                    self._check(
                        checks,
                        "validation_class_coverage",
                        "PASS",
                        "All detected candidate classes appear in validation.",
                    )

        return {
            "class_count": len(classes),
            "class_counts": dict(sorted(class_counts.items())),
            "unlabeled_images": unlabeled_count,
            "split_counts": dict(sorted(split_counts.items())),
        }

    def _evaluate_detection(
        self,
        pipeline_result,
        valid_records,
        checks,
        label_mapping_confirmed,
    ):
        annotation = pipeline_result.get("annotation_validation")

        if not isinstance(annotation, dict):
            self._check(
                checks,
                "detection_annotations",
                "FAIL",
                "No detection annotation validation result was provided.",
            )
            return {
                "object_count": 0,
                "class_distribution": {},
            }

        annotation_format = annotation.get("format")

        if annotation_format not in self.DETECTION_FORMATS:
            self._check(
                checks,
                "detection_annotation_format",
                "FAIL",
                "The annotation format is not a supported detection format.",
                {"format": annotation_format},
            )
        else:
            self._check(
                checks,
                "detection_annotation_format",
                "PASS",
                "A supported detection annotation format was identified.",
                {"format": annotation_format},
            )

        if annotation.get("is_valid") is not True:
            self._check(
                checks,
                "detection_annotations",
                "FAIL",
                "Detection annotation validation reported errors.",
                {
                    "error_count": annotation.get("error_count"),
                },
            )
        else:
            self._check(
                checks,
                "detection_annotations",
                "PASS",
                "Detection annotation validation passed.",
            )

        summary = annotation.get("summary")

        if not isinstance(summary, dict):
            summary = {}

        object_count = summary.get(
            "valid_objects",
            summary.get("valid_annotations"),
        )

        if not self._valid_integer(object_count):
            self._check(
                checks,
                "annotated_objects",
                "FAIL",
                "The validator did not provide a valid non-negative object count.",
            )
            object_count = 0
        elif object_count == 0:
            self._check(
                checks,
                "annotated_objects",
                "FAIL",
                "No valid bounding-box objects were found.",
                {"valid_objects": 0},
            )
        else:
            self._check(
                checks,
                "annotated_objects",
                "PASS",
                "Valid annotated objects were found.",
                {"valid_objects": object_count},
            )

        class_distribution = (
            summary.get("objects_by_class_id")
            or summary.get("objects_by_class")
        )

        if isinstance(class_distribution, dict) and class_distribution:
            self._check(
                checks,
                "detection_class_distribution",
                "PASS",
                "Per-class object counts are available.",
                {"class_distribution": class_distribution},
            )

            counts = [
                value for value in class_distribution.values()
                if self._valid_integer(value) and value > 0
            ]

            if counts:
                ratio = max(counts) / min(counts)

                if ratio >= self.severe_imbalance_ratio:
                    self._check(
                        checks,
                        "detection_class_imbalance",
                        "WARNING",
                        "Object counts have a severe class imbalance.",
                        {"imbalance_ratio": round(ratio, 4)},
                    )
        else:
            self._check(
                checks,
                "detection_class_distribution",
                "WARNING",
                "Per-class object counts are not exposed by this annotation report.",
            )

        warning_count = annotation.get("warning_count", 0)

        if not self._valid_integer(warning_count):
            warning_count = 0

        if warning_count:
            self._check(
                checks,
                "annotation_warnings",
                "WARNING",
                "Annotation validation produced warning-level findings.",
                {"warning_count": warning_count},
            )
        else:
            self._check(
                checks,
                "annotation_warnings",
                "PASS",
                "No annotation warnings were reported.",
            )

        if label_mapping_confirmed:
            self._check(
                checks,
                "label_mapping_confirmation",
                "PASS",
                "User has explicitly confirmed the detection class mapping.",
            )
        else:
            self._check(
                checks,
                "label_mapping_confirmation",
                "WARNING",
                "Detection class semantics have not been explicitly confirmed.",
            )

        return {
            "object_count": object_count,
            "class_distribution": (
                class_distribution
                if isinstance(class_distribution, dict)
                else {}
            ),
            "annotation_format": annotation_format,
        }

    def _evaluate_segmentation(
        self,
        pipeline_result,
        checks,
        label_mapping_confirmed,
    ):
        """Assess segmentation evidence from the annotation validator."""

        annotation = pipeline_result.get("annotation_validation")

        if not isinstance(annotation, dict):
            self._check(
                checks,
                "segmentation_annotations",
                "FAIL",
                "No segmentation annotation validation result was provided.",
            )
            return {
                "annotation_format": None,
                "valid_annotations": 0,
                "class_ids": [],
            }

        annotation_format = annotation.get("format")

        supported_formats = {
            "yolo_segmentation",
            "coco_segmentation",
            "semantic_mask",
        }

        if annotation_format not in supported_formats:
            self._check(
                checks,
                "segmentation_annotation_format",
                "FAIL",
                "A supported segmentation annotation format is required.",
                {"format": annotation_format},
            )
            return {
                "annotation_format": annotation_format,
                "valid_annotations": 0,
                "class_ids": [],
            }

        self._check(
            checks,
            "segmentation_annotation_format",
            "PASS",
            "A supported segmentation annotation format was identified.",
            {"format": annotation_format},
        )

        if annotation.get("is_valid") is not True:
            self._check(
                checks,
                "segmentation_annotations",
                "FAIL",
                "Segmentation annotation validation reported errors.",
                {"error_count": annotation.get("error_count")},
            )
        else:
            self._check(
                checks,
                "segmentation_annotations",
                "PASS",
                "Segmentation annotation validation passed.",
            )

        summary = annotation.get("summary")
        if not isinstance(summary, dict):
            summary = {}

        class_ids = []
        valid_count = 0
        class_distribution = {}

        if annotation_format == "semantic_mask":
            valid_count = summary.get("valid_masks", 0)
            raw_class_ids = summary.get("class_ids", [])

            if isinstance(raw_class_ids, list):
                class_ids = raw_class_ids

            if (
                isinstance(valid_count, bool)
                or not isinstance(valid_count, int)
                or valid_count <= 0
            ):
                self._check(
                    checks,
                    "valid_segmentation_masks",
                    "FAIL",
                    "No valid semantic segmentation masks were found.",
                    {"valid_masks": valid_count},
                )
            else:
                self._check(
                    checks,
                    "valid_segmentation_masks",
                    "PASS",
                    "Valid semantic masks were found.",
                    {"valid_masks": valid_count},
                )

            pixel_count = summary.get("valid_pixel_count", 0)

            if (
                isinstance(pixel_count, bool)
                or not isinstance(pixel_count, int)
                or pixel_count <= 0
            ):
                self._check(
                    checks,
                    "segmentation_pixels",
                    "FAIL",
                    "No valid segmentation pixels were found.",
                )
            else:
                self._check(
                    checks,
                    "segmentation_pixels",
                    "PASS",
                    "Valid labeled pixels are available.",
                    {"valid_pixel_count": pixel_count},
                )

            class_distribution = summary.get(
                "class_pixel_counts", {}
            )

            if not class_ids:
                self._check(
                    checks,
                    "segmentation_class_ids",
                    "FAIL",
                    "No valid class IDs were found in semantic masks.",
                )
            elif len(class_ids) == 1:
                self._check(
                    checks,
                    "segmentation_class_ids",
                    "WARNING",
                    "Only one class ID was detected; verify background and foreground encoding.",
                    {"class_ids": class_ids},
                )
            else:
                self._check(
                    checks,
                    "segmentation_class_ids",
                    "PASS",
                    "Multiple semantic class IDs were detected.",
                    {"class_ids": class_ids},
                )

            if summary.get("matched_masks") is None:
                self._check(
                    checks,
                    "mask_image_matching",
                    "WARNING",
                    "Mask-to-image dimension and pairing checks were not requested.",
                )

        else:
            if annotation_format == "yolo_segmentation":
                valid_count = summary.get("valid_polygons", 0)
                class_distribution = summary.get(
                    "objects_by_class_id", {}
                )
                matched_count = summary.get("matched_label_files")
                total_label_files = summary.get("label_files", 0)

            else:
                valid_count = summary.get("valid_annotations", 0)
                class_distribution = {}
                matched_count = None
                total_label_files = None

            if (
                isinstance(valid_count, bool)
                or not isinstance(valid_count, int)
                or valid_count <= 0
            ):
                self._check(
                    checks,
                    "segmentation_polygons",
                    "FAIL",
                    "No valid segmentation polygons or annotations were found.",
                    {"valid_annotations": valid_count},
                )
            else:
                self._check(
                    checks,
                    "segmentation_polygons",
                    "PASS",
                    "Valid segmentation polygons or annotations were found.",
                    {"valid_annotations": valid_count},
                )

            if annotation_format == "yolo_segmentation":
                if not class_distribution:
                    self._check(
                        checks,
                        "segmentation_class_distribution",
                        "WARNING",
                        "No per-class polygon distribution was available.",
                    )
                else:
                    class_ids = sorted(
                        int(key) for key in class_distribution
                    )
                    self._check(
                        checks,
                        "segmentation_class_distribution",
                        "PASS",
                        "Per-class polygon counts are available.",
                        {"class_distribution": class_distribution},
                    )

                if matched_count is None:
                    self._check(
                        checks,
                        "segmentation_image_matching",
                        "WARNING",
                        "YOLO polygon-to-image matching was not requested.",
                    )

            else:
                category_count = summary.get("valid_categories", 0)

                if category_count <= 0:
                    self._check(
                        checks,
                        "segmentation_categories",
                        "FAIL",
                        "COCO segmentation contains no valid categories.",
                    )
                else:
                    self._check(
                        checks,
                        "segmentation_categories",
                        "PASS",
                        "COCO segmentation categories are available.",
                        {"valid_categories": category_count},
                    )

                # COCO file references are not yet checked against the image directory.
                self._check(
                    checks,
                    "segmentation_image_matching",
                    "WARNING",
                    "COCO annotation image references have not been checked against actual image files.",
                )

        warning_count = annotation.get("warning_count", 0)

        if (
            isinstance(warning_count, int)
            and not isinstance(warning_count, bool)
            and warning_count > 0
        ):
            self._check(
                checks,
                "segmentation_annotation_warnings",
                "WARNING",
                "Segmentation validation produced warning-level findings.",
                {"warning_count": warning_count},
            )

        if label_mapping_confirmed:
            self._check(
                checks,
                "label_mapping_confirmation",
                "PASS",
                "User has explicitly confirmed the segmentation label mapping.",
            )
        else:
            self._check(
                checks,
                "label_mapping_confirmation",
                "WARNING",
                "Segmentation class semantics have not been explicitly confirmed.",
            )

        return {
            "annotation_format": annotation_format,
            "valid_annotations": valid_count,
            "class_ids": class_ids,
            "class_distribution": class_distribution,
        }

    def evaluate(
        self,
        pipeline_result,
        task_type,
        label_mapping_confirmed=False,
    ):
        """
        Evaluate a VisionDatasetPipeline result for one task.

        Returns READY, NEEDS_REVIEW, or BLOCKED.

        Segmentation remains BLOCKED until a dedicated mask/polygon
        annotation validator is available.
        """
        task = self._normalize_task(task_type)

        if not isinstance(pipeline_result, dict):
            raise TypeError("pipeline_result must be a dictionary.")

        profile = pipeline_result.get("dataset_profile")

        if not isinstance(profile, dict):
            raise ValueError(
                "pipeline_result must contain a dataset_profile dictionary."
            )

        records = profile.get("images")

        if not isinstance(records, list):
            raise ValueError(
                "dataset_profile must contain an images list."
            )

        if any(not isinstance(item, dict) for item in records):
            raise ValueError("Every image record must be a dictionary.")

        if not isinstance(label_mapping_confirmed, bool):
            raise TypeError("label_mapping_confirmed must be a boolean.")

        checks = []

        valid_records, corrupt_count = self._check_images(records, checks)

        if task == "classification":
            task_summary = self._evaluate_classification(
                records,
                valid_records,
                checks,
                label_mapping_confirmed,
            )

        elif task == "object_detection":
            task_summary = self._evaluate_detection(
                pipeline_result,
                valid_records,
                checks,
                label_mapping_confirmed,
            )

        elif task == "segmentation":
            task_summary = self._evaluate_segmentation(
                pipeline_result,
                checks,
                label_mapping_confirmed,
            )

        else:
            raise RuntimeError(f"Unhandled task type: {task}")

        summary = {
            "total_images": len(records),
            "valid_images": len(valid_records),
            "corrupt_images": corrupt_count,
            **task_summary,
        }

        return self._finish(task, checks, summary)
