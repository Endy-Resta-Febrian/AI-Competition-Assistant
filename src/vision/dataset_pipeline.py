"""Orchestration pipeline for computer vision dataset analysis."""

from collections import Counter


class VisionDatasetPipeline:
    """
    Coordinate image profiling, annotation validation, and optional
    image quality analysis.

    This pipeline does not modify source data and does not determine
    model-training readiness.
    """

    FORMAT_ALIASES = {
        "yolo": "yolo",
        "coco": "coco",
        "voc": "voc",
        "pascal_voc": "voc",
        "pascal-voc": "voc",
        "yolo_segmentation": "yolo_segmentation",
        "yolo-segmentation": "yolo_segmentation",
        "coco_segmentation": "coco_segmentation",
        "coco-segmentation": "coco_segmentation",
        "semantic_mask": "semantic_mask",
        "masks": "semantic_mask",
    }

    def __init__(
        self,
        profiler=None,
        annotation_validator=None,
        quality_analyzer=None,
        readiness_engine=None,
        segmentation_validator=None,
    ):
        from src.vision.dataset_profiler import VisionDatasetProfiler
        from src.vision.annotation_validator import AnnotationValidator
        from src.vision.image_quality import ImageQualityAnalyzer
        from src.vision.task_readiness import VisionTaskReadinessEngine
        from src.vision.segmentation_validator import SegmentationAnnotationValidator

        self.profiler = profiler or VisionDatasetProfiler()
        self.annotation_validator = (
            annotation_validator or AnnotationValidator()
        )
        self.quality_analyzer = (
            quality_analyzer or ImageQualityAnalyzer()
        )
        self.readiness_engine = (
            readiness_engine
            if readiness_engine is not None
            else VisionTaskReadinessEngine()
        )
        self.segmentation_validator = (
            segmentation_validator
            if segmentation_validator is not None
            else SegmentationAnnotationValidator()
        )

    def run(
        self,
        dataset_dir,
        recursive=True,
        compute_hashes=False,
        annotation_format=None,
        annotation_path=None,
        image_dir=None,
        class_names=None,
        analyze_quality=False,
        task_type=None,
        label_mapping_confirmed=False,
        mask_class_ids=None,
        mask_ignore_index=None,
        mask_color_mapping=None,
    ):
        """
        Run image profiling and optionally annotation and quality analysis.

        Annotation format:
            yolo: annotation_path is the label directory.
            coco: annotation_path is the COCO JSON file.
            voc: annotation_path is the Pascal VOC XML directory.

        image_dir is used for YOLO and VOC image-reference checks.
        COCO image-file existence is not currently checked.
        """
        if annotation_format is None and annotation_path is not None:
            raise ValueError(
                "annotation_format is required when annotation_path is provided."
            )

        if annotation_format is not None and annotation_path is None:
            raise ValueError(
                "annotation_path is required when annotation_format is provided."
            )

        canonical_format = None

        if annotation_format is not None:
            if not isinstance(annotation_format, str):
                raise TypeError("annotation_format must be a string.")

            canonical_format = self.FORMAT_ALIASES.get(
                annotation_format.strip().lower()
            )

            if canonical_format is None:
                raise ValueError(
                    "Unsupported annotation format. "
                    "Use yolo, coco, or voc."
                )

        if not isinstance(analyze_quality, bool):
            raise TypeError("analyze_quality must be a boolean.")

        if not isinstance(label_mapping_confirmed, bool):
            raise TypeError("label_mapping_confirmed must be a boolean.")

        if task_type is None and label_mapping_confirmed:
            raise ValueError(
                "label_mapping_confirmed requires an explicit task_type."
            )

        segmentation_formats = {
            "yolo_segmentation",
            "coco_segmentation",
            "semantic_mask",
        }

        if (
            canonical_format in segmentation_formats
            and task_type is not None
            and str(task_type).strip().lower()
            not in {"segmentation", "image_segmentation"}
        ):
            raise ValueError(
                "Segmentation annotations require task_type='segmentation'."
            )

        profile = self.profiler.profile(
            dataset_dir,
            recursive=recursive,
            compute_hashes=compute_hashes,
        )

        annotation_result = None
        pipeline_warnings = []

        if canonical_format == "yolo":
            annotation_result = self.annotation_validator.validate_yolo(
                label_dir=annotation_path,
                image_dir=image_dir,
                class_names=class_names,
            )

        elif canonical_format == "coco":
            annotation_result = self.annotation_validator.validate_coco(
                annotation_path
            )

            if image_dir is not None:
                pipeline_warnings.append(
                    "COCO image-file existence is not checked by the "
                    "current annotation validator."
                )

        elif canonical_format == "voc":
            annotation_result = self.annotation_validator.validate_voc(
                xml_dir=annotation_path,
                image_dir=image_dir,
                class_names=class_names,
            )

        elif canonical_format == "yolo_segmentation":
            annotation_result = (
                self.segmentation_validator.validate_yolo_polygons(
                    label_dir=annotation_path,
                    image_dir=image_dir,
                    class_names=class_names,
                )
            )

        elif canonical_format == "coco_segmentation":
            annotation_result = (
                self.segmentation_validator.validate_coco_polygons(
                    annotation_path
                )
            )
            pipeline_warnings.append(
                "COCO segmentation image-file existence is not verified "
                "by the current validator."
            )

        elif canonical_format == "semantic_mask":
            annotation_result = self.segmentation_validator.validate_masks(
                mask_dir=annotation_path,
                image_dir=image_dir,
                class_ids=mask_class_ids,
                ignore_index=mask_ignore_index,
                color_to_class_id=mask_color_mapping,
            )

        quality_records = []

        if analyze_quality:
            for image_record in profile["images"]:
                if not image_record["is_valid"]:
                    continue

                quality_records.append(
                    self.quality_analyzer.analyze(image_record["path"])
                )

        quality_flag_counts = Counter(
            flag
            for record in quality_records
            if record["is_valid"]
            for flag in record["quality_flags"]
        )

        if analyze_quality:
            pipeline_warnings.append(
                "Image quality flags are heuristic indicators, "
                "not universal training-suitability decisions."
            )

        if annotation_result is None:
            annotation_status = "not_requested"
        elif annotation_result["is_valid"]:
            annotation_status = "valid"
        else:
            annotation_status = "invalid"

        summary = {
            "image_count": profile["summary"]["image_files"],
            "valid_image_count": profile["summary"]["valid_images"],
            "corrupt_image_count": profile["summary"]["corrupt_images"],
            "annotation_status": annotation_status,
            "quality_analysis_requested": analyze_quality,
            "quality_images_analyzed": len(quality_records),
            "quality_flag_counts": dict(sorted(quality_flag_counts.items())),
            "training_readiness": "not_assessed",
        }

        result = {
            "schema_version": "1.0",
            "dataset_profile": profile,
            "annotation_validation": annotation_result,
            "quality_analysis": quality_records,
            "task_readiness": None,
            "summary": summary,
            "warnings": profile["warnings"] + pipeline_warnings,
        }

        # Readiness is opt-in. Profiling alone never implies training readiness.
        if task_type is not None:
            readiness = self.readiness_engine.evaluate(
                result,
                task_type,
                label_mapping_confirmed=label_mapping_confirmed,
            )

            result["task_readiness"] = readiness
            result["summary"]["training_readiness"] = readiness["status"]

        return result
