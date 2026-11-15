"""Read-only validation for semantic masks and instance segmentation polygons."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


class SegmentationAnnotationValidator:
    """
    Validate semantic masks, YOLO segmentation polygons, and COCO segmentation.

    Supported:
    - Integer-valued semantic masks (grayscale and palette-index images).
    - RGB/RGBA masks with an explicit RGB-to-class-ID mapping.
    - YOLO segmentation polygon rows.
    - COCO polygon segmentation.
    - Basic COCO RLE structure validation.

    Compressed COCO RLE is not decoded in this module.
    """

    IMAGE_EXTENSIONS = frozenset({
        ".jpg", ".jpeg", ".png", ".bmp",
        ".gif", ".tif", ".tiff", ".webp",
    })

    INTEGER_MASK_MODES = frozenset({
        "1", "L", "P", "I", "I;16", "I;16B", "I;16L",
    })

    def __init__(self):
        pass

    @staticmethod
    def _issue(issues, code, message, severity="error", file=None, line=None):
        issues.append({
            "code": code,
            "severity": severity,
            "message": message,
            "file": str(file) if file is not None else None,
            "line": line,
        })

    @staticmethod
    def _result(annotation_format, issues, summary, records=None):
        return {
            "format": annotation_format,
            "is_valid": not any(
                item["severity"] == "error" for item in issues
            ),
            "summary": summary,
            "issues": issues,
            "records": records or [],
            "error_count": sum(
                item["severity"] == "error" for item in issues
            ),
            "warning_count": sum(
                item["severity"] == "warning" for item in issues
            ),
        }

    @staticmethod
    def _class_names(class_names):
        if class_names is None:
            return None

        if not isinstance(class_names, (list, tuple)):
            raise TypeError("class_names must be a list or tuple.")

        if any(
            not isinstance(value, str) or not value.strip()
            for value in class_names
        ):
            raise ValueError("class_names must contain non-empty strings.")

        return list(class_names)

    @staticmethod
    def _class_ids(class_ids):
        if class_ids is None:
            return None

        if not isinstance(class_ids, (list, tuple, set)):
            raise TypeError("class_ids must be a list, tuple, or set.")

        values = list(class_ids)

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 0
            for value in values
        ):
            raise ValueError("class_ids must contain non-negative integers.")

        if len(values) != len(set(values)):
            raise ValueError("class_ids must not contain duplicates.")

        return {int(value) for value in values}

    @staticmethod
    def _color_mapping(color_to_class_id):
        if color_to_class_id is None:
            return None

        if not isinstance(color_to_class_id, dict):
            raise TypeError("color_to_class_id must be a dictionary.")

        mapping = {}

        for color, class_id in color_to_class_id.items():
            if not isinstance(color, (tuple, list)) or len(color) != 3:
                raise ValueError(
                    "RGB mapping keys must be (red, green, blue) tuples."
                )

            if any(
                isinstance(channel, bool)
                or not isinstance(channel, (int, np.integer))
                or not 0 <= channel <= 255
                for channel in color
            ):
                raise ValueError(
                    "RGB mapping channels must be integers in [0, 255]."
                )

            if (
                isinstance(class_id, bool)
                or not isinstance(class_id, (int, np.integer))
                or class_id < 0
            ):
                raise ValueError(
                    "RGB mapping class IDs must be non-negative integers."
                )

            mapping[tuple(int(channel) for channel in color)] = int(class_id)

        return mapping

    @staticmethod
    def _image_index(image_dir):
        root = Path(image_dir).expanduser()

        if not root.exists():
            raise FileNotFoundError(f"Image directory not found: {root}")

        if not root.is_dir():
            raise NotADirectoryError(
                f"Image path is not a directory: {root}"
            )

        root = root.resolve()
        index = defaultdict(list)

        for path in sorted(root.rglob("*")):
            try:
                if not path.is_file():
                    continue

                if path.suffix.lower() not in (
                    SegmentationAnnotationValidator.IMAGE_EXTENSIONS
                ):
                    continue

                resolved = path.resolve()

                try:
                    relative = resolved.relative_to(root)
                except ValueError:
                    continue

                key = relative.with_suffix("").as_posix()
                index[key].append(resolved)

            except OSError:
                continue

        return root, index

    @staticmethod
    def _polygon_area(points):
        total = 0.0
        count = len(points)

        for index in range(count):
            x1, y1 = points[index]
            x2, y2 = points[(index + 1) % count]
            total += x1 * y2 - x2 * y1

        return abs(total) / 2.0

    def validate_yolo_polygons(
        self,
        label_dir,
        image_dir=None,
        class_names=None,
    ):
        """
        Validate YOLO segmentation TXT rows.

        Format:
            class_id x1 y1 x2 y2 x3 y3 ...

        Each polygon needs at least three coordinate pairs.
        Coordinates must be finite, normalized, and form non-zero area.
        """
        labels_root = Path(label_dir).expanduser()

        if not labels_root.exists():
            raise FileNotFoundError(
                f"YOLO segmentation directory not found: {labels_root}"
            )

        if not labels_root.is_dir():
            raise NotADirectoryError(
                f"YOLO segmentation path is not a directory: {labels_root}"
            )

        names = self._class_names(class_names)
        issues = []
        records = []

        files = sorted(labels_root.rglob("*.txt"))

        if not files:
            self._issue(
                issues,
                "no_label_files",
                "No YOLO segmentation TXT files were found.",
            )

        image_root = None
        images_by_key = {}

        if image_dir is not None:
            image_root, images_by_key = self._image_index(image_dir)

        polygon_count = 0
        valid_polygons = 0
        class_counts = Counter()
        label_keys = set()
        matched_files = 0

        for label_path in files:
            relative = label_path.relative_to(labels_root)
            key = relative.with_suffix("").as_posix()
            label_keys.add(key)

            matching = images_by_key.get(key, [])

            if image_root is not None:
                if len(matching) == 1:
                    matched_files += 1
                elif len(matching) == 0:
                    self._issue(
                        issues,
                        "label_without_image",
                        "No matching image was found for the polygon label.",
                        severity="warning",
                        file=relative,
                    )
                else:
                    self._issue(
                        issues,
                        "ambiguous_image_match",
                        "Multiple images match this polygon label.",
                        severity="warning",
                        file=relative,
                    )

            try:
                content = label_path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError) as exc:
                self._issue(
                    issues,
                    "label_read_error",
                    f"Cannot read YOLO polygon file: {exc}",
                    file=relative,
                )
                continue

            file_valid = True
            file_polygons = 0

            for line_number, line in enumerate(content.splitlines(), 1):
                tokens = line.split()

                if not tokens:
                    continue

                polygon_count += 1
                file_polygons += 1

                if len(tokens) < 7 or (len(tokens) - 1) % 2 != 0:
                    self._issue(
                        issues,
                        "invalid_polygon_coordinate_count",
                        "Polygon needs at least three complete coordinate pairs.",
                        file=relative,
                        line=line_number,
                    )
                    file_valid = False
                    continue

                try:
                    class_id = int(tokens[0])
                except ValueError:
                    self._issue(
                        issues,
                        "invalid_class_id",
                        "class_id must be a non-negative integer.",
                        file=relative,
                        line=line_number,
                    )
                    file_valid = False
                    continue

                if class_id < 0:
                    self._issue(
                        issues,
                        "negative_class_id",
                        "class_id cannot be negative.",
                        file=relative,
                        line=line_number,
                    )
                    file_valid = False
                    continue

                if names is not None and class_id >= len(names):
                    self._issue(
                        issues,
                        "unknown_class_id",
                        f"class_id {class_id} is outside the class_names range.",
                        file=relative,
                        line=line_number,
                    )
                    file_valid = False
                    continue

                try:
                    coordinates = [float(token) for token in tokens[1:]]
                except ValueError:
                    self._issue(
                        issues,
                        "invalid_coordinate",
                        "Polygon coordinates must be numeric.",
                        file=relative,
                        line=line_number,
                    )
                    file_valid = False
                    continue

                if not all(math.isfinite(value) for value in coordinates):
                    self._issue(
                        issues,
                        "non_finite_coordinate",
                        "Polygon coordinates must be finite.",
                        file=relative,
                        line=line_number,
                    )
                    file_valid = False
                    continue

                if any(value < 0 or value > 1 for value in coordinates):
                    self._issue(
                        issues,
                        "polygon_out_of_bounds",
                        "YOLO polygon coordinates must be within [0, 1].",
                        file=relative,
                        line=line_number,
                    )
                    file_valid = False
                    continue

                points = list(zip(coordinates[::2], coordinates[1::2]))

                if self._polygon_area(points) <= 1e-12:
                    self._issue(
                        issues,
                        "zero_area_polygon",
                        "Polygon must have non-zero area.",
                        file=relative,
                        line=line_number,
                    )
                    file_valid = False
                    continue

                valid_polygons += 1
                class_counts[class_id] += 1

            records.append({
                "file": relative.as_posix(),
                "polygon_count": file_polygons,
                "is_valid": file_valid,
            })

        images_without_labels = []

        if image_root is not None:
            for key, image_paths in images_by_key.items():
                if key not in label_keys:
                    for path in image_paths:
                        relative = path.relative_to(image_root).as_posix()
                        images_without_labels.append(relative)
                        self._issue(
                            issues,
                            "image_without_label",
                            "Image has no corresponding YOLO segmentation label.",
                            severity="warning",
                            file=relative,
                        )

        summary = {
            "label_files": len(files),
            "polygon_rows": polygon_count,
            "valid_polygons": valid_polygons,
            "objects_by_class_id": {
                str(key): value
                for key, value in sorted(class_counts.items())
            },
            "matched_label_files": (
                matched_files if image_root is not None else None
            ),
            "images_without_labels": len(images_without_labels),
            "class_names_provided": names is not None,
        }

        return self._result(
            "yolo_segmentation",
            issues,
            summary,
            records,
        )

    def validate_coco_polygons(self, annotation_file):
        """
        Validate COCO polygon segmentation and basic RLE structure.

        Polygon coordinates use pixel coordinates.
        Compressed RLE strings are not decoded; they generate a warning.
        """
        path = Path(annotation_file).expanduser()

        if not path.exists():
            raise FileNotFoundError(
                f"COCO segmentation file not found: {path}"
            )

        if not path.is_file():
            raise ValueError("COCO annotation path must be a file.")

        issues = []

        try:
            with path.open("r", encoding="utf-8-sig") as stream:
                data = json.load(stream)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            self._issue(
                issues,
                "invalid_json",
                f"Cannot parse COCO JSON: {exc}",
                file=path,
            )
            return self._result(
                "coco_segmentation",
                issues,
                {
                    "images": 0,
                    "categories": 0,
                    "annotations": 0,
                    "valid_annotations": 0,
                    "unverified_rle_annotations": 0,
                },
            )

        if not isinstance(data, dict):
            self._issue(
                issues,
                "invalid_root",
                "COCO JSON root must be an object.",
                file=path,
            )
            data = {}

        def collection(key):
            value = data.get(key)

            if not isinstance(value, list):
                self._issue(
                    issues,
                    "invalid_collection",
                    f"COCO field '{key}' must be an array.",
                    file=path,
                )
                return []

            return value

        images = collection("images")
        categories = collection("categories")
        annotations = collection("annotations")

        image_map = {}
        category_ids = set()
        annotation_ids = set()

        for index, record in enumerate(images, 1):
            if not isinstance(record, dict):
                self._issue(
                    issues,
                    "invalid_image_record",
                    "Image record must be an object.",
                    file=path,
                    line=index,
                )
                continue

            image_id = record.get("id")
            width = record.get("width")
            height = record.get("height")
            filename = record.get("file_name")

            if (
                isinstance(image_id, bool)
                or not isinstance(image_id, int)
                or image_id < 0
            ):
                self._issue(
                    issues,
                    "invalid_image_id",
                    "Image id must be a non-negative integer.",
                    file=path,
                    line=index,
                )
                continue

            if image_id in image_map:
                self._issue(
                    issues,
                    "duplicate_image_id",
                    f"Duplicate image id: {image_id}.",
                    file=path,
                    line=index,
                )
                continue

            if (
                isinstance(width, bool)
                or not isinstance(width, int)
                or width <= 0
                or isinstance(height, bool)
                or not isinstance(height, int)
                or height <= 0
            ):
                self._issue(
                    issues,
                    "invalid_image_dimensions",
                    f"Image {image_id} needs positive integer dimensions.",
                    file=path,
                    line=index,
                )
                continue

            if not isinstance(filename, str) or not filename.strip():
                self._issue(
                    issues,
                    "invalid_image_filename",
                    f"Image {image_id} needs a valid file_name.",
                    file=path,
                    line=index,
                )
                continue

            image_map[image_id] = (width, height)

        for index, record in enumerate(categories, 1):
            if not isinstance(record, dict):
                self._issue(
                    issues,
                    "invalid_category_record",
                    "Category record must be an object.",
                    file=path,
                    line=index,
                )
                continue

            category_id = record.get("id")
            name = record.get("name")

            if (
                isinstance(category_id, bool)
                or not isinstance(category_id, int)
                or category_id < 0
            ):
                self._issue(
                    issues,
                    "invalid_category_id",
                    "Category id must be a non-negative integer.",
                    file=path,
                    line=index,
                )
                continue

            if category_id in category_ids:
                self._issue(
                    issues,
                    "duplicate_category_id",
                    f"Duplicate category id: {category_id}.",
                    file=path,
                    line=index,
                )
                continue

            if not isinstance(name, str) or not name.strip():
                self._issue(
                    issues,
                    "invalid_category_name",
                    f"Category {category_id} needs a name.",
                    file=path,
                    line=index,
                )
                continue

            category_ids.add(category_id)

        valid_annotations = 0
        polygon_count = 0
        unverified_rle = 0

        for index, annotation in enumerate(annotations, 1):
            if not isinstance(annotation, dict):
                self._issue(
                    issues,
                    "invalid_annotation_record",
                    "Annotation record must be an object.",
                    file=path,
                    line=index,
                )
                continue

            valid = True
            annotation_id = annotation.get("id")
            image_id = annotation.get("image_id")
            category_id = annotation.get("category_id")
            segmentation = annotation.get("segmentation")

            if (
                isinstance(annotation_id, bool)
                or not isinstance(annotation_id, int)
                or annotation_id < 0
            ):
                self._issue(
                    issues,
                    "invalid_annotation_id",
                    "Annotation id must be a non-negative integer.",
                    file=path,
                    line=index,
                )
                valid = False
            elif annotation_id in annotation_ids:
                self._issue(
                    issues,
                    "duplicate_annotation_id",
                    f"Duplicate annotation id: {annotation_id}.",
                    file=path,
                    line=index,
                )
                valid = False
            else:
                annotation_ids.add(annotation_id)

            if image_id not in image_map:
                self._issue(
                    issues,
                    "unknown_image_reference",
                    f"Unknown image reference: {image_id}.",
                    file=path,
                    line=index,
                )
                valid = False

            if category_id not in category_ids:
                self._issue(
                    issues,
                    "unknown_category_reference",
                    f"Unknown category reference: {category_id}.",
                    file=path,
                    line=index,
                )
                valid = False

            dimensions = image_map.get(image_id)
            image_width, image_height = dimensions if dimensions else (None, None)

            if isinstance(segmentation, list):
                if not segmentation:
                    self._issue(
                        issues,
                        "empty_segmentation",
                        "Polygon segmentation must contain at least one polygon.",
                        file=path,
                        line=index,
                    )
                    valid = False
                else:
                    for polygon_index, polygon in enumerate(segmentation, 1):
                        polygon_count += 1

                        if (
                            not isinstance(polygon, list)
                            or len(polygon) < 6
                            or len(polygon) % 2 != 0
                        ):
                            self._issue(
                                issues,
                                "invalid_polygon_coordinate_count",
                                (
                                    f"Polygon {polygon_index} requires "
                                    "at least three coordinate pairs."
                                ),
                                file=path,
                                line=index,
                            )
                            valid = False
                            continue

                        if not all(
                            isinstance(value, (int, float))
                            and not isinstance(value, bool)
                            and math.isfinite(value)
                            for value in polygon
                        ):
                            self._issue(
                                issues,
                                "invalid_polygon_coordinate",
                                "COCO polygon coordinates must be finite numbers.",
                                file=path,
                                line=index,
                            )
                            valid = False
                            continue

                        points = list(zip(polygon[::2], polygon[1::2]))

                        if self._polygon_area(points) <= 1e-12:
                            self._issue(
                                issues,
                                "zero_area_polygon",
                                "COCO polygon must have non-zero area.",
                                file=path,
                                line=index,
                            )
                            valid = False
                            continue

                        if dimensions and any(
                            x < 0 or x > image_width
                            or y < 0 or y > image_height
                            for x, y in points
                        ):
                            self._issue(
                                issues,
                                "polygon_out_of_bounds",
                                "COCO polygon extends outside image dimensions.",
                                file=path,
                                line=index,
                            )
                            valid = False

            elif isinstance(segmentation, dict):
                size = segmentation.get("size")
                counts = segmentation.get("counts")

                if (
                    not isinstance(size, list)
                    or len(size) != 2
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value <= 0
                        for value in size
                    )
                ):
                    self._issue(
                        issues,
                        "invalid_rle_size",
                        "RLE size must be [height, width] with positive integers.",
                        file=path,
                        line=index,
                    )
                    valid = False
                elif dimensions and size != [image_height, image_width]:
                    self._issue(
                        issues,
                        "rle_dimension_mismatch",
                        "RLE dimensions do not match the referenced image.",
                        file=path,
                        line=index,
                    )
                    valid = False

                if isinstance(counts, list):
                    if any(
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value < 0
                        for value in counts
                    ):
                        self._issue(
                            issues,
                            "invalid_rle_counts",
                            "Uncompressed RLE counts must be non-negative integers.",
                            file=path,
                            line=index,
                        )
                        valid = False
                    elif isinstance(size, list) and len(size) == 2:
                        if sum(counts) != size[0] * size[1]:
                            self._issue(
                                issues,
                                "rle_pixel_count_mismatch",
                                "Uncompressed RLE counts must sum to height * width.",
                                file=path,
                                line=index,
                            )
                            valid = False

                elif isinstance(counts, str):
                    unverified_rle += 1
                    self._issue(
                        issues,
                        "compressed_rle_not_decoded",
                        "Compressed COCO RLE was not decoded; pycocotools is required for full verification.",
                        severity="warning",
                        file=path,
                        line=index,
                    )

                else:
                    self._issue(
                        issues,
                        "invalid_rle_counts",
                        "RLE counts must be a list or compressed string.",
                        file=path,
                        line=index,
                    )
                    valid = False

            else:
                self._issue(
                    issues,
                    "unsupported_segmentation_structure",
                    "Segmentation must be a polygon list or COCO RLE object.",
                    file=path,
                    line=index,
                )
                valid = False

            if valid:
                valid_annotations += 1

        if not image_map:
            self._issue(
                issues,
                "no_valid_images",
                "No valid image records were found.",
                file=path,
            )

        if not category_ids:
            self._issue(
                issues,
                "no_valid_categories",
                "No valid category records were found.",
                file=path,
            )

        summary = {
            "images": len(images),
            "valid_images": len(image_map),
            "categories": len(categories),
            "valid_categories": len(category_ids),
            "annotations": len(annotations),
            "valid_annotations": valid_annotations,
            "polygon_count": polygon_count,
            "unverified_rle_annotations": unverified_rle,
            "compressed_rle_fully_decoded": False,
        }

        return self._result(
            "coco_segmentation",
            issues,
            summary,
        )

    def validate_masks(
        self,
        mask_dir,
        image_dir=None,
        class_ids=None,
        ignore_index=None,
        color_to_class_id=None,
    ):
        """
        Validate semantic segmentation masks.

        Grayscale/palette masks use pixel values as class IDs.
        RGB/RGBA masks require an explicit RGB-to-class-ID mapping.

        Matched image and mask dimensions must agree.
        """
        masks_root = Path(mask_dir).expanduser()

        if not masks_root.exists():
            raise FileNotFoundError(
                f"Mask directory not found: {masks_root}"
            )

        if not masks_root.is_dir():
            raise NotADirectoryError(
                f"Mask path is not a directory: {masks_root}"
            )

        allowed_ids = self._class_ids(class_ids)
        mapping = self._color_mapping(color_to_class_id)

        if ignore_index is not None and (
            isinstance(ignore_index, bool)
            or not isinstance(ignore_index, (int, np.integer))
        ):
            raise TypeError("ignore_index must be an integer or None.")

        if allowed_ids is not None and ignore_index in allowed_ids:
            raise ValueError("ignore_index must not be included in class_ids.")

        masks_root = masks_root.resolve()

        mask_paths = []

        for path in sorted(masks_root.rglob("*")):
            try:
                if (
                    path.is_file()
                    and path.suffix.lower() in self.IMAGE_EXTENSIONS
                ):
                    resolved = path.resolve()

                    try:
                        resolved.relative_to(masks_root)
                    except ValueError:
                        continue

                    mask_paths.append(resolved)

            except OSError:
                continue

        issues = []
        records = []
        class_pixel_counts = Counter()
        unique_classes = set()
        matched_masks = 0
        total_valid_pixels = 0
        invalid_masks = 0

        if not mask_paths:
            self._issue(
                issues,
                "no_mask_files",
                "No supported segmentation mask files were found.",
            )

        image_root = None
        images_by_key = {}

        if image_dir is not None:
            image_root, images_by_key = self._image_index(image_dir)

        mask_keys = set()

        for mask_path in mask_paths:
            relative = mask_path.relative_to(masks_root)
            key = relative.with_suffix("").as_posix()
            mask_keys.add(key)

            record = {
                "file": relative.as_posix(),
                "is_valid": False,
                "width": None,
                "height": None,
                "mode": None,
                "unique_class_ids": [],
                "valid_pixel_count": 0,
                "ignored_pixel_count": 0,
            }

            try:
                with Image.open(mask_path) as image:
                    image.load()
                    width, height = image.size
                    mode = image.mode

                    record["width"] = int(width)
                    record["height"] = int(height)
                    record["mode"] = mode

                    if width <= 0 or height <= 0:
                        raise ValueError("Mask dimensions must be positive.")

                    if mode in self.INTEGER_MASK_MODES:
                        values = np.asarray(image)

                        if values.dtype.kind not in ("b", "i", "u"):
                            raise ValueError(
                                "Mask pixel data must use an integer data type."
                            )

                        label_array = values.astype(np.int64, copy=False)

                    elif mode in ("RGB", "RGBA"):
                        if mapping is None:
                            raise ValueError(
                                "RGB/RGBA masks require color_to_class_id mapping."
                            )

                        rgb = np.asarray(image.convert("RGB"))
                        flat = rgb.reshape(-1, 3)
                        unique_colors, inverse = np.unique(
                            flat,
                            axis=0,
                            return_inverse=True,
                        )

                        mapped_values = np.empty(
                            len(unique_colors),
                            dtype=np.int64,
                        )

                        unknown_colors = []

                        for index, color in enumerate(unique_colors):
                            key_color = tuple(int(x) for x in color)

                            if key_color not in mapping:
                                unknown_colors.append(key_color)
                            else:
                                mapped_values[index] = mapping[key_color]

                        if unknown_colors:
                            raise ValueError(
                                "Unmapped RGB mask colors: "
                                + repr(unknown_colors[:10])
                            )

                        label_array = mapped_values[inverse].reshape(
                            height,
                            width,
                        )

                    else:
                        raise ValueError(
                            f"Unsupported mask mode '{mode}'. "
                            "Use integer grayscale/palette masks or RGB/RGBA "
                            "with an explicit color mapping."
                        )
                record["is_valid"] = True

                image_matches = images_by_key.get(key, [])

                if image_root is not None:
                    if len(image_matches) == 1:
                        matched_masks += 1

                        try:
                            with Image.open(image_matches[0]) as source_image:
                                source_size = source_image.size

                            if source_size != (width, height):
                                self._issue(
                                    issues,
                                    "mask_image_dimension_mismatch",
                                    (
                                        f"Mask dimensions {(width, height)} "
                                        f"do not match image dimensions {source_size}."
                                    ),
                                    file=relative,
                                )
                                record["is_valid"] = False
                                invalid_masks += 1
                                records.append(record)
                                continue

                        except Exception as exc:
                            self._issue(
                                issues,
                                "image_inspection_error",
                                f"Cannot inspect paired image: {exc}",
                                file=relative,
                            )
                            invalid_masks += 1
                            records.append(record)
                            continue

                    elif len(image_matches) == 0:
                        self._issue(
                            issues,
                            "mask_without_image",
                            "No matching source image was found for this mask.",
                            severity="warning",
                            file=relative,
                        )

                    else:
                        self._issue(
                            issues,
                            "ambiguous_image_match",
                            "Multiple source images match this mask path.",
                            severity="warning",
                            file=relative,
                        )

                values, counts = np.unique(
                    label_array,
                    return_counts=True,
                )

                local_valid_pixels = 0
                local_ignored_pixels = 0
                local_classes = []

                for value, count in zip(values.tolist(), counts.tolist()):
                    value = int(value)
                    count = int(count)

                    if ignore_index is not None and value == int(ignore_index):
                        local_ignored_pixels += count
                        continue

                    if allowed_ids is not None and value not in allowed_ids:
                        self._issue(
                            issues,
                            "unknown_mask_class_id",
                            f"Mask contains class ID {value} outside class_ids.",
                            file=relative,
                        )
                        record["is_valid"] = False
                        continue

                    if value < 0:
                        self._issue(
                            issues,
                            "negative_mask_class_id",
                            f"Mask contains unexpected negative class ID {value}.",
                            file=relative,
                        )
                        record["is_valid"] = False
                        continue

                    class_pixel_counts[value] += count
                    unique_classes.add(value)
                    local_classes.append(value)
                    local_valid_pixels += count

                record["unique_class_ids"] = sorted(set(local_classes))
                record["valid_pixel_count"] = local_valid_pixels
                record["ignored_pixel_count"] = local_ignored_pixels
                total_valid_pixels += local_valid_pixels

                if record["is_valid"] is False:
                    pass
                else:
                    record["is_valid"] = True

                if local_valid_pixels == 0:
                    self._issue(
                        issues,
                        "mask_has_no_valid_pixels",
                        "Mask contains no evaluable pixels after ignore_index filtering.",
                        file=relative,
                    )
                    record["is_valid"] = False

                if not record["is_valid"]:
                    invalid_masks += 1

            except Exception as exc:
                record["is_valid"] = False
                self._issue(
                    issues,
                    "invalid_mask",
                    f"Cannot validate mask: {type(exc).__name__}: {exc}",
                    file=relative,
                )
                invalid_masks += 1

            records.append(record)

        images_without_masks = []

        if image_root is not None:
            for key, paths in images_by_key.items():
                if key not in mask_keys:
                    for path in paths:
                        relative = path.relative_to(image_root).as_posix()
                        images_without_masks.append(relative)
                        self._issue(
                            issues,
                            "image_without_mask",
                            "Source image has no corresponding segmentation mask.",
                            severity="warning",
                            file=relative,
                        )

        if mask_paths and not unique_classes and invalid_masks == 0:
            self._issue(
                issues,
                "no_mask_classes",
                "No segmentation class IDs were found in the masks.",
            )

        summary = {
            "mask_files": len(mask_paths),
            "valid_masks": len(mask_paths) - invalid_masks,
            "invalid_masks": invalid_masks,
            "matched_masks": matched_masks if image_root is not None else None,
            "images_without_masks": len(images_without_masks),
            "class_ids": sorted(unique_classes),
            "class_pixel_counts": {
                str(key): value
                for key, value in sorted(class_pixel_counts.items())
            },
            "valid_pixel_count": total_valid_pixels,
            "ignore_index": (
                int(ignore_index) if ignore_index is not None else None
            ),
            "color_mapping_used": mapping is not None,
        }

        return self._result(
            "semantic_mask",
            issues,
            summary,
            records,
        )
