"""Read-only validators for object-detection annotations."""

import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict


class AnnotationValidator:
    """
    Validate YOLO detection labels, COCO detection JSON, and Pascal VOC XML.

    This module validates annotation structure and bounding-box geometry.
    It does not validate segmentation polygons, masks, or model predictions.
    """

    IMAGE_EXTENSIONS = frozenset({
        ".jpg", ".jpeg", ".png", ".bmp",
        ".gif", ".tif", ".tiff", ".webp",
    })

    def __init__(self, voc_coordinate_origin=1):
        if (
            isinstance(voc_coordinate_origin, bool)
            or voc_coordinate_origin not in (0, 1)
        ):
            raise ValueError("voc_coordinate_origin must be 0 or 1.")

        self.voc_coordinate_origin = voc_coordinate_origin

    @staticmethod
    def _add_issue(issues, code, message, severity="error",
                   file=None, line=None):
        issues.append({
            "code": code,
            "severity": severity,
            "file": str(file) if file is not None else None,
            "line": line,
            "message": message,
        })

    @staticmethod
    def _result(annotation_format, issues, summary):
        return {
            "format": annotation_format,
            "is_valid": not any(
                issue["severity"] == "error" for issue in issues
            ),
            "summary": summary,
            "issues": issues,
            "error_count": sum(
                issue["severity"] == "error" for issue in issues
            ),
            "warning_count": sum(
                issue["severity"] == "warning" for issue in issues
            ),
        }

    @staticmethod
    def _valid_class_names(class_names):
        if class_names is None:
            return None

        if not isinstance(class_names, (list, tuple)):
            raise TypeError("class_names must be a list or tuple.")

        if any(
            not isinstance(name, str) or not name.strip()
            for name in class_names
        ):
            raise ValueError("class_names must contain non-empty strings.")

        return list(class_names)

    @staticmethod
    def _is_integer(value):
        return isinstance(value, int) and not isinstance(value, bool)

    @staticmethod
    def _is_finite_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    @staticmethod
    def _image_index(image_dir):
        """Index supported images by relative path without extension."""
        from pathlib import Path

        root = Path(image_dir).expanduser()

        if not root.exists():
            raise FileNotFoundError(f"Image directory not found: {root}")

        if not root.is_dir():
            raise NotADirectoryError(
                f"Image path is not a directory: {root}"
            )

        index = defaultdict(list)

        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in (
                AnnotationValidator.IMAGE_EXTENSIONS
            ):
                key = path.relative_to(root).with_suffix("").as_posix()
                index[key].append(path)

        return root, index

    def validate_yolo(
        self,
        label_dir,
        image_dir=None,
        class_names=None,
    ):
        """
        Validate YOLO detection TXT labels.

        Each non-empty line must contain:
            class_id x_center y_center width height

        Coordinates are normalized to [0, 1].
        Empty label files are accepted as valid background images.
        When image_dir is given, matching uses relative paths without
        extensions; both roots should have corresponding subfolder layouts.
        """
        from pathlib import Path

        labels_root = Path(label_dir).expanduser()

        if not labels_root.exists():
            raise FileNotFoundError(
                f"YOLO label directory not found: {labels_root}"
            )

        if not labels_root.is_dir():
            raise NotADirectoryError(
                f"YOLO label path is not a directory: {labels_root}"
            )

        names = self._valid_class_names(class_names)
        issues = []

        label_files = sorted(labels_root.rglob("*.txt"))

        if not label_files:
            self._add_issue(
                issues,
                "no_label_files",
                "No .txt label files were found.",
            )

        image_root = None
        images_by_key = {}

        if image_dir is not None:
            image_root, images_by_key = self._image_index(image_dir)

        valid_objects = 0
        checked_rows = 0
        class_counts = Counter()
        matched_label_files = 0

        label_keys = set()

        for label_path in label_files:
            relative = label_path.relative_to(labels_root)
            key = relative.with_suffix("").as_posix()
            label_keys.add(key)

            matching_images = images_by_key.get(key, [])

            if image_root is not None:
                if not matching_images:
                    self._add_issue(
                        issues,
                        "label_without_image",
                        "No matching image was found for this label file.",
                        severity="warning",
                        file=relative,
                    )
                elif len(matching_images) > 1:
                    self._add_issue(
                        issues,
                        "ambiguous_image_match",
                        "Multiple images match this label path.",
                        severity="warning",
                        file=relative,
                    )
                else:
                    matched_label_files += 1

            try:
                content = label_path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError) as exc:
                self._add_issue(
                    issues,
                    "label_read_error",
                    f"Cannot read label file: {exc}",
                    file=relative,
                )
                continue

            for line_number, line in enumerate(content.splitlines(), 1):
                tokens = line.split()

                if not tokens:
                    continue

                checked_rows += 1

                if len(tokens) != 5:
                    self._add_issue(
                        issues,
                        "invalid_field_count",
                        "Detection row must contain exactly 5 fields.",
                        file=relative,
                        line=line_number,
                    )
                    continue

                try:
                    class_id = int(tokens[0])
                except ValueError:
                    self._add_issue(
                        issues,
                        "invalid_class_id",
                        "class_id must be a non-negative integer.",
                        file=relative,
                        line=line_number,
                    )
                    continue

                if class_id < 0:
                    self._add_issue(
                        issues,
                        "negative_class_id",
                        "class_id cannot be negative.",
                        file=relative,
                        line=line_number,
                    )
                    continue

                try:
                    coordinates = [float(token) for token in tokens[1:]]
                except ValueError:
                    self._add_issue(
                        issues,
                        "invalid_coordinate",
                        "Bounding-box coordinates must be numeric.",
                        file=relative,
                        line=line_number,
                    )
                    continue

                if not all(math.isfinite(value) for value in coordinates):
                    self._add_issue(
                        issues,
                        "non_finite_coordinate",
                        "Bounding-box coordinates must be finite.",
                        file=relative,
                        line=line_number,
                    )
                    continue

                center_x, center_y, width, height = coordinates

                if names is not None and class_id >= len(names):
                    self._add_issue(
                        issues,
                        "unknown_class_id",
                        f"class_id {class_id} is outside the class_names range.",
                        file=relative,
                        line=line_number,
                    )
                    continue

                if width <= 0 or height <= 0:
                    self._add_issue(
                        issues,
                        "non_positive_box_size",
                        "Bounding-box width and height must be positive.",
                        file=relative,
                        line=line_number,
                    )
                    continue

                if not (0 <= center_x <= 1 and 0 <= center_y <= 1):
                    self._add_issue(
                        issues,
                        "center_out_of_bounds",
                        "Normalized bounding-box center must be within [0, 1].",
                        file=relative,
                        line=line_number,
                    )
                    continue

                x_min = center_x - width / 2
                y_min = center_y - height / 2
                x_max = center_x + width / 2
                y_max = center_y + height / 2

                tolerance = 1e-9

                if (
                    x_min < -tolerance
                    or y_min < -tolerance
                    or x_max > 1 + tolerance
                    or y_max > 1 + tolerance
                ):
                    self._add_issue(
                        issues,
                        "box_out_of_bounds",
                        "Bounding box extends outside the normalized image.",
                        file=relative,
                        line=line_number,
                    )
                    continue

                valid_objects += 1
                class_counts[class_id] += 1

        images_without_labels = []

        if image_root is not None:
            for key, paths in images_by_key.items():
                if key not in label_keys:
                    for path in paths:
                        images_without_labels.append(
                            path.relative_to(image_root).as_posix()
                        )

            for relative in sorted(images_without_labels):
                self._add_issue(
                    issues,
                    "image_without_label",
                    "Image has no corresponding label file. "
                    "Create an empty label file for an intentional background image.",
                    severity="warning",
                    file=relative,
                )

        summary = {
            "label_files": len(label_files),
            "image_files": (
                sum(len(paths) for paths in images_by_key.values())
                if image_root is not None else None
            ),
            "matched_label_files": (
                matched_label_files if image_root is not None else None
            ),
            "images_without_labels": len(images_without_labels),
            "rows_checked": checked_rows,
            "valid_objects": valid_objects,
            "objects_by_class_id": {
                str(key): value
                for key, value in sorted(class_counts.items())
            },
            "class_names_provided": names is not None,
        }

        return self._result("yolo_detection", issues, summary)

    def validate_coco(self, annotation_file):
        """
        Validate COCO detection JSON structure and bounding-box geometry.

        COCO bounding boxes use [x, y, width, height] in pixel coordinates.
        Segmentation polygon contents are not validated by this method.
        """
        from pathlib import Path

        path = Path(annotation_file).expanduser()

        if not path.exists():
            raise FileNotFoundError(f"COCO annotation file not found: {path}")

        if not path.is_file():
            raise ValueError("COCO annotation path must be a file.")

        issues = []

        try:
            with path.open("r", encoding="utf-8-sig") as stream:
                data = json.load(stream)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            self._add_issue(
                issues,
                "invalid_json",
                f"Cannot parse COCO JSON: {exc}",
                file=path,
            )
            return self._result(
                "coco_detection",
                issues,
                {
                    "images": 0,
                    "categories": 0,
                    "annotations": 0,
                    "valid_annotations": 0,
                },
            )

        if not isinstance(data, dict):
            self._add_issue(
                issues,
                "invalid_root",
                "COCO JSON root must be an object.",
                file=path,
            )
            data = {}

        def get_array(key):
            value = data.get(key)

            if not isinstance(value, list):
                self._add_issue(
                    issues,
                    "invalid_collection",
                    f"COCO field '{key}' must be an array.",
                    file=path,
                )
                return []

            return value

        images = get_array("images")
        categories = get_array("categories")
        annotations = get_array("annotations")

        image_map = {}
        category_ids = set()
        annotation_ids = set()

        for index, image in enumerate(images):
            if not isinstance(image, dict):
                self._add_issue(
                    issues,
                    "invalid_image_record",
                    "Image record must be an object.",
                    file=path,
                    line=index + 1,
                )
                continue

            image_id = image.get("id")

            if not self._is_integer(image_id) or image_id < 0:
                self._add_issue(
                    issues,
                    "invalid_image_id",
                    "Image id must be a non-negative integer.",
                    file=path,
                    line=index + 1,
                )
                continue

            if image_id in image_map:
                self._add_issue(
                    issues,
                    "duplicate_image_id",
                    f"Duplicate image id: {image_id}.",
                    file=path,
                    line=index + 1,
                )
                continue

            width = image.get("width")
            height = image.get("height")
            filename = image.get("file_name")

            if (
                not self._is_integer(width)
                or not self._is_integer(height)
                or width <= 0
                or height <= 0
            ):
                self._add_issue(
                    issues,
                    "invalid_image_dimensions",
                    f"Image {image_id} must have positive integer dimensions.",
                    file=path,
                    line=index + 1,
                )
                continue

            if not isinstance(filename, str) or not filename.strip():
                self._add_issue(
                    issues,
                    "invalid_image_filename",
                    f"Image {image_id} has no valid file_name.",
                    file=path,
                    line=index + 1,
                )
                continue

            image_map[image_id] = (width, height)

        for index, category in enumerate(categories):
            if not isinstance(category, dict):
                self._add_issue(
                    issues,
                    "invalid_category_record",
                    "Category record must be an object.",
                    file=path,
                    line=index + 1,
                )
                continue

            category_id = category.get("id")
            name = category.get("name")

            if not self._is_integer(category_id) or category_id < 0:
                self._add_issue(
                    issues,
                    "invalid_category_id",
                    "Category id must be a non-negative integer.",
                    file=path,
                    line=index + 1,
                )
                continue

            if category_id in category_ids:
                self._add_issue(
                    issues,
                    "duplicate_category_id",
                    f"Duplicate category id: {category_id}.",
                    file=path,
                    line=index + 1,
                )
                continue

            if not isinstance(name, str) or not name.strip():
                self._add_issue(
                    issues,
                    "invalid_category_name",
                    f"Category {category_id} must have a non-empty name.",
                    file=path,
                    line=index + 1,
                )
                continue

            category_ids.add(category_id)

        valid_annotations = 0

        for index, annotation in enumerate(annotations):
            row = index + 1

            if not isinstance(annotation, dict):
                self._add_issue(
                    issues,
                    "invalid_annotation_record",
                    "Annotation record must be an object.",
                    file=path,
                    line=row,
                )
                continue

            annotation_id = annotation.get("id")
            image_id = annotation.get("image_id")
            category_id = annotation.get("category_id")
            bbox = annotation.get("bbox")

            valid = True

            if not self._is_integer(annotation_id) or annotation_id < 0:
                self._add_issue(
                    issues,
                    "invalid_annotation_id",
                    "Annotation id must be a non-negative integer.",
                    file=path,
                    line=row,
                )
                valid = False
            elif annotation_id in annotation_ids:
                self._add_issue(
                    issues,
                    "duplicate_annotation_id",
                    f"Duplicate annotation id: {annotation_id}.",
                    file=path,
                    line=row,
                )
                valid = False
            else:
                annotation_ids.add(annotation_id)

            if not self._is_integer(image_id) or image_id not in image_map:
                self._add_issue(
                    issues,
                    "unknown_image_reference",
                    f"Annotation references unknown image id: {image_id}.",
                    file=path,
                    line=row,
                )
                valid = False

            if (
                not self._is_integer(category_id)
                or category_id not in category_ids
            ):
                self._add_issue(
                    issues,
                    "unknown_category_reference",
                    f"Annotation references unknown category id: {category_id}.",
                    file=path,
                    line=row,
                )
                valid = False

            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or not all(self._is_finite_number(v) for v in bbox)
            ):
                self._add_issue(
                    issues,
                    "invalid_bbox",
                    "COCO bbox must contain four finite numeric values.",
                    file=path,
                    line=row,
                )
                valid = False
            else:
                x, y, width, height = bbox

                if width <= 0 or height <= 0:
                    self._add_issue(
                        issues,
                        "non_positive_box_size",
                        "COCO bbox width and height must be positive.",
                        file=path,
                        line=row,
                    )
                    valid = False
                elif x < 0 or y < 0:
                    self._add_issue(
                        issues,
                        "negative_box_origin",
                        "COCO bbox x and y cannot be negative.",
                        file=path,
                        line=row,
                    )
                    valid = False
                elif image_id in image_map:
                    image_width, image_height = image_map[image_id]

                    if (
                        x + width > image_width + 1e-6
                        or y + height > image_height + 1e-6
                    ):
                        self._add_issue(
                            issues,
                            "box_out_of_bounds",
                            "COCO bbox extends outside the image dimensions.",
                            file=path,
                            line=row,
                        )
                        valid = False

            if valid:
                valid_annotations += 1

        if not image_map:
            self._add_issue(
                issues,
                "no_valid_images",
                "No valid image records were found.",
                file=path,
            )

        if not category_ids:
            self._add_issue(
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
        }

        return self._result("coco_detection", issues, summary)

    def validate_voc(
        self,
        xml_dir,
        image_dir=None,
        class_names=None,
    ):
        """
        Validate Pascal VOC XML detection annotations.

        Bounding-box bounds follow the configured coordinate origin:
        1 for standard VOC-style coordinates, or 0 for zero-based exports.
        """
        from pathlib import Path

        xml_root = Path(xml_dir).expanduser()

        if not xml_root.exists():
            raise FileNotFoundError(
                f"VOC XML directory not found: {xml_root}"
            )

        if not xml_root.is_dir():
            raise NotADirectoryError(
                f"VOC XML path is not a directory: {xml_root}"
            )

        names = self._valid_class_names(class_names)
        issues = []
        xml_files = sorted(xml_root.rglob("*.xml"))

        if not xml_files:
            self._add_issue(
                issues,
                "no_xml_files",
                "No Pascal VOC XML files were found.",
            )

        image_root = None
        image_names = defaultdict(list)

        if image_dir is not None:
            image_root = Path(image_dir).expanduser()

            if not image_root.exists():
                raise FileNotFoundError(
                    f"Image directory not found: {image_root}"
                )

            if not image_root.is_dir():
                raise NotADirectoryError(
                    f"Image path is not a directory: {image_root}"
                )

            for image_path in image_root.rglob("*"):
                if (
                    image_path.is_file()
                    and image_path.suffix.lower() in self.IMAGE_EXTENSIONS
                ):
                    image_names[image_path.name.casefold()].append(
                        image_path
                    )

        valid_objects = 0
        valid_xml_files = 0
        class_counts = Counter()
        image_references_checked = 0

        for xml_path in xml_files:
            relative = xml_path.relative_to(xml_root)

            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
            except (ET.ParseError, OSError) as exc:
                self._add_issue(
                    issues,
                    "invalid_xml",
                    f"Cannot parse XML: {exc}",
                    file=relative,
                )
                continue

            if root.tag != "annotation":
                self._add_issue(
                    issues,
                    "invalid_xml_root",
                    "Pascal VOC XML root must be <annotation>.",
                    file=relative,
                )
                continue

            filename = root.findtext("filename")
            size = root.find("size")

            file_valid = True

            if not filename or not filename.strip():
                self._add_issue(
                    issues,
                    "missing_filename",
                    "XML annotation must contain a filename.",
                    file=relative,
                )
                file_valid = False

            width = None
            height = None

            if size is None:
                self._add_issue(
                    issues,
                    "missing_image_size",
                    "XML annotation must contain a size element.",
                    file=relative,
                )
                file_valid = False
            else:
                try:
                    width = int(size.findtext("width", ""))
                    height = int(size.findtext("height", ""))
                except ValueError:
                    width = height = None

                if (
                    width is None
                    or height is None
                    or width <= 0
                    or height <= 0
                ):
                    self._add_issue(
                        issues,
                        "invalid_image_size",
                        "VOC image width and height must be positive integers.",
                        file=relative,
                    )
                    file_valid = False

            matched_image = None

            if image_root is not None and filename:
                matches = image_names.get(
                    Path(filename).name.casefold(), []
                )
                image_references_checked += 1

                if not matches:
                    self._add_issue(
                        issues,
                        "missing_image_reference",
                        f"Image '{filename}' was not found.",
                        severity="warning",
                        file=relative,
                    )
                elif len(matches) > 1:
                    self._add_issue(
                        issues,
                        "ambiguous_image_reference",
                        f"Multiple images match '{filename}'.",
                        severity="warning",
                        file=relative,
                    )
                else:
                    matched_image = matches[0]

            if (
                matched_image is not None
                and width is not None
                and height is not None
            ):
                try:
                    from PIL import Image

                    with Image.open(matched_image) as image:
                        actual_size = image.size

                    if actual_size != (width, height):
                        self._add_issue(
                            issues,
                            "image_dimension_mismatch",
                            (
                                f"XML dimensions {(width, height)} do not "
                                f"match image dimensions {actual_size}."
                            ),
                            file=relative,
                        )
                        file_valid = False

                except Exception as exc:
                    self._add_issue(
                        issues,
                        "image_inspection_error",
                        f"Cannot inspect referenced image: {exc}",
                        file=relative,
                    )
                    file_valid = False

            object_count = 0

            for object_index, object_node in enumerate(
                root.findall("object"), 1
            ):
                object_valid = True
                class_name = object_node.findtext("name")

                if not class_name or not class_name.strip():
                    self._add_issue(
                        issues,
                        "missing_object_class",
                        f"Object {object_index} has no class name.",
                        file=relative,
                    )
                    object_valid = False
                elif names is not None and class_name not in names:
                    self._add_issue(
                        issues,
                        "unknown_object_class",
                        f"Unknown VOC class name: {class_name}.",
                        file=relative,
                    )
                    object_valid = False

                box = object_node.find("bndbox")

                if box is None:
                    self._add_issue(
                        issues,
                        "missing_bndbox",
                        f"Object {object_index} has no bndbox element.",
                        file=relative,
                    )
                    object_valid = False
                else:
                    values = {}

                    for field in ("xmin", "ymin", "xmax", "ymax"):
                        raw = box.findtext(field)

                        try:
                            number = float(raw)
                        except (TypeError, ValueError):
                            number = None

                        if (
                            number is None
                            or not math.isfinite(number)
                        ):
                            self._add_issue(
                                issues,
                                "invalid_bbox_coordinate",
                                (
                                    f"Object {object_index} has invalid "
                                    f"{field}."
                                ),
                                file=relative,
                            )
                            object_valid = False
                        else:
                            values[field] = number

                    if len(values) == 4:
                        xmin = values["xmin"]
                        ymin = values["ymin"]
                        xmax = values["xmax"]
                        ymax = values["ymax"]

                        if xmax <= xmin or ymax <= ymin:
                            self._add_issue(
                                issues,
                                "invalid_bbox_geometry",
                                (
                                    f"Object {object_index} must have "
                                    "xmax > xmin and ymax > ymin."
                                ),
                                file=relative,
                            )
                            object_valid = False
                        elif width is not None and height is not None:
                            origin = self.voc_coordinate_origin

                            if (
                                xmin < origin
                                or ymin < origin
                                or xmax > width
                                or ymax > height
                            ):
                                self._add_issue(
                                    issues,
                                    "bbox_out_of_bounds",
                                    (
                                        f"Object {object_index} bounding "
                                        "box is outside image dimensions."
                                    ),
                                    file=relative,
                                )
                                object_valid = False

                if object_valid:
                    object_count += 1
                    valid_objects += 1
                    class_counts[class_name] += 1

            if file_valid:
                valid_xml_files += 1

            if object_count != len(root.findall("object")):
                file_valid = False

        summary = {
            "xml_files": len(xml_files),
            "valid_xml_files": valid_xml_files,
            "valid_objects": valid_objects,
            "objects_by_class": dict(sorted(class_counts.items())),
            "image_references_checked": image_references_checked,
            "coordinate_origin": self.voc_coordinate_origin,
            "class_names_provided": names is not None,
        }

        return self._result("pascal_voc_detection", issues, summary)
