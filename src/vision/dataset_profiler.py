"""Read-only image dataset inventory and profiling."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from src.vision.image_inspector import ImageInspector


class VisionDatasetProfiler:
    """
    Profile image files and directory structure without modifying the dataset.

    Folder names are reported as candidate labels only. They are not
    considered verified ground-truth annotations.
    """

    SPLIT_NAMES = frozenset({
        "train", "training",
        "val", "valid", "validation",
        "test", "testing",
    })

    ANNOTATION_CANDIDATE_EXTENSIONS = frozenset({
        ".txt", ".xml", ".json", ".yaml", ".yml",
    })

    def __init__(
        self,
        inspector=None,
        min_dimension=32,
        max_aspect_ratio=10.0,
    ):
        if min_dimension < 1:
            raise ValueError("min_dimension must be at least 1.")

        if max_aspect_ratio <= 1:
            raise ValueError("max_aspect_ratio must be greater than 1.")

        self.inspector = inspector or ImageInspector()
        self.min_dimension = int(min_dimension)
        self.max_aspect_ratio = float(max_aspect_ratio)

    @staticmethod
    def _infer_folder_candidates(relative_path):
        parts = Path(relative_path).parts

        if not parts:
            return None, None

        first = parts[0]
        if first.casefold() in VisionDatasetProfiler.SPLIT_NAMES:
            split_candidate = first
            class_candidate = parts[1] if len(parts) >= 3 else None
            return split_candidate, class_candidate

        class_candidate = first if len(parts) >= 2 else None
        return None, class_candidate

    def _quality_flags(self, image_record):
        flags = []

        width = image_record["width"]
        height = image_record["height"]
        ratio = image_record["aspect_ratio"]

        if width is None or height is None:
            return flags

        if min(width, height) < self.min_dimension:
            flags.append("very_small")

        if ratio is not None:
            if (
                ratio > self.max_aspect_ratio
                or ratio < 1.0 / self.max_aspect_ratio
            ):
                flags.append("extreme_aspect_ratio")

        return flags

    @staticmethod
    def _dimension_summary(records, field):
        values = [
            record[field]
            for record in records
            if record["is_valid"] and record[field] is not None
        ]

        if not values:
            return {
                "min": None,
                "max": None,
                "mean": None,
            }

        return {
            "min": int(min(values)),
            "max": int(max(values)),
            "mean": round(fmean(values), 2),
        }

    @staticmethod
    def _duplicate_groups(records):
        by_hash = defaultdict(list)

        for record in records:
            digest = record.get("sha256")
            if digest:
                by_hash[digest].append(record["relative_path"])

        groups = []

        for digest, paths in sorted(by_hash.items()):
            if len(paths) > 1:
                groups.append({
                    "sha256": digest,
                    "count": len(paths),
                    "paths": sorted(paths),
                })

        return groups

    def profile(
        self,
        dataset_dir,
        recursive=True,
        compute_hashes=False,
    ):
        """
        Inventory a dataset directory.

        Exact duplicate detection is optional because hashing all image
        files can add significant I/O for large datasets.
        """
        root = Path(dataset_dir).expanduser()

        if not root.exists():
            raise FileNotFoundError(f"Dataset directory not found: {root}")

        if not root.is_dir():
            raise NotADirectoryError(
                f"Dataset path is not a directory: {root}"
            )

        root = root.resolve()

        iterator = root.rglob("*") if recursive else root.iterdir()
        files = []
        skipped_external_links = []

        for path in iterator:
            try:
                if not path.is_file():
                    continue

                resolved = path.resolve()

                # Do not inspect files reached through links outside root.
                try:
                    resolved.relative_to(root)
                except ValueError:
                    skipped_external_links.append(str(path))
                    continue

                files.append(path)

            except OSError:
                continue

        files.sort(
            key=lambda item: item.relative_to(root).as_posix().casefold()
        )

        image_paths = [
            path for path in files
            if self.inspector.supports(path)
        ]

        non_image_paths = [
            path for path in files
            if not self.inspector.supports(path)
        ]

        image_records = []
        class_counts = Counter()
        split_counts = Counter()
        quality_counts = Counter()

        for path in image_paths:
            record = self.inspector.inspect(
                path,
                root=root,
                compute_hash=compute_hashes,
            )

            split_candidate, class_candidate = (
                self._infer_folder_candidates(record["relative_path"])
            )

            record["split_candidate"] = split_candidate
            record["class_label_candidate"] = class_candidate
            record["quality_flags"] = self._quality_flags(record)

            if split_candidate:
                split_counts[split_candidate] += 1

            if class_candidate:
                class_counts[class_candidate] += 1

            quality_counts.update(record["quality_flags"])
            image_records.append(record)

        valid_records = [
            record for record in image_records
            if record["is_valid"]
        ]

        invalid_records = [
            record for record in image_records
            if not record["is_valid"]
        ]

        format_counts = Counter(
            record["format"] for record in valid_records
            if record["format"]
        )

        mode_counts = Counter(
            record["mode"] for record in valid_records
            if record["mode"]
        )

        channel_counts = Counter(
            str(record["channels"]) for record in valid_records
            if record["channels"] is not None
        )

        extension_counts = Counter(
            path.suffix.lower() or "[no_extension]"
            for path in non_image_paths
        )

        annotation_candidates = [
            path.relative_to(root).as_posix()
            for path in non_image_paths
            if path.suffix.lower() in self.ANNOTATION_CANDIDATE_EXTENSIONS
        ]

        duplicate_groups = (
            self._duplicate_groups(image_records)
            if compute_hashes
            else []
        )

        warnings = []

        if not image_paths:
            warnings.append("No supported image files were found.")

        if invalid_records:
            warnings.append(
                f"{len(invalid_records)} image file(s) could not be decoded."
            )

        if annotation_candidates:
            warnings.append(
                "Annotation candidate files were found but not parsed."
            )

        if not compute_hashes:
            warnings.append(
                "Exact duplicate detection was skipped. "
                "Set compute_hashes=True to calculate SHA-256."
            )

        if skipped_external_links:
            warnings.append(
                f"{len(skipped_external_links)} file(s) outside the "
                "dataset root were skipped."
            )

        summary = {
            "total_files": len(files),
            "image_files": len(image_paths),
            "valid_images": len(valid_records),
            "corrupt_images": len(invalid_records),
            "non_image_files": len(non_image_paths),
            "formats": dict(sorted(format_counts.items())),
            "modes": dict(sorted(mode_counts.items())),
            "channels": dict(sorted(channel_counts.items())),
            "width": self._dimension_summary(valid_records, "width"),
            "height": self._dimension_summary(valid_records, "height"),
            "class_directory_candidates": dict(
                sorted(class_counts.items())
            ),
            "split_directory_candidates": dict(
                sorted(split_counts.items())
            ),
            "quality_flag_counts": dict(
                sorted(quality_counts.items())
            ),
            "exact_duplicate_groups": duplicate_groups,
            "annotation_candidate_count": len(annotation_candidates),
            "non_image_extensions": dict(
                sorted(extension_counts.items())
            ),
        }

        return {
            "schema_version": "1.0",
            "dataset_root": str(root),
            "recursive": bool(recursive),
            "hashes_computed": bool(compute_hashes),
            "summary": summary,
            "images": image_records,
            "corrupt_images": [
                record["relative_path"] for record in invalid_records
            ],
            "non_image_files": [
                path.relative_to(root).as_posix()
                for path in non_image_paths
            ],
            "annotation_candidates": annotation_candidates,
            "warnings": warnings,
        }
