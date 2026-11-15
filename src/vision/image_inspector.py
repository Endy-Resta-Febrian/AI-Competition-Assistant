"""Read-only image inspection using Pillow."""

from hashlib import sha256
from pathlib import Path

from PIL import Image


class ImageInspector:
    """Inspect image metadata and verify that image files can be decoded."""

    SUPPORTED_EXTENSIONS = frozenset({
        ".jpg", ".jpeg", ".png", ".bmp",
        ".gif", ".tif", ".tiff", ".webp",
    })

    @classmethod
    def supports(cls, image_path):
        """Return whether the path has a supported image extension."""
        return Path(image_path).suffix.lower() in cls.SUPPORTED_EXTENSIONS

    @staticmethod
    def _relative_path(path, root):
        if root is None:
            return None

        try:
            return path.resolve().relative_to(
                Path(root).expanduser().resolve()
            ).as_posix()
        except (ValueError, OSError):
            return None

    @staticmethod
    def _calculate_sha256(path):
        digest = sha256()

        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    def inspect(self, image_path, root=None, compute_hash=False):
        """
        Inspect one image without changing its contents.

        Invalid or unreadable image files are returned with is_valid=False.
        They do not interrupt inspection of other files.
        """
        path = Path(image_path).expanduser()

        result = {
            "path": str(path),
            "relative_path": self._relative_path(path, root),
            "is_valid": False,
            "format": None,
            "width": None,
            "height": None,
            "mode": None,
            "channels": None,
            "has_alpha": None,
            "is_animated": None,
            "frame_count": None,
            "aspect_ratio": None,
            "file_size_bytes": None,
            "sha256": None,
            "hash_error": None,
            "error": None,
        }

        try:
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")

            if not path.is_file():
                raise ValueError(f"Path is not a regular file: {path}")

            result["file_size_bytes"] = path.stat().st_size

            if not self.supports(path):
                raise ValueError(
                    f"Unsupported image extension: {path.suffix.lower()}"
                )

            # First pass: read metadata and ask Pillow to verify the file.
            with Image.open(path) as image:
                width, height = image.size
                bands = image.getbands()
                frame_count = int(getattr(image, "n_frames", 1))

                result.update({
                    "format": image.format,
                    "width": int(width),
                    "height": int(height),
                    "mode": image.mode,
                    "channels": len(bands),
                    "has_alpha": (
                        "A" in bands or "transparency" in image.info
                    ),
                    "is_animated": frame_count > 1,
                    "frame_count": frame_count,
                    "aspect_ratio": (
                        round(width / height, 6) if height else None
                    ),
                })

                image.verify()

            # Second pass: force pixel decoding, not just header parsing.
            with Image.open(path) as image:
                image.load()

            result["is_valid"] = True

        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"

        if compute_hash and result["is_valid"]:
            try:
                result["sha256"] = self._calculate_sha256(path)
            except OSError as exc:
                result["hash_error"] = f"{type(exc).__name__}: {exc}"

        return result
