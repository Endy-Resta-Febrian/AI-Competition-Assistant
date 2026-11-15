import json
import os
import re
import tempfile
from pathlib import Path
from datetime import datetime, timezone


class ReportWriter:
    """Serialize and safely persist technical evaluation reports."""

    def __init__(self, output_dir="reports/technical_evaluation"):
        self.output_dir = Path(output_dir)

    @staticmethod
    def _normalize(value):
        if hasattr(value, "to_dict") and callable(value.to_dict):
            return ReportWriter._normalize(value.to_dict())

        if isinstance(value, dict):
            return {
                str(key): ReportWriter._normalize(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [ReportWriter._normalize(item) for item in value]

        if isinstance(value, set):
            return [
                ReportWriter._normalize(item)
                for item in sorted(value, key=str)
            ]

        if isinstance(value, Path):
            return str(value)

        if isinstance(value, datetime):
            return value.isoformat()

        if hasattr(value, "item") and callable(value.item):
            try:
                return ReportWriter._normalize(value.item())
            except (ValueError, TypeError):
                pass

        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        raise TypeError(
            f"Unsupported report value type: {type(value).__name__}"
        )

    def to_dict(self, result):
        if not hasattr(result, "competition_name"):
            raise TypeError("Expected a TechnicalEvaluationResult.")

        checks = self._normalize(result.checks)
        issues = self._normalize(result.issues)

        return {
            "competition_name": result.competition_name,
            "overall_status": result.overall_status,
            "generated_at": result.generated_at,
            "summary": self._normalize(result.summary()),
            "checks": checks,
            "issues": issues,
        }

    def to_json(self, result):
        report = self.to_dict(result)

        return json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    @staticmethod
    def _slugify(value):
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value))
        slug = slug.strip("_-").lower()

        return slug or "competition"

    def write(self, result, filename=None):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if filename is None:
            slug = self._slugify(result.competition_name)

            timestamp = str(result.generated_at)
            timestamp = re.sub(r"[^0-9TZ-]", "-", timestamp)

            filename = f"{slug}_{timestamp}.json"

        filename = Path(filename)

        if filename.name != str(filename) or filename.suffix.lower() != ".json":
            raise ValueError(
                "Filename must be a simple .json filename without directories."
            )

        destination = self.output_dir / filename
        payload = self.to_json(result)

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.output_dir,
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
                temp_file.write(payload)
                temp_file.flush()
                os.fsync(temp_file.fileno())

            os.replace(temp_path, destination)

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

        return destination
