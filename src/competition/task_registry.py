from src.competition.workflow_contracts import (
    CompetitionTaskAdapter,
)
from src.competition.adapters.regression import RegressionTaskAdapter
from src.competition.adapters.classification import (
    ClassificationTaskAdapter,
)


class TaskRegistry:
    """Registry mapping competition task types to task adapters."""

    def __init__(self, adapters=None, include_defaults=True):
        self._adapters = {}

        if include_defaults:
            self.register(RegressionTaskAdapter())
            self.register(ClassificationTaskAdapter())

        if adapters is not None:
            if isinstance(adapters, (str, bytes)):
                raise TypeError("adapters must be an iterable of adapters.")

            for adapter in adapters:
                self.register(adapter)

    @staticmethod
    def _normalize(task_type):
        if not isinstance(task_type, str) or not task_type.strip():
            raise ValueError("task_type must be a non-empty string.")

        return task_type.strip().lower().replace("-", "_").replace(" ", "_")

    def register(self, adapter, overwrite=False):
        if not isinstance(adapter, CompetitionTaskAdapter):
            raise TypeError(
                "adapter must implement CompetitionTaskAdapter."
            )

        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean.")

        task_type = self._normalize(adapter.task_type)

        if task_type in self._adapters and not overwrite:
            raise ValueError(
                f"Task adapter already registered: '{task_type}'."
            )

        self._adapters[task_type] = adapter
        return adapter

    def resolve(self, task_type):
        normalized = self._normalize(task_type)

        if normalized not in self._adapters:
            supported = ", ".join(self.list_tasks()) or "none"

            raise ValueError(
                f"Unsupported competition task '{task_type}'. "
                f"Registered tasks: {supported}."
            )

        return self._adapters[normalized]

    def list_tasks(self):
        return sorted(self._adapters)

    def supports(self, task_type):
        normalized = self._normalize(task_type)
        return normalized in self._adapters
