from dataclasses import dataclass
from typing import Any


@dataclass
class AdapterSelectionResult:
    """Common model-selection result produced by task adapters."""

    selected_model_name: str
    selected_model_metrics: dict
    ranking_table: Any
    selection_metric: str
    task_type: str
    training_result: Any
    comparison_result: Any
    audit_fraction: float | None = None
