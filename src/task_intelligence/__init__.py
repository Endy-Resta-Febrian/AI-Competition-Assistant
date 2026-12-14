"""Multi-table task intelligence (Phase 19).

Code maps the tables (keys, relations, join plan) and builds one row per id;
the local model (Qwen 7B) only interprets the competition text, one small
validated JSON question at a time.
"""

from src.task_intelligence.schema import DataMap, build_data_map, data_map_from_dict, join_plan
from src.task_intelligence.context import ContextDoc, extract_facts, read_context, read_contexts
from src.task_intelligence.interpret import interpret_task, parse_json_object
from src.task_intelligence.builder import build_features
from src.task_intelligence.pipeline import understand_task

__all__ = ["DataMap", "build_data_map", "data_map_from_dict", "join_plan", "ContextDoc", "extract_facts",
           "read_context", "read_contexts", "interpret_task", "parse_json_object", "build_features",
           "understand_task"]
