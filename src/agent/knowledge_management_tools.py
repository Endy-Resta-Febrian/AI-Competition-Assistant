"""Read-only Stage 16 knowledge management tools for the agent (Phase 16.6).

Registered by ``create_default_tool_registry(include_knowledge=True)``.
The tools read a knowledge graph folder and a vault inside the registry's
allowed roots only. They never write a graph or a vault, never sync, never
prepare or run Graphify, use no network, and never return the text you wrote
under ``## My notes`` (only counts). Writing (``build``, ``vault``,
``sync --apply``, ``report --output``, ``graphify-prepare``) stays a user
command (``/knowledge`` in the orchestrator or
``python -m src.knowledge_management``).
"""

from src.agent.tools import ToolDefinition, _resolve_allowed_path

KNOWLEDGE_TOOL_NAMES = ("knowledge_status", "knowledge_find", "knowledge_lineage", "knowledge_path",
                        "knowledge_vault_guard")
_MAX_LIST = 25


def register_knowledge_tools(registry):
    """Add the read-only knowledge management tools to ``registry``."""
    roots = registry.allowed_roots

    def _graph(graph_dir):
        from src.knowledge_management import graph as kg

        return kg.read_graph(_resolve_allowed_path(graph_dir, roots))

    def knowledge_status_tool(graph_dir, vault=None):
        from src.knowledge_management.pipeline import knowledge_status

        status = knowledge_status(_graph(graph_dir), _resolve_allowed_path(vault, roots) if vault else None)
        status["note"] = "Counts only (your note text is not shown). Read-only: nothing was written or synced."
        return status

    def knowledge_find_tool(graph_dir, kind=None, tag=None, text=None):
        from src.knowledge_management.query import find_nodes

        rows = find_nodes(_graph(graph_dir), kind, tag, text)
        return {"count": len(rows), "items": rows[:_MAX_LIST], "note": "Every given condition must match. Read-only."}

    def knowledge_lineage_tool(graph_dir, item, direction="both", depth=None):
        from src.knowledge_management.query import lineage

        rows = lineage(_graph(graph_dir), item, direction, depth)
        return {"item": item, "count": len(rows), "items": rows[:_MAX_LIST],
                "note": "up = what the item comes from, down = what it leads to. Read-only."}

    def knowledge_path_tool(graph_dir, start, goal):
        from src.knowledge_management.query import path_between

        chain = path_between(_graph(graph_dir), start, goal)
        return {"found": chain is not None, "steps": (chain or [])[:_MAX_LIST], "note": "Read-only."}

    def knowledge_vault_guard_tool(vault, graph_dir=None):
        from src.knowledge_management.guard import check_vault

        report = check_vault(_resolve_allowed_path(vault, roots), _graph(graph_dir) if graph_dir else None)
        return {"verdict": report["verdict"], "counts": report["counts"], "notes": report["notes"],
                "links": report["links"], "stale": report["stale"], "findings": report["findings"][:_MAX_LIST],
                "note": "Every note is read as text; secret values and note text are not shown. Read-only."}

    path = {"type": "string", "minLength": 1, "maxLength": 4096}
    word = {"type": "string", "minLength": 1, "maxLength": 200}
    kinds = {"type": "string", "enum": ["run", "prediction", "submission", "data", "manifest", "notebook"]}
    registry.register(ToolDefinition(
        name="knowledge_status",
        description=("One-stop status of a knowledge graph folder and, optionally, its Obsidian vault: counts, open "
                     "ends, best reported scores, notes with your text, conflicts, what a sync would do, guard "
                     "verdict. Reads paths inside the allowed roots only. Read-only."),
        parameters={"type": "object", "properties": {"graph_dir": path, "vault": path}, "required": ["graph_dir"],
                    "additionalProperties": False},
        handler=knowledge_status_tool, read_only=True))
    registry.register(ToolDefinition(
        name="knowledge_find",
        description="Find items of a knowledge graph by kind, tag or text in the id or title. Read-only.",
        parameters={"type": "object", "properties": {"graph_dir": path, "kind": kinds, "tag": word, "text": word},
                    "required": ["graph_dir"], "additionalProperties": False},
        handler=knowledge_find_tool, read_only=True))
    registry.register(ToolDefinition(
        name="knowledge_lineage",
        description=("What an item of a knowledge graph comes from (up), leads to (down) or both, with distance "
                     "and relation. Read-only."),
        parameters={"type": "object", "properties": {
            "graph_dir": path, "item": word, "direction": {"type": "string", "enum": ["up", "down", "both"]},
            "depth": {"type": "integer", "minimum": 1, "maximum": 50}},
            "required": ["graph_dir", "item"], "additionalProperties": False},
        handler=knowledge_lineage_tool, read_only=True))
    registry.register(ToolDefinition(
        name="knowledge_path",
        description="The shortest chain of links between two items of a knowledge graph. Read-only.",
        parameters={"type": "object", "properties": {"graph_dir": path, "start": word, "goal": word},
                    "required": ["graph_dir", "start", "goal"], "additionalProperties": False},
        handler=knowledge_path_tool, read_only=True))
    registry.register(ToolDefinition(
        name="knowledge_vault_guard",
        description=("Guard checks of an Obsidian vault without changing it: secrets, absolute paths, test labels, "
                     "broken links, orphans, edited tool regions, stale vault. Read-only."),
        parameters={"type": "object", "properties": {"vault": path, "graph_dir": path}, "required": ["vault"],
                    "additionalProperties": False},
        handler=knowledge_vault_guard_tool, read_only=True))
    return registry
