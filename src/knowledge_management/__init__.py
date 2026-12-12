"""Knowledge management (Stage 16): Obsidian vault and knowledge graph.

Phase 16.6: the one-stop status (``pipeline.py``), read-only agent tools
(``src/agent/knowledge_management_tools.py``) and the ``/knowledge`` command.

Phase 16.5: graph queries, the knowledge report and the Graphify input folder
(``query.py``); Graphify is never run.

Phase 16.4: the vault guard (``guard.py``): secrets, absolute paths, test labels,
broken links and orphans, read only.

Phase 16.3: your notes in the vault, read back and kept safe by ``sync`` (``notes.py``).

Phase 16.2: the Obsidian vault writer (``vault.py``).

Phase 16.1: the local knowledge graph (``graph.py``) built from the Stage 15
records, written as JSON and GraphML. Local only: no network, no AI model,
no third-party package; test labels are never used.
"""

from src.knowledge_management.graph import (
    GraphError,
    build_graph,
    check_graph,
    neighbours,
    read_graph,
    render_graphml,
    write_graph,
)

from src.knowledge_management.vault import VaultError, plan_vault, verify_vault, write_vault

from src.knowledge_management.notes import NotesError, apply_sync, plan_sync, read_vault_notes

from src.knowledge_management.guard import check_vault, write_guard_report

from src.knowledge_management.pipeline import knowledge_status, render_status

from src.knowledge_management.query import (
    QueryError,
    find_nodes,
    insights,
    lineage,
    path_between,
    prepare_graphify,
    render_report,
    write_report,
)

__all__ = ["knowledge_status", "render_status", "QueryError", "find_nodes", "insights", "lineage", "path_between", "prepare_graphify", "render_report",
           "write_report", "check_vault", "write_guard_report", "NotesError", "apply_sync", "plan_sync", "read_vault_notes", "VaultError", "plan_vault", "verify_vault", "write_vault", "GraphError", "build_graph", "check_graph", "neighbours", "read_graph", "render_graphml", "write_graph"]
