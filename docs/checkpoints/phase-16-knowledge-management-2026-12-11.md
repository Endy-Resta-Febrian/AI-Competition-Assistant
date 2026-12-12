# Phase 16 Checkpoint - Obsidian + Graphify Knowledge Management

Stage 16 status: IN PROGRESS (NOT READY). ROADMAP.md and README.md are
unchanged by the Phase 16.x installers. Stage 16 can only be marked READY
by a separate mark script after the last Stage 16 phase passes a full
regression on the project machine.

Scope decision: everything is local. The tool writes a knowledge graph and
an Obsidian vault from the Stage 15 records; it does not run Graphify or any
AI model (it only prepares an input folder for Graphify). No network, no
third-party package, no use of test labels.

Prerequisite: Stage 15 installed (Phase 15.6.1 or later). Stage 15 is READY.

## Phase 16.1 - Knowledge Graph

Status: DRAFT. Needs Stage 15 installed.

Delivered:

- new package `src/knowledge_management`: `graph.py` (build, check, write,
  read, GraphML) and the CLI (`build`, `check`, `show`)
- new `tests/test_knowledge_management_graph.py` (11 tests)
- new docs `docs/knowledge_management/README.md`
- no existing file is changed

Decisions:

- the graph is built only from a registry and ledger that verify
- a node carries the number of notes, never their text
- ids are stable and `graph_sha256` ignores time and order
- a secret or an absolute path in a field is dropped and reported

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 16.2 - Obsidian Vault Writer

Status: DRAFT. Needs Phase 16.1 installed.

Delivered:

- new `src/knowledge_management/vault.py`: `plan_vault`, `write_vault`,
  `verify_vault`
- changed `__init__.py` (exports) and `cli.py` (`vault`, `vault-verify`)
- new `tests/test_knowledge_management_vault.py` (12 tests)

Phase status of Stage 16: 16.1 and 16.2 DRAFT, 16.3 to 16.6 PLANNED.

Decisions:

- a vault is plain Markdown in a new folder; Obsidian is not needed to write it
- the tool's text sits in a marked block with a `## My notes` section below,
  so Phase 16.3 can update the block without touching your text
- every wikilink points at a note that exists, and every note is checked for
  secrets and absolute paths before it is written

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 16.3 - Human Notes and Safe Sync

Status: DRAFT. Needs Phase 16.2 installed.

Delivered:

- new `src/knowledge_management/notes.py`: `read_vault_notes`, `plan_sync`,
  `apply_sync`, `split_note`
- changed `__init__.py` (exports) and `cli.py` (`notes`, `sync`)
- new `tests/test_knowledge_management_notes.py` (20 tests)
- `vault.py` (Phase 16.2) is unchanged

Phase status of Stage 16: 16.1 to 16.3 DRAFT, 16.4 to 16.6 PLANNED.

Decisions:

- a note has a managed region (frontmatter, block, `## My notes` heading)
  and your region below it; sync replaces a managed region only when its
  SHA-256 matches what the tool wrote, and copies your region byte for byte
- edits to a managed region are conflicts, never overwritten; `--reset`
  replaces one only on request, with a copy outside the vault first
- nothing is deleted: items that leave the graph keep their notes (retired)
- the vault record stores hashes only, never your text; Phase 16.2 vault
  records are read as they are

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 16.4 - Vault Guard

Status: DRAFT. Needs Phase 16.3 installed.

Delivered:

- new `src/knowledge_management/guard.py`: `check_vault`,
  `write_guard_report`
- changed `__init__.py` (exports) and `cli.py` (`guard`)
- new `tests/test_knowledge_management_guard.py` (12 tests)
- `vault.py` and `notes.py` are unchanged

Phase status of Stage 16: 16.1 to 16.4 DRAFT, 16.5 and 16.6 PLANNED.

Decisions:

- the guard reads the whole vault, your text included, and writes nothing
  into it; the optional report goes to a new file outside the vault
- the secret, path and test-label patterns are shared with the Stage 15
  notebook guard (one place to fix them); a found value is never printed
- a broken link in the tool's region is a FAIL (the tool promised it), in
  your text a WARN; orphans and edited managed regions are warnings
- unknown is never permission: an unreadable vault or record is a FAIL

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 16.5 - Graph Queries, Report and Graphify Input

Status: DRAFT. Needs Phase 16.4 installed.

Delivered:

- new `src/knowledge_management/query.py`: `find_nodes`, `lineage`,
  `path_between`, `insights`, `render_report`, `write_report`,
  `plan_graphify`, `prepare_graphify`
- changed `__init__.py` (exports) and `cli.py` (`find`, `lineage`, `path`,
  `report`, `graphify-prepare`)
- new `tests/test_knowledge_management_query.py` (11 tests)
- `graph.py`, `vault.py`, `notes.py` and `guard.py` are unchanged

Phase status of Stage 16: 16.1 to 16.5 DRAFT, 16.6 PLANNED.

Decisions:

- queries run in memory on a verified graph; a graph that does not verify
  is refused
- Graphify is only prepared for, never run: no subprocess, no import, no
  network (a test checks the module source); the README says that
  documents can leave the machine when you run it
- your "My notes" text goes into the Graphify folder only with
  `--include-my-notes`, and every file passes the secret, path and
  test-label checks first

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 16.6 - One-Stop Status, Agent Tools and Orchestrator (Stage 16 close-out)

Status: DRAFT. Needs Phase 16.5 installed.

Delivered:

- new `src/knowledge_management/pipeline.py`: `knowledge_status`,
  `render_status`
- new `src/agent/knowledge_management_tools.py`: 5 read-only tools
- changed `__init__.py` (exports) and `cli.py` (`status`)
- patched `src/agent/tools.py` (`include_knowledge`, opt-in) and
  `src/orchestrator/app.py` (`/knowledge`, help line, tools enabled)
- new `tests/test_knowledge_management_pipeline.py` (5 tests) and
  `tests/test_knowledge_management_integration.py` (7 tests)

Phase status of Stage 16: 16.1 to 16.6 DRAFT. Stage 16 becomes READY only
through `mark_stage16_ready.ps1` with a passing full regression.

Decisions:

- the status and the agent tools only read; every write stays a user
  command, and none of them prepares or runs Graphify
- counts only: your note text and secret values never reach the status,
  the agent or the screen
- the agent and orchestrator files are changed by anchored patches (each
  anchor exactly once), as in Phase 15.6

Still required on the project machine: the installer's targeted tests,
the full regression, then `mark_stage16_ready.ps1`.

## Current Decision - Stage 16

Stage 16 - Obsidian + Graphify Knowledge Management is READY as of 2026-12-12.

Evidence: Phase 16.1-16.6 capabilities above, and the full regression run
on the project machine: 2442 tests, `OK (skipped=10)` (skipped:
10).

READY covers the scope listed above (the local knowledge graph from the
Stage 15 records as JSON and GraphML, the Obsidian vault with frontmatter,
tags and wikilinks, your "My notes" text read back and never overwritten by
sync, the read-only vault guard, graph queries and the knowledge report,
the Graphify input folder that is prepared but never run, the one-stop
status, read-only agent tools and the /knowledge command).
Not covered by the offline tests: use with a real Obsidian installation and
a real competition (the tests use small fake records and write plain files);
Obsidian plugins or other editors that rewrite whole notes (a changed tool
region is reported as a conflict and left alone, but cannot be merged); the
vault guard is a static check with patterns and does not prove a vault is
safe to share; Graphify itself is never run or tested, and when you run it
documents can be sent to an AI model; the known limitations of each phase
still apply.
