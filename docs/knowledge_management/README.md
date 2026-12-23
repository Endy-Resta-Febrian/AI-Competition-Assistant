# Knowledge Management (Stage 16)

Stage 16 turns the experiment records of Stage 15 into a knowledge base you
can read and search: a knowledge graph and an Obsidian vault. Scope decision
(Stage 16 start): everything is local. The Stage 16 commands write files and
do not run Graphify or any AI model; for Graphify they only prepare an input
folder (Phase 16.5) that you may run yourself. No network, no cloud, no third-party
package, and test labels are never used.

Status: READY since 2026-12-12. The full regression on the project machine
passed 2,442 tests with 10 skipped. Evidence: [Stage 16 checkpoint](../checkpoints/phase-16-knowledge-management-2026-12-11.md).

## Stage 16 plan

| Phase | Content | Status |
|---|---|---|
| 16.1 | Local knowledge graph from the Stage 15 records (JSON and GraphML) | READY |
| 16.2 | Obsidian vault writer: one note per item, frontmatter, wikilinks, tags | READY |
| 16.3 | Human notes kept safe: tool-written blocks are marked, your text is never overwritten | READY |
| 16.4 | Vault guard: no secrets, no absolute paths, no test labels, broken links, orphans | READY |
| 16.5 | Graph queries and report, and an input folder for Graphify (prepared, never run) | READY |
| 16.6 | Combined report, read-only agent tools, `/knowledge` command, close-out | READY |

## Phase 16.1 - Knowledge Graph

Status: READY. Needs Stage 15 installed (Phase 15.6.1 or later).
Module `src/knowledge_management/graph.py`. It only reads the Stage 15
records and writes into a new folder. Nothing is run or uploaded.

```powershell
.\.venv\Scripts\python.exe -m src.knowledge_management build --registry artifacts\registry --output-dir artifacts\knowledge\graph1 --ledger artifacts\ledger\ledger.jsonl --manifests artifacts\manifests --notebooks artifacts\notebooks
.\.venv\Scripts\python.exe -m src.knowledge_management check --graph artifacts\knowledge\graph1
.\.venv\Scripts\python.exe -m src.knowledge_management show --graph artifacts\knowledge\graph1 --item <item>
```

### The graph

Nodes: runs, predictions and submissions (the registry items, with their
tags and a few facts), data manifests, reproducibility manifests and
notebooks. Edges: `trained_on`, `test_data`, `source_run`, `blend_component`,
`predictions` (Phase 15.5 lineage), `documents` (a manifest documents an
item) and `describes` (a notebook describes an item). A submission node also
carries what the ledger says (state and public scores). A manifest or
notebook whose item is not in the registry is left out and reported as
dropped.

`graph.json` (`aica-knowledge-graph/1`) and `graph.graphml` (for graph
tools) are written to a new or empty folder, ASCII with LF. `graph_sha256`
fingerprints nodes and edges only, so the same records always give the same
hash; `check` finds an edited file, a duplicate node, an edge to a node that
does not exist, and a secret or absolute path.

### Privacy

A node carries the number of notes, never their text. Every path is
relative. A field that holds a secret or an absolute path is dropped and
reported. A registry or ledger that does not verify gives no graph.

## Phase 16.2 - Obsidian Vault Writer

Status: READY. Needs Phase 16.1 installed. Module
`src/knowledge_management/vault.py`. It writes plain Markdown files from a
graph written by `build` (Phase 16.1). Obsidian does not have to be
installed; nothing is run and no network or AI model is used.

```powershell
.\.venv\Scripts\python.exe -m src.knowledge_management vault --graph artifacts\knowledge\graph1 --output-dir artifacts\knowledge\vault1
.\.venv\Scripts\python.exe -m src.knowledge_management vault-verify --vault artifacts\knowledge\vault1
```

Then open the folder as a vault in Obsidian ("Open folder as vault").

### Layout

- `Index.md`: counts, and every node by kind, with links to the tag notes
- `Runs\`, `Predictions\`, `Submissions\`, `Data\`, `Manifests\`,
  `Notebooks\`: one `<id>.md` per node
- `Tags\tag-<tag>.md`: the nodes that carry the tag
- `.aica-vault.json` (hidden): what was written, with the SHA-256 of each
  file and the graph hash

### A note

YAML frontmatter (`id`, `kind`, `title`, `aliases`, `tags` with
`aica/<kind>` and your tags, `status`, the graph hash), then the block the
tool writes between `<!-- aica:begin -->` and `<!-- aica:end -->`: the
facts, a "Comes from" list and a "Leads to" list with `[[wikilinks]]` and
their relation (a stale link is marked), and the ledger scores you reported.
Below the block is `## My notes`, empty, for your own text. Phase 16.3
rewrites only the block.

### Rules

- the vault goes into a new or empty folder; an existing folder is never
  used or overwritten
- note text, secrets and absolute paths stay out: the graph carries no note
  text, and every note is checked before anything is written
- file names are the stable item ids; titles are cleaned so that they cannot
  break a table, a heading or a link
- `vault-verify` reports missing, edited and extra files and writes
  nothing; an edited note is reported, not an error, because `## My notes`
  is yours

## Phase 16.3 - Human Notes and Safe Sync

Status: READY. Needs Phase 16.2 installed. Module
`src/knowledge_management/notes.py`. It reads your text back from a vault
and updates the vault from a new graph without touching your text. Nothing
is run and no network or AI model is used.

```powershell
.\.venv\Scripts\python.exe -m src.knowledge_management notes --vault artifacts\knowledge\vault1
.\.venv\Scripts\python.exe -m src.knowledge_management notes --vault artifacts\knowledge\vault1 --note <item>
.\.venv\Scripts\python.exe -m src.knowledge_management build --registry artifacts\registry --output-dir artifacts\knowledge\graph2
.\.venv\Scripts\python.exe -m src.knowledge_management sync --graph artifacts\knowledge\graph2 --vault artifacts\knowledge\vault1
.\.venv\Scripts\python.exe -m src.knowledge_management sync --graph artifacts\knowledge\graph2 --vault artifacts\knowledge\vault1 --apply
```

`notes` and `sync` without `--apply` only read. `sync --apply` writes into
the vault, and only into new notes and unedited managed regions.

### Two regions per note

- managed region: the frontmatter, the block between `<!-- aica:begin -->`
  and `<!-- aica:end -->`, and the `## My notes` heading line. The tool
  writes it; do not edit it.
- your region: everything below `## My notes`. Only you write it. It is
  copied byte for byte (also non-ASCII text, CRLF line endings and a BOM).

### What sync does with each note

| Action | When | What is written |
|---|---|---|
| unchanged | the managed region already matches the new graph | nothing |
| update | the managed region is exactly what the tool wrote last time | only the managed region |
| create | a new item or tag, and no file has that name | the new note |
| restore | a recorded note was deleted | the note again (empty "My notes") |
| retired | the item left the graph | nothing; the note is kept, never deleted |
| conflict | you edited the managed region, a marker or the heading is gone, the file is not UTF-8, a file you made has the name of a new note, or the file changed during the sync | nothing |

The vault record `.aica-vault.json` keeps the SHA-256 of each managed region
(never your text), so an edit above `## My notes` is found exactly. A vault
written by Phase 16.2 works as it is. Each file is re-read just before it is
written and replaced in one step (temporary file in the same folder). A sync
that stopped half way can be run again. The exit code is 3 when there are
conflicts.

### Conflicts

Move your text below `## My notes`, then either delete the note (the next
sync writes it again; copy your text first) or let the tool replace only the
managed region:

```powershell
.\.venv\Scripts\python.exe -m src.knowledge_management sync --graph artifacts\knowledge\graph2 --vault artifacts\knowledge\vault1 --apply --reset Runs\<item>.md --backup-dir D:\AI-Competition-Assistant-Backups\vault-reset1
```

`--reset` keeps your region, copies the old note into `--backup-dir` first
(a folder outside the vault; an existing copy is never overwritten), and
cannot be used on a note whose marker or heading is gone, because then the
start of your text is unknown.

## Phase 16.4 - Vault Guard

Status: READY. Needs Phase 16.3 installed. Module
`src/knowledge_management/guard.py`. It checks a vault and changes nothing
in it: every Markdown file is read as text, also your own notes and files
you added. Nothing is run and no network or AI model is used.

```powershell
.\.venv\Scripts\python.exe -m src.knowledge_management guard --vault artifacts\knowledge\vault1 --graph artifacts\knowledge\graph2
.\.venv\Scripts\python.exe -m src.knowledge_management guard --vault artifacts\knowledge\vault1 --report artifacts\knowledge\guard1.json
```

`guard` only reads. `--report` writes the report as JSON into a new file
outside the vault (an existing file is never overwritten). The report holds
paths, line numbers and the kind of finding, never note text or a found
value.

### Checks

| Check | FAIL | WARN |
|---|---|---|
| secret | token or key shape anywhere (value never shown) | |
| absolute_path | drive, home or network path anywhere | |
| test_labels | a label, solution or answer file is named | test-label names in a fenced code block |
| broken_link | a link in the tool's region points at a missing file | a link in your text points at a missing file |
| ambiguous | | two notes have the same name |
| orphan | | no other note links to the note |
| managed | | the tool's region was edited, or a marker or heading is gone (sync skips it) |
| missing, temporary | | a recorded note is missing; a leftover sync temporary file |
| encoding | a note is not UTF-8 | |
| record, graph | the vault record or the given graph cannot be used | |
| stale | | the vault is older than the given graph (run sync) |

The patterns for secrets, absolute paths and test labels are the ones of
the Stage 15 notebook guard, so a relative path written with escaped
backslashes (`data\\raw\\x.csv`) is not called a network path. Links follow
Obsidian: `[[name]]`, `[[Folder/name.md#Heading|alias]]`, `![[file.png]]`,
and relative `[text](note.md)` links. `.obsidian`, `.trash` and `.git` are
skipped.

Verdicts: `PASS`, `PASS_WITH_WARNINGS`, `FAIL`. A vault that cannot be read
is a FAIL. Exit code 3 for FAIL (and, with `--strict`, for warnings).

## Phase 16.5 - Graph Queries, Report and Graphify Input

Status: READY. Needs Phase 16.4 installed. Module
`src/knowledge_management/query.py`. Queries and the report read a graph
written by `build`; nothing is run and no network or AI model is used.
Graphify is never run, imported or installed by this tool.

```powershell
.\.venv\Scripts\python.exe -m src.knowledge_management find --graph artifacts\knowledge\graph2 --kind submission --tag final
.\.venv\Scripts\python.exe -m src.knowledge_management lineage --graph artifacts\knowledge\graph2 --item <item> --direction up
.\.venv\Scripts\python.exe -m src.knowledge_management path --graph artifacts\knowledge\graph2 --from <item> --to <item>
.\.venv\Scripts\python.exe -m src.knowledge_management report --graph artifacts\knowledge\graph2 --output artifacts\knowledge\report1.md
.\.venv\Scripts\python.exe -m src.knowledge_management graphify-prepare --graph artifacts\knowledge\graph2 --vault artifacts\knowledge\vault1 --output-dir artifacts\knowledge\graphify1
```

Read only: `find`, `lineage`, `path`, and `report` without `--output`
(prints the report). Writes: `report --output` (a new file) and
`graphify-prepare` (a new or empty folder, outside the vault).

### Queries

- `find`: items by `--kind`, `--tag`, `--text` (id or title) and
  `--where FACT=VALUE` (repeatable, case ignored)
- `lineage`: what an item comes from (`up`), leads to (`down`) or both,
  with the distance, the relation and the item it was reached from;
  `--depth` limits the steps
- `path`: the shortest chain of links between two items, whatever the
  direction (exit code 1 when there is none)

### Report

Counts, the best public scores you reported (per metric), and open ends:
runs without predictions, predictions never submitted, submissions not
scored, stale links, items with no link, tags, and how many references were
unresolved or values dropped as unsafe. ASCII, no absolute paths, no note
text.

### Graphify input

`graphify-prepare` writes `notes\` (the tool's region of every note, with
its links), `KNOWLEDGE_REPORT.md`, `README_GRAPHIFY.md` and a hidden
`.aica-graphify.json` (SHA-256 of each file, `graphify_run: false`). Your
`## My notes` text is left out unless you add `--include-my-notes` (needs
`--vault`; notes in conflict are left out). Every file is checked for
secrets, absolute paths and test-label files first; if one fails, nothing is
written.

Running Graphify is your decision: Graphify reads code locally, but
documents such as these notes get a semantic pass by an AI model (your
assistant's model or a configured API key), so their text can leave your
machine. If you run it, point it at the prepared folder (for example
`/graphify .` inside it); its results go into `graphify-out\` there, and the
vault and the graph are not changed.

## Phase 16.6 - One-Stop Status, Agent Tools and Orchestrator (Stage 16 close-out)

Status: READY. Needs Phase 16.5
installed. Module `src/knowledge_management/pipeline.py`, agent tools
`src/agent/knowledge_management_tools.py`, and the `/knowledge` command.

```powershell
.\.venv\Scripts\python.exe -m src.knowledge_management status --graph artifacts\knowledge\graph2 --vault artifacts\knowledge\vault1
```

In the orchestrator: `/knowledge status --graph artifacts\knowledge\graph2 --vault artifacts\knowledge\vault1`
(every command of `python -m src.knowledge_management` works after
`/knowledge`).

### One-stop status

`status` reads only. It shows, side by side: whether the graph verifies,
its counts, open ends and best reported scores (16.1, 16.5); and for a vault:
missing and extra files, notes with your text, conflicts, what a sync would
do, whether the vault is older than the graph (16.2, 16.3), and the guard
verdict by check (16.4). It ends with the next steps. Counts only: your
note text and found secret values are never shown. `--json` prints the
same as JSON. Exit code 3 when the vault cannot be used or the guard
fails.

### Agent tools (read-only)

`create_default_tool_registry(include_knowledge=True)` adds
`knowledge_status`, `knowledge_find`, `knowledge_lineage`, `knowledge_path`
and `knowledge_vault_guard`. They read paths inside the allowed roots only,
never write a graph or a vault, never sync, never prepare or run Graphify,
and never return your note text. The orchestrator turns them on.

### Stage 16 summary

| Phase | Content | Writes |
|---|---|---|
| 16.1 | knowledge graph from the Stage 15 records (`build`, `check`, `show`) | `build`: a new folder |
| 16.2 | Obsidian vault (`vault`, `vault-verify`) | `vault`: a new folder |
| 16.3 | your notes kept safe (`notes`, `sync`) | `sync --apply`: new notes and unedited tool regions only |
| 16.4 | vault guard (`guard`) | `--report`: a new file outside the vault |
| 16.5 | queries, report, Graphify input (`find`, `lineage`, `path`, `report`, `graphify-prepare`) | `report --output`, `graphify-prepare`: new file or folder |
| 16.6 | one-stop `status`, agent tools, `/knowledge` | nothing |

Graphify is never run by the Stage 16 commands.

## Related: the Phase 20 integration

Phase 20 was added later, in a separate package (`src/integrations`). It can
run [Graphify](https://github.com/Graphify-Labs/graphify) on source code
without an LLM, read the
[Obsidian release registry](https://github.com/obsidianmd/obsidian-releases),
and refresh a Stage 16 vault when you type `/quit`. See
[Obsidian and Graphify integration](../integrations/README.md).
