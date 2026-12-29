# Phase 20.2: vault of your own artifacts

`/quit` (and `/vault now`) also scans `artifacts/vision`, `artifacts/shipment_status`, `artifacts/*/task*` and `artifacts/submissions` and writes one Obsidian
note per folder into its own vault (`artifact_vault_dir`, default `<vault_dir parent>\aica-artifacts`) plus `Artifacts Index.md`
with a run comparison table. No Stage 15 registry is needed.

* Reads: run_metadata / validation_summary / training_history (whitelisted fields), other small JSON (scalar values only),
  file names, sizes, dates; CSV: column names and row count only (never values). Weights are listed, never copied.
  Absolute paths are dropped.
* Writes only the block between `<!-- aica:managed:start -->` and `<!-- aica:managed:end -->`; `## My notes` and everything
  outside the block is never touched. If you remove the markers the note is left alone (counted as a conflict). Nothing is deleted.
* Config: `auto_vault.artifact_scan` (true/false), `artifact_vault_dir`, `artifact_roots`.

Phase 20.3: notes use the short folder name; each note links to its parent folder note and to the previous/next sibling (by date), plus the index.
Phase 20.2 notes named by the full path are removed only when they hold nothing but generated text; any with text under '## My notes' are kept.
