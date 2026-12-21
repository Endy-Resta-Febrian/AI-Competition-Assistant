# Phase 20.1: automatic knowledge vault

When you type `/quit` in the assistant, it refreshes a knowledge-base vault from your Stage 15 experiment records
(Stage 16 graph, then create-or-sync). Commands in the assistant: `/vault status | on | off | now`.
Outside the assistant: `python -m src.integrations.auto_vault status|on|off|now`.

* New vault only into `auto_vault.vault_dir` (default: `<Obsidian folder>\Vaults\aica-knowledge`). An existing vault is synced with
  Stage 16 `apply_sync`: new notes are added and unedited managed regions refreshed; your text under `## My notes` is never overwritten.
* Each graph goes to a new dated folder under `artifacts/knowledge/auto/`; `auto_vault.log` records every run.
* It never stops the assistant: an error becomes one printed line. Ctrl+C exits do not trigger it.
* If `artifacts/registry` has no experiment records yet, it says so and does nothing.
* This is the knowledge vault (experiments, predictions, submissions). The code map from Graphify stays a separate, manual step.
