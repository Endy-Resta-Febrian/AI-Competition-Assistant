# Phase 20.1: automatic knowledge vault

When you type `/quit` in the assistant, it refreshes a knowledge-base vault from your Stage 15 experiment records
(Stage 16 graph, then create-or-sync). Commands in the assistant: `/vault status | on | off | now`.
Outside the assistant: `python -m src.integrations.auto_vault status|on|off|now`.

* Off until you turn it on with `/vault on` and set `auto_vault.vault_dir` in `config/integrations.json`, for example
  `<Obsidian folder>/Vaults/aica-knowledge` (see [Setup](README.md#setup)). A new vault is only written there. An existing vault is synced with
  Stage 16 `apply_sync`: new notes are added and unedited managed regions refreshed; your text under `## My notes` is never overwritten.
* Each graph goes to a new dated folder under `artifacts/knowledge/auto/`; `auto_vault.log` records every run.
* It never stops the assistant: an error becomes one printed line. Ctrl+C exits do not trigger it.
* If the registry folder has no experiment records yet, nothing is written; `/vault now` says so. The default folder is
  `artifacts/registry`. If your Stage 15 registry is elsewhere, such as `artifacts/experiments`, set `auto_vault.registry`.
* Only Stage 13 runs and Stage 14 predictions and submissions can be registered. Other runs appear in the
  [artifact vault](ARTIFACT_VAULT.md).
* This is the knowledge vault (experiments, predictions, submissions). The code map from Graphify stays a separate, manual step.
