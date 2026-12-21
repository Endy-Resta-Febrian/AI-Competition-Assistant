# Stage 20 integrations: Obsidian and Graphify

* `obsidianmd/obsidian-releases` is a release manifest plus plugin/theme registry. It contains no Obsidian code and no API.
  The assistant reads its JSON (latest version, plugin lookup). The app is the separately installed Obsidian.
* Graphify (`graphifyy` on PyPI) is installed into its own venv; the assistant calls its CLI.
  `graphify-build` uses `--code-only`: local parsing, no LLM, no API key, nothing uploaded.
* Commands: `python -m src.integrations status | obsidian-info | obsidian-plugin Q | obsidian-open --vault D [--launch]
  | graphify-build --scope src | graphify-vault --graph G --vault-dir NEW | graphify-query --graph G "question"`.
* New folders only. Your Stage 16 vault and `.obsidian` settings are never touched. Datasets/backups are refused as scan scope.
* Docs/PDF/image semantic extraction (needs an LLM backend) is deliberately NOT enabled here.
