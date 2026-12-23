# Obsidian and Graphify integration (Phase 20)

This integration connects the assistant to two external projects. Neither is copied into this repository, and the assistant works without them.

| Repository | What it is | What the assistant does with it |
|---|---|---|
| [obsidianmd/obsidian-releases](https://github.com/obsidianmd/obsidian-releases) | Release manifest plus plugin and theme registry. It contains no Obsidian source code and no API. | Reads the JSON files of a local copy: latest version and plugin search |
| [Graphify-Labs/graphify](https://github.com/Graphify-Labs/graphify) | Python tool that builds a knowledge graph from code (`graphifyy` on PyPI, Apache-2.0) | Calls its command line to build, export and query a code graph |

The [Obsidian app](https://obsidian.md) is installed separately. It is only needed to view a vault, because a vault is a folder of Markdown files.

**Status:** Phases 20 to 20.3 are installed and were checked on the project machine on 2026-12-20 with Graphify 0.9.131. Code maps were built for 26 source folders, and the artifact vault was filled with 19 notes.

| Phase | Content |
|---|---|
| 20 | `python -m src.integrations`: Obsidian registry, Graphify build, vault export and query |
| 20.1 | [Knowledge vault](AUTO_VAULT.md) from the Stage 15 registry, and the `/vault` command |
| 20.2 | [Artifact vault](ARTIFACT_VAULT.md) from your own `artifacts/` folders |
| 20.3 | Short note names, and links between parent, previous and next runs |

## Setup

**1. Get a copy of the Obsidian registry** (optional):

```powershell
git clone --depth 1 https://github.com/obsidianmd/obsidian-releases.git D:\Tools\obsidian-releases
```

**2. Install Graphify in its own environment**, so that its packages do not mix with the project:

```powershell
py -3.12 -m venv D:\Tools\graphify\venv
D:\Tools\graphify\venv\Scripts\python.exe -m pip install graphifyy==0.9.131
```

The assistant does not need a clone of the Graphify repository.

**3. Create `config/integrations.json`** with your own paths. This file is personal, so do not commit it.

```json
{
    "obsidian_releases_path": "D:/Tools/obsidian-releases",
    "graphify_exe": "D:/Tools/graphify/venv/Scripts/graphify.exe",
    "auto_vault": {
        "enabled": true,
        "vault_dir": "D:/Obsidian/Vaults/aica-knowledge",
        "artifact_vault_dir": "D:/Obsidian/Vaults/aica-artifacts"
    }
}
```

**4. Check it:**

```powershell
.\.venv\Scripts\python.exe -m src.integrations status
```

## Commands

All commands start with `.\.venv\Scripts\python.exe -m src.integrations`.

| Command | What it does | Writes |
|---|---|---|
| `status` | Shows what is configured and found | nothing |
| `obsidian-info` | Latest Obsidian version and registry size | nothing |
| `obsidian-plugin <text>` | Searches the plugin registry | nothing |
| `obsidian-open --vault <folder> [--launch]` | Prints the `obsidian://` link, and opens it with `--launch` | nothing |
| `graphify-build --scope <source folder>` | Builds a code graph | a new folder under `reports/graphify/` |
| `graphify-vault --graph <graph.json> --vault-dir <folder>` | Exports the graph as an Obsidian vault | a new folder, or one that Graphify wrote |
| `graphify-query --graph <graph.json> "<question>"` | Asks the graph a question | nothing |

In the assistant, `/vault status | on | off | now` controls the two automatic vaults.

Build one map per source folder, for example `src\orchestrator` or `src\vision`. A map of the whole `src` folder has thousands of nodes and is hard to read.

## Safety

* `graphify-build` always uses `--code-only`: parsing is local, no LLM or API key is used, and nothing is uploaded.
* Reading documents, PDFs and images with Graphify needs an LLM, so it is not enabled here.
* Folders with datasets, artifacts, backups or virtual environments are refused as scan scope.
* Your Stage 16 vault and your `.obsidian` settings are never touched by these commands.

## Limits

* Graphify maps are not updated automatically, and the Graphify commands are not agent tools.
* `aica-knowledge` stays empty until runs are registered in the Stage 15 registry. Runs from other scripts are covered by `aica-artifacts`.
* Stage 16 also prepares an input folder for Graphify with `graphify-prepare`, but it never runs Graphify. See [Knowledge Management](../knowledge_management/README.md).
