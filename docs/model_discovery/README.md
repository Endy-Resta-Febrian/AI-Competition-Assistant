# Model Discovery (Stage 10)

Stage 10 finds models that could fit a competition task, from the
Hugging Face Hub and from models already on this machine. It reads
metadata only. It does not download weights, does not choose a model
(Stage 11), and does not install one (Stage 12).

Stage 10 status: IN PROGRESS. Only Phase 10.1 exists. Stage 9 is not
READY yet either (its installers and regression still have to run on the
project machine), so Stage 10 work is early and ROADMAP.md is unchanged.

## Stage 10 plan

| Phase | Scope | Status |
|---|---|---|
| 10.1 | Read-only discovery client, normalised model-card record, cache, offline mode, local weights source | DRAFT (this delivery) |
| 10.2 | Task-aware queries from Stage 3-9 profiles (task, modality, label count, input size, language) and relevance ranking (pipeline tag, architecture family, popularity, recency, size) | PLANNED |
| 10.3 | License and metadata intelligence: license normalisation (SPDX ids, "other", missing), commercial / research / non-commercial flags, gated terms, base-model and dataset lineage, card completeness | PLANNED |
| 10.4 | Competition compliance policy: ALLOWED / PROHIBITED / RESTRICTED / UNKNOWN from the competition spec (pretrained models, external data, license, size limits), UNKNOWN blocks use, audit trail | PLANNED |
| 10.5 | Hardware fit: local GPU / CPU / RAM / disk profile, memory estimate per dtype and batch, fit verdict per model | PLANNED |
| 10.6 | Discovery report, CLI and agent tool integration, orchestrator command, end-to-end tests, Stage 10 closeout | PLANNED |

Competition compliance is a cross-stage concern (ROADMAP, Competition
Compliance). Until Phase 10.4 is implemented and verified, every record
says `competition_status = UNKNOWN`, and UNKNOWN is never permission.

## Phase 10.1 - Discovery Client and Model-Card Record

### Package

`src/model_discovery/`

| Module | What |
|---|---|
| `__main__.py` | CLI entry point (`python -m src.model_discovery`) |
| `model_card.py` | `ModelCardRecord`, `ModelFile`, `HardwareEstimate`, `normalize_hub_model`, `estimate_hardware`, pipeline tag -> modality map |
| `hub_client.py` | `HubDiscoveryClient`, `DiscoveryConfig`, `DiscoveryCache`, `build_queries`, privacy guard, CLI |
| `local_source.py` | `LocalModelSource` (Hugging Face cache layout and plain folders), `mark_local_availability`, safetensors header reader |

### Safety defaults

- **Offline by default.** `DiscoveryConfig(allow_network=False)`. Then
  answers come only from the on-disk cache and local folders. Network is
  an explicit choice (`allow_network=True`, CLI `--online`). This matches
  the project's local-first rule (`config/app.json`).
- **No weight download.** Only `<endpoint>/api/models...` metadata URLs
  can be built; `download_weights=True` is refused. Weights that are
  already on disk are found by `LocalModelSource`.
- **Nothing private is sent.** A query is a pipeline tag, a modality, up
  to 5 short keywords (`a-z 0-9 . _ + -`, up to 3 words each), an author,
  a library from a fixed list, a sort field, and a limit. Paths, URLs,
  e-mail addresses, `:`/`=`/`;`, and long text are refused before
  anything reaches the network or the cache. No token and no user name
  are sent; the User-Agent is `ai-competition-assistant-model-discovery/10.1`.
- **Bounded.** HTTPS only (http only for localhost mirrors), 20 s
  timeout, 20 MB response limit, at most 30 requests per client.

### Record fields

`source` (huggingface / local), `repo_id`, `revision` (commit sha),
`requested_revision`, `url`, `author`, `pipeline_tag`, `modality`,
`library_name`, `architectures`, `model_type`, `license` (text as
published, not interpreted), `license_source`, `base_models`,
`datasets`, `languages`, `tags`, `gated` (none / auto / manual /
unknown), `private`, `disabled`, `downloads`, `likes`, `created_at`,
`last_modified`, `files` (path, size, weight format), `weight_formats`,
`has_safetensors`, `hardware`, `weights_available_locally`,
`local_path`, `competition_status` (always UNKNOWN), `competition_note`,
`warnings`, `retrieved_at`, `from_cache`, `phase`.

Missing information becomes `None` plus a warning (no license, no
pipeline tag, no commit sha, no file list, gated, disabled). Nothing is
guessed.

### Hardware estimate

Memory = weight bytes x 1.2. Weight bytes come from the safetensors
parameter count per dtype (Hub metadata, or the local `.safetensors`
header) or, failing that, from the file sizes of one weight format
(safetensors preferred, so a repository with both `.safetensors` and
`.bin` is not counted twice). `gpu_recommended` is true above 2 GB.
Activations, batch size, and sequence length are not included;
confidence is `low`. The real fit check is Phase 10.5.

### Cache

One JSON file per request in `cache/model_discovery/` (repository root;
change with `cache_dir`). Default lifetime 24 h. In offline mode an
expired entry is still used, with a warning. When the Hub fails, an
expired entry is used if one exists. `DiscoveryCache.clear()` only
removes the cache's own `<sha256>.json` files.

### Local weights

`LocalModelSource(roots)` scans, read-only:

- Hugging Face cache layout `models--<org>--<name>/snapshots/<sha>/`
  (repo id and pinned revision; branch names from `refs/`).
- Plain folders with a `config.json` or a weight file (repo id = path
  relative to the root, no revision).

Metadata comes from the `README.md` front matter, `config.json`, file
sizes, and the `.safetensors` JSON header. Weights are never loaded and
no ML framework is imported.

### Python

```python
from src.model_discovery import DiscoveryConfig, HubDiscoveryClient, LocalModelSource

client = HubDiscoveryClient(
    DiscoveryConfig(allow_network=True),            # omit for offline
    local_source=LocalModelSource([r"D:\models"]),   # optional
)
result = client.search(task="classification", modality="image", keywords=["vit"], limit=20)
for record in result.records:
    print(record.repo_id, record.license, record.hardware.estimated_memory_gb,
          record.weights_available_locally, record.competition_status)

record = client.get_model("google/vit-base-patch16-224", revision="main")
```

### CLI

```powershell
# offline (cache + local folders only)
.\.venv\Scripts\python.exe -m src.model_discovery search --task classification --modality image --keyword vit
# online, metadata only, writes a NEW JSON file
.\.venv\Scripts\python.exe -m src.model_discovery search --task image-classification --online --output reports\discovery\vit.json
.\.venv\Scripts\python.exe -m src.model_discovery info google/vit-base-patch16-224 --online
.\.venv\Scripts\python.exe -m src.model_discovery local --local-root D:\models
```

Exit code 2 means a discovery error (for example offline with no cached
answer).

### Not in Phase 10.1

Ranking, license interpretation, competition policy, hardware fit,
agent tools, orchestrator command, other model hubs.

## Phase 10.2 - Task-Aware Discovery and Ranking

Status: DRAFT (Stage 10 is NOT READY; Phase 10.3 and later are not started).

### Modules

| Module | What |
|---|---|
| `task_profile.py` | `DiscoveryTaskProfile`, `build_task_profile`, `task_profile_from_mapping`, `normalize_task_name`, `plan_queries`, `QueryPlan`, `match_families` |
| `ranking.py` | `score_record`, `rank_models`, `RankingResult`, `RankedModel`, `discover_for_task`, `DiscoveryReport`, `discover` CLI |

### Task profile

Generic values only: modality, task, number of classes, number of
samples, multilabel, image size, language (ISO code), memory budget in
GB (or GPU VRAM in MB), maximum parameters. Project task names are
accepted (`text_classification`, `object_detection`, `speech_recognition`,
Hub pipeline tags, ...). `task_profile_from_mapping` reads these values
from a Stage 3-9 profile, summary, or spec dict and ignores everything
else (class names, columns, paths, text).

Data size: small (< 2,000 samples), medium (< 20,000), large. Small data
prefers models up to 100M parameters, medium up to 350M (a soft
preference, used in the size score).

### Query plan

One query per pipeline tag without keywords (top models by downloads),
then up to 3 queries with an architecture family keyword chosen for the
modality, task, and data size (for example small image classification:
mobilenet, efficientnet, resnet). Non-English text adds multilingual and
language-specific families (for example `indobert`, `xlm-roberta` for
Indonesian). Only pipeline tags and family names are sent; the language,
counts, and class names are used for ranking only. Each query passes the
Phase 10.1 privacy guard.

### Ranking

Weighted mean of components (0..1), default weights in `DEFAULT_WEIGHTS`:
task 0.35, family 0.15, size 0.15, popularity 0.10, recency 0.05,
metadata 0.10, language 0.05 (text / multimodal only), local weights
0.05. Every ranked model has its components, reasons, and flags
(`gated`, `no license`, `size unknown`, `exceeds memory budget`,
`competition status UNKNOWN (not cleared)`). Disabled models and models
of another modality are excluded with a reason (`strict_modality=False`
keeps the other-modality ones). Ties: downloads, then repo id.

Ranking is relevance only: not a recommendation (Stage 11), not a
license review (Phase 10.3), and not competition permission (Phase 10.4).

### Python

```python
from src.model_discovery import (DiscoveryConfig, HubDiscoveryClient,
                                 build_task_profile, discover_for_task)

profile = build_task_profile("image", "classification", num_classes=3,
                             num_samples=1200, gpu_vram_mb=6144)
client = HubDiscoveryClient(DiscoveryConfig(allow_network=True))  # omit for offline
report = discover_for_task(client, profile, top=10)
for item in report.ranking.ranked:
    print(item.rank, item.record.repo_id, item.score, item.flags)
```

### CLI

```powershell
# show the queries only (sends nothing)
.\.venv\Scripts\python.exe -m src.model_discovery discover --modality image --task classification --num-samples 1200 --plan-only
# offline ranking from the cache and local folders
.\.venv\Scripts\python.exe -m src.model_discovery discover --modality text --task classification --language id --local-root D:\models
# online, writes a NEW JSON file
.\.venv\Scripts\python.exe -m src.model_discovery discover --modality image --task classification --num-samples 1200 --memory-budget-gb 6 --online --output reports\discovery\image_cls.json
```

## Phase 10.3 - License and Metadata Review

Status: DRAFT (Stage 10 is NOT READY; Phase 10.4 and later are not started).

This is a transparent heuristic, not legal advice. Read the license text
and the competition rules before using a model.

### Module

`src/model_discovery/license_review.py`: `classify_license`,
`LicenseAssessment`, `LICENSE_TABLE`, `review_record`, `review_records`,
`MetadataReview`, `card_completeness`, `build_review_report`,
`records_from_report`, `assess` CLI.

### License categories

| Category | Examples | Commercial use (table hint) |
|---|---|---|
| `permissive` | mit, apache-2.0, bsd-*, cc-by-*, cc0-1.0, unlicense | allowed |
| `weak_copyleft` | lgpl-*, mpl-2.0, epl-*, eupl-*, cdla-sharing-1.0 | allowed, share-alike for changed files |
| `copyleft` | gpl-*, agpl-3.0, cc-by-sa-*, odbl | allowed, derivatives under the same license |
| `non_commercial` | cc-by-nc-*, fair-noncommercial-research-license, research-only licenses | not allowed |
| `use_restricted` | openrail family, llama2 to llama4, gemma, cc-by-nd-4.0 | conditional (acceptable-use or other terms) |
| `custom` | "other", other:NAME, identifiers not in the table | unknown |
| `unknown` | no license published, "unknown" | unknown |

Rules:
- The identifier is looked up in `LICENSE_TABLE` (Hugging Face license
  identifiers known at delivery time).
- `other:NAME` and unlisted identifiers are `custom`, unless the name
  contains a hint word (noncommercial / research-only -> non_commercial;
  llama / gemma / rail / qwen -> use_restricted). Hints are marked
  `source = name_hint`.
- Several identifiers on one card: the most restrictive category and
  the most restrictive commercial hint are reported, with a note (the
  card may offer a choice).
- No license: `unknown`, treated as all rights reserved until clarified.
- `review_required` is False only for a single table-listed permissive
  license.

### Metadata review

`review_record(record, known_records)` adds:
- gated access (`auto` / `manual`): the Hub terms must be accepted;
  they are not reviewed;
- base-model lineage: the base model's license category when its record
  is known (from the same result list, or looked up with
  `review_records(..., client=...)`, which uses the cache and only goes
  online when the client allows it, at most 10 lookups); a flag when the
  base is more restrictive than the derived model;
- datasets listed on the card (external-data rules are Phase 10.4);
- model-card completeness (license, pipeline tag, architecture, library,
  datasets, revision, safetensors, README, plus languages for text
  models) and the missing fields.

`competition_status` stays UNKNOWN.

### CLI

```powershell
# review a discover / search / info JSON offline
.\.venv\Scripts\python.exe -m src.model_discovery assess --report reports\discovery\image_cls.json
# review repo ids (needs the cache or --online)
.\.venv\Scripts\python.exe -m src.model_discovery assess google/vit-base-patch16-224 --online --output reports\discovery\vit_license.json
```
