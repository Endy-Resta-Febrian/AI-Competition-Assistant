# Model Discovery (Stage 10)

Stage 10 finds models that could fit a competition task, from the
Hugging Face Hub and from models already on this machine. It reads
metadata only. It does not download weights, does not choose a model
(Stage 11), and does not install one (Stage 12).

Status: READY since 2026-12-11. The full regression on the project machine
passed 2,025 tests with 9 skipped. Evidence: [Stage 10 checkpoint](../checkpoints/phase-10-model-discovery-2026-12-10.md).

## Stage 10 plan

| Phase | Scope | Status |
|---|---|---|
| 10.1 | Read-only discovery client, normalised model-card record, cache, offline mode, local weights source | READY |
| 10.2 | Task-aware queries from Stage 3-9 profiles (task, modality, label count, input size, language) and relevance ranking (pipeline tag, architecture family, popularity, recency, size) | READY |
| 10.3 | License and metadata intelligence: license normalisation (SPDX ids, "other", missing), commercial / research / non-commercial flags, gated terms, base-model and dataset lineage, card completeness | READY |
| 10.4 | Competition compliance policy: ALLOWED / PROHIBITED / RESTRICTED / UNKNOWN from the competition spec (pretrained models, external data, license, size limits), UNKNOWN blocks use, audit trail | READY |
| 10.5 | Hardware fit: local GPU / CPU / RAM / disk profile, memory estimate per dtype and batch, fit verdict per model | READY |
| 10.6 | Discovery report, CLI and agent tool integration, orchestrator command, end-to-end tests, Stage 10 closeout | READY |

Competition compliance is a cross-stage concern (ROADMAP, Competition
Compliance). A discovery record starts with `competition_status = UNKNOWN`
until the Phase 10.4 policy check is run, and UNKNOWN is never permission.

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
  timeout, 20 MB response limit, at most 60 requests per client.

### Record fields

`source` (huggingface / local), `repo_id`, `revision` (commit sha),
`requested_revision`, `url`, `author`, `pipeline_tag`, `modality`,
`library_name`, `architectures`, `model_type`, `license` (text as
published, not interpreted), `license_source`, `base_models`,
`base_model_relation` (finetune / quantized / adapter / merge),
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

### Busy Hub

The Hub allows 500 requests per five minutes for one IP address without a
login. After HTTP 429 the client waits as long as the Hub says (`RateLimit`
or `Retry-After` header), else 2, 5, 15 and 30 seconds; HTTP 500 to 504 are
asked again in the same way. It gives up after about five minutes, and does
not wait at all when an expired cache entry can answer. In `discover` and
`report` one failed query becomes a warning, and the other results are kept.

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

Status: READY.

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

Classification, regression, and NER replace the last layer of a model by a
new one, so a general model is the right start and a classifier that was
finished for other labels is not. For these tasks the plan also has a short
list of general models that are looked up by name (`KNOWN_BACKBONES`,
`LANGUAGE_BACKBONES`: DINOv2, SigLIP 2, IndoBERT, NusaBERT, AST, V-JEPA 2,
...) and one search under the tag of general image or text models.

The search asks for the parameter count. When it is missing, the file sizes
of the first 10 models are looked up, so the hardware check has a number.

### Ranking

Weighted mean of components (0..1), default weights in `DEFAULT_WEIGHTS`:
task 0.35, family 0.15, size 0.15, popularity 0.10, recency 0.05,
metadata 0.10, language 0.05 (text / multimodal only), local weights
0.05, origin 0.30 (only for the tasks with a new last layer: 1.0 for the
known general models, 0.8 to 0.9 for other general models, 0.2 for a
finished classifier, 0.1 for a model fine-tuned from another one). Every ranked model has its components, reasons, and flags
(`gated`, `no license`, `size unknown`,
`trained for other labels: check the model card`, `exceeds memory budget`,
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

Status: READY.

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

## Phase 10.4 - Competition Compliance Policy

Status: READY.

The policy applies the rules that YOU write into a policy file from the
official competition rules. The assistant does not read or guess the
rules. UNKNOWN is never permission. This is not legal advice.

### Module

`src/model_discovery/competition_policy.py`: `load_model_policy`,
`policy_from_dict`, `policy_template`, `find_rule_hints`,
`evaluate_model`, `evaluate_models`, `evaluate_dataset`,
`apply_decision`, `build_policy_report`, `ComplianceDecision`,
`PolicyCheck`, `ModelPolicy`, `policy` CLI.

### Policy file

Standalone JSON (recommended, for example
`config\competitions\audit_priority.model_policy.json`) or embedded in a
competition spec under `metadata.model_policy`. Unknown fields are
refused (typo protection). Statuses: `ALLOWED`, `PROHIBITED`,
`RESTRICTED` (allowed only under the listed `conditions`), `UNKNOWN`.

| Section | Fields |
|---|---|
| top level | `schema` (`aica-model-policy/1`), `competition`, `rules_source`, `verified_by_user`, `notes` |
| `pretrained_models` | `status`, `conditions`, `rule_text` |
| `external_data` | `status`, `applies_to_pretrained_weights` (true / false / null), `conditions`, `rule_text`, `allowed_datasets`, `prohibited_datasets` |
| `licenses` | `default`, `by_category` (Phase 10.3 categories), `by_id` (license ids), `rule_text` |
| `models` | `only_listed`, `allowed`, `prohibited` (wildcards such as `org/*`), `restricted` (`pattern` + `conditions`), `rule_text` |
| `limits` | `max_parameters`, `max_memory_gb`, `gated_models`, `require_pinned_revision`, `rule_text` |

Copy the sentence from the rules into each `rule_text`; it is repeated
in every decision so each decision can be traced back to the rule.

### Decision rules

One check per area: pretrained models, model lists, license (Phase 10.3
category, or exact license id), external data (only when the policy says
whether pretrained weights count as external data; otherwise UNKNOWN),
parameter and memory limits, gated models, pinned revision. Each check
records status, reason, policy field, and rule text.

Overall status = the most severe applicable check:
PROHIBITED > UNKNOWN > RESTRICTED > ALLOWED. Conditions of RESTRICTED
checks are listed. ALLOWED needs `verified_by_user: true`; with an
unverified policy, an all-pass result is UNKNOWN. Without a policy file
every model is UNKNOWN. An allow-list entry never overrides a PROHIBITED
or UNKNOWN result in another area.

### CLI

```powershell
# 1. write a template (every status UNKNOWN); sentences that may be rules are printed, not parsed
.\.venv\Scripts\python.exe -m src.model_discovery policy template --competition-spec config\competitions\audit_priority.json --output config\competitions\audit_priority.model_policy.json
# 2. fill it in from the official rules, set verified_by_user to true
# 3. check a discover report or repo ids
.\.venv\Scripts\python.exe -m src.model_discovery policy check --policy config\competitions\audit_priority.model_policy.json --report reports\discovery\image_cls.json
```

## Phase 10.5 - Hardware Fit Check

Status: READY.

Rough rules of thumb, confidence low. Hardware data stays on this
machine; it is never put in a Hub query.

### Module

`src/model_discovery/hardware_fit.py`: `HardwareProfile`, `GpuInfo`,
`detect_hardware`, `hardware_from_mapping`, `merge_hardware`,
`estimate_requirement`, `assess_fit`, `assess_fits`, `FitResult`,
`build_fit_report`, `hardware` CLI.

### Hardware profile

- Detected (local only): logical CPU cores, RAM (Windows
  GlobalMemoryStatusEx, Linux /proc/meminfo), NVIDIA GPUs through
  `nvidia-smi` (if on PATH), free disk space. No ML framework is
  imported. Other GPUs (AMD, Intel, Apple) are not detected: declare them.
- Declared: `ram_gb`, `cpu_cores`, `disk_free_gb`, `gpu_vram_gb` (or
  `gpu_vram_mb`) with `gpu_name`, or `gpus: [{name, memory_gb}]`.
  Declared values override detected ones.

### Estimates

P = parameters (safetensors metadata or header; else weight bytes /
bytes per parameter, dtype assumed). W = P x bytes of the run dtype
(fp32 4, fp16 / bf16 2, int8 1).

| Mode | Accelerator memory |
|---|---|
| `inference` | W x 1.2 + 0.5 GB |
| `finetune_head` (frozen backbone) | W x 1.2 + W x 0.5 + 0.5 GB |
| `finetune_full` (AdamW) | P x 16 bytes + W x 1.0 + 0.5 GB |

RAM for loading: W + 2 GB. Disk: download size x 1.1 (still checked
when the weights are already local; the reasons then say so).

### Verdict

Device: the largest GPU if the model fits there, otherwise CPU RAM (with
a speed warning above 300M parameters for inference or 50M for
fine-tuning). With safety margin m (default 0.15): FIT if required <=
available x (1 - m), TIGHT if required <= available, NO_FIT otherwise,
UNKNOWN when the model size or the needed hardware value is unknown.
Insufficient RAM for loading or disk for the download can turn the
verdict into TIGHT or NO_FIT. Every result lists the numbers, the
formula, reasons, and warnings.

### CLI

```powershell
# show what was detected (local only)
.\.venv\Scripts\python.exe -m src.model_discovery hardware detect
# check a discover report, declaring the GPU
.\.venv\Scripts\python.exe -m src.model_discovery hardware fit --report reports\discovery\image_cls.json --gpu-vram-gb 6 --gpu-name "RTX 3060 Laptop"
# only some modes, half precision
.\.venv\Scripts\python.exe -m src.model_discovery hardware fit --report reports\discovery\image_cls.json --mode inference --mode finetune_full --dtype fp16
```

## Phase 10.6 - Combined Report, Agent Tools and Orchestrator

Status: READY.

### Combined report

`src/model_discovery/discovery_report.py`: `compile_model_report`,
`render_text_summary`, `write_model_report`, `load_model_report`,
`report` CLI.

Per model: rank and relevance score with reasons (10.2), license
category and commercial-use hint (10.3), gated / lineage / card
completeness (10.3), competition status with every check and rule
(10.4), hardware verdict per mode (10.5), flags, and an overall status:

| Overall | Meaning |
|---|---|
| `blocked` | policy PROHIBITED |
| `not_cleared` | policy UNKNOWN (always without a verified policy file) |
| `does_not_fit` | allowed, but NO_FIT in every checked mode |
| `candidate_with_conditions` | policy RESTRICTED; conditions listed |
| `candidate` | policy ALLOWED and fits (or hardware not checked) |

A candidate is not a decision to use a model (Stage 11) and nothing is
installed (Stage 12).

Output (new or empty folder): `model_discovery_report.json` and
`model_discovery_summary.md`.

### One-stop CLI

```powershell
# offline (cache + local folders), detected hardware, no policy -> every model not_cleared
.\.venv\Scripts\python.exe -m src.model_discovery report --modality image --task classification --num-samples 1200
# full run: online metadata, policy, declared GPU, files written
.\.venv\Scripts\python.exe -m src.model_discovery report --modality image --task classification --num-samples 1200 --online --policy config\competitions\audit_priority.model_policy.json --gpu-vram-gb 6 --output-dir reports\model_discovery\image_cls
# re-check an earlier discover JSON without searching again
.\.venv\Scripts\python.exe -m src.model_discovery report --from-report reports\discovery\image_cls.json --policy config\competitions\audit_priority.model_policy.json
```

All subcommands: `search`, `info`, `local` (10.1), `discover` (10.2),
`assess` (10.3), `policy template|check` (10.4), `hardware detect|fit`
(10.5), `report` (10.6).

### Orchestrator

`/model-discovery <subcommand> [options]`, for example
`/model-discovery report --modality text --task classification --language id --output-dir reports\model_discovery\text`.
It runs the same CLI; it is offline unless `--online` is given.

### Agent tools (read-only, opt-in)

`create_default_tool_registry(include_model_discovery=True)` (the
orchestrator enables it) adds, from `src/agent/model_discovery_tools.py`:

| Tool | What |
|---|---|
| `plan_model_discovery` | queries Stage 10 would send for a task; sends nothing |
| `rank_cached_models` | ranking from the local cache only; never uses the network |
| `summarize_model_discovery_report` | summary of a report inside the allowed roots |

The agent cannot go online, check a policy file, or write files with
these tools.
