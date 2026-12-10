# Phase 10 - Hugging Face Model Discovery Checkpoint

Date: 2026-12-10

Stage 10 status: IN PROGRESS. Phase 10.1 is a draft; Phase 10.2 and
later are not started. Stage 10 is NOT READY.

Stage 9 is not READY either: the Phase 9.1 to 9.6 installers, the full
regression, and `mark_stage9_ready.ps1` still have to run on the project
machine. Phase 10.1 does not depend on Stage 9 code, but ROADMAP.md is
NOT changed by this delivery.

## Stage 10 sub-phase plan

| Phase | Scope |
|---|---|
| 10.1 | Read-only discovery client, normalised model-card record, cache, offline mode, local weights source |
| 10.2 | Task-aware queries from Stage 3-9 profiles and relevance ranking |
| 10.3 | License and metadata intelligence (normalisation, commercial / research flags, gated terms, lineage, card completeness) |
| 10.4 | Competition compliance policy: ALLOWED / PROHIBITED / RESTRICTED / UNKNOWN, UNKNOWN blocks use, audit trail |
| 10.5 | Hardware fit against the local GPU / CPU / RAM / disk profile |
| 10.6 | Discovery report, CLI and agent tools, orchestrator command, end-to-end tests, Stage 10 closeout |

## Phase 10.1 - Discovery Client and Model-Card Record (draft)

### Status
- Phase 10.1 status: DRAFT (COMPLETE only after the full regression
  passes on the project machine)
- Stage 10 status: NOT READY

### Files (all new; no existing file is changed)
- `src/model_discovery/__init__.py`
- `src/model_discovery/__main__.py`
- `src/model_discovery/model_card.py`
- `src/model_discovery/hub_client.py`
- `src/model_discovery/local_source.py`
- `tests/test_model_discovery_card.py` (20 tests)
- `tests/test_model_discovery_client.py` (29 tests)
- `docs/model_discovery/README.md`
- `docs/checkpoints/phase-10-model-discovery-2026-12-10.md` (this file)

### Scope delivered
- `ModelCardRecord`: one normalised record per model from the Hub API or
  a local folder (task / pipeline tag, modality, architectures, model
  type, license text and its source, base models, datasets, languages,
  tags, gated status, private / disabled, downloads, likes, dates, files
  with sizes and weight formats, commit sha, hardware estimate, local
  availability, warnings). Round-trips through JSON.
- `competition_status` is always `UNKNOWN` with a note that UNKNOWN is
  not permission; `is_usable_for_competition` is False. The policy is
  NOT implemented (Phase 10.4).
- `HubDiscoveryClient`: search (`GET /api/models`) and model info with
  files (`GET /api/models/<id>[/revision/<rev>]?blobs=true`), standard
  library `urllib`, no new dependency, huggingface_hub not used.
- Offline by default; on-disk JSON cache (24 h, expired entries used
  offline or on network errors, with a warning); request, timeout, and
  response-size limits; HTTPS only; metadata paths only; weight
  download refused.
- Privacy guard: only validated pipeline tag, modality, short keywords,
  author, library, sort, and limit can be sent; paths, URLs, e-mail
  addresses, and free text are refused before the network or the cache.
  No token, no user name.
- Project task names map to Hub pipeline tags per modality (for example
  image + classification -> image-classification; multimodal +
  classification -> two queries).
- `LocalModelSource`: read-only scan of Hugging Face cache snapshots and
  plain model folders; README front matter, config.json, file sizes,
  safetensors header parameter count; hub results are marked
  `weights_available_locally` when the same repo (and sha) is on disk.
- CLI `python -m src.model_discovery search | info | local`,
  offline unless `--online`, `--output` writes only a new file.

### Container verification (not the project machine)
- Environment: Linux container, Python 3.13, pandas / NumPy / Pillow /
  SciPy / scikit-learn / matplotlib / seaborn / CatBoost / LightGBM /
  XGBoost installed, no PyTorch.
- New tests:
  `python -m unittest tests.test_model_discovery_card tests.test_model_discovery_client`
  -> 49 tests, `OK`.
- Full discovery on a copy of the project files: 1863 tests run,
  skipped 56, 7 errors, all `No module named 'torch'` in the torch-based
  Stage 5 vision test modules. No failure. This is NOT the official
  project regression.

### What could not be run in the container
- PowerShell: the installer `install_phase10_1_model_discovery.ps1` was
  generated and its embedded SHA-256 values were computed with Python,
  but the script itself has not been executed.
- Network: huggingface.co is blocked in the container. The client was
  only tested against mocked responses; no real Hub request was made.
  The response fields used (`id`, `sha`, `pipeline_tag`, `tags`,
  `cardData`, `config`, `siblings`, `safetensors`, `gated`, `downloads`,
  `likes`, `createdAt`, `lastModified`, `library_name`) and the query
  parameters (`search`, `pipeline_tag`, `author`, `filter`, `sort`,
  `direction`, `limit`, `full`, `config`, `blobs`) follow the public Hub
  API as known at delivery time; they were not checked live.
- Windows paths and a real Hugging Face cache folder on Windows (where
  the cache may hold file copies instead of symlinks).

### Project machine regression
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: TODO
- Skipped: TODO
- Result line: TODO
- Duration: TODO
- Phase 10.1 status: TODO

### Optional live check (needs network; not part of the regression)
- `.\.venv\Scripts\python.exe -m src.model_discovery search --task image-classification --online --limit 5`
- Result: TODO (record count, warnings, whether `license`, `sha`,
  `siblings`, and `safetensors` were filled)

### Backup
- Backup directory: TODO

### Known Limitations
- No ranking: search results keep the Hub order (by downloads by
  default). Relevance ranking is Phase 10.2.
- License text is stored as published and not interpreted; "other",
  custom, and missing licenses are not judged. Phase 10.3.
- No competition policy. Every record is UNKNOWN, which must be treated
  as "not allowed". Phase 10.4.
- Hardware estimate is weights x 1.2 only (no activations, batch, or
  sequence length), confidence low; no comparison with the local
  machine. Phase 10.5.
- The Hub list endpoint may not return `siblings` sizes or `safetensors`
  counts for every model; then the estimate needs `get_model`, which
  costs one request per model.
- Gated and private models: no token is ever sent, so their metadata
  may be incomplete or refused (HTTP 401 / 403 is reported, not
  retried).
- Only the Hugging Face Hub and local folders are sources. Other
  permitted sources (for example torchvision / timm built-in weights or
  competition-provided models) are not covered yet.
- The README front matter parser handles a small YAML subset (scalars,
  inline lists, dash lists); nested mappings are skipped.
- Local plain folders have no revision, so they cannot be matched to a
  specific Hub commit.
- The cache lives in `cache/model_discovery/` in the repository; add it
  to `.gitignore` if the repository is versioned.
- Not wired into the agent tools or the orchestrator (Phase 10.6).
- Tests use mocked Hub responses and synthetic folders; they validate
  code paths, not the live API.

## Phase 10.2 - Task-Aware Discovery and Ranking (draft)

### Status
- Phase 10.2 status: DRAFT (COMPLETE only after the full regression
  passes on the project machine)
- Stage 10 status: NOT READY. Stage 9 is not READY either; ROADMAP.md
  is not changed.

### Files
- New: `src/model_discovery/task_profile.py`
- New: `src/model_discovery/ranking.py`
- New: `tests/test_model_discovery_ranking.py` (23 tests)
- Changed: `src/model_discovery/__init__.py` (Phase 10.2 exports)
- Changed: `src/model_discovery/__main__.py` (`discover` command)
- Changed: `docs/model_discovery/README.md` (Phase 10.2 section appended)
- Changed: this checkpoint (Phase 10.2 section appended)
- The installer also installs Phase 10.1 when it is not installed yet.

### Scope delivered
- `DiscoveryTaskProfile` from explicit values or a Stage 3-9 profile
  dict (generic values only; class names, columns, paths, and text are
  ignored). Project task names and Hub pipeline tags are accepted.
- `plan_queries`: pipeline tag queries plus up to 3 architecture family
  keyword queries chosen by modality, task, data size, and language;
  related pipeline tags for partial task matches. Language, counts, and
  class names are never sent.
- `rank_models` / `score_record`: transparent weighted components (task,
  family, size vs memory budget and data size, popularity, recency,
  metadata completeness, language, local weights), reasons and flags
  per model, exclusions with reasons, deterministic order.
- `discover_for_task`: plan, query (online, cache, or offline), merge
  with local models, de-duplicate, rank; JSON report with a disclaimer
  that ranking is not permission.
- CLI: `python -m src.model_discovery discover ...` (`--plan-only` sends
  nothing; offline unless `--online`).

### Container verification (not the project machine)
- `python -m unittest tests.test_model_discovery_card tests.test_model_discovery_client tests.test_model_discovery_ranking`
  -> 72 tests, `OK`.
- Full discovery on a copy of the project files: 1886 tests run,
  skipped 56, 7 errors, all `No module named 'torch'` (torch-based
  Stage 5 vision test modules). No failure. NOT the official regression.
- Not run in the container: PowerShell (the installer was generated and
  its SHA-256 values computed with Python, not executed) and any real
  Hub request (huggingface.co is blocked; mocked responses only).

### Project machine regression
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: TODO
- Skipped: TODO
- Result line: TODO
- Duration: TODO
- Phase 10.2 status: TODO

### Backup
- Backup directory: TODO

### Known Limitations
- Weights and family tables are hand-set heuristics, not learned or
  validated on real competitions; check the reasons before relying on
  an order.
- Family detection is substring matching on repo id, model type, and
  architectures; unusual names can be missed or mis-assigned.
- The Hub `search` parameter matches repository names, so family
  queries miss models whose names do not contain the family.
- Size uses the Phase 10.1 estimate (weights x 1.2); search results
  often lack sizes, so many models get the neutral "size unknown"
  score unless `get_model` is called for them.
- Popularity favours old, widely used models; recency uses
  `lastModified`, which also changes on README edits.
- No license interpretation (Phase 10.3), no competition policy
  (Phase 10.4, every model stays UNKNOWN), no hardware fit check
  (Phase 10.5), no agent tool or orchestrator command (Phase 10.6).
- Tests use mocked Hub responses; the ranking has not been checked
  against live Hub data.

## Phase 10.3 - License and Metadata Review (draft)

### Status
- Phase 10.3 status: DRAFT (COMPLETE only after the full regression
  passes on the project machine)
- Stage 10 status: NOT READY. ROADMAP.md is not changed.

### Files
- New: `src/model_discovery/license_review.py`
- New: `tests/test_model_discovery_license.py` (19 tests)
- Changed: `src/model_discovery/__init__.py` (Phase 10.3 exports)
- Changed: `src/model_discovery/__main__.py` (`assess` command)
- Changed: `docs/model_discovery/README.md` (Phase 10.3 section appended)
- Changed: this checkpoint (Phase 10.3 section appended)

### Scope delivered
- Heuristic license classification from a fixed table of Hugging Face
  license identifiers: permissive, weak_copyleft, copyleft,
  non_commercial, use_restricted, custom, unknown; commercial-use hint
  (allowed / conditional / not_allowed / unknown), attribution,
  share-alike, use restrictions; name hints for custom licenses; several
  licenses -> most restrictive; per-license detail and notes.
- Metadata review: gated terms flag, base-model lineage with a flag for
  a more restrictive base, dataset list, model-card completeness and
  missing fields, flags per model, summary per category.
- `assess` CLI for repo ids or a discover / search / info JSON; offline
  by default.
- Ranking (Phase 10.2) is unchanged; the review is a separate report.
- Every review keeps `competition_status = UNKNOWN` and carries a
  "not legal advice" disclaimer.

### Container verification (not the project machine)
- `python -m unittest tests.test_model_discovery_card tests.test_model_discovery_client tests.test_model_discovery_ranking tests.test_model_discovery_license`
  -> 91 tests, `OK`.
- Full discovery on a copy of the project files: 1905 tests run,
  skipped 56, 7 errors, all `No module named 'torch'` (torch-based
  Stage 5 vision test modules). No failure. NOT the official regression.
- Not run in the container: PowerShell (the paste installer was
  generated with Python; its data was decompressed and checked with
  Python, but the script was not executed) and any real Hub request
  (huggingface.co is blocked; mocked responses only).

### Project machine regression
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: TODO
- Skipped: TODO
- Result line: TODO
- Duration: TODO
- Phase 10.3 status: TODO

### Backup
- Backup directory: TODO

### Known Limitations
- Not legal advice. Categories and commercial-use hints come from a
  hand-made table and simplify real license terms (for example
  attribution details, patent clauses, user-count thresholds, regional
  terms, acceptable-use policies).
- Only the identifier on the model card is used; the LICENSE file and
  card text are not read, so a wrong or outdated identifier gives a
  wrong category.
- The table covers Hugging Face identifiers known at delivery time; new
  identifiers become `custom`. Name hints are simple word matches.
- Several identifiers are treated conservatively (most restrictive), even
  when the card offers a choice.
- Gated-access terms are only flagged, not read.
- Lineage only checks direct base models, and only when their records
  are available (same result list, cache, or online lookup).
- Dataset licenses are not checked; datasets are only listed.
- Competition policy is not evaluated (Phase 10.4); every model stays
  UNKNOWN.
- Tests use mocked Hub responses and synthetic records.
