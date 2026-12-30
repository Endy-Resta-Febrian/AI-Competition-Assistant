"""Read-only Hugging Face Hub discovery client (Stage 10, Phase 10.1).

Safety defaults
---------------
* Network is OFF by default (``allow_network=False``). Then only the
  on-disk cache and local model folders are used. The project is
  local-first (``config/app.json``: cloud fallback disabled), so going
  online is an explicit choice per call site or ``--online`` on the CLI.
* Weights are never downloaded. The client only builds metadata URLs
  under ``<endpoint>/api/models``; any other URL is refused. Weights that
  are already on this machine are found by ``LocalModelSource``
  ("local weights only").
* Queries carry only task and modality keywords. Keywords are checked
  against a strict pattern (lowercase words, no paths, URLs, e-mail
  addresses, or long free text), so no project data, file names, or
  dataset content can be sent. No token or user name is sent; the
  User-Agent is a generic client name.
* Responses are size-limited and parsed as JSON only.

Competition policy (ALLOWED / PROHIBITED / RESTRICTED / UNKNOWN) is not
evaluated here; every record carries ``competition_status = UNKNOWN``,
and UNKNOWN is never permission.

The Hub REST endpoints used are ``GET /api/models`` (search) and
``GET /api/models/<repo_id>[/revision/<revision>]`` (model info).
huggingface_hub is NOT required; the standard library ``urllib`` is
used, and tests inject a fake transport.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from src.model_discovery.model_card import (
    MODALITIES,
    PHASE,
    PIPELINE_TAG_MODALITY,
    ModelCardError,
    ModelCardRecord,
    normalize_hub_model,
    utc_now_iso,
)

DEFAULT_ENDPOINT = "https://huggingface.co"
DEFAULT_USER_AGENT = "ai-competition-assistant-model-discovery/" + PHASE
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "model_discovery"
DEFAULT_TTL_SECONDS = 24 * 3600
DEFAULT_TIMEOUT_SECONDS = 20
MAX_RESPONSE_BYTES = 20 * 1024 * 1024
# Answers worth asking again: too many requests, and errors that pass by themselves.
RETRY_STATUSES = (429, 500, 502, 503, 504)
RETRY_WAITS = (2, 5, 15, 30)
MAX_RETRY_WAIT_SECONDS = 310  # the Hub counts requests in windows of five minutes
# Fields asked for in a search. The size (safetensors) is only sent when it is named.
SEARCH_FIELDS = ("author", "cardData", "config", "createdAt", "disabled", "downloads", "gated", "lastModified",
                 "library_name", "likes", "pipeline_tag", "private", "safetensors", "sha", "siblings", "tags")
MAX_LIMIT = 100
MAX_KEYWORDS = 5
SORT_FIELDS = ("downloads", "likes", "lastModified", "createdAt", "trendingScore")
LIBRARIES = (
    "transformers", "timm", "sentence-transformers", "diffusers", "open_clip",
    "torchvision", "pytorch", "safetensors", "onnx", "keras", "tensorflow",
    "speechbrain", "espnet", "nemo", "ultralytics", "fastai", "scikit-learn",
    "spacy", "flair", "peft", "gguf", "setfit",
)

KEYWORD_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._+-]{0,30}(?: [a-z0-9][a-z0-9._+-]{0,30}){0,2}$")
AUTHOR_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
REPO_PART = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
REPO_ID_PATTERN = re.compile(rf"^(?:{REPO_PART}/)?{REPO_PART}$")
REVISION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")

# Project task names (Stages 4-9) -> Hub pipeline tags, per modality.
TASK_ALIASES = {
    ("image", "classification"): ("image-classification",),
    ("image", "detection"): ("object-detection",),
    ("image", "object_detection"): ("object-detection",),
    ("image", "segmentation"): ("image-segmentation",),
    ("image", "feature_extraction"): ("image-feature-extraction",),
    ("text", "classification"): ("text-classification",),
    ("text", "ner"): ("token-classification",),
    ("text", "token_classification"): ("token-classification",),
    ("text", "regression"): ("text-classification",),
    ("text", "feature_extraction"): ("feature-extraction", "sentence-similarity"),
    ("audio", "classification"): ("audio-classification",),
    ("audio", "asr"): ("automatic-speech-recognition",),
    ("audio", "speech_recognition"): ("automatic-speech-recognition",),
    ("video", "classification"): ("video-classification",),
    ("tabular", "classification"): ("tabular-classification",),
    ("tabular", "regression"): ("tabular-regression",),
    ("tabular", "forecasting"): ("time-series-forecasting",),
    ("multimodal", "classification"): ("zero-shot-image-classification", "image-text-to-text"),
    ("multimodal", "vqa"): ("visual-question-answering",),
    ("multimodal", "captioning"): ("image-to-text",),
}


class DiscoveryError(RuntimeError):
    """Base error of the discovery client."""


class DiscoveryQueryError(DiscoveryError, ValueError):
    """The query is not allowed (privacy guard or invalid value)."""


class DiscoveryOfflineError(DiscoveryError):
    """Network is disabled and the cache has no answer."""


class DiscoveryNetworkError(DiscoveryError):
    """The Hub could not be reached or answered with an error."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class ModelNotFoundError(DiscoveryError):
    """The Hub answered 404 for a model or revision."""


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

def resolve_pipeline_tags(task=None, modality=None):
    """Return the Hub pipeline tags for a task (Hub tag or project alias)."""
    if task is None:
        return ()
    task_text = str(task).strip().lower()
    if task_text in PIPELINE_TAG_MODALITY:
        tag_modality = PIPELINE_TAG_MODALITY[task_text]
        if modality and modality != tag_modality and tag_modality != "multimodal":
            raise DiscoveryQueryError(
                f"task {task_text!r} is a {tag_modality} task, not {modality}")
        return (task_text,)
    alias = task_text.replace("-", "_").replace(" ", "_")
    if modality is None:
        raise DiscoveryQueryError(
            f"task {task_text!r} is not a Hub pipeline tag; give a modality to map it")
    tags = TASK_ALIASES.get((modality, alias))
    if not tags:
        raise DiscoveryQueryError(f"no Hub pipeline tag for task {task_text!r} with modality {modality!r}")
    return tags


def validate_keyword(keyword):
    text = str(keyword).strip().lower()
    if not KEYWORD_PATTERN.match(text):
        raise DiscoveryQueryError(
            "keywords must be short task/architecture words "
            "(a-z, 0-9, '.', '_', '+', '-', up to 3 words); "
            f"refused: {str(keyword)[:40]!r}")
    return text


def validate_repo_id(repo_id):
    text = str(repo_id).strip()
    if not REPO_ID_PATTERN.match(text) or ".." in text or "--" in text:
        raise DiscoveryQueryError(f"invalid repo id: {text[:100]!r}")
    return text


def validate_revision(revision):
    if revision is None:
        return None
    text = str(revision).strip()
    if not REVISION_PATTERN.match(text) or ".." in text or "//" in text:
        raise DiscoveryQueryError(f"invalid revision: {text[:60]!r}")
    return text


@dataclass(frozen=True)
class DiscoveryQuery:
    """A validated search. Only these fields can reach the Hub."""

    pipeline_tag: str | None = None
    modality: str | None = None
    keywords: tuple = ()
    author: str | None = None
    library: str | None = None
    sort: str = "downloads"
    limit: int = 20

    def to_params(self):
        params = []
        if self.keywords:
            params.append(("search", " ".join(self.keywords)))
        if self.pipeline_tag:
            params.append(("pipeline_tag", self.pipeline_tag))
        if self.author:
            params.append(("author", self.author))
        if self.library:
            params.append(("filter", self.library))
        params.extend([("sort", self.sort), ("direction", "-1"), ("limit", str(self.limit))])
        params.extend(("expand[]", name) for name in SEARCH_FIELDS)
        return params

    def to_dict(self):
        return {"pipeline_tag": self.pipeline_tag, "modality": self.modality,
                "keywords": list(self.keywords), "author": self.author,
                "library": self.library, "sort": self.sort, "limit": self.limit}


def build_queries(task=None, modality=None, keywords=(), author=None, library=None,
                  sort="downloads", limit=20):
    """Validate the inputs and return one ``DiscoveryQuery`` per pipeline tag."""
    if modality is not None:
        modality = str(modality).strip().lower()
        if modality not in MODALITIES:
            raise DiscoveryQueryError(f"unknown modality {modality!r}; use one of {MODALITIES}")
    if isinstance(keywords, str):
        keywords = [keywords]
    keywords = tuple(dict.fromkeys(validate_keyword(k) for k in keywords or ()))
    if len(keywords) > MAX_KEYWORDS:
        raise DiscoveryQueryError(f"at most {MAX_KEYWORDS} keywords")
    if author is not None and not AUTHOR_PATTERN.match(str(author)):
        raise DiscoveryQueryError(f"invalid author: {str(author)[:40]!r}")
    if library is not None:
        library = str(library).strip().lower()
        if library not in LIBRARIES:
            raise DiscoveryQueryError(f"unknown library {library!r}; use one of {LIBRARIES}")
    if sort not in SORT_FIELDS:
        raise DiscoveryQueryError(f"sort must be one of {SORT_FIELDS}")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise DiscoveryQueryError(f"limit must be an integer from 1 to {MAX_LIMIT}")
    tags = resolve_pipeline_tags(task, modality)
    if not tags and not keywords and author is None:
        raise DiscoveryQueryError("give a task, a keyword, or an author")
    if not tags:
        tags = (None,)
    return tuple(DiscoveryQuery(pipeline_tag=t, modality=modality or (PIPELINE_TAG_MODALITY.get(t) if t else None),
                                keywords=keywords, author=author, library=library,
                                sort=sort, limit=limit) for t in tags)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class DiscoveryCache:
    """JSON file cache of metadata responses (one file per request)."""

    def __init__(self, directory, ttl_seconds=DEFAULT_TTL_SECONDS, clock=time.time):
        self.directory = Path(directory)
        self.ttl_seconds = int(ttl_seconds)
        self.clock = clock

    @staticmethod
    def key_for(endpoint, path, params):
        material = json.dumps([endpoint.rstrip("/"), path, sorted(params)], sort_keys=True)
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _path(self, key):
        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("bad cache key")
        return self.directory / f"{key}.json"

    def get(self, key, allow_stale=False):
        """Return (payload, stored_at, stale) or None."""
        path = self._path(key)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            stored_at = float(entry["stored_at"])
            payload = entry["payload"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        stale = self.clock() - stored_at > self.ttl_seconds
        if stale and not allow_stale:
            return None
        return payload, stored_at, stale

    def put(self, key, payload, request_path, params):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        entry = {"stored_at": self.clock(), "request_path": request_path,
                 "params": [list(p) for p in params], "phase": PHASE, "payload": payload}
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)

    def clear(self):
        removed = 0
        if self.directory.is_dir():
            for path in self.directory.glob("*.json"):
                if re.fullmatch(r"[0-9a-f]{64}\.json", path.name):
                    path.unlink()
                    removed += 1
        return removed


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

def urllib_transport(url, headers, timeout):
    """Default transport: GET with urllib. Returns (status, body bytes, headers)."""
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (https only)
            body = response.read(MAX_RESPONSE_BYTES + 1)
            return response.status, body, dict(response.headers)
    except urllib.error.HTTPError as error:
        return error.code, b"", dict(error.headers or {})
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise DiscoveryNetworkError(f"cannot reach the Hub: {error}") from error


def retry_wait(headers, attempt):
    """Seconds to wait before asking again: what the Hub says, else 2, 5, 15, 30."""
    values = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    after = values.get("retry-after", "").strip()
    window = re.search(r"\br=0\b.*?\bt=(\d+)", values.get("ratelimit", ""))
    if after.isdigit():
        return int(after) + 1
    if window:
        return int(window.group(1)) + 1
    return RETRY_WAITS[attempt]


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DiscoveryConfig:
    allow_network: bool = False
    endpoint: str = DEFAULT_ENDPOINT
    cache_dir: str | os.PathLike = DEFAULT_CACHE_DIR
    use_cache: bool = True
    cache_ttl_seconds: int = DEFAULT_TTL_SECONDS
    use_stale_cache_on_error: bool = True
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_requests: int = 60
    user_agent: str = DEFAULT_USER_AGENT
    download_weights: bool = False

    def __post_init__(self):
        if self.download_weights:
            raise DiscoveryError("Phase 10.1 never downloads weights (download_weights must be False)")
        parsed = urllib.parse.urlparse(self.endpoint)
        local = parsed.hostname in ("localhost", "127.0.0.1")
        if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
            raise DiscoveryError("endpoint must use https (http only for localhost)")
        if parsed.path not in ("", "/") or parsed.query or parsed.username or parsed.password:
            raise DiscoveryError("endpoint must be a bare host URL, e.g. https://huggingface.co")
        if self.max_requests < 1:
            raise DiscoveryError("max_requests must be >= 1")


@dataclass
class DiscoveryResult:
    records: list = field(default_factory=list)
    queries: list = field(default_factory=list)
    origin: dict = field(default_factory=dict)  # pipeline tag -> network|cache|stale_cache|none
    warnings: list = field(default_factory=list)
    network_used: bool = False
    retrieved_at: str = field(default_factory=utc_now_iso)

    def to_dict(self):
        return {"phase": PHASE, "retrieved_at": self.retrieved_at, "network_used": self.network_used,
                "queries": [q.to_dict() for q in self.queries], "origin": dict(self.origin),
                "warnings": list(self.warnings), "record_count": len(self.records),
                "records": [r.to_dict() for r in self.records]}


class HubDiscoveryClient:
    """Read-only metadata client with cache and offline mode."""

    def __init__(self, config=None, transport=None, cache=None, local_source=None, sleep=time.sleep):
        self.config = config or DiscoveryConfig()
        self.transport = transport or urllib_transport
        self.sleep = sleep
        if cache is None and self.config.use_cache:
            cache = DiscoveryCache(self.config.cache_dir, self.config.cache_ttl_seconds)
        self.cache = cache if self.config.use_cache else None
        self.local_source = local_source
        self.request_count = 0
        self.requested_urls = []

    # -- low level ---------------------------------------------------------
    def _url(self, path, params):
        if not path.startswith("/api/models"):
            raise DiscoveryError(f"refused non-metadata path: {path}")
        url = self.config.endpoint.rstrip("/") + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        return url

    def _request(self, url, patient=True):
        """(status, body) of one GET, asked again when the Hub is busy and ``patient``."""
        headers = {"Accept": "application/json", "User-Agent": self.config.user_agent}
        waited = 0
        for attempt in range(len(RETRY_WAITS) + 1):
            if attempt and self.request_count >= self.config.max_requests:
                break
            self.request_count += 1
            self.requested_urls.append(url)
            status, body, *rest = self.transport(url, headers, self.config.timeout_seconds)
            if not patient or status not in RETRY_STATUSES or attempt == len(RETRY_WAITS):
                break
            wait = retry_wait(rest[0] if rest else None, attempt)
            if waited + wait > MAX_RETRY_WAIT_SECONDS:
                break
            waited += wait
            print(f"The Hub answered HTTP {status}; asking again in {wait} s ...", file=sys.stderr, flush=True)
            self.sleep(wait)
        return status, body

    def _fetch_json(self, path, params):
        """Return (payload, origin, warnings). origin: network|cache|stale_cache."""
        warnings = []
        key = DiscoveryCache.key_for(self.config.endpoint, path, params)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return hit[0], "cache", warnings
        if not self.config.allow_network:
            if self.cache is not None:
                hit = self.cache.get(key, allow_stale=True)
                if hit is not None:
                    warnings.append(f"offline: using cache older than {self.config.cache_ttl_seconds} s")
                    return hit[0], "stale_cache", warnings
            raise DiscoveryOfflineError(
                "network is disabled (offline / local-only mode) and the cache has no entry; "
                "enable allow_network to query the Hub")
        if self.request_count >= self.config.max_requests:
            raise DiscoveryError(f"request limit reached ({self.config.max_requests})")
        url = self._url(path, params)
        # An older answer in the cache is good enough when the Hub is busy.
        old = self.cache is not None and self.config.use_stale_cache_on_error \
            and self.cache.get(key, allow_stale=True) is not None
        try:
            status, body = self._request(url, patient=not old)
            if status == 404:
                raise ModelNotFoundError(f"not found on the Hub: {path}")
            if status in (401, 403):
                raise DiscoveryNetworkError(
                    f"HTTP {status}: access denied (private or gated metadata; no token is sent)", status)
            if status != 200:
                busy = " (too many requests; try again in five minutes)" if status == 429 else ""
                raise DiscoveryNetworkError(f"HTTP {status} from the Hub{busy}", status)
            if body is None or len(body) > MAX_RESPONSE_BYTES:
                raise DiscoveryNetworkError("response too large or empty")
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as error:
                raise DiscoveryNetworkError(f"response is not JSON: {error}") from error
        except DiscoveryNetworkError as error:
            if self.cache is not None and self.config.use_stale_cache_on_error:
                hit = self.cache.get(key, allow_stale=True)
                if hit is not None:
                    warnings.append(f"network error ({error}); using cached response")
                    return hit[0], "stale_cache", warnings
            raise
        if self.cache is not None:
            self.cache.put(key, payload, path, params)
        return payload, "network", warnings

    # -- public ------------------------------------------------------------
    def search(self, task=None, modality=None, keywords=(), author=None, library=None,
               sort="downloads", limit=20, include_local=True):
        """Search the Hub (or cache) and local folders; returns ``DiscoveryResult``.

        Queries are validated by ``build_queries`` first, so a refused
        keyword never reaches the network or the cache.
        """
        queries = build_queries(task, modality, keywords, author, library, sort, limit)
        result = DiscoveryResult(queries=list(queries))
        seen = set()
        for query in queries:
            label = query.pipeline_tag or "(no task)"
            try:
                payload, origin, warnings = self._fetch_json("/api/models", query.to_params())
            except DiscoveryOfflineError as error:
                result.origin[label] = "none"
                result.warnings.append(f"{label}: {error}")
                continue
            except ModelNotFoundError as error:
                result.origin[label] = "none"
                result.warnings.append(f"{label}: {error}")
                continue
            result.origin[label] = origin
            result.network_used = result.network_used or origin == "network"
            result.warnings.extend(f"{label}: {w}" for w in warnings)
            if not isinstance(payload, list):
                result.warnings.append(f"{label}: unexpected search response (not a list)")
                continue
            for item in payload:
                try:
                    record = normalize_hub_model(item, retrieved_at=result.retrieved_at,
                                                 from_cache=origin != "network",
                                                 endpoint=self.config.endpoint)
                except ModelCardError as error:
                    result.warnings.append(f"{label}: skipped malformed entry ({error})")
                    continue
                if record.repo_id.lower() not in seen:
                    seen.add(record.repo_id.lower())
                    result.records.append(record)
        if include_local and self.local_source is not None:
            self._merge_local(result, queries)
        return result

    def _merge_local(self, result, queries):
        from src.model_discovery.local_source import mark_local_availability

        local_records, warnings = self.local_source.scan()
        result.warnings.extend(f"local: {w}" for w in warnings)
        result.records = mark_local_availability(result.records, local_records)
        known = {r.repo_id.lower() for r in result.records}
        for local in local_records:
            if local.repo_id.lower() in known:
                continue
            if any(_local_matches(local, q) for q in queries):
                result.records.append(local)
                known.add(local.repo_id.lower())

    def get_model(self, repo_id, revision=None, files_metadata=True):
        """Return a ``ModelCardRecord`` with files and sizes for one model."""
        repo_id = validate_repo_id(repo_id)
        revision = validate_revision(revision)
        path = "/api/models/" + repo_id
        if revision is not None:
            path += "/revision/" + urllib.parse.quote(revision, safe="")
        params = [("blobs", "true")] if files_metadata else []
        payload, origin, warnings = self._fetch_json(path, params)
        record = normalize_hub_model(payload, requested_revision=revision,
                                     from_cache=origin != "network", endpoint=self.config.endpoint)
        if record.repo_id.lower() != repo_id.lower():
            warnings.append(f"Hub answered with {record.repo_id} for {repo_id} (renamed or redirected)")
        if revision and record.revision and len(revision) == 40 and record.revision != revision:
            warnings.append(f"requested commit {revision} but Hub returned {record.revision}")
        if warnings:
            values = {k: getattr(record, k) for k in record.__dataclass_fields__}
            values["warnings"] = record.warnings + tuple(warnings)
            record = ModelCardRecord(**values)
        if self.local_source is not None:
            from src.model_discovery.local_source import mark_local_availability

            local_records, _ = self.local_source.scan()
            record = mark_local_availability([record], local_records)[0]
        return record


def _local_matches(record, query):
    if query.pipeline_tag and record.pipeline_tag != query.pipeline_tag:
        return False
    if query.author and (record.author or "").lower() != query.author.lower():
        return False
    if query.library and (record.library_name or "").lower() != query.library:
        return False
    if query.keywords:
        haystack = " ".join([record.repo_id, record.model_type or "", *record.architectures,
                             *record.tags]).lower()
        if not all(k in haystack for k in query.keywords):
            return False
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _write_output(data, output):
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if output is None:
        print(text)
        return
    path = Path(output)
    if path.exists():
        raise SystemExit(f"output exists, not overwritten: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"written: {path}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.model_discovery",
        description="Phase 10.1 read-only model discovery (metadata only, no weight download). "
                    "Offline by default; add --online to query the Hugging Face Hub.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--online", action="store_true", help="allow network requests to the Hub")
        p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
        p.add_argument("--no-cache", action="store_true")
        p.add_argument("--local-root", action="append", default=[],
                       help="folder with local model weights (repeatable)")
        p.add_argument("--output", help="write JSON to this NEW file instead of stdout")

    search = sub.add_parser("search", help="search models by task / modality / keywords")
    search.add_argument("--task")
    search.add_argument("--modality", choices=MODALITIES)
    search.add_argument("--keyword", action="append", default=[])
    search.add_argument("--author")
    search.add_argument("--library")
    search.add_argument("--sort", default="downloads", choices=SORT_FIELDS)
    search.add_argument("--limit", type=int, default=20)
    common(search)

    info = sub.add_parser("info", help="model info with files and revision")
    info.add_argument("repo_id")
    info.add_argument("--revision")
    common(info)

    local = sub.add_parser("local", help="list models already on this machine")
    local.add_argument("--local-root", action="append", required=True)
    local.add_argument("--output")
    return parser


def main(argv=None, transport=None):
    args = build_parser().parse_args(argv)
    from src.model_discovery.local_source import LocalModelSource

    if args.command == "local":
        records, warnings = LocalModelSource(args.local_root).scan()
        _write_output({"phase": PHASE, "warnings": warnings,
                       "records": [r.to_dict() for r in records]}, args.output)
        return 0
    config = DiscoveryConfig(allow_network=args.online, cache_dir=args.cache_dir,
                             use_cache=not args.no_cache)
    local_source = LocalModelSource(args.local_root) if args.local_root else None
    client = HubDiscoveryClient(config, transport=transport, local_source=local_source)
    try:
        if args.command == "search":
            result = client.search(args.task, args.modality, args.keyword, args.author,
                                   args.library, args.sort, args.limit)
            _write_output(result.to_dict(), args.output)
        else:
            record = client.get_model(args.repo_id, args.revision)
            _write_output({"phase": PHASE, "record": record.to_dict()}, args.output)
    except DiscoveryError as error:
        print(f"Discovery error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
