"""Switch the LM Studio model per task (agent, code, vision, embedding).

All model ids live in ``config/models.json`` as task profiles. Before a task
runs, :class:`ModelSwitcher` makes sure the profile's model is loaded and that
other big models are unloaded first, because the GPU (6 GB VRAM) only holds
one of them at a time.

How models are loaded and unloaded:

1. LM Studio REST API (``GET /api/v1/models``, ``POST /api/v1/models/load``,
   ``POST /api/v1/models/unload``), on the same localhost server as the chat
   API. Embedding models and ``keep_loaded`` profiles are never unloaded.
2. Fallback for older LM Studio versions without that API: the ``lms`` CLI
   (``lms unload --all`` then ``lms load MODEL``).

Only localhost endpoints are accepted (same check as the chat clients).

CLI::

    python -m src.router.model_manager status
    python -m src.router.model_manager use vision
    python -m src.router.model_manager unload
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.router.factory import validate_local_base_url

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_CONFIG_PATH = PROJECT_ROOT / "config" / "models.json"

TASKS = ("agent", "code", "vision", "embedding")

# Which app.json section each profile feeds (when models.json exists).
APP_SECTIONS = {"code": "llm", "agent": "agent"}


class ModelSwitchError(RuntimeError):
    """A model could not be loaded or unloaded."""


class RestApiUnavailable(ModelSwitchError):
    """The LM Studio server answers, but has no /api/v1 model API."""


# ---------------------------------------------------------------- config
def _positive_int(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer or null.")
    return value


def _gpu_setting(value, name):
    """null (LM Studio decides), "max", "off", or a fraction 0-1 (lms --gpu)."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("max", "off"):
        return value.strip().lower()
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be null, \"max\", \"off\" or a number from 0 to 1.")
    return float(value)


def validate_models_config(raw):
    """Return a normalized copy of a models.json object, or raise ValueError."""
    if not isinstance(raw, dict):
        raise ValueError("models.json must be a JSON object.")

    provider = raw.get("provider", "lm_studio")
    if provider != "lm_studio":
        raise ValueError("models.json: only provider 'lm_studio' is supported.")

    base_url = validate_local_base_url(raw.get("base_url", "http://localhost:1234/v1"))

    auto_switch = raw.get("auto_switch", True)
    if not isinstance(auto_switch, bool):
        raise ValueError("models.json: auto_switch must be true or false.")

    timeout = raw.get("timeout_seconds", 300)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 5 <= timeout <= 3600:
        raise ValueError("models.json: timeout_seconds must be between 5 and 3600.")

    use_cli_fallback = raw.get("use_cli_fallback", True)
    if not isinstance(use_cli_fallback, bool):
        raise ValueError("models.json: use_cli_fallback must be true or false.")

    profiles_raw = raw.get("profiles")
    if not isinstance(profiles_raw, dict) or not profiles_raw:
        raise ValueError("models.json: 'profiles' must be a non-empty object.")

    profiles = {}
    for task, profile in profiles_raw.items():
        if task.startswith("_"):
            continue
        if not isinstance(profile, dict):
            raise ValueError(f"models.json: profile '{task}' must be an object.")
        model = profile.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"models.json: profile '{task}' needs a non-empty 'model'.")
        keep_loaded = profile.get("keep_loaded", False)
        if not isinstance(keep_loaded, bool):
            raise ValueError(f"models.json: profile '{task}' keep_loaded must be true or false.")
        profiles[task] = {
            "model": model.strip(),
            "context_length": _positive_int(
                profile.get("context_length"), f"models.json: profile '{task}' context_length"),
            "gpu": _gpu_setting(profile.get("gpu"), f"models.json: profile '{task}' gpu"),
            "keep_loaded": keep_loaded,
            "description": str(profile.get("description", "")),
        }

    return {
        "provider": provider,
        "base_url": base_url,
        "auto_switch": auto_switch,
        "timeout_seconds": float(timeout),
        "use_cli_fallback": use_cli_fallback,
        "profiles": profiles,
    }


def load_models_config(path=None):
    """Return the validated models.json, or None when the file does not exist."""
    config_path = Path(path) if path is not None else MODELS_CONFIG_PATH
    if not config_path.exists():
        return None
    with config_path.open("r", encoding="utf-8-sig") as handle:
        return validate_models_config(json.load(handle))


def profile_model_id(task, path=None):
    """Model id of a task profile, or None (no models.json or no such profile)."""
    try:
        config = load_models_config(path)
    except (OSError, ValueError):
        return None
    if config is None or task not in config["profiles"]:
        return None
    return config["profiles"][task]["model"]


def apply_profiles_to_app_config(app_config, models_config):
    """Return a copy of app.json where llm/agent model ids come from the profiles."""
    result = dict(app_config)
    if not models_config:
        return result
    for task, section in APP_SECTIONS.items():
        profile = models_config["profiles"].get(task)
        if profile and isinstance(result.get(section), dict):
            updated = dict(result[section])
            updated["model"] = profile["model"]
            result[section] = updated
    return result


def management_root(base_url):
    """http://localhost:1235/v1 -> http://localhost:1235"""
    root = validate_local_base_url(base_url)
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root


# ---------------------------------------------------------------- LM Studio access
@dataclass
class LoadedInstance:
    model: str
    instance_id: str
    type: str


class LMStudioModelAPI:
    """Model management through the LM Studio REST API, with an ``lms`` fallback."""

    def __init__(self, base_url, timeout=300.0, use_cli_fallback=True,
                 opener=None, runner=None, lms_path=None):
        self.root = management_root(base_url)
        self.timeout = float(timeout)
        self.use_cli_fallback = use_cli_fallback
        self._opener = opener or urlopen
        self._runner = runner or subprocess.run
        self._lms_path = lms_path

    # ----- REST
    def _rest(self, method, endpoint, payload=None, timeout=None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(f"{self.root}/api/v1/{endpoint}", data=data, headers=headers, method=method)
        try:
            with self._opener(request, timeout=timeout or self.timeout) as response:
                body = response.read().decode("utf-8")
                return json.loads(body) if body.strip() else {}
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            if error.code in (404, 405):
                raise RestApiUnavailable(
                    f"LM Studio has no /api/v1/{endpoint} (HTTP {error.code}).") from error
            raise ModelSwitchError(f"LM Studio HTTP error {error.code}: {detail[:300]}") from error
        except URLError as error:
            raise ConnectionError(f"Cannot connect to LM Studio at {self.root}: {error}") from error

    def list_models(self):
        """All downloaded models (REST): list of dicts with key, type, loaded_instances."""
        result = self._rest("GET", "models", timeout=min(self.timeout, 30))
        models = result.get("models")
        if not isinstance(models, list):
            raise RestApiUnavailable("LM Studio /api/v1/models answered without a 'models' list.")
        return models

    def loaded_instances(self, models=None):
        models = self.list_models() if models is None else models
        loaded = []
        for entry in models:
            for instance in entry.get("loaded_instances") or []:
                loaded.append(LoadedInstance(
                    model=str(entry.get("key", "")),
                    instance_id=str(instance.get("id", entry.get("key", ""))),
                    type=str(entry.get("type", "llm")),
                ))
        return loaded

    def load(self, model, context_length=None):
        payload = {"model": model}
        if context_length:
            payload["context_length"] = int(context_length)
        return self._rest("POST", "models/load", payload)

    def unload(self, instance_id):
        return self._rest("POST", "models/unload", {"instance_id": instance_id}, timeout=min(self.timeout, 60))

    # ----- lms CLI fallback
    def _lms(self):
        path = self._lms_path or shutil.which("lms")
        if not path:
            raise ModelSwitchError(
                "LM Studio has no REST model API and the 'lms' command was not found. "
                "Update LM Studio, or load the model by hand.")
        return path

    def _run_lms(self, *args):
        command = [self._lms(), *args]
        completed = self._runner(command, capture_output=True, text=True, timeout=self.timeout)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise ModelSwitchError(f"'{' '.join(command[1:])}' failed: {detail[:300]}")
        return completed.stdout

    @staticmethod
    def _load_args(model, context_length=None, gpu=None):
        args = ["load", model, "--yes"]
        if context_length:
            args += ["--context-length", str(int(context_length))]
        if gpu is not None:
            args += ["--gpu", gpu if isinstance(gpu, str) else f"{gpu:g}"]
        return args

    def cli_load(self, model, context_length=None, gpu=None):
        """Load one model with lms (used for a GPU offload setting, which REST has no field for)."""
        self._run_lms(*self._load_args(model, context_length, gpu))

    def cli_switch(self, model, context_length=None, gpu=None):
        self._run_lms("unload", "--all")
        self._run_lms(*self._load_args(model, context_length, gpu))

    def cli_unload_all(self):
        self._run_lms("unload", "--all")


# ---------------------------------------------------------------- switching
@dataclass
class SwitchResult:
    task: str
    model: str
    action: str  # already_loaded | loaded | skipped | error
    unloaded: list = field(default_factory=list)
    seconds: float = 0.0
    message: str = ""

    @property
    def ok(self):
        return self.action in ("already_loaded", "loaded", "skipped")


class ModelSwitcher:
    def __init__(self, models_config, api=None, clock=time.monotonic):
        self.config = models_config
        self.api = api or LMStudioModelAPI(
            models_config["base_url"],
            timeout=models_config["timeout_seconds"],
            use_cli_fallback=models_config["use_cli_fallback"],
        )
        self._clock = clock
        self._cli_current = None  # model loaded by the CLI fallback in this process

    @classmethod
    def from_file(cls, path=None):
        config = load_models_config(path)
        return None if config is None else cls(config)

    @property
    def auto_switch(self):
        return self.config["auto_switch"]

    def profile(self, task):
        profile = self.config["profiles"].get(task)
        if profile is None:
            known = ", ".join(sorted(self.config["profiles"])) or "-"
            raise ValueError(f"Unknown task '{task}'. Profiles in models.json: {known}.")
        return profile

    def _protected_models(self):
        return {p["model"] for p in self.config["profiles"].values() if p["keep_loaded"]}

    def ensure(self, task, model_id=None):
        """Make sure the model for ``task`` is the one loaded. Never raises."""
        try:
            profile = self.profile(task)
        except ValueError as error:
            return SwitchResult(task, model_id or "", "error", message=str(error))
        model = model_id or profile["model"]
        started = self._clock()
        try:
            result = self._ensure_rest(task, model, profile)
        except RestApiUnavailable as error:
            if not self.api.use_cli_fallback:
                return SwitchResult(task, model, "error", message=str(error))
            try:
                result = self._ensure_cli(task, model, profile)
            except (ModelSwitchError, OSError, subprocess.SubprocessError) as cli_error:
                return SwitchResult(task, model, "error", message=str(cli_error))
        except (ConnectionError, ModelSwitchError, OSError, ValueError) as error:
            return SwitchResult(task, model, "error", message=str(error))
        result.seconds = round(self._clock() - started, 1)
        return result

    def _ensure_rest(self, task, model, profile):
        models = self.api.list_models()
        keys = {str(entry.get("key", "")) for entry in models}
        loaded = self.api.loaded_instances(models)
        target_loaded = any(item.model == model or item.instance_id == model for item in loaded)
        if not target_loaded and model not in keys:
            close = sorted(k for k in keys if model.split("/")[-1].lower()[:8] in k.lower())
            hint = f" Similar: {', '.join(close)}." if close else ""
            raise ModelSwitchError(
                f"Model '{model}' is not downloaded in LM Studio.{hint} "
                "Fix the id in config/models.json (see 'lms ls').")

        protected = self._protected_models() | {model}
        unloaded = []
        for item in loaded:
            if item.model in protected or item.instance_id in protected or item.type == "embedding":
                continue
            self.api.unload(item.instance_id)
            unloaded.append(item.instance_id)

        if target_loaded:
            return SwitchResult(task, model, "already_loaded", unloaded)
        own = model == profile["model"]
        context_length = profile["context_length"] if own else None
        gpu = profile.get("gpu") if own else None
        if gpu is not None:
            # REST load has no GPU offload field, so this load goes through lms.
            self.api.cli_load(model, context_length, gpu)
            return SwitchResult(task, model, "loaded", unloaded, message="(lms)")
        self.api.load(model, context_length)
        return SwitchResult(task, model, "loaded", unloaded)

    def _ensure_cli(self, task, model, profile):
        if self._cli_current == model:
            return SwitchResult(task, model, "already_loaded", message="(lms)")
        own = model == profile["model"]
        self.api.cli_switch(model, profile["context_length"] if own else None,
                            profile.get("gpu") if own else None)
        self._cli_current = model
        return SwitchResult(task, model, "loaded", ["(all, lms)"], message="(lms)")

    def unload_all(self):
        """Unload every model except embeddings and keep_loaded profiles. Returns unloaded ids."""
        try:
            loaded = self.api.loaded_instances()
        except RestApiUnavailable:
            self.api.cli_unload_all()
            self._cli_current = None
            return ["(all, lms)"]
        protected = self._protected_models()
        unloaded = []
        for item in loaded:
            if item.model in protected or item.type == "embedding":
                continue
            self.api.unload(item.instance_id)
            unloaded.append(item.instance_id)
        return unloaded

    def status(self):
        """Profiles plus what is loaded right now (loaded is None when unknown)."""
        report = {"auto_switch": self.auto_switch, "profiles": self.config["profiles"],
                  "loaded": None, "error": None}
        try:
            report["loaded"] = [item.__dict__ for item in self.api.loaded_instances()]
        except (ConnectionError, ModelSwitchError, OSError) as error:
            report["error"] = str(error)
        return report


def describe(result):
    """One line in Indonesian for the CLI."""
    if result.action == "already_loaded":
        text = f"[model] {result.task}: {result.model} sudah dimuat"
    elif result.action == "loaded":
        text = f"[model] {result.task}: memuat {result.model} ({result.seconds:.1f} dtk)"
    elif result.action == "skipped":
        text = f"[model] {result.task}: dilewati ({result.message})"
    else:
        return (f"[model] Gagal menyiapkan {result.model or result.task} untuk '{result.task}': "
                f"{result.message}")
    if result.unloaded:
        text += f"; dibongkar: {', '.join(result.unloaded)}"
    return text


def switch_for_task(task, model_id=None, path=None):
    """Used by scripts (e.g. vision label review). Returns a message; never raises."""
    try:
        switcher = ModelSwitcher.from_file(path)
    except (OSError, ValueError) as error:
        return f"[model] config/models.json tidak valid: {error}"
    if switcher is None:
        return "[model] config/models.json tidak ada; model tidak diganti otomatis."
    if not switcher.auto_switch:
        return "[model] auto_switch=false di config/models.json; model tidak diganti."
    return describe(switcher.ensure(task, model_id))


def format_status(report):
    lines = [f"Auto switch : {'aktif' if report['auto_switch'] else 'mati'}", "Profil:"]
    loaded_models = set()
    if report["loaded"] is not None:
        loaded_models = {item["model"] for item in report["loaded"]} | {
            item["instance_id"] for item in report["loaded"]}
    for task, profile in report["profiles"].items():
        flags = []
        if profile["model"] in loaded_models:
            flags.append("DIMUAT")
        if profile["keep_loaded"]:
            flags.append("keep_loaded")
        if profile["context_length"]:
            flags.append(f"ctx {profile['context_length']}")
        if profile.get("gpu") is not None:
            flags.append(f"gpu {profile['gpu']}")
        suffix = f"  [{', '.join(flags)}]" if flags else ""
        lines.append(f"  {task:<10} {profile['model']}{suffix}")
        if profile["description"]:
            lines.append(f"             {profile['description']}")
    if report["error"]:
        lines.append(f"Model dimuat: tidak diketahui ({report['error']})")
    elif not report["loaded"]:
        lines.append("Model dimuat: tidak ada")
    else:
        lines.append("Model dimuat:")
        for item in report["loaded"]:
            lines.append(f"  - {item['instance_id']} ({item['type']})")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.router.model_manager",
                                     description="Switch LM Studio models per task (config/models.json).")
    parser.add_argument("--config", default=None, help="path to models.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="show profiles and loaded models")
    use = sub.add_parser("use", help="load the model of a task (unloads the others)")
    use.add_argument("task")
    sub.add_parser("unload", help="unload all models except embeddings and keep_loaded")
    args = parser.parse_args(argv)

    try:
        switcher = ModelSwitcher.from_file(args.config)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if switcher is None:
        print("config/models.json not found.", file=sys.stderr)
        return 2

    if args.command == "status":
        print(format_status(switcher.status()))
        return 0
    if args.command == "use":
        result = switcher.ensure(args.task)
        print(describe(result))
        return 0 if result.ok else 1
    try:
        unloaded = switcher.unload_all()
    except (ConnectionError, ModelSwitchError, OSError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Dibongkar: {', '.join(unloaded) if unloaded else 'tidak ada'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
