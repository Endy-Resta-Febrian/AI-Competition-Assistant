"""Environment capture (Stage 15, Phase 15.1).

Records where a result was made: Python, the platform, the versions of
the libraries the project uses, the git commit of the code (when the
folder is a git checkout and git is installed) and the hardware. All of
it is read locally; nothing is sent anywhere. ``environment_sha`` hashes
the stable parts (not the capture time and not the free disk space), so
two captures of the same machine give the same hash.
"""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ENV_SCHEMA = "aica-environment/1"
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "torch", "torchvision", "transformers", "lightgbm",
            "xgboost", "librosa", "opencv-python", "huggingface-hub", "safetensors", "pillow", "nbformat")
GIT_TIMEOUT = 10


def _git(args, cwd):
    try:
        done = subprocess.run(["git"] + args, cwd=str(cwd), capture_output=True, text=True, timeout=GIT_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def git_state(root):
    """``{commit, branch, dirty}`` of the checkout at ``root``, or ``None`` when it is not one (or git is missing)."""
    root = Path(root)
    if not (root / ".git").exists():
        return None
    commit = _git(["rev-parse", "HEAD"], root)
    if not commit:
        return None
    status = _git(["status", "--porcelain"], root)
    return {"commit": commit, "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], root),
            "dirty": bool(status) if status is not None else None}


def package_versions(names=PACKAGES):
    found = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def capture_environment(base_dir=None, packages=PACKAGES, hardware=True, git=True, now=None):
    """Capture the environment of this machine. ``hardware=False`` and ``git=False`` skip those parts."""
    base_dir = Path(base_dir or Path.cwd())
    env = {"schema": ENV_SCHEMA, "captured_at": (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat(),
           "python": platform.python_version(), "implementation": platform.python_implementation(),
           "platform": platform.system(), "platform_release": platform.release(), "machine": platform.machine(),
           "executable_is_venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
           "packages": package_versions(packages), "git": git_state(base_dir) if git else None, "hardware": None}
    if hardware:
        from src.model_discovery.hardware_fit import detect_hardware
        profile = detect_hardware(str(base_dir)).to_dict()
        env["hardware"] = {"cpu_logical_cores": profile["cpu_logical_cores"], "ram_gb": profile["ram_gb"],
                           "gpus": profile["gpus"]}
    return env


def environment_sha(env):
    """SHA-256 of the stable parts of an environment record."""
    stable = {k: v for k, v in env.items() if k != "captured_at"}
    return hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def diff_environments(old, new):
    """Differences that can change a result: ``[{what, old, new}]`` (empty = same environment)."""
    differences = []
    for key in ("python", "implementation", "platform", "machine"):
        if old.get(key) != new.get(key):
            differences.append({"what": key, "old": old.get(key), "new": new.get(key)})
    names = sorted(set(old.get("packages") or {}) | set(new.get("packages") or {}))
    for name in names:
        a, b = (old.get("packages") or {}).get(name), (new.get("packages") or {}).get(name)
        if a != b:
            differences.append({"what": f"package {name}", "old": a, "new": b})
    a, b = (old.get("git") or {}).get("commit"), (new.get("git") or {}).get("commit")
    if a != b:
        differences.append({"what": "git commit", "old": a, "new": b})
    if (old.get("hardware") or {}).get("gpus") != (new.get("hardware") or {}).get("gpus"):
        differences.append({"what": "gpus", "old": (old.get("hardware") or {}).get("gpus"),
                            "new": (new.get("hardware") or {}).get("gpus")})
    return differences
