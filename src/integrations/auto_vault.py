"""Phase 20.1 (+20.2): keep a knowledge-base vault (Stage 16) up to date automatically when you use the assistant.

What it does when it runs: reads your Stage 15 experiment records (registry/ledger/manifests/notebooks), builds the Stage 16
knowledge graph into a NEW dated folder, then
  * writes the vault if it does not exist yet (new or empty folder only), or
  * syncs it with ``apply_sync``, which adds new notes and refreshes only unedited managed regions.
Your own text under "## My notes" is never overwritten; conflicts are left alone and counted.
It never raises: a problem is returned as a status and written to ``auto_vault.log``. No network, nothing is run or uploaded.
Settings live in config/integrations.json under "auto_vault" (off by default in code; the installer turns it on).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import settings as st  # only for config_path()

DEFAULT = {
    "enabled": False,
    "registry": "artifacts/registry",
    "ledger": "artifacts/ledger/ledger.jsonl",
    "manifests": "artifacts/manifests",
    "notebooks": "artifacts/notebooks",
    "vault_dir": "",
    "graph_root": "artifacts/knowledge/auto",
    "artifact_scan": True,                      # Phase 20.2: also keep a vault of your own artifacts folders
    "artifact_vault_dir": "",                   # empty = <vault_dir's parent>/aica-artifacts
    "artifact_roots": ["artifacts/vision", "artifacts/shipment_status", "artifacts/*/task*", "artifacts/submissions"],
}
STATE_FILE = "state.json"
LOG_FILE = "auto_vault.log"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def settings_for(root: Path) -> dict:
    p = st.config_path(root)
    data = json.loads(p.read_text(encoding="utf-8-sig")) if p.is_file() else {}
    cfg = data.get("auto_vault") if isinstance(data, dict) else {}
    out = dict(DEFAULT)
    out.update({k: v for k, v in (cfg or {}).items() if k in DEFAULT})
    return out


def _abs(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else Path(root) / p


def _modules():
    from src.knowledge_management import graph as kg
    from src.knowledge_management import notes as kn
    from src.knowledge_management import vault as kv
    return kg, kv, kn


def _log(graph_root: Path, text: str) -> None:
    try:
        graph_root.mkdir(parents=True, exist_ok=True)
        with open(graph_root / LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")
    except OSError:
        pass


def _state(graph_root: Path) -> dict:
    try:
        return json.loads((graph_root / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def refresh(root: Path | None = None, force: bool = False, modules=None) -> dict:
    """Run one refresh. Returns {"status": off|no-registry|unchanged|created|synced|error|stage16-missing, ...}."""
    root = Path(root) if root else repo_root()
    try:
        cfg = settings_for(root)
    except (OSError, ValueError) as e:
        return {"status": "error", "error": f"config: {e}"}
    if not cfg["enabled"] and not force:
        return {"status": "off"}
    graph_root = _abs(root, cfg["graph_root"])
    try:
        if not cfg["vault_dir"]:
            return {"status": "error", "error": "auto_vault.vault_dir is not set in config/integrations.json"}
        registry = _abs(root, cfg["registry"])
        if not registry.is_dir() or not any(registry.iterdir()):
            return {"status": "no-registry", "detail": f"no experiment records yet in {registry}"}
        try:
            kg, kv, kn = modules or _modules()
        except ImportError as e:
            return {"status": "stage16-missing", "error": str(e)}
        ledger, manifests, notebooks = (_abs(root, cfg[k]) for k in ("ledger", "manifests", "notebooks"))
        graph = kg.build_graph(str(registry), str(ledger) if ledger.is_file() else None,
                               str(manifests) if manifests.is_dir() else None,
                               str(notebooks) if notebooks.is_dir() else None, root)
        vault = _abs(root, cfg["vault_dir"])
        have_vault = vault.is_dir() and any(vault.iterdir())
        sha = graph["graph_sha256"]
        if have_vault and not force and _state(graph_root).get("graph_sha256") == sha:
            return {"status": "unchanged", "vault": str(vault)}
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder, n = graph_root / f"graph_{stamp}", 0
        while folder.exists():  # two runs in the same second must not collide: the graph folder has to be new
            n += 1
            folder = graph_root / f"graph_{stamp}_{n}"
        kg.write_graph(graph, str(folder))
        if not have_vault:
            done = kv.write_vault(graph, str(vault))
            res = {"status": "created", "vault": str(vault), "notes": done["notes"]}
        else:
            plan = kn.apply_sync(graph, str(vault))
            res = {"status": "synced", "vault": str(vault), "written": len(plan["written"]),
                   "skipped": len(plan["skipped"]), "conflicts": plan["counts"].get("conflict", 0)}
        graph_root.mkdir(parents=True, exist_ok=True)
        (graph_root / STATE_FILE).write_text(json.dumps({"graph_sha256": sha, "graph": str(folder), "vault": str(vault)}), encoding="utf-8")
        res["graph"] = str(folder)
        _log(graph_root, json.dumps(res))
        return res
    except Exception as e:  # never break the assistant
        _log(graph_root, f"error: {type(e).__name__}: {e}")
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}


def describe(res: dict) -> str:
    s = res.get("status")
    if s == "off":
        return "Vault otomatis mati (ketik /vault on untuk menyalakan)."
    if s == "no-registry":
        return "Vault otomatis: " + res["detail"] + ", dilewati."
    if s == "unchanged":
        return f"Vault sudah mutakhir: {res['vault']}"
    if s == "created":
        return f"Vault baru dibuat ({res['notes']} catatan): {res['vault']}"
    if s == "synced":
        extra = f", {res['conflicts']} konflik dibiarkan" if res.get("conflicts") else ""
        return f"Vault diperbarui ({res['written']} catatan ditulis{extra}): {res['vault']}"
    if s == "stage16-missing":
        return "Vault otomatis: modul Stage 16 tidak lengkap (" + res.get("error", "") + ")"
    return "Vault otomatis gagal: " + res.get("error", "?") + " (lihat auto_vault.log)"


def set_enabled(root: Path, value: bool) -> None:
    """Edit only the auto_vault.enabled key of config/integrations.json (keeps every other key)."""
    p = st.config_path(root)
    data = json.loads(p.read_text(encoding="utf-8-sig")) if p.is_file() else {}
    av = dict(data.get("auto_vault") or {})
    av["enabled"] = bool(value)
    data["auto_vault"] = av
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=4), encoding="utf-8")


def refresh_artifacts(root: Path | None = None, force: bool = False) -> dict:
    """Phase 20.2: update the vault of your artifacts folders. Never raises."""
    root = Path(root) if root else repo_root()
    try:
        cfg = settings_for(root)
        if not cfg["enabled"] and not force:
            return {"status": "off"}
        if not cfg["artifact_scan"]:
            return {"status": "off"}
        vault = cfg["artifact_vault_dir"] or (str(Path(cfg["vault_dir"]).parent / "aica-artifacts") if cfg["vault_dir"] else "")
        if not vault:
            return {"status": "error", "error": "auto_vault.vault_dir / artifact_vault_dir is not set"}
        from . import artifact_vault as avt
        return avt.refresh_artifacts(root, _abs(root, vault), list(cfg["artifact_roots"]))
    except Exception as e:
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}


def describe_artifacts(res: dict) -> str:
    s = res.get("status")
    if s == "off":
        return ""
    if s == "empty":
        return "Vault artifacts: " + res["detail"] + ", dilewati."
    if s == "error":
        return "Vault artifacts gagal: " + res.get("error", "?")
    extra = f", {res['conflict']} catatan dilewati karena penanda diubah" if res.get("conflict") else ""
    if res.get("legacy_removed"):
        extra += f", {res['legacy_removed']} catatan lama berisi teks otomatis saja diganti nama pendek"
    if s == "unchanged":
        return f"Vault artifacts sudah mutakhir ({res['folders']} folder): {res['vault']}"
    return (f"Vault artifacts diperbarui ({res['folders']} folder: {res['created']} baru, {res['updated']} diperbarui{extra}): "
            f"{res['vault']}")


def refresh_all(root: Path | None = None, force: bool = False) -> list[str]:
    """Both vaults; returns the lines to print (empty when everything is off)."""
    lines = []
    r1 = refresh(root, force)
    if r1["status"] not in ("off", "no-registry"):
        lines.append(describe(r1))
    r2 = refresh_artifacts(root, force)
    line = describe_artifacts(r2)
    if line:
        lines.append(line)
    if not lines and force:
        lines.append(describe(r1))
    return lines


def on_quit(root: Path | None = None) -> None:
    """Called by the assistant when you type /quit. Prints a line per vault; never raises."""
    try:
        for line in refresh_all(root):
            print(line)
    except Exception:
        pass


def handle_command(arg: str, root: Path | None = None) -> None:
    """The /vault command: status | on | off | now."""
    root = Path(root) if root else repo_root()
    word = (arg or "status").strip().lower()
    try:
        if word == "on":
            set_enabled(root, True)
            print("Vault otomatis dinyalakan. Diperbarui saat /quit, atau sekarang dengan /vault now.")
        elif word == "off":
            set_enabled(root, False)
            print("Vault otomatis dimatikan.")
        elif word == "now":
            for line in refresh_all(root, force=True):
                print(line)
        elif word == "status":
            cfg = settings_for(root)
            print(f"Vault otomatis: {'ON' if cfg['enabled'] else 'OFF'} | vault: {cfg['vault_dir'] or '(belum diatur)'} | "
                  f"registry: {_abs(root, cfg['registry'])}")
            print("Perintah: /vault on | off | now | status")
        else:
            print("Gunakan: /vault on | off | now | status")
    except Exception as e:
        print(f"/vault error: {e}")


if __name__ == "__main__":
    import sys
    handle_command(" ".join(sys.argv[1:]) or "status")
