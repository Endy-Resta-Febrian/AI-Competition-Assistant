import json
from pathlib import Path
from types import SimpleNamespace

from src.integrations import auto_vault as av


def make_root(tmp_path, enabled=True, registry=True, vault=True):
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    cfg = {"obsidian_app_path": "keep-me", "auto_vault": {"enabled": enabled, "vault_dir": str(tmp_path / "v") if vault else ""}}
    (root / "config" / "integrations.json").write_text(json.dumps(cfg))
    if registry:
        (root / "artifacts" / "registry").mkdir(parents=True)
        (root / "artifacts" / "registry" / "x.json").write_text("{}")
    return root


def fake_modules(calls, sha="s1"):
    kg = SimpleNamespace(build_graph=lambda *a: calls.append("build") or {"graph_sha256": sha},
                         write_graph=lambda g, d: calls.append("write_graph") or Path(d).mkdir(parents=True))
    def write_vault(g, d):
        calls.append("write_vault")
        Path(d).mkdir(parents=True, exist_ok=True)
        (Path(d) / "Index.md").write_text("x")
        return {"notes": 1}
    kv = SimpleNamespace(write_vault=write_vault)
    kn = SimpleNamespace(apply_sync=lambda g, d: calls.append("sync") or {"written": ["a"], "skipped": [], "counts": {"conflict": 2}})
    return kg, kv, kn


def test_off_and_no_registry(tmp_path):
    assert av.refresh(make_root(tmp_path, enabled=False))["status"] == "off"
    assert av.refresh(make_root(tmp_path / "b", registry=False))["status"] == "no-registry"


def test_create_then_unchanged_then_sync(tmp_path):
    root, calls = make_root(tmp_path), []
    r = av.refresh(root, modules=fake_modules(calls))
    assert r["status"] == "created" and calls == ["build", "write_graph", "write_vault"]
    calls.clear()
    assert av.refresh(root, modules=fake_modules(calls))["status"] == "unchanged"
    assert calls == ["build"]
    calls.clear()
    r = av.refresh(root, modules=fake_modules(calls, sha="s2"))
    assert r["status"] == "synced" and r["conflicts"] == 2 and "write_vault" not in calls
    assert (root / "artifacts/knowledge/auto/auto_vault.log").is_file()


def test_never_raises_and_missing_vault_dir(tmp_path):
    root = make_root(tmp_path)

    def boom(*a):
        raise RuntimeError("bad registry")
    mods = (SimpleNamespace(build_graph=boom), None, None)
    r = av.refresh(root, modules=mods)
    assert r["status"] == "error" and "bad registry" in r["error"]
    assert av.refresh(make_root(tmp_path / "n", vault=False))["status"] == "error"
    av.on_quit(root)  # must not raise


def test_set_enabled_keeps_other_keys(tmp_path):
    root = make_root(tmp_path, enabled=False)
    av.set_enabled(root, True)
    data = json.loads((root / "config" / "integrations.json").read_text())
    assert data["obsidian_app_path"] == "keep-me" and data["auto_vault"]["enabled"] is True
    assert data["auto_vault"]["vault_dir"]


def test_handle_command(tmp_path, capsys):
    root = make_root(tmp_path, enabled=False)
    av.handle_command("on", root)
    av.handle_command("status", root)
    out = capsys.readouterr().out
    assert "ON" in out
    av.handle_command("bogus", root)
    assert "Gunakan" in capsys.readouterr().out
