import json
from pathlib import Path

import pytest

from src.integrations import graphify_bridge as gb
from src.integrations import obsidian as ob
from src.integrations import settings as st


def _releases(tmp_path):
    d = tmp_path / "obsidian-releases"
    d.mkdir()
    (d / "desktop-releases.json").write_text(json.dumps({"latestVersion": "1.2.3", "minimumVersion": "1.0.0", "downloadUrl": "x"}))
    (d / "community-plugins.json").write_text(json.dumps([{"id": "dataview", "name": "Dataview", "author": "A", "description": "queries", "repo": "a/dataview"}]))
    return d


def test_releases_info_and_plugin(tmp_path):
    d = _releases(tmp_path)
    assert ob.releases_info(str(d))["latest_version"] == "1.2.3"
    assert ob.find_plugin(str(d), "dataview")[0]["id"] == "dataview"
    with pytest.raises(FileNotFoundError):
        ob.releases_info(str(tmp_path))


def test_vault_uri_is_encoded(tmp_path):
    assert ob.vault_uri(str(tmp_path)).startswith("obsidian://open?path=")
    assert " " not in ob.vault_uri(str(tmp_path / "a b"))


def test_detect_releases(tmp_path):
    _releases(tmp_path)
    assert st.detect_obsidian_releases([tmp_path.parent]).endswith("obsidian-releases")
    assert st.detect_obsidian_releases([tmp_path / "nope"]) == ""


def test_scope_guard(tmp_path):
    cfg = dict(st.DEFAULTS)
    bad = tmp_path / "data"
    bad.mkdir()
    with pytest.raises(gb.BridgeError):
        gb.check_scope(bad, cfg)
    ok = tmp_path / "src"
    ok.mkdir()
    gb.check_scope(ok, cfg)


def test_not_installed_is_clear_error(tmp_path):
    with pytest.raises(gb.BridgeError):
        gb.build_graph(dict(st.DEFAULTS), tmp_path, str(tmp_path))


def test_export_refuses_foreign_nonempty_vault(tmp_path):
    exe = tmp_path / "g.exe"
    exe.write_text("x")
    cfg = dict(st.DEFAULTS, graphify_exe=str(exe))
    g = tmp_path / "graph.json"
    g.write_text("{}")
    v = tmp_path / "vault"
    v.mkdir()
    (v / "my note.md").write_text("mine")
    with pytest.raises(gb.BridgeError):
        gb.export_vault(cfg, str(g), str(v))
    assert (v / "my note.md").read_text() == "mine"


def test_task_folders_are_refused_as_a_scope(tmp_path):
    from src.integrations import graphify_bridge as gb, settings
    folder = tmp_path / "task-1-anything"
    folder.mkdir()
    try:
        gb.check_scope(folder, settings.DEFAULTS)
    except gb.BridgeError as error:
        assert "task-1-anything" in str(error)
    else:
        raise AssertionError("a data folder was accepted")
