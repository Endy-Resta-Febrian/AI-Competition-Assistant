import json
from pathlib import Path

from src.integrations import artifact_vault as avt
from src.integrations import auto_vault as av


def make_artifacts(tmp_path):
    root = tmp_path / "repo"
    run = root / "artifacts" / "vision" / "ds" / "run1"
    run.mkdir(parents=True)
    (run / "run_metadata.json").write_text(json.dumps({"run_id": "r1", "model_id": "mnet", "status": "COMPLETED", "seed": 42,
        "manifest": "D:\\secret\\path\\m.csv", "output_dir": "D:\\x", "class_mapping": {"A": 0, "B": 1}}))
    (run / "validation_summary.json").write_text(json.dumps({"accuracy": 0.64, "macro_f1": 0.37, "sample_count": 10,
        "per_class_metrics": {"A": {"support": 5, "recall": 0.8}}}))
    (run / "training_history.json").write_text(json.dumps([{"epoch": 1, "validation_metric": 0.7}, {"epoch": 2, "validation_metric": 0.5}]))
    (run / "model.pt").write_bytes(b"x" * 2048)
    sub = root / "artifacts" / "submissions"
    sub.mkdir(parents=True)
    (sub / "pred.csv").write_text("record_id,prediction\n1,0.5\n2,0.6\n")
    return root


def test_creates_notes_without_leaking(tmp_path):
    root = make_artifacts(tmp_path)
    vault = tmp_path / "v"
    res = avt.refresh_artifacts(root, vault, ["artifacts/vision", "artifacts/submissions"])
    assert res["status"] == "updated" and res["folders"] == 2
    notes = list((vault / "Artifacts").glob("*.md"))
    text = "\n".join(n.read_text() for n in notes) + (vault / avt.INDEX).read_text()
    assert "COMPLETED" in text and "0.6430" in text or "0.64" in text
    assert "D:\\secret" not in text and "secret" not in text
    assert "columns: record_id,prediction; rows: 2" in text and "0.5" not in text.split("rows: 2")[1][:20]
    assert "model weights (not copied)" in text
    assert "lowest 0.5000" in text
    assert (vault / avt.MARKER_FILE).is_file()


def test_my_notes_survive_and_unchanged(tmp_path):
    root = make_artifacts(tmp_path)
    vault = tmp_path / "v"
    roots = ["artifacts/vision", "artifacts/submissions"]
    avt.refresh_artifacts(root, vault, roots)
    note = next((vault / "Artifacts").glob("*run1*.md"))
    note.write_text(note.read_text().replace("## My notes\n", "## My notes\nmy private idea\n"))
    assert avt.refresh_artifacts(root, vault, roots)["status"] == "unchanged"
    (root / "artifacts/vision/ds/run1/validation_summary.json").write_text(json.dumps({"accuracy": 0.9}))
    res = avt.refresh_artifacts(root, vault, roots)
    assert res["updated"] >= 1 and "my private idea" in note.read_text() and "0.9000" in note.read_text()


def test_edited_markers_are_conflict_and_foreign_dir_refused(tmp_path):
    root = make_artifacts(tmp_path)
    vault = tmp_path / "v"
    roots = ["artifacts/vision"]
    avt.refresh_artifacts(root, vault, roots)
    note = next((vault / "Artifacts").glob("*.md"))
    note.write_text("my own text only")
    assert avt.refresh_artifacts(root, vault, roots)["conflict"] == 1
    assert note.read_text() == "my own text only"
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.md").write_text("x")
    try:
        avt.refresh_artifacts(root, other, roots)
        assert False
    except ValueError:
        pass
    try:
        avt.refresh_artifacts(root, root / "artifacts" / "vision" / "vault", roots)
        assert False
    except ValueError:
        pass


def test_refresh_all_through_config(tmp_path, capsys):
    root = make_artifacts(tmp_path)
    (root / "config").mkdir()
    (root / "config" / "integrations.json").write_text(json.dumps({"auto_vault": {"enabled": True, "vault_dir": str(tmp_path / "aica-knowledge")}}))
    av.on_quit(root)
    out = capsys.readouterr().out
    assert "Vault artifacts diperbarui" in out and "registry" not in out.lower()
    assert (tmp_path / "aica-artifacts" / "Artifacts Index.md").is_file()
    av.handle_command("now", root)
    assert "sudah mutakhir" in capsys.readouterr().out


def test_short_names_links_and_legacy_migration(tmp_path):
    root = make_artifacts(tmp_path)
    for n in ("run_a", "run_b"):
        d = root / "artifacts" / "shipment_status" / n
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"score": 1}))
    vault = tmp_path / "v"
    roots = ["artifacts/shipment_status", "artifacts/vision"]
    avt.refresh_artifacts(root, vault, roots)
    names = sorted(p.stem for p in (vault / "Artifacts").glob("*.md"))
    assert "run_a" in names and "run_b" in names and all("__" not in n for n in names)
    text_a = (vault / "Artifacts" / "run_a.md").read_text()
    assert "Next: [[run_b|run_b]]" in text_a and "Index: [[Artifacts Index]]" in text_a
    assert "Previous: [[run_a|run_a]]" in (vault / "Artifacts" / "run_b.md").read_text()
    # legacy full-path notes: pristine one is removed, one with my text is kept
    legacy_ok = vault / "Artifacts" / "artifacts__shipment_status__run_a.md"
    legacy_ok.write_text("x\n<!-- aica:managed:start -->\nold\n<!-- aica:managed:end -->\n\n## My notes\n\n")
    legacy_mine = vault / "Artifacts" / "artifacts__shipment_status__run_b.md"
    legacy_mine.write_text("x\n<!-- aica:managed:start -->\nold\n<!-- aica:managed:end -->\n\n## My notes\nmy text\n")
    res = avt.refresh_artifacts(root, vault, roots)
    assert not legacy_ok.exists() and legacy_mine.exists() and res["legacy_removed"] == 1


def test_a_root_with_a_wildcard(tmp_path):
    for name in ("comp/task1/run_c", "comp/other/run_d"):
        d = tmp_path / "artifacts" / name
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"score": 1}))
    avt.refresh_artifacts(tmp_path, tmp_path / "v", ["artifacts/*/task*", "artifacts/none"])
    names = {p.stem for p in (tmp_path / "v" / "Artifacts").glob("*.md")}
    assert "run_c" in names and "run_d" not in names
