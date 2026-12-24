"""Fetched models: fixed version, used without internet, checked against the rules."""
import json
import shutil
from pathlib import Path

import pytest

from src.model_discovery.competition_policy import policy_template
from src.model_discovery.model_card import normalize_hub_model
from src.model_installation import InstallationError, load_registry
from src.pretrained import store
from src.pretrained.__main__ import main
from tests.test_model_installation_download import (
    CONTENT,
    SHA,
    FakeApi,
    FakeDownloader,
    make_info,
)

REPO = "facebook/dinov2-base"


def hub(sha=SHA, content=CONTENT, license_="apache-2.0", tamper=None):
    def card(repo_id, revision):
        return normalize_hub_model({"id": repo_id, "sha": sha, "tags": [], "gated": False,
                                    "cardData": {"license": license_}, "pipeline_tag": "image-feature-extraction",
                                    "siblings": [{"rfilename": n, "size": len(d)} for n, d in content.items()]})
    return {"card": card, "api": FakeApi(make_info(content, sha)), "environ": {},
            "downloader": FakeDownloader(content, tamper=tamper)}


def rules(path, **changes):
    policy = policy_template()
    policy["verified_by_user"] = True
    policy["pretrained_models"]["status"] = "ALLOWED"
    policy["licenses"]["by_id"] = {"apache-2.0": "ALLOWED"}
    policy["external_data"]["applies_to_pretrained_weights"] = False
    for section, values in changes.items():
        policy[section].update(values)
    path.write_text(json.dumps(policy), encoding="utf-8")
    return path


def test_plan_first_then_one_fixed_version(tmp_path, capsys):
    models = tmp_path / "models"
    source = hub()
    assert store.fetch(REPO, models, **source) is None
    assert source["downloader"].calls == [] and not models.exists()
    assert "apache-2.0" in capsys.readouterr().out

    entry = store.fetch(REPO, models, execute=True, **source)
    assert entry["key"] == f"{REPO}@{SHA}"
    assert "pytorch_model.bin" not in source["downloader"].calls[0]["allow_patterns"]
    assert store.locate(REPO, models) == (entry["path"], SHA)
    assert store.locate(f"{REPO}@{SHA}", models)[1] == SHA

    def no_network(*_args):
        raise AssertionError("network used")
    assert store.fetch(REPO, models, execute=True, card=no_network)["key"] == entry["key"]


def test_models_that_are_not_fetched_load_as_before(tmp_path):
    assert store.locate(REPO, tmp_path) == (REPO, "")
    assert store.locate(str(tmp_path), tmp_path) == (str(tmp_path), "")
    with pytest.raises(InstallationError, match="not fetched"):
        store.locate(f"{REPO}@{SHA}", tmp_path)


def test_changed_files_and_several_versions_are_refused(tmp_path):
    entry = store.fetch(REPO, tmp_path, execute=True, **hub())
    store.fetch(REPO, tmp_path, revision="8" * 40, execute=True, **hub("8" * 40))
    with pytest.raises(InstallationError, match="several versions"):
        store.locate(REPO, tmp_path)
    (Path(entry["path"]) / "model.safetensors").write_bytes(b"other")
    with pytest.raises(InstallationError, match="changed since"):
        store.locate(entry["key"], tmp_path)


def test_a_bad_download_leaves_nothing(tmp_path):
    bad = hub(tamper={"model.safetensors": b"w" * len(CONTENT["model.safetensors"])})
    with pytest.raises(InstallationError, match="verification failed"):
        store.fetch(REPO, tmp_path, execute=True, **bad)
    assert load_registry(tmp_path)["models"] == []
    with pytest.raises(InstallationError, match="max-gb"):
        store.fetch(REPO, tmp_path, execute=True, max_gb=1e-9, **hub())
    with pytest.raises(InstallationError, match="not " + "9" * 40):
        store.fetch(REPO, tmp_path, revision="9" * 40, execute=True, **hub())


def test_permission_by_hand():
    assert store.require_permission(REPO, "allowed")["status"] == "ALLOWED"
    for value in ("unknown", "forbidden"):
        with pytest.raises(ValueError):
            store.require_permission(REPO, value)


def test_permission_from_the_policy_file(tmp_path):
    policy = rules(tmp_path / "p.json")

    def ask(**options):
        return store.require_permission(REPO, policy=policy, models_dir=tmp_path, **options)
    with pytest.raises(ValueError, match="Fetch it first"):
        ask()
    store.fetch(REPO, tmp_path, execute=True, **hub())
    result = ask()
    assert (result["status"], result["revision"], result["conditions_accepted"]) == ("ALLOWED", SHA, False)

    rules(policy, licenses={"by_id": {"apache-2.0": "PROHIBITED"}})
    with pytest.raises(ValueError, match="PROHIBITED.*apache-2.0"):
        ask()
    rules(policy, pretrained_models={"status": "UNKNOWN"})
    with pytest.raises(ValueError, match="UNKNOWN.*does not say"):
        ask()
    rules(policy, pretrained_models={"status": "RESTRICTED", "conditions": ["name the model"]})
    with pytest.raises(ValueError, match="name the model"):
        ask()
    assert ask(accept_conditions=True)["conditions_accepted"]
    with pytest.raises(ValueError, match="forbidden"):
        ask(pretrained_policy="forbidden")


def test_command_line_checks_the_rules(tmp_path, capsys):
    store.fetch(REPO, tmp_path, execute=True, **hub())
    base = ["allowed", "--model", "dinov2-base", "--models-dir", str(tmp_path), "--policy"]
    assert not main([*base, str(rules(tmp_path / "yes.json"))])
    assert "ALLOWED" in capsys.readouterr().out
    assert main([*base, str(rules(tmp_path / "no.json", pretrained_models={"status": "PROHIBITED"}))])


def test_a_run_keeps_its_backbone_version(tmp_path):
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from src.vision.fold_finetune import _same_version
    old, new = (SimpleNamespace(source_revision=c * 40) for c in "ab")
    _same_version(tmp_path, old)                       # a run from before this file existed
    assert not (tmp_path / "backbone.json").exists()
    _same_version(tmp_path, old, write=True)
    _same_version(tmp_path, old)
    with pytest.raises(ValueError, match="aaaaaaaaaaaa"):
        _same_version(tmp_path, new)


def test_training_uses_the_fetched_model_without_internet(tmp_path, monkeypatch):
    np, tf = pytest.importorskip("numpy"), pytest.importorskip("transformers")
    from PIL import Image

    from src.vision import fold_finetune
    config = tf.Dinov2Config(hidden_size=8, num_hidden_layers=2, num_attention_heads=2, image_size=28, patch_size=14)
    tf.Dinov2Model(config).save_pretrained(tmp_path / "source")
    content = {p.name: p.read_bytes() for p in (tmp_path / "source").iterdir()}
    models = tmp_path / "models"
    store.fetch(REPO, models, execute=True, **hub(content=content))
    shutil.rmtree(tmp_path / "source")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    rng = np.random.default_rng(0)
    for name in ("a", "b"):
        (tmp_path / "train" / name).mkdir(parents=True)
        for i in range(4):
            pixels = rng.integers(0, 255, (40, 40, 3), np.uint8)
            Image.fromarray(pixels).save(tmp_path / "train" / name / f"{name}{i}.png")
    run = tmp_path / "run"
    base = ["--models-dir", str(models), "--device", "cpu", "--workers", "0"]
    assert not fold_finetune.main(["train", "--images", str(tmp_path / "train"), "--output", str(run), "--folds", "2",
                                   "--epochs", "1", "--image-size", "28", "--policy",
                                   str(rules(tmp_path / "p.json")), *base])
    assert json.loads((run / "backbone.json").read_text())["revision"] == SHA
    assert json.loads((run / "permission.json").read_text())["revision"] == SHA
    assert not fold_finetune.main(["predict", "--run", str(run), "--images", str(tmp_path / "train" / "a"),
                                   "--output", str(tmp_path / "sub.csv"), *base])
    assert not main(["extract", "--images", str(tmp_path / "train"), "--labeled", "--model", "dinov2-base",
                     "--output", str(tmp_path / "emb"), "--pretrained-policy", "allowed", *base])
    assert (tmp_path / "emb" / "permission.json").exists()
