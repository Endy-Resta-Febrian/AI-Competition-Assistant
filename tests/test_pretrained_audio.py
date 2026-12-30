import csv
import json
import wave

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")

from src.pretrained import audio, classify, extract, models
from src.pretrained.__main__ import main

RATE = 16000
AUDIO = [n for n, m in models.MODELS.items() if m.kind == "audio"]


def tone(pitch, seconds, seed=0, rate=RATE):
    noise = np.random.default_rng(seed).normal(size=int(seconds * rate)) * 0.02
    return 0.3 * np.sin(2 * np.pi * pitch * np.arange(len(noise)) / rate) + noise


def save(path, signal, rate=RATE):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())
    return path


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    """The real architectures, tiny and with random weights."""
    root = tmp_path_factory.mktemp("weights")
    torch.manual_seed(0)
    tiny = {"hidden_size": 24, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 48}
    nets = {
        "ast": tf.ASTForAudioClassification(tf.ASTConfig(**tiny)),
        "hubert-base": tf.HubertModel(tf.HubertConfig(**tiny, conv_dim=(16,) * 7,
                                                      num_conv_pos_embedding_groups=2)),
        "whisper-small": tf.WhisperForConditionalGeneration(tf.WhisperConfig(
            d_model=24, encoder_layers=2, decoder_layers=1, encoder_attention_heads=2,
            decoder_attention_heads=2, encoder_ffn_dim=48, decoder_ffn_dim=48)),
    }
    for name, net in nets.items():
        net.save_pretrained(root / name)
    return root


@pytest.mark.parametrize("name", AUDIO)
def test_every_audio_model_gives_one_vector_per_file(name, weights, tmp_path):
    spec = models.MODELS[name]
    network, _ = models.load(name, weights / name)
    files = [save(tmp_path / f"{i}.wav", tone(440, s, i)) for i, s in enumerate((0.2, 3, 47))]
    items = [audio.read_windows(f, spec, 3) for f in files]
    assert len(items[1][0]) == 1 and len(items[2][0]) == (2 if spec.seconds == 30 else 3)
    found = audio.features(network, spec, items)
    assert found.shape == (3, 48) and np.isfinite(found).all()
    # A file gets the same vector alone and next to others.
    np.testing.assert_allclose(audio.features(network, spec, items[1:2])[0], found[1], atol=1e-4)


@pytest.mark.parametrize("name", ["ast", "hubert-base"])
def test_from_sound_files_to_submission(name, weights, tmp_path, capsys):
    for c, (label, pitch) in enumerate({"high": 3000, "low": 200}.items()):
        for i in range(9):
            save(tmp_path / "train" / label / f"speaker{i // 3}" / f"{i}.wav", tone(pitch, 1, 10 * c + i))
        save(tmp_path / "test" / f"t{c}.wav", tone(pitch, 1, 90 + c, 22050), 22050)
    common = ["--model", name, "--weights", str(weights / name), "--pretrained-policy", "allowed",
              "--workers", "0", "--device", "cpu"]
    train, test, run, out = (str(tmp_path / n) for n in ("a", "b", "run", "s.csv"))
    assert main(["extract", "--audio", str(tmp_path / "train"), "--labeled", "--group-from-folder",
                 "--output", train, *common]) == 0
    assert main(["extract", "--audio", str(tmp_path / "test"), "--output", test, *common]) == 0
    assert main(["compare", "--features", train, "--output", run, "--folds", "3", "--repeats", "1"]) == 0
    report = json.loads((tmp_path / "run" / "report.json").read_text(encoding="utf-8"))
    assert report["groups"] == 3 and report["candidates"][0]["score"] > 0.9
    assert main(["predict", "--run", run, "--features", test, "--output", out]) == 0
    with open(out, encoding="utf-8", newline="") as handle:
        assert [r["label"] for r in csv.DictReader(handle)] == ["high", "low"]


def test_equal_files_stay_in_one_fold_and_a_broken_file_is_marked(weights, tmp_path):
    for label, pitch in {"high": 3000, "low": 200}.items():
        for i in range(8):
            save(tmp_path / "train" / label / f"{i}.wav", tone(pitch, 1, i // 2))
    (tmp_path / "train" / "low" / "x.wav").write_bytes(b"broken")
    extract.run_extract(tmp_path / "train", tmp_path / "f", "ast", "audio", labeled=True, frames=1,
                        weights=weights / "ast", workers=0, device="cpu", log=lambda _: None)
    lines = []
    report = classify.run_compare([tmp_path / "f"], tmp_path / "run", folds=3, repeats=1, log=lines.append)
    assert (report["items"], report["groups"]) == (16, 8)
    assert any("same speaker" in line.replace("\n", " ") for line in lines)


def test_windows_cover_the_file_evenly():
    signal = np.arange(100)
    assert audio.cut(signal[:7], 10, 3).tolist() == [list(range(7))]
    assert audio.cut(signal, 10, 3)[:, 0].tolist() == [0, 45, 90]
    assert audio.cut(signal, 10, 1)[:, 0].tolist() == [45]
    assert audio.cut(signal[:15], 10, 6)[:, 0].tolist() == [0, 5]


def test_a_compressed_file_is_read(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "a.m4a"
    with av.open(str(path), "w") as target:
        stream = target.add_stream("aac", rate=44100, layout="mono")
        frame = av.AudioFrame.from_ndarray(tone(440, 2, rate=44100).astype(np.float32)[None], "fltp", "mono")
        frame.sample_rate = 44100
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            target.mux(packet)
    signal = audio.read_audio(path, RATE)
    assert abs(len(signal) / RATE - 2) < 0.1
    assert abs(np.abs(np.fft.rfft(signal)).argmax() * RATE / len(signal) - 440) < 3


def test_media_and_model_must_fit(tmp_path):
    for model, media in (("ast", "images"), ("ast", "videos"), ("dinov2-base", "audio")):
        with pytest.raises(ValueError, match="audio models are ast"):
            extract.run_extract(tmp_path, tmp_path / "x", model, media)
    with pytest.raises(ValueError, match="No sound file"):
        audio.list_audio(tmp_path)
