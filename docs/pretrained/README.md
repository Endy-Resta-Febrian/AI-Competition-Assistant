# Frozen pretrained models (`src/pretrained`)

A Hugging Face model turns every image, video or sound file into one vector; a logistic
regression learns the classes from those vectors. The large model is not
trained, so this is quick and suits small datasets. Needs `transformers`; each
model is downloaded once.

| Name | Data | Hub | License |
|---|---|---|---|
| `dinov2-base` | images, video frames | `facebook/dinov2-base` | Apache 2.0 |
| `dinov3-small`, `dinov3-base` | images, video frames | `facebook/dinov3-vits16-pretrain-lvd1689m`, `...vitb16...` | DINOv3 license; request access first |
| `siglip2-base` | images, video frames | `google/siglip2-base-patch16-224` | Apache 2.0 |
| `vjepa2-large` | videos | `facebook/vjepa2-vitl-fpc64-256` | MIT |
| `ast` | audio: sounds, music, machines, animals | `MIT/ast-finetuned-audioset-10-10-0.4593` | BSD 3-Clause |
| `hubert-base` | audio: voice, emotion, speaker (English) | `facebook/hubert-base-ls960` | Apache 2.0 |
| `whisper-small` | audio: speech in many languages, also Indonesian | `openai/whisper-small` | Apache 2.0 |

Check the competition rules first; `extract` refuses to run without
`--pretrained-policy allowed`.

## Images

```powershell
python -m src.pretrained extract --images Train --labeled --model siglip2-base --output emb\train_siglip2 --pretrained-policy allowed
python -m src.pretrained compare --features emb\train_siglip2 emb\train_dinov2 --output runs\frozen
python -m src.pretrained extract --images Test --model siglip2-base --output emb\test_siglip2 --pretrained-policy allowed
python -m src.pretrained predict --run runs\frozen --features emb\test_siglip2 emb\test_dinov2 --sample sample_submission.csv --output submission.csv
```

`--labeled` takes the class from the first folder level.

### Labels in a CSV file

When all images lie in one folder and a CSV file holds the labels, use `--labels` instead of `--labeled`:

```powershell
python -m src.pretrained extract --images train_images --labels train.csv --model siglip2-base --output emb\train_siglip2 --pretrained-policy allowed
```

It works for images, videos and audio. The other commands stay the same.

| CSV file | Extra options |
|---|---|
| `id,label` | None. The id may be `a1.jpg`, `a1` or `train_images/a1.jpg` |
| More columns | `--label-column breed`, and `--id-column` when the wrong one is found |
| One 0/1 column per class | None, or name them: `--label-column healthy rust scab` |
| A person, patient or scene column | `--group-column patient_id`, so that one patient stays in one fold |

- Items without a label are left out and counted. Rows without a file are counted too.
- An item with two different labels, or a name that fits two files, stops the run.
- With `--group-column`, copies of one photo are no longer searched; only the group counts.
- Only one class per item is supported, no numbers to predict and no several labels at once.

## Videos

Use `--videos` instead of `--images`. A video is a file, or a folder that
directly contains its frames as images. 16 frames spread evenly over the video
are used (`--frames`). With `<class>/<group>/<video>` folders,
`--group-from-folder` keeps a person or scene in one fold. `vjepa2-large` sees
the frames as a clip; the image models see each frame alone, and the vector is
the mean and the spread over the frames.

## Audio

```powershell
python -m src.pretrained extract --audio Train --labeled --model ast --output emb\train_ast --pretrained-policy allowed
python -m src.pretrained extract --audio Train --labeled --model whisper-small --output emb\train_whisper --pretrained-policy allowed
python -m src.pretrained compare --features emb\train_ast emb\train_whisper --output runs\audio
python -m src.pretrained extract --audio Test --model ast --output emb\test_ast --pretrained-policy allowed
python -m src.pretrained extract --audio Test --model whisper-small --output emb\test_whisper --pretrained-policy allowed
python -m src.pretrained predict --run runs\audio --features emb\test_ast emb\test_whisper --sample sample_submission.csv --output submission.csv
```

Every file becomes one channel at 16,000 samples per second. WAV, FLAC, MP3, OGG, M4A and other formats that FFmpeg
knows are read. A file longer than one window (10 seconds, `whisper-small` 30) is heard in up to 6 windows
spread evenly over it (`--windows`), and the vector is the average over all windows.

If one speaker or one recording is in several files, use `<class>/<speaker>/<file>` folders with
`--group-from-folder`. Without it only equal files stay in one fold and the score can be too high.

## What `compare` does

- All feature sets are scored on the same folds. Copies of one photo or sound
  file, or one group of videos or sound files, stay in one fold.
- With several feature sets, the mean of their probabilities is also a candidate.
- The regularization is chosen for each fold on the other folds.
- Less than 2,000 items: three repeats, and `+-` shows how much the score moves.
  Differences smaller than that are not real differences.
- The trainings run side by side with one thread each. More threads per training
  make it slower, because the matrices are small.
- `--metric` is `macro_f1`, `accuracy`, or `f1` with `--positive CLASS`.
- The best candidate is kept. With several candidates its score is slightly
  optimistic.

`predict` refuses test features made with another model version, frame count or
size than the train features. Unreadable test items get the most common class,
with a warning. A stopped `extract` continues when it is started again.

`--weights FOLDER` uses a model folder on this computer, without internet.

## Fixed versions, no internet

```powershell
python -m src.pretrained fetch --model siglip2-base
python -m src.pretrained fetch --model siglip2-base --execute
```

The first command only shows the version, license and size. `--execute` downloads that version into `models\`,
checks every file and adds it to `models\registry.json`. `extract` and `src.vision.fold_finetune` then use it by
themselves: same options, no internet, and the files are hashed before each use. `--model` also takes a Hub name
such as `facebook/dinov2-base`; `--revision COMMIT` picks an older version. Safetensors weights are preferred; a model that
has only `pytorch_model.bin`, such as IndoBERT, is read in a mode that accepts numbers and refuses code.

- DINOv3 needs access: accept its terms on the Hub, then set `HF_TOKEN` in the terminal.
- `python -m src.model_installation list`, `verify` and `remove` work on these models.
- For another computer, fetch there with the same `--revision`.
- A fine-tuning run remembers its version (`backbone.json`) and refuses to continue or predict with another one.

## Competition rules

Instead of `--pretrained-policy allowed`, give the rules once in a policy file:

```powershell
python -m src.model_discovery policy template --output policy.json
python -m src.pretrained allowed --model siglip2-base --policy policy.json
python -m src.pretrained extract --images Train --labeled --model siglip2-base --output emb\train_siglip2 --policy policy.json
```

Fill in the template from the official rules and set `verified_by_user` to `true`. The license, model lists, size
and data rules are checked against the fetched version. Anything prohibited or not answered by the file stops the
run and is named. A model that is allowed under conditions needs `--accept-conditions`. What allowed the model is
saved as `permission.json` next to the results. This checks what you wrote in the file, not the rules themselves.
