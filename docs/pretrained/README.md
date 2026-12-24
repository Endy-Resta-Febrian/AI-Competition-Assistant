# Frozen pretrained models (`src/pretrained`)

A Hugging Face model turns every image or video into one vector; a logistic
regression learns the classes from those vectors. The large model is not
trained, so this is quick and suits small datasets. Needs `transformers`; each
model is downloaded once.

| Name | Data | Hub | License |
|---|---|---|---|
| `dinov2-base` | images, video frames | `facebook/dinov2-base` | Apache 2.0 |
| `dinov3-small`, `dinov3-base` | images, video frames | `facebook/dinov3-vits16-pretrain-lvd1689m`, `...vitb16...` | DINOv3 license; request access first |
| `siglip2-base` | images, video frames | `google/siglip2-base-patch16-224` | Apache 2.0 |
| `vjepa2-large` | videos | `facebook/vjepa2-vitl-fpc64-256` | MIT |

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

## Videos

Use `--videos` instead of `--images`. A video is a file, or a folder that
directly contains its frames as images. 16 frames spread evenly over the video
are used (`--frames`). With `<class>/<group>/<video>` folders,
`--group-from-folder` keeps a person or scene in one fold. `vjepa2-large` sees
the frames as a clip; the image models see each frame alone, and the vector is
the mean and the spread over the frames.

## What `compare` does

- All feature sets are scored on the same folds. Copies of one photo, or one
  group of videos, stay in one fold.
- With several feature sets, the mean of their probabilities is also a candidate.
- The regularization is chosen for each fold on the other folds.
- Less than 2,000 items: three repeats, and `+-` shows how much the score moves.
  Differences smaller than that are not real differences.
- `--metric` is `macro_f1`, `accuracy`, or `f1` with `--positive CLASS`.
- The best candidate is kept. With several candidates its score is slightly
  optimistic.

`predict` refuses test features made with another model version, frame count or
size than the train features. Unreadable test items get the most common class,
with a warning. A stopped `extract` continues when it is started again.

`--weights FOLDER` uses a model folder on this computer, without internet.
