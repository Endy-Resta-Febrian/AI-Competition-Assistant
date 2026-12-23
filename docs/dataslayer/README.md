# DATASLAYER: cheating detection from exam videos

`src/dataslayer` turns the competition videos into features, compares models **per subject** and writes a submission. Videos, extracted arrays and models stay in ignored folders (`data/processed/`, `artifacts/`); never commit them.

| Step | Command (`python -m src.dataslayer ...`) | Output in `data/processed` |
|---|---|---|
| 1 | `frames --split train --root <train>` | `dataslayer_frames` |
| 2 | `pose --split train --root <train>` (with `.venv_pose`) | `dataslayer_pose_rapat` |
| 3, optional | `clip --split train` | `dataslayer_clip` |
| 4 | `train --output artifacts/dataslayer/<name>` | model, `report.txt`, `oof_predictions.csv` |
| 5 | `frames`, `pose` (and `clip` if the model uses it) with `--split test --root <test>` | the same names with `_test` |
| 6 | `predict --model <name> --output <file.csv>` | submission |

Steps 1 to 3 keep finished files, so they can be stopped and continued. The folders and file names match the first DATASLAYER scripts: arrays that were already extracted are used as they are.

## Environments

Step 2 needs MediaPipe, which requires an older numpy. Keep it apart:

```powershell
python -m venv .venv_pose
.\.venv_pose\Scripts\python.exe -m pip install mediapipe==0.10.21
```

Step 3 needs `transformers` in `.venv` and downloads a pretrained CLIP model. Check that the rules allow pretrained models.

## Layout of the videos

- Train: `<cheat|normal>/<subject>/<front|side>_<action>.mov`.
- Test: any layout. Only the camera view is read from the name, when the name starts with `front_` or `side_`.

The action in a training file name gives the class away, so no feature uses it.

## Training

`train` uses every feature block it finds and compares logistic regression with gradient boosting, in five folds per subject repeated three times. `--metric f1` scores the class `cheat`; `--metric macro_f1` averages both classes. The report also shows the score of always answering `cheat`, because that is already 0.667 F1 on balanced data. The decision threshold moves away from 0.5 only when that helps on subjects that were not used to choose it.

## Submission

- `--sample sample_submission.csv` copies the ids, their order and the column names. Ids may be a path, a file name, or a name without extension. An id that matches no video, or more than one, stops the run.
- `--labels cheat=1,normal=0` sets the written values. If the sample uses other labels than `cheat` and `normal`, this is required.
- A video that failed in a step still gets a row, with typical values for the missing features and a warning.
- Existing files are never overwritten.

## Events in the pose features

Features such as "looks away more than 0.35 body lengths" count events and their longest duration on the real time axis. Up to 0.5 s without a detected person inside an event belongs to it; a longer gap ends it. The first script removed those steps and joined events that were many seconds apart.
