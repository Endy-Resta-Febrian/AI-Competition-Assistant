# Cheating detection from exam videos

`src/exam_cheating` turns the competition videos into features, compares models **per subject** and writes a submission. Videos, extracted arrays and models stay in ignored folders (`data/processed/`, `artifacts/`); never commit them.

| Step | Command (`python -m src.exam_cheating ...`) | Output in `data/processed` |
|---|---|---|
| 1 | `pose --split train --root <train>` (with `.venv_pose`) | `exam_pose_rapat`, and the arrays of `exam_frames` |
| 2 | `frames --split train --root <train>` | `exam_frames` with its index |
| 3, optional | `clip --split train` | `exam_clip` |
| 4 | `train --output artifacts/exam_cheating/<name>` | model, `report.txt`, `oof_predictions.csv` |
| 5 | `pose`, `frames` (and `clip` if the model uses it) with `--split test --root <test>` | the same names with `_test` |
| 6 | `predict --model <name> --output <file.csv>` | submission |

Steps 1 to 3 keep finished files, so they can be stopped and continued. The folders and file names match the first scripts. If the work folder already holds a set under another name (`<name>_pose_rapat`), that set is used as it is.

## Speed

- **Run `pose` before `frames`.** Decoding is the slow part of a video. `pose` saves the 16 frames of step 2 while it decodes, so `frames` only checks them and writes its index. They are the same pixels. Where `pose` cannot be sure of that (other containers than MP4 and MOV, irregular timing), `frames` decodes the video itself. The other order also works, but decodes every video twice.
- Both steps process several clips at the same time: half of the CPU threads, at most 4. `--workers N` changes that. Use `--workers 1` when memory runs out. The number does not change the result.

## Turned videos

Phones store a turned video as it was filmed, with a flag that says how to show it. Older versions of the `pose` step ignored that flag, so people were seen sideways or upside down. Poses extracted before this was fixed stay as they are, because finished files are kept. If some videos carry the flag, rename `exam_pose_rapat` (and `exam_pose_rapat_test`), run `pose` again and train again. Folders of pictures are not affected.

## Environments

Step 1 needs MediaPipe, which requires an older numpy. Keep it apart:

```powershell
python -m venv .venv_pose
.\.venv_pose\Scripts\python.exe -m pip install mediapipe==0.10.21
```

Step 3 needs `transformers` in `.venv` and downloads a pretrained CLIP model. Check that the rules allow pretrained models.

## Layout of the videos

- Train: `<cheat|normal>/<subject>/<front|side>_<action>.mov`.
- Test: any layout. Only the camera view is read from the name, when the name starts with `front_` or `side_`.
- Test clips may also be folders of numbered pictures (`test_seq_00001/01.jpg`, `02.jpg`, ...). They are used when the test folder has no video at all.

## Test clips that are folders of pictures

A folder of pictures has no frame rate and does not tell the camera view. A model that measures seconds, such as "looks away for 1.5 s", cannot be used on it, so `predict` stops with a message. Train with `--for-sequences` instead:

```powershell
python -m src.exam_cheating train --output artifacts/exam_cheating/<name> --for-sequences
```

Every clip then keeps 16 pose steps spread over its length, time is measured as a share of the clip, and the camera view is left out. The arrays of steps 1 to 3 are used as they are; only step 4 runs again. The report shows what this costs on unseen subjects.

This assumes that the pictures span an action the way a training video does. Pictures that cover only a moment look different: `predict` prints how many test values fall outside the usual range of training (about 2% when both are alike) and warns above 10%.

The action in a training file name gives the class away, so no feature uses it.

## Training

`train` uses every feature block it finds and compares logistic regression with gradient boosting, in five folds per subject repeated three times. `--metric f1` scores the class `cheat`; `--metric macro_f1` averages both classes. The report also shows the score of always answering `cheat`, because that is already 0.667 F1 on balanced data. The decision threshold moves away from 0.5 only when that helps on subjects that were not used to choose it.

## Submission

- `--sample sample_submission.csv` copies the ids, their order and the column names. Ids may be a path, a file name, or a name without extension. An id that matches no video, or more than one, stops the run.
- `--labels cheat=1,normal=0` sets the written values. If the sample uses other labels than `cheat` and `normal`, this is required. Look up in the competition rules which value means cheating.
- A video that failed in a step still gets a row, with typical values for the missing features and a warning.
- Existing files are never overwritten.

## Events in the pose features

Features such as "looks away more than 0.35 body lengths" count events and their longest duration on the real time axis. Up to 0.5 s without a detected person inside an event belongs to it; a longer gap ends it. The first script removed those steps and joined events that were many seconds apart.
