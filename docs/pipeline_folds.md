# K-fold scores in the text, audio, video and multimodal pipelines

Without folds a pipeline scores its models on one validation split, so the score and the chosen model
depend on which files happened to be in that split. With `--folds 5` every labelled file (train and
valid together) is predicted once by a model that did not see it, and that score chooses the model.

```powershell
.\.venv\Scripts\python.exe -m src.nlp.text_pipeline --train train.csv --target label --folds 5
.\.venv\Scripts\python.exe -m src.audio.audio_pipeline D:\data\audio --output D:\work\audio_folds --folds 5
.\.venv\Scripts\python.exe -m src.video.video_pipeline D:\data\videos --output D:\work\video_folds --group-from-folder --folds 5
.\.venv\Scripts\python.exe -m src.multimodal.multimodal_pipeline train.csv --output D:\work\mm_folds --folds 5
```

* The folds only score and choose the model. The model that predicts the test files is then fitted once more
  on every labelled file (`--refit train_valid`, the default in all four pipelines).
* All models get the same folds, the neural model included. Training takes about as many times longer
  as there are folds; switch the neural model off (`--neural off`, `--temporal off`) for a quick look.
* Files of one group (`--group-from-folder`, `--group-column`) and identical content stay in one fold.
* The summary shows the score of all held-out predictions, and beside it the mean and spread per fold.
  A warning says when the first two models are too close to call.
* `valid_predictions.csv` then holds every labelled file with its `fold`. The text pipeline writes
  `fold_predictions/<model>.csv`.
* The report keeps the numbers under `cross_validation`. The score of the single split stays in the
  `baseline` and `neural` folders.
* Multimodal: the text vocabulary and the scaling were fitted, without labels, on the original train
  rows and are not fitted again per fold. Everything that learns from labels is.
