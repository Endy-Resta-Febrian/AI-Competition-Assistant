# Pairs of pictures without labels

`src/vision/zero_shot_pairs.py` is for tasks in which every sample is a test sample: one folder per sample with a
picture before and one after, and a list of classes. It was written for a disaster task with the classes Earthquake,
Fire, Hurricane, Tsunami, Volcano and Explosion. For other classes copy `config/zero_shot_disaster.json`, change the
names and descriptions, and give the file with `--task`.

```powershell
python -m src.pretrained fetch --model google/siglip2-so400m-patch14-384 --execute
python -m src.vision.zero_shot_pairs text --images Fenomena --output runs\text --pretrained-policy allowed
python -m src.vision.zero_shot_pairs combine --runs runs\text --sample sample_submission.csv --output submission.csv
```

- `text` (SigLIP 2) needs a GPU for a reasonable time. `--no-tiles` is five times faster; `--batch-size 4` needs less memory.
- No language model is asked for labels; many competitions forbid that.
- [`notebooks/arkavidia_task2.ipynb`](../../notebooks/arkavidia_task2.ipynb) does the same with two models, in one
  notebook that needs nothing from this repository. `/notebook FOLDER` in the chat page, or `python -m src.notebook images`,
  writes such a notebook for other pictures without labels.
- `combine` takes one run or several with different `--model`. It averages them and then lets the pairs with a clear answer correct pairs
  that look the same (`--no-refine` turns that off). `--share Earthquake=0.22` uses a share that is known from the
  task description.

## Is it any good?

Nothing above measures quality. Agreement between two runs is a hint, not a score. To measure it:

```powershell
python -m src.vision.zero_shot_pairs page --images Fenomena --output label.html
python -m src.vision.zero_shot_pairs score --labels labels.csv runs\text submission.csv
```

`page` shows random pairs without the guesses and saves your choices as `labels.csv`. `score` gives the macro F1 on
them. They are never used for the answers. Check the rules on looking at test pictures by hand first.

`text` puts all classes on the same scale, which assumes that no class is extremely rare or common.
