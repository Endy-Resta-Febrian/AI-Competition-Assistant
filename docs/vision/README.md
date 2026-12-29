# Computer Vision Intelligence — Technical Documentation

**Roadmap stage:** 5 of 18
**Status:** READY — phase-level closeout completed 2026-11-15

## 1. Scope

The Vision subsystem supports image dataset inspection, annotation validation, task readiness, model construction, training, inference, and evaluation for image classification, object detection, and semantic segmentation.

## 2. Main Modules

| Module | Responsibility |
|---|---|
| `dataset_pipeline.py` | Dataset profiling, annotation validation, optional quality analysis, readiness |
| `image_inspector.py` | Image metadata and integrity inspection |
| `dataset_profiler.py` | Dataset inventory, dimensions, formats, optional exact-file hashing |
| `image_quality.py` | Pixel-level quality indicators |
| `annotation_validator.py` | Detection annotation validation |
| `segmentation_validator.py` | Polygon and semantic-mask validation |
| `task_readiness.py` | Task-specific readiness assessment |
| `model_registry.py` | Registered architecture specifications |
| `model_factory.py` | Model construction and device placement |
| `model_recommender.py` | Candidate recommendations based on task, runtime, hardware, readiness, and pretrained policy |
| `classification_baseline.py` | Classification baseline from a split manifest, compared with the majority class |
| `fold_finetune.py` | K-fold fine-tuning of DINOv2, DINOv3 or SigLIP 2, blending, submission |
| `submission_rounds.py` | Daily rounds on top of `fold_finetune.py`: one change each, kept only when it helps |
| `panoptic.py` | COCO RLE, panoptic annotations, Panoptic Quality, submission check |
| `panoptic_finetune.py` | K-fold fine-tuning of SegFormer or UPerNet for panoptic segmentation |
| `image_groups.py` | Groups copies of one photo (rotated, mirrored, noisy) for a split without leaks |
| `training_pipeline.py` | Training, validation, early stopping, checkpoint creation |
| `inference_pipeline.py` | Batch and loader inference |
| `evaluation_pipeline.py` | Task metrics and JSON reports |

Public APIs are exported through `src/vision/__init__.py`.

## 3. Dataset Inspection and Readiness

`VisionDatasetPipeline.run()` coordinates image inventory, integrity inspection, format/dimension/channel statistics, optional SHA-256 exact-file duplicate detection, optional image-quality indicators, annotation validation, and task readiness.

The pipeline is read-only with respect to source images and labels.

Boundaries:
- The production dataset pipeline does not construct PyTorch DataLoaders.
- DataLoader adapters in E2E tests are test fixtures.
- COCO compressed RLE is not decoded by the current validator.
- Some unchecked annotation references remain review conditions.
- Explicit label mapping confirmation is required where applicable.

## 4. Supported Annotation Formats

Detection: YOLO, COCO detection JSON, Pascal VOC XML.

Segmentation: YOLO polygons, COCO polygons, COCO uncompressed RLE structural validation, semantic integer masks, and RGB/RGBA masks with explicit color-to-class mapping. COCO compressed RLE decoding is not implemented.

## 5. Model Registry and Factory

| Architecture | Task |
|---|---|
| MobileNetV3-Small | Classification |
| ResNet18 | Classification |
| Faster R-CNN MobileNetV3-320 | Object detection |
| DeepLabV3 MobileNetV3 | Semantic segmentation |
| Tiny U-Net | Semantic segmentation |

The factory supports CPU, CUDA, and automatic device selection. Detection `num_classes` includes background.

The factory uses scratch initialization by default. ImageNet weights for MobileNetV3-Small and ResNet18 load only with `VisionModelFactory(pretrained_policy="allowed")`, that is, after the competition rules were checked; TorchVision downloads them once. The recommender recognizes `allowed`, `forbidden`, and `unknown`; unknown does not authorize pretrained recommendations. The recommender does not search Hugging Face, download models, install packages, load external checkpoints, or start training.

Model discovery, recommendation and installation are handled by [Stage 10](../model_discovery/README.md), [Stage 11](../model_recommendation/README.md) and [Stage 12](../model_installation/README.md).

## 6. Training and Inference

Training supports classification, detection, and segmentation. Implemented behavior includes AdamW, finite loss/gradient validation, optional gradient clipping, validation, early stopping when a metric is available, and atomic checkpoint writing. `fit()` returns the weights of the best validation epoch (`restore_best=False` keeps the last one). `lr_schedule="cosine"`, `warmup_epochs` and `label_smoothing` are optional, and `validation_fn` can replace the validation loss for every task. AMP/mixed precision is not exposed by the current training configuration.

Inference produces classification logits/probabilities/predicted classes, detection boxes/labels/scores, or segmentation logits/predicted masks. Inference restores the model's previous train/evaluation mode.

### Classification baseline

```powershell
python -m src.vision.classification_baseline --manifest split.csv --output runs\first --metric macro_f1
```

- `--train-labels labels_final.csv` (from `/relabel apply`) replaces the labels of train
  images only. Validation keeps its labels, so the score is comparable with earlier runs.
- The manifest needs an image path, `label` and `split`; `group_id` and `sha256` are checked for leakage. Test rows are counted but never opened.
- `--metric` should be the competition metric. It selects the epoch, and for `accuracy` the predictions are also corrected back to the natural class mix.
- `--pretrained-policy allowed` starts from ImageNet weights. Use it only when the rules permit pretrained models.
- `summary.txt` compares the model with always predicting the majority class and warns when the model does not win.

### K-fold fine-tuning (DINOv2, DINOv3, SigLIP 2)

```powershell
python -m src.vision.fold_finetune train --images Train --output runs\dinov2 --pretrained-policy allowed
python -m src.vision.fold_finetune predict --run runs\dinov2 --images Test --sample sample_submission.csv --output submission.csv
```

Needs `transformers`; the backbone is downloaded once. Labels come from the folder names.

- Copies of one photo stay in one fold. `copies_with_other_labels.csv` lists copies that
  disagree on the label, so at least one of them is wrong.
- The number of epochs is fixed, so the out-of-fold score is not helped by picking epochs.
- `label_suspects.csv` lists images whose label a model that never saw them finds unlikely,
  the least likely first. Labels are never changed.
- Class weights for macro F1 are used only when they also help on folds they were not tuned on.
- `python -m src.pretrained fetch --model dinov2-base --execute` fixes the backbone version and makes training work without internet; `--policy policy.json` checks the competition rules. See [docs/pretrained](../pretrained/README.md).
- Running `train` again on the same folder continues with the first unfinished fold.
- The probabilities of the folds are averaged. Do not train one classifier on features
  of several fold models: every fold has its own feature space.
- `predict --checkpoints FOLDER --classes A B C` averages `fold*.pt` files of a notebook
  with the same model layout. `--classes` must be in the order used for training.

Different backbones often make different mistakes, so their average can be better than
the best one:

```powershell
python -m src.vision.fold_finetune train --images Train --output runs\siglip2 --backbone siglip2 --same-folds-as runs\dinov2 --pretrained-policy allowed
python -m src.vision.fold_finetune blend --runs runs\dinov2 runs\siglip2 --output runs\blend
python -m src.vision.fold_finetune predict --run runs\blend --images Test --sample sample_submission.csv --output submission.csv
```

- `--backbone` is `dinov2`, `dinov3` or `siglip2`. For DINOv3, request access on
  Hugging Face and sign in with `hf auth login` first.
- `--same-folds-as` is required for a blend: otherwise one run has trained on images that
  the other one is scored on.
- `blend` scores every average of 2 to 5 runs and each run alone, and keeps the best. If
  averaging does not help, the submission uses one run.
- The score "chosen on other folds" is the fair one; the table is slightly optimistic.

### Noisy labels

```powershell
python -m src.vision.fold_finetune clean --run runs\dinov2 --output changes.csv --keep Lainnya
python -m src.vision.fold_finetune train --images Train --output runs\dinov2_clean --same-folds-as runs\dinov2 --label-changes changes.csv --pretrained-policy allowed
```

- `clean` lists images that a model which never saw them surely puts in another class, at most
  10% of a class. `--keep` protects a class. The original files and labels do not change.
- An empty `new_label` leaves the image out of training. A person can fill in a class, or delete the row.
- The score still uses every image with its original label, so both runs can be compared.
- The list comes from models that saw the other folds, so the score of the cleaned run is slightly
  optimistic. A leaderboard, or the practice test set below, decides.

### Submission rounds

`submission_rounds.py` runs `fold_finetune` round after round. Each round changes one thing (cleaned
labels, larger images, more trained blocks, more epochs, a larger model, then extra seeds) and keeps
it only when the out-of-fold macro F1 rises by 0.001.

```powershell
python -m src.vision.submission_rounds prepare --train Train --test Test --sample sample_submission.csv --classes Aman Rusak Lainnya --work runs\rounds
python -m src.vision.submission_rounds next --work runs\rounds --track dinov2 --pretrained-policy allowed
python -m src.vision.submission_rounds next --work runs\rounds --track siglip2 --pretrained-policy allowed
python -m src.vision.submission_rounds blend --work runs\rounds
python -m src.vision.submission_rounds status --work runs\rounds
```

- Without `--test`, `prepare` puts a fifth of the train images aside. `status` shows the score on
  30% of them as "public"; `--reveal-private` shows the rest. Look at that once, at the end.
- The same `next` command continues an interrupted round. Out of GPU memory: lower `--batch-size`.
- `decide --trial NAME --use yes` (or `no`) overrules the choice.
- With two computers, run `prepare` once, copy the work folder to the same relative path on the
  other one, and copy it back without `*.pt` before `blend`. Each track has its own files.

### Panoptic segmentation (Panoptic Quality)

```powershell
python -m src.vision.panoptic inspect --annotations train\annotation.csv --images train\images --stuff 1
python -m src.vision.panoptic_finetune train --images train\images --annotations train\annotation.csv --stuff 1 --output runs\task4 --pretrained-policy allowed
python -m src.vision.panoptic_finetune predict --run runs\task4 --images test\images --sample sample_submission.csv --output submission.csv
python -m src.vision.panoptic check --submission submission.csv --sample sample_submission.csv --images test\images --categories 1 2 3 4 --stuff 1
```

Needs `transformers`. `notebooks/panoptic_segmentation.ipynb` runs the same steps in a notebook.

- The annotation has one row per image with a JSON list in `segments`, or one row per segment with `category_id` and `segmentation`. Only uncompressed COCO RLE is read.
- The model gives a class per pixel. A stuff class is one segment per image; every separate part of a thing class is its own segment. Touching objects of one class become one segment. `inspect` prints the best PQ this allows on the training annotation; when it is far below 1, an instance model such as Mask2Former fits better, and that is not implemented.
- `--model segformer` (default, NVIDIA license for non-commercial use) or `upernet` (MIT license). On a 6 GB GPU use `--batch-size 2`.
- Small or unsure segments are left out by limits per class. The reported "limits chosen on the other folds" score is the fair one.
- PQ is computed over all images together. The mean per image is reported too, because a competition may use either.
- `predict` needs only the run folder, no internet, and saves the file only when the check passes.

## 7. Evaluation

| Task | Current evaluation |
|---|---|
| Binary classification | Existing binary classification metrics |
| Multiclass classification | Multiclass metrics and per-class results |
| Object detection | IoU matching, AP at one configurable IoU, precision/recall/F1 thresholds |
| Semantic segmentation | Micro IoU |
| Panoptic segmentation | PQ, SQ and RQ per class (`panoptic.py`) |

Detection AP at one IoU is not COCO mAP@[.50:.95]. Segmentation micro IoU is not per-class mean IoU. Reports can be exported as JSON.

## 8. End-to-End Evidence

Recorded CPU and GPU synthetic E2E tests passed for:

| Task | Model | CPU | GPU |
|---|---|---|---|
| Classification | MobileNetV3-Small | PASS | PASS |
| Detection | Faster R-CNN MobileNetV3-320 | PASS | PASS |
| Segmentation | Tiny U-Net | PASS | PASS |

These tests validate execution, checkpointing, inference, evaluation, and report export. They are not real competition accuracy benchmarks.

The full project regression at closeout passed 1,203 tests (see section 12).

## 9. Provisional Damage Classification Baseline

A provisional MobileNetV3-Small scratch experiment recorded:

| Metric | Validation |
|---|---:|
| Accuracy | 0.643014 |
| Macro-F1 | 0.377137 |
| Balanced accuracy | 0.370476 |
| Validation samples | 1,818 |
| Best epoch | 1 |

The largest class (Aman) covers 1,312 of the 1,818 validation images, so always predicting it would give 0.722 accuracy. This baseline is therefore below the trivial reference on accuracy.

Per-class recall: Aman 0.806402, Rusak 0.241535, Lainnya 0.063492.

The labels are filename-derived and remain provisional. The test split was not loaded, decoded, trained on, or evaluated. This is an experimental reference, not a final benchmark-quality model.

## 10. Runtime Dependencies

Core image inspection uses Pillow. The optional CUDA 13.0 Vision profile pins PyTorch 2.14.1 and TorchVision 0.29.1 in `requirements-vision-cu130.txt`. Other environments may require a different installation profile.

## 11. Related Tools

- [Pairs of pictures without labels](zero_shot_pairs.md): before/after pictures, no training data, SigLIP 2, no LLM.
- [Label review with a local vision model](vlm_label_review.md): suggests label fixes and never changes the labels.
- [`/vision`](../vision_chat.md): asks a local vision model about images in the assistant.
- [Chat page](../ui/CHAT.md): `/image`, `/classify`, `/relabel` and `/sortir`.

## 12. Phase 05 Validation Record

Phase 05 closeout was completed on 2026-11-15.

| Validation | Result |
|---|---:|
| Vision-specific tests | 236 passed |
| Full project regression | 1,203 passed |
| Failed tests | 0 |
| Errors | 0 |
| Relative Markdown links | Verified |
| Vision syntax check | 14 files passed |
| Primary Vision import smoke test | 6 modules passed |

The 236 Vision tests are included in the 1,203 full-project test count.
These tests validate the documented execution contracts and do not
guarantee real-world accuracy for every vision task.
