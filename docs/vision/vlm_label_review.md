# Vision label review with a local VLM (Stage 5 add-on)

`src/vision/vlm_label_review.py` asks a local vision-language model in LM Studio
(default **Qwen3-VL 8B Instruct**, `qwen3-vl-8b-instruct`) to look at each image and
propose a class. It is **suggest-only**:

- the labels CSV and the images are only read (SHA-256 of the CSV is checked before and after);
- results go to new files in `--out`; existing results are never overwritten (`--resume` appends);
- every row that is not a plain agreement gets `needs_human_review = yes`;
- a person decides which suggestions to accept and edits a copy of the labels.

The chat model (`llm` in `config/app.json`) and the agent model (`agent`, Gemma) are not changed.
Settings are in `config/vision_labeling.json`.

## Fitting a 6 GB GPU (RTX 3050)

- One image per request; `max_image_side` 768 keeps the image at roughly 600 vision tokens.
- Load the model in LM Studio with **context length 4096** and unload other models first
  (`lms unload --all`, then `lms load qwen3-vl-8b-instruct --context-length 4096`).
  If loading fails, lower GPU offload in LM Studio; it will run partly on CPU (slower).
- Do not run this while Task 1 training (or any other GPU job) is running.
- `batch_size` only controls how often results are flushed to disk; it does not send several
  images at once.
- The model must show the eye (vision) icon in LM Studio. Without its `mmproj` file the model
  is text-only; `check --probe` detects that.

## Commands

```
python -m src.vision.vlm_label_review check --probe
python -m src.vision.vlm_label_review review --labels <labels.csv> --images <image folder> --out reports/vlm_label_review/<name> --limit 50
python -m src.vision.vlm_label_review review ... --resume        # continue where it stopped
```

Options: `--image-col` (default `image`), `--label-col` (default `label`),
`--classes a,b,c` (default: classes found in the label column), `--model <id>`.

## Outputs (in `--out`)

| File | Content |
|---|---|
| `label_review_suggestions.csv` | row_index, image, original_label, suggested_label, confidence, status, needs_human_review, reason, image_sha256, model |
| `label_review_audit.jsonl` | one line per request: time, image hash, model, raw answer (max 2000 chars), errors, seconds |
| `label_review_summary.json` | counts per status, labels CSV hash, settings |

Status values: `agree`, `suggest_fix` (different class with confidence >= `min_confidence`),
`disagree_low_confidence`, `uncertain`, `error`.
