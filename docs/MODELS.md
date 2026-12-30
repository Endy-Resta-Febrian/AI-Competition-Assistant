# AI models used by this project

All models in one place: what each is for, where it is set, and its license. No model weights are part of this repository.

Licenses were read from the model cards or source repositories on 2026-12-25. They can change: read the card again before you submit. A free license does not mean a competition allows the model, so check the competition rules for pretrained models as well.

## Assistant (local, in LM Studio)

These models answer questions and call tools. They run on your own machine. The ids are set in [`config/models.json`](../config/models.json); see [Model switching](model_switching.md).

| Profile | Used for | Model id | Published as | License |
|---|---|---|---|---|
| `code` | Main chat, `/ask`, reading task descriptions | `omnicoder-9b` (Q4_K_S, context 16384, gpu 0.6) | [Tesslate/OmniCoder-9B-GGUF](https://huggingface.co/Tesslate/OmniCoder-9B-GGUF) (base Qwen3.5-9B) | Apache 2.0 |
| `agent` | `/agent` | `google/gemma-4-e2b` | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | Apache 2.0 |
| `vision` | `/vision`, questions about images, label review | `qwen_qwen3-vl-8b-instruct` | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Apache 2.0 |
| `embedding` | Prepared, not used by the code yet | `text-embedding-nomic-embed-text-v1.5` | [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | Apache 2.0 |
| `reasoning` | `/reason`; not in the default configuration, [add it yourself](reason_command.md) | `qwen3-4b-instruct-2507` | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Apache 2.0 |

"Published as" is the original model. LM Studio downloads a converted copy, often made by someone else.

Label review with the `vision` model gives suggestions for a person to check. Some competitions forbid labels made by a language model.

## Pretrained models for competitions

Optional: a command uses one only when you select it.

| Model | Used for | Where | License |
|---|---|---|---|
| [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base) | Image and video features, image fine-tuning | [`src.pretrained`](pretrained/README.md), [`src.vision.fold_finetune`](vision/README.md) | Apache 2.0 |
| [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large) | Image fine-tuning in later rounds | [`src.vision.submission_rounds`](vision/README.md) | Apache 2.0 |
| [facebook/dinov3-vits16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) | Image and video features | [`src.pretrained`](pretrained/README.md) | DINOv3 license; access must be requested |
| [facebook/dinov3-vitb16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) | Image and video features, image fine-tuning | [`src.pretrained`](pretrained/README.md), [`src.vision.fold_finetune`](vision/README.md) | DINOv3 license; access must be requested |
| [google/siglip2-base-patch16-384](https://huggingface.co/google/siglip2-base-patch16-384) | Image fine-tuning at 384 pixels | [`src.vision.submission_rounds`](vision/README.md) | Apache 2.0 |
| [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) | Image and video features, image fine-tuning | [`src.pretrained`](pretrained/README.md), [`src.vision.fold_finetune`](vision/README.md) | Apache 2.0 |
| [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384) | Images without labels | [`src.vision.zero_shot_pairs`](vision/zero_shot_pairs.md), generated notebooks | Apache 2.0 |
| [BiliSakura/Remote-CLIP-ViT-L-14](https://huggingface.co/BiliSakura/Remote-CLIP-ViT-L-14) | Aerial images without labels | [generated notebooks](vision/zero_shot_pairs.md) | Apache 2.0 |
| [facebook/vjepa2-vitl-fpc64-256](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) | Video features | [`src.pretrained`](pretrained/README.md) | MIT |
| [MIT/ast-finetuned-audioset-10-10-0.4593](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | Audio features (sounds, music) | [`src.pretrained`](pretrained/README.md) | BSD 3-Clause |
| [facebook/hubert-base-ls960](https://huggingface.co/facebook/hubert-base-ls960) | Audio features (voice) | [`src.pretrained`](pretrained/README.md) | Apache 2.0 |
| [openai/whisper-small](https://huggingface.co/openai/whisper-small) | Audio features (speech in many languages) | [`src.pretrained`](pretrained/README.md) | Apache 2.0 |
| [nvidia/segformer-b2-finetuned-ade-512-512](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512) | Panoptic segmentation | [`src.vision.panoptic_finetune`](vision/README.md) | NVIDIA license, **non-commercial use only** |
| [openmmlab/upernet-convnext-small](https://huggingface.co/openmmlab/upernet-convnext-small) | Panoptic segmentation | [`src.vision.panoptic_finetune`](vision/README.md) | MIT |
| [indobenchmark/indobert-base-p1](https://huggingface.co/indobenchmark/indobert-base-p1), [indobert-large-p1](https://huggingface.co/indobenchmark/indobert-large-p1) | Indonesian text | [`src.nlp.fold_finetune`](nlp/README.md) | MIT |
| [indolem/indobert-base-uncased](https://huggingface.co/indolem/indobert-base-uncased) | Indonesian text | [`src.nlp.fold_finetune`](nlp/README.md) | MIT |
| [LazarusNLP/NusaBERT-base](https://huggingface.co/LazarusNLP/NusaBERT-base), [NusaBERT-large](https://huggingface.co/LazarusNLP/NusaBERT-large) | Indonesian and regional languages | [`src.nlp.fold_finetune`](nlp/README.md) | Apache 2.0 |
| [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) | Exam cheating detection, optional step 3 | [`src.exam_cheating`](exam_cheating/README.md) | None stated on the card; the [original code](https://github.com/openai/CLIP) is MIT |
| MediaPipe Pose 0.10.21 | Exam cheating detection, body pose | [`src.exam_cheating`](exam_cheating/README.md) | Apache 2.0 ([source](https://github.com/google-ai-edge/mediapipe)) |
| ResNet18, MobileNetV3 Small (ImageNet weights) | Image classification baseline, with `--pretrained-policy allowed` | [`src.vision.classification_baseline`](vision/README.md) | torchvision code is BSD 3-Clause; the [weights may follow the terms of their training data](https://github.com/pytorch/vision#pre-trained-model-license) |

OpenAI's [CLIP model card](https://github.com/openai/CLIP/blob/main/model-card.md) puts surveillance outside the intended uses of the model. Consider that before using it to detect cheating outside a competition.

Several commands also accept another Hugging Face name or a local folder. Its license is then yours to check: `python -m src.pretrained fetch --model NAME` shows it without downloading the weights.

## Models trained from your data

These start without pretrained weights, so rules about pretrained models normally do not apply:

- **Tables and extracted features:** LightGBM, CatBoost, XGBoost and the scikit-learn models.
- **Images:** ResNet18, MobileNetV3 Small, Faster R-CNN, DeepLabV3 and a small U-Net with random starting weights.

[Model discovery](model_discovery/README.md) and [model recommendation](model_recommendation/README.md) mention many more models. Those are suggestions, not models this project uses.

## Changing this page

Add a row when the code gets a new model. `tests/test_models_page.py` fails when a model from the code or from `config/models.json` is missing here.
