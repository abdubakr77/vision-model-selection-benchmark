# Model selection

Status: Phase 1 candidates. Everything here is provisional until the models run.

| Family | Phase 1 candidate | Notes |
|---|---|---|
| YOLO / detection | Ultralytics YOLO (small variant) | AGPL-3.0, enterprise license exists. Flag in the decision framework. |
| Transformer detection | RF-DETR-L (DINOv2 backbone, COCO pretrained) | Apache 2.0, square input 1024 |
| Vision Transformer | Swin or ViT classifier (pretrained, fine-tuned) | fp16 on T4 |
| Open-source VLM | Qwen3-VL-4B-Instruct | zero-shot, then LoRA on the language model (bf16, not QLoRA); score = P(yes) of the first answer token |
| Gemma-family | PaliGemma 2 3B mix 448 (gated on Hugging Face) | zero-shot, then LoRA on the language model (bf16); same yes/no scoring as the open VLM. 10B overfit strongly on the 431 train images; 28B (about 56 GB of bf16 weights) does not fit a 40 GB A100. Accept the license, HF token in Colab Secrets. |
| Cloud vision model | Gemini via Google AI Studio free tier | Phase 2 |
| Local / private | same open models run on own hardware | compare cost and privacy against cloud |

Reference compute: Kaggle T4 (about 16 GB VRAM), fp16, 4-bit quantization only where needed.
