# Model selection

Status: the models of Phases 1 and 2, all run on pcb1 and compared in `notebooks/manufacturing/08_results.ipynb`. Documents and retail (Phase 3) may need other picks.

| Family | Model used | Notes |
|---|---|---|
| YOLO / detection | Ultralytics YOLO26-S (COCO pretrained) | AGPL-3.0, enterprise license exists. Flag in the decision framework. Small variant: 37 GFLOPs, 19 MB of weights. |
| Transformer detection | RF-DETR-L (DINOv2 backbone, COCO pretrained) | Apache 2.0, square input 1024 |
| Vision Transformer | Swin-B (`swin_base_patch4_window12_384`, ImageNet-22k) | fine-tuned as a classifier at 640 x 1024, fp16 |
| Open-source VLM | Qwen3-VL-4B-Instruct | zero-shot, then LoRA on the language model (bf16, not QLoRA); score = P(yes) of the first answer token |
| Gemma-family | PaliGemma 2 3B mix 448 (gated on Hugging Face) | zero-shot, then LoRA on the language model (bf16); same yes/no scoring as the open VLM. 10B overfit strongly on the 431 train images; 28B (about 56 GB of bf16 weights) does not fit a 40 GB A100. Accept the license, HF token in Colab Secrets. |
| Cloud vision model | Gemini 3.8 Flash via the Google AI Studio API (paid tier 1; the free tier works but hits its daily limit) | zero-shot; JSON answer with a defect probability (0 to 100) as the score, since Gemini 3 and newer return no token probabilities; thinking low (the lowest level the model accepts); key in the GEMINI_API_KEY environment variable. Picked over other cloud APIs for its low price per image, a free tier to test with, and JSON output with a fixed schema. |
| Local / private | the five open models above, run on our own GPU | no image leaves the machine; compared with the cloud model on cost per 1,000 images (break-even GPU price), speed, privacy and control in section 9 of `08_results` |

Compute: the runs used Kaggle 2 x T4 (YOLO, Swin), one L4 (RF-DETR), Colab G4 (Qwen) and Colab A100 (PaliGemma), whichever fit the model's memory. No 4-bit quantization was needed.
