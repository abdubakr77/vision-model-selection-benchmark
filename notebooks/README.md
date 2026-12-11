# notebooks

One folder per scenario (`manufacturing/`, `documents/`, `retail/`). Each folder holds every notebook of that dataset, from EDA to model runs. Notebooks are thin wrappers around code in `src/vision_benchmark` and write their outputs to `results/`.

Notebooks import helpers from the repo package. Install it once from the repo root with `pip install -e .`; after that a kernel restart picks up any change in `src/`.

## Order of work

Per dataset (one dataset at a time, Phase 1 = manufacturing):

| Notebook | What it does | Phase |
|---|---|---|
| 01_eda | explore the raw data, find problems and edge cases; never changes the data, ends with a findings table | 1 |
| 02_data_prep | apply the fixes from the EDA, build `bench/` and the fixed `split.csv` | 1 |
| 03_yolo | YOLO detector, trained on gray then on color, image-level results on val and test | 1 |
| 03b_rfdetr | RF-DETR-L transformer detector, trained on gray then on color, image-level results on val and test | 1 |
| 04_vit_swin | Swin-B classifier, trained on gray then on color, image-level results on val and test | 1 |
| 05_qwen | Qwen3-VL-4B on color: zero-shot, then LoRA fine-tuning, image-level results on val and test | 1 |
| 06_gemma | PaliGemma 2 3B on color: zero-shot, then LoRA fine-tuning, image-level results on val and test | 1 |
| 07_cloud_api | Gemini 3.8 Flash through the Google API on color: zero-shot, JSON answer (defect, probability, reason), every response cached, val threshold, cost per 1,000 images from tokens | 2 |
| 08_results | every run side by side: quality with 95% intervals, gray vs color, zero-shot vs fine-tuned, cloud vs open VLMs without training, misses per defect type, hard images, speed and size, cloud vs local cost, written for decision makers | 1 onward |

`manufacturing/` has all of them; `documents/` and `retail/` get their model notebooks in Phase 3.

Training runs on Kaggle or Colab (the GPU of each run is listed in `08_results`); the run folder is then downloaded into `results/` and the notebook reads it from there. Train cells are left unrun. `07_cloud_api` needs no GPU and runs on any machine.

## Rules

- Every model reads the same `split.csv` and logs one row per test image.
- Thresholds and prompts are tuned on val only.
- Secrets never go in a notebook or the repo: the HF token lives in Kaggle or Colab Secrets, the Gemini key in the `GEMINI_API_KEY` environment variable.
