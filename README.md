# Vision Model Selection Benchmark

A practical, reproducible benchmark that answers one question: **when should a company use YOLO, a Vision Transformer, an open-source VLM, a cloud vision model, or a private/local model?**

The same task, split, preprocessing and metrics are applied to every model type across three enterprise scenarios (manufacturing, documents, retail). The output is a decision framework, not a leaderboard.

> **Status:** Phases 1 and 2 are done for the first dataset (VisA `pcb1`, PCB defect detection): 11 runs from 6 model families, from a 19 MB detector to a cloud API, all scored on the same 330 test boards and compared in [08_results](notebooks/manufacturing/08_results.ipynb). Next: the documents and retail datasets (Phase 3), then the decision framework, demo and write-ups (Phase 4). See [docs/CHECKLIST.md](docs/CHECKLIST.md).

Built as part of a remote internship at GenAI Protos. Author: Abdullah Bakr.

## What is measured

Eight dimensions per model: task quality (defects found, false alarms, precision, F1, AUROC, with 95% bootstrap intervals), speed, GPU memory, model size, false positives, false negatives, cost per 1,000 images, and explainability. For VLMs and the cloud model, answers that cannot be parsed are counted as a result in their own right. How each one is measured: [docs/methodology.md](docs/methodology.md).

## Scenarios

| Scenario | Dataset | Task | Status |
|---|---|---|---|
| Manufacturing defect detection | VisA (`pcb1` first) | image-level normal / defective | Phases 1 and 2 done for pcb1 |
| Document understanding | to be selected | field extraction or QA | Phase 3 |
| Retail / product recognition | to be selected | classification or counting | Phase 3 |

## Models on pcb1

| Family | Model | How it was run | Runs on | Notebook |
|---|---|---|---|---|
| Object detector (CNN) | YOLO26-S | fine-tuned from COCO, on gray and on color | own GPU | [03_yolo](notebooks/manufacturing/03_yolo.ipynb) |
| Transformer detector | RF-DETR-L | fine-tuned from COCO, on gray and on color | own GPU | [03b_rfdetr](notebooks/manufacturing/03b_rfdetr.ipynb) |
| Vision Transformer | Swin-B | fine-tuned from ImageNet-22k, on gray and on color | own GPU | [04_vit_swin](notebooks/manufacturing/04_vit_swin.ipynb) |
| Open-source VLM | Qwen3-VL-4B-Instruct | zero-shot, then LoRA, on color | own GPU | [05_qwen](notebooks/manufacturing/05_qwen.ipynb) |
| Gemma-family VLM | PaliGemma 2 3B mix 448 | zero-shot, then LoRA, on color | own GPU | [06_gemma](notebooks/manufacturing/06_gemma.ipynb) |
| Cloud vision model | Gemini 3.8 Flash | zero-shot through the Google API, on color | Google's servers | [07_cloud_api](notebooks/manufacturing/07_cloud_api.ipynb) |

The five open models are the private/local option: they run on our own GPU and no image leaves the machine. Section 9 of `08_results` compares them with the cloud model on cost per image, privacy, speed and control. Why these models: [docs/model-selection.md](docs/model-selection.md).

## Early findings: manufacturing data (VisA pcb1)

Found during EDA on the raw data, before any model was trained ([notebook](notebooks/manufacturing/01_eda.ipynb)).

**Board orientation leaks the label.** In the raw data 790 of 1004 normal boards are rotated 180 degrees, while 96 of 100 defective boards are upright. A trained model could reach a high score by learning orientation instead of defects. Data prep ([notebook](notebooks/manufacturing/02_data_prep.ipynb)) turns every used board upright before any model sees it.

| Normal boards (mostly rotated 180) | Defective boards (almost all upright) |
|---|---|
| ![normal boards rotated 180](results/figures/manufacturing/pcb1_orientation_normal_rotated_180.png) | ![defective boards upright](results/figures/manufacturing/pcb1_orientation_defect_upright.png) |

**Defects are small.** The median defect covers 0.2% of the image, and about a quarter of the defective images contain a box under 32 x 32 pixels at 1024 px wide, all of them solder blobs (`melt`). Resizing to a typical classifier input of 224 px shrinks many of them to a few pixels, so input resolution is measured as a variable, and the split is stratified so val and test hold a fair share of small defects.

**Color adds little.** For 93% of defects the brightness difference to the surroundings is larger than the color difference, so defects stay visible in grayscale.

![defect contrast, brightness vs color](results/figures/manufacturing/pcb1_defect_contrast.png)

**Every board is cropped the same way.** Data prep cuts each image to the board (small margin, room below for the pins) at full resolution before resizing to 1024 x 640, so defects get about 1.4x more pixels. The rule uses no labels, so any new image gets the same crop, and no defect pixel is cut off.

![board crop examples](results/figures/manufacturing/pcb1_prep_crop_examples.png)

## Results on pcb1

All runs on the same 330 test boards (30 defective, 300 normal), threshold chosen on val, scored once on test. Full comparison with 95% intervals, paired differences, misses per defect type, the hardest images and cloud vs local cost: [08_results](notebooks/manufacturing/08_results.ipynb).

| Model | Run | Defects found | False alarms | AUROC | F1 | Compute per image | Weights in memory |
|---|---|---|---|---|---|---|---|
| YOLO26-S | color | 26 / 30 | 6 / 300 | 0.946 | 0.839 | 37 GFLOPs | 19 MB |
| RF-DETR-L | color | 26 / 30 | 6 / 300 | 0.995 | 0.839 | 331 GFLOPs | 131 MB |
| Swin-B | color | 28 / 30 | 11 / 300 | 0.989 | 0.812 | 548 GFLOPs | 331 MB |
| Qwen3-VL-4B | LoRA | 26 / 30 | 3 / 300 | 0.982 | 0.881 | 7,673 GFLOPs | 8.5 GB |
| PaliGemma 2 3B | LoRA | 25 / 30 | 13 / 300 | 0.979 | 0.735 | 5,496 GFLOPs | 5.8 GB |
| Gemini 3.8 Flash | cloud API, no training | 22 / 30 | 1 / 300 | 0.975 | 0.830 | not published | none on our GPU |
| Qwen3-VL-4B | zero-shot | 21 / 30 | 14 / 300 | 0.943 | 0.646 | 7,673 GFLOPs | 8.5 GB |
| PaliGemma 2 3B | zero-shot | 19 / 30 | 43 / 300 | 0.822 | 0.413 | 5,496 GFLOPs | 5.8 GB |

![defects found vs false alarms](results/figures/manufacturing/pcb1_results_found_vs_false_alarms.png)

What the results say:

- **Trained models are close in quality.** Once trained on this data, every local family finds 25 to 28 of the 30 defects. The test set is too small to rank them (one board is 3.3 points of recall): a paired bootstrap separates only 2 of the 30 pairs of main runs, both against PaliGemma 2.
- **Cost differs far more than quality.** The two VLMs need 17 to 23 times the compute of RF-DETR-L and 5.8 to 8.5 GB of GPU memory against 19 to 331 MB, for no measurable gain.
- **Open VLMs need fine-tuning, the cloud model does not.** Without training, Qwen3-VL-4B and PaliGemma 2 miss more defects and raise more false alarms; a few hundred labeled images fix that. Gemini 3.8 Flash, with no training at all, is clearly better than both untrained open VLMs and shows no real difference to any trained model. It raises the fewest false alarms (1 of 300) but misses 8 of 30 defects.
- **The cloud model costs per image, the local models cost a GPU.** Gemini costs $1.55 per 1,000 images ($3.10 from January 2027) and takes about 5.5 s per image. A local GPU would have to cost $85 to $600 an hour to match that price per image, so once a GPU is running every local model is far cheaper. What the cloud saves is the GPU, the training and the setup; what it costs is that every image goes to Google, the price and the model are Google's to change, and the service can be slow or busy.
- **Explaining a result.** The detectors draw a box on the defect, Gemini writes one sentence on what it sees, Swin and the open VLMs give only a score or a yes/no.
- **Gray images are enough** for the supervised models: gray and color training give results the test cannot tell apart.

Provisional choice for this use case: with labeled images and a GPU, a detector (RF-DETR-L for the best ranking, YOLO26-S for the lowest cost). Without labeled images or a GPU, or to start in a day, the cloud model, with the limits above. The decision framework across all three scenarios comes in Phase 4.

## Repository layout

```
.
├── README.md
├── LICENSE                  Apache-2.0 (code only)
├── requirements.txt
├── configs/                 one yaml per model run (training settings)
├── datasets/                one folder per scenario: README with source, license and data layout
│   ├── manufacturing_visa/
│   ├── documents/
│   └── retail/
├── pyproject.toml           makes src/vision_benchmark installable (pip install -e .)
├── src/vision_benchmark/    reusable code
│   ├── data/                raw loading, orientation, board crop, split, augmentation, writing bench/
│   ├── models/              one wrapper per model (YOLO predictions per image)
│   ├── evaluation/          image-level metrics, detection summary
│   └── utils/               box helpers, plotting
├── notebooks/               one folder per scenario, every notebook of that dataset
│   ├── manufacturing/       01_eda, 02_data_prep, 03_yolo ... 07_cloud_api, 08_results
│   ├── documents/
│   └── retail/
├── scripts/                 command-line entry points
├── results/                 run folders per model and dataset (yolo/pcb1/...), figures, tables
├── demo/                    upload-and-compare demo app
└── docs/                    methodology, findings, decision framework, blog, posts, diagrams
```

## Getting started

Data is never stored in the repo; each `datasets/*/README.md` explains how to get it. Full setup (pinned requirements, Kaggle steps) is added once the Phase 1 pipeline runs end to end.

Current steps for the manufacturing data:

```
git clone https://github.com/abdubakr77/vision-model-selection-benchmark.git
cd vision-model-selection-benchmark
pip install -e .                      # installs the helpers in src/ for the notebooks
```

1. Put the VisA files in place as described in [datasets/manufacturing_visa/README.md](datasets/manufacturing_visa/README.md).
2. Run `notebooks/manufacturing/01_eda.ipynb` to explore the raw data.
3. Run `notebooks/manufacturing/02_data_prep.ipynb` to build `bench/` (about 1 minute).
4. Train each model with its notebook (`03_yolo`, `03b_rfdetr`, `04_vit_swin`, `05_qwen`, `06_gemma`, settings in `configs/`). The runs here trained on Kaggle or Colab; the notebooks then read the run folders in `results/`.
5. Run `notebooks/manufacturing/08_results.ipynb` to compare every run.

## Licenses and attribution

- Code in this repo: Apache-2.0.
- VisA dataset: CC BY 4.0 according to its authors (confirm before publishing). Cite Zou et al., "SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation", ECCV 2022.
- Ultralytics YOLO is AGPL-3.0 (an enterprise license exists). Review before using it in client work.
- Gemma models are under Google's Gemma terms and must be accepted by each user on Hugging Face.
