# Deliverables checklist

Status: not started / in progress / done

| Deliverable | Status |
|---|---|
| Dataset research and selected datasets | in progress (manufacturing chosen) |
| Model selection and rationale | in progress (pcb1: six families chosen and run, rationale in `docs/model-selection.md`; documents and retail next) |
| Reusable benchmark / evaluation code | in progress (installable package: data prep helpers, one helper module per model family including the Gemini API, image-level and detection metrics, per-image log, speed and cost, bootstrap comparison, plotting) |
| Results comparison table | in progress (pcb1: YOLO26-S, RF-DETR-L, Swin-B, Qwen3-VL-4B, PaliGemma 2 3B and Gemini 3.8 Flash in `08_results`; documents and retail next) |
| Accuracy, latency, cost, infrastructure comparison | in progress (pcb1 in `08_results`: quality, GFLOPs, memory, size, cloud cost per 1,000 images and break-even GPU price; other datasets next) |
| Failure-analysis examples | in progress (misses per defect type and images most runs get wrong in `08_results`) |
| Cloud vs private/local comparison | in progress (pcb1 in `08_results` section 9; other datasets next) |
| Model-selection decision framework | not started |
| Interactive demo | not started |
| Architecture / solution diagrams | not started |
| Technical findings document | not started |
| Technical blog | not started |
| 3 to 5 LinkedIn posts | not started |
| Short demo video | not started |
| Clean GitHub repo with setup instructions | in progress (structure, install, steps to rerun every pcb1 notebook, API key setup; versions not pinned yet) |

## Phases

- Phase 0: questions answered. Done.
- Phase 1: one dataset (VisA pcb1), YOLO + Swin/ViT + one small open VLM, metrics, latency, VRAM. EDA on raw pcb1 done, `02_data_prep` done (orientation fixed, board crop, stratified split, gray and color copies, train-only augmentation), YOLO26-S, RF-DETR-L and Swin-B trained on gray and on color, Qwen3-VL-4B and PaliGemma 2 3B zero-shot and LoRA, all compared in `08_results`. Done for pcb1.
- Phase 2: cloud API model(s), cost and latency tracking. Done for pcb1: Gemini 3.8 Flash in `07_cloud_api` (cached answers, tokens and time per request), added to `08_results`.
- Phase 3: documents and retail datasets, edge cases, failure analysis.
- Phase 4: tables, charts, decision framework, demo, blog, posts, video.
