# results

- `per_image/`: one CSV per run and dataset (`pcb1_<run>.csv`), one row per test image. Columns: image_id, model, label, prediction (at the val threshold), score, latency_ms, vram_mb, raw_output, parse_ok, tokens_in, tokens_out. latency_ms and vram_mb are run-level estimates (from the training log and the weight size, see `src/vision_benchmark/evaluation/speed.py`), the same on every row. For the cloud model latency_ms is measured on each request and vram_mb is 0.
- `speed/`: one CSV per model family (`pcb1_<family>.csv`), one row per run: ms per image, GFLOPs, parameters, weights memory and file size, written by the speed section of each model notebook. The cloud model has time per request, tokens per image and cost per 1,000 images instead.
- `tables/`: comparison tables from `08_results` (`pcb1_summary.csv` with 95% intervals, `pcb1_pairwise_differences.csv`, `pcb1_recall_by_defect.csv`, `pcb1_speed_size.csv`, `pcb1_hard_images.csv`, `pcb1_cloud_vs_local_cost.csv` with the break-even GPU price).
- `yolo/<dataset>/<run name>/`: Ultralytics run folders (curves, confusion matrix, sample batches, `results.csv`, `args.yaml`). Checkpoints (`*.pt`) are git-ignored.
- `rfdetr/<dataset>/<run name>/`: RF-DETR runs (`history.csv` from the TensorBoard logs, `val_predictions.json` and `test_predictions.json` with every box above 0.01, `training_config.json`). Checkpoints (`*.pth`, `*.ckpt`) are git-ignored.
- `swin/<dataset>/<run name>/`: Swin runs (`history.csv`, training, val and test plots, `val_predictions.csv`, `test_predictions.csv`). Checkpoints (`best.pt`) are git-ignored.
- `vlm/<dataset>/<run name>/`: VLM runs (zero-shot and fine-tuned `*_predictions.csv` with the score and first answer token, `history.csv`, plots). LoRA adapter weights are git-ignored.
- `cloud/<dataset>/<run name>/`: cloud API runs (`val_predictions.csv` and `test_predictions.csv` with the score, the model's yes/no, its reason, tokens and time per request, sample plot). The cached answers in `api_cache/` are git-ignored.
- `figures/<scenario>/`: charts and image grids used in the README, docs and blog. File names start with the dataset, for example `figures/manufacturing/pcb1_orientation_defect_upright.png`.

Cached cloud API responses stay local (git-ignored) so runs are reproducible without paying twice.
