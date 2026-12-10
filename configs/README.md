# configs

One yaml file per model with its training settings, read by the model notebook. Settings shared by every model stay fixed in the data prep and the notebooks: seed 42, the split in `bench/split.csv`, and thresholds chosen on val only.

| File | Used by | What it holds |
|---|---|---|
| `yolo26s.yaml` | `notebooks/manufacturing/03_yolo.ipynb` | YOLO26-S training settings: image size 1024, up to 50 epochs with early stopping after 7, batch 32 on two GPUs with gradients summed to 64, AdamW 0.0005 to 0.00005, light built-in augmentation (brightness, small shift and zoom, no flips). The exact settings of each run are saved in its run folder as `args.yaml` |
| `rfdetr_l.yaml` | `notebooks/manufacturing/03b_rfdetr.ipynb` | RF-DETR-L settings: square input 1024, up to 50 epochs with early stopping after 10, batch 4 with gradients summed to 16, AdamW 0.0001 (backbone 0.00015), EMA weights, light augmentation (brightness, small shift and zoom, no flips) |
| `swin_b.yaml` | `notebooks/manufacturing/04_vit_swin.ipynb` | Swin-B classifier settings: input 640 x 1024 (the board crop), up to 20 epochs with early stopping after 5, batch 4 per GPU on two GPUs with gradients summed to 16, AdamW 0.0001 with warmup and cosine, no online augmentation |
| `qwen3vl_4b.yaml` | `notebooks/manufacturing/05_qwen.ipynb` | Qwen3-VL-4B settings: color images at full 1024 x 640, up to 6 epochs with early stopping after 3, batch 8 with gradients summed to 16, LoRA rank 16 on the language model only (vision encoder frozen), AdamW 0.0001 with warmup and cosine |
| `paligemma2_3b.yaml` | `notebooks/manufacturing/06_gemma.ipynb` | PaliGemma 2 3B (mix, 448) settings: color images resized to 448 x 448, up to 6 epochs with early stopping after 3, batch 20 with gradients summed to 40, gradient checkpointing, LoRA rank 16 on the language model only (vision encoder frozen), AdamW 0.00008 with warmup and cosine |
| `gemini_3_8_flash.yaml` | `notebooks/manufacturing/07_cloud_api.ipynb` | Gemini 3.8 Flash API settings: model name, thinking low (the lowest level it accepts), high image resolution (1,120 tokens per image), 60 requests per minute on the paid tier (5 on the free tier), and the public price per 1M tokens (now and from January 2027) for the cost per 1,000 images |
