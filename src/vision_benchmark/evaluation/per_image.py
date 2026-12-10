"""One row per test image, same columns for every model, saved in results/per_image/."""

import os

import numpy as np
import pandas as pd

COLUMNS = ["image_id", "model", "label", "prediction", "score", "latency_ms", "vram_mb", "raw_output", "parse_ok",
           "tokens_in", "tokens_out"]


def per_image_log(pred, model, threshold, latency_ms, vram_mb, out_dir, dataset="pcb1", raw_output=None,
                  parse_ok=True, tokens_in=None, tokens_out=None):
    """Write results/per_image/<dataset>_<model>.csv from the test predictions of one run.

    pred: test predictions with image_id, label and score. prediction = 1 if score >= threshold (picked on val).
    latency_ms and vram_mb are the run-level estimates from evaluation/speed.py, the same on every row, or one
    value per row when each image is measured (cloud API requests).
    raw_output: what the model returned besides the score (boxes, answer word), one value per row.
    Returns the table.
    """
    log = pd.DataFrame({
        "image_id": pred["image_id"].to_numpy(), "model": model, "label": pred["label"].to_numpy(),
        "prediction": (pred["score"] >= threshold).astype(int).to_numpy(), "score": pred["score"].to_numpy(),
        "latency_ms": np.round(latency_ms, 2), "vram_mb": np.round(vram_mb, 1),
        "raw_output": raw_output if raw_output is not None else "", "parse_ok": parse_ok,
        "tokens_in": tokens_in, "tokens_out": tokens_out,
    })[COLUMNS]
    os.makedirs(out_dir, exist_ok=True)
    log.to_csv(os.path.join(out_dir, f"{dataset}_{model}.csv"), index=False)
    return log
