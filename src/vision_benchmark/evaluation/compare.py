"""Compare runs from their per-image logs (results/per_image/) and speed tables (results/speed/).

Every run scored the same 330 test images, so the bootstrap resamples images once and applies the same
resample to every run (paired). The resample keeps the number of defective and normal images fixed.
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def load_per_image(per_image_dir, runs, dataset="pcb1"):
    """Per-image logs of the given runs in one long table, runs in the given order."""
    df = pd.concat([pd.read_csv(os.path.join(per_image_dir, f"{dataset}_{run}.csv")) for run in runs],
                   ignore_index=True)
    df["model"] = pd.Categorical(df["model"], categories=runs, ordered=True)
    return df


def _scores(label, pred, score):
    """Image-level numbers of one run from arrays of label, prediction (0/1) and score."""
    tp = int(((pred == 1) & (label == 1)).sum())
    fp = int(((pred == 1) & (label == 0)).sum())
    n_def, n_norm = int((label == 1).sum()), int((label == 0).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(n_def, 1)
    return {"recall": recall, "false_alarm_rate": fp / max(n_norm, 1), "precision": precision,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "auroc": roc_auc_score(label, score), "ap": average_precision_score(label, score),
            "found": tp, "defects": n_def, "false_alarms": fp, "normals": n_norm}


def summary_table(df):
    """One row per run: defects found, false alarms, recall, precision, F1, AUROC, AP and answer parse rate."""
    rows = {}
    for run, g in df.groupby("model", observed=True):
        rows[run] = {**_scores(g["label"].to_numpy(), g["prediction"].to_numpy(), g["score"].to_numpy()),
                     "parse_ok": g["parse_ok"].mean()}
    table = pd.DataFrame(rows).T.rename_axis("run")
    counts = ["found", "defects", "false_alarms", "normals"]
    table[counts] = table[counts].astype(int)
    return table
