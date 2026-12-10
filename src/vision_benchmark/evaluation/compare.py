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


def _wide(df, column):
    """image x run table of one column, images in a fixed order."""
    return df.pivot(index="image_id", columns="model", values=column).sort_index()


def bootstrap_ci(df, metrics=("recall", "false_alarm_rate", "f1", "auroc", "ap"), n_boot=2000, level=0.95, seed=42):
    """Percentile bootstrap interval of each metric per run. Returns (low, high) tables, runs x metrics."""
    label = _wide(df, "label").iloc[:, 0].to_numpy()
    pred, score = _wide(df, "prediction"), _wide(df, "score")
    runs = list(pred.columns)
    pos, neg = np.flatnonzero(label == 1), np.flatnonzero(label == 0)
    rng = np.random.default_rng(seed)
    draws = {r: {m: [] for m in metrics} for r in runs}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for r in runs:
            s = _scores(label[idx], pred[r].to_numpy()[idx], score[r].to_numpy()[idx])
            for m in metrics:
                draws[r][m].append(s[m])
    q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    low = pd.DataFrame({r: {m: np.percentile(draws[r][m], q[0]) for m in metrics} for r in runs}).T
    high = pd.DataFrame({r: {m: np.percentile(draws[r][m], q[1]) for m in metrics} for r in runs}).T
    return low.rename_axis("run"), high.rename_axis("run")


def paired_difference(df, run_a, run_b, metric="auroc", n_boot=2000, level=0.95, seed=42):
    """Difference run_a - run_b of one metric on the same bootstrap resamples: estimate, interval and the share of
    resamples where run_a is better. An interval that crosses 0 means the test set cannot tell the two apart."""
    label = _wide(df, "label").iloc[:, 0].to_numpy()
    pred, score = _wide(df, "prediction"), _wide(df, "score")
    pos, neg = np.flatnonzero(label == 1), np.flatnonzero(label == 0)
    rng = np.random.default_rng(seed)

    def value(run, idx):
        return _scores(label[idx], pred[run].to_numpy()[idx], score[run].to_numpy()[idx])[metric]

    full = np.arange(len(label))
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs.append(value(run_a, idx) - value(run_b, idx))
    q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    return {"run_a": run_a, "run_b": run_b, "metric": metric, "difference": value(run_a, full) - value(run_b, full),
            "low": np.percentile(diffs, q[0]), "high": np.percentile(diffs, q[1]),
            "a_better_share": float(np.mean(np.asarray(diffs) > 0))}


def recall_by_defect(df, split_df):
    """Defects found / total per defect type and for images with a small box, one column per run."""
    info = split_df.set_index("image_id")[["defect_type", "has_small_box"]]
    d = df[df["label"] == 1].join(info, on="image_id")
    d["small box"] = np.where(d["has_small_box"], "small box", "larger boxes only")
    parts = []
    for column in ["defect_type", "small box"]:
        found = d.groupby([column, "model"], observed=True)["prediction"].sum().unstack()
        total = d.groupby([column, "model"], observed=True)["prediction"].size().unstack()
        found.index = [f"{v} ({total.loc[v].iloc[0]})" for v in found.index]
        total.index = found.index
        parts.append((found, total))
    found = pd.concat([p[0] for p in parts])
    total = pd.concat([p[1] for p in parts])
    return found.astype(int), total.astype(int)


def error_overlap(df, split_df):
    """Per test image: how many runs got it wrong (missed defect or false alarm), worst images first."""
    wrong = (df["prediction"] != df["label"]).astype(int)
    t = df.assign(wrong=wrong).pivot(index="image_id", columns="model", values="wrong")
    out = split_df.set_index("image_id").loc[t.index, ["label", "defect_type", "has_small_box", "path"]]
    out["runs wrong"] = t.sum(axis=1)
    out["wrong in"] = t.apply(lambda r: ", ".join(c for c in t.columns if r[c]), axis=1)
    return out.sort_values(["runs wrong", "label"], ascending=False)


def load_speed(speed_dir, runs, dataset="pcb1"):
    """Speed tables saved by the model notebooks, one row per run. The weights memory column is renamed to one
    name and its precision kept in its own column. A cloud model has no weights on our GPU: its precision is
    "cloud" and its own columns (cost, tokens) are kept, empty for the other runs."""
    tables = []
    for path in sorted(os.listdir(speed_dir)):
        if path.startswith(dataset + "_") and path.endswith(".csv"):
            t = pd.read_csv(os.path.join(speed_dir, path), index_col="model")
            col = next((c for c in t.columns if c.startswith("weights on GPU")), None)
            t["weights precision"] = col.split(", ")[1].split(" ")[0] if col else "cloud"
            tables.append(t.rename(columns={col: "weights on GPU (MB)"}) if col else t)
    return pd.concat(tables).loc[runs].rename_axis("run")
