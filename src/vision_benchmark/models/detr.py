"""RF-DETR detector (transformer, DINOv2 backbone) used as an image-level defect model, like YOLO."""

import glob
import json
import os

import pandas as pd
from PIL import Image

from ..utils.boxes import normalized_to_pixels


def predict_rfdetr(model, data, bench_dir, mode, min_conf=0.01):
    """Run a trained RF-DETR model on every image in data and keep all boxes above min_conf.

    Same output as predict_yolo (one row per image, true and predicted boxes in pixels,
    score = highest box confidence), so apply_conf, detection_summary, recall_by_type and
    show_detections work unchanged.
    """
    column = "path_gray" if mode == "gray" else "path"
    rows = []
    for r in data.to_dict("records"):
        path = os.path.join(bench_dir, r[column])
        image = Image.open(path).convert("RGB")
        det = model.predict(image, threshold=min_conf)
        w, h = image.size
        true_boxes = [list(map(float, b)) for b in normalized_to_pixels(json.loads(r["boxes"]), w, h)]
        pred_boxes = [list(map(float, box)) + [float(conf)] for box, conf in zip(det.xyxy, det.confidence)]
        rows.append({"image_id": r["image_id"], "label": r["label"], "defect_type": r["defect_type"],
                     "has_small_box": r["has_small_box"], "path": path, "true_boxes": true_boxes,
                     "pred_boxes": pred_boxes, "score": max((b[4] for b in pred_boxes), default=0.0)})
    return pd.DataFrame(rows)


def read_tensorboard(run_dir):
    """All scalars RF-DETR logged to TensorBoard in run_dir, one row per step and one column per tag."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    frames = []
    for path in glob.glob(os.path.join(run_dir, "**", "events.out.tfevents.*"), recursive=True):
        acc = EventAccumulator(path, size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags()["scalars"]:
            frames.append(pd.DataFrame([(e.step, e.value) for e in acc.Scalars(tag)], columns=["step", tag]))
    if not frames:
        return pd.DataFrame()
    history = frames[0]
    for f in frames[1:]:
        history = history.merge(f, on="step", how="outer")
    return history.groupby("step").last().reset_index()


def epoch_seconds(run_dir, tag="val/mAP_50_95"):
    """Seconds per epoch (train + val) from the wall-clock times of the per-epoch val metric in the TensorBoard logs."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    times = []
    for path in glob.glob(os.path.join(run_dir, "**", "events.out.tfevents.*"), recursive=True):
        acc = EventAccumulator(path, size_guidance={"scalars": 0})
        acc.Reload()
        if tag in acc.Tags()["scalars"]:
            times += [e.wall_time for e in acc.Scalars(tag)]
    return pd.Series(sorted(times)).diff().dropna()
