"""Plotting helpers for EDA and failure analysis."""

import json
import os

import cv2
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from torchvision.utils import make_grid

from .boxes import normalized_to_pixels

CROP_PAD_PX = 20  # extra pixels kept around each box when cropping, tiny defects need context


def _read_rgb_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show_sample_images(data: pd.DataFrame, num_images=3, filter_data=None, show_boxes=True,
                       crop_boxes=False, save_plot=None, base_dir=None, random_state=42):
    """Show random images from a split.csv style DataFrame with their image_id and label.

    data: DataFrame with columns image_id, label, path and boxes (YOLO format, JSON string).
    num_images: how many random images to show.
    filter_data: [column, value] to keep only matching rows, for example ["label", 1].
    show_boxes: draw the defect boxes on the full image.
    crop_boxes: also show every box as a crop (pixel coordinates) next to its image.
    save_plot: None does not save, True saves sample_images.png in os.getcwd(),
        a string saves to that file path (folders are created).
    base_dir: folder the "path" column is relative to (the bench folder).
    random_state: seed for the random sample, so the same images come back every run.
    """
    
    df = data[data["path"].notna()] # Skip NaN Values
    if filter_data is not None:
        column, value = filter_data
        df = df[df[column] == value]
    if df.empty:
        raise ValueError("no rows left to show after filtering")
    df = df.sample(n=min(num_images, len(df)), random_state=random_state)

    rows = []
    for _, r in df.iterrows():
        rel = str(r["path"]).replace("\\", os.sep).replace("/", os.sep)  # csv may hold Windows paths
        img = _read_rgb_image(os.path.join(base_dir, rel) if base_dir else rel)
        h, w = img.shape[:2]
        boxes = normalized_to_pixels(json.loads(r["boxes"]), w, h) if isinstance(r["boxes"], str) else []
        rows.append((r, img, boxes))

    n_cols = 1 + (max(len(b) for _, _, b in rows) if crop_boxes else 0)
    n_cols = max(n_cols, 1)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(5 * n_cols, 4 * len(rows)), squeeze=False)

    for i, (r, img, boxes) in enumerate(rows):
        shown = img.copy()
        # For Showing the boxes
        if show_boxes:
            thickness = max(2, img.shape[1] // 400)
            for x0, y0, x1, y1 in boxes:
                cv2.rectangle(shown, (x0, y0), (x1, y1), (255, 0, 0), thickness)
        axes[i, 0].imshow(shown)
        axes[i, 0].set_title(f"{r['image_id']} | label {r['label']}", fontsize=10)

        # Crop For Each Box 
        for j in range(1, n_cols):
            ax = axes[i, j]
            if crop_boxes and j - 1 < len(boxes):
                x0, y0, x1, y1 = boxes[j - 1]
                ih, iw = img.shape[:2]
                crop = img[max(0, y0 - CROP_PAD_PX):min(ih, y1 + CROP_PAD_PX),
                           max(0, x0 - CROP_PAD_PX):min(iw, x1 + CROP_PAD_PX)]
                ax.imshow(crop)
                ax.set_title(f"box {j}: {x1 - x0}x{y1 - y0} px", fontsize=10)
            ax.axis("off")
        axes[i, 0].axis("off")

    fig.tight_layout()

    if save_plot is not None and save_plot is not False:
        out = os.path.join(os.getcwd(), "sample_images.png") if save_plot is True else str(save_plot)
        folder = os.path.dirname(os.path.abspath(out))
        os.makedirs(folder, exist_ok=True)
        fig.savefig(out, dpi=120, bbox_inches="tight")
        print(f"saved: {out}")

    plt.show()


def show_thumbnail_grid(paths, n_cols=20, thumb_width=160, title=None, save_plot=None):
    """Many images as small thumbnails in one grid, to scan a whole group by eye (for example all rotated boards).

    paths: full image paths. save_plot follows the show_sample_images rules.
    """
    thumbs = []
    for p in paths:
        img = _read_rgb_image(p)
        h, w = img.shape[:2]
        thumbs.append(cv2.resize(img, (thumb_width, int(h * thumb_width / w)), interpolation=cv2.INTER_AREA))
    th, tw = thumbs[0].shape[:2]
    n_rows = (len(thumbs) + n_cols - 1) // n_cols
    sheet = np.full((n_rows * th, n_cols * tw, 3), 255, np.uint8)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, n_cols)
        sheet[r * th:r * th + t.shape[0], c * tw:c * tw + t.shape[1]] = t[:th, :tw]

    fig = plt.figure(figsize=(n_cols * tw / 100, n_rows * th / 100 + 0.6))
    plt.imshow(sheet)
    plt.axis("off")
    if title:
        plt.title(title)
    if save_plot is not None and save_plot is not False:
        out = os.path.join(os.getcwd(), "thumbnails.png") if save_plot is True else str(save_plot)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        fig.savefig(out, dpi=100, bbox_inches="tight")
        print(f"saved: {out}")
    plt.show()


def show_color_vs_gray(data: pd.DataFrame, num_images=4, filter_data=None, save_plot=None, base_dir=None,
                       random_state=42):
    """For random images, show the full image and the crop of its largest box, in color and in grayscale.

    Same data, filter_data, save_plot, base_dir and random_state rules as show_sample_images.
    Images without boxes show the full image only.
    """
    df = data[data["path"].notna()]
    if filter_data is not None:
        column, value = filter_data
        df = df[df[column] == value]
    if df.empty:
        raise ValueError("no rows left to show after filtering")
    df = df.sample(n=min(num_images, len(df)), random_state=random_state)

    fig, axes = plt.subplots(len(df), 4, figsize=(18, 3.6 * len(df)), squeeze=False)
    for i, (_, r) in enumerate(df.iterrows()):
        rel = str(r["path"]).replace("\\", os.sep).replace("/", os.sep)
        img = _read_rgb_image(os.path.join(base_dir, rel) if base_dir else rel)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        h, w = img.shape[:2]
        boxes = normalized_to_pixels(json.loads(r["boxes"]), w, h) if isinstance(r["boxes"], str) else []

        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"{r['image_id']} | color", fontsize=10)
        axes[i, 1].imshow(gray, cmap="gray")
        axes[i, 1].set_title("grayscale", fontsize=10)
        if boxes:
            x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            ys = slice(max(0, y0 - CROP_PAD_PX), min(h, y1 + CROP_PAD_PX))
            xs = slice(max(0, x0 - CROP_PAD_PX), min(w, x1 + CROP_PAD_PX))
            axes[i, 2].imshow(img[ys, xs])
            axes[i, 2].set_title(f"largest box {x1 - x0}x{y1 - y0} px | color", fontsize=10)
            axes[i, 3].imshow(gray[ys, xs], cmap="gray")
            axes[i, 3].set_title("grayscale", fontsize=10)
        for ax in axes[i]:
            ax.axis("off")

    fig.tight_layout()
    if save_plot is not None and save_plot is not False:
        out = os.path.join(os.getcwd(), "color_vs_gray.png") if save_plot is True else str(save_plot)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        fig.savefig(out, dpi=120, bbox_inches="tight")
        print(f"saved: {out}")
    plt.show()


def _save_figure(fig, save_plot, default_name):
    """Save rule shared by the training plots: None/False no save, True to os.getcwd(), str to that path."""
    if save_plot is None or save_plot is False:
        return
    out = os.path.join(os.getcwd(), default_name) if save_plot is True else str(save_plot)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved: {out}")


def plot_training_history(history: pd.DataFrame, save_plot=None):
    """Loss (train and val) and val AUROC per epoch, from the history returned by fit().

    Epochs that became the best are marked with a star; the dashed line is the saved best.pt epoch.
    """
    best = history[history["best"].fillna("") != ""]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="train")
    axes[0].plot(history["epoch"], history["val_loss"], marker="o", label="val")
    axes[0].plot(best["epoch"], best["val_loss"], "*", ms=14, color="gold", mec="black", label="new best")
    axes[0].set(title="BCE loss", xlabel="epoch")
    axes[1].plot(history["epoch"], history["val_auroc"], marker="o", label="val AUROC")
    axes[1].plot(best["epoch"], best["val_auroc"], "*", ms=14, color="gold", mec="black", label="new best")
    axes[1].set(title="val AUROC", xlabel="epoch")
    for ax in axes:
        if len(best):
            ax.axvline(best["epoch"].iloc[-1], ls="--", color="gray", label="saved epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    _save_figure(fig, save_plot, "training_history.png")
    plt.show()


def plot_roc_pr(labels, scores, title="", save_plot=None):
    """ROC curve and precision-recall curve for one set of image scores."""
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, label=f"AUROC {roc_auc_score(labels, scores):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(title=f"ROC {title}", xlabel="false positive rate", ylabel="true positive rate")
    axes[1].plot(recall, precision, label=f"AP {average_precision_score(labels, scores):.3f}")
    axes[1].axhline(np.mean(labels), ls="--", color="gray", label="random")
    axes[1].set(title=f"Precision-recall {title}", xlabel="recall", ylabel="precision")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    _save_figure(fig, save_plot, "roc_pr.png")
    plt.show()


def plot_confusion_matrix(labels, scores, threshold, title="", save_plot=None):
    """2 x 2 counts (normal / defective) at the given score threshold."""
    labels = np.asarray(labels).astype(int)
    pred = (np.asarray(scores) >= threshold).astype(int)
    cm = np.array([[((labels == t) & (pred == p)).sum() for p in (0, 1)] for t in (0, 1)])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for t in (0, 1):
        for p in (0, 1):
            ax.text(p, t, cm[t, p], ha="center", va="center", fontsize=16,
                    color="white" if cm[t, p] > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["normal", "defective"], yticklabels=["normal", "defective"],
           xlabel="predicted", ylabel="true", title=f"{title} threshold {threshold:.3f}")
    fig.tight_layout()
    _save_figure(fig, save_plot, "confusion_matrix.png")
    plt.show()


def show_batch(images, labels, n_cols=4, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), save_plot=None):
    """One DataLoader batch in a grid (torchvision make_grid), title = label of each image left to right.

    images: normalized tensor (B, 3, H, W); mean and std undo the normalization for display.
    """
    x = images.detach().cpu() * torch.tensor(std).view(1, 3, 1, 1) + torch.tensor(mean).view(1, 3, 1, 1)
    grid = make_grid(x.clamp(0, 1), nrow=n_cols, padding=8, pad_value=1.0)
    names = ["defective" if int(v) == 1 else "normal" for v in labels]
    fig, ax = plt.subplots(figsize=(6 * n_cols, 5 * -(-len(names) // n_cols)))
    ax.imshow(grid.permute(1, 2, 0).numpy())
    ax.set_title(" | ".join(names), fontsize=14)
    ax.axis("off")
    fig.tight_layout()
    _save_figure(fig, save_plot, "train_batch.png")
    plt.show()


def show_detections(df, num_images=4, outcome=None, random_state=42, save_plot=None):
    """True boxes (green) next to predicted boxes (red, with confidence) for images from apply_conf.

    outcome: "TP", "FN", "FP" or "TN" to show only that kind, None for any.
    Each row is the full image and a zoom on the area of the true and predicted boxes,
    so the difference between them is visible. The title gives the image score and each
    true box's best IoU with a prediction (0 = missed).
    """
    rows = df if outcome is None else df[df["outcome"] == outcome]
    if rows.empty:
        print(f"no images with outcome {outcome}")
        return
    rows = rows.sample(n=min(num_images, len(rows)), random_state=random_state)

    fig, axes = plt.subplots(len(rows), 2, figsize=(16, 5.5 * len(rows)), squeeze=False)
    for ax_row, (_, r) in zip(axes, rows.iterrows()):
        img = _read_rgb_image(r["path"])
        thick = max(2, img.shape[1] // 400)
        for x0, y0, x1, y1 in r["true_boxes"]:
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 200, 0), thick)
        for x0, y0, x1, y1, c in r["kept_boxes"]:
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (230, 0, 0), thick)
            cv2.putText(img, f"{c:.2f}", (int(x0), max(int(y0) - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 0, 0), 2)

        ious = ", ".join(f"{i:.2f}" for i in r["best_iou"]) or "-"
        ax_row[0].imshow(img)
        ax_row[0].set_title(f"{r['image_id']} | {r['outcome']} | {r['defect_type']} | score {r['score']:.2f}\n"
                            f"true {r['n_true']} (green), predicted {r['n_pred']} (red) | best IoU per true box: {ious}")

        # zoom on every box of the image (true and predicted), with some margin
        boxes = [b[:4] for b in r["true_boxes"]] + [b[:4] for b in r["kept_boxes"]]
        if boxes:
            pad = 60
            x0 = max(int(min(b[0] for b in boxes)) - pad, 0)
            y0 = max(int(min(b[1] for b in boxes)) - pad, 0)
            x1 = min(int(max(b[2] for b in boxes)) + pad, img.shape[1])
            y1 = min(int(max(b[3] for b in boxes)) + pad, img.shape[0])
            ax_row[1].imshow(img[y0:y1, x0:x1])
            ax_row[1].set_title("zoom on the boxes")
        for ax in ax_row:
            ax.axis("off")
    fig.tight_layout()
    _save_figure(fig, save_plot, "detections.png")
    plt.show()


def show_image_predictions(df, threshold, num_images=16, n_cols=4, random_state=42, save_plot=None):
    """Grid of images with the model's prediction, for image-level models (no boxes).

    df: one row per image with path, label, defect_type and score (an "answer" column, if present,
    is shown too). Half of the sample is defective, half normal. The title is green when the
    prediction (score >= threshold) is right and red when it is wrong.
    """
    half = num_images // 2
    rows = pd.concat([g.sample(n=min(half, len(g)), random_state=random_state) for _, g in df.groupby("label")])
    n_rows = int(np.ceil(len(rows) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3.6 * n_rows), squeeze=False)
    for ax, (_, r) in zip(axes.flat, rows.iterrows()):
        pred = int(r["score"] >= threshold)
        title = (f"{r['image_id']}\ntrue: {r['defect_type']} | pred: {'defect' if pred else 'normal'}\n"
                 f"score {r['score']:.3g}" + (f" | answer: {r['answer']}" if "answer" in r else ""))
        ax.imshow(_read_rgb_image(r["path"]))
        ax.set_title(title, fontsize=9, color="green" if pred == r["label"] else "red")
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(f"defect if score >= {threshold:.3g} (threshold picked on val)", fontsize=13)
    fig.tight_layout()
    _save_figure(fig, save_plot, "image_predictions.png")
    plt.show()


def show_crop_examples(raw_images, crop_boxes, cropped_images, titles, save_plot=None):
    """Each row: the upright raw image with its crop box (red) and the cropped, resized result.

    raw_images and cropped_images are BGR arrays; crop_boxes are (x0, y0, x1, y1) in raw pixels.
    """
    fig, axes = plt.subplots(len(raw_images), 2, figsize=(16, 5 * len(raw_images)), squeeze=False)
    for ax_row, raw, box, cropped, title in zip(axes, raw_images, crop_boxes, cropped_images, titles):
        shown = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        cv2.rectangle(shown, box[:2], box[2:], (230, 0, 0), max(2, raw.shape[1] // 300))
        ax_row[0].imshow(shown)
        ax_row[0].set_title(f"{title} | raw {raw.shape[1]} x {raw.shape[0]}, crop box in red")
        ax_row[1].imshow(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
        ax_row[1].set_title(f"cropped and resized to {cropped.shape[1]} x {cropped.shape[0]}")
        for ax in ax_row:
            ax.axis("off")
    fig.tight_layout()
    _save_figure(fig, save_plot, "crop_examples.png")
    plt.show()


# ---- comparison of runs (08_results) ----

def _style_axes(ax):
    """Light grid behind the marks, no top and right frame."""
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _segments_cross(a, b, c, d):
    """True if segment a-b crosses segment c-d (points as (x, y))."""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def _place_labels(ax, xs, ys, labels, fontsize=9):
    """Put each label next to its dot at the first spot that stays inside the plot and overlaps no other label or
    dot. Spots further from the dot get a thin leader line, which may not cross another leader line."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    dots = [ax.transData.transform((x, y)) for x, y in zip(xs, ys)]
    placed, lines = [], []
    near = [(8, 4, "left"), (8, -12, "left"), (-8, 4, "right"), (-8, -12, "right")]
    far = [(dx * sx, dy, "left" if sx > 0 else "right") for dx, dy in [(18, 24), (18, -32), (34, 44), (34, -52), (60, 30)]
           for sx in (1, -1)]
    for (x, y, label), dot in zip(zip(xs, ys, labels), dots):
        for dx, dy, ha in near + far:
            is_far = (dx, dy, ha) in far
            line = dict(arrowstyle="-", color="gray", lw=0.8, shrinkA=0, shrinkB=6) if is_far else None
            t = ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, ha=ha,
                            arrowprops=line)
            t.update_positions(renderer)
            box = Text.get_window_extent(t, renderer).expanded(1.05, 1.2)   # the text only, not the leader line
            inside = frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1
            hits_dot = any(box.x0 - 6 < px < box.x1 + 6 and box.y0 - 6 < py < box.y1 + 6 for px, py in dots)
            end = (box.x0 if ha == "left" else box.x1, box.y0)
            crosses = is_far and any(_segments_cross(dot, end, a, b) for a, b in lines)
            if inside and not hits_dot and not crosses and not any(box.overlaps(b) for b in placed):
                placed.append(box)
                if is_far:
                    lines.append((dot, end))
                break
            t.remove()
        else:  # no free spot: keep the first one
            t = ax.annotate(label, (x, y), xytext=near[0][:2], textcoords="offset points", fontsize=fontsize)
            placed.append(t.get_window_extent(renderer))


def _nudge_ties(xs, ys, step):
    """Spread dots that sit on the same point sideways by step, so each one stays visible."""
    xs = list(xs)
    groups = {}
    for i, key in enumerate(zip(xs, ys)):
        groups.setdefault(key, []).append(i)
    for idx in groups.values():
        for k, i in enumerate(idx):
            xs[i] += (k - (len(idx) - 1) / 2) * step
    return xs


# how a run was trained -> (marker, filled), and the legend text
RUN_KINDS = {"color": ("o", True, "trained, color images"),
             "gray": ("o", False, "trained, gray images"),
             "zero-shot": ("X", True, "not trained (zero-shot)")}


def _dot(ax, x, y, color, kind, ms=10):
    """One run as a dot: filled circle = trained on color, open circle = trained on gray, X = not trained."""
    marker, filled, _ = RUN_KINDS[kind]
    ax.plot(x, y, marker, ms=ms + (1 if marker == "X" else 0), color=color, mfc=color if filled else "white",
            mec=color, mew=2, zorder=3)


def _legend(ax, family_colors, kinds):
    """Two legends right of the plot: the color of each model family, and the shape of each kind of run."""
    from matplotlib.lines import Line2D
    family = [Line2D([], [], ls="", marker="s", ms=10, color=c, label=f) for f, c in family_colors.items()]
    shapes = []
    for kind in RUN_KINDS:
        if kind in set(kinds.values()):
            marker, filled, text = RUN_KINDS[kind]
            shapes.append(Line2D([], [], ls="", marker=marker, ms=10, color="#444444",
                                 mfc="#444444" if filled else "white", mew=2, label=text))
    first = ax.legend(handles=family, title="Model family", loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False,
                      alignment="left")
    ax.add_artist(first)
    ax.legend(handles=shapes, title="Training", loc="upper left", bbox_to_anchor=(1.02, 0.45), frameon=False,
              alignment="left")


def plot_metric_ci(value, low, high, colors, kinds, family_colors, title="", xlabel="", xlim=None, save_plot=None):
    """One horizontal dot per run with its bootstrap interval, best value on top.

    value, low, high: Series indexed by run. colors: run -> color of its family. kinds: run -> "color", "gray" or
    "zero-shot" (sets the marker, see RUN_KINDS). family_colors: family -> color, for the legend.
    """
    order = value.sort_values().index
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(order) + 1.6))
    for y, run in enumerate(order):
        ax.plot([low[run], high[run]], [y, y], color=colors[run], lw=2, solid_capstyle="round")
        _dot(ax, value[run], y, colors[run], kinds[run], ms=9)
        ax.text(high[run], y, f"  {value[run]:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(order)), order)
    ax.set(title=title, xlabel=xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    _style_axes(ax)
    _legend(ax, family_colors, kinds)
    fig.tight_layout()
    _save_figure(fig, save_plot, "metric_ci.png")
    plt.show()


def plot_found_vs_false_alarms(summary, colors, kinds, family_colors, title="", save_plot=None):
    """Defects found (out of all defective test images) against false alarms (out of all normal ones), one dot per
    run, named by the legend (color = model family, shape = training). Top left is best. Runs with the same counts
    are nudged sideways so each dot shows. colors, kinds, family_colors: as in plot_metric_ci."""
    fig, ax = plt.subplots(figsize=(12, 6.5))
    xs = _nudge_ties(summary["false_alarms"], summary["found"], step=0.6)
    for x, (run, r) in zip(xs, summary.iterrows()):
        _dot(ax, x, r["found"], colors[run], kinds[run])
    n_def, n_norm = int(summary["defects"].iloc[0]), int(summary["normals"].iloc[0])
    ax.set(title=title, xlabel=f"false alarms (normal boards flagged, out of {n_norm})",
           ylabel=f"defects found (out of {n_def})")
    ax.set_xlim(-2, summary["false_alarms"].max() * 1.25)
    ax.set_ylim(summary["found"].min() - 1, n_def + 0.5)
    _style_axes(ax)
    _legend(ax, family_colors, kinds)
    fig.tight_layout()
    _save_figure(fig, save_plot, "found_vs_false_alarms.png")
    plt.show()


def plot_recall_heatmap(found, total, title="", save_plot=None):
    """Defects found per defect type (rows) and run (columns), cell text 'found / total', shade = share found."""
    share = found / total
    fig, ax = plt.subplots(figsize=(1.1 * found.shape[1] + 3, 0.55 * found.shape[0] + 2))
    ax.imshow(share.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(found.shape[0]):
        for j in range(found.shape[1]):
            ax.text(j, i, f"{found.iat[i, j]}/{total.iat[i, j]}", ha="center", va="center", fontsize=9,
                    color="white" if share.iat[i, j] > 0.6 else "black")
    ax.set_xticks(range(found.shape[1]), found.columns, rotation=35, ha="right")
    ax.set_yticks(range(found.shape[0]), found.index)
    ax.set_title(title)
    fig.tight_layout()
    _save_figure(fig, save_plot, "recall_by_defect.png")
    plt.show()


def plot_quality_vs_compute(quality, gflops, colors, kinds, family_colors, ylabel="", title="", save_plot=None):
    """Quality against compute per image (log scale), one labeled dot per run. colors, kinds, family_colors: as in
    plot_metric_ci."""
    fig, ax = plt.subplots(figsize=(11, 6))
    for run in quality.index:
        _dot(ax, gflops[run], quality[run], colors[run], kinds[run])
    ax.set_xscale("log")
    ax.set(title=title, xlabel="GFLOPs per image (log scale)", ylabel=ylabel)
    _style_axes(ax)
    _legend(ax, family_colors, {r: kinds[r] for r in quality.index})
    fig.tight_layout()
    _place_labels(ax, gflops[quality.index], quality, quality.index)
    _save_figure(fig, save_plot, "quality_vs_compute.png")
    plt.show()


def show_hard_images(table, bench_dir, n_runs, n_cols=3, save_plot=None):
    """Grid of test images with how many runs got each one wrong. Defect boxes are drawn in red.

    table: rows from error_overlap joined with the split columns boxes and path (relative to bench_dir).
    """
    n_rows = int(np.ceil(len(table) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows), squeeze=False)
    for ax, (image_id, r) in zip(axes.flat, table.iterrows()):
        img = _read_rgb_image(os.path.join(bench_dir, r["path"]))
        h, w = img.shape[:2]
        for x0, y0, x1, y1 in normalized_to_pixels(json.loads(r["boxes"]), w, h) if r["label"] == 1 else []:
            cv2.rectangle(img, (x0 - CROP_PAD_PX, y0 - CROP_PAD_PX), (x1 + CROP_PAD_PX, y1 + CROP_PAD_PX),
                          (230, 30, 30), 4)
        kind = "missed defect" if r["label"] == 1 else "false alarm"
        ax.imshow(img)
        ax.set_title(f"{image_id} ({r['defect_type']})\n{kind} in {r['runs wrong']} of {n_runs} runs", fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    _save_figure(fig, save_plot, "hard_images.png")
    plt.show()
