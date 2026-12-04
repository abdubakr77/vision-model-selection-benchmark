"""Open VLMs (Qwen3-VL, PaliGemma 2) as defect classifiers: yes/no prompt, zero-shot scoring and LoRA fine-tuning.

The model answers one word, "yes" (defect) or "no". The score of an image is the probability of "yes"
against "no" for the first answer token, read from the logits without generating text. That gives a
number per image, so AUROC and a threshold picked on val can be used.
"""

import math
import os
import time

import pandas as pd
import torch
from PIL import Image
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

from .classifier import better_epoch, warmup_cosine

PROMPT = ("This is a photo of a printed circuit board from a factory inspection camera. "
          "Does the board have any defect, such as a bent or missing pin, a scratch, or melted solder? "
          "Answer with one word: yes or no.")

# PaliGemma 2 has no chat template: "answer en" is the task prefix of the question answering it was trained on.
# "<image>" marks where the processor puts the image tokens; it adds the BOS token and a newline after the prompt.
PALIGEMMA_PROMPT = ("<image>answer en Does this printed circuit board have a defect, such as a bent or missing pin, "
                    "a scratch, or melted solder? Answer yes or no.")

# LoRA on the language model only: attention and MLP of every layer. The vision encoder and the
# merger (projector) stay frozen, so the model cannot memorize the few training images through them.
# Same module names in Qwen3-VL and PaliGemma 2.
LORA_TARGETS = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


class VLMDataset(torch.utils.data.Dataset):
    """Images of one split from bench/split.csv as (PIL image, label). mode "gray" or "color"."""

    def __init__(self, bench_dir, split, mode):
        df = pd.read_csv(os.path.join(bench_dir, "split.csv"))
        self.df = df[df["split"] == split].reset_index(drop=True)
        column = "path_gray" if mode == "gray" else "path"
        self.paths = [os.path.join(bench_dir, p) for p in self.df[column]]
        self.labels = self.df["label"].to_numpy()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return Image.open(self.paths[i]).convert("RGB"), int(self.labels[i])


class VLMCollate:
    """Turns a list of (image, label) into processor inputs that end where the answer starts, so the next
    token the model predicts is the answer.

    chat=True (Qwen3-VL): one user turn with the image and the prompt, then the assistant prefix from the
    chat template. chat=False (PaliGemma 2): the prompt is used as is.
    """

    def __init__(self, processor, prompt=PROMPT, chat=True):
        self.processor = processor
        if chat:
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            self.text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            self.text = prompt

    def __call__(self, items):
        images, labels = zip(*items)
        batch = self.processor(text=[self.text] * len(images), images=list(images), padding=True,
                               return_tensors="pt")
        batch.pop("labels", None)   # PaliGemma's processor adds text labels; the loss here uses the first answer token
        return batch, torch.tensor(labels, dtype=torch.float32)


def make_vlm_loader(dataset, processor, batch, shuffle, workers, seed=42, prompt=PROMPT, chat=True):
    """DataLoader with a seeded shuffle and the prompt collate."""
    return torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                                       collate_fn=VLMCollate(processor, prompt, chat),
                                       generator=torch.Generator().manual_seed(seed))


def load_vlm(name, device="cuda", attn_implementation="sdpa"):
    """Model in bfloat16 and its processor. Left padding keeps the answer position at the end of every row.

    attn_implementation "eager" for PaliGemma 2: its Gemma 2 language model caps the attention logits,
    which the sdpa kernel does not do.
    """
    processor = AutoProcessor.from_pretrained(name)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16,
                                                        attn_implementation=attn_implementation)
    return model.to(device), processor


def answer_ids(processor):
    """Token ids of the two answers. Lists, so "Yes" and "yes" both count when scoring."""
    def ids(words):
        out = []
        for w in words:
            tok = processor.tokenizer.encode(w, add_special_tokens=False)
            assert len(tok) == 1, f"{w!r} is {len(tok)} tokens"
            out.append(tok[0])
        return out
    return {"yes": ids(["yes", "Yes"]), "no": ids(["no", "No"])}


def add_lora(model, r, alpha, dropout, gradient_checkpointing=False):
    """Freeze the whole model and add LoRA adapters to the language model (LORA_TARGETS).

    The adapters are kept in float32 for stable updates; the frozen weights stay bfloat16.
    """
    from peft import LoraConfig, get_peft_model   # only needed for training

    model.requires_grad_(False)
    model.config.use_cache = False
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                             target_modules=LORA_TARGETS, bias="none"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def load_adapter(model, adapter_dir):
    """Load saved LoRA weights (from fit_vlm) into a model that already has adapters."""
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(model, load_file(os.path.join(adapter_dir, "adapter_model.safetensors")))


def next_token_logits(model, batch, device="cuda"):
    """Logits of the first answer token, shape (batch, vocab). Only the last position is computed."""
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**batch, logits_to_keep=1, use_cache=False)
    return out.logits[:, -1, :].float()


def yes_probability(logits, ids):
    """P(yes) against P(no) from first-token logits."""
    two = torch.stack([logits[:, ids["no"]].logsumexp(1), logits[:, ids["yes"]].logsumexp(1)], dim=1)
    return two.softmax(1)[:, 1]


@torch.no_grad()
def predict_vlm(model, loader, ids, processor, device="cuda"):
    """Score every image. Returns (scores, labels, BCE loss of the scores, answers).

    answers is the token the model would write first (greedy over the whole vocabulary), to check
    it really answers yes or no.
    """
    model.eval()
    scores, labels, answers = [], [], []
    for batch, y in tqdm(loader, desc="predict", leave=False):
        logits = next_token_logits(model, batch, device)
        scores.append(yes_probability(logits, ids).cpu())
        labels.append(y)
        answers += processor.tokenizer.convert_ids_to_tokens(logits.argmax(1).tolist())
    scores, labels = torch.cat(scores), torch.cat(labels)
    loss = torch.nn.functional.binary_cross_entropy(scores.clamp(1e-7, 1 - 1e-7), labels).item()
    return scores.numpy(), labels.numpy(), loss, answers


def fit_vlm(model, processor, train_loader, val_loader, ids, epochs, lr, weight_decay, accum_steps, warmup_epochs,
            run_dir, patience=3, auroc_floor=0.98, auroc_tol=0.005, min_loss_drop=0.05, max_loss_rise=0.2,
            device="cuda"):
    """Train the LoRA adapters with AdamW, warmup + cosine LR, bfloat16 autocast and gradient accumulation.

    Train loss: cross-entropy of the first answer token over the whole vocabulary, target "yes" or "no",
    so the model learns to write the answer and not only to rank. Val loss: BCE of P(yes), the same
    quantity as the Swin val loss. Best epoch and early stopping follow better_epoch (classifier.py).
    The best adapters are saved in run_dir/adapter. Prints one line per epoch and saves history.csv.
    """
    os.makedirs(run_dir, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / accum_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(updates_per_epoch * warmup_epochs, updates_per_epoch * epochs))
    target_ids = torch.tensor([ids["no"][0], ids["yes"][0]], device=device)   # lowercase "no" / "yes"

    print(f"trainable parameters: {sum(p.numel() for p in params) / 1e6:.1f}M "
          f"of {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    print(f"monitor: val AUROC until it reaches {auroc_floor}. After that a new best needs either AUROC up by "
          f"{auroc_tol} with val loss at most {100 * max_loss_rise:.0f}% higher, or AUROC within {auroc_tol} of "
          f"its peak with val loss at least {100 * min_loss_drop:.0f}% lower than the best epoch")
    print(f"early stopping: patience {patience}" if patience else "early stopping: off")

    history = []
    best_auroc, best_loss, best_epoch, peak_auroc, wait = -1.0, float("inf"), 0, -1.0, 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, seen = 0.0, 0
        for i, (batch, y) in tqdm(enumerate(train_loader, 1), total=len(train_loader), desc=f"epoch {epoch}"):
            logits = next_token_logits(model, batch, device)
            loss = torch.nn.functional.cross_entropy(logits, target_ids[y.long().to(device)])
            (loss / accum_steps).backward()
            if i % accum_steps == 0 or i == len(train_loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            total += loss.item() * len(y)
            seen += len(y)

        scores, labels, val_loss, _ = predict_vlm(model, val_loader, ids, processor, device)
        auroc = roc_auc_score(labels, scores)
        reason = better_epoch(auroc, val_loss, best_auroc, best_loss, peak_auroc, auroc_floor, auroc_tol,
                              min_loss_drop, max_loss_rise)
        peak_auroc = max(peak_auroc, auroc)
        if reason:
            best_auroc, best_loss, best_epoch, wait = auroc, val_loss, epoch, 0
            model.save_pretrained(os.path.join(run_dir, "adapter"))   # adapters only, a few tens of MB
            status = f"best ({reason})"
        else:
            wait += 1
            status = f"no improvement {wait}/{patience}" if patience else "no improvement"

        row = {"epoch": epoch, "train_loss": total / seen, "val_loss": val_loss, "val_auroc": auroc,
               "lr": optimizer.param_groups[0]["lr"], "time_s": time.time() - start, "best": reason or ""}
        history.append(row)
        print(f"epoch {epoch:2d}/{epochs} | train loss {row['train_loss']:.4f} | val loss {val_loss:.4f} | "
              f"val AUROC {auroc:.4f} | lr {row['lr']:.2e} | {row['time_s']:.0f}s | {status}")

        if patience and wait >= patience:
            print(f"early stop: no new best for {patience} epochs")
            break

    print(f"best epoch {best_epoch}: val AUROC {best_auroc:.4f}, val loss {best_loss:.4f}")
    history = pd.DataFrame(history)
    history.to_csv(os.path.join(run_dir, "history.csv"), index=False)
    return history
