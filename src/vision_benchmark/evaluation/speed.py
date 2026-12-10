"""Speed, compute and memory of a model, estimated from the training run and the model size (no extra GPU run).

- Time per image: from the epoch times in the training log. One epoch runs every train image forward
  and backward (about 3 forward passes of work) and every val image forward once, so
  time per image ~ epoch time / (3 x train images + val images). This is batched throughput on the
  GPU of the training run, not the latency of one image on its own.
- Compute: GFLOPs of one forward pass (1 multiply-add = 2 FLOPs), independent of the GPU.
- Memory: the weights on the GPU in the precision used for inference. Activations for one image
  come on top and are not counted.
- Cloud API cost: tokens per image times the public price per million tokens (thinking tokens are billed as
  output), whatever the free tier charges.
"""

import os


def ms_per_image_from_training(epoch_seconds, n_train, n_val, backward_factor=3.0):
    """Estimated forward time per image (ms) from the time of one training epoch (train + val)."""
    return 1000 * epoch_seconds / (backward_factor * n_train + n_val)


def transformer_gflops(n_tokens, linear_params, n_layers, attn_dim):
    """Forward GFLOPs of a transformer: every token through every linear weight, plus the attention
    scores and weighted sum (4 x tokens^2 x attention width per layer, full attention)."""
    return (2 * linear_params * n_tokens + 4 * n_layers * n_tokens ** 2 * attn_dim) / 1e9


def weights_memory_mb(n_params, bytes_per_param):
    """GPU memory taken by the weights alone (2 bytes for float16 / bfloat16, 4 for float32)."""
    return n_params * bytes_per_param / 2**20


def size_on_disk_mb(paths):
    """Total size of files and folders (all files inside) in MB."""
    total = 0
    for p in paths:
        if os.path.isdir(p):
            total += sum(os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(p) for f in files)
        else:
            total += os.path.getsize(p)
    return total / 2**20


def api_cost_per_1000(tokens_in, tokens_out, price_in_per_m, price_out_per_m):
    """Cost in USD of 1,000 images from the mean tokens per image (input, and output with thinking)."""
    return 1000 * (tokens_in * price_in_per_m + tokens_out * price_out_per_m) / 1e6
