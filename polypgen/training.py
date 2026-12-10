"""Train one whole-image model and save resumable checkpoints."""

import sys
from hashlib import sha256
from math import cos, isfinite, pi
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .models import BENCHMARK_COMMIT, build_model
from .views import FULL_SEED, FULL_UPDATES, MICROBATCH_SIZE, VIEWS_PER_UPDATE


WARMUP_UPDATES = 500
MIN_LR_SCALE = 0.10
SAVE_INTERVAL = 1000


def checkpoint_path(run_dir, architecture, centre):
    return run_dir / f"{architecture}_{centre}_seed{FULL_SEED}_full.pt"


def schedule_digest(dataset):
    return sha256("\n".join(dataset.order).encode("utf-8")).hexdigest()


def loss_per_view(logits, masks, valid):
    if logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("Expected logits shaped (batch, 1, height, width)")
    if masks.shape != logits.shape or valid.shape != logits.shape:
        raise ValueError("Masks and validity must match the logit shape")
    if valid.dtype != torch.bool:
        raise TypeError("The validity mask must be boolean")

    valid = valid.flatten(1)
    logits = logits.float().flatten(1).masked_fill(~valid, 0)
    target = masks.float().flatten(1).masked_fill(~valid, 0)

    pixel_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    valid_count = valid.sum(dim=1).clamp_min(1)
    bce = pixel_bce.masked_fill(~valid, 0).sum(dim=1) / valid_count

    probabilities = logits.sigmoid().masked_fill(~valid, 0)
    area = target.sum(dim=1)
    intersection = (probabilities * target).sum(dim=1)
    denominator = probabilities.sum(dim=1) + area
    denominator = torch.where(area > 0, denominator, 1.0)
    dice_loss = 1 - 2 * intersection / denominator
    dice_weight = 0.5 * (area / 32).clamp_max(1)

    return bce + dice_weight * dice_loss


def make_adamw(model):
    encoder_params = {id(param) for param in model.encoder.parameters()}
    groups = {}
    normalization = (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)

    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue

            lr = 1e-4 if id(param) in encoder_params else 3e-4
            no_decay = name in ("bias", "layer_scale") or isinstance(module, normalization)
            decay = 0.0 if no_decay else 0.01
            groups.setdefault((lr, decay), []).append(param)

    return torch.optim.AdamW([
        {"params": params, "lr": lr, "weight_decay": decay}
        for (lr, decay), params in groups.items()
    ])


def learning_rate_scale(update):
    if update <= WARMUP_UPDATES:
        return update / WARMUP_UPDATES

    progress = (update - WARMUP_UPDATES) / (FULL_UPDATES - WARMUP_UPDATES)
    return MIN_LR_SCALE + (1 - MIN_LR_SCALE) * (1 + cos(pi * progress)) / 2


def save_training_state(path, state):
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint_", delete=False) as temp:
            temp_path = Path(temp.name)
            torch.save(state, temp)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def run_full_training(
    architecture, held_out, device, dataset, split_sha256, full_run_dir, benchmark_dir,
    *, workers, resume,
):
    if len(dataset) != FULL_UPDATES * VIEWS_PER_UPDATE:
        raise RuntimeError(f"Unexpected schedule length for {held_out}")

    run_config = {
        "architecture": architecture,
        "held_out": held_out,
        "seed": FULL_SEED,
        "updates": FULL_UPDATES,
        "warmup_updates": WARMUP_UPDATES,
        "min_lr_scale": MIN_LR_SCALE,
        "views_per_update": VIEWS_PER_UPDATE,
        "microbatch_size": MICROBATCH_SIZE,
        "precision": "float32",
        "split_sha256": split_sha256,
        "schedule_sha256": schedule_digest(dataset),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "gpu": torch.cuda.get_device_name(device),
        "benchmark_commit": BENCHMARK_COMMIT if architecture == "deeplab" else None,
    }
    path = checkpoint_path(full_run_dir, architecture, held_out)
    full_run_dir.mkdir(parents=True, exist_ok=True)

    completed = 0
    prior_seconds = 0.0
    saved = None
    if path.exists():
        if not resume:
            raise FileExistsError(f"Checkpoint already exists at {path}. Use --resume or a different --run-dir.")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["run"] != run_config:
            raise RuntimeError(f"Checkpoint configuration differs at {path}")

        completed = saved["completed_updates"]
        if not 0 <= completed <= FULL_UPDATES:
            raise RuntimeError(f"Invalid checkpoint update {completed}")
        if completed == FULL_UPDATES:
            print(f"Full run already complete at {path}")
            return path
        prior_seconds = saved["training_seconds"]
    elif resume:
        raise FileNotFoundError(f"No checkpoint to resume at {path}")

    torch.manual_seed(FULL_SEED)
    model = build_model(architecture, benchmark_dir, pretrained=saved is None)
    model = model.to(device=device, dtype=torch.float32).train()

    optimizer = make_adamw(model)
    peak_lrs = [group["lr"] for group in optimizer.param_groups]

    remaining = Subset(dataset, range(completed * VIEWS_PER_UPDATE, len(dataset)))
    loader_options = {}
    if workers:
        loader_options.update(prefetch_factor=1)
        if sys.platform.startswith("linux"):
            loader_options["multiprocessing_context"] = "fork"

    loader = DataLoader(
        remaining,
        batch_size=MICROBATCH_SIZE,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        generator=torch.Generator(device="cpu").manual_seed(FULL_SEED),
        **loader_options,
    )
    batches = iter(loader)

    if saved is None:
        torch.manual_seed(FULL_SEED)
    else:
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        torch.set_rng_state(saved["cpu_rng_state"])
        torch.cuda.set_rng_state(saved["cuda_rng_state"], device=device)
        del saved

    print(
        f"{architecture}, held out {held_out}, seed {FULL_SEED}, "
        f"starting at update {completed + 1}/{FULL_UPDATES}",
        flush=True,
    )
    started = perf_counter()

    for update in range(completed + 1, FULL_UPDATES + 1):
        scale = learning_rate_scale(update)
        for group, peak_lr in zip(optimizer.param_groups, peak_lrs):
            group["lr"] = peak_lr * scale

        optimizer.zero_grad(set_to_none=True)
        update_loss = torch.zeros((), device=device)
        for _ in range(VIEWS_PER_UPDATE // MICROBATCH_SIZE):
            rgb, target, valid = (tensor.to(device, non_blocking=True) for tensor in next(batches))
            loss = loss_per_view(model(rgb), target, valid).sum() / VIEWS_PER_UPDATE
            loss.backward()
            update_loss += loss.detach()

        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

        save_now = update % SAVE_INTERVAL == 0 or update == FULL_UPDATES
        if update == completed + 1 or update % 500 == 0 or save_now:
            last_loss = update_loss.item()
            if not isfinite(last_loss):
                raise RuntimeError(f"Non-finite loss at update {update}")
            print(
                f"Update {update:,}/{FULL_UPDATES:,}, loss {last_loss:.5f}, "
                f"encoder LR {1e-4 * scale:.6g}",
                flush=True,
            )

        if save_now:
            save_training_state(path, {
                "run": run_config,
                "completed_updates": update,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "cpu_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(device),
                "training_seconds": prior_seconds + perf_counter() - started,
                "last_training_loss": last_loss,
            })
            print(f"Saved update {update:,} to {path}", flush=True)

    return path
