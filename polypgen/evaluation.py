"""Evaluate completed runs and export metrics at native image resolution."""

import csv
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .metrics import BOOTSTRAP_DRAWS, THRESHOLD_PERCENT, choose_validation_threshold
from .models import BENCHMARK_COMMIT, build_model
from .split import EXPECTED_FOLDS
from .training import checkpoint_path, schedule_digest
from .views import FULL_SEED, FULL_UPDATES, VIEW_SIZE, read_binary_mask, whole_image_view


def load_completed_model(args, architecture, centre, dataset, split_hash, device):
    path = checkpoint_path(args.run_dir, architecture, centre)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "architecture": architecture,
        "held_out": centre,
        "seed": FULL_SEED,
        "updates": FULL_UPDATES,
        "split_sha256": split_hash,
        "schedule_sha256": schedule_digest(dataset),
        "benchmark_commit": BENCHMARK_COMMIT if architecture == "deeplab" else None,
    }
    for key, value in expected.items():
        if saved["run"][key] != value:
            raise ValueError(f"{path.name}: unexpected value for {key}")
    if saved["completed_updates"] != FULL_UPDATES:
        raise ValueError(f"{path.name} has not reached update {FULL_UPDATES:,}")

    model = build_model(architecture, args.benchmark_dir, pretrained=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device=device, dtype=torch.float32).eval()


@torch.inference_mode()
def score_frame(model, frame, thresholds, device):
    rgb, (rows, cols) = whole_image_view(frame)
    logits = model(rgb[None].to(device))[:, :, rows, cols]
    if logits.shape[-2:] != frame.native_size:
        logits = F.interpolate(logits, size=frame.native_size, mode="bilinear", align_corners=False)

    probability = logits[0, 0].sigmoid()
    predicted = probability[None] >= thresholds[:, None, None]
    area = predicted.sum(dim=(1, 2))
    if not frame.has_foreground:
        return predicted, area.cpu().numpy(), None

    target = read_binary_mask(frame.mask_path).to(device)
    intersection = (predicted & target).sum(dim=(1, 2))
    dice = 2 * intersection.double() / (area + target.sum())
    return predicted, area.cpu().numpy(), dice.cpu().numpy()


def collect_scores(model, frames, groups, selection, values, device, record_frame=None):
    thresholds = torch.tensor(values, dtype=torch.float32, device=device)
    positive_dice, positive_centres, empty_areas = [], [], []
    for group_id in selection:
        group = groups[group_id]
        group_dice = []
        for path in group["images"]:
            predicted, areas, dice = score_frame(model, frames[path], thresholds, device)
            if dice is None:
                empty_areas.append(areas)
            else:
                group_dice.append(dice)
            if record_frame is not None:
                record_frame(group_id, path, predicted, areas, dice)
        if group["has_foreground"]:
            positive_dice.append(np.mean(group_dice, axis=0))
            positive_centres.append(group["centre"])
    return np.stack(positive_dice), positive_centres, np.stack(empty_areas)


def summarize(values, dice, empty_areas):
    metrics = {}
    for index, threshold in enumerate(values):
        areas = empty_areas[:, index]
        count = int(np.count_nonzero(areas))
        metrics[f"{threshold:.2f}"] = {
            "positive_group_mean_dice": float(dice[index]),
            "empty_fp_count": count,
            "empty_frame_count": len(areas),
            "empty_fp_rate": count / len(areas),
            "mean_fp_pixels_per_empty_frame": float(areas.mean()),
        }
    return metrics


def validate_run(model, frames, groups, selection, centre, device):
    positive = sum(groups[key]["has_foreground"] for key in selection)
    expected = EXPECTED_FOLDS[centre][1:3]
    if (positive, len(selection) - positive) != expected:
        raise ValueError(f"Unexpected source-validation counts for {centre}")
    if any(groups[key]["centre"] == centre for key in selection):
        raise ValueError(f"Held-out centre {centre} appeared in source validation")

    values = tuple(percent / 100 for percent in THRESHOLD_PERCENT)
    scores, source_centres, empty_areas = collect_scores(
        model, frames, groups, selection, values, device,
    )
    dice, winner, selected, stable = choose_validation_threshold(scores, source_centres, FULL_SEED)
    return {
        "grid_winner": values[winner],
        "applied_threshold": values[selected],
        "bootstrap_same_or_adjacent": stable,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "positive_groups": positive,
        "metrics": summarize(values, dice, empty_areas),
    }


@contextmanager
def atomic_text_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
        ) as file:
            temp_path = Path(file.name)
            yield file
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_text_file(path) as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def test_run(model, frames, groups, selection, centre, threshold, output, device, *, save_masks):
    positive = sum(groups[key]["has_foreground"] for key in selection)
    if (positive, len(selection) - positive) != EXPECTED_FOLDS[centre][3:]:
        raise ValueError(f"Unexpected held-out counts for {centre}")
    if any(groups[key]["centre"] != centre for key in selection):
        raise ValueError(f"Test split for {centre} contains a different centre")

    values = tuple(dict.fromkeys((threshold, 0.50)))
    output.mkdir(parents=True, exist_ok=True)
    header = [
        "group", "image", "threshold", "has_foreground", "dice", "predicted_foreground_pixels",
    ]
    rows = []

    def record_frame(group_id, path, predicted, areas, dice):
        for index, value in enumerate(values):
            rows.append({
                "group": group_id,
                "image": path,
                "threshold": value,
                "has_foreground": dice is not None,
                "dice": "" if dice is None else float(dice[index]),
                "predicted_foreground_pixels": int(areas[index]),
            })
        if save_masks:
            destination = (output / f"masks_{threshold:.2f}" / path).with_suffix(".png")
            destination.parent.mkdir(parents=True, exist_ok=True)
            mask = predicted[0].to(torch.uint8).mul(255).cpu().numpy()
            Image.fromarray(mask).save(destination)

    scores, _, empty_areas = collect_scores(
        model, frames, groups, selection, values, device, record_frame,
    )
    with atomic_text_file(output / "per_frame.csv") as file:
        writer = csv.DictWriter(file, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "applied_threshold": threshold,
        "positive_groups": positive,
        "metrics": summarize(values, scores.mean(axis=0), empty_areas),
    }


def evaluate_runs(args, runs, frames, groups, folds, datasets, split_hash, device):
    validation = {}
    for architecture, centre in runs:
        model = load_completed_model(args, architecture, centre, datasets[centre], split_hash, device)
        result = validate_run(model, frames, groups, folds[centre]["validation"], centre, device)
        validation[architecture, centre] = result
        print(f"{architecture} {centre}: source-validation threshold {result['applied_threshold']:.2f}", flush=True)
        del model

    summaries = []
    for architecture, centre in runs:
        model = load_completed_model(args, architecture, centre, datasets[centre], split_hash, device)
        source = validation[architecture, centre]
        threshold = source["applied_threshold"]
        result = test_run(
            model, frames, groups, folds[centre]["test"], centre, threshold,
            args.report_dir / f"{architecture}_{centre}", device, save_masks=args.save_masks,
        )
        summaries.append({
            "architecture": architecture,
            "held_out": centre,
            "source_validation": source,
            "held_out_test": result,
        })
        dice = result["metrics"][f"{threshold:.2f}"]["positive_group_mean_dice"]
        print(f"{architecture} {centre}: held-out positive-mask Dice {dice:.4f}", flush=True)
        del model
    write_json(args.report_dir / "evaluation.json", {
        "split_sha256": split_hash, "seed": FULL_SEED, "updates": FULL_UPDATES, "runs": summaries,
    })


@torch.inference_mode()
def measure_latency(model, rgb, device, warmup=20, repetitions=100):
    for _ in range(warmup):
        model(rgb)
    torch.cuda.synchronize(device)
    stream = torch.cuda.current_stream(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(repetitions):
        start.record(stream)
        model(rgb)
        end.record(stream)
        end.synchronize()
        times.append(start.elapsed_time(end))
    median, p95 = np.percentile(times, (50, 95))
    return {
        "median_ms": float(median),
        "p95_ms": float(p95),
        "parameters": sum(param.numel() for param in model.parameters()),
    }


def profile_runs(args, runs, frames, groups, folds, datasets, split_hash, device):
    summaries = []
    for architecture, centre in runs:
        group = groups[folds[centre]["test"][0]]
        rgb, _ = whole_image_view(frames[group["images"][0]])
        rgb = rgb.unsqueeze(0).to(device)
        model = load_completed_model(args, architecture, centre, datasets[centre], split_hash, device)
        result = measure_latency(model, rgb, device)
        summaries.append({"architecture": architecture, "held_out": centre, **result})
        print(f"{architecture} {centre}: {result['median_ms']:.2f} ms median, {result['p95_ms']:.2f} ms p95")
        del model

    write_json(args.report_dir / "latency.json", {
        "split_sha256": split_hash,
        "gpu": torch.cuda.get_device_name(device),
        "precision": "float32",
        "batch_size": 1,
        "view_size": VIEW_SIZE,
        "warmup_passes": 20,
        "timed_passes": 100,
        "runs": summaries,
    })
