"""Whole-image training inputs and deterministic view ordering."""

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

from .split import EXPECTED_FOLDS

VIEW_SIZE = 512
FULL_UPDATES = 6000
FULL_SEED = 17
VIEWS_PER_UPDATE = 8
MICROBATCH_SIZE = 4
IMAGENET_MEAN = (0.485, 0.456, 0.406)


def whole_image_view(frame):
    height, width = frame.native_size
    scale = VIEW_SIZE / max(height, width)
    scaled_height, scaled_width = (
        max(1, round(side * scale)) for side in (height, width)
    )
    top = (VIEW_SIZE - scaled_height) // 2
    left = (VIEW_SIZE - scaled_width) // 2
    rows = slice(top, top + scaled_height)
    cols = slice(left, left + scaled_width)

    with Image.open(frame.image_path) as image:
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)

    scaled_size = (scaled_height, scaled_width)
    if scaled_size != frame.native_size:
        rgb = F.interpolate(
            rgb[None], size=scaled_size, mode="bilinear",
            align_corners=False, antialias=True,
        )[0]

    mean = rgb.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    canvas = mean.expand(3, VIEW_SIZE, VIEW_SIZE).clone()
    canvas[:, rows, cols] = rgb
    return canvas, (rows, cols)


def read_binary_mask(path):
    with Image.open(path) as image:
        pixels = np.asarray(image)
    if pixels.ndim == 3:
        pixels = pixels[..., 0]
    return torch.from_numpy(pixels >= 128)


def footprint_bounds(native_length, scaled_length, device):
    edges = torch.arange(scaled_length + 1, dtype=torch.int64, device=device)
    edges = edges * native_length
    return edges[:-1] // scaled_length, (edges[1:] + scaled_length - 1) // scaled_length


def native_foreground_overlap(mask, scaled_size):
    height, width = mask.shape
    top, bottom = footprint_bounds(height, scaled_size[0], mask.device)
    left, right = footprint_bounds(width, scaled_size[1], mask.device)

    summed = mask.new_zeros((height + 1, width + 1), dtype=torch.int64)
    summed[1:, 1:] = mask.cumsum(dim=0, dtype=torch.int64).cumsum(dim=1)
    return (
        summed[bottom[:, None], right]
        - summed[top[:, None], right]
        - summed[bottom[:, None], left]
        + summed[top[:, None], left]
    ) > 0


def whole_image_targets(frame, box):
    rows, cols = box
    scaled_size = (rows.stop - rows.start, cols.stop - cols.start)
    mask = read_binary_mask(frame.mask_path)

    if scaled_size == frame.native_size:
        target = mask
        valid = torch.ones_like(mask)
    else:
        target = F.interpolate(
            mask[None, None].float(), size=scaled_size, mode="nearest-exact"
        )[0, 0].bool()
        valid = target | ~native_foreground_overlap(mask, scaled_size)

    target_canvas = mask.new_zeros((1, VIEW_SIZE, VIEW_SIZE))
    valid_canvas = torch.zeros_like(target_canvas)
    target_canvas[:, rows, cols] = target
    valid_canvas[:, rows, cols] = valid
    return target_canvas, valid_canvas


def make_training_order(paths, updates, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    total_views = updates * VIEWS_PER_UPDATE
    order = []

    while len(order) < total_views:
        permutation = torch.randperm(
            len(paths), generator=generator, device="cpu"
        ).tolist()
        # Consume the pilot's tile draws to preserve its frame order.
        torch.rand(len(paths), generator=generator, dtype=torch.float64, device="cpu")
        order.extend(paths[index] for index in permutation)

    return tuple(order[:total_views])


class WholeImageViews(Dataset):
    def __init__(self, frames, order):
        self.frames = frames
        self.order = order

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        frame = self.frames[self.order[index]]
        rgb, box = whole_image_view(frame)
        target, valid = whole_image_targets(frame, box)
        return rgb, target, valid


def build_dataset(frames, groups, folds, centre):
    paths = sorted(
        path for group_id in folds[centre]["train"] for path in groups[group_id]["images"]
    )
    if len(paths) != EXPECTED_FOLDS[centre][0] or len(paths) != len(set(paths)):
        raise ValueError(f"Unexpected training membership for {centre}")
    if any(frames[path].centre == centre for path in paths):
        raise ValueError(f"Held-out centre {centre} appeared in training")
    order = make_training_order(paths, FULL_UPDATES, FULL_SEED)
    return WholeImageViews(frames, order)
