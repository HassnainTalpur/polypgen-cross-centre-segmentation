"""Audit PolypGen v3 and reconstruct the frozen centre folds."""

import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

EXPECTED_MASK_COUNTS = {
    "C1": (251, 5),
    "C2": (269, 31),
    "C3": (455, 1),
    "C4": (146, 81),
    "C5": (202, 2),
    "C6": (83, 5),
}

QUARANTINE = {
    "C2": (("EndoCV2021_001086", "EndoCV2021_001086"),),
    "C3": (("C3_EndoCV2021_00489]", "C3_EndoCV2021_00489"),),
    "C5": (
        ("EndoCV2021_C5_50000140", "EndoCV2021_C5_50000140"),
        ("EndoCV2021_C5_50000141", "EndoCV2021_C5_50000141"),
        ("EndoCV2021_C5_50000284", "EndoCV2021_C5_50000284"),
        ("EndoCV2021_C5_50000285", "EndoCV2021_C5_50000285"),
    ),
}


@dataclass(frozen=True)
class CentreFrame:
    centre: str
    image_path: Path
    mask_path: Path
    native_size: tuple[int, int]
    has_foreground: bool


def jpeg_by_stem(folder, suffix=""):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing centre folder {folder}")

    files = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".jpg":
            continue
        if not path.stem.endswith(suffix):
            raise ValueError(f"Unexpected mask filename {path.name}")

        stem = path.stem.removesuffix(suffix)
        if stem in files:
            raise ValueError(f"Duplicate filename stem {stem} in {folder}")
        files[stem] = path

    return files


def read_binary_mask(path):
    with Image.open(path) as source:
        if source.format != "JPEG" or source.mode not in ("L", "RGB"):
            raise ValueError(f"Unexpected mask format or mode in {path.name}")
        pixels = np.asarray(source)

    if pixels.dtype != np.uint8:
        raise TypeError(f"Expected uint8 mask pixels in {path.name}")
    if pixels.ndim == 3:
        red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
        if not (np.array_equal(red, green) and np.array_equal(red, blue)):
            raise ValueError(f"Mask channels differ in {path.name}")
        pixels = red

    return pixels >= 128


def read_centre_frames(dataset_root):
    frames = []
    quarantined = 0

    for centre, expected in EXPECTED_MASK_COUNTS.items():
        folder = dataset_root / f"data_{centre}"
        images = jpeg_by_stem(folder / f"images_{centre}")
        masks = jpeg_by_stem(folder / f"masks_{centre}", suffix="_mask")

        for image_stem, mask_stem in QUARANTINE.get(centre, ()):
            if image_stem not in images or mask_stem not in masks:
                raise RuntimeError(f"{centre} is missing the audited quarantine entry {image_stem}")
            images.pop(image_stem)
            masks.pop(mask_stem)
            quarantined += 1

        unmatched = sorted(images.keys() - masks.keys())
        orphaned = sorted(masks.keys() - images.keys())
        if unmatched or orphaned:
            raise RuntimeError(
                f"{centre} has unmatched images {unmatched[:5]} "
                f"and orphan masks {orphaned[:5]}"
            )

        centre_frames = []
        for stem, image_path in images.items():
            with Image.open(image_path) as image:
                if image.format != "JPEG" or image.mode != "RGB":
                    raise ValueError(f"Expected an RGB JPEG in {image_path.name}")
                width, height = image.size

            mask_path = masks[stem]
            mask = read_binary_mask(mask_path)
            native_size = (height, width)
            if mask.shape != native_size:
                raise ValueError(f"Image and mask dimensions differ for {image_path.name}")

            centre_frames.append(
                CentreFrame(centre, image_path, mask_path, native_size, bool(mask.any()))
            )

        positive = sum(frame.has_foreground for frame in centre_frames)
        empty = len(centre_frames) - positive
        if (positive, empty) != expected:
            raise RuntimeError(f"{centre} has {positive}/{empty} positive/empty, expected {expected}")

        frames.extend(centre_frames)
        print(f"{centre} {len(centre_frames)} frames, {positive} positive, {empty} empty")

    if (len(frames), quarantined) != (1531, 6):
        raise RuntimeError(f"Found {len(frames):,} eligible frames and {quarantined} quarantines")

    print(f"Eligible centre frames {len(frames):,}. Quarantined {quarantined}.")
    return frames


AUDIT_IMAGE_LEDGER_SHA256 = "77bad1dbdb88da7ab931e47af428a02716482d3fce6c9098a3737d4d2b948855"

AUDITED_GROUPS = (
    ("data_C2/images_C2/EndoCV2021_001028.jpg", "data_C2/images_C2/EndoCV2021_001031.jpg"),
    ("data_C2/images_C2/EndoCV2021_001029.jpg", "data_C2/images_C2/EndoCV2021_001030.jpg"),
    ("data_C2/images_C2/EndoCV2021_001138.jpg", "data_C2/images_C2/EndoCV2021_001139.jpg"),
    (
        "data_C4/images_C4/11_endocv2021_positive_948.jpg",
        "data_C4/images_C4/11_endocv2021_positive_968.jpg",
        "data_C4/images_C4/11_endocv2021_positive_976.jpg",
    ),
)

# Training frames, validation positive/empty groups, test positive/empty groups.
EXPECTED_FOLDS = {
    "C1": (1022, 230, 23, 251, 5),
    "C2": (986, 227, 18, 266, 31),
    "C3": (862, 189, 24, 455, 1),
    "C4": (1045, 251, 8, 144, 81),
    "C5": (1063, 240, 24, 202, 2),
    "C6": (1157, 263, 23, 83, 5),
}


def verified_image_hashes(frames_by_path):
    hashes = {
        path: sha256(frames_by_path[path].image_path.read_bytes()).hexdigest()
        for path in sorted(frames_by_path)
    }
    ledger = "".join(f"{path}\t{digest}\n" for path, digest in hashes.items())
    digest = sha256(ledger.encode("utf-8")).hexdigest()
    if digest != AUDIT_IMAGE_LEDGER_SHA256:
        raise RuntimeError(f"Drive image ledger differs from the audit. SHA-256 {digest}")
    return hashes


def build_content_groups(frames_by_path, image_hashes):
    remaining = set(frames_by_path)
    for members in AUDITED_GROUPS:
        missing = set(members) - remaining
        if missing:
            raise RuntimeError(f"Missing or repeated audited group members {sorted(missing)}")
        remaining.difference_update(members)

    memberships = list(AUDITED_GROUPS) + [(path,) for path in sorted(remaining)]
    groups = {}
    for members in memberships:
        strata = {
            (frames_by_path[path].centre, frames_by_path[path].has_foreground)
            for path in members
        }
        if len(strata) != 1:
            raise RuntimeError(f"Content group crosses centre or mask status {members}")
        centre, has_foreground = strata.pop()

        combined = "".join(sorted(image_hashes[path] for path in members))
        group_id = sha256(combined.encode("ascii")).hexdigest()
        if group_id in groups:
            raise RuntimeError(f"Repeated group hash for {members}")
        groups[group_id] = {
            "centre": centre,
            "has_foreground": has_foreground,
            "images": sorted(members),
        }

    if len(groups) != 1526:
        raise RuntimeError(f"Expected 1,526 content groups, found {len(groups):,}")
    return groups


def build_centre_folds(groups):
    group_ids = sorted(groups)
    strata = defaultdict(list)
    for group_id in group_ids:
        group = groups[group_id]
        strata[group["centre"], group["has_foreground"]].append(group_id)

    validation_ids = {
        group_id
        for ids in strata.values()
        for group_id in ids[:round(len(ids) / 5)]
    }

    def mask_counts(ids):
        positive = sum(groups[group_id]["has_foreground"] for group_id in ids)
        return positive, len(ids) - positive

    folds = {}
    for centre, expected in EXPECTED_FOLDS.items():
        fold = {"train": [], "validation": [], "test": []}
        for group_id in group_ids:
            if groups[group_id]["centre"] == centre:
                part = "test"
            elif group_id in validation_ids:
                part = "validation"
            else:
                part = "train"
            fold[part].append(group_id)

        training_frames = sum(len(groups[group_id]["images"]) for group_id in fold["train"])
        val_positive, val_empty = mask_counts(fold["validation"])
        test_positive, test_empty = mask_counts(fold["test"])
        observed = (training_frames, val_positive, val_empty, test_positive, test_empty)
        if observed != expected:
            raise RuntimeError(f"{centre} counts {observed}, expected {expected}")

        folds[centre] = fold
        print(
            f"{centre} train {training_frames:,} frames, "
            f"validation {val_positive}/{val_empty} groups, "
            f"test {test_positive}/{test_empty} groups"
        )
    return folds


def freeze_split(path, groups, folds):
    manifest = {
        "dataset": "PolypGen2021_MultiCenterData_v3",
        "audit_image_ledger_sha256": AUDIT_IMAGE_LEDGER_SHA256,
        "validation_fraction": 0.20,
        "validation_order": "Ascending SHA-256 of concatenated sorted member file SHA-256 hex digests",
        "validation_count": "Nearest whole group within each source centre and mask-status stratum",
        "groups": groups,
        "folds": folds,
    }
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = sha256(payload).hexdigest()
    if digest != FROZEN_SPLIT_SHA256:
        raise ValueError(f"Unexpected split SHA-256 {digest}")

    temp_path = None
    try:
        if path.exists():
            if path.read_bytes() != payload:
                raise FileExistsError(f"A different split manifest exists at {path}")
        else:
            with NamedTemporaryFile(dir=path.parent, prefix=".polypgen_split_", delete=False) as temp:
                temp_path = Path(temp.name)
                temp.write(payload)
            temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    return digest


FROZEN_SPLIT_SHA256 = "3f9645d1b331f96899a548f1dc9950097e4a49719f24c5df511b714b01c169fa"
AUDIT_MASK_LEDGER_SHA256 = "f07c146a093f51439f7cb260d73c193dadbcfe85e01a15fb34965112f7629fd4"


def verify_mask_ledger(mask_paths, root):
    paths = sorted(path.relative_to(root).as_posix() for path in mask_paths)
    ledger = "".join(f"{path}\t{sha256((root / path).read_bytes()).hexdigest()}\n" for path in paths)
    digest = sha256(ledger.encode("utf-8")).hexdigest()
    if digest != AUDIT_MASK_LEDGER_SHA256:
        raise ValueError(f"Mask files differ from the v3 audit. SHA-256 {digest}")


def audit_dataset(root, manifest_path):
    frames = read_centre_frames(root)
    by_path = {frame.image_path.relative_to(root).as_posix(): frame for frame in frames}
    if len(by_path) != len(frames):
        raise ValueError("Duplicate image paths in dataset")
    image_hashes = verified_image_hashes(by_path)
    verify_mask_ledger((frame.mask_path for frame in frames), root)
    groups = build_content_groups(by_path, image_hashes)
    folds = build_centre_folds(groups)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    digest = freeze_split(manifest_path, groups, folds)
    print(f"Verified all images and masks. Frozen split {digest} at {manifest_path}")


def load_split(root, manifest_path):
    payload = manifest_path.read_bytes()
    digest = sha256(payload).hexdigest()
    if digest != FROZEN_SPLIT_SHA256:
        raise ValueError(f"Expected the frozen PolypGen v3 split, found {digest}")
    manifest = json.loads(payload)
    groups = manifest["groups"]
    frames = {}
    for group in groups.values():
        centre = group["centre"]
        for image_key in group["images"]:
            stem = Path(image_key).stem
            image_path = root / image_key
            mask_path = root / f"data_{centre}/masks_{centre}/{stem}_mask.jpg"
            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                if image.size != mask.size:
                    raise ValueError(f"Image and mask dimensions differ for {image_key}")
                native_size = (image.height, image.width)
            frames[image_key] = CentreFrame(
                centre, image_path, mask_path, native_size, group["has_foreground"],
            )
    verified_image_hashes(frames)
    verify_mask_ledger((frame.mask_path for frame in frames.values()), root)
    return frames, groups, manifest["folds"], digest
