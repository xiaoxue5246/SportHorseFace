"""Create the stratified image-level split for SportHorseFace."""

import argparse
import csv
import hashlib
from math import ceil
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from features import read_rgb
from weights import sha256


CLASSES = ("general", "alert", "mentally pleased", "mentally tense", "curious", "indeterminate")
FOLDERS = {name: name for name in CLASSES}
FOLDERS.update(zip(("一般", "警觉", "精神愉悦", "精神紧张", "好奇", "不好判断"), CLASSES))
FORMATS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}
SPLIT_SEED = 763


def inventory(root):
    records = []
    seen_files, seen_pixels = {}, {}
    paths = sorted(root.rglob("*"), key=lambda p: (p.parent, len(p.name), p.name))
    for path in paths:
        relative = path.relative_to(root)
        if (
            any(part.startswith(".") for part in relative.parts)
            or path.suffix.lower() not in FORMATS
        ):
            continue
        if relative.parts[0] in {"警觉或好奇", "alert or curious"}:
            continue
        if relative.parts[0] not in FOLDERS:
            raise ValueError(
                f"Unknown class folder for {relative}. See the README for accepted names."
            )
        category = FOLDERS[relative.parts[0]]
        file_hash = sha256(path)
        previous = seen_files.get(file_hash)
        if previous is None:
            rgb = read_rgb(path)
            pixels = (rgb.size, hashlib.sha256(rgb.tobytes()).digest())
            previous = seen_pixels.get(pixels)
            seen_pixels[pixels] = category
            seen_files[file_hash] = category
        if previous is not None:
            if previous != category:
                raise ValueError(f"Duplicate image with conflicting class labels: {relative}")
            continue
        records.append(dict(path=relative.as_posix(), category=category, sha256=file_hash))
    if set(r["category"] for r in records) != set(CLASSES):
        raise ValueError(f"Expected images in all six class folders under {root}.")
    return records


def prepare(root, destination):
    records = inventory(root)
    labels = np.array([CLASSES.index(r["category"]) for r in records])
    by_hash = np.argsort([r["sha256"] for r in records])
    development, test = train_test_split(
        by_hash,
        test_size=ceil(0.2 * len(labels)),
        stratify=labels[by_hash],
        random_state=SPLIT_SEED,
    )
    train, validation = train_test_split(
        development,
        test_size=round(0.1 * len(labels)),
        stratify=labels[development],
        random_state=SPLIT_SEED,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("split", "path", "category", "sha256"))
        writer.writeheader()
        for split, indices in (("train", train), ("validation", validation), ("test", test)):
            for index in sorted(indices):
                writer.writerow(dict(split=split, **records[index]))
            print(f"{split}: {len(indices)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Root of the six class folders")
    parser.add_argument(
        "--out", type=Path, required=True, help="Destination for the generated split CSV"
    )
    args = parser.parse_args()
    prepare(args.images, args.out)
