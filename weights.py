"""Fetch and verify the exact frozen encoder checkpoints used by the benchmark."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


CLIP_URL = (
    "https://huggingface.co/openai/clip-vit-large-patch14-336/resolve/"
    "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
)
FILES = {
    "resnet50": (
        "resnet50-0676ba61.pth",
        "https://download.pytorch.org/models/resnet50-0676ba61.pth",
        "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a",
    ),
    "vit": (
        "ViT-B_16.npz",
        "https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz",
        "ac7478131e1b77e5c2f0225849730bd19ee89cfffe600c2dfd2272b34a50a43d",
    ),
    "dinov2": (
        "dinov2_vitb14_pretrain.pth",
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
        "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
    ),
    "clip": (
        "pytorch_model.bin",
        CLIP_URL + "/pytorch_model.bin",
        "c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801",
    ),
    "clip_config": (
        "config.json",
        CLIP_URL + "/config.json",
        "51b1c14aabcdf639c4a0370eeda1010b773bbe1df78319c7d0f5882c22ac0ac0",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint(key, directory):
    filename, url, expected = FILES[key]
    path = directory / filename
    if path.is_file():
        if sha256(path) != expected:
            raise ValueError(f"Encoder checksum mismatch: {path}. Expected SHA-256 {expected}.")
        return path

    directory.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {filename} from {url}", flush=True)
    with NamedTemporaryFile(dir=directory, delete=False) as temp:
        partial = Path(temp.name)
    try:
        with urlopen(url, timeout=120) as source, partial.open("wb") as dest:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                dest.write(block)
        if sha256(partial) != expected:
            raise ValueError(f"Downloaded {filename} does not match SHA-256 {expected}.")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path
