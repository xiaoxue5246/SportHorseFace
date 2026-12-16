"""Full-frame image representations for the six SportHorseFace baselines."""

import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray
from skimage.feature import hog, local_binary_pattern
from sklearn.preprocessing import normalize
import torch
from torch.nn import functional as F

from weights import checkpoint

SIZE = 224
MODELS = ("hog", "resnet50", "vit", "dinov2", "lbp", "clip")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def read_rgb(path):
    if path.suffix.lower() in {".heic", ".heif"}:
        from heif import read_heif

        return read_heif(path)
    else:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")


def read_image(path):
    rgb = read_rgb(path)
    resized = ImageOps.pad(rgb, (SIZE, SIZE), method=Image.BILINEAR, color=(128, 128, 128))
    return np.asarray(resized)


def lbp_descriptor(gray):
    gray = np.rint(255 * gray).astype(np.uint8)
    pattern = local_binary_pattern(gray, 8, 1, method="uniform").astype(np.int32)
    histograms = []
    for stripe in np.split(pattern, 4, axis=0):
        for cell in np.split(stripe, 4, axis=1):
            histograms.append(np.bincount(cell.ravel(), minlength=10) / cell.size)
    return np.concatenate(histograms)


def resize_position_grid(tokens, side):
    cls, patches = tokens[:, :1], tokens[:, 1:]
    old_side = int(patches.shape[1] ** 0.5)
    grid = patches.transpose(1, 2).reshape(1, -1, old_side, old_side)
    resized = F.interpolate(grid, size=(side, side), mode="bicubic", align_corners=False)
    return torch.cat((cls, resized.flatten(2).transpose(1, 2)), dim=1)


def load_encoder(key, directory, device):
    weights = checkpoint(key, directory)
    projection = None
    if key == "resnet50":
        from torchvision.models import resnet50

        model = resnet50(weights=None)
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        model.fc = torch.nn.Identity()
        model.to(memory_format=torch.channels_last)
    elif key == "clip":
        from transformers import CLIPVisionConfig, CLIPVisionModel

        config = CLIPVisionConfig.from_pretrained(
            str(checkpoint("clip_config", directory)), local_files_only=True
        )
        config.image_size = SIZE
        model = CLIPVisionModel(config)
        source = torch.load(weights, weights_only=True, mmap=True, map_location="cpu")
        state = {k: v for k, v in source.items() if k.startswith("vision_model.")}
        pos = "vision_model.embeddings.position_embedding.weight"
        state[pos] = resize_position_grid(state[pos].unsqueeze(0), SIZE // config.patch_size)[0]
        ids = "vision_model.embeddings.position_ids"
        state.pop(ids, None)
        if ids in model.state_dict():
            state[ids] = model.state_dict()[ids]
        model.load_state_dict(state)
        projection = source["visual_projection.weight"].to(device)
    else:
        from timm.models.vision_transformer import VisionTransformer

        if key == "vit":
            model = VisionTransformer(
                img_size=SIZE, patch_size=16, num_classes=0, weight_init="skip"
            )
            model.load_pretrained(str(weights))
        else:
            model = VisionTransformer(
                img_size=SIZE, patch_size=14, num_classes=0, init_values=1.0, weight_init="skip"
            )
            state = torch.load(weights, weights_only=True, mmap=True, map_location="cpu")
            state.pop("mask_token")
            state["pos_embed"] = resize_position_grid(state["pos_embed"], SIZE // 14)
            model.load_state_dict(state)
    return model.eval().to(device), projection


@torch.inference_mode()
def descriptors(key, images, directory, device):
    if key in ("hog", "lbp"):
        gray = map(rgb2gray, images)
        if key == "lbp":
            return np.stack([lbp_descriptor(frame) for frame in gray])
        return np.stack(
            [
                hog(
                    frame,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                    block_norm="L2-Hys",
                )
                for frame in gray
            ]
        )

    model, projection = load_encoder(key, directory, device)
    mean, std = (CLIP_MEAN, CLIP_STD) if key == "clip" else (IMAGENET_MEAN, IMAGENET_STD)
    batch_size = 4 if key == "clip" else 8
    batches = []
    for start in range(0, len(images), batch_size):
        tensor = (
            torch.from_numpy(images[start : start + batch_size])
            .permute(0, 3, 1, 2)
            .to(device, torch.float32)
        )
        if key == "vit":
            tensor = tensor.div_(127.5).sub_(1)
        else:
            tensor = (
                tensor / 255.0 - tensor.new_tensor(mean)[None, :, None, None]
            ) / tensor.new_tensor(std)[None, :, None, None]
        if key == "resnet50":
            output = model(tensor)
        elif key == "clip":
            output = F.linear(model(pixel_values=tensor).pooler_output, projection)
        else:
            output = model.forward_features(tensor)[:, 0]
        batches.append(output.cpu().numpy())
    result = np.concatenate(batches)
    return normalize(result.astype(np.float64)) if key == "vit" else result
