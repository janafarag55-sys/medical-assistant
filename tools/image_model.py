"""TOOL 1: classify_image. A ResNet18 that separates pneumonia from normal, plus Grad-CAM."""
import io
import time
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import nn
from torchvision import models
from torchvision.transforms import functional as F

import config
from tools.common import log_call

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model(pretrained=False):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)     # class 0 = normal, 1 = pneumonia
    return model


def to_tensor(image, size):
    """The same preparation is used for training and for the app."""
    image = ImageOps.fit(image.convert("L"), (size, size), Image.Resampling.BILINEAR)
    return F.normalize(F.to_tensor(image.convert("RGB")), MEAN, STD)


@lru_cache(maxsize=1)
def _load(path, modified):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model()
    model.load_state_dict(saved["model"])
    return model.eval(), saved["size"]


def model_ready():
    return config.WEIGHTS.exists()


def load_model():
    return _load(str(config.WEIGHTS), config.WEIGHTS.stat().st_mtime)


def looks_like_xray(image):
    """X-rays are grey. Reject clearly coloured pictures."""
    small = np.asarray(image.convert("RGB").resize((64, 64)), dtype=int)
    return (small.max(axis=2) - small.min(axis=2)).mean() < 15


def grad_cam(model, x):
    """Heatmap (0..1) of the areas that pushed the model towards 'pneumonia'."""
    saved = {}
    hook = model.layer4.register_forward_hook(lambda m, i, out: saved.update(maps=out))
    try:
        with torch.enable_grad():
            score = model(x.requires_grad_(True))[0, 1]
            grads = torch.autograd.grad(score, saved["maps"])[0]
    finally:
        hook.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * saved["maps"]).sum(dim=1))[0].detach().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(image, cam):
    from matplotlib import colormaps
    side = 384
    base = ImageOps.fit(image.convert("L"), (side, side)).convert("RGB")
    heat = Image.fromarray(np.uint8(cam * 255)).resize((side, side), Image.Resampling.BICUBIC)
    colour = Image.fromarray(np.uint8(colormaps["jet"](np.asarray(heat))[..., :3] * 255))
    return Image.blend(base, colour, 0.4)


def _variants(image):
    """Slightly changed copies, used for the second look."""
    w, h = image.size
    crop = image.crop((int(w * .04), int(h * .04), int(w * .96), int(h * .96)))
    return [image, crop, image.rotate(4), image.rotate(-4),
            ImageEnhance.Contrast(image).enhance(1.2), ImageEnhance.Brightness(image).enhance(0.9)]


def classify_image(image, second_look=False):
    """Returns {'probability', 'spread', 'heatmap'} or None if the model is not trained yet.

    second_look=True averages the answer over six slightly changed copies.
    """
    if not model_ready():
        return None
    start = time.time()
    try:
        model, size = load_model()
        image = image.convert("L")
        copies = _variants(image) if second_look else [image]
        with torch.no_grad():
            batch = torch.stack([to_tensor(c, size) for c in copies])
            probs = model(batch).softmax(dim=1)[:, 1]
        cam = grad_cam(model, to_tensor(image, size).unsqueeze(0))
        result = {"probability": float(probs.mean()),
                  "spread": float(probs.max() - probs.min()), "heatmap": overlay(image, cam)}
    except Exception as error:
        log_call("classify_image", False, time.time() - start, note=str(error))
        return None
    log_call("classify_image", True, time.time() - start)
    return result


def png_bytes(image):
    copy = image.convert("RGB")
    copy.thumbnail((768, 768))
    buffer = io.BytesIO()
    copy.save(buffer, "PNG")
    return buffer.getvalue()
