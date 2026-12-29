"""Experimental RGB decision tree. Its output never changes the advisory."""

import base64
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


@lru_cache(maxsize=1)
def tree():
    path = Path(__file__).with_name("pixel_tree.json")
    return json.loads(path.read_text()) if path.exists() else None


def segment(rgb, leaf, model):
    nodes = np.zeros(leaf.shape, dtype=int)
    for _ in range(model["depth"]):
        channel = np.asarray(model["channel"])[nodes]
        value = np.take_along_axis(rgb, channel[..., None], axis=2)[..., 0]
        left = value <= np.asarray(model["threshold"])[nodes]
        nodes = np.where(left, np.asarray(model["left"])[nodes], np.asarray(model["right"])[nodes])
    return leaf & np.asarray(model["positive"])[nodes]


def preview(rgb, leaf, baseline):
    model = tree()
    if not model:
        return None
    pixels = np.rint(rgb * 255).astype(np.uint8)
    predicted = segment(pixels, leaf, model)
    # Binary masks only. No original photo is included in the response.
    masks = np.zeros((*leaf.shape, 3), dtype=np.uint8)
    masks[leaf] = [41, 108, 84]
    masks[predicted] = [255, 179, 55]
    buf = io.BytesIO()
    Image.fromarray(masks).save(buf, format="PNG")
    return {
        "mask": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
        "area": round(100 * float(predicted.sum()) / int(leaf.sum()), 1),
        "baseline": round(baseline, 1),
    }
