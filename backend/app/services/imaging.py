"""Small image helpers shared by the analysis services."""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def encode_png(rgb: np.ndarray) -> str:
    """Return a data URL for an RGB or grayscale uint8 image."""
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _jet(v: np.ndarray) -> np.ndarray:
    """Perceptual blue-to-red map without matplotlib (v in [0, 1])."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1)


def colorize_heatmap(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    base = np.stack([gray] * 3, -1).astype(np.float32) / 255.0
    color = _jet(cam)
    a = (alpha * np.clip(cam * 1.4, 0, 1))[..., None]      # weak areas stay mostly clear
    return ((base * (1 - a) + color * a) * 255).astype(np.uint8)


def overlay_masks(gray: np.ndarray, masks: dict, colors: dict, alpha: float = 0.35) -> np.ndarray:
    out = np.stack([gray] * 3, -1).astype(np.float32)
    for name, m in masks.items():
        if m is None or not np.any(m):
            continue
        m = np.asarray(m, dtype=bool)
        c = np.array(colors.get(name, (255, 255, 0)), dtype=np.float32)
        out[m] = out[m] * (1 - alpha) + c * alpha
        # outline: mask pixels with a non-mask neighbour
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        out[edge] = c
    return out.clip(0, 255).astype(np.uint8)
