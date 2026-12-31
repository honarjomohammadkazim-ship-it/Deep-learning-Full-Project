"""Chest X-ray analysis.

Pipeline for one image:
1. load (PNG/JPG or DICOM), convert to the [-1024, 1024] range the models expect
2. quality gate: an autoencoder trained only on chest X-rays reconstructs the
   image; a large error means "this is probably not a frontal chest X-ray"
3. 18-finding classifier (DenseNet-121, TorchXRayVision "all" weights,
   trained on NIH, CheXpert, MIMIC-CXR, PadChest, RSNA, Google, OpenI, Kaggle)
4. Grad-CAM heatmap for each flagged finding
5. anatomy segmentation (PSPNet, ChestX-Det: 14 structures)
6. measurements from the masks: cardiothoracic ratio, lung areas, etc.
"""
from __future__ import annotations

import io
import threading
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..imaging import colorize_heatmap, encode_png, overlay_masks

ANATOMY_COLORS = {
    "Left Lung": (64, 160, 255), "Right Lung": (64, 200, 255), "Heart": (255, 80, 80),
    "Aorta": (255, 160, 60), "Mediastinum": (200, 120, 255), "Spine": (230, 230, 120),
    "Left Clavicle": (120, 255, 160), "Right Clavicle": (120, 255, 160),
    "Left Scapula": (160, 220, 140), "Right Scapula": (160, 220, 140),
    "Facies Diaphragmatica": (255, 210, 120), "Weasand": (255, 130, 200),
    "Left Hilus Pulmonis": (90, 120, 255), "Right Hilus Pulmonis": (90, 120, 255),
}

# Plain-language names shown in the app.
FINDING_LABELS = {
    "Atelectasis": "Atelectasis (collapsed lung area)", "Consolidation": "Consolidation",
    "Infiltration": "Infiltration", "Pneumothorax": "Pneumothorax (air around lung)",
    "Edema": "Pulmonary edema (fluid)", "Emphysema": "Emphysema", "Fibrosis": "Fibrosis (scarring)",
    "Effusion": "Pleural effusion (fluid)", "Pneumonia": "Pneumonia", "Pleural_Thickening": "Pleural thickening",
    "Cardiomegaly": "Cardiomegaly (enlarged heart)", "Nodule": "Nodule", "Mass": "Mass", "Hernia": "Hernia",
    "Lung Lesion": "Lung lesion", "Fracture": "Fracture", "Lung Opacity": "Lung opacity",
    "Enlarged Cardiomediastinum": "Enlarged cardiomediastinum",
}


@dataclass
class XrayImage:
    array: np.ndarray        # float32, [-1024, 1024], shape (H, W)
    display: np.ndarray      # uint8 grayscale for drawing, shape (H, W)
    meta: dict


def load_image(data: bytes, filename: str = "") -> XrayImage:
    meta: dict = {}
    if filename.lower().endswith(".dcm") or data[128:132] == b"DICM":
        import pydicom
        ds = pydicom.dcmread(io.BytesIO(data))
        img = ds.pixel_array.astype(np.float32)
        if img.ndim == 3:            # multi-frame: first frame for the still analysis
            img = img[0]
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            img = img.max() - img
        lo, hi = np.percentile(img, [0.5, 99.5])
        img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        meta = {"modality": str(getattr(ds, "Modality", "")), "view": str(getattr(ds, "ViewPosition", "")),
                "pixel_spacing_mm": [float(v) for v in getattr(ds, "PixelSpacing", [])] or None}
    else:
        pil = Image.open(io.BytesIO(data))
        hsv = np.asarray(pil.convert("RGB").convert("HSV"), dtype=np.float32)
        meta["colour"] = float(hsv[..., 1].mean() / 255)       # 0 for a grey X-ray
        img = np.asarray(pil.convert("L"), dtype=np.float32)
    disp = img.astype(np.uint8)
    arr = (img / 255.0) * 2048 - 1024
    return XrayImage(arr.astype(np.float32), disp, meta)


def _center_square(a: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = a.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return a[y0:y0 + s, x0:x0 + s], (y0, x0)


class XrayAnalyzer:
    """Loads the three pretrained networks once and keeps them in memory."""

    _lock = threading.Lock()

    def __init__(self, device: str = "cpu", gate_path: str | Path | None = None):
        import torchxrayvision as xrv
        self.xrv = xrv
        self.device = device
        self.classifier = xrv.models.DenseNet(weights="densenet121-res224-all").to(device).eval()
        self.segmenter = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
        self.autoencoder = xrv.autoencoders.ResNetAE(weights="101-elastic").to(device).eval()
        self.pathologies = [p for p in self.classifier.pathologies if p]
        # Quality gate trained in ml/xray/train_gate.py. Without the file, fall back to the
        # autoencoder error alone (99th percentile of real chest X-rays, ml/xray/evaluate.py).
        self.ood_threshold = 0.0070
        self.gate = None
        if gate_path is not None and Path(gate_path).exists():
            import joblib
            self.gate = joblib.load(gate_path)

    # ------------------------------------------------------------ helpers
    def _tensor(self, sq: np.ndarray, size: int) -> torch.Tensor:
        t = torch.from_numpy(sq)[None, None]
        return F.interpolate(t, size=(size, size), mode="area").to(self.device)

    @torch.no_grad()
    def reconstruction_error(self, sq: np.ndarray) -> float:
        x = self._tensor(sq, 224)
        rec = self.autoencoder(x)["out"]
        return float(((rec - x) / 2048).pow(2).mean())

    def gradcam(self, x: torch.Tensor, index: int) -> np.ndarray:
        feats = {}
        model = self.classifier

        def hook(_m, _i, o):
            o.retain_grad()
            feats["a"] = o

        h = model.features.register_forward_hook(hook)
        try:
            x = x.clone().requires_grad_(False)
            model.zero_grad()
            out = model(x)
            out[0, index].backward()
            a = feats["a"]
            w = a.grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * a).sum(1)).detach()[0].cpu().numpy()
        finally:
            h.remove()
        cam -= cam.min()
        return cam / (cam.max() + 1e-8)

    # ------------------------------------------------------------ main
    def analyze(self, img: XrayImage, heatmaps_for: int = 3) -> dict:
        with self._lock:
            return self._analyze(img, heatmaps_for)

    def _analyze(self, img: XrayImage, heatmaps_for: int) -> dict:
        sq, (y0, x0) = _center_square(img.array)
        disp_sq, _ = _center_square(img.display)
        rec_err = self.reconstruction_error(sq)
        if self.gate is not None:
            gate_p = float(self.gate.predict_proba(gate_features(self, img, sq, rec_err)[None])[0, 1])
            is_cxr = gate_p >= 0.5
        else:
            gate_p = None
            is_cxr = rec_err < self.ood_threshold

        x224 = self._tensor(sq, 224)
        with torch.no_grad():
            probs = self.classifier(x224)[0].cpu().numpy()
        findings = []
        for name, p in zip(self.classifier.pathologies, probs):
            if not name:
                continue
            findings.append({"name": name, "label": FINDING_LABELS.get(name, name), "score": float(p),
                             "flag": "high" if p >= 0.7 else "possible" if p >= 0.5 else "low"})
        findings.sort(key=lambda f: -f["score"])

        disp512 = np.asarray(Image.fromarray(disp_sq).resize((512, 512), Image.BILINEAR))
        heatmaps = []
        for f in [f for f in findings if f["score"] >= 0.5][:heatmaps_for]:
            idx = self.classifier.pathologies.index(f["name"])
            with torch.enable_grad():
                cam = self.gradcam(x224, idx)
            cam512 = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((512, 512), Image.BILINEAR)) / 255.0
            heatmaps.append({"finding": f["name"], "png": encode_png(colorize_heatmap(disp512, cam512))})

        with torch.no_grad():
            seg = torch.sigmoid(self.segmenter(self._tensor(sq, 512)))[0].cpu().numpy()
        masks = {t: seg[i] > 0.5 for i, t in enumerate(self.segmenter.targets)}
        measures = measurements(masks, pixel_mm=_pixel_mm(img, sq.shape[0]))
        overlay = overlay_masks(disp512, {k: v for k, v in masks.items()}, ANATOMY_COLORS)

        notes = []
        if not is_cxr:
            notes.append("This image does not look like a frontal chest X-ray. Results are not reliable.")
        if is_cxr and measures.get("ctr") and measures["ctr"] > 0.5:
            notes.append(f"Cardiothoracic ratio {measures['ctr']:.2f} is above 0.50 (heart may be enlarged on a PA film; "
                         "AP films overestimate it).")
        return {
            "quality": {"is_chest_xray": bool(is_cxr), "reconstruction_error": rec_err,
                        "threshold": self.ood_threshold, "gate_probability": gate_p},
            "findings": findings,
            "heatmaps": heatmaps,
            "anatomy": {"overlay_png": encode_png(overlay), "legend": {k: ANATOMY_COLORS[k] for k in masks if masks[k].any()},
                        "areas_px": {k: int(v.sum()) for k, v in masks.items()}},
            "measurements": measures,
            "image_png": encode_png(np.stack([disp512] * 3, -1)),
            "notes": notes,
            "model": {"classifier": "DenseNet-121 (TorchXRayVision, densenet121-res224-all)",
                      "segmentation": "PSPNet (ChestX-Det, 14 structures)",
                      "quality_gate": "DenseNet features + autoencoder error + colour, logistic regression (ours)"
                      if self.gate is not None else "ResNet-101 autoencoder (TorchXRayVision)"},
        }


@torch.no_grad()
def gate_features(a: "XrayAnalyzer", img: XrayImage, sq: np.ndarray | None = None, rec_err: float | None = None) -> np.ndarray:
    """1024 DenseNet image features, log reconstruction error, colourfulness."""
    if sq is None:
        sq, _ = _center_square(img.array)
    if rec_err is None:
        rec_err = a.reconstruction_error(sq)
    emb = a.classifier.features2(a._tensor(sq, 224))[0].cpu().numpy()
    return np.r_[emb, np.log(rec_err + 1e-6), img.meta.get("colour", 0.0)].astype(np.float32)


def _pixel_mm(img: XrayImage, square_side: int) -> float | None:
    sp = img.meta.get("pixel_spacing_mm") if img.meta else None
    if not sp:
        return None
    return float(sp[0]) * square_side / 512.0


def _span(mask: np.ndarray) -> tuple[int, int] | None:
    cols = np.where(mask.any(0))[0]
    return (int(cols.min()), int(cols.max())) if len(cols) else None


def measurements(masks: dict, pixel_mm: float | None = None) -> dict:
    """Cardiothoracic ratio = widest heart / widest inner chest (both lungs)."""
    out: dict = {}
    heart = masks.get("Heart")
    lungs = np.logical_or(masks.get("Left Lung", False), masks.get("Right Lung", False))
    hs, ls = _span(heart) if heart is not None else None, _span(lungs) if np.any(lungs) else None
    if hs and ls:
        heart_w, chest_w = hs[1] - hs[0], ls[1] - ls[0]
        out["ctr"] = round(heart_w / max(chest_w, 1), 3)
        out["heart_width_px"], out["thorax_width_px"] = heart_w, chest_w
        out["heart_span_px"], out["thorax_span_px"] = list(hs), list(ls)
        hrows, lrows = np.where(heart.any(1))[0], np.where(lungs.any(1))[0]
        out["heart_row_px"] = int(hrows.mean()) if len(hrows) else None
        out["thorax_row_px"] = int(np.percentile(lrows, 70)) if len(lrows) else None
        out["image_size_px"] = int(heart.shape[0])
        if pixel_mm:
            out["heart_width_mm"] = round(heart_w * pixel_mm, 1)
            out["thorax_width_mm"] = round(chest_w * pixel_mm, 1)
    la, ra = int(masks.get("Left Lung", np.zeros(1)).sum()), int(masks.get("Right Lung", np.zeros(1)).sum())
    if la and ra:
        out["lung_area_ratio_left_right"] = round(la / ra, 3)
    if lungs is not None and np.any(lungs):
        out["lung_area_px"] = int(lungs.sum())
    return out
