"""Download the pretrained models once, so the first analysis is not slow.

  - TorchXRayVision DenseNet-121 (18 chest findings), PSPNet (14 structures)
    and the ResNet autoencoder (quality gate)  -> ~/.torchxrayvision
  - TotalSegmentator v2 fast model (117 CT structures)  -> ~/.totalsegmentator
Our own ECG models are already in weights/ (trained with ml/ecg/train.py).
    python scripts/download_models.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def main():
    print("1/2 chest X-ray models ...", flush=True)
    import torchxrayvision as xrv
    xrv.models.DenseNet(weights="densenet121-res224-all")
    xrv.baseline_models.chestx_det.PSPNet()
    xrv.autoencoders.ResNetAE(weights="101-elastic")
    print("2/2 CT model (TotalSegmentator fast, about 150 MB) ...", flush=True)
    from totalsegmentator.libs import download_pretrained_weights
    download_pretrained_weights(297)
    for name in ("ecg_superclass", "ecg_rhythm"):
        ok = (ROOT / "weights" / name / "best.pt").exists()
        print(f"ECG model {name}: {'found' if ok else 'MISSING - train it with ml/ecg/train.py'}")
    print("Done.")


if __name__ == "__main__":
    main()
