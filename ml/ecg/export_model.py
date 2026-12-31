"""Copy a finished training run into weights/ so the app uses it.
    python -m ml.ecg.export_model ml/runs/super_seresnet1d_all weights/ecg_superclass
"""
import json
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
res = json.loads((src / "result.json").read_text())
shutil.copy(src / "best.pt", dst / "best.pt")
slim = {k: v for k, v in res.items() if k != "history"}
(dst / "result.json").write_text(json.dumps(slim, indent=1))
print("exported", res["tag"], "test macro AUC", round(res["test"]["macro_auc"], 4))
