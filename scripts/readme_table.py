"""Write the validation table in README.md from reports/validation.json."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
v = json.loads((ROOT / "reports" / "validation.json").read_text())
lines = ["| Check | Data never seen in training | Result |", "|---|---|---|"]
if v.get("ecg"):
    for m in v["ecg"]["models"]:
        lines.append(f"| ECG diagnosis, {m['name']}{' (in the app)' if m['deployed'] else ''} | PTB-XL test fold, "
                     f"{v['ecg']['n_test']} ECGs | macro AUC {m['macro_auc']:.3f}, macro F1 {m['macro_f1']:.3f} |")
for a in v.get("ablation") or []:
    d = "" if a["delta"] is None else f" ({a['delta']:+.3f})"
    lines.append(f"| Ablation: {a['name']} | PTB-XL test fold | macro AUC {a['macro_auc']:.3f}{d} |")
for o in v.get("other", []):
    for k, val in o["rows"]:
        lines.append(f"| {o['title'].split('(')[0].strip()}: {k} | {o['title'].split('(')[-1].rstrip(')') if '(' in o['title'] else ''} | {val} |")
table = "<!-- VALIDATION_TABLE -->\n" + "\n".join(lines) + "\n<!-- /VALIDATION_TABLE -->"
p = ROOT / "README.md"
s = p.read_text()
s = re.sub(r"<!-- VALIDATION_TABLE -->.*?(<!-- /VALIDATION_TABLE -->|$)", lambda _: table, s, count=1, flags=re.S) \
    if "<!-- /VALIDATION_TABLE -->" in s else s.replace("<!-- VALIDATION_TABLE -->", table)
p.write_text(s)
print("README table:", len(lines) - 2, "rows")
