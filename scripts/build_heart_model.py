"""Convert the BodyParts3D heart (from See your Life X-ray v2) into heart.glb.

Each anatomical part becomes its own node so the viewer can colour it and move
the atria and ventricles separately.
    python scripts/build_heart_model.py <old_project>/web/assets/anatomy frontend/public/anatomy/heart.glb
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

src, out = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads((src / "manifest.json").read_text())
L = next(l for l in man["layers"] if l["name"] == "heart")
buf = (src / L["file"]).read_bytes()
o, nv, nt = L["offsets"], L["nv"], L["nt"]
q = np.frombuffer(buf, np.uint16, nv * 3, o["pos"]).reshape(-1, 3)
pos = np.array(L["min"]) + q / 65535.0 * np.array(L["size"])
idx = np.frombuffer(buf, np.uint32, nt * 3, o["idx"]).reshape(-1, 3)

COLORS = {"artery": (0.85, 0.12, 0.12), "vein": (0.22, 0.32, 0.80), "sinus": (0.22, 0.32, 0.80),
          "valve": (0.95, 0.86, 0.70), "papillary": (0.72, 0.20, 0.22), "wall": (0.70, 0.16, 0.18)}
scene = trimesh.Scene()
center = pos.mean(0)
for p in L["parts"]:
    v0, n = p["v0"], p["nv"]
    sel = np.all((idx >= v0) & (idx < v0 + n), axis=1)
    if not sel.any():
        continue
    m = trimesh.Trimesh(pos[v0:v0 + n] - center, idx[sel] - v0, process=False)
    name = p["n"]
    kind = next((k for k in COLORS if k in name), "wall")
    m.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[*COLORS[kind], 1.0], roughnessFactor=0.55, metallicFactor=0.0, name=kind))
    scene.add_geometry(m, node_name=name, geom_name=name)
out.write_bytes(scene.export(file_type="glb"))
print("wrote", out, out.stat().st_size, "bytes", len(scene.geometry), "parts; size m", np.ptp(pos, 0))
