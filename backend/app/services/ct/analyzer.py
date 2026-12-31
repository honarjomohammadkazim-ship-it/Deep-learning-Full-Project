"""CT scan to labelled 3D body model.

1. read a CT (NIfTI file, or a ZIP of DICOM slices)
2. TotalSegmentator (nnU-Net, pretrained on 1,559 CT scans) labels up to 117
   structures: organs, every vertebra and rib, muscles, vessels, heart, lungs
3. per structure: volume (mL) and mean density (HU)
4. screening measures that radiologists already use on routine CTs
   (opportunistic screening), each with its published cut-off
5. surface meshes (marching cubes) packed into one GLB file for the 3D viewer
6. preview slices with the labels drawn on top
"""
from __future__ import annotations

import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from ..imaging import encode_png

SYSTEM_COLORS = {
    "bone": (0.93, 0.90, 0.82), "muscle": (0.78, 0.33, 0.30), "vessel_artery": (0.86, 0.16, 0.16),
    "vessel_vein": (0.25, 0.35, 0.85), "heart": (0.80, 0.12, 0.18), "lung": (0.95, 0.62, 0.66),
    "nervous": (0.98, 0.85, 0.45), "digestive": (0.86, 0.62, 0.42), "urinary": (0.62, 0.42, 0.24),
    "gland": (0.70, 0.55, 0.85), "organ": (0.62, 0.30, 0.25),
}
SYSTEM_NAMES = {
    "bone": "Skeleton", "muscle": "Muscles", "vessel_artery": "Arteries", "vessel_vein": "Veins",
    "heart": "Heart", "lung": "Lungs and airway", "nervous": "Brain and spinal cord",
    "digestive": "Digestive organs", "urinary": "Kidneys and bladder", "gland": "Glands", "organ": "Organs",
}


def system_of(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("vertebra", "rib_", "sacrum", "humerus", "scapula", "clavicula", "femur", "hip_",
                            "skull", "sternum", "costal_cartilage")):
        return "bone"
    if any(k in n for k in ("gluteus", "autochthon", "iliopsoas")):
        return "muscle"
    if n.startswith("heart") or "atrial_appendage" in n:
        return "heart"
    if any(k in n for k in ("vena", "vein")):
        return "vessel_vein"
    if any(k in n for k in ("aorta", "artery", "trunk")):
        return "vessel_artery"
    if n.startswith("lung") or n in ("trachea",):
        return "lung"
    if n in ("brain", "spinal_cord"):
        return "nervous"
    if any(k in n for k in ("stomach", "bowel", "duodenum", "colon", "esophagus", "liver", "gallbladder", "pancreas")):
        return "digestive"
    if any(k in n for k in ("kidney", "bladder", "prostate")):
        return "urinary"
    if any(k in n for k in ("adrenal", "thyroid")):
        return "gland"
    return "organ"


def pretty(name: str) -> str:
    s = name.replace("_", " ")
    for a, b in (("vertebrae ", "vertebra "), ("rib left", "left rib"), ("rib right", "right rib")):
        s = s.replace(a, b)
    return s[:1].upper() + s[1:]


# ---------------------------------------------------------------- input
def load_ct(data: bytes, filename: str, workdir: Path) -> Path:
    """Write the upload as a NIfTI file and return its path."""
    name = filename.lower()
    if name.endswith((".nii", ".nii.gz")):
        out = workdir / ("ct.nii.gz" if name.endswith(".gz") else "ct.nii")
        out.write_bytes(data)
        return out
    if name.endswith(".zip"):
        dcm_dir = workdir / "dicom"
        dcm_dir.mkdir()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.infolist():
                if m.is_dir():
                    continue
                target = dcm_dir / Path(m.filename).name     # flatten, no path tricks
                target.write_bytes(z.read(m))
        import dicom2nifti
        out = workdir / "ct.nii.gz"
        dicom2nifti.dicom_series_to_nifti(str(dcm_dir), str(out), reorient_nifti=True)
        return out
    raise ValueError("Upload a CT as .nii, .nii.gz, or a .zip of DICOM slices.")


# ---------------------------------------------------------------- analysis
_SEG_SCRIPT = (
    "import sys\n"
    "from totalsegmentator.python_api import totalsegmentator\n"
    "totalsegmentator(sys.argv[1], sys.argv[2], ml=True, fast=sys.argv[3] == '1', device=sys.argv[4], quiet=True)\n"
)


def run_segmentation(ct_path: Path, out_dir: Path, fast: bool = True, timeout_s: int = 1800) -> Path:
    """Run TotalSegmentator in a separate Python process.

    nnU-Net starts multiprocessing pools; forking them from the web server's worker thread
    can deadlock, and a separate process also gives all memory back after each scan.
    """
    import subprocess
    import sys
    import torch
    seg_path = out_dir / "segmentation.nii.gz"
    device = "gpu" if torch.cuda.is_available() else "cpu"
    r = subprocess.run([sys.executable, "-c", _SEG_SCRIPT, str(ct_path), str(seg_path), "1" if fast else "0", device],
                       capture_output=True, text=True, timeout=timeout_s)
    if r.returncode != 0 or not seg_path.exists():
        raise RuntimeError("CT segmentation failed: " + (r.stderr.strip().splitlines() or ["unknown error"])[-1])
    return seg_path


def label_names() -> dict[int, str]:
    from totalsegmentator.map_to_binary import class_map
    return dict(class_map["total"])


def structure_table(ct: np.ndarray, seg: np.ndarray, zooms, names: dict[int, str]) -> list[dict]:
    voxel_ml = float(np.prod(zooms)) / 1000.0
    ids, counts = np.unique(seg[seg > 0], return_counts=True)
    means = ndimage.mean(ct, labels=seg, index=ids) if len(ids) else []
    rows = []
    for i, c, hu in zip(ids, counts, means):
        name = names.get(int(i), f"label_{i}")
        rows.append({"id": int(i), "name": name, "label": pretty(name), "system": system_of(name),
                     "volume_ml": round(float(c) * voxel_ml, 1), "mean_hu": round(float(hu), 1), "voxels": int(c)})
    return sorted(rows, key=lambda r: (r["system"], r["label"]))


def screening(ct: np.ndarray, seg: np.ndarray, names: dict[int, str], table: list[dict], zooms) -> list[dict]:
    """Opportunistic screening measures with their literature cut-offs.

    These are prompts for a radiologist to look, not diagnoses.
    """
    by_name = {r["name"]: r for r in table}
    inv = {v: k for k, v in names.items()}
    out = []

    def add(title, value, unit, status, rule, ref):
        out.append({"title": title, "value": value, "unit": unit, "status": status, "rule": rule, "reference": ref})

    if "liver" in by_name:
        hu = by_name["liver"]["mean_hu"]
        spleen_hu = by_name.get("spleen", {}).get("mean_hu")
        st = "attention" if hu < 40 else "normal"
        rule = "Liver < 40 HU suggests moderate-to-severe fatty liver (non-contrast CT)."
        if spleen_hu is not None:
            rule += f" Liver minus spleen = {hu - spleen_hu:.0f} HU (< -10 also suggests fat)."
        add("Liver density", hu, "HU", st, rule, "Boyce et al., AJR 2010; Pickhardt et al., AJR 2012")
        add("Liver volume", by_name["liver"]["volume_ml"], "mL",
            "attention" if by_name["liver"]["volume_ml"] > 2200 else "normal",
            "Typical adult liver volume is about 1,200-2,000 mL.", "Heymsfield et al., Ann Intern Med 1979")
    if "spleen" in by_name:
        v = by_name["spleen"]["volume_ml"]
        add("Spleen volume", v, "mL", "attention" if v > 314 else "normal",
            "Above about 314 mL is considered splenomegaly.", "Prassopoulos et al., Eur Radiol 1997")
    for lv in ("vertebrae_L1", "vertebrae_L2"):
        if lv in inv and lv in by_name:
            m = seg == inv[lv]
            core = ndimage.binary_erosion(m, iterations=max(1, int(round(4.0 / float(min(zooms))))))
            if core.sum() > 20:
                hu = float(ct[core].mean())
                add(f"Bone density ({lv.split('_')[1]} vertebra core)", round(hu, 1), "HU",
                    "attention" if hu < 110 else "normal",
                    "Trabecular attenuation below 110 HU at L1 suggests osteoporosis risk.",
                    "Pickhardt et al., Ann Intern Med 2013")
            break
    for side in ("left", "right"):
        k = f"kidney_{side}"
        if k in by_name:
            v = by_name[k]["volume_ml"]
            add(f"{side.title()} kidney volume", v, "mL", "attention" if v < 100 or v > 300 else "normal",
                "Typical adult kidney volume is about 120-250 mL.", "Cheong et al., Clin Radiol 2007")
    if "aorta" in inv:
        m = seg == inv["aorta"]
        if m.any():
            # widest axial cross-section, as an equivalent diameter
            area = m.sum(axis=(0, 1)) * zooms[0] * zooms[1]
            d = float(2 * np.sqrt(area.max() / np.pi))
            add("Aorta, widest diameter", round(d, 1), "mm", "attention" if d >= 30 else "normal",
                "Abdominal aorta 30 mm or wider is aneurysmal; thoracic aorta is normally wider (up to about 40 mm).",
                "Chaikof et al., J Vasc Surg 2018")
    return out


# ---------------------------------------------------------------- meshes
def build_meshes(seg: np.ndarray, affine: np.ndarray, names: dict[int, str], table: list[dict],
                 out_file: Path, max_faces: int = 6000) -> dict:
    import trimesh
    from skimage import measure

    scene = trimesh.Scene()
    nodes = {}
    zooms = np.sqrt((affine[:3, :3] ** 2).sum(0))
    for row in table:
        m = seg == row["id"]
        if row["voxels"] < 30:
            continue
        sl = ndimage.find_objects(m.astype(np.uint8))[0]
        sub = np.pad(m[sl], 1).astype(np.float32)
        sub = ndimage.gaussian_filter(sub, 0.8)
        try:
            v, f, _, _ = measure.marching_cubes(sub, 0.5, spacing=tuple(zooms))
        except (ValueError, RuntimeError):
            continue
        offset = np.array([s.start - 1 for s in sl]) * zooms
        v = v + offset
        # voxel axes -> patient millimetres (RAS), then to metres with y up for the viewer
        ras = (affine[:3, :3] / zooms) @ v.T
        ras = ras.T + affine[:3, 3]
        mesh = trimesh.Trimesh(vertices=ras, faces=f, process=True)
        if len(mesh.faces) > max_faces:
            try:
                mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
            except Exception:
                pass
        trimesh.smoothing.filter_taubin(mesh, iterations=8)
        rgb = SYSTEM_COLORS[row["system"]]
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[*rgb, 1.0], metallicFactor=0.0, roughnessFactor=0.6, name=row["system"]))
        node = scene.add_geometry(mesh, node_name=row["name"], geom_name=row["name"])
        nodes[row["name"]] = node
    # RAS (x right->left, y back->front, z up) to viewer (x, y up, z towards viewer)
    rot = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    scene.apply_transform(rot)
    scene.apply_scale(0.001)
    centroid = scene.bounds.mean(0)
    scene.apply_translation(-centroid)
    out_file.write_bytes(scene.export(file_type="glb"))
    return {"n_meshes": len(nodes), "bounds_m": scene.bounds.round(3).tolist()}


# ---------------------------------------------------------------- previews
def preview_slices(ct: np.ndarray, seg: np.ndarray, table: list[dict], zooms) -> dict:
    color = {r["id"]: np.array(SYSTEM_COLORS[r["system"]]) * 255 for r in table}

    def render(img2d, lab2d, aspect):
        w = np.clip((img2d + 160) / 400, 0, 1) * 255        # soft-tissue window (W400 L40)
        rgb = np.stack([w] * 3, -1)
        over = rgb.copy()
        for i, c in color.items():
            mk = lab2d == i
            if mk.any():
                over[mk] = c
        out = (rgb * 0.6 + over * 0.4).astype(np.uint8)
        from PIL import Image
        im = Image.fromarray(np.rot90(out))
        h = int(im.height * aspect)
        return encode_png(np.asarray(im.resize((im.width, max(h, 1)))))

    z = int(np.argmax((seg > 0).sum(axis=(0, 1))))
    y = int(np.argmax((seg > 0).sum(axis=(0, 2))))
    return {"axial": render(ct[:, :, z], seg[:, :, z], zooms[1] / zooms[0]),
            "coronal": render(ct[:, y, :], seg[:, y, :], zooms[2] / zooms[0])}


def analyze_ct(data: bytes, filename: str, out_dir: Path, fast: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        ct_path = load_ct(data, filename, Path(tmp))
        img = nib.as_closest_canonical(nib.load(str(ct_path)))
        canon = out_dir / "ct.nii.gz"
        nib.save(img, str(canon))
    seg_path = run_segmentation(canon, out_dir, fast=fast)
    return summarize(canon, seg_path, out_dir)


def summarize(ct_path: Path, seg_path: Path, out_dir: Path) -> dict:
    img = nib.as_closest_canonical(nib.load(str(ct_path)))
    seg_img = nib.as_closest_canonical(nib.load(str(seg_path)))
    ct = np.asarray(img.dataobj, dtype=np.float32)
    seg = np.asarray(seg_img.dataobj).astype(np.int16)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    names = label_names()
    table = structure_table(ct, seg, zooms, names)
    mesh_info = build_meshes(seg, seg_img.affine, names, table, out_dir / "body.glb")
    systems = {}
    for r in table:
        s = systems.setdefault(r["system"], {"system": r["system"], "name": SYSTEM_NAMES[r["system"]],
                                             "color": [round(c, 3) for c in SYSTEM_COLORS[r["system"]]],
                                             "count": 0, "volume_ml": 0.0})
        s["count"] += 1
        s["volume_ml"] = round(s["volume_ml"] + r["volume_ml"], 1)
    result = {
        "shape": list(ct.shape), "spacing_mm": [round(z, 2) for z in zooms],
        "structures": table, "systems": sorted(systems.values(), key=lambda s: s["name"]),
        "screening": screening(ct, seg, names, table, zooms), "mesh": mesh_info,
        "previews": preview_slices(ct, seg, table, zooms),
        "model": {"name": "TotalSegmentator v2 (nnU-Net), pretrained on 1,559 CT scans, 117 structures",
                  "mode": "fast (3 mm)"},
    }
    (out_dir / "result.json").write_text(json.dumps(result))
    return result
