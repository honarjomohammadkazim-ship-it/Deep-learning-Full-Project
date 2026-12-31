"""Extract per-frame body landmarks from the Dual-View Squat videos (MediaPipe Pose Landmarker, VIDEO mode).

Run with a Python that has mediapipe and opencv (training only; the app itself does not need them):
    python ml/mirror/temporal/extract_sequences.py
Writes data/mirror_raw/sequences/<view>_<person>.npz with
    world (T,33,3) metres, image (T,33,3) picture coordinates, vis (T,33), t (T,) seconds, found (T,) bool.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as tasks
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parents[3]
VIDEOS = ROOT / "data" / "mirror_raw" / "squat_videos"
OUT = ROOT / "data" / "mirror_raw" / "sequences"
TASK = ROOT / "frontend" / "public" / "mirror" / "models" / "pose_landmarker_{}.task"


def landmarker(variant):
    opts = vision.PoseLandmarkerOptions(base_options=tasks.BaseOptions(model_asset_path=str(TASK).format(variant)),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    return vision.PoseLandmarker.create_from_options(opts)


def extract(path, variant):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    det = landmarker(variant)
    W, I, V, T, F = [], [], [], [], []
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = int(round(k * 1000 / fps))
        r = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        if r.pose_world_landmarks:
            W.append([[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]])
            I.append([[p.x, p.y, p.z] for p in r.pose_landmarks[0]])
            V.append([p.visibility for p in r.pose_landmarks[0]])
            F.append(True)
        else:
            W.append(np.full((33, 3), np.nan)); I.append(np.full((33, 3), np.nan)); V.append(np.zeros(33)); F.append(False)
        T.append(k / fps)
        k += 1
    det.close()
    return dict(world=np.asarray(W, np.float32), image=np.asarray(I, np.float32), vis=np.asarray(V, np.float32),
                t=np.asarray(T, np.float32), found=np.asarray(F), fps=np.float32(fps), size=np.asarray(size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--variant", default="full", choices=["lite", "full", "heavy"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for path in sorted(VIDEOS.glob("*/*.mp4"), reverse=a.reverse):
        view = path.parent.name
        person = int("".join(c for c in path.stem if c.isdigit()))
        out = OUT / f"{view}_{person:02d}.npz"
        if out.exists() or out.with_suffix(".lock").exists():
            continue
        out.with_suffix(".lock").touch()
        d = extract(path, a.variant)
        np.savez_compressed(out, **d, person=person, view=view)
        out.with_suffix(".lock").unlink()
        print(f"{out.name}: {len(d['t'])} frames at {float(d['fps']):.1f} fps, pose found in {d['found'].mean():.0%}", flush=True)


if __name__ == "__main__":
    main()
