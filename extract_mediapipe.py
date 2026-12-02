"""Extract raw MediaPipe Pose landmarks (2D image + 3D world) for every video.

Smoothing inside MediaPipe is disabled so that filtering can be studied separately.
Output: data/pose_mp/<vid>.npz with
    img   (T,33,5)  x,y (pixels), z (relative), visibility, presence
    world (T,33,4)  x,y,z (metres, hip-centred), visibility
    t     (T,)      timestamps in seconds
"""
import os, sys, time
import numpy as np
import pandas as pd
import cv2
from multiprocessing import Pool
from gaitlib import BASE

ROOT = os.environ.get("RUNWAY_VIDEOS", os.path.join(BASE, "videos"))   # folder with the raw videos
# complexity 2 (heavy) -> data/pose_mp ; 1 (full, the original system's setting) -> pose_mpfull ; 0 -> pose_mplite
COMPLEXITY = int(os.environ.get("MP_COMPLEXITY", "2"))
OUTDIR = os.path.join(BASE, "data", {2: "pose_mp", 1: "pose_mpfull", 0: "pose_mplite"}[COMPLEXITY])
FRONTAL_ONLY = os.environ.get("FRONTAL_ONLY", "0") == "1"


def run(args):
    vid, rel, complexity = args
    out = os.path.join(OUTDIR, f"{vid}.npz")
    if os.path.exists(out):
        return vid, "skip", 0.0
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=complexity,
                                  smooth_landmarks=False, enable_segmentation=False,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(os.path.join(ROOT, rel))
    fps = cap.get(cv2.CAP_PROP_FPS)
    img_l, world_l, ts = [], [], []
    t0 = time.time()
    k = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        a = np.full((33, 5), np.nan, np.float32)
        b = np.full((33, 4), np.nan, np.float32)
        if res.pose_landmarks is not None:
            for j, lm in enumerate(res.pose_landmarks.landmark):
                a[j] = (lm.x * w, lm.y * h, lm.z * w, lm.visibility, lm.presence)
            for j, lm in enumerate(res.pose_world_landmarks.landmark):
                b[j] = (lm.x, lm.y, lm.z, lm.visibility)
        img_l.append(a); world_l.append(b); ts.append(k / fps)
        k += 1
    cap.release()
    pose.close()
    dt = time.time() - t0
    np.savez_compressed(out, img=np.stack(img_l), world=np.stack(world_l), t=np.array(ts),
                        fps=fps, size=np.array([h, w]))
    return vid, k, k / dt


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    man = pd.read_csv(os.path.join(BASE, "data", "manifest.csv"))
    if FRONTAL_ONLY:
        man = man[(man.kind != "static") & (man.view == 0)]
    jobs = [(r.vid, r.rel, COMPLEXITY) for r in man.itertuples()]
    # longest first for better load balancing
    jobs.sort(key=lambda j: -int(man.set_index("vid").loc[j[0], "n_frames"]))
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time()
    with Pool(nproc) as p:
        for vid, n, fps in p.imap_unordered(run, jobs):
            print(f"{vid}: {n} frames, {fps:.1f} fps  [{time.time()-t0:.0f}s]", flush=True)
    print("done", time.time() - t0)
