"""RTMPose-m / RTMPose-x keypoints (Halpe-26, with heel / big-toe / small-toe keypoints).

Person boxes are taken from the MediaPipe landmarks of the same frame (+15 % margin) so
that both backbones see the same person crop. Halpe-26 is remapped onto the 33-point
MediaPipe layout so that the downstream pipeline is unchanged (foot_index := mid-toe).
Output: data/pose_rtmm (RTMPose-m) or data/pose_rtm (RTMPose-x) /<vid>.npz with the same keys as the MediaPipe files (world = NaN)."""
import os, sys, time
import numpy as np
import pandas as pd
import cv2
from multiprocessing import Pool
from gaitlib import BASE

ROOT = os.environ.get("RUNWAY_VIDEOS", os.path.join(BASE, "videos"))   # folder with the raw videos
VARIANT = os.environ.get("RTM_VARIANT", "x")   # x: RTMPose-x 384x288 ; m: RTMPose-m 256x192
OUTDIR = os.path.join(BASE, "data", "pose_rtm" if VARIANT == "x" else "pose_rtm" + VARIANT)
# RTMPose Halpe-26 weights (OpenMMLab) and rtmlib are third-party and not included; see README.md
TP = os.path.join(BASE, "third_party")
ONNX = os.path.join(TP, "models", "rtmpose-x_halpe26_384x288.onnx" if VARIANT == "x" else "rtmpose-m_halpe26_256x192.onnx")
INPUT = (288, 384) if VARIANT == "x" else (192, 256)
sys.path.insert(0, os.path.join(TP, "rtmlib"))

# MediaPipe index -> Halpe-26 index (or tuple to average)
MAP = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 4, 9: 0, 10: 0,
       11: 5, 12: 6, 13: 7, 14: 8, 15: 9, 16: 10, 17: 9, 18: 10, 19: 9, 20: 10, 21: 9, 22: 10,
       23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16, 29: 24, 30: 25, 31: (20, 22), 32: (21, 23)}


def run(args):
    vid, rel = args
    out = os.path.join(OUTDIR, f"{vid}.npz")
    if os.path.exists(out):
        return vid, "skip", 0
    from rtmlib import RTMPose
    model = RTMPose(ONNX, model_input_size=INPUT, backend="onnxruntime", device="cpu")
    mp = np.load(os.path.join(BASE, "data", "pose_mp", f"{vid}.npz"))
    mimg = mp["img"]
    cap = cv2.VideoCapture(os.path.join(ROOT, rel))
    fps = cap.get(cv2.CAP_PROP_FPS)
    res, k, t0 = [], 0, time.time()
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        a = np.full((33, 5), np.nan, np.float32)
        p = mimg[k] if k < len(mimg) else None
        if p is not None and not np.isnan(p[:, 0]).all():
            x0, y0 = np.nanmin(p[:, 0]), np.nanmin(p[:, 1])
            x1, y1 = np.nanmax(p[:, 0]), np.nanmax(p[:, 1])
            mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
            box = [max(0, x0 - mx), max(0, y0 - my), min(fr.shape[1], x1 + mx), min(fr.shape[0], y1 + my)]
            kps, sc = model(fr, bboxes=[box])
            kps, sc = kps[0], sc[0]
            for j, h in MAP.items():
                if isinstance(h, tuple):
                    a[j, :2] = kps[list(h)].mean(0); a[j, 3] = sc[list(h)].mean()
                else:
                    a[j, :2] = kps[h]; a[j, 3] = sc[h]
            a[:, 2] = 0; a[:, 4] = a[:, 3]
        res.append(a); k += 1
    cap.release()
    h, w = fr.shape[:2] if fr is not None else mp["size"]
    np.savez_compressed(out, img=np.stack(res), world=np.full((len(res), 33, 4), np.nan, np.float32),
                        t=np.arange(len(res)) / fps, fps=fps, size=mp["size"])
    return vid, k, k / (time.time() - t0)


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    man = pd.read_csv(os.path.join(BASE, "data", "manifest.csv"))
    man = man[man.kind != "static"]
    if os.environ.get("FRONTAL_ONLY", "0") == "1":
        man = man[man.view == 0]
    jobs = [(r.vid, r.rel) for r in man.sort_values("n_frames", ascending=False).itertuples()]
    if len(sys.argv) > 2:
        jobs = [j for j in jobs if j[0] in sys.argv[2].split(",")]
    t0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as p:
        for vid, n, fps in p.imap_unordered(run, jobs):
            print(f"{vid}: {n} frames {fps:.1f} fps [{time.time()-t0:.0f}s]", flush=True)
    print("done", time.time() - t0)
