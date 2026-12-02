"""Paper experiments - runtime on a laptop CPU (Intel i7-12700H), single process."""
import os, sys, time, platform
import numpy as np
import pandas as pd
import cv2
import od
import gaitlib as g

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
ROOT = os.environ.get("RUNWAY_VIDEOS", os.path.join(od.BASE, "videos"))
TP = os.path.join(od.BASE, "third_party")
sys.path.insert(0, os.path.join(TP, "rtmlib"))


def frames(n=170, start=150):
    man = pd.read_csv(os.path.join(od.BASE, "data", "manifest.csv")).set_index("vid")
    cap = cv2.VideoCapture(os.path.join(ROOT, man.loc["F07", "rel"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for _ in range(n):
        ok, fr = cap.read()
        out.append(fr)
    return out


def main():
    F = frames()
    mpk = np.load(os.path.join(od.BASE, "data", "pose_mp", "F07.npz"))["img"][150:150 + len(F)]
    rows = []
    import mediapipe as mp
    for cx, name in [(0, "MediaPipe-Lite"), (1, "MediaPipe-Full"), (2, "MediaPipe-Heavy")]:
        pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=cx, smooth_landmarks=False)
        ts = []
        for k, fr in enumerate(F):
            t0 = time.perf_counter()
            pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            ts.append(time.perf_counter() - t0)
        pose.close()
        ts = np.array(ts[20:]) * 1000
        rows.append(dict(stage="pose", model=name, ms_per_frame=ts.mean(), p95=np.percentile(ts, 95), fps=1000 / ts.mean()))
        print(rows[-1], flush=True)
    from rtmlib import RTMPose
    for f, size, name in [("rtmpose-m_halpe26_256x192.onnx", (192, 256), "RTMPose-m"),
                          ("rtmpose-x_halpe26_384x288.onnx", (288, 384), "RTMPose-x")]:
        m = RTMPose(os.path.join(TP, "models", f), model_input_size=size, backend="onnxruntime", device="cpu")
        ts = []
        for k, fr in enumerate(F):
            p = mpk[k]
            box = [np.nanmin(p[:, 0]) - 40, np.nanmin(p[:, 1]) - 40, np.nanmax(p[:, 0]) + 40, np.nanmax(p[:, 1]) + 40]
            t0 = time.perf_counter()
            m(fr, bboxes=[box])
            ts.append(time.perf_counter() - t0)
        ts = np.array(ts[20:]) * 1000
        rows.append(dict(stage="pose (person box given)", model=name, ms_per_frame=ts.mean(),
                         p95=np.percentile(ts, 95), fps=1000 / ts.mean()))
        print(rows[-1], flush=True)
    # ---------------- analysis stage: channels + DTW scoring of one walking pass
    df, seqs = od.load("pose_rtmm", "zerophase")
    chs, wts = od.CHSETS["ext11v2"]
    ci = [od.CH.index(c) for c in chs]
    ref = [s[:, ci] for s in seqs[:50]]
    test = [s[:, ci] for s in seqs[50:56]]                     # ~ one walking pass
    od.dist_matrix(test[:1], ref[:2], np.ones(len(ci)))         # JIT warm-up
    for nref in [10, 25, 50]:
        t0 = time.perf_counter()
        for _ in range(20):
            D = od.dist_matrix(test, ref[:nref], np.ones(len(ci)))
            for a, b in enumerate(np.argmin(D, 1)):
                od.dtw_attr(test[a], ref[:nref][b], np.ones(len(ci)))
        dt = (time.perf_counter() - t0) / 20 * 1000
        rows.append(dict(stage="scoring + attribution of one pass (6 strides)", model=f"{nref} reference strides",
                         ms_per_frame=np.nan, p95=np.nan, fps=np.nan, ms_total=dt))
        print(rows[-1], flush=True)
    V = od.video_arrays("F07", "pose_rtmm")
    t0 = time.perf_counter()
    for _ in range(20):
        od.channels_from_img(V["img"], V["fac"], V["H"])
    rows.append(dict(stage="channel computation", model=f"{len(V['img'])} frames", ms_total=(time.perf_counter() - t0) / 20 * 1000))
    R = pd.DataFrame(rows)
    R["cpu"] = platform.processor()
    R.to_csv(os.path.join(OUT, "runtime.csv"), index=False)
    print(R.round(2).to_string())


if __name__ == "__main__":
    main()
