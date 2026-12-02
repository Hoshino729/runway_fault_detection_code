"""Paper experiment - sensitivity to a change of recording camera between calibration and use.

The reference strides keep the original camera; the test clips (held-out correct clip and the
fault clips) are re-projected with a simulated camera change (weak-perspective approximation):
  roll  : in-plane rotation of the image by theta
  yaw   : horizontal foreshortening of the body about the mid-hip, factor cos(phi)
  pitch : vertical foreshortening of the body about the mid-hip, factor cos(psi)
  zoom  : uniform scaling (distance / focal length change)
Outputs the false-alarm rate on correct strides at the reference-only thresholds and the AUROC
when every test clip is seen through the changed camera."""
import os, sys
import numpy as np, pandas as pd
import od
import gaitlib as g

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
SRC = sys.argv[1] if len(sys.argv) > 1 else "pose_rtmm"
MAIN = "ext11v2"
CHANGES = {"roll (deg)": [0, 1, 2, 3, 5, 8], "yaw (deg)": [0, 5, 10, 15, 20, 30],
           "pitch (deg)": [0, 5, 10, 15, 20, 30], "zoom (scale)": [0.5, 0.75, 1.0, 1.25, 1.5]}


def transform(I, kind, v):
    I = I.copy()
    if kind.startswith("roll"):
        c = np.nanmean(I.reshape(-1, 2), 0)
        th = np.radians(v)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return (I - c) @ R.T + c
    piv = ((I[:, g.L_HIP] + I[:, g.R_HIP]) / 2)[:, None]
    if kind.startswith("yaw"):
        I[..., 0] = piv[..., 0] + (I[..., 0] - piv[..., 0]) * np.cos(np.radians(v))
    elif kind.startswith("pitch"):
        I[..., 1] = piv[..., 1] + (I[..., 1] - piv[..., 1]) * np.cos(np.radians(v))
    elif kind.startswith("zoom"):
        I = piv + (I - piv) * v
    return I


def main():
    df, seqs = od.load(SRC)
    rows = []
    for kind, levels in CHANGES.items():
        for v in levels:
            ch = {}
            for vid in df.vid.unique():
                V = od.video_arrays(vid, SRC)
                It = transform(V["img"], kind, v)
                ch[vid] = od.channels_from_img(It, od.facing_of(It), g.body_height_px(It))
            tseqs = [np.ascontiguousarray(ch[vid][int(s):int(e) + 1]) for vid, s, e in zip(df.vid, df["_s"], df["_e"])]
            for subj in ["F", "M"]:
                for q in [90, 95]:
                    res = od.run_loco(df, seqs, subj, MAIN, q=q, test_seqs=tseqs)
                    S = od.collapse(res)
                    c, e = S[S.kind == "walk"], S[S.kind == "error"]
                    P = S.groupby("pass_id").agg(frac=("flag", "mean"), kind=("kind", "first"))
                    row = dict(change=kind, level=v, subject=subj, threshold=f"P{q}",
                               fa_stride=c.flag.mean(), fa_pass=(P[P.kind == "walk"].frac >= 0.5).mean(),
                               sens_stride=e.flag.mean())
                    if q == 95:
                        row.update(auc=od.cluster_boot_auc(S, n=300)[0])
                    rows.append(row)
            print(kind, v, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, f"camera_shift_{SRC}_{od.DEFAULT_FILT}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(R[R.threshold == "P95"].pivot_table(index=["change", "level"], columns="subject",
                                               values=["fa_stride", "fa_pass", "auc"]).round(3).to_string())
    print(R[R.threshold == "P90"].pivot_table(index=["change", "level"], columns="subject",
                                               values=["fa_stride", "fa_pass"]).round(3).to_string())


if __name__ == "__main__":
    main()
