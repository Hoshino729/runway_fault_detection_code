"""Paper experiments - controlled sensitivity (dose-response) analysis.

Known faults of graded magnitude are injected into the 2D keypoints of the held-out correct
clip of each LOCO fold; detection rate (anomaly index > 1) and localisation accuracy are
measured as a function of magnitude. Reference and perturbed strides come from the same
camera, so this analysis is free of the device confound of the male fault clips."""
import os, sys
import numpy as np
import pandas as pd
import od
import gaitlib as g

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
SRC = sys.argv[1] if len(sys.argv) > 1 else "pose_rtm"
CHS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ext11", "orig4", "camrobust9"]
SUF = sys.argv[3] if len(sys.argv) > 3 else ""
CHAIN_L = [11, 13, 15, 17, 19, 21]
HEAD = list(range(0, 11))
UPPER = list(range(0, 23))

PERTS = {
    # name: (magnitudes, unit label, expected region)
    "shoulder elevation": ([0, 1, 2, 3, 4, 6, 8], "shoulder tilt (deg)", "shoulder"),
    "head roll": ([0, 2, 4, 6, 8, 10, 15], "head roll (deg)", "head-neck"),
    "foot internal rotation": ([0, 5, 10, 15, 20, 30, 40], "image foot angle (deg)", "lower limb"),
    "step widening": ([0, 5, 10, 15, 20, 30, 40], "% of hip width per side", "lower limb"),
    "trunk lateral lean": ([0, 1, 2, 3, 4, 6, 8], "trunk lean (deg)", "trunk-pelvis"),
    "head drop": ([0, 5, 10, 15, 20, 30], "% of shoulder width", "head-neck"),
    "stride shortening": ([0, 10, 20, 30, 40, 50], "% shorter AP foot separation", "lower limb"),
}


def _rot(P, piv, th):
    c, s = np.cos(th), np.sin(th)
    v = P - piv
    return piv + np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def perturb(I, fac, kind, mag):
    I = I.copy()
    if mag == 0:
        return I
    SW = np.abs(I[:, 11, 0] - I[:, 12, 0])
    HW = np.abs(I[:, 23, 0] - I[:, 24, 0])
    if kind == "shoulder elevation":
        dy = np.tan(np.radians(mag)) * SW
        I[:, CHAIN_L, 1] -= dy[:, None]
    elif kind == "head roll":
        piv = ((I[:, 11] + I[:, 12]) / 2)[:, None]
        I[:, HEAD] = _rot(I[:, HEAD], piv, np.radians(mag) * fac[:, None])
    elif kind == "trunk lateral lean":
        piv = ((I[:, 23] + I[:, 24]) / 2)[:, None]
        I[:, UPPER] = _rot(I[:, UPPER], piv, np.radians(mag) * fac[:, None])
    elif kind == "head drop":
        I[:, HEAD, 1] += (mag / 100.0) * SW[:, None]
    elif kind == "step widening":
        d = (mag / 100.0) * HW * fac
        for j in (27, 29, 31):
            I[:, j, 0] += d
        for j in (28, 30, 32):
            I[:, j, 0] -= d
        I[:, 25, 0] += d / 2
        I[:, 26, 0] -= d / 2
    elif kind == "foot internal rotation":
        th = np.radians(mag)
        for h, t_, lat in ((29, 31, 1.0), (30, 32, -1.0)):
            v = I[:, t_] - I[:, h]
            best = None
            for a in (th, -th):
                c, s = np.cos(a), np.sin(a)
                nv = np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1)
                medial = -(nv[:, 0] - v[:, 0]) * fac * lat   # >0 when toe moves toward the midline
                if best is None or medial.mean() > best[0]:
                    best = (medial.mean(), nv)
            I[:, t_] = I[:, h] + best[1]
    elif kind == "stride shortening":
        s = 1 - mag / 100.0
        for a, b, wgt in ((27, 28, 1.0), (29, 30, 1.0), (31, 32, 1.0), (25, 26, 0.5)):
            m = (I[:, a, 1] + I[:, b, 1]) / 2
            h = (I[:, a, 1] - I[:, b, 1]) / 2
            f = 1 + wgt * (s - 1)
            I[:, a, 1], I[:, b, 1] = m + f * h, m - f * h
    return I


def main():
    df, seqs = od.load(SRC)
    out = []
    for subj in ["F", "M"]:
        cor = df[(df.subject == subj) & (df.kind == "walk")]
        eseqs, emeta = [], []
        for vid, Dv in cor.groupby("vid"):
            V = od.video_arrays(vid, SRC)
            for kind, (mags, unit, region) in PERTS.items():
                for mag in mags:
                    Ip = perturb(V["img"], V["fac"], kind, mag)
                    C = od.channels_from_img(Ip, V["fac"], V["H"])
                    for i, r in Dv.iterrows():
                        eseqs.append(np.ascontiguousarray(C[int(r["_s"]):int(r["_e"]) + 1]))
                        emeta.append(dict(fold=vid, direction=r.direction, y="pert", ptype=kind, mag=mag,
                                          region_exp=region, pass_id=r.pass_id))
        emeta = pd.DataFrame(emeta)
        for cs in CHS:
            res = od.run_loco(df, seqs, subj, cs, attribution=True, extra={"pert": (eseqs, emeta)})
            X = res[res.kind == "extra"].copy()
            chs = od.CHSETS[cs][0]
            reg = [r for r in od.REGIONS if any(od.REGION[c] == r for c in chs)]
            G = np.stack([X[[f"att_{c}" for c in chs if od.REGION[c] == r]].max(1).values for r in reg], 1)
            X["region"] = np.array(reg)[G.argmax(1)]
            X["loc_ok"] = X.region == X.region_exp
            X["det"] = X["index"] > 1.0
            for (kind, mag), Z in X.groupby(["ptype", "mag"]):
                b = np.random.default_rng(0).choice(len(Z), (1000, len(Z)))
                dr = Z.det.values[b].mean(1)
                out.append(dict(subject=subj, chset=cs, ptype=kind, mag=mag, unit=PERTS[kind][1], n=len(Z),
                                det_rate=Z.det.mean(), det_lo=np.percentile(dr, 2.5), det_hi=np.percentile(dr, 97.5),
                                mean_index=Z["index"].mean(), loc_acc=Z.loc_ok.mean() if mag > 0 else np.nan))
            print(subj, cs, "done", flush=True)
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(OUT, f"sensitivity_{SRC}{SUF}.csv"), index=False)
    # minimal detectable magnitude (first level with detection >= 80 %)
    mdm = []
    for (subj, cs, kind), Z in R.groupby(["subject", "chset", "ptype"]):
        Z = Z.sort_values("mag")
        hit = Z[(Z.det_rate >= 0.8) & (Z.mag > 0)]
        mdm.append(dict(subject=subj, chset=cs, ptype=kind, unit=Z.unit.iloc[0], base_rate=Z.det_rate.iloc[0],
                        mdm80=hit.mag.iloc[0] if len(hit) else np.nan,
                        loc_acc_at_mdm=hit.loc_acc.iloc[0] if len(hit) else np.nan))
    M = pd.DataFrame(mdm)
    M.to_csv(os.path.join(OUT, f"sensitivity_mdm_{SRC}{SUF}.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R[R.chset == CHS[0]].pivot_table(index=["subject", "ptype"], columns="mag", values="det_rate").round(2).to_string())
    print(R[R.chset == CHS[0]].pivot_table(index=["subject", "ptype"], columns="mag", values="loc_acc").round(2).to_string())
    print(M.round(2).to_string())


if __name__ == "__main__":
    main()
