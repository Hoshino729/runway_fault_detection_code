"""Benchmark of the proposed detector against re-implemented published models under the identical
leave-one-correct-clip-out protocol. Metric: AUROC within each (held-out clip, walking direction)
cell, averaged (threshold- and scale-free); per-fault AUROC for the critical-difference analysis."""
import os, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import od
import bench_models as bm

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
SRC = sys.argv[1] if len(sys.argv) > 1 else "pose_rtmm"
FILT = sys.argv[2] if len(sys.argv) > 2 else "adaptive"
SEEDS = [0, 1, 2]
IND = ["f_fpa", "f_knee_frontal", "f_step_width", "f_cross", "f_stride_len", "f_cadence", "f_stance_ratio",
       "f_step_asym", "f_sh_tilt", "f_sh_tilt_rng", "f_sh_width", "f_sh_elev", "f_head_tilt", "f_head_shift",
       "f_trunk_lat", "f_trunk_lat_rng", "f_trunk_ratio", "f_pel_tilt", "f_pel_tilt_rng", "f_hip_sway"]
COCO_FROM_MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

METHODS = [
    # name, group, representation, factory, stochastic
    ("Isolation Forest", "I classical", "ind", lambda s: bm.IForest(), False),
    ("One-class SVM", "I classical", "ind", lambda s: bm.OCSVM(), False),
    ("LOF", "I classical", "ind", lambda s: bm.LOF(), False),
    ("kNN", "I classical", "ind", lambda s: bm.KNN(), False),
    ("ECOD", "I classical", "ind", lambda s: bm.ECOD(), False),
    ("COPOD", "I classical", "ind", lambda s: bm.COPOD(), False),
    ("Euclidean NN", "II sequence distance", "seq", lambda s: bm.NNSeq("euclid"), False),
    ("DTW_I NN", "II sequence distance", "seq", lambda s: bm.NNSeq("dtw_i"), False),
    ("DDTW NN", "II sequence distance", "seq", lambda s: bm.NNSeq("ddtw"), False),
    ("shapeDTW NN", "II sequence distance", "seq", lambda s: bm.NNSeq("shapedtw"), False),
    ("soft-DTW NN", "II sequence distance", "seq", lambda s: bm.NNSeq("softdtw"), False),
    ("Conv-AE", "III deep time series", "tensor", lambda s: bm.ConvAE(s), True),
    ("LSTM-AE", "III deep time series", "tensor", lambda s: bm.LSTMAE(s), True),
    ("Deep SVDD", "III deep time series", "tensor", lambda s: bm.DeepSVDD(s), True),
    ("USAD", "III deep time series", "tensor", lambda s: bm.USAD(s), True),
    ("USAD (70 epochs)", "III deep time series", "tensor", lambda s: bm.USAD(s, epochs=70), True),
    ("USAD (alpha=1, beta=0)", "III deep time series", "tensor", lambda s: bm.USAD(s, alpha=1.0, beta=0.0), True),
    ("TranAD", "III deep time series", "tensor", lambda s: bm.TranAD(s), True),
    ("Anomaly Transformer", "III deep time series", "tensor", lambda s: bm.AnomalyTransformer(s), True),
    ("TimesNet", "III deep time series", "tensor", lambda s: bm.TimesNet(s), True),
    ("MPED-RNN", "IV skeleton VAD", "skel", lambda s: bm.MPEDRNN(s), True),
    ("ST-GCN AE (GEPC backbone)", "IV skeleton VAD", "skel", lambda s: bm.STGCNAE(s), True),
    ("STG-NF", "IV skeleton VAD", "skel", lambda s: bm.STGNF(s), True),
    ("AE+GMM (Liao et al.)", "V movement assessment", "tensor", lambda s: bm.AEGMM(s), True),
    ("Conv-AE on raw skeleton", "VII representation control", "skelseq", lambda s: bm.ConvAE(s), True),
    ("TimesNet on raw skeleton", "VII representation control", "skelseq", lambda s: bm.TimesNet(s), True),
    ("TranAD on raw skeleton", "VII representation control", "skelseq", lambda s: bm.TranAD(s), True),
    ("NN-DTW, 4 channels (original system)", "VI ours", "seq4", lambda s: bm.NNSeq("dtw_d"), False),
    ("NN-DTW, 11 channels (proposed)", "VI ours", "seq", lambda s: bm.NNSeq("dtw_d"), False),
]


def skeleton_windows(df):
    out = []
    for vid, s0, e0 in zip(df.vid, df["_s"], df["_e"]):
        I = od.video_arrays(vid, SRC, FILT)["img"][int(s0):int(e0) + 1][:, COCO_FROM_MP, :2]
        t = np.linspace(0, len(I) - 1, 24)
        W = np.stack([np.stack([np.interp(t, np.arange(len(I)), I[:, j, c]) for j in range(17)], 1) for c in range(2)], 0)
        W = W - W.mean((1, 2), keepdims=True)                 # STG-NF normalisation
        W = W / (W[1].std() + 1e-6)
        out.append(W.astype(np.float32))
    return np.stack(out)


def main():
    df, seqs = od.load(SRC, FILT)
    sk = skeleton_windows(df)
    ind = df[IND].values.astype(float)
    ci11 = [od.CH.index(c) for c in od.CHSETS["ext11v2"][0]]
    ci4 = [od.CH.index(c) for c in od.CHSETS["orig4"][0]]
    w4 = np.sqrt(np.array(od.CHSETS["orig4"][1]))
    names = sys.argv[3].split("|") if len(sys.argv) > 3 else None
    methods = [m for m in METHODS if names is None or m[0] in names]
    rows, faults, cells = [], [], []
    subjects = os.environ.get("BENCH_SUBJECTS", "F,M").split(",")
    for name, group, rep, fac, stoch in methods:
        t0 = time.time()
        for subj in subjects:
            D = df[df.subject == subj]
            cor = D[D.kind == "walk"]
            cell_auc, fault_auc = [], {}
            for v in cor.vid.unique():
                ref = cor[cor.vid != v]
                R = np.concatenate([seqs[i][:, ci11] for i in ref.index])
                mu, sd = R.mean(0), R.std(0) + 1e-9
                R4 = np.concatenate([seqs[i][:, ci4] for i in ref.index])
                mu4, sd4 = R4.mean(0), R4.std(0) + 1e-9
                for dirn in ["approach", "depart"]:
                    rf = ref[ref.direction == dirn]
                    te = D[((D.vid == v) | (D.kind == "error")) & (D.direction == dirn)]
                    if len(rf) < 3 or (te.kind == "walk").sum() == 0:
                        continue

                    def X(idx):
                        if rep == "ind":
                            return ind[idx]
                        if rep == "skel":
                            return sk[idx]
                        if rep == "skelseq":
                            return sk[idx].transpose(0, 1, 3, 2).reshape(len(idx), -1, sk.shape[2])
                        if rep == "seq4":
                            return [np.ascontiguousarray((seqs[i][:, ci4] - mu4) / sd4 * w4) for i in idx]
                        Z = [np.ascontiguousarray((seqs[i][:, ci11] - mu) / sd) for i in idx]
                        return Z if rep == "seq" else np.stack([od._resample(z).T for z in Z]).astype(np.float32)
                    scs = []
                    for s in (SEEDS if stoch else [0]):
                        m = fac(s).fit(X(rf.index.values))
                        scs.append(m.score(X(te.index.values)))
                    sc = np.mean(scs, 0)
                    y = (te.kind == "error").values
                    cell_auc.append(roc_auc_score(y, sc))
                    cells.append(dict(method=name, group=group, subject=subj, fold=v, direction=dirn, fault="ALL",
                                      auc=cell_auc[-1]))
                    for lab in te[te.kind == "error"].y.unique():
                        msk = (te.kind == "walk").values | (te.y == lab).values
                        fault_auc.setdefault(lab, []).append(roc_auc_score(y[msk], sc[msk]))
                        cells.append(dict(method=name, group=group, subject=subj, fold=v, direction=dirn, fault=lab,
                                          auc=fault_auc[lab][-1]))
            rows.append(dict(method=name, group=group, representation=rep, subject=subj,
                             auc=np.mean(cell_auc), auc_sd=np.std(cell_auc), cells=len(cell_auc)))
            for lab, v_ in fault_auc.items():
                faults.append(dict(method=name, group=group, subject=subj, fault=lab, auc=np.mean(v_)))
        print(f"{name:40s} " + "  ".join(f"{r['subject']} {r['auc']:.3f}" for r in rows[-len(subjects):]) +
              f"  [{time.time()-t0:.0f}s]", flush=True)
    R, Fa = pd.DataFrame(rows), pd.DataFrame(faults)
    suf = f"{SRC}_{FILT}" + ("_part" if names else "") + ("" if subjects == ["F", "M"] else "_" + "".join(subjects))
    pd.DataFrame(cells).to_csv(os.path.join(OUT, f"benchmark_cells_{suf}.csv"), index=False)
    R.to_csv(os.path.join(OUT, f"benchmark_{suf}.csv"), index=False)
    Fa.to_csv(os.path.join(OUT, f"benchmark_perfault_{suf}.csv"), index=False)
    pd.set_option("display.width", 220)
    print(R.pivot_table(index=["group", "method"], columns="subject", values="auc").round(3).to_string())


if __name__ == "__main__":
    main()
