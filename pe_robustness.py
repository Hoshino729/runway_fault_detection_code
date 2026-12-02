"""Paper experiments - robustness (keypoint noise, frame rate, gait-event timing error,
missing frames), calibration budget, and inter-backbone agreement of gait events."""
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import od
import gaitlib as g

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
SRC = sys.argv[1] if len(sys.argv) > 1 else "pose_rtmm"
MAIN = sys.argv[2] if len(sys.argv) > 2 else "ext11v2"


def load_variant(noise=0.0, decim=1, jitter=0, drop=0.0, seed=0):
    df = od.strides_table(SRC)
    rng = np.random.default_rng(seed)
    chans = {}
    for vid in df.vid.unique():
        V = od.video_arrays(vid, SRC)
        X = V["raw"].copy()
        if noise > 0:
            X = X + rng.normal(0, noise * np.nanmedian(V["H"]), X.shape)
        if drop > 0:
            m = rng.random(len(X)) < drop
            m[0] = m[-1] = False
            X[m] = np.nan
            X = od._fill(X)
        if decim > 1:
            X = X[::decim]
        fs = g.FS / decim
        if od.DEFAULT_FILT == "adaptive" and decim == 1:
            Xf = od.f_adaptive(X)
        else:
            Xf = g.lowpass(X, fc=min(6.0, 0.8 * fs / 2), fs=fs)
        chans[vid] = od.channels_from_img(Xf, od.facing_of(Xf), g.body_height_px(Xf))
    seqs = []
    for vid, s0, e0 in zip(df.vid, df["_s"], df["_e"]):
        s, e = int(s0) // decim, int(e0) // decim
        if jitter:
            s += int(rng.integers(-jitter, jitter + 1))
            e += int(rng.integers(-jitter, jitter + 1))
        s = max(0, s)
        e = min(len(chans[vid]) - 1, max(e, s + 4))
        seqs.append(np.ascontiguousarray(chans[vid][s:e + 1]))
    return df, seqs


def summarise(df, seqs, subj, **kw):
    res = od.run_loco(df, seqs, subj, MAIN)
    S = od.collapse(res)
    p, lo, hi = od.cluster_boot_auc(S, n=500)
    return dict(subject=subj, auc=p, auc_lo=lo, auc_hi=hi, fold_auc=od.fold_auc(res)[0],
                pass_auc=od.cluster_boot_auc(S, level="pass", n=200)[0], **od.operating_point(S), **kw)


def budget(df, seqs, subj, directions, draws=20, seed=0):
    rng = np.random.default_rng(seed)
    chs, wts = od.CHSETS[MAIN]
    ci = [od.CH.index(c) for c in chs]
    w = np.asarray(wts, float)
    D = df[(df.subject == subj) & df.direction.isin(directions)]
    cor = D[D.kind == "walk"]
    out = []
    for k in [1, 2, 3, 5, 8, 12, 999]:
        aucs = []
        for v in cor.vid.unique():
            for _ in range(draws if k < 999 else 1):
                for dirn in directions:      # AUROC per direction (distance scales differ)
                    pool = cor[(cor.vid != v) & (cor.direction == dirn)].index.values
                    sel = rng.choice(pool, min(k, len(pool)), replace=False)
                    R = np.concatenate([seqs[i][:, ci] for i in sel])
                    mu, sd = R.mean(0), R.std(0) + 1e-9
                    RA = [(seqs[i][:, ci] - mu) / sd for i in sel]
                    tc = D[(D.vid == v) & (D.direction == dirn)].index
                    te = D[(D.kind == "error") & (D.direction == dirn)].index
                    dc = od.dist_matrix([(seqs[i][:, ci] - mu) / sd for i in tc], RA, w).min(1)
                    de = od.dist_matrix([(seqs[i][:, ci] - mu) / sd for i in te], RA, w).min(1)
                    aucs.append(roc_auc_score(np.r_[np.zeros(len(dc)), np.ones(len(de))], np.r_[dc, de]))
        out.append(dict(subject=subj, directions="+".join(directions), k=k if k < 999 else "all",
                        auc=np.mean(aucs), p10=np.percentile(aucs, 10), p90=np.percentile(aucs, 90)))
    return out


def event_agreement():
    ref = od.strides_table("pose_rtm")
    rows = []
    for src in ["pose_mplite", "pose_mpfull", "pose_mp", "pose_rtmm"]:
        T = od.strides_table(src)
        diffs, matched, total = [], 0, 0
        for vid, Tv in T.groupby("vid"):
            r = np.sort(ref[ref.vid == vid]["_s"].values)
            for s in Tv["_s"].values:
                total += 1
                if len(r) == 0:
                    continue
                d = np.min(np.abs(r - s))
                if d <= 6:
                    matched += 1
                    diffs.append(d * 1000 / g.FS)
        rows.append(dict(backbone=src, strides=len(T), match_rate=matched / total, mae_ms=np.mean(diffs),
                         p95_ms=np.percentile(diffs, 95)))
    return pd.DataFrame(rows)


def main():
    rows = []
    base_df, base_seqs = od.load(SRC)
    for subj in ["F", "M"]:
        rows.append(summarise(base_df, base_seqs, subj, factor="baseline", level=0))
    for lvl in [0.005, 0.01, 0.02, 0.03, 0.05]:
        df, sq = load_variant(noise=lvl)
        for subj in ["F", "M"]:
            rows.append(summarise(df, sq, subj, factor="keypoint noise (x body height)", level=lvl))
    for d in [2, 3, 5]:
        df, sq = load_variant(decim=d)
        for subj in ["F", "M"]:
            rows.append(summarise(df, sq, subj, factor="frame rate (Hz)", level=g.FS / d))
    for j in [1, 2, 3, 4]:
        aucs = []
        for seed in range(5):
            df, sq = load_variant(jitter=j, seed=seed)
            for subj in ["F", "M"]:
                rows.append(summarise(df, sq, subj, factor="gait-event error (ms, max)", level=j * 1000 / g.FS,
                                      seed=seed))
    for p in [0.1, 0.2, 0.3, 0.5]:
        df, sq = load_variant(drop=p)
        for subj in ["F", "M"]:
            rows.append(summarise(df, sq, subj, factor="missing frames (fraction)", level=p))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, f"robustness_{SRC}_{MAIN}_{od.DEFAULT_FILT}.csv"), index=False)
    B = pd.DataFrame(sum([budget(base_df, base_seqs, s, dirs) for s in ["F", "M"]
                          for dirs in [("approach", "depart"), ("approach",)]], []))
    B.to_csv(os.path.join(OUT, f"budget_{SRC}_{MAIN}_{od.DEFAULT_FILT}.csv"), index=False)
    E = event_agreement()
    E.to_csv(os.path.join(OUT, "event_agreement.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.groupby(["factor", "level", "subject"])[["auc", "pass_auc", "stride_sens", "stride_spec"]].mean().round(3).to_string())
    print(B.round(3).to_string())
    print(E.round(3).to_string())


if __name__ == "__main__":
    main()
