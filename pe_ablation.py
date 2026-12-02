"""Paper experiments - ablations of the proposed detector."""
import os, sys
import numpy as np
import pandas as pd
import od

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
SRC = sys.argv[1] if len(sys.argv) > 1 else "pose_rtm"
MAIN = sys.argv[2] if len(sys.argv) > 2 else "ext11"


def summarise(res, tag, subj, **kw):
    S = od.collapse(res)
    fa, fs = od.fold_auc(res)
    p, lo, hi = od.cluster_boot_auc(S)
    pp, plo, phi = od.cluster_boot_auc(S, level="pass")
    op = od.operating_point(S)
    return dict(tag=tag, subject=subj, fold_auc=fa, fold_sd=fs, auc=p, auc_lo=lo, auc_hi=hi,
                pass_auc=pp, pass_lo=plo, pass_hi=phi, **op, **kw)


def main():
    df, seqs = od.load(SRC)
    rows = []
    groups = {r: [c for c in od.CHSETS[MAIN][0] if od.REGION[c] == r] for r in od.REGIONS}
    for subj in ["F", "M"]:
        # ---------------- distance / aggregation / normalisation
        for name, kw in [("DTW (proposed)", {}), ("DTW, Sakoe-Chiba 10%", dict(band=0.1)),
                         ("Euclidean (time-normalised)", dict(metric="euclid")),
                         ("DTW without z-normalisation", dict(znorm=False)),
                         ("DTW, k=3", dict(k=3)), ("DTW, k=5", dict(k=5)),
                         ("DTW, mean of all refs", dict(k="mean"))]:
            res = od.run_loco(df, seqs, subj, MAIN, **kw)
            rows.append(summarise(res, name, subj, block="distance"))
        # ---------------- walking direction
        for name, dirs in [("approach (front view) only", ("approach",)), ("depart (back view) only", ("depart",))]:
            res = od.run_loco(df, seqs, subj, MAIN, directions=dirs)
            rows.append(summarise(res, name, subj, block="direction"))
        # ---------------- channel groups
        for r, chs in groups.items():
            keep = [c for c in od.CHSETS[MAIN][0] if c not in chs]
            res = od.run_loco(df, seqs, subj, (keep, [1.0] * len(keep)))
            rows.append(summarise(res, f"without {r}", subj, block="channels"))
            res = od.run_loco(df, seqs, subj, (chs, [1.0] * len(chs)))
            rows.append(summarise(res, f"only {r}", subj, block="channels"))
        for cs in ["orig4", "ext11", "ext11v2", "camrobust9"]:
            res = od.run_loco(df, seqs, subj, cs)
            rows.append(summarise(res, cs, subj, block="channels"))
        # ---------------- threshold percentile (operating point)
        for q in [80, 85, 90, 95, 99]:
            res = od.run_loco(df, seqs, subj, MAIN, q=q)
            rows.append(summarise(res, f"threshold P{q}", subj, block="threshold"))
        print(subj, "done", flush=True)
    # ---------------- smoothing filters (strides fixed, channels recomputed)
    for filt in ["zerophase", "adaptive", "none", "butter-causal", "ewma", "oneeuro", "cascade"]:
        dff, sq = od.load(SRC, filt)
        for subj in ["F", "M"]:
            res = od.run_loco(dff, sq, subj, MAIN)
            rows.append(summarise(res, f"filter: {filt}", subj, block="filter"))
        print("filter", filt, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, f"ablation_{SRC}_{MAIN}_{od.DEFAULT_FILT}.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R[["block", "tag", "subject", "fold_auc", "auc", "auc_lo", "auc_hi", "pass_auc", "stride_sens",
             "stride_spec", "pass_sens", "pass_spec"]].round(3).to_string())


if __name__ == "__main__":
    main()
