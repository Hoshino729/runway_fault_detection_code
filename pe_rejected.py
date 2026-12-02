"""Two further candidate extensions that were tested and not adopted (Section 4.6):
channel-wise calibrated p-values combined by the Cauchy combination test (ccdtw.py), and DTW with a
normal band as the local cost scale (nbdtw.py, all settings that were tried). The NN-DTW baseline
uses the same keypoints and the same filter.

usage: python pe_rejected.py [keypoint source] [keypoint filter]"""
import os, sys
import pandas as pd
import od, ccdtw, nbdtw

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
SRC = sys.argv[1] if len(sys.argv) > 1 else "pose_rtmm"
FILT = sys.argv[2] if len(sys.argv) > 2 else "zerophase"


def main():
    df, seqs = od.load(SRC, FILT)
    rows = []

    def add(subj, family, setting, S):
        a, lo, hi = od.cluster_boot_auc(S)
        rows.append(dict(subject=subj, family=family, setting=setting, auc=a, auc_lo=lo, auc_hi=hi))

    for subj in ["F", "M"]:
        add(subj, "NN-DTW (baseline)", "", od.collapse(od.run_loco(df, seqs, subj, "ext11v2")))
        res = ccdtw.run(df, seqs, subj)
        for name, col in ccdtw.SCORES.items():
            S = ccdtw.collapse(res, col if col.startswith("p") else "p_joint")
            if col == "z_joint":
                S["index"] = S["z_joint"]
            add(subj, "CC-DTW", name, S)
        for pooled in [False, True]:
            for floor in [0.2, 0.35, 0.5]:
                res = nbdtw.run(df, seqs, subj, floor=floor, pooled=pooled)
                for score in ["index", "z"]:
                    r = res.copy()
                    r["index"] = r[score]
                    band = "pooled" if pooled else "per-style"
                    add(subj, "NB-DTW", f"{band} band, floor {floor}, score {score}", od.collapse(r))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, f"rejected_extensions_{SRC}_{FILT}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(R.round(3).to_string())


if __name__ == "__main__":
    main()
