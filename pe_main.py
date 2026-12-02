"""Main result (Table 4): detection performance of the proposed detector for each participant, for
both walking directions and for the approach passes only, at the P90 and P95 reference-only thresholds.

usage: python pe_main.py [keypoint source] [keypoint filter]"""
import os, sys
import pandas as pd
import od

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
SRC = sys.argv[1] if len(sys.argv) > 1 else "pose_rtmm"
FILT = sys.argv[2] if len(sys.argv) > 2 else "adaptive"


def main():
    df, seqs = od.load(SRC, FILT)
    rows = []
    for subj in ["F", "M"]:
        for dirs, dname in [(("approach", "depart"), "both"), (("approach",), "approach only")]:
            rec = dict(subject=subj, directions=dname)
            for q in [90, 95]:
                S = od.collapse(od.run_loco(df, seqs, subj, "ext11v2", q=q, directions=dirs))
                op = od.operating_point(S)
                rec.update({f"{k}_P{q}": v for k, v in op.items() if not k.endswith("bacc")})
            # AUROC of the anomaly index with the P95 threshold
            rec["auc"], rec["auc_lo"], rec["auc_hi"] = od.cluster_boot_auc(S, n=2000)
            rec["pass_auc"] = od.cluster_boot_auc(S, level="pass", n=500)[0]
            rows.append(rec)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, f"main_table_{SRC}_{FILT}.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).T.to_string())


if __name__ == "__main__":
    main()
