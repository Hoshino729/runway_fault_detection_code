"""Second component study: alignment-residual reliability weighting (D), direction-wise
normalisation (N), self-calibration (A) and adaptive residual-analysis filtering (E), across
four pose backbones, with paired tests against the NN-DTW baseline."""
import os, sys
import numpy as np, pandas as pd
import od, innov

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
VARIANTS = [("baseline NN-DTW", dict(), True, "zerophase"),
            ("+A", dict(), False, "zerophase"),
            ("+D", dict(reliability=True), True, "zerophase"),
            ("+N", dict(dir_norm=True), True, "zerophase"),
            ("+D+N", dict(reliability=True, dir_norm=True), True, "zerophase"),
            ("+A+D+N", dict(reliability=True, dir_norm=True), False, "zerophase"),
            ("+E", dict(), True, "adaptive"),
            ("+D+N+E", dict(reliability=True, dir_norm=True), True, "adaptive")]


def main():
    backbones = sys.argv[1].split(",") if len(sys.argv) > 1 else ["pose_rtmm", "pose_rtm", "pose_mpfull", "pose_mp"]
    chs = od.CHSETS["ext11v2"][0]
    rows, tests = [], []
    for src in backbones:
        data = {f: od.load(src, f) for f in ["zerophase", "adaptive"]}
        for subj in ["F", "M"]:
            store = {}
            for name, kw, raw, filt in VARIANTS:
                df, seqs = data[filt]
                res = innov.run(df, seqs, subj, **kw)
                if raw:
                    res["index"] = res["raw_index"]
                S = od.collapse(res)
                S["flag"] = res[res.kind != "extra"].groupby("sid").raw_index.mean().reindex(S.index) > 1
                store[name] = S
                a = od.cluster_boot_auc(S)
                pa = od.cluster_boot_auc(S, level="pass")
                op = od.operating_point(S)
                E, C = od.localisation(S, chs)
                rows.append(dict(backbone=src, subject=subj, variant=name, auc=a[0], auc_lo=a[1], auc_hi=a[2],
                                 pass_auc=pa[0], **op, loc_stride=E.ok.mean(), loc_clip=C.ok.sum()))
            for name in list(store)[1:]:
                d, lo, hi, p = od.paired_boot(store[name], store["baseline NN-DTW"])
                tests.append(dict(backbone=src, subject=subj, variant=name, diff=d, lo=lo, hi=hi, p=p))
            print(src, subj, flush=True)
    R, T = pd.DataFrame(rows), pd.DataFrame(tests)
    R.to_csv(os.path.join(OUT, "components2.csv"), index=False)
    T.to_csv(os.path.join(OUT, "components2_paired.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.pivot_table(index="variant", columns=["subject", "backbone"], values="auc").round(3).to_string())
    print(R.pivot_table(index="variant", columns=["subject", "backbone"], values="loc_clip").to_string())
    print(T.pivot_table(index="variant", columns=["subject", "backbone"], values="diff").round(3).to_string())
    print(T.pivot_table(index="variant", columns=["subject", "backbone"], values="p").round(3).to_string())


if __name__ == "__main__":
    main()
