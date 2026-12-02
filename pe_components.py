"""Candidate extensions (not adopted) across pose backbones, with paired tests against NN-DTW."""
import os, sys, time
import numpy as np, pandas as pd
import od, innov

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
VARIANTS = [("NN-DTW (baseline)", dict(), True), ("+A self-calibration", dict(), False),
            ("+A+B mirror augmentation", dict(m=True), False), ("+A+C learned metric", dict(s=True), False),
            ("+A+B+C (full)", dict(m=True, s=True), False)]


def evaluate(res, raw):
    if raw:
        res = res.copy(); res["index"] = res["raw_index"]
    S = od.collapse(res)
    S["flag"] = res[res.kind != "extra"].groupby("sid").raw_index.mean().reindex(S.index) > 1
    return S


def main():
    backbones = sys.argv[1].split(",") if len(sys.argv) > 1 else ["pose_rtmm", "pose_rtm", "pose_mpfull", "pose_mp"]
    rows, tests = [], []
    for src in backbones:
        df, seqs = od.load(src)
        ms = innov.mirrored_seqs(df, src)
        syn = innov.synthetic_seqs(df, src)
        chs = od.CHSETS["ext11v2"][0]
        for subj in ["F", "M"]:
            store = {}
            for name, kw, raw in VARIANTS:
                res = innov.run(df, seqs, subj, mseqs=ms if kw.get("m") else None, syn=syn if kw.get("s") else None)
                S = evaluate(res, raw)
                store[name] = S
                a = od.cluster_boot_auc(S)
                pa = od.cluster_boot_auc(S, level="pass")
                op = od.operating_point(S)
                E, C = od.localisation(S, chs)
                rows.append(dict(backbone=src, subject=subj, variant=name, auc=a[0], auc_lo=a[1], auc_hi=a[2],
                                 pass_auc=pa[0], **op, loc_stride=E.ok.mean(), loc_clip=C.ok.sum(), n_clips=len(C)))
            base = store["NN-DTW (baseline)"]
            for name in list(store)[1:]:
                d, lo, hi, p = od.paired_boot(store[name], base)
                tests.append(dict(backbone=src, subject=subj, variant=name, diff=d, lo=lo, hi=hi, p=p))
            print(src, subj, "done", flush=True)
    R, T = pd.DataFrame(rows), pd.DataFrame(tests)
    R.to_csv(os.path.join(OUT, "components.csv"), index=False)
    T.to_csv(os.path.join(OUT, "components_paired.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R[["backbone", "subject", "variant", "auc", "auc_lo", "auc_hi", "pass_auc", "stride_sens", "stride_spec",
             "loc_stride", "loc_clip"]].round(3).to_string())
    print(T.round(4).to_string())


if __name__ == "__main__":
    main()
