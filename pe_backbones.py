"""Paper experiments - main results across pose backbones and channel sets, per-fault AUROC,
localisation, and paired statistical comparisons."""
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import od

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
BACKBONES = [("pose_mplite", "MediaPipe-Lite"), ("pose_mpfull", "MediaPipe-Full (original system)"),
             ("pose_mp", "MediaPipe-Heavy"), ("pose_rtmm", "RTMPose-m"), ("pose_rtm", "RTMPose-x")]


def pass_scores(S):
    return S.groupby("pass_id").agg(index=("index", "mean"), kind=("kind", "first"), y=("y", "first"))


def paired_pass_boot(SA, SB, n=4000, seed=0):
    A, B = pass_scores(SA), pass_scores(SB)
    common = A.index.intersection(B.index)
    A, B = A.loc[common], B.loc[common]
    y = (A.kind == "error").values
    rng = np.random.default_rng(seed)
    ci, fi = np.where(~y)[0], np.where(y)[0]
    d0 = roc_auc_score(y, A["index"]) - roc_auc_score(y, B["index"])
    ds = []
    for _ in range(n):
        idx = np.r_[rng.choice(ci, len(ci)), rng.choice(fi, len(fi))]
        ds.append(roc_auc_score(y[idx], A["index"].values[idx]) - roc_auc_score(y[idx], B["index"].values[idx]))
    ds = np.array(ds)
    return d0, np.percentile(ds, 2.5), np.percentile(ds, 97.5), min(1.0, max(2 * min((ds < 0).mean() + 0.5 * (ds == 0).mean(), (ds > 0).mean() + 0.5 * (ds == 0).mean()), 1 / n))


CHS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["orig4", "ext11", "camrobust9"]
SUF = sys.argv[2] if len(sys.argv) > 2 else ""


def main():
    rows, faults, locs, clips = [], [], [], []
    store = {}
    for src, bname in BACKBONES:
        df, seqs = od.load(src)
        for subj in ["F", "M"]:
            n_str = dict(n_correct=int(((df.subject == subj) & (df.kind == "walk")).sum()),
                         n_fault=int(((df.subject == subj) & (df.kind == "error")).sum()))
            for cs in CHS:
                for dirs, dname in [(("approach", "depart"), "both"), (("approach",), "front")]:
                    res = od.run_loco(df, seqs, subj, cs, attribution=True, directions=dirs)
                    S = od.collapse(res)
                    store[(src, subj, cs, dname)] = S
                    fa, fs = od.fold_auc(res)
                    p, lo, hi = od.cluster_boot_auc(S)
                    pp, plo, phi = od.cluster_boot_auc(S, level="pass")
                    rows.append(dict(backbone=bname, src=src, subject=subj, chset=cs, directions=dname,
                                     fold_auc=fa, fold_sd=fs, auc=p, auc_lo=lo, auc_hi=hi, pass_auc=pp,
                                     pass_lo=plo, pass_hi=phi, **od.operating_point(S), **n_str))
                    for lab in S[S.kind == "error"].y.unique():
                        a, l2, h2 = od.cluster_boot_auc(S, subset=[lab])
                        faults.append(dict(backbone=bname, subject=subj, chset=cs, directions=dname, fault=lab,
                                           auc=a, lo=l2, hi=h2, sens=S[S.y == lab].flag.mean()))
                    E, C = od.localisation(S, od.CHSETS[cs][0])
                    locs.append(dict(backbone=bname, subject=subj, chset=cs, directions=dname,
                                     stride_loc_acc=E.ok.mean(), clip_loc=C.ok.sum(), n_clips=len(C)))
                    C["backbone"], C["subject"], C["chset"], C["directions"] = bname, subj, cs, dname
                    clips.append(C)
        print(bname, "done", flush=True)
    R, Fa, Lo, Cl = pd.DataFrame(rows), pd.DataFrame(faults), pd.DataFrame(locs), pd.concat(clips)
    R.to_csv(os.path.join(OUT, f"main_backbones{SUF}.csv"), index=False)
    Fa.to_csv(os.path.join(OUT, f"main_perfault{SUF}.csv"), index=False)
    Lo.to_csv(os.path.join(OUT, f"main_localisation{SUF}.csv"), index=False)
    Cl.to_csv(os.path.join(OUT, f"main_localisation_clips{SUF}.csv"), index=False)
    # ------------------------------------------------------------------ paired comparisons
    comps = []
    if SUF:
        print(R[["backbone", "subject", "chset", "directions", "auc", "auc_lo", "auc_hi", "pass_auc",
                 "stride_sens", "stride_spec"]].round(3).to_string())
        print(Lo.round(3).to_string())
        return
    for subj in ["F", "M"]:
        for dname in ["both", "front"]:
            pairs = [(("pose_rtm", "ext11"), ("pose_rtm", "orig4"), "stride"),
                     (("pose_rtm", "ext11"), ("pose_mpfull", "orig4"), "pass"),
                     (("pose_rtm", "ext11"), ("pose_mp", "ext11"), "pass"),
                     (("pose_rtm", "ext11"), ("pose_mpfull", "ext11"), "pass"),
                     (("pose_mpfull", "ext11"), ("pose_mpfull", "orig4"), "stride"),
                     (("pose_rtm", "ext11"), ("pose_rtm", "camrobust9"), "stride")]
            for (sa, ca), (sb, cb), lvl in pairs:
                SA, SB = store[(sa, subj, ca, dname)], store[(sb, subj, cb, dname)]
                if lvl == "stride":
                    d, lo, hi, p = od.paired_boot(SA, SB)
                else:
                    d, lo, hi, p = paired_pass_boot(SA, SB)
                comps.append(dict(subject=subj, directions=dname, A=f"{sa}/{ca}", B=f"{sb}/{cb}", level=lvl,
                                  diff=d, lo=lo, hi=hi, p=p))
    Cp = pd.DataFrame(comps)
    Cp.to_csv(os.path.join(OUT, f"main_paired_tests{SUF}.csv"), index=False)
    pd.set_option("display.width", 260)
    print(R[["backbone", "subject", "chset", "directions", "n_correct", "n_fault", "fold_auc", "auc", "auc_lo",
             "auc_hi", "pass_auc", "stride_sens", "stride_spec", "pass_sens", "pass_spec"]].round(3).to_string())
    print(Lo.round(3).to_string())
    print(Cp.round(4).to_string())


if __name__ == "__main__":
    main()
