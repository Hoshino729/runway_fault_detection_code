"""Female-only statistical comparison of the benchmark (the female clips share one camera, so they
are the confound-free evaluation).

Datasets = (fault, walking direction) test conditions of the female subject (7 x 2 = 14); the AUROC
of each detector in a dataset is the mean over the five leave-one-correct-clip-out folds, which
removes the fold dependence. Friedman test + Nemenyi CD over all detectors, Wilcoxon signed-rank
tests of the proposed method against every detector with Holm correction, and a bootstrap 95% CI
of the mean AUROC difference over datasets."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon, studentized_range
import od

RES = os.path.join(od.BASE, "results", "paper")
os.makedirs(RES, exist_ok=True)
OURS = "NN-DTW, 11 channels (proposed)"
DROP = ["USAD", "USAD (70 epochs)", "Conv-AE on raw skeleton", "TimesNet on raw skeleton", "TranAD on raw skeleton"]


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def main(path):
    C = pd.read_csv(path)
    C = C[(C.subject == "F") & (C.fault != "ALL") & ~C.method.isin(DROP)]
    M = C.groupby(["fault", "direction", "method"]).auc.mean().unstack("method")
    k, N = M.shape[1], M.shape[0]
    ranks = np.array([rankdata(-r) for r in M.values])
    avg = pd.Series(ranks.mean(0), index=M.columns)
    stat, p = friedmanchisquare(*[M[c].values for c in M.columns])
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    rng = np.random.default_rng(0)
    rows = []
    for c in M.columns:
        d = (M[c] - M[OURS]).values
        boot = [d[rng.integers(0, N, N)].mean() for _ in range(5000)]
        rec = dict(method=c, mean_auc=M[c].mean(), avg_rank=avg[c], diff=d.mean(), lo=np.percentile(boot, 2.5),
                   hi=np.percentile(boot, 97.5), wins=int((d < 0).sum()), ties=int((d == 0).sum()),
                   losses=int((d > 0).sum()))
        if c != OURS:
            try:
                rec["p_wilcoxon"] = wilcoxon(M[OURS], M[c], zero_method="zsplit").pvalue
            except ValueError:
                rec["p_wilcoxon"] = 1.0
        rows.append(rec)
    W = pd.DataFrame(rows)
    m = W.method != OURS
    W.loc[m, "p_holm"] = holm(W.loc[m, "p_wilcoxon"].values)
    W = W.sort_values("avg_rank")
    W.to_csv(os.path.join(RES, "female_stats.csv"), index=False)
    with open(os.path.join(RES, "female_stats.txt"), "w") as f:
        f.write(f"female datasets N={N} (fault x direction), detectors k={k}, Friedman chi2={stat:.1f}, p={p:.2e}, "
                f"Nemenyi CD={cd:.2f}\n")
    print(f"N={N} k={k} Friedman chi2={stat:.1f} p={p:.2e} CD={cd:.2f}")
    pd.set_option("display.width", 200)
    print(W.round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "benchmark_cells_pose_rtmm_adaptive.csv"))
