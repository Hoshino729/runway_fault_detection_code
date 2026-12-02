"""Critical-difference analysis (Demsar 2006): Friedman test + Nemenyi CD over (subject, fault)
datasets, Wilcoxon signed-rank tests of the proposed method vs every competitor (Holm)."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon, studentized_range
import od

RES = os.path.join(od.BASE, "results", "paper")
os.makedirs(RES, exist_ok=True)
SUF = sys.argv[1] if len(sys.argv) > 1 else "pose_rtmm_adaptive"
OURS = "NN-DTW, 11 channels (proposed)"
# USAD is reported with alpha = 1, beta = 0, the best of the three settings in pe_benchmark.py;
# the raw-skeleton runs are representation controls and are not ranked
DROP = ["USAD", "USAD (70 epochs)", "Conv-AE on raw skeleton", "TimesNet on raw skeleton", "TranAD on raw skeleton"]


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def main():
    F = pd.read_csv(os.path.join(RES, f"benchmark_perfault_{SUF}.csv"))
    F = F[~F.method.isin(DROP)]
    M = F.pivot_table(index=["subject", "fault"], columns="method", values="auc").dropna(axis=1)
    k, N = M.shape[1], M.shape[0]
    ranks = np.array([rankdata(-r) for r in M.values])
    avg = pd.Series(ranks.mean(0), index=M.columns).sort_values()
    stat, p = friedmanchisquare(*[M[c].values for c in M.columns])
    q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    rows = []
    for c in M.columns:
        if c == OURS:
            continue
        try:
            pw = wilcoxon(M[OURS], M[c], zero_method="zsplit").pvalue
        except ValueError:
            pw = 1.0
        rows.append(dict(method=c, mean_auc=M[c].mean(), avg_rank=avg[c], wins=int((M[OURS] > M[c]).sum()),
                         ties=int((M[OURS] == M[c]).sum()), losses=int((M[OURS] < M[c]).sum()), p_wilcoxon=pw))
    W = pd.DataFrame(rows)
    W["p_holm"] = holm(W.p_wilcoxon.values)
    W = W.sort_values("avg_rank")
    W.to_csv(os.path.join(RES, f"cd_wilcoxon_{SUF}.csv"), index=False)
    print(f"datasets N={N}, methods k={k}, Friedman chi2={stat:.1f} p={p:.2e}, Nemenyi CD={cd:.2f}")
    print(f"proposed: mean AUC {M[OURS].mean():.3f}, avg rank {avg[OURS]:.2f}")
    print(W.round(4).to_string())


if __name__ == "__main__":
    main()
