"""(1) dtw_frame_cost: per-frame, per-channel cost along the DTW path. It is used for the temporal
explanation of the proposed method.

(2) CC-DTW (everything else in this file): channel-wise calibrated p-values combined by the Cauchy
combination test. This is a candidate extension that was tested and NOT adopted (Section 4.6);
it is not part of the proposed detector, which is implemented in od.py.

Components
  1. Dual alignment: dependent DTW (all channels share one warping path, DTW_D) and
     independent per-channel DTW (DTW_I), each to the nearest reference stride.
  2. Reference calibration: every distance is compared with its leave-one-reference-clip-out
     null distribution -> channel-wise p-values (conformal and tail-smoothed versions), which
     put heterogeneous channels on one probabilistic scale without hand-set weights.
  3. Cauchy combination test (CCT) fuses channel and joint p-values into a stride p-value,
     and stride p-values into a pass p-value (valid under arbitrary dependence).
  4. Explanation: region = channel with the smallest p-value; gait phase = per-frame cost
     profile along the warping path.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from numba import njit
import od


# ------------------------------------------------------------------ p-value utilities
def cct(P, axis=-1, w=None):
    """Cauchy combination test (Liu & Xie, JASA 2020)."""
    P = np.clip(np.asarray(P, float), 1e-15, 1 - 1e-15)
    t = np.tan((0.5 - P) * np.pi)
    T = t.mean(axis) if w is None else (t * w).sum(axis) / np.sum(w)
    return np.clip(0.5 - np.arctan(T) / np.pi, 1e-300, 1.0)


def smooth_p(s, null):
    """Tail-smoothed p-value: robust standardisation of log-distance against the null."""
    ln = np.log(null + 1e-12)
    med = np.median(ln)
    mad = 1.4826 * np.median(np.abs(ln - med)) + 1e-6
    z = (np.log(s + 1e-12) - med) / mad
    return norm.sf(z), z


def conformal_p(s, null):
    null = np.sort(null)
    ge = len(null) - np.searchsorted(null, s, side="left")
    return (1.0 + ge) / (len(null) + 1.0)


# ------------------------------------------------------------------ phase-resolved cost
@njit(cache=True)
def dtw_frame_cost(a, b, w):
    """Per-frame (test time index) and per-channel cost along the optimal dependent path."""
    n, m, K = a.shape[0], b.shape[0], a.shape[1]
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0.0
            for k in range(K):
                d = a[i - 1, k] - b[j - 1, k]
                c += w[k] * d * d
            D[i, j] = np.sqrt(c) + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    out = np.zeros((n, K))
    cnt = np.zeros(n)
    i, j = n, m
    while i > 0 and j > 0:
        for k in range(K):
            d = a[i - 1, k] - b[j - 1, k]
            out[i - 1, k] += w[k] * d * d
        cnt[i - 1] += 1
        best = D[i - 1, j - 1]; bi, bj = i - 1, j - 1
        if D[i - 1, j] < best:
            best = D[i - 1, j]; bi, bj = i - 1, j
        if D[i, j - 1] < best:
            bi, bj = i, j - 1
        i, j = bi, bj
    for t in range(n):
        if cnt[t] > 0:
            for k in range(K):
                out[t, k] /= cnt[t]
    return out


def _nn_null(Drr, same):
    D = Drr.copy()
    D[same] = np.inf
    m = D.min(1)
    return m[np.isfinite(m)], np.argmin(D, 1)


# ------------------------------------------------------------------ main runner
def run(df, seqs, subject, chset="ext11v2", directions=("approach", "depart"), phase=False,
        extra=None, ref_k=None, rng=None):
    """LOCO evaluation of CC-DTW. Returns one row per (fold, test stride)."""
    chs, wts = od.CHSETS[chset] if isinstance(chset, str) else chset
    ci = [od.CH.index(c) for c in chs]
    K = len(ci)
    w = np.ones(K)
    D = df[(df.subject == subject) & df.direction.isin(directions)]
    cor = D[D.kind == "walk"]
    rows = []
    for v in cor.vid.unique():
        ref = cor[cor.vid != v]
        test = D[(D.vid == v) | (D.kind == "error")]
        R = np.concatenate([seqs[i][:, ci] for i in ref.index])
        mu, sd = R.mean(0), R.std(0) + 1e-9
        Z = lambda s: np.ascontiguousarray((s[:, ci] - mu) / sd)
        for dirn in directions:
            rf, ts = ref[ref.direction == dirn], test[test.direction == dirn]
            if ref_k is not None:
                rf = rf.loc[rng.choice(rf.index.values, min(ref_k, len(rf)), replace=False)]
            if len(rf) < 2 or len(ts) == 0:
                continue
            vids = np.asarray(rf.vid, dtype=object)
            same = vids[:, None] == vids[None, :]
            RA = [Z(seqs[i]) for i in rf.index]
            tests = [(i, Z(seqs[i]), dict(vid=r.vid, pass_id=r.pass_id, y=r.y, kind=r.kind))
                     for i, r in ts.iterrows()]
            if extra is not None:
                eseqs, emeta = extra
                em = emeta[(emeta.fold == v) & (emeta.direction == dirn)]
                tests += [(-1, Z(eseqs[i]), dict(kind="extra", eid=i, **{c: r[c] for c in em.columns
                                                                         if c not in ("fold", "direction")}))
                          for i, r in em.iterrows()]
            TA = [t[1] for t in tests]
            # ---- dependent (joint) alignment
            Drr = od.dist_matrix(RA, RA, w)
            null_j, nn_r = _nn_null(Drr, same)
            if len(null_j) < 2:      # all reference strides from one clip (few-shot): leave-one-stride-out
                Dd = Drr.copy(); np.fill_diagonal(Dd, np.inf); null_j = Dd.min(1); nn_r = np.argmin(Dd, 1)
                same = np.eye(len(RA), dtype=bool)
            Dtr = od.dist_matrix(TA, RA, w)
            s_j = Dtr.min(1)
            nn_t = np.argmin(Dtr, 1)
            pj, zj = smooth_p(s_j, null_j)
            pjc = conformal_p(s_j, null_j)
            # ---- independent per-channel alignment
            pc, zc, pcc = np.zeros((len(TA), K)), np.zeros((len(TA), K)), np.zeros((len(TA), K))
            for k in range(K):
                Rk = [np.ascontiguousarray(a[:, k:k + 1]) for a in RA]
                Tk = [np.ascontiguousarray(a[:, k:k + 1]) for a in TA]
                Dk = od.dist_matrix(Rk, Rk, np.ones(1))
                nk, _ = _nn_null(Dk, same)
                sk = od.dist_matrix(Tk, Rk, np.ones(1)).min(1)
                pc[:, k], zc[:, k] = smooth_p(sk, nk)
                pcc[:, k] = conformal_p(sk, nk)
            # ---- path attribution (dependent path), standardised against the reference null
            null_att = np.array([od.dtw_attr(RA[a], RA[b], w) for a, b in enumerate(nn_r)])
            nmu, nsd = null_att.mean(0), null_att.std(0) + 1e-9
            for t, (i, a, meta) in enumerate(tests):
                att = (od.dtw_attr(a, RA[nn_t[t]], w) - nmu) / nsd
                rec = dict(fold=v, sid=i, direction=dirn, s_joint=s_j[t], p_joint=pj[t], z_joint=zj[t],
                           pc_joint=pjc[t], p_ch_cct=cct(pc[t]), p_hybrid=cct(np.r_[pc[t], pj[t]]),
                           p_minp=min(1.0, K * pc[t].min()), pc_hybrid=cct(np.r_[pcc[t], pjc[t]]),
                           **meta)
                rec.update({f"z_{c}": zc[t, k] for k, c in enumerate(chs)})
                rec.update({f"att_{c}": att[k] for k, c in enumerate(chs)})
                if phase:
                    fc = dtw_frame_cost(a, RA[nn_t[t]], w)
                    prof = np.stack([np.interp(np.linspace(0, len(fc) - 1, 50), np.arange(len(fc)), fc[:, k])
                                     for k in range(K)], 1)
                    rec["phase_profile"] = prof
                rows.append(rec)
    return pd.DataFrame(rows)


SCORES = {"joint z (DTW_D)": "z_joint", "channel CCT (DTW_I)": "p_ch_cct", "hybrid CCT": "p_hybrid",
          "channel min-p (Bonferroni)": "p_minp"}


def collapse(res, pcol="p_hybrid"):
    """One row per stride; p-values of fault strides averaged over folds (geometric mean)."""
    r = res[res.kind != "extra"].copy()
    c = r[(r.kind == "walk") & (r.vid == r.fold)]
    e = r[r.kind == "error"]
    zc = [x for x in r.columns if x.startswith("z_") or x.startswith("att_")]
    pcols = [x for x in ("p_joint", "pc_joint", "p_ch_cct", "p_hybrid", "p_minp", "pc_hybrid") if x in r.columns]
    agg = {"y": "first", "pass_id": "first", "vid": "first", "direction": "first", "kind": "first"}
    agg.update({x: "mean" for x in zc})
    out = []
    for part in (c, e):
        g = part.groupby("sid")
        A = g.agg(agg)
        for p in pcols:
            A[p] = np.exp(g[p].apply(lambda s: np.log(np.clip(s, 1e-300, 1)).mean()))
        out.append(A)
    S = pd.concat(out)
    S["index"] = -np.log10(S[pcol])
    S["flag"] = S[pcol] < 0.05
    return S


def pass_pvalues(S, pcol="p_hybrid"):
    P = S.groupby("pass_id").agg(kind=("kind", "first"), y=("y", "first"), vid=("vid", "first"))
    P["p"] = S.groupby("pass_id")[pcol].apply(lambda s: cct(s.values))
    return P


def localise_p(S, chs):
    """Region of the channel with the largest calibrated deviation z (smallest p)."""
    E = S[S.kind == "error"].copy()
    zcols = [f"z_{c}" for c in chs]
    reg = [r for r in od.REGIONS if any(od.REGION[c] == r for c in chs)]
    G = np.stack([E[[f"z_{c}" for c in chs if od.REGION[c] == r]].max(1).values for r in reg], 1)
    E["region"] = np.array(reg)[G.argmax(1)]
    E["ok"] = [rg in od.EXPECTED[y] for rg, y in zip(E.region, E.y)]
    clips = []
    for vid, Ev in E.groupby("vid"):
        med = Ev[zcols].median()
        gm = {r: max(med[f"z_{c}"] for c in chs if od.REGION[c] == r) for r in reg}
        top = max(gm, key=gm.get)
        clips.append(dict(vid=vid, y=Ev.y.iloc[0], region=top, ok=top in od.EXPECTED[Ev.y.iloc[0]],
                          top_channel=med.idxmax()[2:]))
    return E, pd.DataFrame(clips)
