"""NB-DTW: normalcy-band dynamic time warping. Candidate extension that was tested and NOT
adopted (Section 4.6); it is not part of the proposed detector, which is implemented in od.py.

Each reference clip (one walking style) and walking direction yields a phase-resolved
normalcy band: mean and SD of every channel over the time-normalised gait cycle. A test stride
is aligned by DTW to every band and the local cost is the phase-specific z-score
((x - mu(t)) / sd(t)), so deviations are judged against the natural variability of that
channel at that gait phase (the 'normal band' idea of clinical gait analysis), and the nearest
style band defines the reference. Scores are calibrated against leave-one-clip-out null scores
of the reference strides (robust z in log space)."""
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.stats import norm
import od

TB = 40   # samples per normalised gait cycle in a band


@njit(cache=True)
def _dtw_band(a, mu, sg, attr_out):
    n, m, K = a.shape[0], mu.shape[0], a.shape[1]
    D = np.full((n + 1, m + 1), np.inf)
    L = np.zeros((n + 1, m + 1))
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0.0
            for k in range(K):
                z = (a[i - 1, k] - mu[j - 1, k]) / sg[j - 1, k]
                c += z * z
            c = np.sqrt(c / K)
            best, bl = D[i - 1, j - 1], L[i - 1, j - 1]
            if D[i - 1, j] < best:
                best, bl = D[i - 1, j], L[i - 1, j]
            if D[i, j - 1] < best:
                best, bl = D[i, j - 1], L[i, j - 1]
            D[i, j] = c + best
            L[i, j] = bl + 1
    if attr_out.shape[0] > 0:
        i, j = n, m
        cnt = 0
        for k in range(K):
            attr_out[k] = 0.0
        while i > 0 and j > 0:
            for k in range(K):
                z = (a[i - 1, k] - mu[j - 1, k]) / sg[j - 1, k]
                attr_out[k] += z * z
            cnt += 1
            best = D[i - 1, j - 1]; bi, bj = i - 1, j - 1
            if D[i - 1, j] < best:
                best = D[i - 1, j]; bi, bj = i - 1, j
            if D[i, j - 1] < best:
                bi, bj = i, j - 1
            i, j = bi, bj
        for k in range(K):
            attr_out[k] = np.sqrt(attr_out[k] / cnt)
    return D[n, m] / L[n, m]


@njit(parallel=True, cache=True)
def _band_matrix(X, off, MU, SG):
    n = len(off) - 1
    nb = MU.shape[0]
    out = np.empty((n, nb))
    for i in prange(n):
        a = X[off[i]:off[i + 1]]
        dummy = np.zeros(0)
        for b in range(nb):
            out[i, b] = _dtw_band(a, MU[b], SG[b], dummy)
    return out


def make_bands(strides, floor=0.35, smooth=3):
    R = np.stack([od._resample(s, TB) for s in strides])            # (n, TB, K)
    mu = R.mean(0)
    sd = R.std(0, ddof=1) if len(R) > 1 else np.zeros_like(mu)
    if smooth > 1:                                                   # circular smoothing of the band
        k = np.ones(smooth) / smooth
        sd = np.stack([np.convolve(np.r_[c[-1:], c, c[:1]], k, "same")[1:-1] for c in sd.T], 1)
    return mu, np.sqrt(sd ** 2 + floor ** 2)


def band_attr(a, mu, sg):
    out = np.zeros(a.shape[1])
    _dtw_band(np.ascontiguousarray(a), mu, sg, out)
    return out


def run(df, seqs, subject, chset="ext11v2", directions=("approach", "depart"), floor=0.35,
        pooled=False, extra=None, ref_k=None, rng=None):
    chs, _ = od.CHSETS[chset] if isinstance(chset, str) else chset
    ci = [od.CH.index(c) for c in chs]
    D = df[(df.subject == subject) & df.direction.isin(directions)]
    cor = D[D.kind == "walk"]
    rows = []
    for v in cor.vid.unique():
        ref = cor[cor.vid != v]
        test = D[(D.vid == v) | (D.kind == "error")]
        R = np.concatenate([seqs[i][:, ci] for i in ref.index])
        mu0, sd0 = R.mean(0), R.std(0) + 1e-9
        Z = lambda s: np.ascontiguousarray((s[:, ci] - mu0) / sd0)
        for dirn in directions:
            rf, ts = ref[ref.direction == dirn], test[test.direction == dirn]
            if ref_k is not None:
                rf = rf.loc[rng.choice(rf.index.values, min(ref_k, len(rf)), replace=False)]
            groups = {"all": rf} if pooled else {c: g for c, g in rf.groupby("vid")}
            names = list(groups)
            bands = [make_bands([Z(seqs[i]) for i in groups[c].index], floor) for c in names]
            MU = np.ascontiguousarray(np.stack([b[0] for b in bands]))
            SG = np.ascontiguousarray(np.stack([b[1] for b in bands]))
            # null: reference strides against the bands of the other clips (leave-one-clip-out)
            null = []
            for c in names:
                if pooled or len(names) < 2:
                    continue
                others = [k for k, n_ in enumerate(names) if n_ != c]
                X, off = od._pack([Z(seqs[i]) for i in groups[c].index])
                null.append(_band_matrix(X, off, MU[others], SG[others]).min(1))
            if pooled or len(names) < 2:      # fallback: leave-one-stride-out within the pooled band
                allz = [Z(seqs[i]) for i in rf.index]
                for q in range(len(allz)):
                    mu_q, sg_q = make_bands([a for k, a in enumerate(allz) if k != q], floor)
                    null.append(np.array([_dtw_band(allz[q], mu_q, sg_q, np.zeros(0))]))
            null = np.concatenate(null)
            ln = np.log(null)
            med, mad = np.median(ln), 1.4826 * np.median(np.abs(ln - np.median(ln))) + 1e-6
            thr = np.percentile(null, 95)
            tests = [(i, Z(seqs[i]), dict(vid=r.vid, pass_id=r.pass_id, y=r.y, kind=r.kind)) for i, r in ts.iterrows()]
            if extra is not None:
                eseqs, emeta = extra
                em = emeta[(emeta.fold == v) & (emeta.direction == dirn)]
                tests += [(-1, Z(eseqs[i]), dict(kind="extra", eid=i, **{c: r[c] for c in em.columns
                                                                         if c not in ("fold", "direction")}))
                          for i, r in em.iterrows()]
            X, off = od._pack([t[1] for t in tests])
            Dm = _band_matrix(X, off, MU, SG)
            best = Dm.argmin(1)
            sc = Dm.min(1)
            for t, (i, a, meta) in enumerate(tests):
                att = band_attr(a, MU[best[t]], SG[best[t]])
                rec = dict(fold=v, sid=i, direction=dirn, dist=sc[t], thr=thr,
                           z=(np.log(sc[t]) - med) / mad, index=sc[t] / thr, **meta)
                rec.update({f"att_{c}": att[k] for k, c in enumerate(chs)})
                rows.append(rec)
    return pd.DataFrame(rows)
