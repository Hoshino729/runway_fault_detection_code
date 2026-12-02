"""Core of the paper: personalised one-class detection and localisation of catwalk faults
with multichannel DTW.

Pipeline per stride:  2D keypoints -> 11 interpretable frontal-plane channels
(channel set "ext11v2") -> per-channel
z-normalisation with reference statistics -> DTW distance to the nearest correct reference
stride of the same walking direction -> anomaly index = distance / threshold, where the
threshold is the 95th percentile of leave-one-clip-out distances *within the reference*
(no fault data is ever used, neither for fitting nor for the threshold).

Evaluation: leave-one-correct-clip-out (LOCO). In fold v the reference is every correct
stride of the other correct clips; the held-out clip and all fault clips are test data.
"""
import os
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.signal import butter, lfilter
from sklearn.metrics import roc_auc_score
import gaitlib as g

BASE = g.BASE

CH = ["knee_L", "knee_R", "spine_lat", "sh_tilt", "pel_tilt", "head_tilt", "foot_L", "foot_R",
      "sh_elev", "step_width", "ap_sep", "head_roll", "ap_sep_pc"]
CH_NICE = {"knee_L": "knee angle L", "knee_R": "knee angle R", "spine_lat": "trunk lateral lean",
           "sh_tilt": "shoulder tilt", "pel_tilt": "pelvic tilt", "head_tilt": "head tilt (rel.)",
           "foot_L": "foot angle L", "foot_R": "foot angle R", "sh_elev": "ear-shoulder distance",
           "step_width": "step width", "ap_sep": "AP foot separation", "head_roll": "head roll",
           "ap_sep_pc": "AP foot separation (perspective-corrected)"}
REGION = {"knee_L": "lower limb", "knee_R": "lower limb", "foot_L": "lower limb", "foot_R": "lower limb",
          "step_width": "lower limb", "ap_sep": "lower limb", "spine_lat": "trunk-pelvis",
          "pel_tilt": "trunk-pelvis", "sh_tilt": "shoulder", "sh_elev": "head-neck",
          "head_tilt": "head-neck", "head_roll": "head-neck", "ap_sep_pc": "lower limb"}
REGIONS = ["lower limb", "trunk-pelvis", "shoulder", "head-neck"]
# a-priori mapping from the coaching definition of each fault to the body region(s)
EXPECTED = {"in-toeing": {"lower limb"}, "out-toeing": {"lower limb"},
            "out-toeing+overstride": {"lower limb"}, "understride": {"lower limb"},
            "overstride": {"lower limb"}, "uneven-shoulders": {"shoulder"},
            "uneven+swaying-shoulders": {"shoulder"}, "slouching": {"head-neck", "trunk-pelvis"},
            "sway-back": {"trunk-pelvis"}, "shrug+head-tilt": {"head-neck"}}
CHSETS = {
    "orig4": (["knee_L", "knee_R", "spine_lat", "sh_tilt"], [1.0, 1.0, 1.8, 1.5]),
    "ext11": (CH[:11], [1.0] * 11),
    "camrobust9": (["knee_L", "knee_R", "spine_lat", "sh_tilt", "pel_tilt", "head_roll", "foot_L", "foot_R",
                    "step_width"], [1.0] * 9),
    # v2: absolute head roll instead of the shoulder-relative head tilt, which couples to
    #     shoulder faults (found in the controlled sensitivity analysis)
    "ext11v2": (["knee_L", "knee_R", "spine_lat", "sh_tilt", "pel_tilt", "head_roll", "foot_L", "foot_R",
                 "sh_elev", "step_width", "ap_sep"], [1.0] * 11),
}
# channels whose value depends on camera height / distance (perspective)
CAMERA_SENSITIVE = ["sh_elev", "ap_sep", "ap_sep_pc"]
FAULT_ORDER = ["in-toeing", "out-toeing", "out-toeing+overstride", "understride", "overstride",
               "uneven-shoulders", "uneven+swaying-shoulders", "shrug+head-tilt", "slouching", "sway-back"]


# ============================================================================ filters
def _fill(x):
    flat = x.reshape(x.shape[0], -1).copy()
    idx = np.arange(len(flat))
    for c in range(flat.shape[1]):
        ok = ~np.isnan(flat[:, c])
        if ok.sum() > 1 and not ok.all():
            flat[:, c] = np.interp(idx, idx[ok], flat[ok, c])
    return flat.reshape(x.shape)


def f_butter_causal(x, fc=6.0):
    b, a = butter(4, fc / (g.FS / 2))
    y = _fill(x)
    flat = y.reshape(len(y), -1)
    zi0 = flat[0]
    out = lfilter(b, a, flat - zi0, axis=0) + zi0
    return out.reshape(x.shape)


def f_ewma(x, alpha=0.3):
    y = _fill(x).reshape(len(x), -1).copy()
    for t in range(1, len(y)):
        y[t] = alpha * y[t] + (1 - alpha) * y[t - 1]
    return y.reshape(x.shape)


def f_kalman(x, q=1.0, r=4.0):
    """Constant-velocity Kalman filter applied independently to every coordinate."""
    z = _fill(x).reshape(len(x), -1)
    n = z.shape[1]
    out = np.empty_like(z)
    s = np.stack([z[0], np.zeros(n)], 1)                 # (n,2) state: pos, vel
    P = np.tile(np.eye(2) * 10.0, (n, 1, 1))
    F = np.array([[1, 1], [0, 1]], float)
    Q = q * np.array([[0.25, 0.5], [0.5, 1.0]])
    for t in range(len(z)):
        s = s @ F.T
        P = F @ P @ F.T + Q
        S = P[:, 0, 0] + r
        K = P[:, :, 0] / S[:, None]
        innov = z[t] - s[:, 0]
        s = s + K * innov[:, None]
        P = P - K[:, :, None] * P[:, 0, :][:, None, :]
        out[t] = s[:, 0]
    return out.reshape(x.shape)


def f_movavg(x, w=7):
    y = _fill(x).reshape(len(x), -1)
    c = np.cumsum(np.vstack([np.zeros((1, y.shape[1])), y]), 0)
    out = np.empty_like(y)
    for t in range(len(y)):
        a = max(0, t - w + 1)
        out[t] = (c[t + 1] - c[a]) / (t + 1 - a)
    return out.reshape(x.shape)


def f_cascade(x):
    """The original system's causal smoothing chain: EWMA(0.3) -> Kalman -> 7-frame mean."""
    return f_movavg(f_kalman(f_ewma(x, 0.3)), 7)


def f_oneeuro(x, mincut=1.5, beta=0.02, dcut=1.0):
    y = _fill(x).reshape(len(x), -1)
    out = np.empty_like(y)
    te = 1.0 / g.FS

    def alpha(fc):
        tau = 1.0 / (2 * np.pi * fc)
        return 1.0 / (1.0 + tau / te)
    xp, dxp = y[0].copy(), np.zeros(y.shape[1])
    out[0] = y[0]
    for t in range(1, len(y)):
        dx = (y[t] - xp) / te
        ad = alpha(dcut)
        dxh = ad * dx + (1 - ad) * dxp
        fc = mincut + beta * np.abs(dxh)
        a = 1.0 / (1.0 + (1.0 / (2 * np.pi * fc)) / te)
        xh = a * y[t] + (1 - a) * xp
        out[t] = xh
        xp, dxp = xh, dxh
    return out.reshape(x.shape)


def residual_cutoff(x, fs=None, lo=2.0, hi=10.0):
    """Winter's residual analysis: the cutoff where the residual equals the noise floor
    (intercept of a line fitted to the residual at high cutoffs)."""
    from scipy.signal import filtfilt
    fs = fs or g.FS
    fcs = np.arange(1.0, 0.48 * fs, 0.5)
    res = []
    for fc in fcs:
        b, a = butter(2, fc / (fs / 2))
        res.append(np.sqrt(np.mean((x - filtfilt(b, a, x)) ** 2)))
    res = np.array(res)
    tail = fcs >= 0.32 * fs
    slope, icpt = np.polyfit(fcs[tail], res[tail], 1)
    ok = np.where(res <= max(icpt, 1e-9))[0]
    fc = fcs[ok[0]] if len(ok) else hi
    return float(np.clip(fc, lo, hi))


def f_adaptive(x):
    """Zero-phase Butterworth with a per-coordinate cutoff from residual analysis."""
    from scipy.signal import filtfilt
    y = _fill(x)
    flat = y.reshape(len(y), -1).copy()
    for c in range(flat.shape[1]):
        col = flat[:, c]
        if np.ptp(col) == 0 or len(col) < 30:
            continue
        fc = residual_cutoff(col)
        b, a = butter(4, fc / (g.FS / 2))
        flat[:, c] = filtfilt(b, a, col)
    return flat.reshape(x.shape)


FILTERS = {"zerophase": "butter", "none": "none", "butter-causal": f_butter_causal, "ewma": f_ewma,
           "oneeuro": f_oneeuro, "cascade": f_cascade, "adaptive": f_adaptive}


# ============================================================================ channels
def _ang3(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def facing_of(img):
    fac = np.sign(g.median_filter(np.nan_to_num(img[:, g.L_SH, 0] - img[:, g.R_SH, 0]), size=15))
    fac[fac == 0] = 1
    return fac


def channels_from_img(I, fac, H=None):
    """I: (T,33,>=2) pixel coordinates; fac: (T,) +1 facing camera / -1 back view."""
    I = I[..., :2]
    if H is None:
        H = g.body_height_px(I)
    m = fac[:, None]
    X = I[..., 0] * m
    Y = -I[..., 1]
    out = {}
    out["knee_L"] = _ang3(I[:, g.L_HIP], I[:, g.L_KNE], I[:, g.L_ANK])
    out["knee_R"] = _ang3(I[:, g.R_HIP], I[:, g.R_KNE], I[:, g.R_ANK])
    msx, msy = (X[:, g.L_SH] + X[:, g.R_SH]) / 2, (Y[:, g.L_SH] + Y[:, g.R_SH]) / 2
    mhx, mhy = (X[:, g.L_HIP] + X[:, g.R_HIP]) / 2, (Y[:, g.L_HIP] + Y[:, g.R_HIP]) / 2
    out["spine_lat"] = np.degrees(np.arctan2(msx - mhx, msy - mhy))
    tilt = lambda l, r: np.degrees(np.arctan2(Y[:, l] - Y[:, r], X[:, l] - X[:, r]))
    sht = tilt(g.L_SH, g.R_SH)
    out["sh_tilt"] = sht
    out["pel_tilt"] = tilt(g.L_HIP, g.R_HIP)
    out["head_roll"] = tilt(g.L_EAR, g.R_EAR)
    out["head_tilt"] = out["head_roll"] - sht
    for side, h, t_, lat in (("L", g.L_HEEL, g.L_TOE, 1.0), ("R", g.R_HEEL, g.R_TOE, -1.0)):
        vx, vy = X[:, t_] - X[:, h], Y[:, t_] - Y[:, h]
        out[f"foot_{side}"] = np.degrees(np.arctan2(lat * vx, np.abs(vy) + 1e-6))
    shw = np.abs(X[:, g.L_SH] - X[:, g.R_SH])
    hipw = np.abs(X[:, g.L_HIP] - X[:, g.R_HIP])
    mey = (Y[:, g.L_EAR] + Y[:, g.R_EAR]) / 2
    out["sh_elev"] = (mey - msy) / shw
    out["step_width"] = (X[:, g.L_ANK] - X[:, g.R_ANK]) / hipw
    out["ap_sep"] = (I[:, g.L_ANK, 1] - I[:, g.R_ANK, 1]) / H * m[:, 0]
    # analysis-only channel: dy/H^2 (tested as a perspective correction; it over-corrects
    # empirically, so it is not used in any channel set)
    out["ap_sep_pc"] = (I[:, g.L_ANK, 1] - I[:, g.R_ANK, 1]) / (H ** 2) * 1000.0 * m[:, 0]
    return np.stack([out[c] for c in CH], 1)


# ============================================================================ data
def strides_table(src):
    df = pd.read_csv(os.path.join(BASE, "data", f"strides_{src}.csv"))
    df = df[df.view == 0].reset_index(drop=True)
    df["y"] = np.where(df.kind == "walk", "correct", df.label)
    df["pass_id"] = df.vid + "|" + df.direction
    return df


_VCACHE = {}
# default keypoint filter of the pipeline; the final method uses "adaptive" (residual analysis)
DEFAULT_FILT = os.environ.get("OD_FILTER", "zerophase")


def video_arrays(vid, src, filt=None):
    filt = filt or DEFAULT_FILT
    key = (vid, src, filt)
    if key not in _VCACHE:
        P = g.prepare(vid, src=src, filt=FILTERS[filt])
        I = P["img"][..., :2]
        fac = facing_of(P["img"])
        _VCACHE[key] = dict(img=I, fac=fac, H=g.body_height_px(I), raw=P["img_raw"][..., :2], P=P)
    return _VCACHE[key]


def load(src="pose_rtm", filt=None):
    """Returns (df, seqs) with seqs[i] = (T_i, len(CH)) channel array of stride i
    (all candidate channels; a channel set from CHSETS is selected later)."""
    filt = filt or DEFAULT_FILT
    df = strides_table(src)
    seqs = []
    chan_cache = {}
    for vid, s0, e0 in zip(df.vid, df["_s"], df["_e"]):
        if vid not in chan_cache:
            V = video_arrays(vid, src, filt)
            chan_cache[vid] = channels_from_img(V["img"], V["fac"], V["H"])
        seqs.append(np.ascontiguousarray(chan_cache[vid][int(s0):int(e0) + 1]))
    return df, seqs


# ============================================================================ distances
@njit(cache=True)
def _dtw(a, b, w, band):
    n, m, K = a.shape[0], b.shape[0], a.shape[1]
    D = np.full((n + 1, m + 1), np.inf)
    L = np.zeros((n + 1, m + 1))
    D[0, 0] = 0.0
    r = int(np.ceil(band * max(n, m))) if band > 0 else max(n, m)
    for i in range(1, n + 1):
        jc = i * m / n
        jlo = max(1, int(jc - r))
        jhi = min(m, int(jc + r) + 1)
        for j in range(jlo, jhi + 1):
            c = 0.0
            for k in range(K):
                d = a[i - 1, k] - b[j - 1, k]
                c += w[k] * d * d
            c = np.sqrt(c)
            best, bl = D[i - 1, j - 1], L[i - 1, j - 1]
            if D[i - 1, j] < best:
                best, bl = D[i - 1, j], L[i - 1, j]
            if D[i, j - 1] < best:
                best, bl = D[i, j - 1], L[i, j - 1]
            D[i, j] = c + best
            L[i, j] = bl + 1
    return D[n, m] / L[n, m]


@njit(parallel=True, cache=True)
def _dist_matrix(Xa, oa, Xb, ob, w, band):
    na, nb = len(oa) - 1, len(ob) - 1
    out = np.empty((na, nb))
    for i in prange(na):
        a = Xa[oa[i]:oa[i + 1]]
        for j in range(nb):
            out[i, j] = _dtw(a, Xb[ob[j]:ob[j + 1]], w, band)
    return out


@njit(cache=True)
def dtw_attr(a, b, w):
    """DTW with per-channel cost accumulated along the optimal path (normalised by length)."""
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
    i, j = n, m
    attr = np.zeros(K)
    L = 0
    while i > 0 and j > 0:
        for k in range(K):
            d = a[i - 1, k] - b[j - 1, k]
            attr[k] += w[k] * d * d
        L += 1
        best = D[i - 1, j - 1]; bi, bj = i - 1, j - 1
        if D[i - 1, j] < best:
            best = D[i - 1, j]; bi, bj = i - 1, j
        if D[i, j - 1] < best:
            bi, bj = i, j - 1
        i, j = bi, bj
    return attr / L


def _pack(seqs):
    off = np.zeros(len(seqs) + 1, np.int64)
    off[1:] = np.cumsum([len(s) for s in seqs])
    return np.ascontiguousarray(np.concatenate(seqs).astype(np.float64)), off


def _resample(s, T=32):
    t = np.linspace(0, len(s) - 1, T)
    return np.stack([np.interp(t, np.arange(len(s)), s[:, k]) for k in range(s.shape[1])], 1)


def dist_matrix(A, B, w, metric="dtw", band=0.0):
    if metric == "euclid":
        Ra = np.stack([_resample(a) for a in A])
        Rb = np.stack([_resample(b) for b in B])
        d = ((Ra[:, None] - Rb[None]) ** 2 * w).sum(-1)
        return np.sqrt(d).mean(-1)
    Xa, oa = _pack(A)
    Xb, ob = _pack(B)
    return _dist_matrix(Xa, oa, Xb, ob, np.asarray(w, float), float(band))


# ============================================================================ one-class evaluation
def run_loco(df, seqs, subject, chset="ext11", metric="dtw", band=0.0, k=1, znorm=True,
             q=95, attribution=False, directions=("approach", "depart"), extra=None, test_seqs=None):
    """Leave-one-correct-clip-out evaluation of the nearest-reference DTW detector.

    Returns a per-(fold, stride) DataFrame with raw distance, threshold, anomaly index and
    (optionally) standardised per-channel attribution. `extra` = optional dict
    {name: (seq_list, meta_df)} of additional test strides scored in every fold."""
    chs, wts = CHSETS[chset] if isinstance(chset, str) else chset
    ci = [CH.index(c) for c in chs]
    w = np.asarray(wts, float)
    D = df[(df.subject == subject) & df.direction.isin(directions)]
    cor = D[D.kind == "walk"]
    rows = []
    for v in cor.vid.unique():
        ref = cor[cor.vid != v]
        test = D[(D.vid == v) | (D.kind == "error")]
        R = np.concatenate([seqs[i][:, ci] for i in ref.index])
        mu, sd = (R.mean(0), R.std(0) + 1e-9) if znorm else (np.zeros(len(ci)), np.ones(len(ci)))
        Z = lambda i: (seqs[i][:, ci] - mu) / sd
        for dirn in directions:
            rf = ref[ref.direction == dirn]
            ts = test[test.direction == dirn]
            if len(rf) < 2 or len(ts) == 0:
                continue
            RA = [Z(i) for i in rf.index]
            # null distribution: each reference stride vs reference strides of *other* clips
            Drr = dist_matrix(RA, RA, w, metric, band)
            vids = np.asarray(rf.vid, dtype=object)
            same = vids[:, None] == vids[None, :]
            Drr[same] = np.inf
            null = _agg(Drr, k)
            null = null[np.isfinite(null)]
            thr = np.percentile(null, q)
            TA = [Z(i) if test_seqs is None else (test_seqs[i][:, ci] - mu) / sd for i in ts.index]
            Dtr = dist_matrix(TA, RA, w, metric, band)
            sc = _agg(Dtr, k)
            if attribution:
                nn_r = np.argmin(np.where(np.isfinite(Drr), Drr, np.inf), 1)
                null_att = np.array([dtw_attr(RA[a], RA[b], w) for a, b in enumerate(nn_r)])
                nmu, nsd = null_att.mean(0), null_att.std(0) + 1e-9
                nn_t = np.argmin(Dtr, 1)
                att = np.array([(dtw_attr(TA[a], RA[b], w) - nmu) / nsd for a, b in enumerate(nn_t)])
            for j, (i, r) in enumerate(ts.iterrows()):
                rec = dict(fold=v, sid=i, vid=r.vid, pass_id=r.pass_id, direction=dirn, y=r.y,
                           kind=r.kind, dist=sc[j], thr=thr, index=sc[j] / thr)
                if attribution:
                    rec.update({f"att_{c}": att[j, kk] for kk, c in enumerate(chs)})
                rows.append(rec)
            if extra is not None:
                for name, (eseqs, emeta) in extra.items():
                    em = emeta[(emeta.fold == v) & (emeta.direction == dirn)]
                    if len(em) == 0:
                        continue
                    EA = [(eseqs[i][:, ci] - mu) / sd for i in em.index]
                    De = dist_matrix(EA, RA, w, metric, band)
                    sc_e = _agg(De, k)
                    if attribution:
                        nn_e = np.argmin(De, 1)
                        att_e = np.array([(dtw_attr(EA[a], RA[b], w) - nmu) / nsd for a, b in enumerate(nn_e)])
                    for j, (i, r) in enumerate(em.iterrows()):
                        rec = dict(fold=v, sid=-1, extra=name, eid=i, direction=dirn, y=r.get("y", name),
                                   kind="extra", dist=sc_e[j], thr=thr, index=sc_e[j] / thr,
                                   **{c: r[c] for c in em.columns if c not in ("fold", "direction", "y")})
                        if attribution:
                            rec.update({f"att_{c}": att_e[j, kk] for kk, c in enumerate(chs)})
                        rows.append(rec)
    return pd.DataFrame(rows)


def _agg(Dm, k):
    if k == 1:
        return Dm.min(1)
    s = np.sort(Dm, 1)
    out = []
    for r in s:
        r = r[np.isfinite(r)]
        out.append(np.nan if len(r) == 0 else (r.mean() if k == "mean" else r[:k].mean()))
    return np.array(out)


# ============================================================================ metrics
def collapse(res):
    """One anomaly index per stride: correct strides from their own fold, fault strides
    averaged over folds. Returns DataFrame indexed by sid."""
    r = res[res.kind != "extra"]
    c = r[(r.kind == "walk") & (r.vid == r.fold)]
    e = r[r.kind == "error"]
    agg = {"index": "mean", "dist": "mean", "y": "first", "pass_id": "first", "vid": "first",
           "direction": "first", "kind": "first"}
    attc = [x for x in r.columns if x.startswith("att_")]
    agg.update({a: "mean" for a in attc})
    out = pd.concat([c.groupby("sid").agg(agg), e.groupby("sid").agg(agg)])
    out["flag"] = out["index"] > 1.0
    return out


def fold_auc(res):
    aucs = []
    for v, r in res[res.kind != "extra"].groupby("fold"):
        c = r[(r.kind == "walk")]
        e = r[r.kind == "error"]
        aucs.append(roc_auc_score(np.r_[np.zeros(len(c)), np.ones(len(e))], np.r_[c["index"], e["index"]]))
    return np.mean(aucs), np.std(aucs)


def cluster_boot_auc(S, score="index", n=2000, seed=0, level="stride", subset=None):
    """AUROC with a cluster (pass) bootstrap 95 % CI. S = collapse() output."""
    rng = np.random.default_rng(seed)
    if subset is not None:
        S = S[S.y.isin(["correct"] + list(subset))]
    if level == "pass":
        S = S.groupby("pass_id").agg(**{score: (score, "mean")}, kind=("kind", "first"))
        S["pass_id"] = S.index
    y = (S.kind == "error").values
    point = roc_auc_score(y, S[score].values)
    groups = {k: np.where(S.pass_id.values == k)[0] for k in S.pass_id.unique()}
    cp = [k for k in groups if not y[groups[k][0]]]
    fp = [k for k in groups if y[groups[k][0]]]
    bs = []
    for _ in range(n):
        idx = np.concatenate([groups[k] for k in rng.choice(cp, len(cp))] +
                             [groups[k] for k in rng.choice(fp, len(fp))])
        yy = y[idx]
        if yy.all() or (~yy).all():
            continue
        bs.append(roc_auc_score(yy, S[score].values[idx]))
    return point, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def paired_boot(SA, SB, n=2000, seed=0):
    """AUROC(A) - AUROC(B) on the same strides, pass-cluster bootstrap. Returns diff, lo, hi, p."""
    common = SA.index.intersection(SB.index)
    SA, SB = SA.loc[common], SB.loc[common]
    y = (SA.kind == "error").values
    groups = {k: np.where(SA.pass_id.values == k)[0] for k in SA.pass_id.unique()}
    cp = [k for k in groups if not y[groups[k][0]]]
    fp = [k for k in groups if y[groups[k][0]]]
    rng = np.random.default_rng(seed)
    d0 = roc_auc_score(y, SA["index"]) - roc_auc_score(y, SB["index"])
    ds = []
    for _ in range(n):
        idx = np.concatenate([groups[k] for k in rng.choice(cp, len(cp))] +
                             [groups[k] for k in rng.choice(fp, len(fp))])
        ds.append(roc_auc_score(y[idx], SA["index"].values[idx]) - roc_auc_score(y[idx], SB["index"].values[idx]))
    ds = np.array(ds)
    p = 2 * min((ds < 0).mean() + 0.5 * (ds == 0).mean(), (ds > 0).mean() + 0.5 * (ds == 0).mean())
    return d0, np.percentile(ds, 2.5), np.percentile(ds, 97.5), min(1.0, max(p, 1.0 / n))


def operating_point(S):
    """Sensitivity / specificity at the reference-calibrated threshold (index > 1)."""
    c, e = S[S.kind == "walk"], S[S.kind == "error"]
    sens, spec = e.flag.mean(), 1 - c.flag.mean()
    P = S.groupby("pass_id").agg(frac=("flag", "mean"), kind=("kind", "first"))
    P["flag"] = P.frac >= 0.5
    pc, pe = P[P.kind == "walk"], P[P.kind == "error"]
    return dict(stride_sens=sens, stride_spec=spec, stride_bacc=(sens + spec) / 2,
                pass_sens=pe.flag.mean(), pass_spec=1 - pc.flag.mean(),
                pass_bacc=(pe.flag.mean() + 1 - pc.flag.mean()) / 2)


def localisation(S, chs):
    """Region of the most deviant channel (attribution z), stride and clip level."""
    att = [f"att_{c}" for c in chs]
    E = S[S.kind == "error"].copy()
    reg = [r for r in REGIONS if any(REGION[c] == r for c in chs)]
    G = np.stack([E[[f"att_{c}" for c in chs if REGION[c] == r]].max(1).values for r in reg], 1)
    E["region"] = np.array(reg)[G.argmax(1)]
    E["ok"] = [rg in EXPECTED[y] for rg, y in zip(E.region, E.y)]
    clips = []
    for vid, Ev in E.groupby("vid"):
        med = Ev[att].median()
        gm = {r: max(med[f"att_{c}"] for c in chs if REGION[c] == r) for r in reg}
        top = max(gm, key=gm.get)
        topch = med.idxmax()[4:]
        clips.append(dict(vid=vid, y=Ev.y.iloc[0], region=top, ok=top in EXPECTED[Ev.y.iloc[0]],
                          top_channel=topch, **{f"z_{c}": med[f"att_{c}"] for c in chs}))
    return E, pd.DataFrame(clips)
