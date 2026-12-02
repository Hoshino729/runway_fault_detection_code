"""Candidate extensions of the NN-DTW detector. They were tested and NOT adopted (Table A3);
the proposed detector is implemented in od.py.

  (A) Self-calibrated scoring   : NN distance -> robust z in log space w.r.t. the leave-one-clip-out
                                  null of the user's own reference (comparable across directions/users)
  (B) Bilateral mirror augmentation of the reference: every reference stride also contributes its
                                  right-foot-initiated stride, mirrored left<->right (symmetry prior)
  (C) Style-invariant, fault-sensitive channel metric learned from correct data only:
                                  negatives = cross-style matches of the user's own correct strides,
                                  positives = biomechanically synthesised faults of those strides
                                  (outlier exposure); non-negative logistic weights -> DTW channel weights
"""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import od

FULL = od.CH                       # channel order of od.channels_from_img
SWAP = [("knee_L", "knee_R"), ("foot_L", "foot_R")]
NEG = ["spine_lat", "sh_tilt", "pel_tilt", "head_tilt", "head_roll", "ap_sep", "ap_sep_pc"]


def mirror_channels(C):
    M = C.copy()
    for a, b in SWAP:
        ia, ib = FULL.index(a), FULL.index(b)
        M[:, ia], M[:, ib] = C[:, ib], C[:, ia]
    for n in NEG:
        M[:, FULL.index(n)] = -C[:, FULL.index(n)]
    return M


def video_channels(vid, src, filt="zerophase", img=None):
    V = od.video_arrays(vid, src, filt)
    I = V["img"] if img is None else img
    return od.channels_from_img(I, V["fac"], V["H"])


def mirrored_seqs(df, src):
    """Right-heel-strike-initiated stride of each stride, mirrored (None if not available)."""
    out = []
    cache = {}
    pass_end = df.groupby("pass_id")["_e"].max()
    for i, r in df.iterrows():
        if r.vid not in cache:
            cache[r.vid] = video_channels(r.vid, src)
        C = cache[r.vid]
        L = int(r["_e"]) - int(r["_s"])
        a, b = int(r["_r"]), int(r["_r"]) + L
        if b <= min(len(C) - 1, pass_end[r.pass_id] + 3):
            out.append(np.ascontiguousarray(mirror_channels(C[a:b + 1])))
        else:
            out.append(None)
    return out


# ------------------------------------------------------------------ synthetic faults (outlier exposure)
SYN_RANGES = {"shoulder elevation": (3, 8), "head roll": (4, 10), "foot internal rotation": (10, 30),
              "step widening": (10, 30), "trunk lateral lean": (2, 6), "head drop": (5, 20),
              "stride shortening": (20, 40)}


def synthetic_seqs(df, src, seed=0):
    """For every correct clip and fault type: channels of the perturbed video, sliced into strides."""
    sys_argv = sys.argv
    sys.argv = [sys.argv[0]]
    from pe_sensitivity import perturb
    sys.argv = sys_argv
    rng = np.random.default_rng(seed)
    rows, seqs = [], []
    for vid, Dv in df[df.kind == "walk"].groupby("vid"):
        V = od.video_arrays(vid, src)
        for kind, (lo, hi) in SYN_RANGES.items():
            mag = rng.uniform(lo, hi)
            C = od.channels_from_img(perturb(V["img"], V["fac"], kind, mag), V["fac"], V["H"])
            for i, r in Dv.iterrows():
                seqs.append(np.ascontiguousarray(C[int(r["_s"]):int(r["_e"]) + 1]))
                rows.append(dict(sid=i, vid=vid, direction=r.direction, ptype=kind, mag=mag))
    return pd.DataFrame(rows), seqs


def fit_weights(Xneg, Xpos, l2=1.0):
    """Non-negative logistic regression on per-channel path costs; returns channel weights."""
    X = np.vstack([Xneg, Xpos])
    y = np.r_[np.zeros(len(Xneg)), np.ones(len(Xpos))]
    sw = np.r_[np.full(len(Xneg), 0.5 / len(Xneg)), np.full(len(Xpos), 0.5 / len(Xpos))]
    lx = np.log(X + 1e-6)
    mu, sd = lx.mean(0), lx.std(0) + 1e-6
    Z = (lx - mu) / sd
    K = X.shape[1]

    def f(p):
        w, b = p[:K], p[K]
        s = Z @ w + b
        l = np.logaddexp(0, -s) * y + np.logaddexp(0, s) * (1 - y)
        g = (1 / (1 + np.exp(-s)) - y) * sw
        return (sw * l).sum() + l2 * (w ** 2).sum() / K, np.r_[Z.T @ g + 2 * l2 * w / K, g.sum()]
    res = minimize(f, np.r_[np.ones(K) * 0.1, 0.0], jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * K + [(None, None)])
    w = res.x[:K]
    # importance of a channel on the log-cost scale -> multiplicative DTW weight (normalised to mean 1)
    wd = np.exp(w / sd) - 1 + 1e-3
    return wd / wd.mean(), w


# ------------------------------------------------------------------ generalised runner
def run(df, seqs, subject, chset="ext11v2", directions=("approach", "depart"), mseqs=None,
        syn=None, exclude_types=(), attribution=True, extra=None, ref_k=None, rng=None, return_w=False,
        reliability=False, dir_norm=False):
    chs, wts = od.CHSETS[chset] if isinstance(chset, str) else chset
    ci = [od.CH.index(c) for c in chs]
    K = len(ci)
    D = df[(df.subject == subject) & df.direction.isin(directions)]
    cor = D[D.kind == "walk"]
    rows, wlog = [], []
    for v in cor.vid.unique():
        ref = cor[cor.vid != v]
        test = D[(D.vid == v) | (D.kind == "error")]
        R = np.concatenate([seqs[i][:, ci] for i in ref.index])
        mu, sd = R.mean(0), R.std(0) + 1e-9
        for dirn in directions:
            rf, ts = ref[ref.direction == dirn], test[test.direction == dirn]
            if dir_norm and len(rf):
                Rd = np.concatenate([seqs[i][:, ci] for i in rf.index])
                mu_d, sd_d = Rd.mean(0), Rd.std(0) + 1e-9
            else:
                mu_d, sd_d = mu, sd
            Z = lambda s, mu_d=mu_d, sd_d=sd_d: np.ascontiguousarray((s[:, ci] - mu_d) / sd_d)
            if ref_k is not None:
                rf = rf.loc[rng.choice(rf.index.values, min(ref_k, len(rf)), replace=False)]
            if len(rf) < 2 or len(ts) == 0:
                continue
            pool = [Z(seqs[i]) for i in rf.index]
            pvid = list(rf.vid.values)
            orig = list(range(len(pool)))
            if mseqs is not None:
                for i in rf.index:
                    if mseqs[i] is not None:
                        pool.append(Z(mseqs[i])); pvid.append(df.vid[i])
            pvid = np.array(pvid)
            # ---- channel weights
            w = np.ones(K)
            if syn is not None:
                smeta, sseqs = syn
                ones = np.ones(K)
                Dpp = od.dist_matrix([pool[o] for o in orig], pool, ones)
                Dpp[pvid[orig][:, None] == pvid[None, :]] = np.inf
                nn = np.argmin(Dpp, 1)
                Xneg = np.array([od.dtw_attr(pool[o], pool[nn[k]], ones) for k, o in enumerate(orig)])
                sm = smeta[smeta.sid.isin(rf.index) & ~smeta.ptype.isin(exclude_types)]
                SA = [Z(sseqs[j]) for j in sm.index]
                Dsp = od.dist_matrix(SA, pool, ones)
                Dsp[np.asarray(sm.vid, dtype=str)[:, None] == pvid[None, :]] = np.inf
                nns = np.argmin(Dsp, 1)
                Xpos = np.array([od.dtw_attr(SA[k], pool[nns[k]], ones) for k in range(len(SA))])
                w, _ = fit_weights(Xneg, Xpos)
                wlog.append(dict(fold=v, direction=dirn, **{c: w[k] for k, c in enumerate(chs)}))
            elif reliability:
                # alignment-residual reliability: per-channel cost of correct-vs-correct alignments
                ones = np.ones(K)
                Dpp = od.dist_matrix([pool[o] for o in orig], pool, ones)
                Dpp[pvid[orig][:, None] == pvid[None, :]] = np.inf
                if not np.isfinite(Dpp).any(1).all():
                    Dpp = od.dist_matrix([pool[o] for o in orig], pool, ones)
                    for k, o in enumerate(orig):
                        Dpp[k, o] = np.inf
                nn = np.argmin(Dpp, 1)
                res_c = np.array([od.dtw_attr(pool[o], pool[nn[k]], ones) for k, o in enumerate(orig)])
                w = 1.0 / (np.median(res_c, 0) + 1e-3)
                w = w / w.mean()
                wlog.append(dict(fold=v, direction=dirn, **{c: w[k] for k, c in enumerate(chs)}))
            # ---- null: original reference strides vs pool of other clips
            Dpp = od.dist_matrix([pool[o] for o in orig], pool, w)
            Dpp[pvid[orig][:, None] == pvid[None, :]] = np.inf
            if not np.isfinite(Dpp).any(1).all():        # few-shot: leave-one-stride-out instead
                Dpp = od.dist_matrix([pool[o] for o in orig], pool, w)
                for k, o in enumerate(orig):
                    Dpp[k, o] = np.inf
            null = Dpp.min(1)
            nn_null = np.argmin(Dpp, 1)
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
            Dt = od.dist_matrix([t[1] for t in tests], pool, w)
            s = Dt.min(1)
            nn_t = np.argmin(Dt, 1)
            if attribution:
                natt = np.array([od.dtw_attr(pool[o], pool[nn_null[k]], w) for k, o in enumerate(orig)])
                nmu, nsd = natt.mean(0), natt.std(0) + 1e-9
            for t, (i, a, meta) in enumerate(tests):
                rec = dict(fold=v, sid=i, direction=dirn, dist=s[t], thr=thr, raw_index=s[t] / thr,
                           index=(np.log(s[t]) - med) / mad, **meta)
                if attribution:
                    att = (od.dtw_attr(a, pool[nn_t[t]], w) - nmu) / nsd
                    rec.update({f"att_{c}": att[k] for k, c in enumerate(chs)})
                rows.append(rec)
    R = pd.DataFrame(rows)
    return (R, pd.DataFrame(wlog)) if return_w else R
