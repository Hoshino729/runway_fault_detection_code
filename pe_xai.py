"""Explanation benchmark with ground truth: spatial (body region) and temporal (gait phase)
localisation of injected faults, comparing attribution methods.

Faults are injected into the 2D keypoints of the held-out correct clip of every LOCO fold,
either over the whole gait cycle (spatial ground truth) or only within a 30 % window of the
cycle centred at 15 / 50 / 85 % (spatio-temporal ground truth)."""
import os, sys, time
import numpy as np, pandas as pd
import torch
from statsmodels.stats.contingency_tables import mcnemar
import od, ccdtw
import bench_models as bm

sys_argv = sys.argv
sys.argv = [sys.argv[0]]
from pe_sensitivity import perturb
sys.argv = sys_argv

OUT = os.path.join(od.BASE, "results", "paper")
os.makedirs(OUT, exist_ok=True)
SRC = sys.argv[1] if len(sys.argv) > 1 else "pose_rtmm"
FILT = sys.argv[2] if len(sys.argv) > 2 else "adaptive"
CHS = od.CHSETS["ext11v2"][0]
CI = [od.CH.index(c) for c in CHS]
INJ = {"shoulder elevation": (8, "shoulder"), "head roll": (8, "head-neck"), "foot internal rotation": (30, "lower limb"),
       "step widening": (30, "lower limb"), "trunk lateral lean": (6, "trunk-pelvis"), "head drop": (20, "head-neck")}
IND = ["f_fpa", "f_knee_frontal", "f_step_width", "f_cross", "f_stride_len", "f_cadence", "f_stance_ratio",
       "f_step_asym", "f_sh_tilt", "f_sh_tilt_rng", "f_sh_width", "f_sh_elev", "f_head_tilt", "f_head_shift",
       "f_trunk_lat", "f_trunk_lat_rng", "f_trunk_ratio", "f_pel_tilt", "f_pel_tilt_rng", "f_hip_sway"]
REG_OF = np.array([od.REGION[c] for c in CHS])
REGS = od.REGIONS


def region_of(scores):
    return REGS[int(np.argmax([scores[REG_OF == r].max() for r in REGS]))]


def masked_perturb(V, kind, mag, strides, centre):
    """Perturb only inside a raised-cosine window (width 30 % of each stride) centred at `centre`."""
    I0 = V["img"]
    Ip = perturb(I0, V["fac"], kind, mag)
    w = np.zeros(len(I0))
    for s, e in strides:
        ph = (np.arange(s, e + 1) - s) / max(e - s, 1)
        d = np.abs(ph - centre)
        w[s:e + 1] = np.maximum(w[s:e + 1], np.where(d < 0.15, np.cos(d / 0.15 * np.pi / 2) ** 2, 0))
    return I0 + w[:, None, None] * (Ip - I0)


def build_injections(df):
    """Returns (seqs, meta) of injected held-out strides; meta has fold, direction, kind, region, centre."""
    seqs, meta = [], []
    for vid, Dv in df[df.kind == "walk"].groupby("vid"):
        V = od.video_arrays(vid, SRC, FILT)
        strides = list(zip(Dv["_s"].astype(int), Dv["_e"].astype(int)))
        for kind, (mag, reg) in INJ.items():
            for centre in [None, 0.15, 0.5, 0.85]:
                Ip = perturb(V["img"], V["fac"], kind, mag) if centre is None else masked_perturb(V, kind, mag, strides, centre)
                C = od.channels_from_img(Ip, V["fac"], V["H"])
                for i, r in Dv.iterrows():
                    seqs.append(np.ascontiguousarray(C[int(r["_s"]):int(r["_e"]) + 1]))
                    meta.append(dict(fold=vid, direction=r.direction, sid=i, ptype=kind, region=reg,
                                     centre=np.nan if centre is None else centre, subject=r.subject))
    return seqs, pd.DataFrame(meta)


def ae_attributions(Xref, Xte, seed=0):
    """Per-channel and per-time reconstruction error, and gradient x input of the AE score."""
    m = bm.ConvAE(seed).fit(Xref)
    xr = m._n(Xref)
    with torch.no_grad():
        er = ((m.m(xr) - xr) ** 2).cpu().numpy()
    mu_c, sd_c = er.mean((0, 2)), er.mean(2).std(0) + 1e-9
    x = m._n(Xte).requires_grad_(True)
    err = (m.m(x) - x) ** 2
    err.sum().backward()
    gxi = (x.grad * x).abs().detach().cpu().numpy()
    e = err.detach().cpu().numpy()
    return (e.mean(2) - mu_c) / sd_c, e.mean(1), gxi.sum(2), gxi.sum(1)


def main():
    df, seqs = od.load(SRC, FILT)
    t0 = time.time()
    iseqs, imeta = build_injections(df)
    print("injections", len(iseqs), f"{time.time()-t0:.0f}s", flush=True)
    rows = []
    for subj in ["F", "M"]:
        D = df[df.subject == subj]
        cor = D[D.kind == "walk"]
        for v in cor.vid.unique():
            ref = cor[cor.vid != v]
            R = np.concatenate([seqs[i][:, CI] for i in ref.index])
            mu, sd = R.mean(0), R.std(0) + 1e-9
            Z = lambda s: np.ascontiguousarray((s[:, CI] - mu) / sd)
            for dirn in ["approach", "depart"]:
                rf = ref[ref.direction == dirn]
                em = imeta[(imeta.fold == v) & (imeta.direction == dirn)]
                if len(rf) < 3 or len(em) == 0:
                    continue
                RA = [Z(seqs[i]) for i in rf.index]
                w = np.ones(len(CI))
                vids = np.asarray(rf.vid, dtype=object)
                same = vids[:, None] == vids[None, :]
                # ---- reference null (dependent path attribution, independent channel DTW, euclidean residual)
                Drr = od.dist_matrix(RA, RA, w); Drr[same] = np.inf
                nn = np.argmin(Drr, 1)
                null_att = np.array([od.dtw_attr(RA[a], RA[b], w) for a, b in enumerate(nn)])
                nmu, nsd = null_att.mean(0), null_att.std(0) + 1e-9
                nmed = np.median(null_att, 0)
                nmad = 1.4826 * np.median(np.abs(null_att - nmed), 0) + 1e-9
                nfc = np.concatenate([ccdtw.dtw_frame_cost(RA[a], RA[b], w) for a, b in enumerate(nn)])
                fmu, fsd = nfc.mean(0), nfc.std(0) + 1e-9
                Rres = [od._resample(a) for a in RA]
                Dre = np.array([[np.sqrt(((p - q) ** 2).sum(1)).mean() for q in Rres] for p in Rres]); Dre[same] = np.inf
                nne = np.argmin(Dre, 1)
                null_eu = np.array([((Rres[a] - Rres[b]) ** 2).mean(0) for a, b in enumerate(nne)])
                emu, esd = null_eu.mean(0), null_eu.std(0) + 1e-9
                null_ch = []
                for k in range(len(CI)):
                    Rk = [np.ascontiguousarray(a[:, k:k + 1]) for a in RA]
                    Dk = od.dist_matrix(Rk, Rk, np.ones(1)); Dk[same] = np.inf
                    null_ch.append(Dk.min(1))
                null_ch = np.array(null_ch).T
                # ---- AE attributions
                Xref = np.stack([od._resample(a).T for a in RA]).astype(np.float32)
                TA = [Z(iseqs[i]) for i in em.index]
                Xte = np.stack([od._resample(a).T for a in TA]).astype(np.float32)
                ae_ch, ae_t, gx_ch, gx_t = ae_attributions(Xref, Xte)
                Dt = od.dist_matrix(TA, RA, w)
                nn_t = np.argmin(Dt, 1)
                for j, (ii, r) in enumerate(em.iterrows()):
                    a = TA[j]
                    rec = dict(subject=subj, fold=v, direction=dirn, ptype=r.ptype, region=r.region, centre=r.centre)
                    raw = od.dtw_attr(a, RA[nn_t[j]], w)
                    att = (raw - nmu) / nsd
                    rec["DTW path (proposed)"] = region_of(att)
                    rec["DTW path, robust z"] = region_of((raw - nmed) / nmad)
                    rec["DTW path, log-ratio"] = region_of(np.log((raw + 1e-6) / (nmed + 1e-6)))
                    rec["DTW path, raw cost"] = region_of(raw)
                    ch = np.array([min(od.dist_matrix([np.ascontiguousarray(a[:, k:k + 1])],
                                                      [np.ascontiguousarray(b[:, k:k + 1]) for b in RA], np.ones(1))[0])
                                   for k in range(len(CI))])
                    ch_z = (np.log(ch) - np.median(np.log(null_ch), 0)) / (1.4826 * np.median(np.abs(np.log(null_ch) - np.median(np.log(null_ch), 0)), 0) + 1e-6)
                    rec["independent channel DTW"] = region_of(ch_z)
                    ar = od._resample(a)
                    k_e = int(np.argmin([np.sqrt(((ar - q) ** 2).sum(1)).mean() for q in Rres]))
                    eu = (((ar - Rres[k_e]) ** 2).mean(0) - emu) / esd
                    rec["Euclidean residual"] = region_of(eu)
                    rec["AE reconstruction error"] = region_of(ae_ch[j])
                    rec["AE gradient x input"] = region_of(gx_ch[j])
                    if not np.isnan(r.centre):
                        L = len(a)
                        fc = ccdtw.dtw_frame_cost(a, RA[nn_t[j]], w)
                        fz = (fc - fmu) / fsd
                        prof = {"DTW path (proposed)": fz.max(1),
                                "DTW path, raw frame cost": fc.sum(1),
                                "DTW path, per-profile z (initial)": ((fc - fc.mean(0)) / (fc.std(0) + 1e-9)).sum(1),
                                "Euclidean residual": ((ar - Rres[k_e]) ** 2).sum(1),
                                "AE reconstruction error": ae_t[j], "AE gradient x input": gx_t[j]}
                        for name, p in prof.items():
                            pk = (np.argmax(np.convolve(p, np.ones(3) / 3, "same")) + 0.5) / len(p)
                            dist = min(abs(pk - r.centre), 1 - abs(pk - r.centre))
                            rec[f"T:{name}"] = dist <= 0.15
                    rows.append(rec)
            print(subj, v, flush=True)
    R = pd.DataFrame(rows)
    methods = ["DTW path (proposed)", "DTW path, robust z", "DTW path, log-ratio", "DTW path, raw cost",
               "independent channel DTW", "Euclidean residual", "AE reconstruction error", "AE gradient x input"]
    for m in methods:
        R[m + " ok"] = R[m] == R.region
    R.to_csv(os.path.join(OUT, f"xai_{SRC}_{FILT}.csv"), index=False)
    summ = []
    for subj in ["F", "M"]:
        S = R[R.subject == subj]
        for scope, Q in [("full-cycle", S[S.centre.isna()]), ("phase-limited", S[~S.centre.isna()])]:
            for m in methods:
                acc = Q[m + " ok"].mean()
                if m != methods[0]:
                    a, b = Q[methods[0] + " ok"].values, Q[m + " ok"].values
                    tab = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
                    p = mcnemar(tab, exact=False, correction=True).pvalue
                else:
                    p = np.nan
                summ.append(dict(subject=subj, task="spatial " + scope, method=m, acc=acc, n=len(Q), p_vs_proposed=p))
            if scope == "phase-limited":
                for m in ["DTW path (proposed)", "DTW path, raw frame cost", "DTW path, per-profile z (initial)",
                          "Euclidean residual", "AE reconstruction error", "AE gradient x input"]:
                    col = f"T:{m}"
                    acc = Q[col].astype(bool).mean()
                    if m != "DTW path (proposed)":
                        a, b = Q["T:DTW path (proposed)"].astype(bool).values, Q[col].astype(bool).values
                        tab = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
                        p = mcnemar(tab, exact=False, correction=True).pvalue
                    else:
                        p = np.nan
                    summ.append(dict(subject=subj, task="temporal (pointing game, +/-15%)", method=m, acc=acc, n=len(Q),
                                     p_vs_proposed=p))
        for kind in INJ:
            Q = S[S.centre.isna() & (S.ptype == kind)]
            summ.append(dict(subject=subj, task=f"spatial per type: {kind}", method="DTW path (proposed)",
                             acc=Q[methods[0] + " ok"].mean(), n=len(Q), p_vs_proposed=np.nan))
            summ.append(dict(subject=subj, task=f"spatial per type: {kind}", method="AE reconstruction error",
                             acc=Q["AE reconstruction error ok"].mean(), n=len(Q), p_vs_proposed=np.nan))
    Sm = pd.DataFrame(summ)
    Sm.to_csv(os.path.join(OUT, f"xai_summary_{SRC}_{FILT}.csv"), index=False)
    pd.set_option("display.width", 220)
    print(Sm.round(3).to_string())


if __name__ == "__main__":
    main()
