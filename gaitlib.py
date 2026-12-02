"""Core library: loading, resampling, filtering, walking-segment detection,
step-event detection and stride-level kinematic indicators from MediaPipe Pose.

Coordinate conventions
----------------------
img   : (T,33,5) pixel x, y (y down), z, visibility, presence
world : (T,33,4) metres, hip-centred, camera-aligned axes (x right, y down, z away)
A body-centred frame is built per stride from the world landmarks:
    up  = mean leg axis (mid-ankle -> mid-hip) of the walking segment
    ml  = subject-left direction (right hip -> left hip), stride-averaged, orthogonal to up
    fwd = ml x up  (direction the subject faces)
"""
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from scipy.ndimage import uniform_filter1d, median_filter

# project folder that holds data/ and results/ (default: the folder of this file)
BASE = os.environ.get("RUNWAY_BASE", os.path.dirname(os.path.abspath(__file__)))
FS = 25.0  # common sampling rate (Hz); 30-fps clips are resampled to 25 Hz

NOSE, L_EAR, R_EAR, L_EYE, R_EYE = 0, 7, 8, 2, 5
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32
SWAP = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21,
        24, 23, 26, 25, 28, 27, 30, 29, 32, 31]


# ----------------------------------------------------------------------------- loading
def load_pose(vid, src="pose_mp"):
    d = np.load(os.path.join(BASE, "data", src, f"{vid}.npz"))
    return {k: d[k] for k in d.files}


def _interp_nans(x, max_gap):
    """Linear interpolation over NaN runs shorter than max_gap samples (per column)."""
    x = x.copy()
    T = x.shape[0]
    flat = x.reshape(T, -1)
    idx = np.arange(T)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        bad = np.isnan(col)
        if bad.all() or not bad.any():
            continue
        filled = np.interp(idx, idx[~bad], col[~bad])
        # only fill short gaps
        run_start = None
        for i in range(T + 1):
            b = bad[i] if i < T else False
            if b and run_start is None:
                run_start = i
            elif not b and run_start is not None:
                if i - run_start <= max_gap and run_start > 0 and i < T:
                    col[run_start:i] = filled[run_start:i]
                run_start = None
        flat[:, c] = col
    return flat.reshape(x.shape)


def resample(arr, t, fs=FS):
    """Linear resampling of (T,...) array sampled at times t onto a uniform grid."""
    tn = np.arange(0, t[-1] + 1e-9, 1.0 / fs)
    flat = arr.reshape(len(t), -1)
    out = np.empty((len(tn), flat.shape[1]), np.float64)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        ok = ~np.isnan(col)
        if ok.sum() < 2:
            out[:, c] = np.nan
            continue
        out[:, c] = np.interp(tn, t[ok], col[ok])
        # re-insert NaNs where the source was missing for long
        miss = np.interp(tn, t, (~ok).astype(float)) > 0.5
        out[miss, c] = np.nan
    return out.reshape((len(tn),) + arr.shape[1:]), tn


def lowpass(x, fc=6.0, fs=FS, order=4):
    """Zero-phase Butterworth low-pass along axis 0 (NaN-safe after interpolation)."""
    b, a = butter(order, fc / (fs / 2.0))
    flat = x.reshape(x.shape[0], -1).copy()
    for c in range(flat.shape[1]):
        col = flat[:, c]
        ok = ~np.isnan(col)
        if ok.sum() > 3 * max(len(a), len(b)):
            idx = np.arange(len(col))
            filled = np.interp(idx, idx[ok], col[ok])
            y = filtfilt(b, a, filled)
            y[~ok] = np.nan
            flat[:, c] = y
    return flat.reshape(x.shape)


LEG_L = [L_HIP, L_KNE, L_ANK, L_HEEL, L_TOE]
LEG_R = [R_HIP, R_KNE, R_ANK, R_HEEL, R_TOE]


def fix_leg_swaps(img, world, margin=0.7):
    """Undo frame-wise left/right leg label swaps using temporal continuity.

    A frame is swapped when exchanging the L/R lower-limb labels reduces the summed
    displacement from the previous (already corrected) frame by more than `margin`."""
    img, world = img.copy(), world.copy()
    n_sw = 0
    ll, rr = [LEG_L[1], LEG_L[2], LEG_L[3], LEG_L[4]], [LEG_R[1], LEG_R[2], LEG_R[3], LEG_R[4]]
    for t in range(1, img.shape[0]):
        prev, cur = img[t - 1, :, :2], img[t, :, :2]
        if np.isnan(prev[ll + rr]).any() or np.isnan(cur[ll + rr]).any():
            continue
        keep = np.linalg.norm(cur[ll] - prev[ll], axis=1).sum() + np.linalg.norm(cur[rr] - prev[rr], axis=1).sum()
        swap = np.linalg.norm(cur[rr] - prev[ll], axis=1).sum() + np.linalg.norm(cur[ll] - prev[rr], axis=1).sum()
        if swap < margin * keep:
            img[t, ll + rr] = img[t, rr + ll]
            world[t, ll + rr] = world[t, rr + ll]
            n_sw += 1
    return img, world, n_sw


def prepare(vid, src="pose_mp", fc=6.0, filt="butter", fix_swaps=True):
    """Load -> resample to 25 Hz -> fill short gaps -> leg-swap fix -> filter."""
    d = load_pose(vid, src)
    t = d["t"]
    img = d["img"][..., :4].astype(np.float64)
    world = d["world"][..., :3].astype(np.float64)
    vis = d["img"][..., 3].astype(np.float64)
    img, tn = resample(img, t)
    world, _ = resample(world, t)
    vis, _ = resample(vis, t)
    img = _interp_nans(img, int(0.5 * FS))
    world = _interp_nans(world, int(0.5 * FS))
    n_sw = 0
    if fix_swaps:
        img, world, n_sw = fix_leg_swaps(img, world)
    out = dict(t=tn, img_raw=img.copy(), world_raw=world.copy(), vis=vis, size=d["size"], n_swaps=n_sw)
    if filt == "butter":
        out["img"] = lowpass(img, fc)
        out["world"] = lowpass(world, fc)
    elif filt is None or filt == "none":
        out["img"], out["world"] = img, world
    else:
        out["img"], out["world"] = filt(img), filt(world)
    return out


# ----------------------------------------------------------------------------- segmentation
def body_height_px(img):
    midsh = (img[:, L_SH, :2] + img[:, R_SH, :2]) / 2
    midank = (img[:, L_ANK, :2] + img[:, R_ANK, :2]) / 2
    return np.linalg.norm(midsh - midank, axis=1)


def walking_segments(P, win=1.2, thr=0.022, min_len=2.0, trim=0.4, view=0):
    """Detect steady walking segments from the alternating motion of the ankles.

    e(t) = moving std of the normalised inter-ankle vector (ankL-ankR)/H.
    Segments are split at turns: facing flips (frontal view) or reversals of the
    travel direction in the image (oblique / lateral views).
    Returns list of (start, end) frame indices (end exclusive).
    """
    img = P["img"]
    H = median_filter(body_height_px(img), size=int(FS))
    d = (img[:, L_ANK, :2] - img[:, R_ANK, :2]) / H[:, None]
    w = int(win * FS)
    m = uniform_filter1d(np.nan_to_num(d), w, axis=0)
    m2 = uniform_filter1d(np.nan_to_num(d) ** 2, w, axis=0)
    e = np.sqrt(np.clip((m2 - m ** 2).sum(1), 0, None))
    walk = e > thr
    walk = median_filter(walk.astype(int), size=int(0.6 * FS)).astype(bool)
    if view == 0:
        # facing sign in the image: +1 = facing camera (left shoulder on image right)
        facing = np.sign(median_filter(img[:, L_SH, 0] - img[:, R_SH, 0], size=int(0.6 * FS)))
    else:
        # travel direction: smoothed horizontal velocity of the mid-hip (body heights / s)
        mx = (img[:, L_HIP, 0] + img[:, R_HIP, 0]) / 2
        vx = np.gradient(uniform_filter1d(np.nan_to_num(mx), int(FS))) * FS / H
        facing = np.sign(median_filter(vx, size=int(1.0 * FS)))
        facing[np.abs(vx) < 0.05] = 0
    segs = []
    T = len(walk)
    i = 0
    while i < T:
        if walk[i]:
            j = i
            while j < T and walk[j]:
                j += 1
            segs.append((i, j))
            i = j
        else:
            i += 1
    # split at facing flips (turns inside a detected segment)
    out = []
    for a, b in segs:
        f = facing[a:b]
        cuts = [a] + [a + k + 1 for k in range(len(f) - 1) if f[k] != f[k + 1]] + [b]
        for s, e_ in zip(cuts[:-1], cuts[1:]):
            if view != 0 and np.all(facing[s:e_] == 0):
                continue  # standing / turning without net travel
            s2, e2 = s + int(trim * FS), e_ - int(trim * FS)
            if (e2 - s2) / FS >= min_len:
                out.append((s2, e2))
    return out, e, facing


def step_signal(P, seg):
    """Antero-posterior inter-ankle signal (left ahead > 0) for one segment, image based.

    The AP axis is the first principal axis of the normalised inter-ankle vector; its
    sign is fixed so that it points where the feet point (heel -> toe)."""
    a, b = seg
    img = P["img"][a:b]
    H = median_filter(body_height_px(img), size=int(FS))
    d = (img[:, L_ANK, :2] - img[:, R_ANK, :2]) / H[:, None]
    # remove slow drifts (stopping, posture changes) so PCA locks onto the step oscillation
    bh, ah = butter(2, 0.4 / (FS / 2.0), btype="high")
    dn = np.nan_to_num(d - np.nanmean(d, 0))
    dc = filtfilt(bh, ah, dn, axis=0) if len(dn) > 15 else dn
    _, _, vt = np.linalg.svd(dc, full_matrices=False)
    u = vt[0]
    foot = ((img[:, L_TOE, :2] - img[:, L_HEEL, :2]) + (img[:, R_TOE, :2] - img[:, R_HEEL, :2])) / 2
    if np.nanmean(foot @ u) < 0:
        u = -u
    return dc @ u, u


def step_events(sig, fs=FS, min_step=0.3):
    """Left heel strikes = peaks of AP signal, right heel strikes = troughs."""
    s = sig - np.nanmean(sig)
    prom = 0.35 * np.nanstd(s)
    lp, _ = find_peaks(s, distance=int(2 * min_step * fs), prominence=prom)
    rp, _ = find_peaks(-s, distance=int(2 * min_step * fs), prominence=prom)
    return lp, rp


# ----------------------------------------------------------------------------- geometry
def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, np.nan, n)


def _ang(y, x):
    return np.degrees(np.arctan2(y, x))


def joint_angle(a, b, c):
    """Angle at b (degrees) for (T,3) arrays."""
    u, v = _unit(a - b), _unit(c - b)
    return np.degrees(np.arccos(np.clip((u * v).sum(-1), -1, 1)))


def body_frame(W, up_hint):
    """Stride-level body frame from world landmarks W (n,33,3)."""
    up = _unit(up_hint)
    ml = (W[:, L_HIP] - W[:, R_HIP]).mean(0)
    ml = _unit(ml - (ml @ up) * up)
    fwd = np.cross(ml, up)
    # sanity: the nose must be in front of the ears
    head_fwd = ((W[:, NOSE] - (W[:, L_EAR] + W[:, R_EAR]) / 2) @ fwd).mean()
    return up, ml, fwd, head_fwd


# ----------------------------------------------------------------------------- indicators
INDICATORS = {
    # name: (group, description)
    "fpa": ("foot", "foot progression angle, mean L/R, toe-out positive (deg)"),
    "fpa_img": ("foot", "2D image foot angle, mean L/R, toe-out positive (deg)"),
    "step_width": ("foot", "ML heel distance at heel strike / leg length"),
    "step_len": ("stride", "AP heel distance at heel strike / leg length"),
    "cadence": ("stride", "steps per minute"),
    "stride_time_cv": ("stride", "step-time asymmetry |L-R|/mean"),
    "knee_flex_stance": ("stride", "knee flexion at heel strike (deg)"),
    "knee_flex_max": ("stride", "peak knee flexion during stride (deg)"),
    "hip_flex_range": ("stride", "sagittal thigh excursion (deg)"),
    "sh_obliq": ("shoulder", "shoulder obliquity, |mean| (deg)"),
    "sh_obliq_rng": ("shoulder", "shoulder obliquity range (deg)"),
    "sh_obliq_img": ("shoulder", "2D shoulder tilt |mean| (deg)"),
    "pel_obliq": ("pelvis", "pelvic obliquity |mean| (deg)"),
    "pel_obliq_rng": ("pelvis", "pelvic obliquity range (deg)"),
    "trunk_lat": ("trunk", "trunk lateral lean |mean| (deg)"),
    "trunk_lat_rng": ("trunk", "trunk lateral lean range (deg)"),
    "trunk_fwd": ("trunk", "trunk forward lean relative to leg axis (deg)"),
    "head_fwd": ("head", "head-neck forward angle (deg)"),
    "head_tilt": ("head", "head roll relative to shoulder line |mean| (deg)"),
    "head_tilt_img": ("head", "2D head roll relative to shoulder line |mean| (deg)"),
    "neck_len": ("shoulder", "vertical ear-shoulder distance / trunk length (shrug)"),
    "neck_len_img": ("shoulder", "2D vertical ear-shoulder distance / shoulder width"),
    "sh_width": ("shoulder", "shoulder width / hip width (3D)"),
    "pel_rot_rng": ("pelvis", "transverse pelvic rotation range (deg)"),
    "sh_rot_rng": ("shoulder", "transverse shoulder rotation range (deg)"),
    "arm_swing": ("arm", "wrist AP excursion / arm length, mean L/R"),
    "lat_sway": ("pelvis", "ML excursion of mid-hip over mid-ankle / leg length"),
}


def stride_features(P, seg, up_hint, lhs, rhs):
    """Compute indicators for each stride (left HS -> next left HS) in a segment."""
    a, b = seg
    W = P["world"][a:b]
    I = P["img"][a:b]
    rows = []
    leg = np.nanmedian(np.linalg.norm(W[:, L_HIP] - W[:, L_ANK], axis=1) +
                       np.linalg.norm(W[:, R_HIP] - W[:, R_ANK], axis=1)) / 2
    trunk_len = np.nanmedian(np.linalg.norm((W[:, L_SH] + W[:, R_SH]) / 2 - (W[:, L_HIP] + W[:, R_HIP]) / 2, axis=1))
    arm = np.nanmedian(np.linalg.norm(W[:, L_SH] - W[:, L_WR], axis=1))
    for k in range(len(lhs) - 1):
        s, e = lhs[k], lhs[k + 1]
        dur = (e - s) / FS
        if dur < 0.6 or dur > 2.0:
            continue
        rin = [r for r in rhs if s < r < e]
        if len(rin) != 1:
            continue
        r = rin[0]
        w = W[s:e + 1]
        im = I[s:e + 1]
        up, ml, fwd, hf = body_frame(w, up_hint)
        f = {}
        # ---- feet
        fl = w[:, L_TOE] - w[:, L_HEEL]
        fr = w[:, R_TOE] - w[:, R_HEEL]
        st_l = slice(0, max(2, int(0.55 * (e - s))))          # left stance ~ first 55-60%
        st_r = slice(r - s, min(e - s + 1, r - s + int(0.55 * (e - s))))
        fpa_l = _ang(fl[st_l] @ ml, fl[st_l] @ fwd)
        fpa_r = _ang(-(fr[st_r] @ ml), fr[st_r] @ fwd)
        f["fpa"] = np.nanmedian(np.r_[fpa_l, fpa_r])
        # 2D image foot angle relative to the AP image axis
        heel2d = (im[:, L_HEEL, :2] + im[:, R_HEEL, :2]) / 2
        f["fpa_img"] = np.nan  # filled by caller (needs segment AP axis)
        hl, hr = w[0, L_HEEL] - w[0, R_HEEL], w[r - s, R_HEEL] - w[r - s, L_HEEL]
        f["step_width"] = ((hl @ ml) + (-(hr @ ml))) / 2 / leg
        f["step_len"] = ((hl @ fwd) + (hr @ fwd)) / 2 / leg
        f["cadence"] = 120.0 / dur
        t1, t2 = (r - s) / FS, (e - r) / FS
        f["stride_time_cv"] = abs(t1 - t2) / ((t1 + t2) / 2)
        kl = 180 - joint_angle(w[:, L_HIP], w[:, L_KNE], w[:, L_ANK])
        kr = 180 - joint_angle(w[:, R_HIP], w[:, R_KNE], w[:, R_ANK])
        f["knee_flex_stance"] = (kl[0] + kr[r - s]) / 2
        f["knee_flex_max"] = (np.nanmax(kl) + np.nanmax(kr)) / 2
        thl = w[:, L_KNE] - w[:, L_HIP]
        thr_ = w[:, R_KNE] - w[:, R_HIP]
        al = _ang(thl @ fwd, -(thl @ up))
        ar = _ang(thr_ @ fwd, -(thr_ @ up))
        f["hip_flex_range"] = ((np.nanmax(al) - np.nanmin(al)) + (np.nanmax(ar) - np.nanmin(ar))) / 2
        # ---- shoulders / pelvis / trunk (frontal plane)
        shv = w[:, L_SH] - w[:, R_SH]
        pv = w[:, L_HIP] - w[:, R_HIP]
        sho = _ang(shv @ up, shv @ ml)
        pel = _ang(pv @ up, pv @ ml)
        f["sh_obliq_signed"] = np.nanmean(sho)
        f["sh_obliq"] = abs(np.nanmean(sho))
        f["sh_obliq_rng"] = np.nanpercentile(sho, 95) - np.nanpercentile(sho, 5)
        f["pel_obliq_signed"] = np.nanmean(pel)
        f["pel_obliq"] = abs(np.nanmean(pel))
        f["pel_obliq_rng"] = np.nanpercentile(pel, 95) - np.nanpercentile(pel, 5)
        midsh = (w[:, L_SH] + w[:, R_SH]) / 2
        midhip = (w[:, L_HIP] + w[:, R_HIP]) / 2
        midank = (w[:, L_ANK] + w[:, R_ANK]) / 2
        tr = midsh - midhip
        lat = _ang(tr @ ml, tr @ up)
        f["trunk_lat_signed"] = np.nanmean(lat)
        f["trunk_lat"] = abs(np.nanmean(lat))
        f["trunk_lat_rng"] = np.nanpercentile(lat, 95) - np.nanpercentile(lat, 5)
        legax = midhip - midank
        f["trunk_fwd"] = np.nanmean(_ang(tr @ fwd, tr @ up)) - np.nanmean(_ang(legax @ fwd, legax @ up))
        midear = (w[:, L_EAR] + w[:, R_EAR]) / 2
        nk = midear - midsh
        f["head_fwd"] = np.nanmean(_ang(nk @ fwd, nk @ up)) - np.nanmean(_ang(tr @ fwd, tr @ up))
        ev = w[:, L_EAR] - w[:, R_EAR]
        ht = _ang(ev @ up, ev @ ml) - sho
        f["head_tilt_signed"] = np.nanmean(ht)
        f["head_tilt"] = abs(np.nanmean(ht))
        f["neck_len"] = np.nanmean(nk @ up) / trunk_len
        f["sh_width"] = np.nanmedian(np.linalg.norm(shv, axis=1) / np.linalg.norm(pv, axis=1))
        # transverse rotations relative to the stride-mean frame
        prot = _ang(pv @ fwd, pv @ ml)
        srot = _ang(shv @ fwd, shv @ ml)
        f["pel_rot_rng"] = np.nanpercentile(prot, 95) - np.nanpercentile(prot, 5)
        f["sh_rot_rng"] = np.nanpercentile(srot, 95) - np.nanpercentile(srot, 5)
        wl = (w[:, L_WR] - w[:, L_SH]) @ fwd
        wr = (w[:, R_WR] - w[:, R_SH]) @ fwd
        f["arm_swing"] = ((np.nanmax(wl) - np.nanmin(wl)) + (np.nanmax(wr) - np.nanmin(wr))) / 2 / arm
        sway = (midhip - midank) @ ml
        f["lat_sway"] = (np.nanmax(sway) - np.nanmin(sway)) / leg
        # ---- 2D image (frontal-plane) indicators, image y down
        shi = im[:, L_SH, :2] - im[:, R_SH, :2]
        sgn = np.sign(np.nanmedian(shi[:, 0]))  # +1 facing camera
        tilt_sh = _ang(-shi[:, 1], np.abs(shi[:, 0]))  # >0: left shoulder higher (facing camera)
        f["sh_obliq_img"] = abs(np.nanmean(tilt_sh))
        eai = im[:, L_EAR, :2] - im[:, R_EAR, :2]
        tilt_ear = _ang(-eai[:, 1], np.abs(eai[:, 0]))
        f["head_tilt_img"] = abs(np.nanmean(tilt_ear - tilt_sh))
        midsh_i = (im[:, L_SH, :2] + im[:, R_SH, :2]) / 2
        midear_i = (im[:, L_EAR, :2] + im[:, R_EAR, :2]) / 2
        f["neck_len_img"] = np.nanmean((midsh_i[:, 1] - midear_i[:, 1]) / np.linalg.norm(shi, axis=1))
        f["head_fwd_sanity"] = hf
        f["_s"], f["_e"], f["_r"] = a + s, a + e, a + r
        rows.append(f)
    return rows


FRONTAL = {
    # name: (group, description) -- 2D frontal-plane indicators for the runway-end camera
    "f_fpa": ("foot", "stance-phase 2D foot angle, mean L/R, toe-out + (deg)"),
    "f_fpa_asym": ("foot", "stance-phase foot angle L-R difference (deg)"),
    "f_knee_frontal": ("foot", "frontal knee projection (valgus +), mean L/R, /hip width"),
    "f_step_width": ("foot", "heel ML distance at heel strike / hip width"),
    "f_cross": ("foot", "min ML heel distance during stride / hip width"),
    "f_stride_len": ("stride", "looming stride length |d(1/H)| x 1e3 (per-camera units)"),
    "f_cadence": ("stride", "steps per minute"),
    "f_stance_ratio": ("stride", "stance fraction of stride (heel speed)"),
    "f_step_asym": ("stride", "|left-right step time| / stride time"),
    "f_sh_tilt": ("shoulder", "2D shoulder tilt, left-high + (deg)"),
    "f_sh_tilt_rng": ("shoulder", "2D shoulder tilt range P95-P5 (deg)"),
    "f_sh_elev": ("shoulder", "ear-shoulder vertical distance / shoulder width"),
    "f_sh_width": ("shoulder", "shoulder width / hip width (2D)"),
    "f_pel_tilt": ("pelvis", "2D pelvic tilt, left-high + (deg)"),
    "f_pel_tilt_rng": ("pelvis", "2D pelvic tilt range (deg)"),
    "f_hip_sway": ("pelvis", "ML range of mid-hip over mid-ankle / hip width"),
    "f_trunk_lat": ("trunk", "2D trunk lateral lean, toward left + (deg)"),
    "f_trunk_lat_rng": ("trunk", "2D trunk lateral lean range (deg)"),
    "f_trunk_ratio": ("trunk", "projected trunk length / projected leg length"),
    "f_head_tilt": ("head", "ear line relative to shoulder line, left-up + (deg)"),
    "f_head_shift": ("head", "ML offset mid-ear vs mid-shoulder / shoulder width"),
    "f_head_drop": ("head", "nose below mid-ear / shoulder width (approach only)"),
    "f_elbow": ("arm", "elbow flexion 2D, mean L/R (deg)"),
    "f_arm_abd": ("arm", "wrist ML distance from hip / hip width, mean L/R"),
}


def frontal_features(P, seg, u, lhs, rhs, facing_sign):
    """2D frontal-plane indicators per stride (left HS -> next left HS).

    facing_sign: +1 subject faces the camera (approach), -1 back view (depart).
    Image x is mirrored for the back view so that '+x' is always the subject's left."""
    a, b = seg
    I = P["img"][a:b, :, :2].copy()
    H = median_filter(body_height_px(I), size=int(FS))
    m = 1.0 if facing_sign > 0 else -1.0  # facing camera: subject-left = image +x
    X = I.copy()
    X[..., 0] = m * X[..., 0]               # subject-left positive
    Y = -X[..., 1]                          # up positive
    n = np.array([-u[1], u[0]])
    rows = []
    hv = {}
    for side, hidx in (("L", L_HEEL), ("R", R_HEEL)):
        sp = np.linalg.norm(np.gradient(I[:, hidx], axis=0), axis=1) * FS / H
        hv[side] = sp
    for k in range(len(lhs) - 1):
        s, e = lhs[k], lhs[k + 1]
        dur = (e - s) / FS
        rin = [r for r in rhs if s < r < e]
        if dur < 0.6 or dur > 2.0 or len(rin) != 1:
            continue
        r = rin[0]
        sl = slice(s, e + 1)
        f = {}
        hipw = np.nanmedian(np.abs(X[sl, L_HIP, 0] - X[sl, R_HIP, 0]))
        shw = np.nanmedian(np.abs(X[sl, L_SH, 0] - X[sl, R_SH, 0]))
        # ---- stance masks from heel speed (static camera: stance foot ~ stationary)
        stance = {}
        for side in ("L", "R"):
            sp = hv[side][sl]
            thr = np.nanpercentile(sp, 35)
            stance[side] = sp <= max(thr, 1e-6)
        f["f_stance_ratio"] = (stance["L"].mean() + stance["R"].mean()) / 2
        # ---- foot angle in the image w.r.t. AP axis u (toe-out +)
        side_sgn = np.sign(np.nanmedian((I[sl, L_HIP] - I[sl, R_HIP]) @ n))
        fl = I[sl, L_TOE] - I[sl, L_HEEL]
        fr = I[sl, R_TOE] - I[sl, R_HEEL]
        al = _ang(side_sgn * (fl @ n), np.abs(fl @ u) + 1e-6)
        ar = _ang(-side_sgn * (fr @ n), np.abs(fr @ u) + 1e-6)
        al_s, ar_s = np.nanmedian(al[stance["L"]]), np.nanmedian(ar[stance["R"]])
        f["f_fpa"] = (al_s + ar_s) / 2
        f["f_fpa_asym"] = al_s - ar_s
        # frontal knee projection: knee ML offset from hip-ankle line (valgus = toward midline)
        def knee_off(hip, kne, ank, sgn):
            t_ = 0.5
            mid = X[sl, hip, 0] * (1 - t_) + X[sl, ank, 0] * t_
            return sgn * (mid - X[sl, kne, 0]) / hipw  # >0: knee medial (valgus)
        kv = (np.nanmedian(knee_off(L_HIP, L_KNE, L_ANK, 1.0)[stance["L"]]) +
              np.nanmedian(knee_off(R_HIP, R_KNE, R_ANK, -1.0)[stance["R"]])) / 2
        f["f_knee_frontal"] = kv
        # ---- step width / crossing (subject-left positive)
        dx = X[sl, L_HEEL, 0] - X[sl, R_HEEL, 0]
        f["f_step_width"] = (dx[0] + dx[r - s]) / 2 / hipw
        f["f_cross"] = np.nanmin(dx) / hipw
        # ---- stride length (looming) and temporal parameters
        f["f_stride_len"] = abs(1.0 / H[e] - 1.0 / H[s]) * 1e3
        f["f_cadence"] = 120.0 / dur
        f["f_step_asym"] = abs((r - s) - (e - r)) / (e - s)
        # ---- shoulders / pelvis / trunk / head (2D, subject-left positive)
        def tilt(li, ri):
            v = np.stack([X[sl, li, 0] - X[sl, ri, 0], Y[sl, li] - Y[sl, ri]], 1)
            return _ang(v[:, 1], v[:, 0])
        sht, pet = tilt(L_SH, R_SH), tilt(L_HIP, R_HIP)
        f["f_sh_tilt"] = np.nanmean(sht)
        f["f_sh_tilt_rng"] = np.nanpercentile(sht, 95) - np.nanpercentile(sht, 5)
        f["f_pel_tilt"] = np.nanmean(pet)
        f["f_pel_tilt_rng"] = np.nanpercentile(pet, 95) - np.nanpercentile(pet, 5)
        msx, msy = (X[sl, L_SH, 0] + X[sl, R_SH, 0]) / 2, (Y[sl, L_SH] + Y[sl, R_SH]) / 2
        mhx, mhy = (X[sl, L_HIP, 0] + X[sl, R_HIP, 0]) / 2, (Y[sl, L_HIP] + Y[sl, R_HIP]) / 2
        max_, may = (X[sl, L_ANK, 0] + X[sl, R_ANK, 0]) / 2, (Y[sl, L_ANK] + Y[sl, R_ANK]) / 2
        mex, mey = (X[sl, L_EAR, 0] + X[sl, R_EAR, 0]) / 2, (Y[sl, L_EAR] + Y[sl, R_EAR]) / 2
        lat = _ang(msx - mhx, msy - mhy)
        f["f_trunk_lat"] = np.nanmean(lat)
        f["f_trunk_lat_rng"] = np.nanpercentile(lat, 95) - np.nanpercentile(lat, 5)
        f["f_trunk_ratio"] = np.nanmedian((msy - mhy) / (mhy - may))
        f["f_sh_elev"] = np.nanmedian((mey - msy) / shw)
        f["f_sh_width"] = shw / hipw
        sway = mhx - max_
        f["f_hip_sway"] = (np.nanmax(sway) - np.nanmin(sway)) / hipw
        eart = tilt(L_EAR, R_EAR)
        f["f_head_tilt"] = np.nanmean(eart - sht)
        f["f_head_shift"] = np.nanmedian((mex - msx) / shw)
        f["f_head_drop"] = np.nanmedian((mey - Y[sl, NOSE]) / shw) if facing_sign > 0 else np.nan
        el = 180 - joint_angle(np.c_[X[sl, L_SH], np.zeros(e - s + 1)], np.c_[X[sl, L_EL], np.zeros(e - s + 1)],
                               np.c_[X[sl, L_WR], np.zeros(e - s + 1)])
        er = 180 - joint_angle(np.c_[X[sl, R_SH], np.zeros(e - s + 1)], np.c_[X[sl, R_EL], np.zeros(e - s + 1)],
                               np.c_[X[sl, R_WR], np.zeros(e - s + 1)])
        f["f_elbow"] = (np.nanmedian(el) + np.nanmedian(er)) / 2
        f["f_arm_abd"] = (np.nanmedian(X[sl, L_WR, 0] - X[sl, L_HIP, 0]) +
                          np.nanmedian(X[sl, R_HIP, 0] - X[sl, R_WR, 0])) / 2 / hipw
        f["_s"], f["_e"] = a + s, a + e
        rows.append(f)
    return rows


def image_foot_angle(P, seg, u, lhs, rhs, fpa_rows):
    """2D foot angle (deg) w.r.t. the image AP axis u, toe-out positive, per stride."""
    a, b = seg
    I = P["img"][a:b]
    n = np.array([-u[1], u[0]])  # image normal to the AP axis
    # which image side is subject-left? sign of left-minus-right hip along n
    side = np.sign(np.nanmedian((I[:, L_HIP, :2] - I[:, R_HIP, :2]) @ n))
    out = []
    for k in range(len(lhs) - 1):
        s, e = lhs[k], lhs[k + 1]
        fl = I[s:e + 1, L_TOE, :2] - I[s:e + 1, L_HEEL, :2]
        fr = I[s:e + 1, R_TOE, :2] - I[s:e + 1, R_HEEL, :2]
        al = _ang(side * (fl @ n), fl @ u)
        ar = _ang(-side * (fr @ n), fr @ u)
        out.append(np.nanmedian(np.r_[al, ar]))
    return out


def video_strides(vid, meta, src="pose_mp", filt="butter", return_debug=False):
    """Full pipeline for one video -> list of stride dicts."""
    P = prepare(vid, src=src, filt=filt)
    view = int(meta.get("view", 0))
    segs, energy, facing = walking_segments(P, view=view, min_len=2.0 if view == 0 else 1.6,
                                            trim=0.4 if view == 0 else 0.2)
    rows, dbg = [], []
    for si, seg in enumerate(segs):
        a, b = seg
        sig, u = step_signal(P, seg)
        lhs, rhs = step_events(sig)
        W = P["world"][a:b]
        up_hint = np.nanmean((W[:, L_HIP] + W[:, R_HIP]) / 2 - (W[:, L_ANK] + W[:, R_ANK]) / 2, axis=0)
        rs = stride_features(P, seg, up_hint, lhs, rhs)
        fi = image_foot_angle(P, seg, u, lhs, rhs, rs)
        # align image foot angles with retained strides
        kept = {}
        for k in range(len(lhs) - 1):
            kept[(a + lhs[k], a + lhs[k + 1])] = fi[k]
        if view == 0:
            dirn = "approach" if np.nanmedian(facing[a:b]) > 0 else "depart"
        else:
            dirn = "rightward" if np.nanmedian(facing[a:b]) > 0 else "leftward"
        fsign = np.sign(np.nanmedian(P["img"][a:b, L_SH, 0] - P["img"][a:b, R_SH, 0]))
        fr_rows = {(x["_s"], x["_e"]): x for x in frontal_features(P, seg, u, lhs, rhs, fsign)}
        for j, r in enumerate(rs):
            r["fpa_img"] = kept.get((r["_s"], r["_e"]), np.nan)
            fx = fr_rows.get((r["_s"], r["_e"]), {})
            r.update({k: v for k, v in fx.items() if not k.startswith("_")})
            r.update(vid=vid, seg=si, direction=dirn, stride=j)
            r.update({k: meta[k] for k in ("subject", "kind", "label", "style", "view", "camera")})
        rows += rs
        dbg.append(dict(seg=seg, sig=sig, lhs=lhs, rhs=rhs, u=u))
    if return_debug:
        return rows, dict(P=P, segs=segs, energy=energy, facing=facing, dbg=dbg)
    return rows
