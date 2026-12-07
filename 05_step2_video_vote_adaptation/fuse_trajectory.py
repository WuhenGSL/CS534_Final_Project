"""Stage B / EM: offline multi-teacher fusion along each drive (pose graph on a chain), LOO calibration, gate.

Inputs per frame (no ground truth anywhere on this path):
  teacher predictions in the fixed crop's frame (metres): (a) student / best.pth (IRS 3 seeds: position, hypothesis
  spread, student sigma_lon), (b) D1 dense head A1 (position, along-u std), (c) O2 (position);
  prior (crop centre C and crop axes ex, ey in world); odometry (OXTS relative displacement to the next chain frame).
Unary (crop axes = heading as known to the system): z = per-axis median of the three teachers;
  sigma_lat = max(1.0 m, cross-teacher lateral spread);
  sigma_lon = max(3.0 m, k * s, cross-teacher longitudinal spread), s = student sigma_lon if it passed the Spearman
  rule, else the dense head's along-u std.  Spread = population std of the three teacher positions per axis.
Odometry factor: x_{i+1} - x_i = delta_i, isotropic sigma = 0.3 m + 1 % of |delta_i|.
Solver: the graph is a chain per segment -> Kalman filter + RTS smoother = exact posterior means and marginal
  covariances of the linear-Gaussian problem; Geman-McClure (c = 3 m, applied per crop axis to the residual z - x)
  by IRLS around it (weights w = (c^2 / (c^2 + r^2))^2, start w = 1, stop when max |dx| < 1e-3 m or 50 iterations).
LOO prediction of frame i: forward filter prediction (frames < i) fused with the backward filter prediction
  (frames > i), with the final IRLS weights of the other frames; residual r_loo = z_i - x_loo_i (crop axes),
  normalised by sqrt(sigma_i^2 + var(x_loo_i)) along the axis.
k calibration: per drive (pooled over the target set if a drive has < 100 frames), k such that
  median |r_loo_lon| / sqrt(sigma_lon^2 + var_loo_lon) = 0.67, by bisection on log k in [0.05, 10] (re-fusing at each k);
  sigma_lon capped at 25 m (safety bound).
"""
from __future__ import annotations

import math

import numpy as np

C_GM = 3.0
SIG_LAT_MIN, SIG_LON_MIN = 1.0, 3.0
SIG_LON_MAX = 25.0            # safety cap (k * s can otherwise reach absurd values on garbage unaries)
ODO_A, ODO_B = 0.3, 0.01
TARGET_RATIO = 0.67
DIFFUSE = 1e8


# ---------------------------------------------------------------- unaries
def unaries(P_a, P_b, P_c, s, k):
    """P_*: (N,2) crop metres; s: (N,) per-frame longitudinal scale. Returns z (N,2), sig_lon, sig_lat, spread."""
    T = np.stack([P_a, P_b, P_c], 0)
    z = np.median(T, 0)
    spread = T.std(0)
    sig_lon = np.minimum(np.maximum.reduce([np.full(len(z), SIG_LON_MIN), k * np.asarray(s, np.float64), spread[:, 0]]), SIG_LON_MAX)
    sig_lat = np.maximum(SIG_LAT_MIN, spread[:, 1])
    return z, sig_lon, sig_lat, spread


def _cov(ex, ey, a, b):
    return a * np.outer(ex, ex) + b * np.outer(ey, ey)


# ---------------------------------------------------------------- chain solver
def inv2(A):
    a, b, c, d = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
    det = a * d - b * c
    return np.array([[d, -b], [-c, a]]) / det


def _filter(order, zw, Rinv, delta_prev):
    """Information-form KF along `order`. delta_prev[j] = displacement from order[j-1] to order[j] (j >= 1).
    Returns predicted (before update) and filtered means/covs per position j."""
    n = len(order)
    xp = np.zeros((n, 2)); Pp = np.zeros((n, 2, 2)); xf = np.zeros((n, 2)); Pf = np.zeros((n, 2, 2))
    I2 = np.eye(2)
    for j in range(n):
        i = order[j]
        if j == 0:
            xp[j] = zw[i]; Pp[j] = I2 * DIFFUSE
        else:
            d = delta_prev[j]; q = (ODO_A + ODO_B * math.hypot(d[0], d[1])) ** 2
            xp[j] = xf[j - 1] + d; Pp[j] = Pf[j - 1] + I2 * q
        Ip = inv2(Pp[j]); Pf[j] = inv2(Ip + Rinv[i]); xf[j] = Pf[j] @ (Ip @ xp[j] + Rinv[i] @ zw[i])
    return xp, Pp, xf, Pf


def solve_chain(order, zw, Rinv, delta_next, loo=True):
    """order: frame indices along the chain; delta_next[i]: displacement from i to the next frame of the chain.
    Returns smoothed means/covs (indexed like order) and, if loo, leave-one-out means/covs."""
    n = len(order)
    dprev = np.zeros((n, 2))
    if n > 1:
        dprev[1:] = delta_next[order[:-1]]
    xp, Pp, xf, Pf = _filter(order, zw, Rinv, dprev)
    xs = xf.copy(); Ps = Pf.copy()
    for j in range(n - 2, -1, -1):
        G = Pf[j] @ inv2(Pp[j + 1])
        xs[j] = xf[j] + G @ (xs[j + 1] - xp[j + 1])
        Ps[j] = Pf[j] + G @ (Ps[j + 1] - Pp[j + 1]) @ G.T
    if not loo:
        return xs, Ps, None, None
    rorder = order[::-1]
    bprev = np.zeros((n, 2))
    if n > 1:
        bprev[1:] = -delta_next[rorder[1:]]           # from rorder[j-1] (the later frame) back to rorder[j]
    bp, Bp, _, _ = _filter(rorder, zw, Rinv, bprev)
    bp, Bp = bp[::-1], Bp[::-1]
    xl = np.zeros((n, 2)); Pl = np.zeros((n, 2, 2))
    for j in range(n):
        if n == 1:
            xl[j] = zw[order[j]]; Pl[j] = np.eye(2) * DIFFUSE; continue
        Ia = inv2(Pp[j]) if j > 0 else np.zeros((2, 2))
        Ib = inv2(Bp[j]) if j < n - 1 else np.zeros((2, 2))
        Pl[j] = inv2(Ia + Ib); xl[j] = Pl[j] @ (Ia @ xp[j] + Ib @ bp[j])
    return xs, Ps, xl, Pl


def fuse(z_crop, sig_lon, sig_lat, prior, odo, idx=None, c=C_GM, max_iter=50, tol=1e-3):
    """Fuse frames idx (default all) chain-wise. Returns dict of per-frame arrays (length N; NaN outside idx)."""
    C, ex, ey = prior["C"], prior["ex"], prior["ey"]
    N = len(z_crop); idx = np.arange(N) if idx is None else np.asarray(idx)
    zw = C + z_crop[:, :1] * ex + z_crop[:, 1:2] * ey
    out = {k: np.full((N, 2), np.nan) for k in ("x", "x_loo", "r", "r_loo", "w")}
    out.update({k: np.full((N, 2, 2), np.nan) for k in ("P", "P_loo")})
    out["iters"] = {}; out["converged"] = {}
    seg = odo["seg"]; nxt = odo["next"]; delta = odo["delta"]
    sel = np.zeros(N, bool); sel[idx] = True
    w = np.ones((N, 2))
    for s in sorted(set(seg[idx].tolist())):
        members = np.flatnonzero((seg == s) & sel)
        # chain order: follow `next` from the member without a predecessor inside the selection
        has_pred = np.zeros(N, bool)
        for i in members:
            if nxt[i] >= 0 and sel[nxt[i]] and seg[nxt[i]] == s:
                has_pred[nxt[i]] = True
        starts = [i for i in members if not has_pred[i]]
        chains = []
        for st in starts:
            ch = [st]
            while nxt[ch[-1]] >= 0 and sel[nxt[ch[-1]]] and seg[nxt[ch[-1]]] == s:
                ch.append(nxt[ch[-1]])
            chains.append(np.array(ch))
        for order in chains:
            xs_prev = None; it = 0; conv = False
            for it in range(1, max_iter + 1):
                Rinv = np.zeros((N, 2, 2))
                for i in order:
                    R = _cov(ex[i], ey[i], sig_lon[i] ** 2 / max(w[i, 0], 1e-6), sig_lat[i] ** 2 / max(w[i, 1], 1e-6))
                    Rinv[i] = inv2(R)
                xs, Ps, _, _ = solve_chain(order, zw, Rinv, delta, loo=False)
                res = zw[order] - xs
                r_lon = (res * ex[order]).sum(1); r_lat = (res * ey[order]).sum(1)
                w[order, 0] = (c ** 2 / (c ** 2 + r_lon ** 2)) ** 2
                w[order, 1] = (c ** 2 / (c ** 2 + r_lat ** 2)) ** 2
                if xs_prev is not None and np.abs(xs - xs_prev).max() < tol:
                    conv = True; break
                xs_prev = xs
            for i in order:                               # final weights -> final solution + LOO
                Rinv[i] = inv2(_cov(ex[i], ey[i], sig_lon[i] ** 2 / max(w[i, 0], 1e-6), sig_lat[i] ** 2 / max(w[i, 1], 1e-6)))
            xs, Ps, xl, Pl = solve_chain(order, zw, Rinv, delta, loo=True)
            out["x"][order] = xs; out["P"][order] = Ps; out["x_loo"][order] = xl; out["P_loo"][order] = Pl
            out["w"][order] = w[order]
            key = f"{s}:{int(order[0])}"; out["iters"][key] = it; out["converged"][key] = conv
    # residuals in crop axes
    for nm, xx in (("r", "x"), ("r_loo", "x_loo")):
        d = zw - out[xx]
        out[nm] = np.stack([(d * ex).sum(1), (d * ey).sum(1)], 1)
    out["zw"] = zw
    out["var_crop"] = np.stack([np.einsum("ni,nij,nj->n", ex, out["P"], ex), np.einsum("ni,nij,nj->n", ey, out["P"], ey)], 1)
    out["var_loo_crop"] = np.stack([np.einsum("ni,nij,nj->n", ex, out["P_loo"], ex), np.einsum("ni,nij,nj->n", ey, out["P_loo"], ey)], 1)
    out["x_crop"] = np.stack([((out["x"] - C) * ex).sum(1), ((out["x"] - C) * ey).sum(1)], 1)
    return out


def chain_len_to_anchor(odo, w_lon, idx, thr=0.5):
    """Frames along the chain to the nearest frame with GM weight >= thr (inf if none in the segment)."""
    N = len(w_lon); out = np.full(N, np.inf)
    seg = odo["seg"]
    for s in sorted(set(seg[idx].tolist())):
        m = np.array([i for i in idx if seg[i] == s])
        # chain order = order of `next` links; reconstruct by following next from heads
        order = _order(m, odo["next"])
        good = np.flatnonzero(w_lon[order] >= thr)
        if len(good) == 0:
            continue
        pos = np.arange(len(order))
        d = np.abs(pos[:, None] - good[None, :]).min(1)
        out[order] = d
    return out


def _order(members, nxt):
    ms = set(members.tolist()); has_pred = {int(nxt[i]) for i in members if nxt[i] in ms}
    order = []
    for st in [i for i in members if int(i) not in has_pred]:
        i = int(st)
        while True:
            order.append(i)
            j = int(nxt[i])
            if j < 0 or j not in ms:
                break
            i = j
    return np.array(order, np.int64)


# ---------------------------------------------------------------- calibration
def loo_ratio(F, sig_lon, idx):
    v = sig_lon[idx] ** 2 + F["var_loo_crop"][idx, 0]
    return float(np.median(np.abs(F["r_loo"][idx, 0]) / np.sqrt(v)))


def calibrate_k(P_a, P_b, P_c, s, prior, odo, idx, lo=0.05, hi=10.0, n_iter=12):
    """Bisection on log k: ratio(k) is non-increasing in k (larger sigma_lon). Returns k, ratio, status, trace."""
    def ratio(k):
        z, sl, sa, _ = unaries(P_a, P_b, P_c, s, k)
        F = fuse(z, sl, sa, prior, odo, idx)
        return loo_ratio(F, sl, idx)
    trace = []
    r_lo, r_hi = ratio(lo), ratio(hi); trace += [(lo, r_lo), (hi, r_hi)]
    if r_lo <= TARGET_RATIO:
        return lo, r_lo, "floor_dominated (sigma floors already cover the LOO residuals)", trace
    if r_hi >= TARGET_RATIO:
        return hi, r_hi, "upper_bound (residuals larger than any k*s allows)", trace
    a, b = math.log(lo), math.log(hi)
    for _ in range(n_iter):
        m = 0.5 * (a + b); r = ratio(math.exp(m)); trace.append((math.exp(m), r))
        if r > TARGET_RATIO:
            a = m
        else:
            b = m
    k = math.exp(0.5 * (a + b))
    return k, ratio(k), "ok", trace


def run_target(T, prior, odo, drives, idx_all, use_student_sigma, min_frames=100):
    """Full stage-B fusion for a target set. T: dict with pa, pb, pc (N,2), s_student, s_dense (N,).
    Returns per-frame fusion dict (merged over drives) and calibration records."""
    s = T["s_student"] if use_student_sigma else T["s_dense"]
    N = len(T["pa"]); calib = {}
    small = [d for d in sorted(set(drives[idx_all].tolist())) if (drives[idx_all] == d).sum() < min_frames]
    pooled = None
    if small:
        sm = idx_all[np.isin(drives[idx_all], small)]
        k, r, st, tr = calibrate_k(T["pa"], T["pb"], T["pc"], s, prior, odo, sm)
        pooled = {"k": k, "ratio": r, "status": st, "drives": small, "n": int(len(sm))}
    kf = np.full(N, np.nan)
    for d in sorted(set(drives[idx_all].tolist())):
        ii = idx_all[drives[idx_all] == d]
        if d in small:
            calib[d] = {**pooled, "n": int(len(ii)), "mode": "pooled_small_drives"}; kf[ii] = pooled["k"]
        else:
            k, r, st, tr = calibrate_k(T["pa"], T["pb"], T["pc"], s, prior, odo, ii)
            calib[d] = {"k": k, "ratio": r, "status": st, "n": int(len(ii)), "mode": "per_drive", "trace": tr}; kf[ii] = k
    z, sl, sa, spread = unaries(T["pa"], T["pb"], T["pc"], s, np.nan_to_num(kf, nan=1.0))
    F = fuse(z, sl, sa, prior, odo, idx_all)
    F.update(z=z, sig_lon=sl, sig_lat=sa, spread=spread, k=kf, s_used="student_sigma" if use_student_sigma else "dense_std_u")
    F["chain_to_anchor"] = chain_len_to_anchor(odo, np.nan_to_num(F["w"][:, 0], nan=0.0), idx_all)
    return F, calib


# ---------------------------------------------------------------- diagnostics (GT; never used for training)
def gate_table(F, gt_cam, h, prior, P_single, idx, drives):
    from v_frames import lonlat_true
    err_f = F["x"] - gt_cam
    zs = prior["C"] + P_single[:, :1] * prior["ex"] + P_single[:, 1:2] * prior["ey"]
    lon_f, lat_f = (np.abs(x) for x in lonlat_true(err_f, h))
    lon_s, lat_s = (np.abs(x) for x in lonlat_true(zs - gt_cam, h))
    lon_z, lat_z = (np.abs(x) for x in lonlat_true(F["zw"] - gt_cam, h))
    r = np.abs(F["r"][:, 0])
    ii = np.asarray(idx); easy = ii[np.argsort(r[ii], kind="stable")[: max(1, len(ii) // 2)]]
    tab = {"n": int(len(ii)), "fused_lon_mae": float(lon_f[ii].mean()), "fused_lat_mae": float(lat_f[ii].mean()),
           "fused_2d_mean": float(np.linalg.norm(err_f[ii], axis=1).mean()),
           "single_lon_mae": float(lon_s[ii].mean()), "single_lat_mae": float(lat_s[ii].mean()),
           "teacher_median_lon_mae": float(lon_z[ii].mean()), "teacher_median_lat_mae": float(lat_z[ii].mean()),
           "fused_lon_mae_easiest50": float(lon_f[easy].mean()),
           "ratio_fused_vs_single_lon": float(lon_f[ii].mean() / max(lon_s[ii].mean(), 1e-9))}
    tab["gate_easiest50_le_3m"] = tab["fused_lon_mae_easiest50"] <= 3.0
    tab["gate_overall_le_0p6_single"] = tab["ratio_fused_vs_single_lon"] <= 0.6
    tab["pass"] = bool(tab["gate_easiest50_le_3m"] and tab["gate_overall_le_0p6_single"])
    per = {}
    for d in sorted(set(drives[ii].tolist())):
        j = ii[drives[ii] == d]
        per[d] = {"n": int(len(j)), "single_lon": float(lon_s[j].mean()), "teacher_median_lon": float(lon_z[j].mean()),
                  "fused_lon": float(lon_f[j].mean()), "fused_lat": float(lat_f[j].mean()), "single_lat": float(lat_s[j].mean())}
    tab["per_drive"] = per
    bad = ii[lon_f[ii] > 5.0]
    cause = {"long_chain_to_high_weight(>50 frames)": int((F["chain_to_anchor"][bad] > 50).sum()),
             "teachers_agree_but_wrong(spread_lon<2m, unary err>5m)": int(((F["spread"][bad, 0] < 2) & (lon_z[bad] > 5)).sum()),
             "short_segment(<20 frames)": int(sum((F["seg_len"][i] < 20) for i in bad)) if "seg_len" in F else None,
             "n_fused_lon_err_gt_5m": int(len(bad))}
    tab["failures"] = cause
    tab["calibration_sigma_lon_fused"] = {
        "spearman_sigma_vs_err": _spearman(np.sqrt(F["var_crop"][ii, 0]), lon_f[ii]),
        "coverage_1sigma": float((lon_f[ii] <= np.sqrt(F["var_crop"][ii, 0])).mean()),
        "coverage_2sigma": float((lon_f[ii] <= 2 * np.sqrt(F["var_crop"][ii, 0])).mean())}
    return tab, lon_f, lat_f


def _spearman(a, b):
    from v_common import spearman
    return spearman(a, b)


def seg_lengths(odo, idx):
    N = len(odo["seg"]); out = np.zeros(N, np.int64)
    for s in set(odo["seg"][idx].tolist()):
        m = [i for i in idx if odo["seg"][i] == s]; out[m] = len(m)
    return out


# ---------------------------------------------------------------- self-tests (synthetic; no data needed)
def synthetic_chain(n=60, seed=0, turn=True):
    rng = np.random.default_rng(seed)
    hd = np.cumsum(rng.normal(0, 0.05 if turn else 0, n)) + rng.uniform(-np.pi, np.pi)
    step = rng.uniform(0.5, 2.0, n)
    pos = np.cumsum(np.stack([np.cos(hd) * step, np.sin(hd) * step], 1), 0) + 5e5
    nxt = np.arange(1, n + 1); nxt[-1] = -1
    delta = np.zeros((n, 2)); delta[:-1] = pos[1:] - pos[:-1]
    from v_frames import synth_prior
    gsx, gsy, th = rng.uniform(-1, 1, (3, n))
    C, ex, ey = synth_prior(pos, hd, gsx, gsy, th)
    return pos, hd, {"C": C, "ex": ex, "ey": ey}, {"next": nxt, "delta": delta, "seg": np.zeros(n, np.int64), "step": np.linalg.norm(delta, axis=1)}


def dense_ls(order, zw, Rinv, delta):
    """Brute-force weighted least squares on the whole chain (reference for the RTS smoother)."""
    n = len(order); A = np.zeros((2 * n, 2 * n)); b = np.zeros(2 * n)
    for j, i in enumerate(order):
        A[2 * j:2 * j + 2, 2 * j:2 * j + 2] += Rinv[i]; b[2 * j:2 * j + 2] += Rinv[i] @ zw[i]
    for j in range(n - 1):
        d = delta[order[j]]; q = 1.0 / (ODO_A + ODO_B * np.linalg.norm(d)) ** 2
        for (u, v, sgn) in ((j, j, 1), (j + 1, j + 1, 1), (j, j + 1, -1), (j + 1, j, -1)):
            A[2 * u:2 * u + 2, 2 * v:2 * v + 2] += sgn * q * np.eye(2)
        b[2 * j:2 * j + 2] -= q * d; b[2 * j + 2:2 * j + 4] += q * d
    x = np.linalg.solve(A, b)
    return x.reshape(n, 2), np.linalg.inv(A)


def self_tests() -> dict:
    out = {}
    pos, hd, prior, odo = synthetic_chain()
    n = len(pos)
    zc = np.stack([((pos - prior["C"]) * prior["ex"]).sum(1), ((pos - prior["C"]) * prior["ey"]).sum(1)], 1)
    F = fuse(zc, np.full(n, 3.0), np.full(n, 1.0), prior, odo)
    out["noise_free_max_err_m"] = float(np.abs(F["x"] - pos).max())
    out["noise_free_max_residual_m"] = float(np.abs(F["r"]).max())
    rng = np.random.default_rng(1)
    zn = zc + rng.normal(0, [4.0, 1.0], (n, 2))
    sl, sa = np.full(n, 4.0), np.full(n, 1.0)
    order = np.arange(n)
    Rinv = np.stack([np.linalg.inv(_cov(prior["ex"][i], prior["ey"][i], sl[i] ** 2, sa[i] ** 2)) for i in range(n)])
    zw = prior["C"] + zn[:, :1] * prior["ex"] + zn[:, 1:2] * prior["ey"]
    xs, Ps, xl, Pl = solve_chain(order, zw, Rinv, odo["delta"])
    xd, Pd = dense_ls(order, zw, Rinv, odo["delta"])
    out["rts_vs_dense_ls_mean_m"] = float(np.abs(xs - xd).max())
    out["rts_vs_dense_ls_cov"] = float(max(np.abs(Ps[j] - Pd[2 * j:2 * j + 2, 2 * j:2 * j + 2]).max() for j in range(n)))
    worst = 0.0; worst_c = 0.0
    for i in (0, 7, 30, n - 1):
        R2 = Rinv.copy(); R2[i] = 0.0
        xd2, Pd2 = dense_ls(order, zw, R2, odo["delta"])
        worst = max(worst, float(np.abs(xl[i] - xd2[i]).max()))
        worst_c = max(worst_c, float(np.abs(Pl[i] - Pd2[2 * i:2 * i + 2, 2 * i:2 * i + 2]).max()))
    out["loo_vs_bruteforce_mean_m"] = worst; out["loo_vs_bruteforce_cov"] = worst_c
    # robust kernel: one gross outlier must be down-weighted
    zo = zc.copy(); zo[20, 0] += 25.0
    Fo = fuse(zo, np.full(n, 3.0), np.full(n, 1.0), prior, odo)
    out["outlier_weight"] = float(Fo["w"][20, 0]); out["outlier_fused_err_m"] = float(np.linalg.norm(Fo["x"][20] - pos[20]))
    out["pass"] = (out["noise_free_max_err_m"] < 1e-6 and out["noise_free_max_residual_m"] < 1e-6
                   and out["rts_vs_dense_ls_mean_m"] < 1e-6 and out["rts_vs_dense_ls_cov"] < 1e-6
                   and out["loo_vs_bruteforce_mean_m"] < 1e-5 and out["loo_vs_bruteforce_cov"] < 1e-5
                   and out["outlier_weight"] < 0.05 and out["outlier_fused_err_m"] < 1.0)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(self_tests(), indent=1))
