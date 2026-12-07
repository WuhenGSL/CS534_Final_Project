"""V1c P1-H: frame hold-out and fusion with held-out frames as ZERO-INFORMATION chain nodes (agreed with the user).

Hold-out: per test2 drive, frames sorted by frame number are cut into contiguous blocks of HOLD_BLOCK (100; smoke 10);
every 5th block (blocks 4, 9, 14, ...) is held out of every adaptation stream.
Fusion: fuse_trajectory.py is used UNCHANGED. Held-out frames stay nodes of their chain (so odometry links the adapted
frames on both sides of a gap), but their unary carries no information: z = 0 (crop centre) and sigma_lon = sigma_lat =
SIG_HOLD = 1e4 m (information 1e-8 / m^2, i.e. zero to numerical precision; a finite value instead of infinity keeps
fuse_trajectory.py byte-identical). This is the exact marginalisation of the held-out nodes = compounding the relative
poses across the gap with the summed odometry covariance (checked numerically, v1c_checks.py holdout).
Teacher predictions of held-out frames are never read (overwritten before the unaries). k calibration: the same bisection
as fuse_trajectory.calibrate_k, but the LOO ratio is taken over the ADAPTED frames only. Every labelling field of a
held-out frame is NaN in the returned arrays (curricula / EM never see them); the fused positions of held-out nodes are
returned separately and used ONLY for the GT diagnostic (odometry interpolation bound), never for training or selection.
"""
from __future__ import annotations

import math
import os
from multiprocessing import Pool

import numpy as np

import fuse_trajectory as FT

SIG_HOLD = 1e4
HOLD_EVERY = 5


def hold_block():
    from v_common import SMOKE
    return int(os.environ.get("HOLD_BLOCK", 10 if SMOKE else 100))


def holdout_mask(keys, drives, block=None, every=HOLD_EVERY):
    block = hold_block() if block is None else block
    fnum = np.array([int(str(k)[-14:-4]) for k in keys], np.int64)
    hold = np.zeros(len(keys), bool); per = {}
    for d in sorted(set(drives.tolist())):
        ii = np.flatnonzero(drives == d)
        ii = ii[np.argsort(fnum[ii], kind="stable")]
        b = np.arange(len(ii)) // block
        h = (b % every) == every - 1
        hold[ii[h]] = True
        per[d] = {"n": int(len(ii)), "held_out": int(h.sum()), "blocks": int(b.max() + 1) if len(ii) else 0}
    return hold, per


def unaries_h(T, s, k, hold):
    """FT.unaries on every frame with the held-out teacher rows replaced (never read), then zero information."""
    pa, pb, pc = (np.where(hold[:, None], 0.0, np.nan_to_num(T[x], nan=0.0)) for x in ("pa", "pb", "pc"))
    ss = np.where(hold, 1.0, s)
    z, sl, sa, spread = FT.unaries(pa, pb, pc, ss, k)
    z = z.copy(); sl = sl.copy(); sa = sa.copy(); spread = spread.copy()
    z[hold] = 0.0; sl[hold] = SIG_HOLD; sa[hold] = SIG_HOLD; spread[hold] = np.nan
    return z, sl, sa, spread


def calibrate_k_h(T, s, prior, odo, chain_idx, adapt_idx, hold, lo=0.05, hi=10.0, n_iter=12):
    """fuse_trajectory.calibrate_k with the LOO ratio over the adapted frames (chains over adapted + held-out nodes)."""
    def ratio(k):
        z, sl, sa, _ = unaries_h(T, s, k, hold)
        F = FT.fuse(z, sl, sa, prior, odo, chain_idx)
        return FT.loo_ratio(F, sl, adapt_idx)
    trace = []
    r_lo, r_hi = ratio(lo), ratio(hi); trace += [(lo, r_lo), (hi, r_hi)]
    if r_lo <= FT.TARGET_RATIO:
        return lo, r_lo, "floor_dominated (sigma floors already cover the LOO residuals)", trace
    if r_hi >= FT.TARGET_RATIO:
        return hi, r_hi, "upper_bound (residuals larger than any k*s allows)", trace
    a, b = math.log(lo), math.log(hi)
    for _ in range(n_iter):
        m = 0.5 * (a + b); r = ratio(math.exp(m)); trace.append((math.exp(m), r))
        if r > FT.TARGET_RATIO:
            a = m
        else:
            b = m
    k = math.exp(0.5 * (a + b))
    return k, ratio(k), "ok", trace


_G = {}
LABEL_FIELDS = ("x", "P", "x_crop", "var_crop", "r", "r_loo", "var_loo_crop", "w", "zw", "x_loo")


def _job(args):
    d, chain_ii, k_fixed = args
    T, prior, odo, s, hold = _G["T"], _G["prior"], _G["odo"], _G["s"], _G["hold"]
    ad = chain_ii[~hold[chain_ii]]
    if k_fixed is None:
        k, r, st, tr = calibrate_k_h(T, s, prior, odo, chain_ii, ad, hold)
        cal = {"k": k, "ratio": r, "status": st, "n": int(len(ad)), "n_hold_nodes": int(hold[chain_ii].sum()), "mode": "per_drive", "trace": tr}
    else:
        k = k_fixed; cal = None
    z, sl, sa, spread = unaries_h(T, s, k, hold)
    F = FT.fuse(z, sl, sa, prior, odo, chain_ii)
    if cal is None:
        cal = {"k": k, "ratio": FT.loo_ratio(F, sl, ad), "status": "pooled_small_drives", "n": int(len(ad)),
               "n_hold_nodes": int(hold[chain_ii].sum()), "mode": "pooled"}
    F["chain_to_anchor"] = FT.chain_len_to_anchor(odo, np.where(hold, 0.0, np.nan_to_num(F["w"][:, 0], nan=0.0)), chain_ii)
    part = {k_: F[k_][chain_ii] for k_ in LABEL_FIELDS + ("chain_to_anchor",)}
    part.update(z=z[chain_ii], sig_lon=sl[chain_ii], sig_lat=sa[chain_ii], spread=spread[chain_ii], k=np.full(len(chain_ii), k))
    info_hold = float(np.max(1.0 / sl[chain_ii][hold[chain_ii]] ** 2)) if hold[chain_ii].any() else 0.0
    return d, chain_ii, part, cal, {"iters": F["iters"], "converged": F["converged"], "max_info_hold_per_m2": info_hold}


def fuse_set_h(T, prior, odo, drives, chain_idx, hold, use_s, procs, min_frames=100):
    """Like stage_b.fuse_set over chain_idx (all frames of the protocol), held-out frames as zero-information nodes.
    Returns (F with held-out rows NaN, calib, solver, x_hold (N,2) world positions of held-out nodes, diagnostic only)."""
    N = len(drives)
    out = {"x": np.full((N, 2), np.nan), "P": np.full((N, 2, 2), np.nan), "x_crop": np.full((N, 2), np.nan),
           "var_crop": np.full((N, 2), np.nan), "r": np.full((N, 2), np.nan), "r_loo": np.full((N, 2), np.nan),
           "var_loo_crop": np.full((N, 2), np.nan), "w": np.full((N, 2), np.nan), "z": np.full((N, 2), np.nan),
           "sig_lon": np.full(N, np.nan), "sig_lat": np.full(N, np.nan), "spread": np.full((N, 2), np.nan),
           "k": np.full(N, np.nan), "chain_to_anchor": np.full(N, np.inf), "zw": np.full((N, 2), np.nan),
           "x_loo": np.full((N, 2), np.nan)}
    s = T["s_student"] if use_s else T["s_dense"]
    ad_all = chain_idx[~hold[chain_idx]]
    if not np.all(np.isfinite(s[ad_all])):
        from v_common import fail
        fail("fusion_scale", "longitudinal scale not finite on the adapted frames")
    ds = sorted(set(drives[chain_idx].tolist()))
    small = [d for d in ds if (~hold[chain_idx] & (drives[chain_idx] == d)).sum() < min_frames]
    calib, solver = {}, {}
    _G.update(T=T, prior=prior, odo=odo, s=s, hold=hold)
    k_small = None
    if small:
        sm = chain_idx[np.isin(drives[chain_idx], small)]
        k_small, r, st, tr = calibrate_k_h(T, s, prior, odo, sm, sm[~hold[sm]], hold)
        calib["_pooled_small"] = {"k": k_small, "ratio": r, "status": st, "drives": small, "n": int((~hold[sm]).sum())}
    jobs = sorted([(d, chain_idx[drives[chain_idx] == d], k_small if d in small else None) for d in ds], key=lambda j: -len(j[1]))
    if procs > 1 and len(jobs) > 1:
        with Pool(min(procs, len(jobs))) as pool:
            results = pool.map(_job, jobs)
    else:
        results = [_job(j) for j in jobs]
    x_hold = np.full((N, 2), np.nan)
    for d, ii, part, cal, sv in results:
        for k_, v in part.items():
            out[k_][ii] = v
        hh = ii[hold[ii]]
        x_hold[hh] = part["x"][hold[ii]]
        calib[d] = cal; solver[d] = sv
    for k_, v in out.items():                       # isolation: no labelling field of a held-out frame survives
        if v.dtype.kind == "f":
            v[hold] = np.inf if k_ == "chain_to_anchor" else np.nan
    out["s_used"] = "student_sigma" if use_s else "dense_std_u"
    return out, calib, solver, x_hold


# ---------------------------------------------------------------- explicit compounding (check of the marginalisation)
def compounded_smoother(z_crop, sig_lon, sig_lat, prior, odo, chain_idx, hold):
    """Chains over the ADAPTED frames only: the relative pose between consecutive adapted frames = sum of the odometry
    deltas across the skipped frames, process noise = sum of the per-step variances (0.3 + 0.01 |d|)^2 (independent
    isotropic steps). Kalman + RTS (no robust weights). Returns world means (N,2) on adapted frames."""
    C, ex, ey = prior["C"], prior["ex"], prior["ey"]
    N = len(z_crop); zw = C + z_crop[:, :1] * ex + z_crop[:, 1:2] * ey
    seg, nxt, delta = odo["seg"], odo["next"], odo["delta"]
    sel = np.zeros(N, bool); sel[chain_idx] = True
    xs_out = np.full((N, 2), np.nan)
    for s_ in sorted(set(seg[chain_idx].tolist())):
        members = np.flatnonzero((seg == s_) & sel)
        order = FT._order(members, np.where(np.isin(nxt, members), nxt, -1))
        # split into maximal runs linked by next (FT._order concatenates chains)
        runs, cur = [], [order[0]] if len(order) else []
        for a_, b_ in zip(order[:-1], order[1:]):
            if nxt[a_] == b_:
                cur.append(b_)
            else:
                runs.append(cur); cur = [b_]
        if cur:
            runs.append(cur)
        for run in runs:
            nodes = [i for i in run if not hold[i]]
            if not nodes:
                continue
            pos = {i: j for j, i in enumerate(run)}
            D, Q = [np.zeros(2)], [0.0]
            for a_, b_ in zip(nodes[:-1], nodes[1:]):
                d = np.zeros(2); q = 0.0
                for j in range(pos[a_], pos[b_]):
                    st = delta[run[j]]; d = d + st; q += (FT.ODO_A + FT.ODO_B * math.hypot(st[0], st[1])) ** 2
                D.append(d); Q.append(q)
            n = len(nodes)
            Rinv = [FT.inv2(FT._cov(ex[i], ey[i], sig_lon[i] ** 2, sig_lat[i] ** 2)) for i in nodes]
            xp = np.zeros((n, 2)); Pp = np.zeros((n, 2, 2)); xf = np.zeros((n, 2)); Pf = np.zeros((n, 2, 2))
            for j, i in enumerate(nodes):
                if j == 0:
                    xp[j] = zw[i]; Pp[j] = np.eye(2) * FT.DIFFUSE
                else:
                    xp[j] = xf[j - 1] + D[j]; Pp[j] = Pf[j - 1] + np.eye(2) * Q[j]
                Ip = FT.inv2(Pp[j]); Pf[j] = FT.inv2(Ip + Rinv[j]); xf[j] = Pf[j] @ (Ip @ xp[j] + Rinv[j] @ zw[i])
            xs = xf.copy()
            for j in range(n - 2, -1, -1):
                G = Pf[j] @ FT.inv2(Pp[j + 1]); xs[j] = xf[j] + G @ (xs[j + 1] - xp[j + 1])
            xs_out[nodes] = xs
    return xs_out


def round_trip(odo, chain_idx, hold):
    """Compound the odometry forward across every held-out gap and back: max |residual| (m)."""
    seg, nxt, delta = odo["seg"], odo["next"], odo["delta"]
    worst = 0.0; n_gaps = 0
    sel = np.zeros(len(seg), bool); sel[chain_idx] = True
    for i in chain_idx:
        if hold[i] or nxt[i] < 0 or not sel[nxt[i]] or not hold[nxt[i]]:
            continue
        fw = np.zeros(2); path = []; j = i
        while nxt[j] >= 0 and sel[nxt[j]] and hold[nxt[j]]:
            fw = fw + delta[j]; path.append(j); j = nxt[j]
        if nxt[j] < 0 or not sel[nxt[j]]:
            continue                                   # gap at the chain end: nothing on the other side
        fw = fw + delta[j]; path.append(j)
        bw = fw.copy()
        for p in reversed(path):
            bw = bw - delta[p]
        worst = max(worst, float(np.abs(bw).max())); n_gaps += 1
    return worst, n_gaps
