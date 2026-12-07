#!/usr/bin/env python3
"""V2-S0 Part B (CPU, GT-free): leave-self-out temporal votes of the stage-A student's own rollouts.

    V1_HIDE_GT=1 python v2s0_votes.py [--splits sval,test1,test2] [--odo all|ideal] [--out-tag votes]

Inputs:
- OUT/rollouts/rollouts_<split>.npz (v2s0_rollouts.py): K rollouts per frame (world positions, sigmas);
- the frame table, the prior and the odometry (OXTS relative motion). No ground truth: the script runs with
  V1_HIDE_GT=1, so any GT reader raises.

Per frame (8 rollouts):
- mode m_i = coordinate-wise median in the frame's heading axes (f, r);
- spread = 1.4826 MAD per axis;
- student sigma = median of the rollout sigmas (heading axes).

Chains. A drive is split where consecutive split frames are more than 5 raw frames or more than 10 m apart. This is
stricter than V1's 50 / 15 m, so the new chains are sub-chains of the stored odometry chains. The relative pose between
consecutive split frames is the stored OXTS displacement, already compounded across skipped raw frames.

Odometry variants:
- ideal OXTS;
- VO-grade: per step along 1 %, cross 0.5 %, heading 0.001 rad / m (fusion_noise.noisy_deltas = V1d code), seeds 0-4.

Windows (neighbours j != i of the same chain):
- travelled distance |s_j - s_i| <= D, D in {2, 5, 10, 20, 50, 100} m;
- frames |k_j - k_i| <= W, W in {2, 5, 10, 20, 50};
- whole chain (V-PG only).
Neighbours with |s_j - s_i| < 0.5 m are dropped (near-duplicate views). A frame with fewer than 3 votes has no label (NaN).
At most TCAP = 600 frames on each side are considered (truncation logged).

Aggregators. A vote of j for i is m_j + (o_i - o_j), with o the compounded odometry; it is expressed in i's heading axes.
- V-med: coordinate-wise median of the votes.
  - s = sqrt(spread^2 / N + mean compounded odometry variance), spread = 1.4826 MAD of the votes.
- V-GM: Geman-McClure IRLS mean (c = 3 m per axis, 20 iterations from V-med).
  - Vote weights 1 / (sigma_j^2 + sigma_odo(j->i)^2), per axis.
  - Compounded odometry variance = sum over steps of (0.3 m + 1 % step)^2 (V1 factor).
  - s as for V-med, around the V-GM label.
- V-PG: leave-one-out predictive of the V1 chain solver.
  - Unaries z = m with V1's sigma rules: sigma_lon = min(max(3, k sigma_student, spread_lon), 25), sigma_lat = max(1, spread_lat).
  - k per drive by the V1 LOO rule (median ratio 0.67; drives < 100 frames pooled).
  - Geman-McClure weights from the full-chain IRLS (fuse_trajectory.fuse).
  - Odometry sigma = 0.3 m + 1 % step.
  - Exact windowed Kalman forward / backward predictive at i from the window's other frames (vectorised over i).
  - The window equal to the whole chain without the near-duplicate rule reproduces fuse()'s x_loo (checked).
  - s = marginal lon std.
- Include-self controls: V-med and V-PG with frame i's own mode (V-PG: posterior with i's unary).
Consensus = fraction of the votes within 2 m (lon) of the label.

Outputs:
- OUT/votes/<tag>_<split>.npz: one array per config "agg|win|odo" with columns (lon, lat, s_lon, consensus, n_votes).
  lon / lat are label world coordinates projected on i's heading axes, so the label in world = lon f + lat r.
- per-frame arrays (mode, spread, sigma, chain, s, ...);
- OUT/votes/<tag>_<split>.json with config list, chains, k per drive, checks and timings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

from v_common import OUT, SMOKE, atomic_write_json, fail, log
from v_frames import fwd_right, load_frames, load_odo

SPLITS = ("sval", "test1", "test2")
D_WIN = (2, 5, 10, 20, 50, 100)
W_WIN = (2, 5, 10, 20, 50)
NEAR = 0.5
MIN_VOTES = 3
TCAP = 600
C_GM = 3.0
CONS_R = 2.0
VO = (0.01, 0.001)
VO_SEEDS = (0, 1, 2, 3, 4)
MAX_GAP_FR, MAX_STEP_M = 5, 10.0
ODO_A, ODO_B = 0.3, 0.01


# ---------------------------------------------------------------- chains and per-frame inputs
def new_chains(fr, odo):
    nxt0 = odo["next"]; d = odo["delta"]; frame = fr["frame"]
    ok = (nxt0 >= 0)
    gap = np.where(ok, frame[np.maximum(nxt0, 0)] - frame, 0)
    step = np.linalg.norm(d, axis=1)
    nxt = np.where(ok & (gap <= MAX_GAP_FR) & (gap > 0) & (step <= MAX_STEP_M), nxt0, -1)
    N = len(nxt); has_prev = np.zeros(N, bool); has_prev[nxt[nxt >= 0]] = True
    chains = []
    for st in np.flatnonzero(~has_prev):
        ch = [st]
        while nxt[ch[-1]] >= 0:
            ch.append(nxt[ch[-1]])
        chains.append(np.array(ch, np.int64))
    seg = np.full(N, -1, np.int64); pos = np.full(N, -1, np.int64)
    for c, ch in enumerate(chains):
        seg[ch] = c; pos[ch] = np.arange(len(ch))
    if (seg < 0).any():
        fail("v2s0_chains", "frames outside every chain")
    return chains, nxt, seg, pos


def per_frame(R, h):
    """Mode / spread / sigma in heading axes from the K rollouts."""
    f, r = fwd_right(h)
    W = R["world"]                                            # (K, N, 2)
    lon = (W * f[None]).sum(-1); lat = (W * r[None]).sum(-1)
    m_lon, m_lat = np.median(lon, 0), np.median(lat, 0)
    mad = lambda x, c: 1.4826 * np.median(np.abs(x - c[None]), 0)
    mode = m_lon[:, None] * f + m_lat[:, None] * r
    return {"mode": mode, "spread_lon": mad(lon, m_lon), "spread_lat": mad(lat, m_lat),
            "sig_lon": np.median(R["sig"][..., 0], 0), "sig_lat": np.median(R["sig"][..., 1], 0), "f": f, "r": r}


# ---------------------------------------------------------------- 2x2 helpers (vectorised)
def inv2v(A):
    a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
    det = a * d - b * c
    out = np.empty_like(A)
    out[..., 0, 0] = d / det; out[..., 0, 1] = -b / det; out[..., 1, 0] = -c / det; out[..., 1, 1] = a / det
    return out


def mv(A, x):
    return np.einsum("...ij,...j->...i", A, x)


def windowed_pg(z, Rinv, dnext, s, a, b, near=True):
    """Exact LOO predictive of x_i from the unaries z_j, j in [a_i, b_i] \\ {i}, on one chain (positions 0..n-1).
    dnext[p] = displacement p -> p+1; odometry sigma (0.3 + 0.01 |d|) per step. near: drop |s_j - s_i| < 0.5 m.
    Returns (mu (n,2), P (n,2,2), has (n,) bool, nvotes (n,))."""
    n = len(z); idx = np.arange(n)
    q = (ODO_A + ODO_B * np.linalg.norm(dnext, axis=1)) ** 2          # step p -> p+1
    R = inv2v(Rinv)
    res = []
    for side in (-1, 1):
        mu = np.zeros((n, 2)); P = np.zeros((n, 2, 2)); has = np.zeros(n, bool); cnt = np.zeros(n, np.int64)
        T = int(np.max(idx - a)) if side < 0 else int(np.max(b - idx))
        for t in range(T, 0, -1):
            j = idx + side * t
            ok = (j >= a) & (j <= b) & (j >= 0) & (j < n)
            jj = np.clip(j, 0, n - 1)
            upd = (ok & (np.abs(s[jj] - s) >= NEAR)) if near else ok.copy()
            # update with the unary of jj
            first = upd & ~has
            mu[first] = z[jj[first]]; P[first] = R[jj[first]]
            more = upd & has
            if more.any():
                Ip = inv2v(P[more]); Pn = inv2v(Ip + Rinv[jj[more]])
                mu[more] = mv(Pn, mv(Ip, mu[more]) + mv(Rinv[jj[more]], z[jj[more]])); P[more] = Pn
            has |= upd; cnt += upd
            # propagate jj -> towards i (one step)
            pr = ok & has
            if side < 0:
                mu[pr] += dnext[jj[pr]]; P[pr] += q[jj[pr]][:, None, None] * np.eye(2)
            else:
                mu[pr] -= dnext[jj[pr] - 1]; P[pr] += q[jj[pr] - 1][:, None, None] * np.eye(2)
        res.append((mu, P, has, cnt))
    (mL, PL, hL, cL), (mR, PR, hR, cR) = res
    mu = np.full((n, 2), np.nan); P = np.full((n, 2, 2), np.nan)
    both = hL & hR
    if both.any():
        IL, IR = inv2v(PL[both]), inv2v(PR[both]); Pb = inv2v(IL + IR)
        mu[both] = mv(Pb, mv(IL, mL[both]) + mv(IR, mR[both])); P[both] = Pb
    oL = hL & ~hR; mu[oL] = mL[oL]; P[oL] = PL[oL]
    oR = hR & ~hL; mu[oR] = mR[oR]; P[oR] = PR[oR]
    return mu, P, hL | hR, cL + cR


def bounds(s, pos_n, kind, w):
    n = len(s); idx = np.arange(n)
    if kind == "D":
        a = np.searchsorted(s, s - w, "left"); b = np.searchsorted(s, s + w, "right") - 1
    elif kind == "W":
        a = np.maximum(idx - w, 0); b = np.minimum(idx + w, n - 1)
    else:
        a = np.zeros(n, np.int64); b = np.full(n, n - 1)
    trunc = int(((idx - a) > TCAP).sum() + ((b - idx) > TCAP).sum())
    return np.maximum(a, idx - TCAP), np.minimum(b, idx + TCAP), trunc


# ---------------------------------------------------------------- votes on one chain
def vote_arrays(mode_c, o, s, a, b, self_vote, T):
    """Votes in world (n, 2T+1, 2), validity, offsets t, and indices."""
    n = len(mode_c); idx = np.arange(n); t = np.arange(-T, T + 1)
    J = idx[:, None] + t[None]
    ok = (J >= a[:, None]) & (J <= b[:, None]) & (J >= 0) & (J < n)
    Jc = np.clip(J, 0, n - 1)
    ok &= (np.abs(s[Jc] - s[:, None]) >= NEAR) | (t[None] == 0)
    ok &= (t[None] != 0) | self_vote
    V = mode_c[Jc] + (o[:, None] - o[Jc])
    return V, ok, Jc


def agg_med_gm(V, ok, f, r, sl, sa, S2, Jc, gm):
    lon = np.where(ok, (V * f[:, None]).sum(-1), np.nan); lat = np.where(ok, (V * r[:, None]).sum(-1), np.nan)
    nv = ok.sum(1)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        L, A = np.nanmedian(lon, 1), np.nanmedian(lat, 1)
        var_odo = np.where(ok, np.abs(S2[:, None] - S2[Jc]), np.nan)
        if gm:
            wl = np.where(ok, 1.0 / (sl[Jc] ** 2 + var_odo), 0.0); wa = np.where(ok, 1.0 / (sa[Jc] ** 2 + var_odo), 0.0)
            lz, az = np.nan_to_num(lon), np.nan_to_num(lat)
            for _ in range(20):
                gl = (C_GM ** 2 / (C_GM ** 2 + (lz - L[:, None]) ** 2)) ** 2 * wl
                ga = (C_GM ** 2 / (C_GM ** 2 + (az - A[:, None]) ** 2)) ** 2 * wa
                L = (gl * lz).sum(1) / gl.sum(1); A = (ga * az).sum(1) / ga.sum(1)
        spread = 1.4826 * np.nanmedian(np.abs(lon - L[:, None]), 1)
        s_lon = np.sqrt(spread ** 2 / np.maximum(nv, 1) + np.nanmean(var_odo, 1))
        cons = np.nansum(np.abs(lon - L[:, None]) <= CONS_R, 1) / np.maximum(nv, 1)
    bad = nv < MIN_VOTES
    out = np.stack([L, A, s_lon, cons, nv.astype(np.float64)], 1)
    out[bad, :4] = np.nan
    return out


def consensus_of(V, ok, f, lab_lon):
    lon = (V * f[:, None]).sum(-1)
    return (ok & (np.abs(lon - lab_lon[:, None]) <= CONS_R)).sum(1) / np.maximum(ok.sum(1), 1)


# ---------------------------------------------------------------- V-PG: sigma rules, k calibration, IRLS weights
def pg_unaries(pf, k):
    sl = np.minimum(np.maximum.reduce([np.full(len(pf["sig_lon"]), 3.0), k * pf["sig_lon"], pf["spread_lon"]]), 25.0)
    sa = np.maximum(1.0, pf["spread_lat"])
    return sl, sa


def pg_fuse(pf, k, odo2, idx):
    import fuse_trajectory as FT
    sl, sa = pg_unaries(pf, k)
    z = np.stack([(pf["mode"] * pf["f"]).sum(1), (pf["mode"] * pf["r"]).sum(1)], 1)
    prior = {"C": np.zeros_like(pf["mode"]), "ex": pf["f"], "ey": pf["r"]}
    return FT.fuse(z, sl, sa, prior, odo2, idx), sl, sa


def calib_k(pf, odo2, idx, lo=0.05, hi=10.0, n_iter=12):
    import fuse_trajectory as FT

    def ratio(k):
        F, sl, _ = pg_fuse(pf, k, odo2, idx)
        return FT.loo_ratio(F, sl, idx)
    r_lo, r_hi = ratio(lo), ratio(hi)
    if r_lo <= FT.TARGET_RATIO:
        return lo, "floor_dominated"
    if r_hi >= FT.TARGET_RATIO:
        return hi, "upper_bound"
    A, B = math.log(lo), math.log(hi)
    for _ in range(n_iter):
        m = 0.5 * (A + B)
        if ratio(math.exp(m)) > FT.TARGET_RATIO:
            A = m
        else:
            B = m
    return math.exp(0.5 * (A + B)), "ok"


# ---------------------------------------------------------------- one (split, odometry variant) job
def job(args):
    split, var, seed = args
    t0 = time.time()
    fr = load_frames(split); odo = load_odo(split)
    R = dict(np.load(OUT / "rollouts" / f"rollouts_{split}.npz"))
    pf = per_frame(R, fr["h"])
    chains, nxt, seg, pos = new_chains(fr, odo)
    delta = np.array(odo["delta"], np.float64)
    odo2 = {"seg": seg, "next": nxt, "delta": delta}
    if var != "ideal":
        from fusion_noise import noisy_deltas
        delta = noisy_deltas(odo2, VO[0], VO[1], np.random.default_rng(1000 + seed))
        odo2 = {"seg": seg, "next": nxt, "delta": delta}
    N = len(fr["key"]); drv = fr["drive"]
    # k per drive (pooled for drives < 100 frames), IRLS weights from the full-chain fusion
    k_of = {}; W = np.ones((N, 2)); small = []
    for d in sorted(set(drv.tolist())):
        idx = np.flatnonzero(drv == d)
        if len(idx) < 100:
            small.append(idx); continue
        k, st = calib_k(pf, odo2, idx); k_of[d] = (k, st)
    if small:
        idx = np.concatenate(small); k, st = calib_k(pf, odo2, idx)
        for d in sorted(set(drv[idx].tolist())):
            k_of[d] = (k, st + " (pooled)")
    kf = np.array([k_of[d][0] for d in drv])
    sl = np.empty(N); sa = np.empty(N); xloo_fuse = np.full((N, 2), np.nan); x_fuse = np.full((N, 2), np.nan)
    for d in sorted(set(drv.tolist())):
        idx = np.flatnonzero(drv == d)
        F, sl_d, sa_d = pg_fuse(pf, k_of[d][0], odo2, idx)
        W[idx] = F["w"][idx]; sl[idx] = sl_d[idx]; sa[idx] = sa_d[idx]
        xloo_fuse[idx] = F["x_loo"][idx]; x_fuse[idx] = F["x"][idx]
    f, r = pf["f"], pf["r"]
    Rinv = inv2v(np.einsum("n,ni,nj->nij", sl ** 2 / np.maximum(W[:, 0], 1e-6), f, f) +
                 np.einsum("n,ni,nj->nij", sa ** 2 / np.maximum(W[:, 1], 1e-6), r, r))
    cfg = {}
    for ag in ("Vmed", "Vgm", "Vpg", "Vmed_self", "Vpg_self"):
        wins = [("D", d) for d in D_WIN] + ([("W", w) for w in W_WIN] if ag in ("Vmed", "Vgm", "Vmed_self") else [("C", 0)])
        for kind, w in wins:
            cfg[f"{ag}|{kind}{w}|{var}"] = np.full((N, 5), np.nan)
    trunc = 0; loo_assert = 0; eq_dev = 0.0; s_all = np.zeros(N); o_all = np.zeros((N, 2))
    dense_left, dense_dev, n_dense = 1500, 0.0, 0     # node budget of the exact dense check
    for ch in chains:
        n = len(ch)
        dn = delta[ch[:-1]] if n > 1 else np.zeros((0, 2))
        o = np.zeros((n, 2)); o[1:] = np.cumsum(dn, 0)
        s = np.zeros(n); s[1:] = np.cumsum(np.linalg.norm(dn, axis=1))
        S2 = np.zeros(n); S2[1:] = np.cumsum((ODO_A + ODO_B * np.linalg.norm(dn, axis=1)) ** 2)
        s_all[ch] = s; o_all[ch] = o
        dnext = np.zeros((n, 2)); dnext[:-1] = dn
        mode_c = pf["mode"][ch]; fc, rc = f[ch], r[ch]
        # check: full chain without the near-duplicate rule == exact dense LOO (sampled chains) and ~= fuse()'s x_loo
        # (fuse uses a 1e8 m^2 diffuse prior at chain starts: relative error ~1e-8 * R, visible for down-weighted unaries)
        if n > 1:
            mu, P, has, _ = windowed_pg(mode_c, Rinv[ch], dnext, s, np.zeros(n, np.int64), np.full(n, n - 1), near=False)
            eq_dev = max(eq_dev, float(np.nanmax(np.abs(mu - xloo_fuse[ch]))))
            if n <= 400 and dense_left > 0:
                import fuse_trajectory as FT
                dense_left -= n; o0 = mode_c[0]; zl = mode_c - o0; Ri = Rinv[ch]; order = np.arange(n)
                for i in range(n):
                    Rm = Ri.copy(); Rm[i] = 0.0
                    x, _ = FT.dense_ls(order, zl, Rm, dnext)
                    dense_dev = max(dense_dev, float(np.abs(x[i] + o0 - mu[i]).max()))
                n_dense += 1
        for kind, w in [("D", d) for d in D_WIN] + [("W", x) for x in W_WIN] + [("C", 0)]:
            a, b, tr = bounds(s, n, kind, w); trunc += tr
            T = int(max(np.max(np.arange(n) - a), np.max(b - np.arange(n)), 1))
            for self_vote in (False, True):
                V, ok, Jc = vote_arrays(mode_c, o, s, a, b, self_vote, T)
                if not self_vote:
                    loo_assert += int((ok & (Jc == np.arange(n)[:, None])).sum())
                tag = "_self" if self_vote else ""
                if kind != "C":
                    out = agg_med_gm(V, ok, fc, rc, pf["sig_lon"][ch], pf["sig_lat"][ch], S2, Jc, gm=False)
                    cfg[f"Vmed{tag}|{kind}{w}|{var}"][ch] = out
                    if not self_vote:
                        cfg[f"Vgm|{kind}{w}|{var}"][ch] = agg_med_gm(V, ok, fc, rc, pf["sig_lon"][ch], pf["sig_lat"][ch], S2, Jc, gm=True)
                if kind == "W":
                    continue
                mu, P, has, cnt = windowed_pg(mode_c, Rinv[ch], dnext, s, a, b, near=True)
                if self_vote:
                    Ii = Rinv[ch]
                    hv = has & np.all(np.isfinite(mu), 1)
                    Pp = P.copy(); mup = mu.copy()
                    Pp[hv] = inv2v(inv2v(P[hv]) + Ii[hv]); mup[hv] = mv(Pp[hv], mv(inv2v(P[hv]), mu[hv]) + mv(Ii[hv], mode_c[hv]))
                    mu, P = mup, Pp
                lab_lon = (mu * fc).sum(1); lab_lat = (mu * rc).sum(1)
                s_lon = np.sqrt(np.einsum("ni,nij,nj->n", fc, P, fc))
                cons = consensus_of(V, ok & (np.arange(-T, T + 1)[None] != 0), fc, lab_lon)
                nv = (ok & (np.arange(-T, T + 1)[None] != 0)).sum(1)
                out = np.stack([lab_lon, lab_lat, s_lon, cons, nv.astype(np.float64)], 1)
                out[nv < MIN_VOTES, :4] = np.nan
                cfg[f"Vpg{tag}|{kind}{w}|{var}"][ch] = out
    if loo_assert:
        fail("v2s0_loo", f"{split} {var}: {loo_assert} LOO votes contain frame i")
    info = {"split": split, "odo": var, "k_per_drive": {d: list(v) for d, v in k_of.items()}, "n_chains": len(chains),
            "chain_len": {"min": int(min(map(len, chains))), "median": float(np.median(list(map(len, chains)))),
                          "max": int(max(map(len, chains))), "n_singletons": int(sum(len(c) == 1 for c in chains))},
            "window_truncations": trunc, "loo_violations": loo_assert, "pg_window_vs_fuse_max_abs_m": eq_dev,
            "pg_window_vs_dense_max_abs_m": dense_dev, "n_dense_chains_checked": n_dense,
            "sec": time.time() - t0}
    per = {"mode": pf["mode"], "spread_lon": pf["spread_lon"], "spread_lat": pf["spread_lat"], "sig_lon": pf["sig_lon"],
           "sig_lat": pf["sig_lat"], "chain": seg, "chain_pos": pos, "s": s_all, "o": o_all, "k": kf,
           "pg_sig_lon": sl, "pg_sig_lat": sa, "pg_w": W}
    return split, var, cfg, per, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--odo", default="all", choices=("all", "ideal"))
    ap.add_argument("--tag", default="votes")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("STAT_PROCS", os.cpu_count() or 4)))
    a = ap.parse_args()
    if os.environ.get("V1_HIDE_GT") != "1":
        log("warning: V1_HIDE_GT is not set (only allowed for the identity re-run)")
    seeds = VO_SEEDS[:2] if SMOKE else VO_SEEDS
    jobs = [(sp, "ideal", 0) for sp in a.splits.split(",")]
    if a.odo == "all":
        jobs += [(sp, f"vo{s}", s) for sp in a.splits.split(",") for s in seeds]
    (OUT / "votes").mkdir(parents=True, exist_ok=True)
    res = {}
    with Pool(min(a.procs, len(jobs))) as pool:
        for split, var, cfg, per, info in pool.imap_unordered(job, jobs):
            res.setdefault(split, {"cfg": {}, "info": {}, "per": None})
            res[split]["cfg"].update(cfg); res[split]["info"][var] = info
            if var == "ideal":
                res[split]["per"] = per
            log(f"votes {split} {var}: {info['n_chains']} chains, k {info['k_per_drive']}, PG window vs dense "
                f"{info['pg_window_vs_dense_max_abs_m']:.1e} m ({info['n_dense_chains_checked']} chains), vs fuse {info['pg_window_vs_fuse_max_abs_m']:.1e} m, {info['sec']:.0f} s")
    for split, R in res.items():
        p = OUT / "votes" / f"{a.tag}_{split}.npz"
        arrs = {k.replace("|", "__"): v.astype(np.float32) for k, v in R["cfg"].items()}
        arrs.update({f"per__{k}": v for k, v in R["per"].items()})
        tmp = p.with_name(p.stem + ".tmp.npz"); np.savez(tmp, **arrs); os.replace(tmp, p)
        h = hashlib.sha256()
        for k in sorted(R["cfg"]):
            h.update(k.encode()); h.update(np.ascontiguousarray(R["cfg"][k].astype(np.float32)).tobytes())
        atomic_write_json(OUT / "votes" / f"{a.tag}_{split}.json",
                          {"configs": sorted(R["cfg"]), "info": R["info"], "sha256_votes": h.hexdigest(),
                           "hide_gt": os.environ.get("V1_HIDE_GT") == "1", "params": {
                               "D": D_WIN, "W": W_WIN, "near_m": NEAR, "min_votes": MIN_VOTES, "tcap": TCAP, "c_gm": C_GM,
                               "consensus_r_m": CONS_R, "vo": VO, "vo_seeds": seeds, "chain_break": [MAX_GAP_FR, MAX_STEP_M]}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
