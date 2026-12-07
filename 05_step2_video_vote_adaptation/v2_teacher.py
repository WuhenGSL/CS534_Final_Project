#!/usr/bin/env python3
"""V2 self-teacher. No D1 / O2 model anywhere; the teacher is the student itself (stage A at round 0, EMA afterwards).

    python v2_teacher.py prep                               protocol synthesis (reads GT like synth_prior):
                                                              full-drive OXTS chains + hold-out masks
    V1_HIDE_GT=1 python v2_teacher.py rollouts --round R --ckpt P --k K [--splits test1,test2]     GPU
    V1_HIDE_GT=1 python v2_teacher.py labels --round R [--splits ...] [--tag labels]            CPU, GT-free
    python v2_teacher.py curriculum --round R --arm F|Ft1   target rows for train_v2.py (adapted labelled frames)
    python v2_teacher.py diag --round R                      scoring (GT): label quality, MC, beta, K-mode, T0 gate

Deployment prior = the fixed per-frame protocol crop (P-ind, Tier-1 cache). It is the only position information.

**Chains.** One per drive; consecutive split frames are linked by the OXTS displacement, compounded across skipped raw
frames. A chain is cut only at gaps > 30 s (300 raw frames); every gap is logged.

**Hold-out.**
- test2 = V1d P1-H (blocks of HOLD_BLOCK frames, every 5th).
- test1 = per drive, blocks of 50 m of travelled distance, every 5th block.
Held-out frames are zero-information nodes in every fusion, never labelled, never targets.

**Teacher, per round.**
1. Rollouts: K crops centred at prior_i + delta_k.
   - delta_k ~ U(+-5 m)^2 along the deployment-crop axes, rotation + U(+-3 deg); delta_0 = 0 = the deployment crop.
   - IRS a0.5 N10 R5 with IRS seed k; official photometrics for k >= 1; Tier-1 crop for k = 0.
   - Never centred on the true position (checked).
2. beta_i: per axis (heading lon / lat), the least-squares slope of the predicted world position on the crop-centre
   shift across the K rollouts.
   - Robust-smoothed: median over chain neighbours within +-10 m of travelled distance; clamped to [0, 0.8].
   - Frames with raw lon or lat beta > 0.8 get no unary.
3. De-prior, per axis: x_hat = (p_bar - beta c_bar) / (1 - beta).
   sigma = max(0.2 m, k_d sigma_student, MAD of the de-priored rollouts x 1.4826) / (1 - beta).
   k_d per drive by the V1 LOO rule (median |r_loo| / sqrt(sigma^2 + var_loo) = 0.67), first-crossing robust.
4. Label: pose graph on the whole chain.
   - Geman-McClure IRLS with c = 3 on residuals normalised by sigma; odometry sigma 0.3 m + 1 % of the step.
   - Exact Kalman / RTS solver fuse_trajectory.solve_chain.
   - t_i = the LOO predictive at i (frame i as a zero-information node); s_i^2 = its marginal covariance.
   - Labelled iff the frame is adapted and has >= 3 informative neighbours within 100 m of travelled distance.
5. Prior-only control, through the identical code with every prediction replaced by its crop centre:
   - 'prior': beta estimated as for the model. The crop centres follow the crop shift exactly (beta = 1 > 0.8), so no
     unary survives; reported as coverage 0.
   - 'prior_b0': beta forced to 0. This is the MC reference.
   MC = lon MAE(prior_b0) - lon MAE(teacher) on the frames labelled by both.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

from v_common import OUT, SMOKE, atomic_write_json, fail, log, read_json
from v_frames import crop_axes, crop_to_world, fwd_right, load_frames, load_prior, world_to_crop

SPLITS = ("test1", "test2")
T1_BLOCK_M, HOLD_EVERY = 50.0, 5
GAP_CUT_RAW = 300
DELTA_M, DELTA_DEG, M_NORM, ROT_DEG = 5.0, 3.0, 20.0, 10.0
BETA_MAX, BETA_SMOOTH_M = 0.8, 10.0
SIG_FLOOR = 0.2
C_GM = 3.0
ODO_A, ODO_B = 0.3, 0.01
NB_RADIUS, MIN_NB = 100.0, 3
TARGET_RATIO = 0.67
V2 = OUT / "v2"


NAME = {"v": os.environ.get("V2_TEACHER_NAME", "")}


def tdir(r):
    """teacher_r<R> (arm F, shared round 0) or teacher_<name>_r<R> (e.g. Ft1 relabels with its own EMA)."""
    return V2 / (f"teacher_{NAME['v']}_r{r}" if NAME["v"] else f"teacher_r{r}")


def fnum_of(fr):
    return np.array([int(str(k)[-14:-4]) for k in fr["key"]], np.int64)


# ======================================================================= prep (protocol synthesis, GT)
def cmd_prep(a):
    from v_frames import load_gt
    from v1c_fuse import holdout_mask
    V2.mkdir(parents=True, exist_ok=True); info = {}
    keys_out = []
    for sp in SPLITS:
        fr = load_frames(sp); cam = load_gt(sp, "diagnostics")["cam"]; n = len(cam); fn = fnum_of(fr)
        nxt = np.full(n, -1, np.int64); delta = np.zeros((n, 2)); gap = np.zeros(n, np.int64); seg = np.full(n, -1, np.int64)
        s_cum = np.zeros(n); gaps = []; cuts = []
        drives = sorted(set(fr["drive"].tolist())); c = -1
        for d in drives:
            ii = np.flatnonzero(fr["drive"] == d); ii = ii[np.argsort(fn[ii], kind="stable")]
            c += 1; seg[ii[0]] = c
            for x, y in zip(ii[:-1], ii[1:]):
                g = int(fn[y] - fn[x])
                if g > 1:
                    gaps.append(g)
                if g > GAP_CUT_RAW:
                    cuts.append([d, int(fn[x]), int(fn[y])]); c += 1; seg[y] = c; continue
                nxt[x] = y; delta[x] = cam[y] - cam[x]; gap[x] = g; seg[y] = c
                s_cum[y] = s_cum[x] + float(np.linalg.norm(delta[x]))
        np.savez(V2 / f"odo_full_{sp}.npz", next=nxt, delta=delta, step=np.linalg.norm(delta, axis=1), seg=seg, gap_raw=gap, s=s_cum)
        if sp == "test2":
            hold, per = holdout_mask(fr["key"], fr["drive"])
        else:
            hold = np.zeros(n, bool); per = {}
            for d in drives:
                ii = np.flatnonzero(fr["drive"] == d)
                b = np.floor((s_cum[ii] - s_cum[ii].min()) / T1_BLOCK_M).astype(int)
                h = (b % HOLD_EVERY) == HOLD_EVERY - 1
                hold[ii[h]] = True
                per[d] = {"n": int(len(ii)), "held_out": int(h.sum()), "frac": float(h.mean()), "length_m": float(np.ptp(s_cum[ii]))}
        np.save(V2 / f"holdout_{sp}.npy", hold)
        keys_out += [str(k) for k in fr["key"][hold]]
        g = np.array(gaps) if gaps else np.zeros(1)
        info[sp] = {"n": n, "n_chains": int(c + 1), "cuts_over_30s": cuts, "n_gaps_gt1": len(gaps),
                    "gap_raw_quantiles": [float(np.quantile(g, q)) for q in (0.5, 0.9, 0.99, 1.0)], "held_out": int(hold.sum()),
                    "held_out_frac": float(hold.mean()), "per_drive": per}
        log(f"v2 prep {sp}: {c + 1} chains, {len(cuts)} cuts > 30 s, held out {hold.sum()} / {n} ({100 * hold.mean():.1f} %)")
    k1, k2 = set(map(str, load_frames("test1")["key"])), set(map(str, load_frames("test2")["key"]))
    if k1 & k2 and not SMOKE:
        fail("v2_keys", f"{len(k1 & k2)} frame names shared by test1 and test2 (the key-based isolation needs disjoint sets)")
    (V2 / "holdout_keys.txt").write_text("\n".join(keys_out) + "\n")
    atomic_write_json(V2 / "prep.json", info)


def load_odo_full(sp):
    z = np.load(V2 / f"odo_full_{sp}.npz")
    return {k: z[k] for k in z.files}


def chains_of(nxt):
    N = len(nxt); hp = np.zeros(N, bool); hp[nxt[nxt >= 0]] = True; out = []
    for st in np.flatnonzero(~hp):
        ch = [st]
        while nxt[ch[-1]] >= 0:
            ch.append(nxt[ch[-1]])
        out.append(np.array(ch, np.int64))
    return out


# ======================================================================= rollouts (GPU, GT hidden)
def rollout_params(P0, h, sp, r, k):
    rng = np.random.default_rng([20261122, 2, SPLITS.index(sp), r, k]); n = len(h)
    dx, dy = rng.uniform(-DELTA_M, DELTA_M, n), rng.uniform(-DELTA_M, DELTA_M, n); dr = rng.uniform(-DELTA_DEG, DELTA_DEG, n)
    ex, ey = crop_axes(h, P0[:, 2]); f, rr = fwd_right(h)
    dw = dx[:, None] * ex + dy[:, None] * ey
    return np.stack([P0[:, 0] + (dw * f).sum(1) / M_NORM, P0[:, 1] - (dw * rr).sum(1) / M_NORM, P0[:, 2] + dr / ROT_DEG], 1)


def cmd_rollouts(a):
    import torch
    from aniso_head import build_student
    from teachers_infer import run_pass
    from v1d_lib import to_fixed_crop
    from v2s0_rollouts import heading_sigma, rollout
    from v_common import set_torch_flags
    set_torch_flags()
    if os.environ.get("V1_HIDE_GT") != "1":
        fail("v2_hide_gt", "rollouts must run with V1_HIDE_GT=1")
    m, _ = build_student(a.ckpt, "aniso", reinit=False); m = m.to("cuda").eval()
    D = tdir(a.round); D.mkdir(parents=True, exist_ok=True)
    for sp in a.splits.split(","):
        outp = D / f"rollouts_{sp}.npz"; mp = D / f"rollouts_{sp}.json"; meta = read_json(mp)
        if outp.exists() and meta and meta.get("k") == a.k and meta.get("ckpt") == a.ckpt:
            log(f"v2 rollouts r{a.round} {sp}: present"); continue
        fr = load_frames(sp); pr = load_prior(sp); n = len(fr["key"]); h = fr["h"]
        P0 = np.stack([fr["gsx"], fr["gsy"], fr["theta"]], 1); P03 = (P0[:, 0], P0[:, 1], P0[:, 2])
        t0 = time.time()
        res, _ = run_pass({"s": (m, "aniso")}, sp, None, seeds=(0,))
        W = np.empty((a.k, n, 2)); S = np.empty((a.k, n, 2)); Cn = np.empty((a.k, n, 2)); thr = [{"rollout0_s": time.time() - t0}]
        W[0] = crop_to_world(res["s"]["pred"], pr["C"], pr["ex"], pr["ey"]); S[0] = heading_sigma(res["s"]["sig"], h, P0[:, 2]); Cn[0] = pr["C"]
        for k in range(1, a.k):
            Pk = rollout_params(P0, h, sp, a.round, k); Pk3 = (Pk[:, 0], Pk[:, 1], Pk[:, 2])
            pc, sc, t = rollout(m, sp, k, Pk)
            W[k] = crop_to_world(to_fixed_crop(pc, h, Pk3, P03), pr["C"], pr["ex"], pr["ey"])
            Cn[k] = crop_to_world(to_fixed_crop(np.zeros((n, 2)), h, Pk3, P03), pr["C"], pr["ex"], pr["ey"])
            S[k] = heading_sigma(sc, h, Pk[:, 2]); thr.append(t)
            log(f"v2 rollout r{a.round} {sp} k{k}: {t['frames_per_s']:.0f} frames/s")
        tmp = outp.with_name(outp.stem + ".tmp.npz")
        np.savez(tmp, world=W, sig=S, centre=Cn, sig0_crop=res["s"]["sig"], pred0_crop=res["s"]["pred"]); os.replace(tmp, outp)
        atomic_write_json(mp, {"k": a.k, "ckpt": a.ckpt, "n": n, "gpu": torch.cuda.get_device_name(0), "throughput": thr,
                               "max_centre_minus_prior_m": float(np.linalg.norm(Cn - pr["C"][None], axis=-1).max())})


# ======================================================================= labels (CPU, GT-free)
def heading_components(X, f, r):
    return (X * f).sum(-1), (X * r).sum(-1)


def beta_raw(P, Cc):
    """Per-frame LS slope of P (K,N) on Cc (K,N) across rollouts."""
    pc, cc = P - P.mean(0), Cc - Cc.mean(0)
    v = (cc ** 2).sum(0)
    return np.where(v > 1e-9, (pc * cc).sum(0) / np.maximum(v, 1e-12), 0.0)


def smooth_along(x, chains, s, radius):
    out = np.empty_like(x)
    for ch in chains:
        sc = s[ch]; xc = x[ch]
        a = np.searchsorted(sc, sc - radius, "left"); b = np.searchsorted(sc, sc + radius, "right")
        for j in range(len(ch)):
            out[ch[j]] = np.median(xc[a[j]:b[j]])
    return out


def fuse_chain(ch, z, sl, sa, f, r, delta, inform, n_iter=30):
    """GM-IRLS pose graph on one chain; returns posterior x, LOO predictive x_loo and P_loo (world)."""
    from fuse_trajectory import solve_chain
    n = len(ch); order = np.arange(n)
    fc, rc = f[ch], r[ch]
    dl = np.zeros((n, 2)); dl[:-1] = delta[ch[:-1]]
    wl = np.ones(n); wa = np.ones(n); x = None
    for it in range(n_iter):
        il = np.where(inform[ch], wl / sl[ch] ** 2, 0.0); ia = np.where(inform[ch], wa / sa[ch] ** 2, 0.0)
        Rinv = il[:, None, None] * np.einsum("ni,nj->nij", fc, fc) + ia[:, None, None] * np.einsum("ni,nj->nij", rc, rc)
        o0 = np.median(z[ch][inform[ch]], 0) if inform[ch].any() else np.zeros(2)     # local frame (diffuse start)
        zz = np.where(inform[ch][:, None], z[ch] - o0, 0.0)
        xs, Ps, xl, Pl = solve_chain(order, zz, Rinv, dl, loo=True)
        xs = xs + o0; xl = xl + o0; zz = np.where(inform[ch][:, None], z[ch], 0.0)
        res = zz - xs
        ul = (res * fc).sum(1) / sl[ch]; ua = (res * rc).sum(1) / sa[ch]
        nwl = (C_GM ** 2 / (C_GM ** 2 + ul ** 2)) ** 2; nwa = (C_GM ** 2 / (C_GM ** 2 + ua ** 2)) ** 2
        if x is not None and np.abs(xs - x).max() < 1e-3:
            break
        x = xs; wl, wa = nwl, nwa
    return xs, xl, Pl, wl, wa


LOO_WINDOW = 100       # frames on each side of i in the exact leave-self-out re-solve
LOO_TOL = 1e-5         # m, IRLS convergence of the exact re-solve


def _inv2b(A):
    a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
    det = a * d - b * c
    return np.stack([np.stack([d, -b], -1), np.stack([-c, a], -1)], -2) / det[..., None, None]


def _rts_batch(zz, Rinv, dnext):
    """Batched information-form KF + RTS (the fuse_trajectory.solve_chain recursion, vectorised over B sub-chains).
    zz (B,m,2) local, Rinv (B,m,2,2), dnext (B,m,2) displacement from node k to k+1. Returns xs (B,m,2), Ps (B,m,2,2)."""
    from fuse_trajectory import DIFFUSE, ODO_A, ODO_B
    B, m = zz.shape[:2]; I2 = np.eye(2)
    xp = np.zeros((B, m, 2)); Pp = np.zeros((B, m, 2, 2)); xf = np.zeros((B, m, 2)); Pf = np.zeros((B, m, 2, 2))
    for k in range(m):
        if k == 0:
            xp[:, 0] = zz[:, 0]; Pp[:, 0] = I2 * DIFFUSE
        else:
            d = dnext[:, k - 1]; q = (ODO_A + ODO_B * np.hypot(d[:, 0], d[:, 1])) ** 2
            xp[:, k] = xf[:, k - 1] + d; Pp[:, k] = Pf[:, k - 1] + q[:, None, None] * I2
        Ip = _inv2b(Pp[:, k]); Pf[:, k] = _inv2b(Ip + Rinv[:, k])
        xf[:, k] = np.einsum("bij,bj->bi", Pf[:, k], np.einsum("bij,bj->bi", Ip, xp[:, k]) + np.einsum("bij,bj->bi", Rinv[:, k], zz[:, k]))
    xs = xf.copy(); Ps = Pf.copy()
    for k in range(m - 2, -1, -1):
        G = Pf[:, k] @ _inv2b(Pp[:, k + 1])
        xs[:, k] = xf[:, k] + np.einsum("bij,bj->bi", G, xs[:, k + 1] - xp[:, k + 1])
        Ps[:, k] = Pf[:, k] + G @ (Ps[:, k + 1] - Pp[:, k + 1]) @ np.swapaxes(G, -1, -2)
    return xs, Ps


def loo_exact(ch, z, sl, sa, f, r, delta, inform, wl, wa, js, chunk=1024):
    """Exact leave-self-out labels (prompt: 'frame i as a zero-information node'): for each chain position j the whole GM
    IRLS is re-run with frame ch[j] as a zero-information node, so z[ch[j]] cannot reach its label through the robust
    weights of the other frames either. Sub-chain of +-LOO_WINDOW frames (padded at the chain ends with zero-information
    leaves, which change nothing); the IRLS starts from unit weights like the full-chain solve (v1.3: a warm start from
    the full-chain weights carried z_i into the choice of the GM fixed point, smoke r3 test2 15 %), so the label is a
    deterministic function of z without z_i; each sub-chain stops at max |dx| < LOO_TOL (60 iterations at most).
    Vectorised over frames (v1.3); identical to loo_exact_serial. wl / wa: call signature only.
    Returns x (len(js), 2) and P (len(js), 2, 2) in world coordinates."""
    n = len(ch); js = np.asarray(js); W = LOO_WINDOW; m = 2 * W + 1
    X = np.full((len(js), 2), np.nan); PP = np.full((len(js), 2, 2), np.nan)
    for c0 in range(0, len(js), chunk):
        J = js[c0:c0 + chunk]; B = len(J)
        pos = J[:, None] - W + np.arange(m)[None]; real = (pos >= 0) & (pos < n); pc = np.clip(pos, 0, n - 1); fi = ch[pc]
        inf = real & inform[fi]; inf[:, W] = False
        nxt_real = np.concatenate([real[:, 1:], np.zeros((B, 1), bool)], 1)
        dnext = np.where((real & nxt_real)[..., None], delta[fi], 0.0)
        fc, rc = f[fi], r[fi]; sls, sas = sl[fi], sa[fi]
        zf = z[fi]; has = inf.any(1)
        o0 = np.zeros((B, 2))
        for b in np.flatnonzero(has):
            o0[b] = np.median(zf[b][inf[b]], 0)
        zz = np.where(inf[..., None], zf - o0[:, None], 0.0)
        w1 = np.ones((B, m)); w2 = np.ones((B, m)); x = None; done = ~has
        out_x = np.zeros((B, m, 2)); out_P = np.zeros((B, m, 2, 2))
        for it in range(60):
            il = np.where(inf, w1 / sls ** 2, 0.0); ia = np.where(inf, w2 / sas ** 2, 0.0)
            Rinv = il[..., None, None] * np.einsum("bki,bkj->bkij", fc, fc) + ia[..., None, None] * np.einsum("bki,bkj->bkij", rc, rc)
            xs, Ps = _rts_batch(zz, Rinv, dnext)
            act = ~done
            out_x[act] = xs[act]; out_P[act] = Ps[act]
            if x is not None:
                conv = np.abs(xs - x).max((1, 2)) < LOO_TOL
                done = done | conv
            if done.all():
                break
            res = zz - xs; ul = (res * fc).sum(-1) / sls; ua = (res * rc).sum(-1) / sas
            nw1 = (C_GM ** 2 / (C_GM ** 2 + ul ** 2)) ** 2; nw2 = (C_GM ** 2 / (C_GM ** 2 + ua ** 2)) ** 2
            w1 = np.where(done[:, None], w1, nw1); w2 = np.where(done[:, None], w2, nw2); x = xs
        ok = has
        X[c0:c0 + B][ok] = out_x[ok, W] + o0[ok]; PP[c0:c0 + B][ok] = out_P[ok, W]
    return X, PP


def loo_exact_serial(ch, z, sl, sa, f, r, delta, inform, wl, wa, js):
    """Exact leave-self-out labels (prompt: 'frame i as a zero-information node'): for each chain position j the whole GM
    IRLS is re-run with frame ch[j] as a zero-information node, so z[ch[j]] cannot reach its label through the robust
    weights of the other frames either. Sub-chain of +-LOO_WINDOW frames; the IRLS starts from unit weights like the
    full-chain solve (v1.3: a warm start from the full-chain weights carried z_i into the choice of the GM fixed point,
    smoke r3 test2 15 %), so the label is a deterministic function of z without z_i; converged to LOO_TOL.
    wl / wa are accepted for the call signature only. Returns x (len(js), 2) and P (len(js), 2, 2) in world coordinates."""
    from fuse_trajectory import solve_chain
    n = len(ch); X = np.full((len(js), 2), np.nan); PP = np.full((len(js), 2, 2), np.nan)
    for q, j in enumerate(js):
        a, b = max(0, j - LOO_WINDOW), min(n, j + LOO_WINDOW + 1); sub = ch[a:b]; jj = j - a; m = len(sub)
        inf = inform[sub].copy(); inf[jj] = False
        if not inf.any():
            continue
        fc, rc = f[sub], r[sub]; sls, sas = sl[sub], sa[sub]
        dl = np.zeros((m, 2)); dl[:-1] = delta[sub[:-1]]
        w1 = np.ones(m); w2 = np.ones(m); o0 = np.median(z[sub][inf], 0); x = None
        zz = np.where(inf[:, None], z[sub] - o0, 0.0)
        for it in range(60):
            il = np.where(inf, w1 / sls ** 2, 0.0); ia = np.where(inf, w2 / sas ** 2, 0.0)
            Rinv = il[:, None, None] * np.einsum("ni,nj->nij", fc, fc) + ia[:, None, None] * np.einsum("ni,nj->nij", rc, rc)
            xs, Ps = solve_chain(np.arange(m), zz, Rinv, dl, loo=False)[:2]
            if x is not None and np.abs(xs - x).max() < LOO_TOL:
                break
            res = zz - xs; ul = (res * fc).sum(1) / sls; ua = (res * rc).sum(1) / sas
            w1 = (C_GM ** 2 / (C_GM ** 2 + ul ** 2)) ** 2; w2 = (C_GM ** 2 / (C_GM ** 2 + ua ** 2)) ** 2; x = xs
        X[q] = xs[jj] + o0; PP[q] = Ps[jj]
    return X, PP


def n_neighbours(ch, s, inform):
    sc = s[ch]; ic = inform[ch].astype(np.int64); cs = np.concatenate([[0], np.cumsum(ic)])
    a = np.searchsorted(sc, sc - NB_RADIUS, "left"); b = np.searchsorted(sc, sc + NB_RADIUS, "right")
    return cs[b] - cs[a] - ic


def build_unaries(Wk, Ck, Sk, f, r, chains, s, beta_mode):
    """Per frame: de-priored estimate z (world), sigma rules before k_d, beta raw / smoothed, no-unary mask."""
    pl, pa = heading_components(Wk, f[None], r[None]); cl, ca = heading_components(Ck, f[None], r[None])
    K = Wk.shape[0]
    if beta_mode == "zero" or K < 2:
        bl_raw = np.zeros(pl.shape[1]); ba_raw = np.zeros(pl.shape[1])
    else:
        bl_raw, ba_raw = beta_raw(pl, cl), beta_raw(pa, ca)
    bl = np.clip(smooth_along(bl_raw, chains, s, BETA_SMOOTH_M), 0, BETA_MAX); ba = np.clip(smooth_along(ba_raw, chains, s, BETA_SMOOTH_M), 0, BETA_MAX)
    no_unary = (bl_raw > BETA_MAX) | (ba_raw > BETA_MAX)
    xl_k = (pl - bl[None] * cl) / (1 - bl[None]); xa_k = (pa - ba[None] * ca) / (1 - ba[None])
    xl = (pl.mean(0) - bl * cl.mean(0)) / (1 - bl); xa = (pa.mean(0) - ba * ca.mean(0)) / (1 - ba)
    mad = lambda X: 1.4826 * np.median(np.abs(X - np.median(X, 0)[None]), 0)
    z = xl[:, None] * f + xa[:, None] * r
    sst_l, sst_a = np.median(Sk[..., 0], 0), np.median(Sk[..., 1], 0)
    return {"z": z, "bl_raw": bl_raw, "ba_raw": ba_raw, "bl": bl, "ba": ba, "no_unary": no_unary, "mad_l": mad(xl_k), "mad_a": mad(xa_k),
            "sst_l": sst_l, "sst_a": sst_a}


def sigmas(U, k):
    sl = np.maximum.reduce([np.full_like(U["sst_l"], SIG_FLOOR), k * U["sst_l"], U["mad_l"]]) / (1 - U["bl"])
    sa = np.maximum.reduce([np.full_like(U["sst_a"], SIG_FLOOR), k * U["sst_a"], U["mad_a"]]) / (1 - U["ba"])
    return sl, sa


def label_split(sp, Wk, Ck, Sk, beta_mode, info):
    fr = load_frames(sp); h = fr["h"]; f, r = fwd_right(h); n = len(h)
    odo = load_odo_full(sp); chains = chains_of(odo["next"]); s = odo["s"]
    hold = np.load(V2 / f"holdout_{sp}.npy")
    U = build_unaries(Wk, Ck, Sk, f, r, chains, s, beta_mode)
    inform = ~hold & ~U["no_unary"]
    drv = fr["drive"]; kd = {}
    t = np.full((n, 2), np.nan); P = np.full((n, 2, 2), np.nan); xpost = np.full((n, 2), np.nan)
    sl_all = np.full(n, np.nan); sa_all = np.full(n, np.nan); nnb = np.zeros(n, np.int64)
    by_drive = {}; loo_diff = []
    for ch in chains:
        by_drive.setdefault(str(drv[ch[0]]), []).append(ch)

    def ratio(k, chs):
        sl, sa = sigmas(U, k); num = [];
        for ch in chs:
            if len(ch) < 2:
                continue
            xs, xl, Pl, _, _ = fuse_chain(ch, U["z"], sl, sa, f, r, odo["delta"], inform)
            m = inform[ch]
            if not m.any():
                continue
            rl = ((U["z"][ch] - xl) * f[ch]).sum(1); vl = np.einsum("ni,nij,nj->n", f[ch], Pl, f[ch])
            num.append((np.abs(rl) / np.sqrt(sl[ch] ** 2 + vl))[m])
        return float(np.median(np.concatenate(num))) if num else float("nan")
    small = [d for d, chs in by_drive.items() if sum(map(len, chs)) < 100]
    groups = [[d] for d in by_drive if d not in small] + ([small] if small else [])
    for g in groups:
        chs = [c for d in g for c in by_drive[d]]
        from v2s0b_votes import calib_first_crossing
        k, st = calib_first_crossing(lambda k_: ratio(k_, chs))
        for d in g:
            kd[d] = (float(k), st + (" (pooled)" if len(g) > 1 else ""))
        sl, sa = sigmas(U, k)
        for ch in chs:
            sl_all[ch] = sl[ch]; sa_all[ch] = sa[ch]
            nnb[ch] = n_neighbours(ch, s, inform)
            if len(ch) < 2:
                continue
            xs, xl, Pl, wl, wa = fuse_chain(ch, U["z"], sl, sa, f, r, odo["delta"], inform)
            t[ch] = xl; P[ch] = Pl; xpost[ch] = xs
            js = np.flatnonzero(inform[ch])          # non-informative frames: the one-pass LOO is already exact
            if len(js):
                Xe, Pe = loo_exact(ch, U["z"], sl, sa, f, r, odo["delta"], inform, wl, wa, js)
                ok = np.all(np.isfinite(Xe), 1)
                dd = np.linalg.norm(Xe[ok] - xl[js[ok]], axis=1); loo_diff.append(dd)
                t[ch[js[ok]]] = Xe[ok]; P[ch[js[ok]]] = Pe[ok]
    # LOO check: shift frame i's unary by 50 m along its heading and re-run the whole labelling of the chain (full IRLS,
    # then the exact leave-self-out re-solve of i); the label of i must not move (pass < 1 % of the shift).
    loo_ratio = None
    ch = next((c for c in chains if len(c) >= 20 and inform[c].sum() >= 10), None)
    if ch is not None:
        sl, sa = sl_all, sa_all; rng = np.random.default_rng(0); worst = 0.0
        for j in rng.choice(np.flatnonzero(inform[ch]), size=min(5, int(inform[ch].sum())), replace=False):
            i = ch[j]; z2 = U["z"].copy(); z2[i] = z2[i] + 50.0 * f[i]
            _, _, _, wl2, wa2 = fuse_chain(ch, z2, sl, sa, f, r, odo["delta"], inform)
            Xe, _ = loo_exact(ch, z2, sl, sa, f, r, odo["delta"], inform, wl2, wa2, np.array([j]))
            worst = max(worst, float(np.linalg.norm(Xe[0] - t[i])) / 50.0)
        loo_ratio = worst
    ld = np.concatenate(loo_diff) if loo_diff else np.zeros(0)
    labelled = ~hold & (nnb >= MIN_NB) & np.all(np.isfinite(t), 1)
    info[sp] = {"k_d": kd, "n_chains": len(chains), "coverage_adapted": float(labelled[~hold].mean()) if (~hold).any() else 0.0,
                "n_labelled": int(labelled.sum()), "n_no_unary": int(U["no_unary"].sum()), "n_held_out": int(hold.sum()),
                "loo_perturbation_max_ratio": loo_ratio,
                "exact_vs_onepass_loo_m": {"n": int(len(ld)), "median": float(np.median(ld)) if len(ld) else None,
                                           "p99": float(np.quantile(ld, 0.99)) if len(ld) else None, "max": float(ld.max()) if len(ld) else None},
                "held_out_informative": int((hold & inform).sum()),
                "beta_lon_raw_quantiles": [float(np.quantile(U["bl_raw"], q)) for q in (0.1, 0.5, 0.9)],
                "beta_lon_quantiles": [float(np.quantile(U["bl"], q)) for q in (0.1, 0.5, 0.9)]}
    return {"t": t, "P": P, "x_post": xpost, "labelled": labelled, "hold": hold, "inform": inform, "n_nb": nnb, "sl": sl_all, "sa": sa_all,
            **{k: U[k] for k in ("z", "bl_raw", "ba_raw", "bl", "ba", "no_unary", "sst_l", "sst_a", "mad_l", "mad_a")}}


def cmd_labels(a):
    if os.environ.get("V1_HIDE_GT") != "1" and a.tag == "labels":
        fail("v2_hide_gt", "labels must run with V1_HIDE_GT=1 (only the identity re-run may not)")
    from multiprocessing import Pool
    D = tdir(a.round); info = {"round": a.round, "variants": {}}
    jobs = [(a.round, sp, var, a.tag) for sp in a.splits.split(",") for var in ("model", "prior", "prior_b0")]
    with Pool(min(len(jobs), int(os.environ.get("STAT_PROCS", os.cpu_count() or 2)))) as pool:
        for sp, var, iv in pool.imap_unordered(_label_job, jobs):
            info["variants"].setdefault(var, {})[sp] = iv
            log(f"v2 labels r{a.round} {sp} {var}: coverage {iv['coverage_adapted']:.2f}, k_d {list(iv['k_d'].values())[:3]}")
    atomic_write_json(D / f"{a.tag}.json", info)


def _label_job(args):
    r, sp, var, tag = args
    D = tdir(r); R = dict(np.load(D / f"rollouts_{sp}.npz"))
    Wk, bm = {"model": (R["world"], "est"), "prior": (R["centre"], "est"), "prior_b0": (R["centre"], "zero")}[var]
    iv = {}
    L = label_split(sp, Wk, R["centre"], R["sig"], bm, iv)          # the identical code path for every variant
    tmp = D / f"{tag}_{sp}_{var}.tmp.npz"; np.savez(tmp, **L); os.replace(tmp, D / f"{tag}_{sp}_{var}.npz")
    return sp, var, iv[sp]


# ======================================================================= curriculum for train_v2.py
def cmd_curriculum(a):
    D = tdir(a.round); rows = {k: [] for k in ("split", "idx", "key", "p0", "s2c", "w2", "sst_c")}
    splits = ("test1", "test2") if a.arm == "F" else ("test1",)
    R_all = {}
    for si, sp in enumerate(SPLITS):
        if sp not in splits:
            continue
        L = dict(np.load(D / f"labels_{sp}_model.npz")); R = dict(np.load(D / f"rollouts_{sp}.npz")); R_all[sp] = R
        fr = load_frames(sp); pr = load_prior(sp)
        lab = L["labelled"]; ii = np.flatnonzero(lab)
        p0 = world_to_crop(L["t"][ii], pr["C"][ii], pr["ex"][ii], pr["ey"][ii])
        ex, ey = pr["ex"][ii], pr["ey"][ii]
        Pc = L["P"][ii]
        s2c = np.stack([np.einsum("ni,nij,nj->n", ex, Pc, ex), np.einsum("ni,nij,nj->n", ey, Pc, ey),
                        np.einsum("ni,nij,nj->n", ex, Pc, ey)], 1)                     # crop-axis covariance (xx, yy, xy)
        sst = R["sig0_crop"][ii] ** 2                                                  # student variance (crop axes) at labelling
        w2 = sst / (sst + s2c[:, :2])
        rows["split"].append(np.full(len(ii), si)); rows["idx"].append(ii); rows["key"].append(fr["key"][ii]); rows["p0"].append(p0)
        rows["s2c"].append(s2c); rows["w2"].append(w2); rows["sst_c"].append(sst)
    C = {k: np.concatenate(v) for k, v in rows.items()}
    N = len(C["idx"])
    bad = []
    for si, sp in enumerate(SPLITS):
        if (C["split"] == si).any():
            hk = set(map(str, load_frames(sp)["key"][np.load(V2 / f"holdout_{sp}.npy")]))
            bad += sorted(set(map(str, C["key"][C["split"] == si])) & hk)
    if bad:
        fail("v2_isolation", f"{len(bad)} held-out frames in the curriculum, e.g. {bad[:3]}")
    C.update({"rank": np.arange(N), "n_round": np.full(8, N), "ok": np.ones(N, bool), "smooth_sigma": np.sqrt(np.maximum(C["s2c"][:, :2], 0)),
              "w": np.ones(N)})
    out = D / f"curriculum_{a.arm}.npz"; np.savez(out, **C)
    atomic_write_json(out.with_suffix(".json"), {"n": N, "per_split": {sp: int((C["split"] == i).sum()) for i, sp in enumerate(SPLITS)},
                                                 "w2_median": [float(np.median(C["w2"][:, 0])), float(np.median(C["w2"][:, 1]))],
                                                 "s_lon_median_m": float(np.median(np.sqrt(C["s2c"][:, 0])))})
    log(f"v2 curriculum r{a.round} {a.arm}: {N} target rows")


# ======================================================================= diagnostics + T0 gate (GT, scoring)
def cmd_diag(a):
    from v_frames import load_gt
    D = tdir(a.round); out = {"round": a.round, "splits": {}}
    for sp in SPLITS:
        if not (D / f"labels_{sp}_model.npz").exists():
            continue
        fr = load_frames(sp); cam = load_gt(sp, "eval")["cam"]; f, r = fwd_right(fr["h"])
        R = dict(np.load(D / f"rollouts_{sp}.npz"))
        Ls = {v: dict(np.load(D / f"labels_{sp}_{v}.npz")) for v in ("model", "prior", "prior_b0")}
        lon = lambda X: ((X - cam) * f).sum(1); lat = lambda X: ((X - cam) * r).sum(1)
        e0 = lon(R["world"][0])
        mode = np.median((R["world"] * f[None]).sum(-1), 0)[:, None] * f + np.median((R["world"] * r[None]).sum(-1), 0)[:, None] * r
        L = Ls["model"]; lab = L["labelled"]; hold = L["hold"]
        el = lon(L["t"]); ea = lat(L["t"])

        def st(e, m):
            ae = np.abs(e[m]) if m.any() else np.array([np.nan])
            return {"n": int(m.sum()), "mae": float(np.nanmean(ae)), "median": float(np.nanmedian(ae)),
                    "r1": float((ae <= 1).mean() * 100), "r5": float((ae <= 5).mean() * 100)}
        lp = Ls["prior_b0"]; both = lab & lp["labelled"]
        mc = float(np.abs(lon(lp["t"])[both]).mean() - np.abs(el[both]).mean()) if both.any() else None
        hi = hold & np.all(np.isfinite(L["t"]), 1)
        out["splits"][sp] = {
            "coverage_adapted": float(lab[~hold].mean()), "label_lon": st(el, lab), "label_lat": st(ea, lab),
            "student_r0_lon_same_frames": st(e0, lab), "student_r0_lon_all": st(e0, np.ones(len(e0), bool)),
            "kmode_lon_all": st(lon(mode), np.ones(len(e0), bool)), "kmode_lon_same_frames": st(lon(mode), lab),
            "held_out_interpolation_lon": st(el, hi), "prior_b0_label_lon": st(lon(lp["t"]), lp["labelled"]),
            "prior_deprior_coverage": float(Ls["prior"]["labelled"][~hold].mean()), "MC_m": mc,
            "beta_lon_raw_quantiles": [float(np.quantile(L["bl_raw"], q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)],
            "beta_lon_quantiles": [float(np.quantile(L["bl"], q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)],
            "frac_no_unary": float(L["no_unary"].mean()), "label_s_lon_median_m": float(np.nanmedian(np.sqrt(np.einsum("ni,nij,nj->n", f, L["P"], f))[lab])) if lab.any() else None}
    t1 = out["splits"].get("test1")
    if t1 and a.round == 0:
        lm = t1["label_lon"]["mae"]; sm = t1["student_r0_lon_same_frames"]["mae"]
        crit = {"label_lon<=0.45": lm <= 0.45, "label_lon<=0.70*student": lm <= 0.70 * sm, "coverage>=0.70": t1["coverage_adapted"] >= 0.70,
                "MC>=0.3": (t1["MC_m"] or -1) >= 0.3}
        out["T0_gate"] = {"label_lon_mae": lm, "student_same_frames": sm, "ratio": lm / sm if sm else None, "coverage": t1["coverage_adapted"],
                          "MC_m": t1["MC_m"], "criteria": crit, "pass": all(crit.values())}
        log(f"T0 gate: label lon {lm:.3f} m (student {sm:.3f}), coverage {t1['coverage_adapted']:.2f}, MC {t1['MC_m']} -> "
            f"{'PASS' if out['T0_gate']['pass'] else 'FAIL'}")
    atomic_write_json(D / "diag.json", out)
    if a.round == 0 and out.get("T0_gate") and not out["T0_gate"]["pass"] and not SMOKE:
        sys.exit(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "rollouts", "labels", "curriculum", "diag"))
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--tag", default="labels")
    ap.add_argument("--arm", default="F", choices=("F", "Ft1"))
    ap.add_argument("--name", default="", help="teacher directory name (default: teacher_r<R>; Ft1 relabels: --name Ft1)")
    a = ap.parse_args()
    NAME["v"] = a.name
    {"prep": cmd_prep, "rollouts": cmd_rollouts, "labels": cmd_labels, "curriculum": cmd_curriculum, "diag": cmd_diag}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
