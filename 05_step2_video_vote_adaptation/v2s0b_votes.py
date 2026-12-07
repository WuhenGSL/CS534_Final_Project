#!/usr/bin/env python3
"""V2-S0b Part B (CPU, GT-free, run with V1_HIDE_GT=1): votes, M-fusion and their prior-only controls.

    V1_HIDE_GT=1 python v2s0b_votes.py [--odo all|ideal] [--tag votes] [--splits ...] [--regimes ...]

Inputs (no GT):
- rollouts (v2s0b_rollouts.py);
- the regime priors;
- full-drive odometry (odo_full_<split>.npz): one chain per drive, OXTS links compounded across skipped raw frames.

Per (split, regime, odometry variant) and per input variant:
- 'model': rollout predictions and teachers;
- 'prior': the PRIOR-ONLY control. The same function runs with every model position replaced by its crop centre:
  rollout k -> centre of crop k; teachers a, b, c -> the deployment crop centre (0, 0 in crop metres).
  The sigma inputs (student sigma, dense std) and every other input are unchanged, so the difference measures the
  information in the predicted positions.

Rollout sets:
- K8: all 8 rollouts (regimes ind / corr0);
- K1: rollout 0 only (every regime).
Windows: travelled distance D in {5, 10, 20, 50, 100} m and the whole chain C.
- V-PG / M-fusion use the exact whole chain.
- V-med / V-GM use at most TCAP = 600 frames per side, logged.

Aggregators (LOO unless _self):
- Vmed, Vgm, Vpg, Vmed_self, Vpg_self: as V2-S0 (v2s0_votes functions), on full-drive chains;
- M: the V1 pose graph with frame i as a zero-information node.
  - Unaries fuse_trajectory.unaries(a, b, c, s, k): the median of the three teachers, V1 sigma rules (sigma_lon =
    min(max(3, k s, spread_lon), 25), sigma_lat = max(1, spread_lat)), s = the stage-A decision's scale.
  - Teacher a = the rollout mode of the set (K8 / K1); b = D1-A1 main; c = O2 mean.
  - k per drive by V1's LOO rule (median ratio 0.67; drives < 100 frames pooled), made robust to a non-monotonic
    ratio (calib_first_crossing). The prior-only control uses the model variant's k.
  - Geman-McClure weights from the full-chain fuse, then the exact windowed LOO predictive (v2s0_votes.windowed_pg).
  - M_self = the posterior with frame i's unary.

Odometry variants: ideal OXTS and VO-grade (1 % / 0.5 % / 0.001 rad/m), seeds 0-4 (smoke 0-1).

Output OUT/votes/<tag>_<split>_<regime>_<model|prior>.npz:
- arrays "<set>__<agg>__<win>__<odo>" with columns (lon, lat, s_lon, consensus, n_votes) in i's heading axes
  (label world = lon f + lat r);
- per-frame arrays of the ideal K8 / K1 sets.
Plus a .json with k per drive, chain info, checks (LOO violations, dense-LOO equivalence) and the sha256 of the
aggregation code (identical for model / prior: same code path).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

import v2s0_votes as V
from v_common import OUT, SMOKE, atomic_write_json, fail, log, read_json
from v_frames import crop_to_world, fwd_right, load_frames, world_to_crop

SPLITS = ("sval", "test1", "test2")
REGIMES = ("ind", "corr0", "corr1", "corr2")
TEACHERS = ("ind", "corr0")
D_WIN = (5, 10, 20, 50, 100)
VO_SEEDS = (0, 1, 2, 3, 4)


def load_odo_full(sp):
    z = np.load(OUT / "frames" / f"odo_full_{sp}.npz")
    return {k: z[k] for k in z.files}


def calib_first_crossing(ratio, lo=0.05, hi=10.0, n_grid=13, n_bisect=6):
    """V1's rule (median LOO ratio = 0.67) made robust to a non-monotonic ratio(k).
    With large k the Geman-McClure IRLS can collapse (all lon weights -> 0), so the ratio rises again. This scans a log
    grid, takes the first k where ratio <= 0.67, then bisects inside that bracket. When ratio(k) is monotonic, it equals
    V1's bisection."""
    import fuse_trajectory as FT
    ks = np.exp(np.linspace(math.log(lo), math.log(hi), n_grid)); rs = []
    for k in ks:
        rs.append(ratio(k))
        if rs[-1] <= FT.TARGET_RATIO:
            break
    if rs[0] <= FT.TARGET_RATIO:
        return lo, "floor_dominated"
    if rs[-1] > FT.TARGET_RATIO:
        j = int(np.argmin(rs))
        return float(ks[j]), "no_crossing (k at min ratio)"
    A, Bk = math.log(ks[len(rs) - 2]), math.log(ks[len(rs) - 1])
    for _ in range(n_bisect):
        m = 0.5 * (A + Bk)
        if ratio(math.exp(m)) > FT.TARGET_RATIO:
            A = m
        else:
            Bk = m
    mono = all(x >= y for x, y in zip(rs[:-1], rs[1:]))
    return math.exp(0.5 * (A + Bk)), "ok" if mono else "ok (first crossing)"


def calib_pg(pf, odo2, idx):
    import fuse_trajectory as FT

    def ratio(k):
        F, sl, _ = V.pg_fuse(pf, k, odo2, idx)
        return FT.loo_ratio(F, sl, idx)
    return calib_first_crossing(ratio)


def calib_m(Pa, Pb, Pc, s_scale, prior, odo2, idx):
    import fuse_trajectory as FT

    def ratio(k):
        z, sl, sa, _ = FT.unaries(Pa, Pb, Pc, s_scale, k)
        return FT.loo_ratio(FT.fuse(z, sl, sa, prior, odo2, idx), sl, idx)
    return calib_first_crossing(ratio)


def chains_from(nxt):
    N = len(nxt); has_prev = np.zeros(N, bool); has_prev[nxt[nxt >= 0]] = True
    out = []
    for st in np.flatnonzero(~has_prev):
        ch = [st]
        while nxt[ch[-1]] >= 0:
            ch.append(nxt[ch[-1]])
        out.append(np.array(ch, np.int64))
    return out


def bounds(s, kind, w, cap):
    n = len(s); idx = np.arange(n)
    if kind == "D":
        a = np.searchsorted(s, s - w, "left"); b = np.searchsorted(s, s + w, "right") - 1
    else:
        a = np.zeros(n, np.int64); b = np.full(n, n - 1)
    if cap is None:
        return a, b, 0
    tr = int(((idx - a) > cap).sum() + ((b - idx) > cap).sum())
    return np.maximum(a, idx - cap), np.minimum(b, idx + cap), tr


def pg_label(mu, P, f, r, V_, ok, T, nv_mask=None):
    lab_lon = (mu * f).sum(1); lab_lat = (mu * r).sum(1)
    s_lon = np.sqrt(np.einsum("ni,nij,nj->n", f, P, f))
    nb = ok & (np.arange(-T, T + 1)[None] != 0)
    cons = V.consensus_of(V_, nb, f, lab_lon); nv = nb.sum(1)
    out = np.stack([lab_lon, lab_lat, s_lon, cons, nv.astype(np.float64)], 1)
    out[nv < V.MIN_VOTES, :4] = np.nan
    return out


def add_self(mu, P, Rinv_i, z_i):
    hv = np.all(np.isfinite(mu), 1)
    mu2, P2 = mu.copy(), P.copy()
    if hv.any():
        Ip = V.inv2v(P[hv]); P2[hv] = V.inv2v(Ip + Rinv_i[hv]); mu2[hv] = V.mv(P2[hv], V.mv(Ip, mu[hv]) + V.mv(Rinv_i[hv], z_i[hv]))
    no = ~hv
    if no.any():
        P2[no] = V.inv2v(Rinv_i[no]); mu2[no] = z_i[no]
    return mu2, P2


def aggregate(sets, chains, delta, h, prior, mterms, dense_check, odo2, drv, info, k_fixed=None):
    """The single aggregation code path used for model and prior-only inputs.
    sets: {name: (world (K,N,2), sig (K,N,2))}; mterms: None or (P_b, P_c, s) crop metres for M-fusion."""
    import fuse_trajectory as FT
    N = len(h); f, r = fwd_right(h); out = {}; per = {}
    dense_left = 1500 if dense_check else 0; dense_dev = 0.0; n_dense = 0; loo_bad = 0; trunc = 0
    for sname, (Wk, Sk) in sets.items():
        pf = V.per_frame({"world": Wk, "sig": Sk}, h)
        # V-PG: k per drive (pooled < 100), GM weights of the full-chain fusion
        k_of = {}; small = []
        for d in sorted(set(drv.tolist())):
            idx = np.flatnonzero(drv == d)
            if k_fixed is not None:
                k_of[d] = (k_fixed[sname]["pg"][d][0], "fixed = the model variant's k"); continue
            if len(idx) < 100:
                small.append(idx); continue
            k_of[d] = calib_pg(pf, odo2, idx)
        if small:
            idx = np.concatenate(small); kk = calib_pg(pf, odo2, idx)
            for d in set(drv[idx].tolist()):
                k_of[d] = (kk[0], kk[1] + " (pooled)")
        Wpg = np.ones((N, 2)); sl = np.empty(N); sa = np.empty(N)
        for d in sorted(set(drv.tolist())):
            idx = np.flatnonzero(drv == d)
            F, sld, sad = V.pg_fuse(pf, k_of[d][0], odo2, idx)
            Wpg[idx] = F["w"][idx]; sl[idx] = sld[idx]; sa[idx] = sad[idx]
        Rinv = V.inv2v(np.einsum("n,ni,nj->nij", sl ** 2 / np.maximum(Wpg[:, 0], 1e-6), f, f) +
                       np.einsum("n,ni,nj->nij", sa ** 2 / np.maximum(Wpg[:, 1], 1e-6), r, r))
        # M-fusion unaries (crop axes of the deployment prior)
        M = None
        if mterms is not None:
            Pa = world_to_crop(pf["mode"], prior["C"], prior["ex"], prior["ey"])
            Pb, Pc, s_scale = mterms
            kM = {}; smallM = []
            for d in sorted(set(drv.tolist())):
                idx = np.flatnonzero(drv == d)
                if k_fixed is not None:
                    kM[d] = (k_fixed[sname]["M"][d][0], "fixed = the model variant's k"); continue
                if len(idx) < 100:
                    smallM.append(idx); continue
                kM[d] = calib_m(Pa, Pb, Pc, s_scale, prior, odo2, idx)
            if smallM:
                idx = np.concatenate(smallM); kk = calib_m(Pa, Pb, Pc, s_scale, prior, odo2, idx)
                for d in set(drv[idx].tolist()):
                    kM[d] = (kk[0], kk[1] + " (pooled)")
            zc = np.empty((N, 2)); slM = np.empty(N); saM = np.empty(N); WM = np.ones((N, 2))
            for d in sorted(set(drv.tolist())):
                idx = np.flatnonzero(drv == d)
                z, sl_, sa_, _ = FT.unaries(Pa, Pb, Pc, s_scale, kM[d][0])
                F = FT.fuse(z, sl_, sa_, prior, odo2, idx)
                zc[idx] = z[idx]; slM[idx] = sl_[idx]; saM[idx] = sa_[idx]; WM[idx] = F["w"][idx]
            ex, ey = prior["ex"], prior["ey"]
            RinvM = V.inv2v(np.einsum("n,ni,nj->nij", slM ** 2 / np.maximum(WM[:, 0], 1e-6), ex, ex) +
                            np.einsum("n,ni,nj->nij", saM ** 2 / np.maximum(WM[:, 1], 1e-6), ey, ey))
            zw = crop_to_world(zc, prior["C"], ex, ey)
            M = (zw, RinvM, kM)
        aggs = ["Vmed", "Vgm", "Vpg", "Vmed_self", "Vpg_self"] + (["M", "M_self"] if M is not None else [])
        for ag in aggs:
            for win in [f"D{d}" for d in D_WIN] + ["C"]:
                out[f"{sname}|{ag}|{win}"] = np.full((N, 5), np.nan)
        for ch in chains:
            n = len(ch)
            dn = delta[ch[:-1]] if n > 1 else np.zeros((0, 2))
            o = np.zeros((n, 2)); o[1:] = np.cumsum(dn, 0)
            s = np.zeros(n); s[1:] = np.cumsum(np.linalg.norm(dn, axis=1))
            S2 = np.zeros(n); S2[1:] = np.cumsum((V.ODO_A + V.ODO_B * np.linalg.norm(dn, axis=1)) ** 2)
            dnext = np.zeros((n, 2)); dnext[:-1] = dn
            mode_c = pf["mode"][ch]; fc, rc = f[ch], r[ch]
            if n > 1 and n <= 400 and dense_left > 0:            # exact dense LOO check of the windowed solver
                mu, P, _, _ = V.windowed_pg(mode_c, Rinv[ch], dnext, s, np.zeros(n, np.int64), np.full(n, n - 1), near=False)
                dense_left -= n; o0 = mode_c[0]; order = np.arange(n)
                for i in range(n):
                    Rm = Rinv[ch].copy(); Rm[i] = 0.0
                    x, _ = FT.dense_ls(order, mode_c - o0, Rm, dnext)
                    dense_dev = max(dense_dev, float(np.abs(x[i] + o0 - mu[i]).max()))
                n_dense += 1
            for win in [f"D{d}" for d in D_WIN] + ["C"]:
                kind, w = ("D", float(win[1:])) if win != "C" else ("C", 0.0)
                a_c, b_c, tr = bounds(s, kind, w, V.TCAP); trunc += tr
                a_f, b_f, _ = bounds(s, kind, w, None)
                T = int(max(np.max(np.arange(n) - a_c), np.max(b_c - np.arange(n)), 1))
                pg_loo = V.windowed_pg(mode_c, Rinv[ch], dnext, s, a_f, b_f, near=True)[:2]
                m_loo = V.windowed_pg(M[0][ch], M[1][ch], dnext, s, a_f, b_f, near=True)[:2] if M is not None else None
                for self_vote in (False, True):
                    Vv, ok, Jc = V.vote_arrays(mode_c, o, s, a_c, b_c, self_vote, T)
                    if not self_vote:
                        loo_bad += int((ok & (Jc == np.arange(n)[:, None])).sum())
                    tag = "_self" if self_vote else ""
                    out[f"{sname}|Vmed{tag}|{win}"][ch] = V.agg_med_gm(Vv, ok, fc, rc, pf["sig_lon"][ch], pf["sig_lat"][ch], S2, Jc, gm=False)
                    if not self_vote:
                        out[f"{sname}|Vgm|{win}"][ch] = V.agg_med_gm(Vv, ok, fc, rc, pf["sig_lon"][ch], pf["sig_lat"][ch], S2, Jc, gm=True)
                    mu, P = pg_loo
                    if self_vote:
                        mu, P = add_self(mu, P, Rinv[ch], mode_c)
                    out[f"{sname}|Vpg{tag}|{win}"][ch] = pg_label(mu, P, fc, rc, Vv, ok, T)
                    if M is not None:
                        zw, RinvM, _ = M
                        VM, okM, _ = V.vote_arrays(zw[ch], o, s, a_c, b_c, self_vote, T)
                        mu, P = m_loo
                        if self_vote:
                            mu, P = add_self(mu, P, RinvM[ch], zw[ch])
                        out[f"{sname}|M{tag}|{win}"][ch] = pg_label(mu, P, fc, rc, VM, okM, T)
        info[sname] = {"k_pg": {d: list(v) for d, v in k_of.items()}, "k_M": {d: list(v) for d, v in M[2].items()} if M else None}
        info.setdefault("_k", {})[sname] = {"pg": k_of, "M": M[2] if M else None}
        per[sname] = {"mode": pf["mode"], "spread_lon": pf["spread_lon"], "spread_lat": pf["spread_lat"], "sig_lon": pf["sig_lon"],
                      "sig_lat": pf["sig_lat"]}
    info["checks"] = {"loo_violations": loo_bad, "dense_loo_max_abs_m": dense_dev, "n_dense_chains": n_dense, "window_truncations": trunc}
    return out, per


CODE_SHA = hashlib.sha256((inspect.getsource(aggregate) + inspect.getsource(calib_first_crossing) + inspect.getsource(V)).encode()).hexdigest()[:16]


def job(args):
    """One (split, regime, odometry variant): the model variant first, then the prior-only control through the same
    aggregate() call, with the model variant's k per drive (the sigma inputs stay identical; only positions differ)."""
    sp, reg, var, seed = args
    t0 = time.time()
    fr = load_frames(sp); h = fr["h"]; drv = fr["drive"]
    odo = load_odo_full(sp)
    chains = chains_from(odo["next"])
    delta = np.array(odo["delta"], np.float64)
    odo2 = {"seg": odo["seg"], "next": odo["next"], "delta": delta}
    if var != "ideal":
        from fusion_noise import noisy_deltas
        delta = noisy_deltas(odo2, V.VO[0], V.VO[1], np.random.default_rng(1000 + seed))
        odo2 = {"seg": odo["seg"], "next": odo["next"], "delta": delta}
    R = dict(np.load(OUT / "rollouts" / f"rollouts_{sp}_{reg}.npz"))
    G = dict(np.load(OUT / "priors" / f"prior_{sp}_{reg}.npz"))
    prior = {"C": G["C"], "ex": G["ex"], "ey": G["ey"]}
    res = {}; k_model = None
    for variant in ("model", "prior"):
        pos = R["world"] if variant == "model" else R["centre"]                 # the ONLY input difference
        sets = {"K1": (pos[:1], R["sig"][:1])}
        if pos.shape[0] > 1:
            sets[f"K{pos.shape[0]}"] = (pos, R["sig"])
        mterms = None
        if "b_main" in R:
            dec = read_json(OUT / "stageA" / "decision.json") or {}
            s_scale = R["a_sig"][:, 0] if dec.get("use_student_sigma") else R["b_std_u"]
            mterms = (R["b_main"], R["c_mean"], s_scale) if variant == "model" else \
                (np.zeros_like(R["b_main"]), np.zeros_like(R["c_mean"]), s_scale)
        info = {}
        out, per = aggregate(sets, chains, delta, h, prior, mterms, var == "ideal" and variant == "model", odo2, drv, info,
                             k_fixed=k_model)
        if variant == "model":
            k_model = info["_k"]
        info.pop("_k", None)
        info.update({"split": sp, "regime": reg, "odo": var, "variant": variant, "code_sha": CODE_SHA, "n_chains": len(chains),
                     "chain_len": sorted(map(len, chains))[::-1][:20], "sec": time.time() - t0})
        res[variant] = (out, per, info)
    return sp, reg, var, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--odo", default="all", choices=("all", "ideal"))
    ap.add_argument("--tag", default="votes")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("STAT_PROCS", os.cpu_count() or 4)))
    a = ap.parse_args()
    if os.environ.get("V1_HIDE_GT") != "1":
        log("warning: V1_HIDE_GT is not set (only allowed for the identity re-run)")
    seeds = VO_SEEDS[:2] if SMOKE else VO_SEEDS
    regs = [r for r in a.regimes.split(",") if (OUT / "rollouts" / f"rollouts_{a.splits.split(',')[0]}_{r}.npz").exists()]
    jobs = []
    for sp in a.splits.split(","):
        for reg in regs:
            jobs.append((sp, reg, "ideal", 0))
            if a.odo == "all":
                jobs += [(sp, reg, f"vo{s}", s) for s in seeds]
    jobs.sort(key=lambda j: (j[0] != "test2", j[0] != "test1"))       # longest first
    (OUT / "votes").mkdir(parents=True, exist_ok=True)
    acc = {}
    with Pool(min(a.procs, len(jobs)), maxtasksperchild=4) as pool:
        for sp, reg, var, res in pool.imap_unordered(job, jobs):
            for variant, (out, per, info) in res.items():
                key = (sp, reg, variant)
                A = acc.setdefault(key, {"cfg": {}, "info": {}, "per": None})
                A["cfg"].update({f"{k}|{var}": v for k, v in out.items()}); A["info"][var] = info
                if var == "ideal":
                    A["per"] = per
            log(f"votes {sp} {reg} {var}: {info['n_chains']} chains, dense-LOO {res['model'][2]['checks']['dense_loo_max_abs_m']:.1e} m, "
                f"{info['sec']:.0f} s")
    for (sp, reg, variant), A in acc.items():
        p = OUT / "votes" / f"{a.tag}_{sp}_{reg}_{variant}.npz"
        arrs = {k.replace("|", "__"): v.astype(np.float32) for k, v in A["cfg"].items()}
        for sname, d in (A["per"] or {}).items():
            arrs.update({f"per__{sname}__{k}": v for k, v in d.items()})
        tmp = p.with_name(p.stem + ".tmp.npz"); np.savez(tmp, **arrs); os.replace(tmp, p)
        h = hashlib.sha256()
        for k in sorted(A["cfg"]):
            h.update(k.encode()); h.update(np.ascontiguousarray(A["cfg"][k].astype(np.float32)).tobytes())
        atomic_write_json(p.with_suffix(".json"), {"configs": sorted(A["cfg"]), "info": A["info"], "sha256_votes": h.hexdigest(),
                                                   "hide_gt": os.environ.get("V1_HIDE_GT") == "1", "code_sha": CODE_SHA,
                                                   "params": {"D": D_WIN, "near_m": V.NEAR, "min_votes": V.MIN_VOTES, "tcap": V.TCAP,
                                                              "vo": V.VO, "vo_seeds": seeds}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
