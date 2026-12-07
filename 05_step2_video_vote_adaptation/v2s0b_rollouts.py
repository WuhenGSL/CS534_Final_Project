#!/usr/bin/env python3
"""V2-S0b Part A (GPU, run with V1_HIDE_GT=1): leak-free rollouts around the deployment prior + teacher re-inference.

    V1_HIDE_GT=1 python v2s0b_rollouts.py [--regimes ind,corr0,corr1,corr2] [--k 8]

Per split (sval, test1, test2) and prior regime (v2s0b_priors.py):
- Rollout 0 is the deployment crop of the regime, rendered with the exact official PIL ops (v1d_lib.make_virtual, a
  virtual split). teachers_infer.run_pass then runs:
  - the stage-A student: pred = IRS seed 0, pred_mean = seeds 0-2, sig;
  - for regimes ind / corr0 also teacher (b) D1-A1 (main, std_u) and teacher (c) O2 (pred_mean, on the OSM raster
    rendered with the same prior).
- Rollouts k = 1..K-1 are crops centred at prior_i + delta_k, never around the true position:
  - delta_k ~ U(-5, 5) m per axis of the deployment crop;
  - rotation = prior rotation + U(-3, 3) deg;
  - draws from default_rng([20261122, split, regime, k]).
  - The crop parameters follow GT-free from the prior's parameters:
    gsx' = gsx + (delta . fwd) / 20, gsy' = gsy - (delta . right) / 20, theta' = theta + u * 3 / 10.
  - Rendering, photometrics and IRS (seed k) as in V2-S0 (v2s0_rollouts.rollout).
- Every prediction is mapped into the deployment crop (v1d_lib.to_fixed_crop, relative geometry), then to world with the
  regime's prior. The crop centre of every rollout is stored too (the prior-only control).
- K = 8 for ind and corr0; K = 1 for corr1 and corr2.

Output OUT/rollouts/rollouts_<split>_<regime>.npz:
- world (K, N, 2), sig (K, N, 2) heading axes, params (K, N, 3), centre (K, N, 2) world;
- teachers in deployment-crop metres: a_pred, a_mean, a_sig (crop axes) and, for ind / corr0, b_main, b_std_u, c_mean.
Plus rollouts_<split>_<regime>.json with throughput and the max |crop centre - prior centre| over all rollouts.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from v_common import OUT, SMOKE, atomic_write_json, log, read_json
from v_frames import ROT_DEG, crop_to_world, fwd_right, load_frames

SPLITS = ("sval", "test1", "test2")
REGIMES = ("ind", "corr0", "corr1", "corr2")
TEACHERS = ("ind", "corr0")
DEV = "cuda"
DELTA_M, DELTA_DEG = 5.0, 3.0
M_NORM = 20.0
CAP_H = float(os.environ.get("V2S0B_CAP_H", 4.0))


def load_regime(sp, reg):
    z = np.load(OUT / "priors" / f"prior_{sp}_{reg}.npz")
    return {k: z[k] for k in z.files}


def rollout_params(P0, h, sp, reg, k):
    si, ri = SPLITS.index(sp), REGIMES.index(reg)
    rng = np.random.default_rng([20261122, si, ri, k]); n = len(h)
    dx, dy = rng.uniform(-DELTA_M, DELTA_M, n), rng.uniform(-DELTA_M, DELTA_M, n); dr = rng.uniform(-DELTA_DEG, DELTA_DEG, n)
    from v_frames import crop_axes
    ex, ey = crop_axes(h, P0[:, 2]); f, r = fwd_right(h)
    dw = dx[:, None] * ex + dy[:, None] * ey
    return np.stack([P0[:, 0] + (dw * f).sum(1) / M_NORM, P0[:, 1] - (dw * r).sum(1) / M_NORM, P0[:, 2] + dr / ROT_DEG], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--k", type=int, default=2 if SMOKE else 8)
    ap.add_argument("--splits", default=",".join(SPLITS))
    a = ap.parse_args()
    import torch
    from aniso_head import build_student
    from teachers_infer import run_pass
    from v1d_lib import drop_virtual, make_virtual, to_fixed_crop
    from v2s0_rollouts import heading_sigma, rollout
    from v_common import set_torch_flags
    from v_specs import builders
    set_torch_flags()
    dec = read_json(OUT / "stageA" / "decision.json")
    ms, _ = build_student(dec["selected_ckpt"], "aniso", reinit=False); ms = ms.to(DEV).eval()
    B = builders()
    t_start = time.time(); done_frames = 0
    tot_frames = sum(len(load_frames(s)["key"]) * (a.k if r in TEACHERS else 1) for s in a.splits.split(",") for r in a.regimes.split(","))
    (OUT / "rollouts").mkdir(parents=True, exist_ok=True)
    for sp in a.splits.split(","):
        fr = load_frames(sp); n = len(fr["key"]); h = fr["h"]
        for reg in a.regimes.split(","):
            K = a.k if reg in TEACHERS else 1
            outp = OUT / "rollouts" / f"rollouts_{sp}_{reg}.npz"; mp = OUT / "rollouts" / f"rollouts_{sp}_{reg}.json"
            meta = read_json(mp)
            if outp.exists() and meta and meta.get("complete") and meta.get("k") == K:
                log(f"rollouts {sp} {reg}: present"); done_frames += n * K; continue
            G = load_regime(sp, reg); P0 = np.stack([G["gsx"], G["gsy"], G["theta"]], 1)
            vs = f"{sp}_{reg}"
            kinds = ("crop", "osm") if reg in TEACHERS else ("crop",)
            t0 = time.time()
            make_virtual(vs, np.arange(n), P0[:, 0], P0[:, 1], P0[:, 2], kinds=kinds, base=sp)
            t_render = time.time() - t0
            specs = {"stageA": (ms, "aniso")}
            if reg in TEACHERS:
                specs["A1"] = (B["A1"][0]().to(DEV).eval(), "dense"); specs["O2"] = (B["O2"][0]().to(DEV).eval(), "osm")
            t1 = time.time()
            res, st = run_pass(specs, vs, None, seeds=(0, 1, 2))
            t_inf = time.time() - t1
            for k_ in ("A1", "O2"):
                specs.pop(k_, None)
            torch.cuda.empty_cache()
            drop_virtual(vs)
            world = np.empty((K, n, 2)); sig = np.empty((K, n, 2)); params = np.empty((K, n, 3)); cen = np.empty((K, n, 2))
            params[0] = P0
            world[0] = crop_to_world(res["stageA"]["pred"], G["C"], G["ex"], G["ey"])
            sig[0] = heading_sigma(res["stageA"]["sig"], h, P0[:, 2]); cen[0] = G["C"]
            thr = [{"render_s": t_render, "infer_s": t_inf, "models": list(specs) + (["A1", "O2"] if reg in TEACHERS else [])}]
            for k in range(1, K):
                Pk = rollout_params(P0, h, sp, reg, k); params[k] = Pk
                pc, sc, t = rollout(ms, sp, k, Pk)
                Pk3 = (Pk[:, 0], Pk[:, 1], Pk[:, 2]); P03 = (P0[:, 0], P0[:, 1], P0[:, 2])
                world[k] = crop_to_world(to_fixed_crop(pc, h, Pk3, P03), G["C"], G["ex"], G["ey"])
                cen[k] = crop_to_world(to_fixed_crop(np.zeros((n, 2)), h, Pk3, P03), G["C"], G["ex"], G["ey"])
                sig[k] = heading_sigma(sc, h, Pk[:, 2]); thr.append(t)
                done_frames += n
                el = (time.time() - t_start) / 3600; proj = el / max(done_frames, 1) * tot_frames
                log(f"rollout {sp} {reg} k{k}: {t['frames_per_s']:.0f} frames/s, loader wait {100 * t['loader_wait_share']:.0f} %; "
                    f"projection Part A {proj:.2f} h (cap {CAP_H})")
                if not SMOKE and proj > CAP_H and os.environ.get("V2S0B_IGNORE_CAP") != "1":
                    log(f"STOP: projected {proj:.2f} h > cap {CAP_H} h (drop corr1/corr2 first: --regimes ind,corr0)"); sys.exit(3)
            done_frames += n
            dmax = float(np.max(np.linalg.norm(cen - G["C"][None], axis=-1)))
            arr = {"world": world, "sig": sig, "params": params, "centre": cen, "a_pred": res["stageA"]["pred"],
                   "a_mean": res["stageA"]["pred_mean"], "a_sig": res["stageA"]["sig"]}
            if reg in TEACHERS:
                arr.update(b_main=res["A1"]["main"], b_std_u=res["A1"]["std_u"], c_mean=res["O2"]["pred_mean"])
            tmp = outp.with_name(outp.stem + ".tmp.npz"); np.savez(tmp, **arr); os.replace(tmp, outp)
            atomic_write_json(mp, {"k": K, "complete": True, "n": n, "gpu": torch.cuda.get_device_name(0), "throughput": thr,
                                   "max_centre_minus_prior_m": dmax, "delta_m": DELTA_M, "delta_deg": DELTA_DEG,
                                   "infer_stats": st if isinstance(st, dict) else None})
            log(f"rollouts {sp} {reg}: {n} frames x {K} (render {t_render:.0f} s, teachers {t_inf:.0f} s), max |centre - prior| {dmax:.2f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
