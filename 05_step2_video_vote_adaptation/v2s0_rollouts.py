#!/usr/bin/env python3
"""V2-S0 Part A (GPU): K rollouts of the stage-A student per frame (no training, no GT).

    python v2s0_rollouts.py [--k 8] [--splits sval,test1,test2]

Models:
- stage A: the V1-main / V1b aniso student, polar head + sigma_lon / sigma_lat;
- best.pth: rollout 0 only, as a reference.

Rollout 0 (r = 0): the fixed deployment crop (Tier-1 cache), no photometrics, IRS a0.5 N10 R5 seed 0. This is
teachers_infer.run_pass, i.e. exactly the single-frame evaluation path; stage A and best.pth run in one pass.

Rollout r = 1..K-1:
- an independent protocol crop: gsx, gsy ~ U(-1, 1) (x 20 m) and theta ~ U(-1, 1) (x 10 deg), drawn from
  default_rng([20261121, r, i]);
- rendered with the exact official PIL ops from the satellite tile (v_cache.render) in the DataLoader workers;
- the official weak photometrics of the training transform (parameters drawn per (r, frame) with the official
  transform objects' RNG calls, applied on the GPU, gpu_aug);
- the ground image from the Tier-0 cache with its own photometric draw;
- IRS a0.5 N10 R5 with IRS seed r.

Stored per rollout, all GT-free:
- the converged position in world coordinates: the crop prediction is mapped into the fixed crop with
  v1d_lib.to_fixed_crop (relative crop geometry only), then to world with the GPS prior;
- sigma_lon, sigma_lat in the frame's heading axes (the crop-axis variances rotated by the crop's theta);
- the crop parameters.

Output: OUT/rollouts/rollouts_<split>.npz with
- world (K, N, 2), sig (K, N, 2) [lon, lat], params (K, N, 3);
- pred0_stageA / pred0_best (N, 2) fixed-crop metres, sig0_stageA (N, 2) crop axes, world0_best (N, 2);
plus rollouts_<split>.json (throughput per rollout).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from v_common import OUT, SMOKE, atomic_write_json, log, read_json
from v_frames import crop_axes, crop_to_world, fwd_right, load_frames, load_prior

SPLITS = ("sval", "test1", "test2")
SEED = 20261121
DEV = "cuda"
CAP_H = float(os.environ.get("V2S0_CAP_H", 2.0))


def draw_params(n, r):
    P = np.empty((n, 3))
    for i in range(n):
        P[i] = np.random.default_rng([SEED, r, i]).uniform(-1, 1, 3)
    return P


def heading_sigma(sig_crop, h, theta):
    """sig_crop (N,2) std along the crop axes -> (N,2) std along (fwd, right) of the heading."""
    ex, ey = crop_axes(h, theta); f, r = fwd_right(h)
    v = lambda u: sig_crop[:, 0] ** 2 * (ex * u).sum(1) ** 2 + sig_crop[:, 1] ** 2 * (ey * u).sum(1) ** 2
    return np.sqrt(np.stack([v(f), v(r)], 1))


def rollout(model, split, r, P, batch=48, workers=None):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from aniso_head import M, irs
    from gpu_aug import apply, draw_params as draw_photo
    from train_v import official_tfs
    from v_cache import SHAPES, cache_path, render
    from v_common import eval_mode
    fr = load_frames(split); n = len(fr["key"])
    workers = int(os.environ.get("RENDER_WORKERS", max(1, (os.cpu_count() or 4) - 1))) if workers is None else workers

    class S(Dataset):
        def __init__(self):
            self.g = None; self.tf = official_tfs(True)

        def __len__(self):
            return n

        def __getitem__(self, i):
            if self.g is None:
                self.g = np.memmap(cache_path("ground", split), dtype=np.uint8, mode="r", shape=(n, *SHAPES["ground"]))
            crop = render("crop", str(fr["key"][i]), float(P[i, 0]), float(P[i, 1]), float(P[i, 2]), float(fr["h"][i]))
            torch.manual_seed(1000003 * r + i)
            ps, pg = draw_photo(self.tf[0]), draw_photo(self.tf[1])
            u8 = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).contiguous()
            return u8(crop), u8(self.g[i]), ps, pg, i

    feats = torch.empty(n, 128, device=DEV)
    bench = torch.backends.cudnn.benchmark; torch.backends.cudnn.benchmark = False
    t0 = time.time(); tw = 0.0
    with torch.no_grad(), eval_mode(model):
        it = iter(DataLoader(S(), batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True, prefetch_factor=4))
        while True:
            tq = time.time()
            try:
                sat, grd, ps, pg, j = next(it)
            except StopIteration:
                break
            tw += time.time() - tq
            # pad the last batch to the fixed shape (one cuDNN plan per pass)
            k = sat.shape[0]
            if k < batch:
                pad = lambda x: torch.cat([x, x[-1:].expand(batch - k, *x.shape[1:])], 0)
                sat, grd, ps, pg = pad(sat), pad(grd), pad(ps), pad(pg)
            s_ = apply(sat.to(DEV, non_blocking=True), ps); g_ = apply(grd.to(DEV, non_blocking=True), pg)
            feats[j.to(DEV)] = model.encode(s_, g_)[:k]
        q, lvx, lvy = irs(model, feats, seed=r, N=10, R=5)
        pred = (q.mean(1) * M).cpu().numpy().astype(np.float64)
        sig = torch.stack((lvx.exp(), lvy.exp()), -1).mean(1).sqrt().cpu().numpy().astype(np.float64)
    torch.backends.cudnn.benchmark = bench
    dt = time.time() - t0
    return pred, sig, {"frames": n, "sec": dt, "frames_per_s": n / max(dt, 1e-9), "loader_wait_share": tw / max(dt, 1e-9),
                       "workers": workers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2 if SMOKE else 8)
    ap.add_argument("--splits", default=",".join(SPLITS))
    a = ap.parse_args()
    import torch
    from aniso_head import build_student
    from teachers_infer import run_pass
    from v1d_lib import to_fixed_crop
    from v_common import set_torch_flags
    set_torch_flags()
    dec = read_json(OUT / "stageA" / "decision.json")
    ms, _ = build_student(dec["selected_ckpt"], "aniso", reinit=False); ms = ms.to(DEV).eval()
    mb, _ = build_student(os.environ["BEST_CKPT"], "orig", reinit=False); mb = mb.to(DEV).eval()
    (OUT / "rollouts").mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    for sp in a.splits.split(","):
        outp = OUT / "rollouts" / f"rollouts_{sp}.npz"; meta_p = OUT / "rollouts" / f"rollouts_{sp}.json"
        meta = read_json(meta_p)
        if outp.exists() and meta and meta.get("k") == a.k and meta.get("complete"):
            log(f"rollouts {sp}: present"); continue
        fr = load_frames(sp); pr = load_prior(sp); n = len(fr["key"]); h = fr["h"]
        fixed = (fr["gsx"], fr["gsy"], fr["theta"])
        t0 = time.time()
        res, st = run_pass({"stageA": (ms, "aniso"), "best": (mb, "orig")}, sp, None, seeds=(0,))
        th0 = {"frames": n, "sec": time.time() - t0, "models": 2}
        world = np.empty((a.k, n, 2)); sig = np.empty((a.k, n, 2)); params = np.empty((a.k, n, 3))
        params[0] = np.stack(fixed, 1)
        world[0] = crop_to_world(res["stageA"]["pred"], pr["C"], pr["ex"], pr["ey"])
        sig[0] = heading_sigma(res["stageA"]["sig"], h, fr["theta"])
        thr = [th0]
        for r in range(1, a.k):
            P = draw_params(n, r); params[r] = P
            p_crop, s_crop, t = rollout(ms, sp, r, P)
            p_fix = to_fixed_crop(p_crop, h, (P[:, 0], P[:, 1], P[:, 2]), fixed)
            world[r] = crop_to_world(p_fix, pr["C"], pr["ex"], pr["ey"])
            sig[r] = heading_sigma(s_crop, h, P[:, 2])
            thr.append(t)
            log(f"rollout {sp} r{r}: {t['frames_per_s']:.0f} frames/s, loader wait {100 * t['loader_wait_share']:.0f} %")
            if r == 1 and not SMOKE and os.environ.get("V2S0_IGNORE_CAP") != "1":
                ntot = sum(len(load_frames(x)["key"]) for x in a.splits.split(","))
                proj_h = ntot * (a.k - 1) / max(t["frames_per_s"], 1e-9) / 3600 + 0.1
                log(f"projection Part A: {proj_h:.2f} h on {gpu} (cap {CAP_H} h)")
                if proj_h > CAP_H:
                    log(f"STOP: projected {proj_h:.2f} h > cap {CAP_H} h (set V2S0_IGNORE_CAP=1 to run anyway)"); sys.exit(3)
        tmp = outp.with_name(outp.stem + ".tmp.npz")
        np.savez(tmp, world=world, sig=sig, params=params, pred0_stageA=res["stageA"]["pred"], sig0_stageA=res["stageA"]["sig"],
                 pred0_best=res["best"]["pred"], world0_best=crop_to_world(res["best"]["pred"], pr["C"], pr["ex"], pr["ey"]),
                 n1_stageA=res["stageA"]["n1"], n1_best=res["best"]["n1"])
        os.replace(tmp, outp)
        atomic_write_json(meta_p, {"k": a.k, "complete": True, "n": n, "gpu": gpu, "throughput": thr, "seed": SEED,
                                   "stageA_ckpt": dec["selected_ckpt"], "best_ckpt": os.environ["BEST_CKPT"]})
        log(f"rollouts {sp}: {n} frames x {a.k} in {sum(x['sec'] for x in thr):.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
