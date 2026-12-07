"""V1d helpers: re-rendered protocol crops ("virtual splits"), protocol-noise draws, crop <-> world (GT-free relative
geometry), inference with official photometric augmentation, P1-H isolation record. NO fusion / odometry imports here
(baseline A1 asserts that fuse_trajectory / stage_b / v1c_fuse never enter its process).

Virtual split <vs>: OUT/frames/frames_<vs>.npz = test2 frame table with replaced (gsx, gsy, theta) on the rendered rows;
LOCAL crop_<vs>.u8 (+ osm_<vs>.u8) rendered with v_cache.render (= the official PIL ops, exactly as the test2 cache) for
the requested rows only; ground_<vs>.u8 = symlink to ground_test2.u8. teachers_infer.run_pass works on it unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from v_common import LOCAL, OUT, atomic_write_json, fail, log, read_json
from v_frames import crop_to_world, frames_path, load_frames, synth_prior, world_to_crop

DEV = "cuda"


# ---------------------------------------------------------------- virtual splits
def _params_hash(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def make_virtual(vs, idx, gsx, gsy, theta, kinds=("crop",), nproc=None, base="test2"):
    """gsx / gsy / theta: arrays over idx (normalised protocol values). Returns n (rows of the virtual table)."""
    from v_cache import SHAPES, _work, cache_path
    nproc = nproc or int(os.environ.get("CACHE_PROCS", os.cpu_count() or 4))
    fr = load_frames(base); n = len(fr["key"]); idx = np.asarray(idx)
    G = {k: np.array(fr[k], np.float64) for k in ("gsx", "gsy", "theta")}
    G["gsx"][idx], G["gsy"][idx], G["theta"][idx] = gsx, gsy, theta
    ph = _params_hash(idx, G["gsx"], G["gsy"], G["theta"]) + "_" + "_".join(kinds)
    meta_p = LOCAL / f"virtual_{vs}.json"; meta = read_json(meta_p)
    if meta and meta.get("hash") == ph and all(cache_path(k, vs).exists() for k in kinds):
        log(f"virtual split {vs}: present ({len(idx)} rows)"); return n
    fv = dict(fr); fv.update(G)
    fp = frames_path(vs); tmp = fp.with_name(fp.stem + ".tmp.npz")
    np.savez(tmp, **fv); os.replace(tmp, fp)
    gp = cache_path("ground", vs)
    if gp.is_symlink() or gp.exists():
        gp.unlink()
    os.symlink(cache_path("ground", base), gp)
    import time
    for kind in kinds:
        p = cache_path(kind, vs)
        np.memmap(p, dtype=np.uint8, mode="w+", shape=(n, *SHAPES[kind])).flush()
        rows = [(int(i), str(fr["key"][i]), float(G["gsx"][i]), float(G["gsy"][i]), float(G["theta"][i]), float(fr["h"][i])) for i in idx]
        chunks = [rows[s:s + 32] for s in range(0, len(rows), 32)]
        t0 = time.time()
        with Pool(nproc) as pool:
            for _ in pool.imap_unordered(_work, [(kind, vs, n, c) for c in chunks]):
                pass
        log(f"virtual split {vs}: {kind} {len(rows)} rows in {time.time() - t0:.0f} s ({len(rows) / max(time.time() - t0, 1e-9):.0f}/s, {nproc} procs)")
    atomic_write_json(meta_p, {"hash": ph, "n_rows": int(len(idx)), "kinds": list(kinds)})
    return n


def drop_virtual(vs):
    from v_cache import cache_path
    for k in ("crop", "osm", "ground"):
        p = cache_path(k, vs)
        if p.exists() or p.is_symlink():
            p.unlink()
    for p in (LOCAL / f"virtual_{vs}.json", frames_path(vs)):
        if p.exists():
            p.unlink()


# ---------------------------------------------------------------- geometry (relative: no GT position needed)
def rel_prior(h, gsx, gsy, theta):
    """Crop centre relative to the camera (C - cam) and axes; C' - C between two crops of one frame needs no GT."""
    return synth_prior(np.zeros((len(h), 2)), h, gsx, gsy, theta)


def to_fixed_crop(p_crop, h, crop_params, fixed_params):
    """Prediction p (crop metres) of a crop with crop_params = (gsx, gsy, theta) -> metres in the fixed test2 crop."""
    C1, ex1, ey1 = rel_prior(h, *crop_params)
    C0, ex0, ey0 = rel_prior(h, *fixed_params)
    return world_to_crop(crop_to_world(p_crop, C1, ex1, ey1), C0, ex0, ey0)


# ---------------------------------------------------------------- inference with official photometrics (A1 passes)
def infer_aug(model, vs, idx, seed, batch=48, workers=None):
    """IRS a0.5 N10 R5 (seed 0 starts) of an aniso / orig student on crops of virtual split vs, with the official
    photometric augmentation drawn per frame (torch RNG seeded by (seed, row)) and applied on the GPU (gpu_aug).
    Returns (len(idx), 2) crop metres."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from aniso_head import M, irs
    from gpu_aug import apply, draw_params
    from train_v import official_tfs
    from v_cache import SHAPES, cache_path
    from v_common import eval_mode
    workers = int(os.environ.get("INFER_WORKERS", 6)) if workers is None else workers
    n = len(load_frames(vs)["key"])

    class S(Dataset):
        def __init__(self):
            self.mm = None; self.tf = official_tfs(True)

        def __len__(self):
            return len(idx)

        def __getitem__(self, j):
            if self.mm is None:
                self.mm = {k: np.memmap(cache_path(k, vs), dtype=np.uint8, mode="r", shape=(n, *SHAPES[k])) for k in ("crop", "ground")}
            i = int(idx[j])
            torch.manual_seed(int(seed) * 1000003 + i)
            ps, pg = draw_params(self.tf[0]), draw_params(self.tf[1])
            u8 = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).contiguous()
            return u8(self.mm["crop"][i]), u8(self.mm["ground"][i]), ps, pg, j

    out = torch.empty(len(idx), 2)
    bench = torch.backends.cudnn.benchmark; torch.backends.cudnn.benchmark = False
    with torch.no_grad(), eval_mode(model):
        for sat, grd, ps, pg, j in DataLoader(S(), batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True):
            s_ = apply(sat.to(DEV, non_blocking=True), ps); g_ = apply(grd.to(DEV, non_blocking=True), pg)
            q, _, _ = irs(model, model.encode(s_, g_), seed=0, N=10, R=5)
            out[j] = (q.mean(1) * M).cpu()
    torch.backends.cudnn.benchmark = bench
    return out.numpy().astype(np.float64)


# ---------------------------------------------------------------- isolation (P1-H) without the fusion modules
def hold_mask():
    return np.load(OUT / "stageC" / "P1H" / "holdout_mask.npy")


def hold_keys():
    return {l.strip() for l in open(OUT / "stageC" / "P1H" / "holdout_keys.txt") if l.strip()}


def isolation_record(P, stage, **sets):
    hk = hold_keys(); rec = {"stage": stage}
    for nm, ks in sets.items():
        ks = set(map(str, ks)); rec[nm] = {"n": len(ks), "overlap": len(ks & hk)}
    rec["pass"] = all(v["overlap"] == 0 for v in rec.values() if isinstance(v, dict))
    p = OUT / "stageC" / P / "isolation.json"; p.parent.mkdir(parents=True, exist_ok=True)
    hist = [h for h in read_json(p, []) if h["stage"] != stage] + [rec]
    atomic_write_json(p, hist)
    if not rec["pass"]:
        fail("holdout_isolation", f"{P} {stage}: {rec}")
    return rec


def ar1_uniform(n_per_drive_order, rho, rng):
    """Gaussian-copula AR(1) with U[-1, 1] marginals: z_t = rho z_{t-1} + sqrt(1 - rho^2) eps, u = 2 Phi(z) - 1."""
    from math import erf, sqrt
    z = np.empty(n_per_drive_order); z[0] = rng.normal()
    e = rng.normal(size=n_per_drive_order)
    for t in range(1, n_per_drive_order):
        z[t] = rho * z[t - 1] + sqrt(1 - rho * rho) * e[t]
    return np.array([erf(v / sqrt(2)) for v in z])          # 2 Phi(z) - 1
