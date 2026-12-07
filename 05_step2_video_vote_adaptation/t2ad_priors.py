#!/usr/bin/env python3
"""T2AD B2: temporally correlated deployment prior for test2 + its deployment crops (virtual split test2_corr).

    python t2ad_priors.py          (protocol synthesis: reads the camera GT to place the prior, exactly like the official
                                    protocol and v_frames.synth_prior; never run inside a training / labelling process)

Spec (geoflow_t2ad_prompt.md B2.1), implemented literally:
- per drive, inputs ordered by (drive, timestamp = raw frame number of the key, row index);
- position offset per axis of the official protocol (gsx along the heading, gsy across; normalised x 20 m):
  u_0 ~ N(0, s^2), u_t = rho u_{t-1} + sqrt(1 - rho^2) s eps_t, rho = 0.99 per input frame, s = 1 / sqrt(3)
  (marginal std of U(+-20 m) = 20 / sqrt(3) m), output clipped to +-1 (+-20 m); the latent process is not clipped;
- yaw offset (theta, normalised x 10 deg) likewise: rho = 0.99, marginal std of U(+-10 deg), clipped to +-10 deg;
- three independent processes per drive, seed default_rng([SEED, drive index, process index]), SEED = 20261126.
Difference from the existing V2-S0b generator (v2s0b_priors.py, kept unchanged and unused here): that one is a Gaussian
copula with exactly uniform marginals and rho per raw 10 Hz frame (rho^gap across skipped frames); this file follows the
T2AD spec instead (Gaussian marginals clipped at the bounds, rho per input frame), so no deviation from the spec.

Outputs:
- OUT/t2ad/B2/prior_test2_corr.npz (gsx, gsy, theta, C, ex, ey, order, seed) + prior_stats.json (autocorrelation at
  lags 1 / 10 / 100 in input-frame order vs rho^lag, marginal std, clipped fraction);
- virtual split test2_corr: OUT/frames/{frames,prior,gt,odo}_test2_corr.npz (frames = test2 with the new gsx / gsy /
  theta; gt / odo copied from test2, the camera does not change) and the Tier-1 crop cache crop_test2_corr.u8 rendered
  by the official-ops renderer (v_cache.render through v1d_lib.make_virtual; ground = symlink to test2);
- checks: official rows re-rendered with the official centre are bit-identical to the Tier-1 test2 cache; corr rows
  re-rendered match the new cache; fraction of all-black pixels (imagery to the border) official vs correlated.
Idempotent (a fresh runtime re-renders the VM-disk cache; the prior is deterministic).
"""
from __future__ import annotations

import hashlib
import math
import shutil
import sys

import numpy as np

from v_common import OUT, SMOKE, atomic_write_json, fail, log

SEED = 20261126
RHO = 0.99
S_NORM = 1.0 / math.sqrt(3.0)
VS = "test2_corr"
B2 = OUT / "t2ad" / "B2"
LAGS = (1, 10, 100)


def ar1_clipped(n, rng, rho=RHO, s=S_NORM):
    e = rng.normal(size=n); x = np.empty(n); x[0] = s * e[0]; a = math.sqrt(1 - rho * rho) * s
    for t in range(1, n):
        x[t] = rho * x[t - 1] + a * e[t]
    return np.clip(x, -1.0, 1.0), x


def order_per_drive(fr):
    fnum = np.array([int(str(k)[-14:-4]) for k in fr["key"]], np.int64); rows = np.arange(len(fnum)); drv = np.asarray(fr["drive"])
    out = {}
    for d in sorted(set(drv.tolist())):
        ii = rows[drv == d]; out[d] = ii[np.lexsort((ii, fnum[ii]))]
    return out


def lag_corr(v, orders, lag):
    a, b = [], []
    for ii in orders.values():
        if len(ii) > lag:
            a.append(v[ii[:-lag]]); b.append(v[ii[lag:]])
    if not a:
        return {"n_pairs": 0, "corr": None}
    a, b = np.concatenate(a), np.concatenate(b)
    return {"n_pairs": int(len(a)), "corr": float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else None}


def main():
    from v_cache import SHAPES, cache_path, render
    from v_frames import frames_path, load_frames, load_gt, synth_prior
    from v1d_lib import make_virtual
    B2.mkdir(parents=True, exist_ok=True)
    fr = load_frames("test2"); n = len(fr["key"]); h = fr["h"]
    cam = load_gt("test2", "prior_synthesis")["cam"]
    orders = order_per_drive(fr); G = {k: np.empty(n) for k in ("gsx", "gsy", "theta")}; latent = {k: np.empty(n) for k in G}
    order = np.concatenate(list(orders.values()))
    for di, (d, ii) in enumerate(orders.items()):
        for pi, k in enumerate(("gsx", "gsy", "theta")):
            v, z = ar1_clipped(len(ii), np.random.default_rng([SEED, di, pi])); G[k][ii] = v; latent[k][ii] = z
    C, ex, ey = synth_prior(cam, h, G["gsx"], G["gsy"], G["theta"])
    np.savez(B2 / "prior_test2_corr.npz", **G, C=C, ex=ex, ey=ey, order=order, seed=np.array([SEED]))
    st = {"seed": SEED, "rho_per_input_frame": RHO, "marginal_std_target_m": 20 * S_NORM, "marginal_std_target_deg": 10 * S_NORM,
          "n": int(n), "n_drives": len(orders), "frames_per_drive": {d: int(len(ii)) for d, ii in orders.items()},
          "seed_scheme": "numpy default_rng([20261126, drive index (sorted drive names), process index (gsx, gsy, theta)])", "processes": {}}
    for k, sc in (("gsx", 20.0), ("gsy", 20.0), ("theta", 10.0)):
        v = G[k]
        st["processes"][k] = {"unit": "deg" if k == "theta" else "m", "std": float(v.std() * sc), "std_latent": float(latent[k].std() * sc),
                              "frac_clipped": float((np.abs(latent[k]) > 1).mean()), "min": float(v.min() * sc), "max": float(v.max() * sc),
                              "lags": {str(L): {**lag_corr(v, orders, L), "expected_unclipped": RHO ** L} for L in LAGS},
                              "official_std": float(np.asarray(fr[k]).std() * sc),
                              "official_lags": {str(L): lag_corr(np.asarray(fr[k], np.float64), orders, L) for L in LAGS}}
    for k in ("gsx", "gsy", "theta"):
        P = st["processes"][k]
        log(f"t2ad prior {k}: std {P['std']:.2f} {P['unit']} (target {20 * S_NORM if k != 'theta' else 10 * S_NORM:.2f}), clipped "
            f"{100 * P['frac_clipped']:.1f} %, autocorrelation lag 1 / 10 / 100 = " +
            " / ".join(f"{P['lags'][str(L)]['corr']:.3f}" if P['lags'][str(L)]['corr'] is not None else "–" for L in LAGS) +
            f" (rho^lag {RHO:.3f} / {RHO ** 10:.3f} / {RHO ** 100:.3f}); official protocol lag 1 = "
            f"{P['official_lags']['1']['corr'] if P['official_lags']['1']['corr'] is None else round(P['official_lags']['1']['corr'], 3)}")
    off = np.linalg.norm(C - cam, axis=1); st["prior_offset_m"] = {"mean": float(off.mean()), "max": float(off.max())}
    # ---- virtual split: frames / prior / gt / odo + crop cache (official renderer)
    make_virtual(VS, np.arange(n), G["gsx"], G["gsy"], G["theta"], kinds=("crop",), base="test2")
    np.savez(OUT / "frames" / f"prior_{VS}.npz", C=C, ex=ex, ey=ey)
    for nm in ("gt", "odo"):
        src = OUT / "frames" / f"{nm}_test2.npz"; dst = OUT / "frames" / f"{nm}_{VS}.npz"
        if not dst.exists() or hashlib.sha256(open(dst, "rb").read()).digest() != hashlib.sha256(open(src, "rb").read()).digest():
            shutil.copyfile(src, dst)
    fv = load_frames(VS)
    if not (np.array_equal(fv["key"], fr["key"]) and np.array_equal(fv["h"], fr["h"]) and np.allclose(fv["gsx"], G["gsx"], 0, 0)):
        fail("t2ad_virtual", "frames_test2_corr does not match test2 + the correlated prior")
    # ---- checks
    off_mm = np.memmap(cache_path("crop", "test2"), dtype=np.uint8, mode="r", shape=(n, *SHAPES["crop"]))
    cor_mm = np.memmap(cache_path("crop", VS), dtype=np.uint8, mode="r", shape=(n, *SHAPES["crop"]))
    rows = sorted(set([0, n // 2, n - 1]))
    ident_off = all(np.array_equal(render("crop", str(fr["key"][i]), float(fr["gsx"][i]), float(fr["gsy"][i]), float(fr["theta"][i]), float(h[i])),
                                   np.asarray(off_mm[i])) for i in rows)
    ident_cor = all(np.array_equal(render("crop", str(fr["key"][i]), float(G["gsx"][i]), float(G["gsy"][i]), float(G["theta"][i]), float(h[i])),
                                   np.asarray(cor_mm[i])) for i in rows)
    samp = np.linspace(0, n - 1, min(n, 200)).astype(int)
    black = lambda mm: float(np.mean([(np.asarray(mm[i]).max(-1) == 0).mean() for i in samp]))
    st["checks"] = {"official_rows_bit_identical": bool(ident_off), "corr_rows_rerender_identical": bool(ident_cor), "rows": rows,
                    "black_pixel_frac_official": black(off_mm), "black_pixel_frac_corr": black(cor_mm), "smoke": SMOKE}
    atomic_write_json(B2 / "prior_stats.json", st)
    log(f"t2ad prior: official rows {rows} re-rendered bit-identical {ident_off}; corr rows {ident_cor}; black pixels official "
        f"{100 * st['checks']['black_pixel_frac_official']:.3f} % / corr {100 * st['checks']['black_pixel_frac_corr']:.3f} %")
    if not (ident_off and ident_cor):
        fail("t2ad_crop_identity", "re-rendered crop differs from the cache (cropping code not reproduced)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
