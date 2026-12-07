#!/usr/bin/env python3
"""V2-S0b deployment priors and full-drive odometry. This is protocol synthesis, like V1's synth_prior: it reads GT to
place the GPS-like prior around the true position and to form OXTS relative poses. Nothing downstream reads GT, except
the scoring.

    python v2s0b_priors.py

Regimes per split:
- ind: the existing fixed per-frame protocol crop (U(+-20 m) shift, U(+-10 deg) rotation, independent per frame), copied.
- corr<s>, s in {0, 1, 2}: per drive, a Gaussian-copula AR(1) over the RAW frame index (10 Hz).
  - rho = 0.99 per raw frame; split frames inherit rho^(delta raw).
  - Marginals U(+-1) of the normalised protocol values (x 20 m shift per axis, x 10 deg rotation).
  - gsx, gsy and theta are independent processes, all correlated in time.
  - Seed = default_rng([2026, split index, s, process index, drive index]).

Outputs:
- OUT/priors/prior_<split>_<regime>.npz: gsx, gsy, theta (normalised, stored convention) and C, ex, ey (crop centre and
  axes in world).
- OUT/frames/odo_full_<split>.npz: one chain per drive. Consecutive split frames (sorted by raw frame) are linked by the
  OXTS displacement (cam difference = OXTS relative pose compounded across skipped raw frames); gap_raw per link.
  Chains break only where OXTS is missing (never in KITTI raw); gaps > 30 s (300 raw frames) are logged.
- OUT/priors/priors_stats.json: realised lag-1 / lag-100 raw-frame correlations (pairs with exactly that raw gap),
  expected values for the uniform-marginal copula, KS statistics vs U(-1, 1), marginal ranges.
"""
from __future__ import annotations

import math
import sys

import numpy as np

from v_common import OUT, atomic_write_json, log
from v_frames import load_frames, load_gt, synth_prior

SPLITS = ("sval", "test1", "test2")
RHO = 0.99
SEEDS = (0, 1, 2)


def raw_index(fr):
    return np.array([int(str(k)[-14:-4]) for k in fr["key"]], np.int64)


def ar1_raw(fnum_sorted, rho, rng):
    """Copula AR(1) sampled at increasing raw indices: z_k = rho^d z_{k-1} + sqrt(1 - rho^(2d)) eps; u = 2 Phi(z) - 1."""
    n = len(fnum_sorted); z = np.empty(n); z[0] = rng.normal(); e = rng.normal(size=n)
    for k in range(1, n):
        a = rho ** max(int(fnum_sorted[k] - fnum_sorted[k - 1]), 0)
        z[k] = a * z[k - 1] + math.sqrt(max(1 - a * a, 0.0)) * e[k]
    return np.array([math.erf(v / math.sqrt(2)) for v in z])


def uniform_corr(rho_latent):
    """Pearson correlation of 2 Phi(z) - 1 for latent normal correlation rho: (6 / pi) asin(rho / 2)."""
    return 6 / math.pi * math.asin(rho_latent / 2)


def lag_pairs(fr, fnum, lag):
    """Index pairs (i, j) of the same drive whose raw frames differ by exactly lag."""
    out_i, out_j = [], []
    for d in sorted(set(fr["drive"].tolist())):
        ii = np.flatnonzero(fr["drive"] == d)
        pos = {int(f): int(i) for f, i in zip(fnum[ii], ii)}
        for f, i in zip(fnum[ii], ii):
            j = pos.get(int(f) + lag)
            if j is not None:
                out_i.append(int(i)); out_j.append(j)
    return np.array(out_i, np.int64), np.array(out_j, np.int64)


def main():
    from scipy.stats import kstest
    (OUT / "priors").mkdir(parents=True, exist_ok=True)
    stats = {"rho_per_raw_frame": RHO, "splits": {}}
    for si, sp in enumerate(SPLITS):
        fr = load_frames(sp); cam = load_gt(sp, "diagnostics")["cam"]; n = len(fr["key"]); h = fr["h"]
        fnum = raw_index(fr)
        # ---- full-drive odometry
        nxt = np.full(n, -1, np.int64); delta = np.zeros((n, 2)); gap = np.zeros(n, np.int64); seg = np.full(n, -1, np.int64)
        drives = sorted(set(fr["drive"].tolist())); big = []
        for di, d in enumerate(drives):
            ii = np.flatnonzero(fr["drive"] == d); ii = ii[np.argsort(fnum[ii], kind="stable")]
            seg[ii] = di
            for a, b in zip(ii[:-1], ii[1:]):
                nxt[a] = b; delta[a] = cam[b] - cam[a]; gap[a] = fnum[b] - fnum[a]
                if gap[a] > 300:
                    big.append([d, int(fnum[a]), int(fnum[b])])
        step = np.linalg.norm(delta, axis=1)
        np.savez(OUT / "frames" / f"odo_full_{sp}.npz", next=nxt, delta=delta, step=step, seg=seg, gap_raw=gap, h=h)
        S = {"n_frames": n, "n_drives": len(drives), "gaps_over_30s": big[:50], "n_gaps_over_30s": len(big),
             "gap_raw_median": float(np.median(gap[nxt >= 0])) if (nxt >= 0).any() else None,
             "gap_raw_max": int(gap.max()), "regimes": {}}
        # ---- ind: the fixed protocol crop
        C, ex, ey = synth_prior(cam, h, fr["gsx"], fr["gsy"], fr["theta"])
        np.savez(OUT / "priors" / f"prior_{sp}_ind.npz", gsx=fr["gsx"], gsy=fr["gsy"], theta=fr["theta"], C=C, ex=ex, ey=ey)
        # ---- corr seeds
        p1 = lag_pairs(fr, fnum, 1); p100 = lag_pairs(fr, fnum, 100)
        for s in SEEDS:
            G = {k: np.empty(n) for k in ("gsx", "gsy", "theta")}
            for di, d in enumerate(drives):
                ii = np.flatnonzero(fr["drive"] == d); ii = ii[np.argsort(fnum[ii], kind="stable")]
                for pi, k in enumerate(("gsx", "gsy", "theta")):
                    G[k][ii] = ar1_raw(fnum[ii], RHO, np.random.default_rng([2026, si, s, pi, di]))
            C, ex, ey = synth_prior(cam, h, G["gsx"], G["gsy"], G["theta"])
            np.savez(OUT / "priors" / f"prior_{sp}_corr{s}.npz", **G, C=C, ex=ex, ey=ey)
            R = {}
            for k in ("gsx", "gsy", "theta"):
                v = G[k]
                R[k] = {"min": float(v.min()), "max": float(v.max()), "ks_stat": float(kstest(v, "uniform", args=(-1, 2)).statistic),
                        "lag1": {"n_pairs": int(len(p1[0])), "corr": float(np.corrcoef(v[p1[0]], v[p1[1]])[0, 1]) if len(p1[0]) > 2 else None,
                                 "expected": uniform_corr(RHO)},
                        "lag100": {"n_pairs": int(len(p100[0])), "corr": float(np.corrcoef(v[p100[0]], v[p100[1]])[0, 1]) if len(p100[0]) > 2 else None,
                                   "expected": uniform_corr(RHO ** 100)}}
            S["regimes"][f"corr{s}"] = R
            log(f"prior {sp} corr{s}: lag-1 {R['gsx']['lag1']['corr']} (exp {uniform_corr(RHO):.3f}), lag-100 {R['gsx']['lag100']['corr']} "
                f"(exp {uniform_corr(RHO ** 100):.3f}), KS {R['gsx']['ks_stat']:.3f}")
        stats["splits"][sp] = S
        log(f"odo_full {sp}: {len(drives)} chains (one per drive), median raw gap {S['gap_raw_median']}, {len(big)} gaps > 30 s")
    atomic_write_json(OUT / "priors" / "priors_stats.json", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
