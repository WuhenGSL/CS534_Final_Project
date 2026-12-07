#!/usr/bin/env python3
"""V1d §3 fusion-robustness diagnostics (no student training; pseudo-labels of the P1-H round-0 fusion, adapted frames).

  python fusion_noise.py odo     CPU. Noisy odometry: every relative motion i -> i+1 (translation d_i, length L_i) gets
                                 independent noise: along-track sigma = a L_i, cross-track 0.5 a L_i, heading change
                                 sigma = b L_i (rad); the noisy deltas are chained (heading errors accumulate), giving a
                                 random-walk drift. Levels: VO a = 1 %, b = 0.001 rad/m; poor a = 3 %, b = 0.003 rad/m;
                                 5 seeds each. Two solver settings per level: odometry sigma of V1b (0.3 m + 1 % L) =
                                 robustness, and sigma matched to the white part of the noise (0.05 m + a L) = calibrated
                                 bound (the accumulated heading drift is correlated and not representable in the solver).
  python fusion_noise.py gps --rho R   GPU. Temporally correlated GPS prior: crop offsets from a Gaussian-copula AR(1)
                                 (z_t = rho z_{t-1} + sqrt(1 - rho^2) eps, offset = 40 (Phi(z) - 0.5) m, per axis,
                                 per drive in frame order) -> the protocol's U[-20, 20] m marginals are kept; the rotation
                                 noise stays per-frame independent (protocol). Crops (and O2's OSM rasters) are re-rendered
                                 with the official ops, the three teachers re-inferred on the adapted frames, fused (P1-H),
                                 fused lon MAE reported, plus the zero-predictor ratio (fused / centre-guess lon) under the
                                 correlated prior. The prior centre of a synthetic GPS reading = camera + offset (GT used to
                                 SYNTHESISE the diagnostic input, as the protocol itself does).
Output: OUT/diag/fusion_noise.json (merged per command).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

from v_common import OUT, atomic_write_json, log, read_json

LEVELS = {"VO": (0.01, 0.001), "poor": (0.03, 0.003)}


def _merge(key, val):
    p = OUT / "diag" / "fusion_noise.json"; d = read_json(p, {}); d[key] = val; atomic_write_json(p, d)


def _lon_mae(F, idx):
    from v_frames import load_frames, load_gt, lonlat_true
    fr = load_frames("test2"); gt = load_gt("test2", "diagnostics")
    m = idx[np.all(np.isfinite(F["x"][idx]), 1)]
    lon, lat = (np.abs(v) for v in lonlat_true(F["x"][m] - gt["cam"][m], fr["h"][m]))
    return {"lon_mae": float(lon.mean()), "lat_mae": float(lat.mean()), "lon_r5": float((lon <= 5).mean() * 100), "n": int(len(m))}


def noisy_deltas(odo, a, b, rng):
    seg, nxt, delta = odo["seg"], odo["next"], odo["delta"]
    N = len(seg); out = np.array(delta, np.float64).copy()
    has_prev = np.zeros(N, bool); has_prev[nxt[nxt >= 0]] = True
    for s in np.flatnonzero(~has_prev):              # chain starts
        psi = 0.0; i = s
        while nxt[i] >= 0:
            d = delta[i]; L = math.hypot(d[0], d[1])
            if L > 1e-9:
                u = d / L; nrm = np.array([-u[1], u[0]])
                e = d + rng.normal(0, a * L) * u + rng.normal(0, 0.5 * a * L) * nrm
                c, s_ = math.cos(psi), math.sin(psi)
                out[i] = [c * e[0] - s_ * e[1], s_ * e[0] + c * e[1]]
                psi += rng.normal(0, b * L)
            i = nxt[i]
    return out


def round0_table():
    import stage_b as SB
    from v_units import load_unit
    from v1d_stage import table
    return table(load_unit("teachers", "stageA", "test2"), "M")


def cmd_odo(a):
    import fuse_trajectory as FT
    from v1d_lib import hold_mask
    from v1d_stage import fuse_h
    from v_frames import load_odo
    hold = hold_mask(); ad = np.flatnonzero(~hold)
    T = round0_table()
    import v1c_fuse
    odo0 = load_odo("test2")
    F0, _, _, _ = fuse_h(T, hold, a.procs)
    res = {"ideal": _lon_mae(F0, ad), "levels": {}}
    orig = (FT.ODO_A, FT.ODO_B)
    import v_frames
    for lv, (aa, bb) in LEVELS.items():
        rows = {"solver_v1b": [], "solver_matched": []}
        for seed in range(5):
            nd = noisy_deltas(odo0, aa, bb, np.random.default_rng([7, seed, int(aa * 1000)]))
            for setting, (oa, ob) in (("solver_v1b", orig), ("solver_matched", (0.05, aa))):
                FT.ODO_A, FT.ODO_B = oa, ob
                lo = v_frames.load_odo
                v_frames.load_odo = lambda sp, _nd=nd: {**odo0, "delta": _nd}
                import v1d_stage
                v1d_stage.load_odo = v_frames.load_odo
                try:
                    F, _, _, _ = fuse_h(T, hold, a.procs)
                finally:
                    v_frames.load_odo = lo; v1d_stage.load_odo = lo; FT.ODO_A, FT.ODO_B = orig
                rows[setting].append({"seed": seed, **_lon_mae(F, ad)})
        res["levels"][lv] = {"a": aa, "b_rad_per_m": bb, **rows,
                             **{f"{k}_lon_mae_mean": float(np.mean([r["lon_mae"] for r in v])) for k, v in rows.items()}}
        log(f"noisy odometry {lv} (a {aa}, b {bb}): fused lon {res['levels'][lv]['solver_v1b_lon_mae_mean']:.2f} m (V1b solver), "
            f"{res['levels'][lv]['solver_matched_lon_mae_mean']:.2f} m (matched) vs ideal {res['ideal']['lon_mae']:.2f} m")
    _merge("noisy_odometry", res)
    return 0


def cmd_gps(a):
    import torch
    from teachers_infer import run_pass
    from v1d_lib import ar1_uniform, drop_virtual, hold_mask, make_virtual
    from v1d_stage import fuse_h
    from v_frames import fwd_right, load_frames, load_gt, lonlat_true, synth_prior
    from v_specs import builders, model_spec, stage_a_decision
    fr = load_frames("test2"); n = len(fr["key"]); hold = hold_mask(); ad = np.flatnonzero(~hold)
    rng = np.random.default_rng([11, int(a.rho * 1000)])
    gx = np.array(fr["gsx"], np.float64); gy = np.array(fr["gsy"], np.float64); th = np.array(fr["theta"], np.float64)
    fnum = np.array([int(str(k)[-14:-4]) for k in fr["key"]])
    for d in sorted(set(fr["drive"].tolist())):
        ii = np.flatnonzero(fr["drive"] == d); ii = ii[np.argsort(fnum[ii], kind="stable")]
        gx[ii] = ar1_uniform(len(ii), a.rho, rng); gy[ii] = ar1_uniform(len(ii), a.rho, rng)
        th[ii] = rng.uniform(-1, 1, len(ii))
    lag1 = float(np.corrcoef(gx[:-1], gx[1:])[0, 1])
    vs = f"gps{int(round(a.rho * 100)):03d}"
    make_virtual(vs, ad, gx[ad], gy[ad], th[ad], kinds=("crop", "osm"))
    sa = stage_a_decision()["selected_ckpt"]
    B = builders()
    specs = {"stageA": (model_spec(sa, "aniso")[0](), "aniso"), "A1": (B["A1"][0](), "dense"), "O2": (B["O2"][0](), "osm")}
    specs = {k: (v[0].cuda(), v[1]) for k, v in specs.items()}
    from v_common import set_torch_flags
    set_torch_flags()
    r, st = run_pass(specs, vs, ad)
    del specs; torch.cuda.empty_cache()
    full = lambda arr: (lambda o: (o.__setitem__(ad, arr), o)[1])(np.full((n,) + arr.shape[1:], np.nan))
    T = {"pa": full(r["stageA"]["pred_mean"]), "pb": full(r["A1"]["main"]), "pc": full(r["O2"]["pred_mean"]),
         "s_dense": full(r["A1"]["std_u"]), "s_student": full(r["stageA"]["sig"][:, 0])}
    gt = load_gt("test2", "diagnostics")
    C, ex, ey = synth_prior(gt["cam"], fr["h"], gx, gy, th)
    prior2 = {"C": C, "ex": ex, "ey": ey}
    import v1d_stage
    lp = v1d_stage.load_prior
    v1d_stage.load_prior = lambda sp: prior2
    try:
        F, _, _, _ = fuse_h(T, hold, a.procs)
        Z = {"pa": np.zeros((n, 2)), "pb": np.zeros((n, 2)), "pc": np.zeros((n, 2)), "s_dense": np.full(n, 3.0), "s_student": np.full(n, 3.0)}
        Fz, _, _, _ = fuse_h(Z, hold, a.procs)
    finally:
        v1d_stage.load_prior = lp
    cen = np.abs(lonlat_true(C[ad] - gt["cam"][ad], fr["h"][ad])[0])
    ez = np.abs(lonlat_true(Fz["x"][ad] - gt["cam"][ad], fr["h"][ad])[0])
    ms = cen > 1.0
    single = np.abs(lonlat_true(prior2["C"][ad] + T["pa"][ad][:, :1] * ex[ad] + T["pa"][ad][:, 1:2] * ey[ad] - gt["cam"][ad], fr["h"][ad])[0])
    out = {"rho": a.rho, "lag1_corr_gsx": lag1, "fused": _lon_mae(F, ad), "teacher_a_single_lon_mae": float(single.mean()),
           "zero_predictor": {"fused_lon_mae": float(ez.mean()), "centre_guess_lon_mae": float(cen.mean()),
                              "median_ratio": float(np.median(ez[ms] / cen[ms])), "mean_ratio": float(ez[ms].mean() / cen[ms].mean())},
           "rotation_noise": "per-frame independent (protocol)", "infer_stats": st}
    drop_virtual(vs)
    _merge(f"gps_rho_{a.rho}", out)
    log(f"correlated GPS rho {a.rho} (lag-1 {lag1:.3f}): fused lon {out['fused']['lon_mae']:.2f} m, teacher (a) single "
        f"{out['teacher_a_single_lon_mae']:.2f} m, zero-predictor ratio {out['zero_predictor']['mean_ratio']:.2f}")
    return 0


def cmd_gps_ref(a):
    """Independent-offset reference under the same code path (protocol prior): zero-predictor ratio + ideal fused."""
    from v1d_lib import hold_mask
    from v1d_stage import fuse_h
    from v_frames import load_frames, load_gt, load_prior, lonlat_true
    fr = load_frames("test2"); n = len(fr["key"]); hold = hold_mask(); ad = np.flatnonzero(~hold)
    gt = load_gt("test2", "diagnostics"); pr = load_prior("test2")
    Z = {"pa": np.zeros((n, 2)), "pb": np.zeros((n, 2)), "pc": np.zeros((n, 2)), "s_dense": np.full(n, 3.0), "s_student": np.full(n, 3.0)}
    Fz, _, _, _ = fuse_h(Z, hold, a.procs)
    F0, _, _, _ = fuse_h(round0_table(), hold, a.procs)
    cen = np.abs(lonlat_true(pr["C"][ad] - gt["cam"][ad], fr["h"][ad])[0]); ez = np.abs(lonlat_true(Fz["x"][ad] - gt["cam"][ad], fr["h"][ad])[0])
    ms = cen > 1.0
    gx = np.array(fr["gsx"]); lag1 = float(np.corrcoef(gx[:-1], gx[1:])[0, 1])
    _merge("gps_independent_reference", {"lag1_corr_gsx": lag1, "fused": _lon_mae(F0, ad),
                                         "zero_predictor": {"fused_lon_mae": float(ez.mean()), "centre_guess_lon_mae": float(cen.mean()),
                                                            "mean_ratio": float(ez[ms].mean() / cen[ms].mean())}})
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["odo", "gps", "gpsref"])
    ap.add_argument("--rho", type=float, default=0.99)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("STAT_PROCS", 6)))
    a = ap.parse_args()
    return {"odo": cmd_odo, "gps": cmd_gps, "gpsref": cmd_gps_ref}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
