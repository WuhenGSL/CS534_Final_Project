"""One coordinate helper for every error axis used by the diagnostics (named returns; no positional unpacking).

errors(pred_crop, ref_crop, sp, idx) -> dict of per-frame arrays, all in metres:
  err2d                  |pred - ref| (axis-free)
  official_lon / _lat    the official GeoFlow evaluator (kitti.engine.evaluate_localization; v_common.official_errors):
                         crop error (a, b) rotated with yaw = theta x 10 deg as a cos(-yaw) - b sin(-yaw) / a sin(-yaw) + b cos(-yaw)
                         = a cos d + b sin d / ... (benchmark convention; kept for comparability with every earlier table)
  phys_lon / _lat        the physical heading: pred and ref mapped to world with the deployment prior (C, ex, ey), the error
                         projected on fwd_right(h) of the frame (h = OXTS heading). Equals a cos d - b sin d: the official
                         formula rotates by the opposite sign (|difference| <= |a| |sin 2d| ... small for d <= 10 deg)
  deploy_lon / _lat      the deployed axes = crop +x / +y (prior axes ex / ey): |a|, |b|; no GT heading involved
Signed versions with the suffix _s. ref may be GT (crop metres from eval_v.labels) or a teacher position.
"""
from __future__ import annotations

import numpy as np


def errors(pred, ref, sp, idx):
    from v_frames import fwd_right, load_frames, load_prior
    pred = np.asarray(pred, np.float64); ref = np.asarray(ref, np.float64); idx = np.asarray(idx)
    fr = load_frames(sp); pr = load_prior(sp)
    th = np.asarray(fr["theta"], np.float64)[idx]
    a, b = pred[:, 0] - ref[:, 0], pred[:, 1] - ref[:, 1]
    yaw = np.deg2rad(th * 10.0); c, s = np.cos(-yaw), np.sin(-yaw)
    off_lon = a * c - b * s; off_lat = a * s + b * c
    ex, ey = pr["ex"][idx], pr["ey"][idx]
    e_w = a[:, None] * ex + b[:, None] * ey                       # world error vector (C cancels)
    f, r = fwd_right(np.asarray(fr["h"], np.float64)[idx])
    ph_lon = (e_w * f).sum(1); ph_lat = (e_w * r).sum(1)
    out = {"err2d": np.hypot(a, b), "official_lon_s": off_lon, "official_lat_s": off_lat, "phys_lon_s": ph_lon, "phys_lat_s": ph_lat,
           "deploy_lon_s": a, "deploy_lat_s": b}
    for k in list(out):
        if k.endswith("_s"):
            out[k[:-2]] = np.abs(out[k])
    return out


def summary(E, m=None):
    m = np.ones(len(E["err2d"]), bool) if m is None else m
    a = lambda x, t: float((x[m] <= t).mean() * 100)
    out = {"n": int(m.sum()), "err2d_mean": float(E["err2d"][m].mean()), "err2d_r1": a(E["err2d"], 1), "err2d_r5": a(E["err2d"], 5)}
    for k in ("official_lon", "official_lat", "phys_lon", "phys_lat", "deploy_lon", "deploy_lat"):
        out[f"{k}_mae"] = float(E[k][m].mean()); out[f"{k}_r1"] = a(E[k], 1); out[f"{k}_r5"] = a(E[k], 5)
    return out


def self_tests(sp, idx):
    """Known displacements, round trip, consistency with v_common.official_errors, triangle inequality on random data."""
    from v_common import official_errors
    from v_frames import fwd_right, load_frames, load_prior
    fr = load_frames(sp); pr = load_prior(sp); idx = np.asarray(idx)[:200]
    h = np.asarray(fr["h"], np.float64)[idx]; f, r = fwd_right(h); ex, ey = pr["ex"][idx], pr["ey"][idx]
    to_crop = lambda w: np.stack([(w * ex).sum(1), (w * ey).sum(1)], 1)
    T = {}
    d = to_crop(2.0 * f); E = errors(d, np.zeros_like(d), sp, idx)            # pure 2 m along the true heading
    T["pure_forward_phys"] = {"max_lon_err": float(np.abs(E["phys_lon"] - 2).max()), "max_lat": float(E["phys_lat"].max())}
    T["pure_forward_official"] = {"mean_official_lon": float(E["official_lon"].mean()), "mean_official_lat": float(E["official_lat"].mean())}
    d = to_crop(2.0 * r); E = errors(d, np.zeros_like(d), sp, idx)
    T["pure_lateral_phys"] = {"max_lat_err": float(np.abs(E["phys_lat"] - 2).max()), "max_lon": float(E["phys_lon"].max())}
    rng = np.random.default_rng(0); p = rng.normal(0, 5, (len(idx), 2))
    w = pr["C"][idx] + p[:, :1] * ex + p[:, 1:2] * ey; back = to_crop(w - pr["C"][idx])
    T["round_trip_max_m"] = float(np.abs(back - p).max())
    g = rng.normal(0, 5, (len(idx), 2)); tot, lat, lon = official_errors(p, g, np.asarray(fr["theta"])[idx]); E = errors(p, g, sp, idx)
    T["official_matches_v_common"] = float(max(np.abs(lon - E["official_lon"]).max(), np.abs(lat - E["official_lat"]).max(), np.abs(tot - E["err2d"]).max()))
    S_, T_, Y = rng.normal(0, 3, (len(idx), 2)), rng.normal(0, 3, (len(idx), 2)), rng.normal(0, 3, (len(idx), 2))
    ok = True
    for fam in ("official", "phys", "deploy"):
        es, et, est = errors(S_, Y, sp, idx), errors(T_, Y, sp, idx), errors(S_, T_, sp, idx)
        lhs = abs(es[f"{fam}_lon"].mean() - et[f"{fam}_lon"].mean()); mid = est[f"{fam}_lon"].mean(); rhs = np.sqrt((est["err2d"] ** 2).mean())
        ok &= bool(lhs <= mid + 1e-9 and mid <= rhs + 1e-9)
    T["triangle_inequality"] = ok
    T["pass"] = (T["pure_forward_phys"]["max_lon_err"] < 1e-9 and T["pure_forward_phys"]["max_lat"] < 1e-9 and T["pure_lateral_phys"]["max_lat_err"] < 1e-9
                 and T["round_trip_max_m"] < 1e-9 and T["official_matches_v_common"] < 1e-9 and ok)
    return T
