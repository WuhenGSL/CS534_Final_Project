"""Stage C curriculum, sample weights and anisotropic label smoothing (no ground truth on this path).

For a target set and a fusion result F (fuse_trajectory.run_target):
  rank       ascending |r_lon| / sigma_lon (fused residual of the unary, crop axes; easiest first)
  rounds     easiest 30 / 50 / 75 / 100 % of the target frames
  weight     w_i = exp(-|r_lon,i| / 3 m)
  label      p0_i = fused position in the frame's FIXED crop (crop metres; world -> crop with the prior only)
  smoothing  per draw: p = p0 + N(0, diag(s_lon^2, s_lat^2)) in crop axes, s = fused marginal std clipped to [0.5, 6] m
Frames whose fused position lies outside the crop's valid label range (|p0| > 23 m on an axis) are excluded (counted).
File: OUT/stageC/<protocol>/curriculum_r<k>.npz (+ .json summary).
"""
from __future__ import annotations

import numpy as np

FRACTIONS = (0.30, 0.50, 0.75, 1.00)
W_SCALE = 3.0
SMOOTH_CLIP = (0.5, 6.0)
LABEL_MAX = 23.0


def build(F, idx, keys):
    idx = np.asarray(idx)
    p0 = F["x_crop"][idx]
    ok = np.all(np.isfinite(p0), 1) & (np.abs(p0).max(1) <= LABEL_MAX)
    r_lon = np.abs(F["r"][idx, 0]); sl = F["sig_lon"][idx]
    score = r_lon / sl
    order = np.argsort(np.where(ok, score, np.inf), kind="stable")
    n_ok = int(ok.sum())
    rank = np.full(len(idx), -1, np.int64); rank[order[:n_ok]] = np.arange(n_ok)
    sm = np.clip(np.sqrt(np.maximum(F["var_crop"][idx], 0.0)), *SMOOTH_CLIP)
    w = np.exp(-r_lon / W_SCALE)
    n_round = [int(round(f * n_ok)) for f in FRACTIONS]
    return {"idx": idx, "key": np.asarray(keys)[idx], "p0": p0, "ok": ok, "rank": rank, "score": score, "w": w,
            "smooth_sigma": sm, "n_round": np.array(n_round), "r_lon": r_lon}


def active(C, round_k):
    """Target rows (positions into C arrays) active in round k."""
    n = int(C["n_round"][round_k])
    return np.flatnonzero((C["rank"] >= 0) & (C["rank"] < n))


def sample_label(p0, sigma, rng):
    return p0 + rng.normal(0.0, 1.0, 2) * sigma


def checks(C) -> dict:
    out = {}
    n_ok = int(C["ok"].sum())
    real = [len(active(C, k)) / max(n_ok, 1) for k in range(len(FRACTIONS))]
    out["fractions_planned"] = list(FRACTIONS); out["fractions_realised"] = real
    out["fractions_ok"] = all(abs(r - f) <= 1.0 / max(n_ok, 1) + 1e-9 for r, f in zip(real, FRACTIONS))
    nested = all(set(active(C, k).tolist()) <= set(active(C, k + 1).tolist()) for k in range(len(FRACTIONS) - 1))
    out["nested"] = nested
    a0 = active(C, 0)
    if len(a0):
        out["easiest_score_max_round0"] = float(C["score"][a0].max())
        rest = np.setdiff1d(np.flatnonzero(C["ok"]), a0)
        out["score_min_outside_round0"] = float(C["score"][rest].min()) if len(rest) else None
        out["ranking_ok"] = out["score_min_outside_round0"] is None or out["easiest_score_max_round0"] <= out["score_min_outside_round0"]
    else:
        out["ranking_ok"] = n_ok == 0
    rng = np.random.default_rng(0)
    i = int(np.argmax(C["smooth_sigma"][:, 0])) if len(C["smooth_sigma"]) else 0
    if len(C["p0"]):
        S = np.stack([sample_label(C["p0"][i], C["smooth_sigma"][i], rng) for _ in range(20000)])
        emp = S.std(0); want = C["smooth_sigma"][i]
        out["smoothing_cov_check"] = {"wanted_sigma": want.tolist(), "empirical_sigma": emp.tolist(),
                                      "offdiag_corr": float(np.corrcoef(S.T)[0, 1]),
                                      "mean_offset": (S.mean(0) - C["p0"][i]).tolist()}
        out["smoothing_ok"] = bool(np.all(np.abs(emp / want - 1) < 0.05) and abs(out["smoothing_cov_check"]["offdiag_corr"]) < 0.03)
    else:
        out["smoothing_ok"] = False
    out["n_target"] = int(len(C["idx"])); out["n_excluded_out_of_range"] = int((~C["ok"]).sum())
    out["pass"] = bool(out["fractions_ok"] and nested and out["ranking_ok"] and out["smoothing_ok"])
    return out
