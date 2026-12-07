#!/usr/bin/env python3
"""V1d fusion stages (teacher side byte-identical to V1b: stage_b.py / fuse_trajectory.py / curriculum.py unchanged).

  python v1d_stage.py fuse0                    P1-H round-0 fusion with the V1b teachers (stage-A student (a), A1 (b),
                                               O2 (c); cached units, CPU only): held-out frames = zero-information nodes
                                               (v1c_fuse), k by LOO over adapted frames; curricula r0 for M (P1H) and
                                               A3 (A3H: teacher (a) only); isolation records; interpolation diagnostic
  python v1d_stage.py em --arm M|A3|P1cont --round k --ckpt C
                                               student -> teacher (a) (seeds 0-2 IRS mean, sigma_lon), re-fuse
                                               (P1-H: adapted frames + zero-information held-out nodes; P1cont: all test2
                                               frames as V1b), curriculum k+1 (rounds >= 4 at 100 %), GT diagnostics
A3 = M with teacher (a) only: the unaries' median / spread of three identical predictions = teacher (a) and 0, i.e.
fusion of the single student + odometry with sigma_lon = max(floor, k * sigma_student).
v1.4 teacher ablation (fuse_trajectory.unaries unchanged, only its inputs differ):
  MnoO = teachers (a) + (b) (no OSM model O2), MnoD = teachers (a) + (c) (no dense / heatmap model D1-A1).
  The removed teacher's slot is filled with the midpoint of the two remaining teachers, so the median of three = the
  midpoint (= the two-teacher median) and the disagreement spread = 3-sample std of {p1, p2, midpoint} = |p1 - p2| / sqrt(6)
  (a two-sample std would be |p1 - p2| / 2); sigma_lon = max(floor, k * sigma_student, spread) with k re-calibrated by the
  same LOO rule, which absorbs most of that scale.
  Per-frame longitudinal scale of the unaries: M / MnoO / A3 use the stage-A decision (full run: the dense model's
  along-u std, because the student sigma failed the source_val Spearman rule). MnoD cannot use the dense std without
  keeping part of the dense model, so its scale is set by MNOD_SIGMA (persisted in run_params.env):
    student (default)  the stage-A student's sigma_lon (aniso head; the only remaining model with a sigma)
    const              s = 1 for every frame (homoscedastic; k * 1 calibrated by the same LOO rule)
    dense              keep the dense std (removes only the dense POSITION; not a full removal)
  fuse0 also writes a round-0 diagnostic (stageB/p1h_round0.json -> sigma_source_diagnostic): label quality of M and
  MnoD with each scale, which separates "dense position removed" from "scale source changed" at round 0.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import stage_b as SB
from v_common import OUT, atomic_write_json, fail, log, read_json
from v_frames import load_frames, load_gt, load_odo, load_prior
from v_units import load_unit

NR = 6
DIRS = {"M": "P1H", "A3": "A3H", "P1cont": "P1cont", "MnoO": "P1H_noO", "MnoD": "P1H_noD"}
TEACHERS = {"M": "a+b+c", "A3": "a", "MnoO": "a+b (no OSM)", "MnoD": "a+c (no dense)", "P1cont": "a+b+c"}
MNOD_SIGMA = os.environ.get("MNOD_SIGMA", "student")


def table(units_a, arm):
    """Teacher table only (fusion_noise.py: arm M, stage-A scale)."""
    return arm_table(units_a, arm)[0]


def arm_table(units_a, arm, sig=None):
    """Teacher table of an arm and the use_s flag for the fusion (True: T["s_student"], False: T["s_dense"])."""
    T = SB.teacher_table(units_a, load_unit("teachers", "A1", "test2"), load_unit("teachers", "O2", "test2"), "aniso")
    us = use_s()
    if arm == "A3":
        T["pb"] = T["pa"].copy(); T["pc"] = T["pa"].copy()
    elif arm == "MnoO":
        T["pc"] = 0.5 * (T["pa"] + T["pb"])
    elif arm == "MnoD":
        T["pb"] = 0.5 * (T["pa"] + T["pc"])
    if arm == "MnoD" or sig is not None:
        sig = sig or MNOD_SIGMA
        if sig == "student":
            us = True
            if arm == "MnoD":
                T["s_dense"] = np.full(len(T["pa"]), np.nan)      # the dense model is not part of this arm
        elif sig == "const":
            us = False; T["s_dense"] = np.ones(len(T["pa"]))
        elif sig == "dense":
            us = False
        else:
            fail("teacher_ablation", f"MNOD_SIGMA must be student / const / dense, got {sig}")
    return T, us


def write_curr(P, k, F, idx, keys):
    from v1d_lib import isolation_record
    SB.write_curriculum(P, k, F, idx, keys)
    if P != "P1cont":
        z = np.load(OUT / "stageC" / P / f"curriculum_r{k}.npz")
        isolation_record(P, f"curriculum_r{k}", curriculum_keys=z["key"], active_keys=z["key"][z["rank"] >= 0])


def use_s():
    """Student sigma in the unaries exactly as V1b (stage-A decision)."""
    from v_specs import stage_a_decision
    d = stage_a_decision()
    return bool(d["use_aniso_head"] and d["use_student_sigma"])


def fuse_h(T, hold, procs, us=None):
    from v1c_fuse import fuse_set_h
    fr = load_frames("test2"); allidx = np.arange(len(fr["key"]))
    return fuse_set_h(T, load_prior("test2"), load_odo("test2"), fr["drive"], allidx, hold, use_s() if us is None else us, procs)


def cmd_fuse0(a):
    from v1c_stage import interp_diag
    from v1d_lib import hold_mask, isolation_record
    fr = load_frames("test2"); hold = hold_mask(); ad = np.flatnonzero(~hold)
    ua = load_unit("teachers", "stageA", "test2")
    res = {}
    for arm in ("M", "A3", "MnoO", "MnoD"):
        T, us = arm_table(ua, arm)
        F, calib, solver, xh = fuse_h(T, hold, a.procs, us)
        P = DIRS[arm]
        SB.save_fused(OUT / "stageC" / P / "fused_r0.npz", F)
        atomic_write_json(OUT / "stageC" / P / "calib_r0.json", {"calibration": calib, "solver": solver})
        isolation_record(P, "fusion_r0", fused_rows_with_labels=fr["key"][np.all(np.isfinite(F["x_crop"]), 1)])
        tab, _, _ = SB.diagnose(F, "test2", ad, T["pa"], f"v1d_r0_{arm}")
        write_curr(P, 0, F, ad, fr["key"])
        q = {"round_refused": 0, "refused": SB.quality_vs_gt(F, "test2", ad), "held_out_interpolation": interp_diag(xh, hold)}
        hist = read_json(OUT / "stageC" / P / "pseudo_label_quality.json", {}); hist["r0"] = q
        atomic_write_json(OUT / "stageC" / P / "pseudo_label_quality.json", hist)
        res[arm] = {"teachers": TEACHERS[arm], "sigma_source": "student_sigma" if us else ("const" if arm == "MnoD" and MNOD_SIGMA == "const" else "dense_std_u"),
                    "gate_table_adapted": tab, "quality": q, "k": {d: c["k"] for d, c in calib.items() if isinstance(c, dict) and "k" in c}}
        log(f"P1-H round-0 fusion {arm}: fused lon {q['refused']['lon_mae']:.2f} m on {len(ad)} adapted frames, held-out "
            f"interpolation lon {q['held_out_interpolation'].get('lon_mae', float('nan')):.2f} m")
    # round-0 diagnostic (no files besides the json): M and MnoD with each longitudinal scale source
    diag = {}
    for arm in ("M", "MnoD"):
        for sig in ("dense", "student", "const"):
            T, us = arm_table(ua, arm, sig)
            F, _, _, xh = fuse_h(T, hold, a.procs, us)
            diag[f"{arm}|{sig}"] = {"refused": SB.quality_vs_gt(F, "test2", ad), "held_out_interpolation": interp_diag(xh, hold)}
            log(f"round-0 sigma-source diagnostic {arm} scale={sig}: fused lon {diag[f'{arm}|{sig}']['refused']['lon_mae']:.2f} m")
    res["sigma_source_diagnostic"] = {"MNOD_SIGMA": MNOD_SIGMA, "stage_a_use_student_sigma": use_s(), "results": diag}
    # A2 = M's round-0 labels for all rounds (same file); quality copied for the table
    d2 = OUT / "stageC" / "A2H"; d2.mkdir(parents=True, exist_ok=True)
    atomic_write_json(d2 / "pseudo_label_quality.json", {f"r{k}": read_json(OUT / "stageC" / "P1H" / "pseudo_label_quality.json")["r0"] for k in range(NR)})
    atomic_write_json(OUT / "stageB" / "p1h_round0.json", res)
    return 0


def cmd_em(a):
    from teachers_infer import run_units
    from v_frames import lonlat_true
    from v_specs import model_spec
    P = DIRS[a.arm]
    fr = load_frames("test2"); n = len(fr["key"]); allidx = np.arange(n)
    if a.arm == "P1cont":
        hold = np.zeros(n, bool)
    else:
        from v1d_lib import hold_mask
        hold = hold_mask()
    idx = allidx[~hold]
    tag = f"em_{P}_r{a.round}"
    run_units(tag, {"student": model_spec(a.ckpt, "aniso")}, ["test2"], idx_of=lambda sp: idx)
    u = load_unit(tag, "student", "test2")
    full = {k: np.full((n,) + v.shape[1:], np.nan) for k, v in u.items() if k not in ("pred_seeds", "idx")}
    for k in full:
        full[k][idx] = u[k]
    T, us = arm_table(full, a.arm)
    q = {"round_refused": a.round + 1}
    if a.arm == "P1cont":
        F, calib, solver = SB.fuse_set(T, load_prior("test2"), load_odo("test2"), fr["drive"], idx, us, a.procs)
    else:
        from v1c_stage import interp_diag
        from v1d_lib import isolation_record
        isolation_record(P, f"em_r{a.round}_teacher_a_inference", inferred_frames=fr["key"][idx])
        F, calib, solver, xh = fuse_h(T, hold, a.procs, us)
        isolation_record(P, f"em_r{a.round}_fusion", fused_rows_with_labels=fr["key"][np.all(np.isfinite(F["x_crop"]), 1)])
    d = OUT / "stageC" / P
    SB.save_fused(d / f"fused_r{a.round + 1}.npz", F)
    atomic_write_json(d / f"calib_r{a.round + 1}.json", {"calibration": calib, "solver": solver})
    if a.round + 1 < NR:
        write_curr(P, a.round + 1, F, idx, fr["key"])
    q["refused"] = SB.quality_vs_gt(F, "test2", idx)
    gt = load_gt("test2", "diagnostics"); prior = load_prior("test2")
    p_ = full["pred_mean"][idx]
    zs = prior["C"][idx] + p_[:, :1] * prior["ex"][idx] + p_[:, 1:2] * prior["ey"][idx]
    lon, lat = (np.abs(v) for v in lonlat_true(zs - gt["cam"][idx], fr["h"][idx]))
    q["student_single"] = {"lon_mae": float(lon.mean()), "lat_mae": float(lat.mean())}
    if a.arm != "P1cont":
        q["held_out_interpolation"] = interp_diag(xh, hold)
    hist = read_json(d / "pseudo_label_quality.json", {}); hist[f"r{a.round + 1}"] = q
    atomic_write_json(d / "pseudo_label_quality.json", hist)
    log(f"EM {a.arm} after round {a.round}: fused lon {q['refused']['lon_mae']:.2f} m, student single lon {q['student_single']['lon_mae']:.2f} m")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fuse0", "em"])
    ap.add_argument("--arm", default="M", choices=["M", "A3", "P1cont", "MnoO", "MnoD"]); ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--ckpt"); ap.add_argument("--procs", type=int, default=int(os.environ.get("STAT_PROCS", 6)))
    a = ap.parse_args()
    return cmd_fuse0(a) if a.cmd == "fuse0" else cmd_em(a)


if __name__ == "__main__":
    sys.exit(main())
