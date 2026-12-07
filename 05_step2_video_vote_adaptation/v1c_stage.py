#!/usr/bin/env python3
"""V1c stage B' (teachers + fusion + gate + round-0 curricula for P1 and P1-H) and EM re-fusion after each round.

  python v1c_stage.py fuse                         teacher (a) = chosen stage-A' student (main estimate of
                                                   the axis head, sigma_lon = its distribution std), (b), (c) from the
                                                   V1b cache; fusion / k calibration / gate exactly as V1b (stage_b.py,
                                                   fuse_trajectory.py unchanged); P1-H with held-out zero-information nodes
  python v1c_stage.py em --protocol P1|P1H --round k --ckpt C
Ground truth is read only by the diagnostics after the labels are written (stage_b.diagnose / quality_vs_gt).
Exit code 10 = gate failed.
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
FRAC_INDEX = (0, 1, 2, 3, 3, 3)


def hold_mask():
    return np.load(OUT / "stageC" / "P1H" / "holdout_mask.npy")


def hold_keys():
    return {l.strip() for l in open(OUT / "stageC" / "P1H" / "holdout_keys.txt") if l.strip()}


def teacher_table(ua, split):
    ub, uc = load_unit("teachers", "A1", split), load_unit("teachers", "O2", split)
    return {"pa": ua["main"], "pb": ub["main"], "pc": uc["pred_mean"], "s_dense": ub["std_u"], "s_student": ua["sig"][:, 0]}


def expand(u, n, idx):
    out = {}
    for k in ("main", "n1", "sig", "pred", "pred_mean"):
        if k in u:
            a = np.full((n,) + u[k].shape[1:], np.nan); a[idx] = u[k]; out[k] = a
    return out


def interp_diag(x_hold, hold, split="test2"):
    """GT diagnostic only: fused positions of held-out nodes (odometry interpolation from the adapted frames)."""
    from v_frames import lonlat_true
    gt = load_gt(split, "diagnostics"); fr = load_frames(split)
    m = hold & np.all(np.isfinite(x_hold), 1)
    if not m.any():
        return {"n": 0}
    lon, lat = (np.abs(v) for v in lonlat_true(x_hold[m] - gt["cam"][m], fr["h"][m]))
    return {"n": int(m.sum()), "lon_mae": float(lon.mean()), "lat_mae": float(lat.mean()),
            "mean2d": float(np.linalg.norm(x_hold[m] - gt["cam"][m], axis=1).mean()), "lon_r5": float((lon <= 5).mean() * 100),
            "note": "fused positions of held-out nodes (zero-information unaries): the odometry-interpolation bound; "
                    "never used for training, curricula or selection"}


def isolation_record(P, stage, **sets):
    """File-name isolation of P1-H: every given key set must avoid the held-out keys."""
    hk = hold_keys(); rec = {"stage": stage}
    for nm, ks in sets.items():
        ks = set(map(str, ks)); rec[nm] = {"n": len(ks), "overlap": len(ks & hk)}
    rec["pass"] = all(v["overlap"] == 0 for k, v in rec.items() if isinstance(v, dict))
    p = OUT / "stageC" / P / "isolation.json"; hist = read_json(p, []); hist = [h for h in hist if h["stage"] != stage] + [rec]
    atomic_write_json(p, hist)
    if not rec["pass"]:
        fail("holdout_isolation", f"{P} {stage}: {rec}")
    return rec


def write_curr(P, k, F, idx, keys):
    SB.write_curriculum(P, k, F, idx, keys)
    if P == "P1H":
        z = np.load(OUT / "stageC" / P / f"curriculum_r{k}.npz")
        act = z["key"][z["rank"] >= 0]
        isolation_record(P, f"curriculum_r{k}", curriculum_keys=z["key"], active_keys=act)


def cmd_fuse(a):
    from axis_infer import run_units_axis
    dec = read_json(OUT / "stageA" / "decision_v1c.json")
    if not dec or not dec.get("start_ckpt"):
        fail("stageA_decision", "stageA/decision_v1c.json missing or no start checkpoint")
    ck = dec["start_ckpt"]
    run_units_axis("teachers", "stageAp", ck, ["test2", "test1", "sval"], seeds=(0, 1, 2))
    res = {"teacher_a": "stage-A' axis student (main estimate: N1 absolute heads / IRS a0.5 N10 R5 seeds 0-2 mean conditioned heads; sigma_lon = distribution std at the estimate)", "ckpt": ck,
           "use_student_sigma": True, "splits": {}}
    for sp in ("test2", "test1", "sval"):
        fr = load_frames(sp); prior = load_prior(sp); odo = load_odo(sp)
        T = teacher_table(load_unit("teachers", "stageAp", sp), sp)
        idx = np.arange(len(fr["key"]))
        F, calib, solver = SB.fuse_set(T, prior, odo, fr["drive"], idx, True, a.procs)
        SB.save_fused(OUT / "stageB" / f"fused_{sp}.npz", F)
        atomic_write_json(OUT / "stageB" / f"calib_{sp}.json", {"calibration": calib, "solver": solver, "s_used": F["s_used"]})
        nonconv = [k for d in solver.values() for k, c in d["converged"].items() if not c]
        log(f"stage B' {sp}: fused {len(idx)} frames, k per drive " +
            ", ".join(f"{d[-9:-5]}={c['k']:.2f}({c['status'][:5]})" for d, c in calib.items() if not d.startswith("_")) +
            f"; IRLS non-converged chains: {len(nonconv)}")
        tab, _, _ = SB.diagnose(F, sp, idx, T["pa"], "stageBp")
        best = load_unit("teachers", "best", sp)["pred"]
        tab_b, _, _ = SB.diagnose(F, sp, idx, best, "stageBp_vs_best_single")
        tab["single_best_pth_lon_mae"] = tab_b["single_lon_mae"]
        tab["non_converged"] = nonconv
        res["splits"][sp] = tab
    g = res["splits"]["test2"]
    res["gate"] = {"fused_lon_mae_easiest50": g["fused_lon_mae_easiest50"], "ratio_fused_vs_single_lon": g["ratio_fused_vs_single_lon"],
                   "pass": g["pass"], "rule": "easiest-50 % (by |r_lon|) fused lon MAE <= 3.0 m AND overall fused lon MAE <= 0.6 x single-frame (teacher a) on test2"}
    # ---- P1-H: adapted frames only, held-out frames as zero-information nodes
    from v1c_fuse import fuse_set_h
    fr = load_frames("test2"); hold = hold_mask(); n = len(fr["key"]); allidx = np.arange(n); ad = allidx[~hold]
    T = teacher_table(load_unit("teachers", "stageAp", "test2"), "test2")
    Fh, calh, solh, xh = fuse_set_h(T, load_prior("test2"), load_odo("test2"), fr["drive"], allidx, hold, True, a.procs)
    SB.save_fused(OUT / "stageB" / "fused_test2_P1H.npz", Fh)
    atomic_write_json(OUT / "stageB" / "calib_test2_P1H.json", {"calibration": calh, "solver": solh})
    tabh, _, _ = SB.diagnose(Fh, "test2", ad, T["pa"], "stageBp_P1H_adapted")
    res["P1H"] = {"adapted": tabh, "held_out_interpolation": interp_diag(xh, hold),
                  "max_info_hold_per_m2": max(v["max_info_hold_per_m2"] for v in solh.values())}
    atomic_write_json(OUT / "stageB" / "gate.json", res)
    log(f"GATE B': easiest-50 % fused lon {g['fused_lon_mae_easiest50']:.2f} m (<= 3.0), fused/single lon "
        f"{g['ratio_fused_vs_single_lon']:.3f} (<= 0.6) -> {'PASS' if g['pass'] else 'FAIL'}; P1-H adapted fused lon "
        f"{tabh.get('fused_lon_mae', float('nan')):.2f}, held-out interpolation lon {res['P1H']['held_out_interpolation'].get('lon_mae', float('nan')):.2f} m")
    # ---- round-0 curricula + pseudo-label quality
    F = SB.load_fused(OUT / "stageB" / "fused_test2.npz")
    write_curr("P1", 0, F, allidx, fr["key"])
    write_curr("P1H", 0, Fh, ad, fr["key"])
    isolation_record("P1H", "stageB_fusion", fused_rows_with_labels=fr["key"][np.all(np.isfinite(Fh["x_crop"]), 1)])
    for P, FF, ii in (("P1", F, allidx), ("P1H", Fh, ad)):
        d = OUT / "stageC" / P; hist = read_json(d / "pseudo_label_quality.json", {})
        hist["r0"] = {"round_refused": 0, "refused": SB.quality_vs_gt(FF, "test2", ii)}
        if P == "P1H":
            hist["r0"]["held_out_interpolation"] = res["P1H"]["held_out_interpolation"]
        atomic_write_json(d / "pseudo_label_quality.json", hist)
    if not g["pass"] and not a.ignore_gate:
        return 10
    return 0


def cmd_em(a):
    from axis_infer import run_units_axis
    from v1c_fuse import fuse_set_h
    fr = load_frames("test2"); n = len(fr["key"]); allidx = np.arange(n)
    hold = hold_mask() if a.protocol == "P1H" else np.zeros(n, bool)
    idx = allidx[~hold]
    tag = f"em_{a.protocol}_r{a.round}"
    run_units_axis(tag, "student", a.ckpt, ["test2"], seeds=(0, 1, 2), idx_of=lambda sp: idx)
    u = load_unit(tag, "student", "test2")
    if a.protocol == "P1H":
        isolation_record("P1H", f"em_r{a.round}_teacher_a_inference", inferred_frames=fr["key"][u["idx"]])
    full = expand(u, n, idx)
    T = teacher_table(full, "test2")
    d = OUT / "stageC" / a.protocol
    q = {"round_refused": a.round + 1}
    if a.protocol == "P1H":
        F, calib, solver, xh = fuse_set_h(T, load_prior("test2"), load_odo("test2"), fr["drive"], allidx, hold, True, a.procs)
        isolation_record("P1H", f"em_r{a.round}_fusion", fused_rows_with_labels=fr["key"][np.all(np.isfinite(F["x_crop"]), 1)])
    else:
        F, calib, solver = SB.fuse_set(T, load_prior("test2"), load_odo("test2"), fr["drive"], idx, True, a.procs)
    SB.save_fused(d / f"fused_r{a.round + 1}.npz", F)
    atomic_write_json(d / f"calib_r{a.round + 1}.json", {"calibration": calib, "solver": solver})
    if a.round + 1 < NR:
        write_curr(a.protocol, a.round + 1, F, idx, fr["key"])
    # ---- diagnostics (GT; never fed back)
    q["refused"] = SB.quality_vs_gt(F, "test2", idx)
    from v_frames import lonlat_true
    gt = load_gt("test2", "diagnostics"); prior = load_prior("test2")
    p_ = full["main"][idx]
    zs = prior["C"][idx] + p_[:, :1] * prior["ex"][idx] + p_[:, 1:2] * prior["ey"][idx]
    lon, lat = (np.abs(v) for v in lonlat_true(zs - gt["cam"][idx], fr["h"][idx]))
    q["student_single"] = {"lon_mae": float(lon.mean()), "lat_mae": float(lat.mean()), "protocol": "main"}
    if a.protocol == "P1H":
        q["held_out_interpolation"] = interp_diag(xh, hold)
    hist = read_json(d / "pseudo_label_quality.json", {}); hist[f"r{a.round + 1}"] = q
    atomic_write_json(d / "pseudo_label_quality.json", hist)
    log(f"EM {a.protocol} after round {a.round}: fused lon {q['refused']['lon_mae']:.2f} m, student single (main) lon "
        f"{q['student_single']['lon_mae']:.2f} m" + (f", held-out interpolation lon {q['held_out_interpolation'].get('lon_mae', float('nan')):.2f} m"
                                                       if a.protocol == "P1H" else ""))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fuse", "em"])
    ap.add_argument("--protocol", default="P1", choices=["P1", "P1H"]); ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("STAT_PROCS", 6)))
    ap.add_argument("--ignore-gate", action="store_true", help="smoke only")
    a = ap.parse_args()
    return cmd_fuse(a) if a.cmd == "fuse" else cmd_em(a)


if __name__ == "__main__":
    sys.exit(main())
