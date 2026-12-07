#!/usr/bin/env python3
"""Stage B (multi-teacher fusion + gate + round-0 curricula) and the EM re-fusion after each stage-C round.

  python stage_b.py fuse                       teachers -> fused labels for test2 (target) / test1 / sval, gate
  python stage_b.py em --protocol P1 --round k student of round k -> re-fuse its target set -> curriculum k+1

Fusion / labelling never reads ground truth (load_gt is only called in the diagnostic functions, which run after
the labels are written, and their output is never read back by the labelling code).
Exit code 10 = gate failed (run_v.sh then writes the diagnostic report and stops the round, prompt §3.4).
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

import curriculum as CU
import fuse_trajectory as FT
from v_common import FOLDS, OUT, atomic_npz, atomic_write_json, fail, log, read_json, spearman
from v_frames import load_frames, load_gt, load_odo, load_prior

FIELDS = ("x", "P", "x_crop", "var_crop", "r", "r_loo", "var_loo_crop", "w", "z", "sig_lon", "sig_lat", "spread", "k",
          "chain_to_anchor", "zw", "x_loo")


def protocol_idx(protocol, drives):
    if protocol in ("P1", "P1C0", "P1C1"):             # V1b arms of P1 share the target set
        return np.arange(len(drives))
    fold = {"P2A": "A", "P2B": "B"}[protocol]
    return np.flatnonzero(np.isin(drives, FOLDS[fold]))


def teacher_table(units_a, u_b, u_c, kind_a):
    """(a) student / best.pth seed-mean, (b) dense main + along-u std, (c) O2 seed-mean."""
    T = {"pa": units_a["pred_mean"], "pb": u_b["main"], "pc": u_c["pred_mean"], "s_dense": u_b["std_u"]}
    T["s_student"] = units_a["sig"][:, 0] if kind_a == "aniso" and "sig" in units_a else np.full(len(T["pa"]), np.nan)
    return T


# ---------------------------------------------------------------- parallel fusion per drive
_G = {}


def _drive_job(args):
    d, ii, k_fixed = args
    T, prior, odo, use_s = _G["T"], _G["prior"], _G["odo"], _G["use_s"]
    s = T["s_student"] if use_s else T["s_dense"]
    if k_fixed is None:
        k, r, st, tr = FT.calibrate_k(T["pa"], T["pb"], T["pc"], s, prior, odo, ii)
        cal = {"k": k, "ratio": r, "status": st, "n": int(len(ii)), "mode": "per_drive", "trace": tr}
    else:
        k = k_fixed; cal = None
    z, sl, sa, spread = FT.unaries(T["pa"][ii], T["pb"][ii], T["pc"][ii], s[ii], k)
    zz = np.zeros_like(T["pa"]); zz[ii] = z
    SL = np.full(len(zz), np.nan); SA = np.full(len(zz), np.nan); SL[ii] = sl; SA[ii] = sa
    F = FT.fuse(zz, SL, SA, prior, odo, ii)
    if cal is None:
        cal = {"k": k, "ratio": FT.loo_ratio(F, SL, ii), "status": "pooled_small_drives", "n": int(len(ii)), "mode": "pooled"}
    F["chain_to_anchor"] = FT.chain_len_to_anchor(odo, np.nan_to_num(F["w"][:, 0], nan=0.0), ii)
    part = {k_: F[k_][ii] for k_ in ("x", "P", "x_crop", "var_crop", "r", "r_loo", "var_loo_crop", "w", "zw", "x_loo", "chain_to_anchor")}
    part.update(z=z, sig_lon=sl, sig_lat=sa, spread=spread, k=np.full(len(ii), k))
    return d, ii, part, cal, {"iters": F["iters"], "converged": F["converged"]}


def fuse_set(T, prior, odo, drives, idx, use_s, procs, min_frames=100):
    N = len(drives)
    out = {"x": np.full((N, 2), np.nan), "P": np.full((N, 2, 2), np.nan), "x_crop": np.full((N, 2), np.nan),
           "var_crop": np.full((N, 2), np.nan), "r": np.full((N, 2), np.nan), "r_loo": np.full((N, 2), np.nan),
           "var_loo_crop": np.full((N, 2), np.nan), "w": np.full((N, 2), np.nan), "z": np.full((N, 2), np.nan),
           "sig_lon": np.full(N, np.nan), "sig_lat": np.full(N, np.nan), "spread": np.full((N, 2), np.nan),
           "k": np.full(N, np.nan), "chain_to_anchor": np.full(N, np.inf), "zw": np.full((N, 2), np.nan),
           "x_loo": np.full((N, 2), np.nan)}
    s = T["s_student"] if use_s else T["s_dense"]
    if not np.all(np.isfinite(s[idx])):
        fail("fusion_scale", f"longitudinal scale ({'student sigma' if use_s else 'dense std'}) not finite on the target set")
    ds = sorted(set(drives[idx].tolist()))
    small = [d for d in ds if (drives[idx] == d).sum() < min_frames]
    calib, solver = {}, {}
    _G.update(T=T, prior=prior, odo=odo, use_s=use_s)
    jobs = []
    k_small = None
    if small:
        sm = idx[np.isin(drives[idx], small)]
        k_small, r, st, tr = FT.calibrate_k(T["pa"], T["pb"], T["pc"], s, prior, odo, sm)
        calib["_pooled_small"] = {"k": k_small, "ratio": r, "status": st, "drives": small, "n": int(len(sm))}
    for d in ds:
        ii = idx[drives[idx] == d]
        jobs.append((d, ii, k_small if d in small else None))
    jobs.sort(key=lambda j: -len(j[1]))
    if procs > 1 and len(jobs) > 1:
        with Pool(min(procs, len(jobs))) as pool:
            results = pool.map(_drive_job, jobs)
    else:
        results = [_drive_job(j) for j in jobs]
    for d, ii, part, cal, sv in results:
        for k_, v in part.items():
            out[k_][ii] = v
        calib[d] = cal; solver[d] = sv
    out["s_used"] = "student_sigma" if use_s else "dense_std_u"
    return out, calib, solver


def save_fused(path, F):
    atomic_npz(path, **{k: v for k, v in F.items() if isinstance(v, np.ndarray)})


def load_fused(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- diagnostics (GT)
def diagnose(F, split, idx, P_single, tag):
    gt = load_gt(split, "diagnostics"); fr = load_frames(split); prior = load_prior(split); odo = load_odo(split)
    F = dict(F); F["seg_len"] = FT.seg_lengths(odo, idx)
    tab, lon_f, lat_f = FT.gate_table(F, gt["cam"], fr["h"], prior, P_single, idx, fr["drive"])
    tab["tag"] = tag; tab["split"] = split
    return tab, lon_f, lat_f


def quality_vs_gt(F, split, idx):
    """Pseudo-label quality on the target set (diagnosis only)."""
    from v_frames import lonlat_true
    gt = load_gt(split, "diagnostics"); fr = load_frames(split)
    e = F["x"][idx] - gt["cam"][idx]
    lon, lat = (np.abs(v) for v in lonlat_true(e, fr["h"][idx]))
    return {"n": int(len(idx)), "lon_mae": float(lon.mean()), "lat_mae": float(lat.mean()),
            "mean2d": float(np.linalg.norm(e, axis=1).mean()), "lon_r1": float((lon <= 1).mean() * 100),
            "lon_r5": float((lon <= 5).mean() * 100)}


# ---------------------------------------------------------------- commands
def cmd_fuse(a):
    from v_specs import stage_a_decision
    from v_units import load_unit
    dec = stage_a_decision()
    kind_a = "aniso" if dec["use_aniso_head"] else "orig"
    name_a = "stageA" if kind_a == "aniso" else "best"
    use_s = bool(dec["use_aniso_head"] and dec["use_student_sigma"])
    res = {"teacher_a": name_a, "use_student_sigma": use_s, "decision": dec, "splits": {}}
    for sp in ("test2", "test1", "sval"):
        fr = load_frames(sp); prior = load_prior(sp); odo = load_odo(sp)
        T = teacher_table(load_unit("teachers", name_a, sp), load_unit("teachers", "A1", sp), load_unit("teachers", "O2", sp), kind_a)
        idx = np.arange(len(fr["key"]))
        F, calib, solver = fuse_set(T, prior, odo, fr["drive"], idx, use_s, a.procs)
        save_fused(OUT / "stageB" / f"fused_{sp}.npz", F)
        atomic_write_json(OUT / "stageB" / f"calib_{sp}.json", {"calibration": calib, "solver": solver, "s_used": F["s_used"]})
        nonconv = [k for d in solver.values() for k, c in d["converged"].items() if not c]
        log(f"stage B {sp}: fused {len(idx)} frames, k per drive " +
            ", ".join(f"{d[-9:-5]}={c['k']:.2f}({c['status'][:5]})" for d, c in calib.items() if not d.startswith("_")) +
            f"; IRLS non-converged chains: {len(nonconv)}")
        # ---- labels written; diagnostics below (GT; never fed back)
        tab, _, _ = diagnose(F, sp, idx, T["pa"], "stageB")
        best = load_unit("teachers", "best", sp)["pred"]
        tab_b, _, _ = diagnose(F, sp, idx, best, "stageB_vs_best_single")
        tab["single_best_pth_lon_mae"] = tab_b["single_lon_mae"]
        tab["iteration_stats"] = {"chains": sum(len(d["iters"]) for d in solver.values()),
                                  "max_iters": max((max(d["iters"].values()) for d in solver.values() if d["iters"]), default=0),
                                  "non_converged": nonconv, "criterion": "max |dx| < 1e-3 m, <= 50 IRLS iterations"}
        res["splits"][sp] = tab
    g = res["splits"]["test2"]
    res["gate"] = {"fused_lon_mae_easiest50": g["fused_lon_mae_easiest50"], "ratio_fused_vs_single_lon": g["ratio_fused_vs_single_lon"],
                   "pass": g["pass"], "rule": "easiest-50 % (by |r_lon|) fused lon MAE <= 3.0 m AND overall fused lon MAE <= 0.6 x single-frame (teacher a) on test2"}
    atomic_write_json(OUT / "stageB" / "gate.json", res)
    log(f"GATE: easiest-50 % fused lon {g['fused_lon_mae_easiest50']:.2f} m (<= 3.0), fused/single lon "
        f"{g['ratio_fused_vs_single_lon']:.3f} (<= 0.6) -> {'PASS' if g['pass'] else 'FAIL'}")
    # round-0 curricula (built from the label file only)
    F = load_fused(OUT / "stageB" / "fused_test2.npz"); fr = load_frames("test2")
    for P in ("P1", "P2A", "P2B"):
        idx = protocol_idx(P, fr["drive"])
        if len(idx) == 0:
            log(f"curriculum {P}: no target frames in this mode -> skipped"); continue
        write_curriculum(P, 0, F, idx, fr["key"])
    if not g["pass"] and not a.ignore_gate:
        return 10
    return 0


def write_curriculum(P, k, F, idx, keys):
    C = CU.build(F, idx, keys)
    chk = CU.checks(C)
    d = OUT / "stageC" / P; d.mkdir(parents=True, exist_ok=True)
    atomic_npz(d / f"curriculum_r{k}.npz", **{x: v for x, v in C.items()})
    atomic_write_json(d / f"curriculum_r{k}.json", {"checks": chk, "n_round": C["n_round"].tolist(),
                                                     "w_mean": float(C["w"].mean()), "smooth_sigma_median": np.median(C["smooth_sigma"], 0).tolist()})
    if not chk["pass"]:
        fail("curriculum_checks", f"{P} r{k}: {chk}")
    log(f"curriculum {P} r{k}: {len(idx)} targets, rounds {C['n_round'].tolist()}, excluded {chk['n_excluded_out_of_range']}")


def cmd_em(a):
    """After stage-C round k of protocol P: student -> teacher (a), (b)/(c) fixed, re-fuse, curriculum k+1."""
    from teachers_infer import run_units
    from v_units import load_unit
    from v_specs import model_spec, stage_a_decision
    dec = stage_a_decision()
    kind = "aniso" if dec["use_aniso_head"] else "orig"
    use_s = bool(dec["use_aniso_head"] and dec["use_student_sigma"])
    fr = load_frames("test2"); idx = protocol_idx(a.protocol, fr["drive"])
    tag = f"em_{a.protocol}_r{a.round}"
    run_units(tag, {"student": model_spec(a.ckpt, kind)}, ["test2"], idx_of=lambda sp: idx)
    u = load_unit(tag, "student", "test2")
    full = {k: np.full((len(fr["key"]),) + v.shape[1:], np.nan) for k, v in u.items() if k not in ("pred_seeds",)}
    for k in full:
        full[k][idx] = u[k]
    T = teacher_table(full, load_unit("teachers", "A1", "test2"), load_unit("teachers", "O2", "test2"), kind)
    F, calib, solver = fuse_set(T, load_prior("test2"), load_odo("test2"), fr["drive"], idx, use_s, a.procs)
    d = OUT / "stageC" / a.protocol
    save_fused(d / f"fused_r{a.round + 1}.npz", F)
    atomic_write_json(d / f"calib_r{a.round + 1}.json", {"calibration": calib, "solver": solver})
    if a.round + 1 < len(CU.FRACTIONS):
        write_curriculum(a.protocol, a.round + 1, F, idx, fr["key"])
    # diagnostics (GT): pseudo-label quality of this round's re-fusion and of the labels used in round k
    q = {"round_refused": a.round + 1, "refused": quality_vs_gt(F, "test2", idx),
         "student_single": None}
    from v_frames import lonlat_true
    gt = load_gt("test2", "diagnostics"); prior = load_prior("test2")
    zs = prior["C"][idx] + full["pred"][idx][:, :1] * prior["ex"][idx] + full["pred"][idx][:, 1:2] * prior["ey"][idx]
    lon, lat = (np.abs(v) for v in lonlat_true(zs - gt["cam"][idx], fr["h"][idx]))
    q["student_single"] = {"lon_mae": float(lon.mean()), "lat_mae": float(lat.mean())}
    hist = read_json(d / "pseudo_label_quality.json", {})
    hist[f"r{a.round + 1}"] = q
    atomic_write_json(d / "pseudo_label_quality.json", hist)
    log(f"EM {a.protocol} after round {a.round}: fused lon {q['refused']['lon_mae']:.2f} m, student single lon {q['student_single']['lon_mae']:.2f} m")
    return 0


def round0_quality():
    """Pseudo-label quality of the stage-B labels per protocol (diagnosis)."""
    F = load_fused(OUT / "stageB" / "fused_test2.npz"); fr = load_frames("test2")
    for P in ("P1", "P2A", "P2B"):
        idx = protocol_idx(P, fr["drive"])
        if len(idx) == 0:
            continue
        d = OUT / "stageC" / P; hist = read_json(d / "pseudo_label_quality.json", {})
        hist["r0"] = {"round_refused": 0, "refused": quality_vs_gt(F, "test2", idx)}
        atomic_write_json(d / "pseudo_label_quality.json", hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fuse", "em"])
    ap.add_argument("--protocol", default="P1"); ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("STAT_PROCS", 6)))
    ap.add_argument("--ignore-gate", action="store_true", help="smoke only")
    a = ap.parse_args()
    if a.cmd == "fuse":
        rc = cmd_fuse(a)
        round0_quality()
        return rc
    return cmd_em(a)


if __name__ == "__main__":
    sys.exit(main())
