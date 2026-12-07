#!/usr/bin/env python3
"""V1c checks (checks_v1c.json; the reused V1 checks -- fusion leak tests, dataset, curricula -- go to checks_v.json).

  python v1c_checks.py init      GPU: head init sanity (mu_lon 0 +- 1e-4, sigma_lon 3 m), f_vis == best.pth (< 1e-4),
                                 distribution std == closed form, soft-target normalisation / clipping flags,
                                 params <= +0.35 M; Tier-1 engine == official dataset for the axis student;
                                 label clipping: fraction of evaluation labels (sval / test1 / test2 GT) outside the bins
  python v1c_checks.py holdout   CPU: P1-H odometry compounding (zero-information nodes == explicit compounding with
                                 the summed covariance, < 1e-3 m; forward/backward round trip < 1e-3 m) on the real
                                 test2 chains; zero / random predictor leak test on the P1-H chains (segment-constant
                                 perturbation, ratio >= 0.9); P1-H labelling path with GT hidden == identical labels;
                                 hold-out isolation of the round-0 curriculum
  python v1c_checks.py runs      after training: step counts, every checkpoint evaluated on sval / test1 / test2,
                                 heads-only backbone unchanged, P1-H isolation records (curricula, EM inference, fusion,
                                 micro-batches), matched steps vs V1b
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from v_common import OUT, SMOKE, fail, log, read_json
from v1c_prep import merge_checks


def _finish(section, out):
    out["pass"] = all(v.get("pass", False) for v in out.values() if isinstance(v, dict))
    merge_checks(section, out)
    if not out["pass"]:
        bad = {k: v for k, v in out.items() if isinstance(v, dict) and not v.get("pass", False)}
        fail(f"v1c_{section}", json.dumps(bad, default=str)[:2500])
    log(f"checks_v1c {section}: pass")


def cmd_init():
    import torch
    import aniso_head as AH
    import teachers_infer as TI
    from axis_head import X_MAX, build_axis, init_check
    from v_frames import load_frames, official_label_m
    from v_specs import ck
    TI.set_torch_flags()
    out = {}
    ma, _ = build_axis(ck("BEST_CKPT"), heads_init=True); mo, _ = AH.build_student(ck("BEST_CKPT"), "orig", reinit=False)
    ma, mo = ma.cuda(), mo.cuda()
    ev = TI.EvalSet("sval", np.arange(32 if SMOKE else 64), False)
    crop = torch.stack([ev[i][0] for i in range(len(ev))]).cuda(); grd = torch.stack([ev[i][1] for i in range(len(ev))]).cuda()
    out["head_init"] = init_check(ma, mo, TI.gpu_norm(crop), TI.gpu_norm(grd))
    out["tier1_engine_axis"] = TI.check_engine(ma, "axis", "test2", 40 if SMOKE else 200)
    lab = {}
    for sp in ("sval", "test1", "test2"):
        fr = load_frames(sp)
        L = np.abs(official_label_m(fr["gsx"], fr["gsy"], fr["theta"]))
        lab[sp] = {"frac_lon_outside": float((L[:, 0] > X_MAX).mean()), "max_abs_lon_m": float(L[:, 0].max()),
                   "frac_lat_outside": float((L[:, 1] > X_MAX).mean()), "max_abs_lat_m": float(L[:, 1].max())}
    out["label_clipping_eval_splits"] = {**lab, "x_max_m": X_MAX, "rule": "< 1 % of labels outside the bin range",
                                         "pass": all(v["frac_lon_outside"] < 0.01 for v in lab.values())}
    _finish("init", out)


def _lon_err(xw, cam, h):
    from v_frames import lonlat_true
    return np.abs(lonlat_true(xw - cam, h)[0])


def cmd_holdout(procs=4):
    import fuse_trajectory as FT
    import v1c_fuse as H
    from v_frames import crop_axes, fwd_right, load_frames, load_gt, load_odo, load_prior
    fr = load_frames("test2"); odo = load_odo("test2"); prior = load_prior("test2"); n = len(fr["key"])
    hold = np.load(OUT / "stageC" / "P1H" / "holdout_mask.npy"); allidx = np.arange(n)
    out = {}
    # 1. compounding: zero-information nodes vs explicit compounded chain (robust weights off, c = 1e9)
    rng = np.random.default_rng(5)
    z = rng.normal(0, [5.0, 2.0], (n, 2)); sl = rng.uniform(3, 8, n); sa = rng.uniform(1, 2, n)
    z[hold] = 0.0; sl[hold] = H.SIG_HOLD; sa[hold] = H.SIG_HOLD
    F = FT.fuse(z, sl, sa, prior, odo, allidx, c=1e9)
    X = H.compounded_smoother(z, sl, sa, prior, odo, allidx, hold)
    m = ~hold & np.all(np.isfinite(X), 1)
    d = float(np.abs(F["x"][m] - X[m]).max())
    rt, ng = H.round_trip(odo, allidx, hold)
    out["odometry_compounding"] = {"max_abs_diff_zero_info_vs_compounded_m": d, "n_adapted": int(m.sum()),
                                   "round_trip_max_m": rt, "n_gaps": ng, "pass": d < 1e-3 and rt < 1e-3 and ng > 0}
    # 2. leak test on the P1-H chains: ONE perturbation per segment -> fused must stay >= 0.9 x centre guess
    gt = load_gt("test2", "diagnostics"); cam, h = gt["cam"], fr["h"]
    seg = fr["seg"]; us = np.unique(seg); r2 = np.random.default_rng(11)
    draw = {s: r2.uniform(-1, 1, 3) for s in us}
    gsx = np.array([draw[s][0] for s in seg]); gsy = np.array([draw[s][1] for s in seg]); th = np.array([draw[s][2] for s in seg])
    h0 = {s: h[np.flatnonzero(seg == s)[0]] for s in us}
    f0 = np.array([fwd_right(h0[s])[0] for s in seg]); r0 = np.array([fwd_right(h0[s])[1] for s in seg])
    C_ = cam + (gsx[:, None] * 20.0) * f0 - (gsy[:, None] * 20.0) * r0
    ex_, ey_ = crop_axes(h, th); pr2 = {"C": C_, "ex": ex_, "ey": ey_}
    res = {}
    for nm, P in (("zero", np.zeros((n, 2))), ("random", rng.normal(0, [5.0, 2.0], (n, 2)))):
        T = {"pa": P.copy(), "pb": P.copy(), "pc": P.copy(), "s_dense": np.full(n, 3.0), "s_student": np.full(n, np.nan)}
        os.environ["V1_HIDE_GT"] = "1"
        try:
            Fz, _, _, _ = H.fuse_set_h(T, pr2, odo, fr["drive"], allidx, hold, False, procs)
        finally:
            os.environ.pop("V1_HIDE_GT", None)
        e = _lon_err(Fz["x"], cam, h); c = _lon_err(C_, cam, h)
        mm = (c > 1.0) & ~hold
        ratio = e[mm] / c[mm]
        res[nm] = {"fused_lon_mae": float(np.nanmean(e[~hold])), "centre_guess_lon_mae": float(c[~hold].mean()),
                   "median_ratio": float(np.median(ratio)), "mean_ratio": float(e[mm].mean() / c[mm].mean()), "n": int(mm.sum()),
                   "pass": bool(np.median(ratio) >= 0.9 and e[mm].mean() / c[mm].mean() >= 0.9)}
    out["leak_test_P1H_chains"] = {**res, "pass": all(v["pass"] for v in res.values()),
                                   "rule": "segment-constant perturbation; median and mean fused / centre-guess lon >= 0.9 (adapted frames)"}
    # 3. structural: the P1-H labelling path with GT hidden gives identical labels
    import curriculum as CU
    T = {"pa": rng.normal(0, [5.0, 2.0], (n, 2)), "s_dense": rng.uniform(2, 6, n), "s_student": rng.uniform(1, 5, n)}
    T["pb"] = T["pa"] + rng.normal(0, 1, (n, 2)); T["pc"] = T["pa"] + rng.normal(0, 1, (n, 2))
    F1, _, _, _ = H.fuse_set_h(T, prior, odo, fr["drive"], allidx, hold, True, procs)
    C1 = CU.build(F1, allidx[~hold], fr["key"])
    os.environ["V1_HIDE_GT"] = "1"
    try:
        F2, _, _, _ = H.fuse_set_h(T, prior, odo, fr["drive"], allidx, hold, True, procs)
        C2 = CU.build(F2, allidx[~hold], fr["key"]); ok = True; err = None
    except RuntimeError as ex:
        ok, err = False, str(ex)
    finally:
        os.environ.pop("V1_HIDE_GT", None)
    same = ok and np.array_equal(np.nan_to_num(F1["x"]), np.nan_to_num(F2["x"])) and np.array_equal(C1["p0"], C2["p0"])
    # held-out teacher values must not matter: perturb them, labels identical
    T3 = {k: v.copy() for k, v in T.items()}
    for k in ("pa", "pb", "pc"):
        T3[k][hold] += 50.0
    T3["s_student"][hold] = np.nan
    F3, _, _, _ = H.fuse_set_h(T3, prior, odo, fr["drive"], allidx, hold, True, procs)
    indep = np.array_equal(np.nan_to_num(F1["x_crop"]), np.nan_to_num(F3["x_crop"]))
    out["structural_P1H"] = {"ran_with_gt_hidden": ok, "error": err, "identical_labels": bool(same),
                             "held_out_teacher_values_ignored": bool(indep), "held_out_label_rows_nan": bool(np.isnan(F1["x_crop"][hold]).all()),
                             "pass": bool(same and indep and np.isnan(F1["x_crop"][hold]).all())}
    # 4. round-0 curriculum isolation
    hk = {l.strip() for l in open(OUT / "stageC" / "P1H" / "holdout_keys.txt") if l.strip()}
    z0 = np.load(OUT / "stageC" / "P1H" / "curriculum_r0.npz")
    ov = len(set(map(str, z0["key"])) & hk)
    out["curriculum_r0_isolation"] = {"n_curriculum": int(len(z0["key"])), "n_holdout": len(hk), "overlap": ov, "pass": ov == 0}
    _finish("holdout", out)


def cmd_runs():
    out = {}
    sched = read_json(OUT / "schedule.json", {})
    for P in ("P1", "P1H"):
        for r in range(6):
            rd = OUT / "stageC" / P / f"r{r}"
            cfg, res = read_json(rd / "config.json"), read_json(rd / "result.json")
            if not cfg or not res:
                continue
            e = {"total_steps": cfg["total_steps"], "steps_run": res["global_step"],
                 "steps_ok": cfg["total_steps"] == cfg["epochs"] * math.ceil(cfg["n_active_target"] / 40) and (SMOKE or res["global_step"] == cfg["total_steps"])}
            if SMOKE:
                e["steps_ok"] = True
            sel = [json.loads(l) for l in open(rd / "selection_log.jsonl")] if (rd / "selection_log.jsonl").exists() else []
            e["checkpoints"] = len(sel)
            e["all_splits_evaluated"] = len(sel) > 0 and all(all(sp in s for sp in ("sval", "test1", "test2")) for s in sel)
            e["no_stop_rule"] = res["stopped"] is None
            e["kind_axis"] = cfg.get("kind") == "axis"
            if P == "P1H":
                iso = res.get("holdout_isolation") or {}
                e["microbatch_isolation"] = iso.get("curriculum_overlap") == 0 and iso.get("n_exclude", 0) > 0
            e["pass"] = all(v for k, v in e.items() if isinstance(v, bool))
            out[f"{P}_r{r}"] = e
    cur = {}
    for P in ("P1", "P1H"):
        for k in range(6):
            j = read_json(OUT / "stageC" / P / f"curriculum_r{k}.json")
            if j is not None:
                cur[f"{P}_r{k}"] = bool(j["checks"]["pass"])
    out["curricula"] = {**cur, "pass": bool(cur) and all(cur.values()),
                        "rule": "curriculum.checks (fractions, nesting, ranking, smoothing covariance) for every round file"}
    iso = read_json(OUT / "stageC" / "P1H" / "isolation.json", [])
    out["P1H_isolation_records"] = {"n_records": len(iso), "stages": [x["stage"] for x in iso], "pass": len(iso) > 0 and all(x["pass"] for x in iso)}
    dec = read_json(OUT / "stageA" / "decision_v1c.json", {})
    td = OUT / "stageA" / dec.get("try", "try1")
    c0, r0 = read_json(td / "A0" / "config.json", {}), read_json(td / "A0" / "result.json", {})
    from v1c_stageA import backbone_diff
    hc = dec.get("head_only_ckpt")
    bd = backbone_diff(hc) if hc else {"identical": False, "error": "no head-only checkpoint in decision_v1c.json"}
    out["heads_only_backbone_unchanged"] = {**bd, "ckpt": hc, "train_v_state_sha (informational)": [c0.get("backbone_sha_start"), r0.get("backbone_sha_end")],
                                            "pass": bool(bd.get("identical"))}
    v1b = sched.get("v1b_P1C0_steps_per_round") or []
    v1c = [read_json(OUT / "stageC" / "P1" / f"r{r}" / "config.json", {}).get("total_steps") for r in range(4)]
    out["matched_steps_vs_v1b"] = {"v1b_P1C0_rounds0_3": v1b, "v1c_P1_rounds0_3": v1c,
                                   "v1b_total": sum(v1b) if v1b else None, "v1c_total": sum(x or 0 for x in v1c),
                                   "pass": True, "note": "reported; rounds 0-3 use the V1b fractions / epochs"}
    _finish("runs", out)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "init":
        cmd_init()
    elif c == "holdout":
        cmd_holdout(int(os.environ.get("STAT_PROCS", 4)))
    elif c == "runs":
        cmd_runs()
    else:
        raise SystemExit(f"unknown {c}")
