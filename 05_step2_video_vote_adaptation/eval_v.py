#!/usr/bin/env python3
"""V1 evaluation (single-frame inference only: one ground image + one aerial crop; IRS a0.5 N10 R5 seed 0, and N1).

  python eval_v.py stageA      stage-A acceptance + decision.json (head kept? student sigma used in fusion?)
  python eval_v.py final       all models x splits in one pass per split; P2 union; contrasts; strata; calibration;
                               same-tile pair recovery; latency; per-sample CSVs; eval_summary.json
Decision rules (agreed): the original head is used for the rest of the round only if the ACCURACY acceptance fails
(test2 2D mean and lon MAE within +0.10 m of best.pth, test1 2D mean within +0.10 m). The Spearman rule
(sigma_lon vs |lon error| >= 0.30 on source_val, pre-registered; test1 / test2 reported) only decides whether the
student's sigma_lon enters the fusion; below it the fusion uses the dense head's std + cross-teacher spread.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys

import numpy as np

from v_common import (FOLDS, OUT, KITTI_ROOT, atomic_write_json, boot_ci, fail, log, metrics, official_errors, read_json,
                      spearman)
from v_frames import load_frames
from v_units import load_unit

SPLITS = ("sval", "test1", "test2")


def labels(split):
    from v_frames import load_gt, official_label_m
    load_gt(split, "eval")
    fr = load_frames(split)
    return official_label_m(fr["gsx"], fr["gsy"], fr["theta"]), fr["theta"], fr["drive"], fr["key"]


def errs(pred, split, idx=None):
    gt, th, drv, _ = labels(split)
    if idx is not None:
        gt, th = gt[idx], th[idx]
    return official_errors(pred, gt, th)


def block(tot, lat, lon, drv):
    out = {"overall": metrics(tot, lat, lon), "per_drive": {}}
    for d in sorted(set(drv.tolist())):
        m = drv == d
        out["per_drive"][d] = metrics(tot[m], lat[m], lon[m])
    pd = out["per_drive"].values()
    out["drive_equal"] = {k: float(np.mean([v[k] for v in pd])) for k in ("mean", "lon_mae", "lat_mae", "lon_r5", "r5")}
    return out


def calib_block(sig, lon, lat):
    s_lon, s_lat = sig[:, 0], sig[:, 1]
    return {"spearman_sig_lon_vs_lon_err": spearman(s_lon, lon), "spearman_sig_lat_vs_lat_err": spearman(s_lat, lat),
            "coverage_lon_1sigma": float((lon <= s_lon).mean()), "coverage_lon_2sigma": float((lon <= 2 * s_lon).mean()),
            "coverage_lat_1sigma": float((lat <= s_lat).mean()), "coverage_lat_2sigma": float((lat <= 2 * s_lat).mean()),
            "gaussian_expected": {"1sigma": 0.683, "2sigma": 0.954}, "median_sig_lon": float(np.median(s_lon)),
            "median_sig_lat": float(np.median(s_lat)), "median_abs_lon_err_over_sig": float(np.median(lon / s_lon))}


# ---------------------------------------------------------------- stage A
def cmd_stage_a(a):
    from teachers_infer import latency, run_units
    from v_specs import builders, ck, model_spec
    sel = [json.loads(l) for l in open(OUT / "stageA" / "run" / "selection_log.jsonl")]
    best_sel = min(sel, key=lambda s: s["sval"]["mean2d"])
    p = best_sel["ckpt"]
    specs = {"best": builders()["best"], "stageA": model_spec(p, "aniso")}
    run_units("stageA_acc", specs, list(SPLITS), seeds=(0,))
    R = {"selected": best_sel, "splits": {}}
    for sp in SPLITS:
        _, _, drv, _ = labels(sp)
        r = {}
        for nm in ("best", "stageA"):
            u = load_unit("stageA_acc", nm, sp)
            tot, lat, lon = errs(u["pred"], sp)
            r[nm] = metrics(tot, lat, lon)
            if nm == "stageA":
                r["calibration"] = calib_block(u["sig"], lon, lat)
        R["splits"][sp] = r
    S = R["splits"]
    acc = {"test2_2d": S["test2"]["stageA"]["mean"] - S["test2"]["best"]["mean"],
           "test2_lon": S["test2"]["stageA"]["lon_mae"] - S["test2"]["best"]["lon_mae"],
           "test1_2d": S["test1"]["stageA"]["mean"] - S["test1"]["best"]["mean"]}
    acc_pass = all(v <= 0.10 for v in acc.values())
    rho = S["sval"]["calibration"]["spearman_sig_lon_vs_lon_err"]
    import torch
    from aniso_head import build_student
    lat_ = latency({"best": build_student(ck("BEST_CKPT"), "orig", reinit=False)[0].cuda(),
                    "stageA": build_student(p, "aniso", reinit=False)[0].cuda()})
    dec = {"use_aniso_head": bool(acc_pass), "use_student_sigma": bool(acc_pass and rho >= 0.30),
           "selected_ckpt": p if acc_pass else None, "selected_epoch": best_sel["epoch"],
           "accuracy_deltas_m": acc, "accuracy_rule": "each delta <= +0.10 m", "accuracy_pass": acc_pass,
           "spearman_sval": rho, "spearman_test1": S["test1"]["calibration"]["spearman_sig_lon_vs_lon_err"],
           "spearman_test2": S["test2"]["calibration"]["spearman_sig_lon_vs_lon_err"], "spearman_rule": ">= 0.30 on source_val",
           "latency_batch1": lat_,
           "fallback": None if acc_pass else "original head for the rest of the round; fusion sigma_lon from the dense head std"}
    R["decision"] = dec
    atomic_write_json(OUT / "stageA" / "acceptance.json", R)
    atomic_write_json(OUT / "stageA" / "decision.json", dec)
    ref = "stageA" if acc_pass else "best"
    atomic_write_json(OUT / "stageA" / "stop_ref.json", {"sval": S["sval"][ref]["mean"], "test1": S["test1"][ref]["mean"],
                                                         "model": ref, "rule": "stage C stops if sval or test1 2D mean degrades by > 0.15 m"})
    log(f"stage A: deltas {', '.join(f'{k} {v:+.3f}' for k, v in acc.items())} -> head {'KEPT' if acc_pass else 'FALLBACK'}; "
        f"Spearman sval {rho:.3f} -> student sigma {'USED' if dec['use_student_sigma'] else 'NOT used'} in fusion; "
        f"latency {lat_['best']['median_ms']:.2f} vs {lat_['stageA']['median_ms']:.2f} ms")
    return 0


# ---------------------------------------------------------------- final
def protocol_selection(P):
    """Lowest source_val 2D mean over every saved checkpoint of the protocol's rounds (before a stop)."""
    cands = []
    for k in range(4):
        rd = OUT / "stageC" / P / f"r{k}"
        f = rd / "selection_log.jsonl"
        if f.exists():
            cands += [json.loads(l) | {"round": k} for l in open(f)]
        res = read_json(rd / "result.json")
        if res and res.get("stopped"):
            break
    if not cands:
        return None
    ref = read_json(OUT / "stageA" / "stop_ref.json") or {}
    ok = [c for c in cands if all(c[sp]["mean2d"] - ref[sp] <= 0.15 for sp in ("sval", "test1") if sp in c and sp in ref)]
    if not ok:
        d = read_json(OUT / "stageA" / "decision.json") or {}
        return {"ckpt": d.get("selected_ckpt") or os.environ.get("BEST_CKPT"), "epoch": 0, "round": -1,
                "note": "every stage-C checkpoint violated the stop rule -> the stage-A model is reported (no adaptation)",
                "sval": {"mean2d": ref.get("sval")}}
    return min(ok, key=lambda s: s["sval"]["mean2d"])


def write_csv(path, names, drv, gt, th, pred, E, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", newline="") as fh:
        w = csv.writer(fh)
        hdr = ["name", "drive", "gt_x_m", "gt_y_m", "theta", "pred_x_m", "pred_y_m", "err2d", "lat_err", "lon_err"]
        ex = extra or {}
        w.writerow(hdr + list(ex))
        for i in range(len(names)):
            w.writerow([names[i], drv[i], *[f"{x:.4f}" for x in (gt[i][0], gt[i][1], th[i], pred[i][0], pred[i][1], E[0][i], E[1][i], E[2][i])],
                        *[f"{v[i]:.4f}" for v in ex.values()]])
    os.replace(tmp, path)


def strata(lon_by_model, split):
    import anchor_diag as AD
    ap = KITTI_ROOT / "osm" / "anchors.json"
    if not ap.exists():
        return {"skipped": f"{ap} missing"}
    anch = json.load(open(ap))
    _, _, _, keys = labels(split)
    da, vis = [], []
    for k in keys:
        e = anch.get(str(k))
        if e is None:
            da.append(np.inf); vis.append(False); continue
        da.append(AD.nearest_along(e["anchors"], e["cam"], e["heading"]))
        vis.append(AD.visible(e["anchors"], e["cam"], e["heading"]) or AD.visible(e.get("inter", []), e["cam"], e["heading"]))
    da, vis = np.array(da), np.array(vis)
    out = {"frac_anchor_within_50m": float((np.abs(da) < 50).mean()), "frac_any_anchor_visible": float(vis.mean()), "models": {}}
    for nm, lon in lon_by_model.items():
        out["models"][nm] = {"by_anchor_distance": AD.binned(lon, da),
                             "anchor_visible": float(lon[vis].mean()) if vis.any() else None,
                             "no_anchor_visible": float(lon[~vis].mean()) if (~vis).any() else None}
    return out


def cmd_final(a):
    import torch
    from teachers_infer import latency, run_units
    from v_specs import builders, ck, model_spec, stage_a_decision
    dec = stage_a_decision(); kind = "aniso" if dec["use_aniso_head"] else "orig"
    specs = {"best": builders()["best"]}
    if kind == "aniso":
        specs["stageA"] = model_spec(dec["selected_ckpt"], "aniso")
    sel = {}
    for P in ("P1", "P2A", "P2B"):
        s = protocol_selection(P)
        if s:
            sel[P] = s; specs[P] = model_spec(s["ckpt"], kind)
    run_units("final", specs, list(SPLITS), seeds=(0,))
    S = {"selection": sel, "decision": dec, "splits": {}, "contrasts": {}, "criteria": {}}
    lonm, per = {}, {}
    for sp in SPLITS:
        gt, th, drv, keys = labels(sp)
        S["splits"][sp] = {}
        for nm in specs:
            u = load_unit("final", nm, sp)
            for tag, pr in (("N10R5", u["pred"]), ("N1", u["n1"])):
                E = errs(pr, sp)
                S["splits"][sp].setdefault(nm, {})[tag] = block(*E, drv)
                ex = {"sig_lon": u["sig"][:, 0], "sig_lat": u["sig"][:, 1]} if tag == "N10R5" and "sig" in u else None
                write_csv(OUT / "eval" / "per_sample" / f"{nm}_{sp}_{tag}.csv.gz", keys, drv, gt, th, pr, E, ex)
                if tag == "N10R5":
                    per[(nm, sp)] = E
            if "sig" in u:
                S["splits"][sp][nm]["calibration"] = calib_block(u["sig"], per[(nm, sp)][2], per[(nm, sp)][1])
        if sp == "test2" and "P2A" in specs and "P2B" in specs:
            inB = np.isin(drv, FOLDS["B"]); inA = np.isin(drv, FOLDS["A"])
            for tag, key in (("N10R5", "pred"), ("N1", "n1")):
                pa, pb = load_unit("final", "P2A", sp)[key], load_unit("final", "P2B", sp)[key]
                pu = np.where(inB[:, None], pa, pb)
                m = inA | inB
                E = errs(pu[m], sp, np.flatnonzero(m))
                S["splits"][sp].setdefault("P2U", {})[tag] = block(*E, drv[m])
                if tag == "N10R5":
                    full = [np.full(len(drv), np.nan) for _ in range(3)]
                    for j in range(3):
                        full[j][m] = E[j]
                    per[("P2U", sp)] = tuple(full)
                    write_csv(OUT / "eval" / "per_sample" / f"P2U_{sp}_N10R5.csv.gz", keys[m], drv[m], gt[m], th[m], pu[m], E)
            su = np.where(inB[:, None], load_unit("final", "P2A", sp)["sig"], load_unit("final", "P2B", sp)["sig"]) if kind == "aniso" else None
            if su is not None:
                S["splits"][sp]["P2U"]["calibration"] = calib_block(su[m], per[("P2U", sp)][2][m], per[("P2U", sp)][1][m])
    # contrasts (paired; drive-cluster + sample bootstrap)
    _, _, drv2, _ = labels("test2")
    pairs = [("P2U", "best"), ("P2U", "stageA"), ("P1", "best"), ("P1", "stageA"), ("stageA", "best")]
    for x, y in pairs:
        if (x, "test2") not in per or (y, "test2") not in per:
            continue
        Ex, Ey = per[(x, "test2")], per[(y, "test2")]
        m = np.isfinite(Ex[2]) & np.isfinite(Ey[2])
        S["contrasts"][f"{x}-{y}"] = {nm: boot_ci(Ex[j][m] - Ey[j][m], drv2[m]) for j, nm in ((2, "lon"), (0, "err2d"), (1, "lat"))}
        S["contrasts"][f"{x}-{y}"]["lon_r5_pt"] = float(((Ex[2][m] <= 5).mean() - (Ey[2][m] <= 5).mean()) * 100)
    # pre-registered criteria
    def crit(x, label):
        if f"{x}-best" not in S["contrasts"]:
            return None
        c = S["contrasts"][f"{x}-best"]; m = np.isfinite(per[(x, "test2")][2])
        bl = per[("best", "test2")][2][m].mean(); xl = per[(x, "test2")][2][m].mean()
        lon_ok = xl <= 0.9 * bl; r5_ok = c["lon_r5_pt"] >= 5.0
        ci_ok = c["lon"]["drive_ci"][1] < 0
        lat_ok = c["lat"]["mean_diff"] <= 0.3
        same = {}
        for sp in ("test1", "sval"):
            mm = x if x != "P2U" else None
            if mm is None:     # P2U: both fold models must keep test1 / source_val
                same[sp] = max(S["splits"][sp][f]["N10R5"]["overall"]["mean"] for f in ("P2A", "P2B")) - S["splits"][sp]["best"]["N10R5"]["overall"]["mean"]
            else:
                same[sp] = S["splits"][sp][x]["N10R5"]["overall"]["mean"] - S["splits"][sp]["best"]["N10R5"]["overall"]["mean"]
        same_ok = all(v <= 0.15 for v in same.values())
        return {"label": label, "lon_mae_rel": float(xl / bl - 1), "lon_mae_minus10pct": bool(lon_ok), "lon_r5_plus5pt": bool(r5_ok),
                "lon_drive_ci_excludes_0": bool(ci_ok), "lat_not_worse_0p3": bool(lat_ok), "same_area_deltas_2d": same,
                "same_area_within_0p15": bool(same_ok), "pass": bool((lon_ok or r5_ok) and ci_ok and lat_ok and same_ok)}
    S["criteria"]["P2_union"] = crit("P2U", "primary: unseen roads of the same city")
    S["criteria"]["P1"] = crit("P1", "adaptation (deployment area seen unlabelled)")
    # strata (anchor distance; >= 50 m bin separates memorisation from generalisation)
    S["strata_test2"] = strata({nm: per[(nm, "test2")][2] for nm in [k for k in ("best", "stageA", "P1") if (k, "test2") in per]}, "test2")
    if ("P2U", "test2") in per and "skipped" not in S["strata_test2"]:
        lu = per[("P2U", "test2")][2]; m = np.isfinite(lu)
        S["strata_test2"]["P2U_note"] = "P2U strata computed on the union frames only"
        S["strata_test2"]["models"]["P2U"] = strata({"P2U": np.where(m, lu, np.nan)}, "test2")["models"]["P2U"]
    # same-tile pair recovery (test2 pairs; frame i's fixed crop for both frames)
    S["pairs_test2"] = pair_recovery(specs, kind, a.n_pairs)
    # latency (student vs best.pth)
    from aniso_head import build_student
    nets = {"best": build_student(ck("BEST_CKPT"), "orig", reinit=False)[0].cuda()}
    for nm in ("P1", "stageA"):
        if nm in specs:
            nets[nm] = specs[nm][0]().cuda()
    S["latency_batch1"] = latency(nets)
    S["pseudo_label_quality"] = {P: read_json(OUT / "stageC" / P / "pseudo_label_quality.json") for P in ("P1", "P2A", "P2B")}
    atomic_write_json(OUT / "eval" / "eval_summary.json", S)
    for nm, c in S["criteria"].items():
        if c:
            log(f"criterion {nm}: {'PASS' if c['pass'] else 'FAIL'} (lon {100 * c['lon_mae_rel']:+.1f} %, CI excl. 0 {c['lon_drive_ci_excludes_0']})")
    return 0


def pair_recovery(specs, kind, n_pairs):
    import torch
    from eval_d import pair_diag
    from train_d import PairDataset
    from v_common import RUNS, eval_mode
    from kitti.data import load_test2_data
    from kitti.utils import get_meter_per_pixel
    p = RUNS / "d1_round1" / "pairs_test2.csv"
    if not p.exists():
        return {"skipped": f"{p} missing"}
    rows = list(csv.DictReader(open(p)))
    fr = load_frames("test2"); keep = set(fr["key"].tolist())
    rows = [r for r in rows if r["name_i"] in keep and r["name_j"] in keep]
    if not rows:
        return {"skipped": "no pairs inside the evaluated test2 frames"}
    tds = load_test2_data(batch_size=8, root=str(KITTI_ROOT), file_path=str(KITTI_ROOT / "test2_files.txt"), num_workers=0).dataset
    mpp = float(get_meter_per_pixel(scale=1))
    out = {}
    nw = int(os.environ.get("INFER_WORKERS", 4))
    for nm in specs:
        if nm in ("P2A", "P2B"):
            continue
        net = specs[nm][0]().cuda()
        pds = PairDataset(str(KITTI_ROOT), rows, tds.satmap_transform, tds.grdimage_transform, mpp, seed=0, fixed=True)
        out[nm] = pair_diag(net, "nll", pds, "cuda", n=n_pairs, nw=nw)
        net.eval()
    if "P2A" in specs and "P2B" in specs:
        res = {}
        for P, fold in (("P2A", "B"), ("P2B", "A")):
            sub = [r for r in rows if r["drive"] in FOLDS[fold]]
            if not sub:
                continue
            net = specs[P][0]().cuda()
            pds = PairDataset(str(KITTI_ROOT), sub, tds.satmap_transform, tds.grdimage_transform, mpp, seed=0, fixed=True)
            res[f"{P}_on_fold{fold}"] = pair_diag(net, "nll", pds, "cuda", n=n_pairs // 2, nw=nw)
        out["P2U"] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stageA", "final"])
    ap.add_argument("--n-pairs", type=int, default=1000)
    a = ap.parse_args()
    from v_common import set_torch_flags
    set_torch_flags()
    return cmd_stage_a(a) if a.cmd == "stageA" else cmd_final(a)


if __name__ == "__main__":
    sys.exit(main())
