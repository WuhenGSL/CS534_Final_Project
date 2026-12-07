#!/usr/bin/env python3
"""test1 transductive adaptation: one GT evaluation after the checkpoint was locked (selection.json must exist).

    python t1ad_eval.py     -> OUT/t1ad/{eval.json, per_frame.csv, REPORT_T1AD.md, student.pth}

All models on the same 3,773 frames, the same cached deployment-prior inputs and the same decode (IRS a0.5 N10 R5,
fixed per-frame starts): original best.pth, stage A, the selected student, and the fixed teacher (positions as given).
Primary metric: official longitudinal MAE (kitti.engine.evaluate_localization convention, v_common.official_errors);
physical-heading and deployed axes in separate columns (diag_axes). Paired drive-cluster bootstrap of per-frame
differences. Historical acceptance numbers (stageA/acceptance.json, run_pass batch-seeded starts) are listed for the
reproduction comparison only.

T2AD (v2): python t1ad_eval.py --split test2 --dir DIR [--teacher labels.npz] [--per-frame per_frame_wide.csv]
evaluates a T2AD arm on its own deployment inputs the same way (the defaults are the t1ad test1 path, unchanged);
the predictions are also saved (pred_eval.npz) for t2ad_eval.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys

import numpy as np

import diag_axes as AX
import diag_common as D
import t1ad_fit as TF
from t1ad_fit import STOP_FIT, teacher_all
from v_common import OUT, atomic_write_json, boot_ci, fail, log, read_json

SP, TA = TF.SP, TF.TA


def deploy(path, kind, n, sp=None, idx=None):
    """Deployed decode of a checkpoint on rows idx (default 0..n-1) of split sp (default the configured split)."""
    import torch
    from aniso_head import build_student
    from teachers_infer import gpu_norm
    sp = sp or SP
    m = build_student(path, kind, reinit=False)[0].cuda().eval(); idx = np.arange(n) if idx is None else np.asarray(idx)
    q0 = D.starts(sp, idx).float(); out = []
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            ii = idx[s:s + 32]; sa, gr = D.load_inputs(sp, ii)
            f = m.encode(gpu_norm(torch.from_numpy(sa).cuda()), gpu_norm(torch.from_numpy(gr).cuda()))
            out.append(D.irs_fixed(m, f, q0[s:s + 32]).cpu().numpy())
    del m; torch.cuda.empty_cache()
    return np.concatenate(out)


def main():
    import argparse
    import os
    from eval_v import labels
    from v_frames import load_frames
    global SP, TA
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None); ap.add_argument("--dir", default=None); ap.add_argument("--teacher", default=None)
    ap.add_argument("--per-frame", default="per_frame.csv")
    a = ap.parse_args()
    TF.configure(a.split, a.dir, a.teacher); SP, TA = TF.SP, TF.TA
    sel = read_json(TA / "selection.json")
    if not sel:
        fail("t1ad_eval", "selection.json missing: the checkpoint must be locked before the GT evaluation", 5)
    if hashlib.sha256(open(TA / "selected.pt", "rb").read()).hexdigest() != sel["selected_sha256"]:
        fail("t1ad_eval", "selected.pt differs from the locked checkpoint")
    fr = load_frames(SP); n = len(fr["key"]); drv = np.asarray(fr["drive"]); idx = np.arange(n)
    T, hold, labelled, _ = teacher_all()
    gt, th, _, keys = labels(SP)
    best = os.environ["BEST_CKPT"]; sa = D.stage_a()
    P = {"best": deploy(best, "orig", n), "stageA": deploy(sa, "aniso", n), "student": deploy(str(TA / "selected.pt"), "aniso", n), "teacher": T.astype(np.float64)}
    rep = float(np.abs(P["student"] - np.load(TA / "pred_selected.npy")).max()) if (TA / "pred_selected.npy").exists() else None
    E = {k: AX.errors(v, gt, SP, idx) for k, v in P.items()}
    def summ(e, m):
        x = AX.summary(e, m)
        return {"n": x["n"], "official_lon_mae": x["official_lon_mae"], "official_lat_mae": x["official_lat_mae"], "err2d_mean": x["err2d_mean"],
                "official_lon_r1": x["official_lon_r1"], "official_lon_r5": x["official_lon_r5"], "phys_lon_mae": x["phys_lon_mae"], "deploy_lon_mae": x["deploy_lon_mae"]}
    allm = np.ones(n, bool)
    R = {"selection": sel, "reload_vs_training_pred_max_abs_m": rep, "main": {k: summ(e, allm) for k, e in E.items()},
         "old_adapted": {k: summ(e, ~hold) for k, e in E.items()}, "old_hold": {k: summ(e, hold) for k, e in E.items()},
         "per_drive": {g: {k: summ(e, drv == g) for k, e in E.items()} for g in sorted(set(drv.tolist()))}}
    acc = read_json(OUT / "stageA" / "acceptance.json") or {}
    R["historical_acceptance"] = acc
    R["contrasts"] = {f"student - {b}": {"official_lon": boot_ci(E["student"]["official_lon"] - E[b]["official_lon"], drv),
                                         "err2d": boot_ci(E["student"]["err2d"] - E[b]["err2d"], drv)} for b in ("best", "stageA")}
    d = P["student"] - T; fit_mean = float(np.linalg.norm(d, axis=1).mean())
    proj = AX.errors(P["student"], T, SP, idx)["official_lon"].mean()
    lhs = R["main"]["student"]["official_lon_mae"]; bound = R["main"]["teacher"]["official_lon_mae"] + proj
    R["triangle"] = {"student_lon": lhs, "teacher_lon_plus_mean_abs_proj": float(bound), "teacher_lon_plus_fit_mean2d": R["main"]["teacher"]["official_lon_mae"] + fit_mean,
                     "fit_mean2d": fit_mean, "holds": bool(lhs <= bound + 1e-9)}
    if not R["triangle"]["holds"]:
        fail("t1ad_triangle", json.dumps(R["triangle"]))
    b, s_ = R["main"]["best"]["official_lon_mae"], R["main"]["student"]["official_lon_mae"]
    R["conclusion"] = {"improves_full_test1_vs_best": s_ < b, "official_lon_diff_vs_best": s_ - b,
                       "drive_ci_vs_best": R["contrasts"]["student - best"]["official_lon"]["drive_ci"],
                       "improves_vs_stageA": s_ < R["main"]["stageA"]["official_lon_mae"]}
    atomic_write_json(TA / "eval.json", R)
    np.savez(TA / "pred_eval.npz", **P)
    with open(TA / a.per_frame, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_index", "key", "drive", "old_hold"] + [f"{m}_{c}" for m in P for c in ("x", "y")] +
                   [f"{m}_{k}" for m in P for k in ("err2d", "official_lon", "official_lat", "phys_lon", "phys_lat", "deploy_lon", "deploy_lat")])
        for i in range(n):
            w.writerow([i, keys[i], drv[i], int(hold[i])] + [f"{P[m][i, c]:.4f}" for m in P for c in (0, 1)] +
                       [f"{E[m][k][i]:.4f}" for m in P for k in ("err2d", "official_lon", "official_lat", "phys_lon", "phys_lat", "deploy_lon", "deploy_lat")])
    shutil.copyfile(TA / "selected.pt", TA / "student.pth")
    report(R)
    log(f"t1ad eval: official lon best {b:.4f} -> student {s_:.4f} m (diff {s_ - b:+.4f}, drive CI {R['conclusion']['drive_ci_vs_best']})")
    return 0


def report(R):
    f = lambda x, k=4: "–" if x is None else f"{x:.{k}f}"
    s = R["selection"]
    n_ = R["main"]["best"]["n"]
    L = [f"# {SP} transductive adaptation — fixed V2 round-0 teacher, full {SP} ({n_:,} frames)\n",
         f"**Transductive**: the unlabelled {SP} images (all frames, incl. the old hold-out) were used for adaptation; this is not unseen-frame or "
         "unseen-road generalisation, and the setting / thresholds were designed with earlier test1 audit feedback.\n",
         f"Locked checkpoint: epoch {s['selected_epoch']} (fit_mean2d {f(s['selected_fit_mean2d'], 3)} m; stop: {s['stop_reason']}; {s['epochs_done']} epochs, "
         f"{s['steps']} steps, visits per frame {s['visits_per_frame']}, {f(s['train_hours'], 2)} h; sha {s['selected_sha256'][:12]}). "
         f"Sufficient condition fit_mean2d <= {STOP_FIT} m met: {s['sufficient_condition_met']}. BN stats unchanged: {s['bn_running_stats_unchanged']}. "
         f"Reload vs training prediction max |d| {f(R['reload_vs_training_pred_max_abs_m'], 6)} m.\n",
         f"## Full {SP} (same frames, inputs, decode)\n\n| model | official lon MAE | official lat MAE | 2D mean | lon R@1 | lon R@5 | phys lon MAE | deploy lon MAE |\n|---|---|---|---|---|---|---|---|"]
    for k, x in R["main"].items():
        L.append(f"| {k} | {f(x['official_lon_mae'])} | {f(x['official_lat_mae'])} | {f(x['err2d_mean'])} | {f(x['official_lon_r1'], 1)} | {f(x['official_lon_r5'], 1)} | "
                 f"{f(x['phys_lon_mae'])} | {f(x['deploy_lon_mae'])} |")
    L.append("\n| contrast | official lon diff | drive CI | 2D diff | drive CI |\n|---|---|---|---|---|")
    for k, c in R["contrasts"].items():
        a, b = c["official_lon"], c["err2d"]
        L.append(f"| {k} | {a['mean_diff']:+.4f} | [{a['drive_ci'][0]:+.4f}, {a['drive_ci'][1]:+.4f}] | {b['mean_diff']:+.4f} | [{b['drive_ci'][0]:+.4f}, {b['drive_ci'][1]:+.4f}] |")
    t = R["triangle"]
    L.append(f"\nTriangle check: student lon {f(t['student_lon'])} <= teacher lon + mean|u·(S−T)| = {f(t['teacher_lon_plus_mean_abs_proj'])} "
             f"(<= teacher lon + fit_mean2d {f(t['teacher_lon_plus_fit_mean2d'])}): {t['holds']}.\n")
    for part in ("old_adapted", "old_hold"):
        L.append(f"Descriptive, {part} frames (both adapted now): " + ", ".join(f"{k} {f(x['official_lon_mae'])}" for k, x in R[part].items()))
    L.append("\n## Per drive (official lon MAE)\n\n| drive | n | best | stage A | student | teacher |\n|---|---|---|---|---|---|")
    for g, x in R["per_drive"].items():
        L.append(f"| {g} | {x['best']['n']} | {f(x['best']['official_lon_mae'])} | {f(x['stageA']['official_lon_mae'])} | {f(x['student']['official_lon_mae'])} | {f(x['teacher']['official_lon_mae'])} |")
    h = R.get("historical_acceptance") or {}
    L.append(f"\nHistorical acceptance (run_pass, batch-seeded IRS starts; for the reproduction comparison only): {json.dumps(h)[:600]}\n")
    c = R["conclusion"]
    L.append(f"**Conclusion:** full {SP} official lon MAE {'improves' if c['improves_full_test1_vs_best'] else 'does not improve'} vs the original best "
             f"({c['official_lon_diff_vs_best']:+.4f} m, drive-cluster CI [{c['drive_ci_vs_best'][0]:+.4f}, {c['drive_ci_vs_best'][1]:+.4f}]); "
             f"vs stage A: {'better' if c['improves_vs_stageA'] else 'not better'}. Single-frame student (student.pth); inference loads no teacher and no frame table.\n")
    (TA / ("REPORT_T1AD.md" if SP == "test1" else f"REPORT_{SP}.md")).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
