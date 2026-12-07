#!/usr/bin/env python3
"""V2 evaluation + report (scoring, reads GT). Single-pass models, IRS a0.5 N10 R5 seed 0 (main) and N1.

    python v2_eval.py        -> OUT/eval/summary_v2.json, OUT/REPORT_V2.md, OUT/eval/per_frame_<arm>_<split>.csv.gz, OUT/figures

Models:
- best.pth and stage A (the V1b aniso student);
- F, S and F-t1 at their last checkpoint (round 3, last segment).

Frame sets: test1_hold (primary), test1_adapt, test1_all, test2_hold, test2_adapt, test2_all.

Metrics, in this order: 2D mean / median, lat mean / median, lon mean / median, lat R@1 / R@5, lon R@1 / R@5,
2D R@1 / R@5, drive-equal lon.

Also reported:
- paired drive-cluster + sample bootstrap contrasts F - S, F - stageA, F - best, F - F-t1 (lon and 2D), per frame set;
- strata: drive 2011_09_29_drive_0004; frames with stage-A |e_lon| > 2 m; OSM anchor bins; speed;
- sigma calibration;
- latency / params;
- teacher label quality and MC per round;
- Pareto over checkpoints: test1 held-out lon vs test2 held-out lon;
- criteria C1-C4.
"""
from __future__ import annotations

import csv
import glob
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

from eval_v import calib_block, labels
from v_common import OUT, SMOKE, atomic_write_json, boot_ci, log, official_errors, read_json

V2 = OUT / "v2"
SPLITS = ("test1", "test2")
ARMS = ("F", "S", "Ft1")
ROUNDS = 4
SETS = ("test1_hold", "test1_adapt", "test1_all", "test2_hold", "test2_adapt", "test2_all")


def metrics(tot, lat, lon):
    a = lambda x, t: float((x <= t).mean() * 100)
    return {"n": int(len(tot)), "2d_mean": float(tot.mean()), "2d_median": float(np.median(tot)), "lat_mean": float(lat.mean()),
            "lat_median": float(np.median(lat)), "lon_mean": float(lon.mean()), "lon_median": float(np.median(lon)),
            "lat_r1": a(lat, 1), "lat_r5": a(lat, 5), "lon_r1": a(lon, 1), "lon_r5": a(lon, 5), "2d_r1": a(tot, 1), "2d_r5": a(tot, 5)}


def last_ckpt(arm):
    if arm == "S" and (V2 / "S_ref.json").exists() and not (V2 / "stageC" / "S" / "r0").exists():
        return json.load(open(V2 / "S_ref.json"))["ckpt"]       # V1g no-teacher arm, reused
    d = V2 / "stageC" / arm / f"r{ROUNDS - 1}"
    ck = sorted(glob.glob(str(d / "ep*.pth")))
    return ck[-1] if ck else None


def masks(sp):
    hold = np.load(V2 / f"holdout_{sp}.npy")
    return {f"{sp}_hold": hold, f"{sp}_adapt": ~hold, f"{sp}_all": np.ones(len(hold), bool)}


def ckpt_preds(arm):
    """Per checkpoint of every round: (round, file, test1 / test2 preds)."""
    out = []
    for r in range(ROUNDS):
        for p in sorted(glob.glob(str(V2 / "stageC" / arm / f"r{r}" / "preds_ep*.npz"))):
            out.append((r, p))
    return out


def main():
    if "--t0-only" in sys.argv:            # T0 gate failed: teacher diagnostics only
        S = {"models": {}, "sets": {}, "contrasts": {}, "calibration": {}, "strata": {}, "pareto": {}, "criteria": {}, "latency": {},
             "teacher": {"r0": read_json(V2 / "teacher_r0" / "diag.json")}, "checks": read_json(OUT / "checks_v2.json", {})}
        t0 = (S["teacher"]["r0"] or {}).get("splits", {}).get("test1", {})
        S["criteria"]["C4"] = {"round0_MC_test1_m": t0.get("MC_m"), "pass": (t0.get("MC_m") or -1) >= 0.3}
        (OUT / "eval").mkdir(parents=True, exist_ok=True); atomic_write_json(OUT / "eval" / "summary_v2.json", S); report(S); return 0
    import torch
    from aniso_head import build_student
    from teachers_infer import latency, run_pass
    named = {"best": (os.environ["BEST_CKPT"], "orig"), "stageA": ((read_json(OUT / "stageA" / "decision.json") or {})["selected_ckpt"], "aniso")}
    for arm in ARMS:
        c = last_ckpt(arm)
        if c:
            named[arm] = (c, "aniso")
    nets = {k: (build_student(p, kd, reinit=False)[0].cuda().eval(), kd) for k, (p, kd) in named.items()}
    S = {"models": {k: v[0] for k, v in named.items()}, "sets": {}, "contrasts": {}, "calibration": {}, "strata": {}, "teacher": {},
         "pareto": {}, "criteria": {}}
    E = {}
    for sp in SPLITS:
        res, _ = run_pass(nets, sp, None, seeds=(0,))
        gt, th, drv, keys = labels(sp); M = masks(sp)
        for nm, r in res.items():
            tot, lat, lon = official_errors(r["pred"], gt, th); t1, la1, lo1 = official_errors(r["n1"], gt, th)
            E[(nm, sp)] = (tot, lat, lon, drv)
            for sn, m in M.items():
                d = metrics(tot[m], lat[m], lon[m])
                d["drive_equal_lon"] = float(np.mean([lon[m & (drv == g)].mean() for g in sorted(set(drv[m].tolist()))]))
                d["n1"] = metrics(t1[m], la1[m], lo1[m])
                S["sets"].setdefault(sn, {})[nm] = d
            if "sig" in r:
                S["calibration"].setdefault(nm, {})[sp] = {sn: calib_block(r["sig"][m], lon[m], lat[m]) for sn, m in M.items()}
            p = OUT / "eval" / f"per_frame_{nm}_{sp}.csv.gz"; p.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(p, "wt", newline="") as fh:
                w = csv.writer(fh); w.writerow(["key", "drive", "held_out", "err2d", "lat", "lon", "pred_x", "pred_y"])
                hold = M[f"{sp}_hold"]
                for i in range(len(tot)):
                    w.writerow([keys[i], drv[i], int(hold[i]), f"{tot[i]:.4f}", f"{lat[i]:.4f}", f"{lon[i]:.4f}", f"{r['pred'][i, 0]:.4f}", f"{r['pred'][i, 1]:.4f}"])
    # paired contrasts
    for x, y in (("F", "S"), ("F", "stageA"), ("F", "best"), ("F", "Ft1"), ("S", "stageA"), ("Ft1", "S")):
        for sp in SPLITS:
            if (x, sp) not in E or (y, sp) not in E:
                continue
            X, Y = E[(x, sp)], E[(y, sp)]
            for sn, m in masks(sp).items():
                S["contrasts"][f"{x}-{y}@{sn}"] = {"lon": boot_ci(X[2][m] - Y[2][m], X[3][m]), "2d": boot_ci(X[0][m] - Y[0][m], X[3][m])}
    # strata (frames of the primary sets)
    from v2s0_report import anchors
    for sp in SPLITS:
        if ("stageA", sp) not in E:
            continue
        from v_frames import load_frames
        fr = load_frames(sp); odo = np.load(V2 / f"odo_full_{sp}.npz")
        speed = np.where(odo["gap_raw"] > 0, odo["step"] / np.maximum(odo["gap_raw"], 1) * 10.0, np.nan)
        da = anchors(fr["key"]); hold = masks(sp)[f"{sp}_hold"]
        groups = {"drive 2011_09_29_drive_0004": fr["drive"] == "2011_09_29_drive_0004_sync", "stageA |e_lon| > 2 m": E[("stageA", sp)][2] > 2,
                  "speed < 3 m/s": speed < 3, "speed 3-8": (speed >= 3) & (speed < 8), "speed >= 8": speed >= 8}
        if da is not None:
            groups.update({"anchor < 20 m": np.abs(da) < 20, "anchor 20-50": (np.abs(da) >= 20) & (np.abs(da) < 50), "anchor >= 50 / none": ~(np.abs(da) < 50)})
        for g, m0 in groups.items():
            for part, mm in (("hold", m0 & hold), ("all", m0)):
                if mm.sum() < 3:
                    continue
                S["strata"].setdefault(sp, {}).setdefault(f"{g} [{part}]", {nm: {"n": int(mm.sum()), "lon": float(E[(nm, sp)][2][mm].mean()),
                                                                             "2d": float(E[(nm, sp)][0][mm].mean())}
                                                                        for nm in nets if (nm, sp) in E})
    # teacher per round
    for r in range(ROUNDS):
        d = read_json(V2 / f"teacher_r{r}" / "diag.json")
        if d:
            S["teacher"][f"r{r}"] = d
        for arm in ("Ft1",):
            d2 = read_json(V2 / f"teacher_{arm}_r{r}" / "diag.json")
            if d2:
                S["teacher"][f"{arm}_r{r}"] = d2
    # Pareto over checkpoints (test1 held-out lon vs test2 held-out lon)
    for arm in ARMS:
        pts = []
        for r, p in ckpt_preds(arm):
            z = np.load(p); row = {"round": r, "file": os.path.basename(p)}
            for sp in SPLITS:
                if f"{sp}_pred" not in z.files:
                    continue
                gt, th, drv, _ = labels(sp); n = len(gt)
                pred = np.full((n, 2), np.nan); pred[z[f"{sp}_idx"]] = z[f"{sp}_pred"]
                ok = np.all(np.isfinite(pred), 1); hold = masks(sp)[f"{sp}_hold"] & ok
                _, _, lon = official_errors(np.nan_to_num(pred), gt, th)
                row[f"{sp}_hold_lon"] = float(lon[hold].mean()) if hold.any() else None
            pts.append(row)
        S["pareto"][arm] = pts
    lt = latency({k: m for k, (m, _) in nets.items()}, n=50 if SMOKE else 200)
    S["latency"] = lt
    # criteria
    st = S["sets"]
    if "F" in st.get("test1_hold", {}) and "S" in st["test1_hold"]:
        c = S["contrasts"].get("F-S@test1_hold", {}).get("lon", {})
        fa, sa = st["test1_hold"]["F"]["lon_mean"], st["test1_hold"]["stageA"]["lon_mean"]
        S["criteria"]["C1"] = {"F_minus_S": c.get("mean_diff"), "drive_ci": c.get("drive_ci"), "F_lon": fa, "stageA_lon": sa,
                               "pass": bool(c and c["drive_ci"][1] < 0 and fa <= 0.90 * sa)}
        S["criteria"]["C2"] = {"F_test1_all_2d_mean": st["test1_all"]["F"]["2d_mean"], "pass": st["test1_all"]["F"]["2d_mean"] <= 0.81}
        c3 = S["contrasts"].get("F-S@test2_hold", {}).get("lon", {})
        S["criteria"]["C3"] = {"F_minus_S": c3.get("mean_diff"), "drive_ci": c3.get("drive_ci"), "pass": bool(c3 and c3["drive_ci"][1] <= 0.15)}
    t0 = (S["teacher"].get("r0") or {}).get("splits", {}).get("test1", {})
    S["criteria"]["C4"] = {"round0_MC_test1_m": t0.get("MC_m"), "pass": (t0.get("MC_m") or -1) >= 0.3}
    S["checks"] = read_json(OUT / "checks_v2.json", {})
    atomic_write_json(OUT / "eval" / "summary_v2.json", S)
    figures(S); report(S)
    return 0


def F_(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:.{d}f}" if isinstance(x, (float, np.floating)) else str(x)


def table(rows, hdr):
    L = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    L += ["| " + " | ".join(F_(c) for c in r) + " |" for r in rows]
    return "\n".join(L) + "\n"


def figures(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = OUT / "figures"; fd.mkdir(parents=True, exist_ok=True)
    fig, a = plt.subplots(figsize=(5.5, 4))
    for arm, col in (("F", "tab:red"), ("S", "tab:gray"), ("Ft1", "tab:blue")):
        pts = [p for p in S["pareto"].get(arm, []) if p.get("test1_hold_lon") is not None and p.get("test2_hold_lon") is not None]
        if pts:
            a.plot([p["test2_hold_lon"] for p in pts], [p["test1_hold_lon"] for p in pts], "-o", c=col, label=arm, ms=3)
    for nm, mk in (("stageA", "k^"), ("best", "ks")):
        if nm in S["sets"].get("test1_hold", {}):
            a.plot(S["sets"]["test2_hold"][nm]["lon_mean"], S["sets"]["test1_hold"][nm]["lon_mean"], mk, label=nm)
    a.set_xlabel("test2 held-out lon (m)"); a.set_ylabel("test1 held-out lon (m)"); a.legend(fontsize=7); a.set_title("Pareto over checkpoints", fontsize=9)
    fig.tight_layout(); fig.savefig(fd / "pareto.png", dpi=120); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a, sp in zip(ax, SPLITS):
        sets = [f"{sp}_hold", f"{sp}_adapt", f"{sp}_all"]; models = [m for m in ("best", "stageA", "S", "F", "Ft1") if m in S["sets"].get(sets[0], {})]
        x = np.arange(len(sets)); w = 0.8 / max(len(models), 1)
        for j, m in enumerate(models):
            a.bar(x + j * w, [S["sets"][s][m]["lon_mean"] for s in sets], w, label=m)
        a.set_xticks(x + 0.4 - w / 2); a.set_xticklabels(sets, fontsize=7); a.set_title(f"{sp}: lon MAE", fontsize=9); a.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(fd / "lon_bars.png", dpi=120); plt.close(fig)


def report(S):
    L = ["# V2 — self-ensemble temporal self-teacher (no OSM / heatmap teachers), targets test1 + test2\n",
         f"Mode: {'smoke' if SMOKE else 'full'}. Student = V1b aniso student, single pass. Teacher = the student (stage A at round 0, then EMA), "
         "K crops around the single deployment prior, de-priored, LOO pose-graph labels with OXTS. Main protocol IRS a0.5 N10 R5 seed 0.\n"]
    if (V2 / "S_ref.json").exists() and not (V2 / "stageC" / "S" / "r0").exists():
        L.append("**S** = the V1g no-teacher arm, reused (source GT only, stage-A init, 4,260 steps, same student and lr schedule as "
                 "V1d M); S never sees a target frame, so the V2 hold-out masks apply unchanged. Step count differs from F (4,000).\n")
    ck = S.get("checks") or {}
    L.append("## Checks\n\n" + "\n".join(f"- {k}: {'PASS' if v.get('pass') else 'FAIL'}" for k, v in ck.items() if isinstance(v, dict)) + "\n")
    rows = []
    for r, d in S["teacher"].items():
        for sp, x in d.get("splits", {}).items():
            rows.append([r, sp, x["coverage_adapted"], x["label_lon"]["mae"], x["label_lon"]["median"], x["label_lat"]["mae"], x["label_lon"]["r1"],
                         x["label_lon"]["r5"], x["student_r0_lon_same_frames"]["mae"], x["kmode_lon_all"]["mae"], x["held_out_interpolation_lon"]["mae"],
                         x["prior_b0_label_lon"]["mae"], x["MC_m"], x["beta_lon_quantiles"][2], x["frac_no_unary"]])
    L.append("## Teacher per round (adapted frames; MC = prior-only (beta = 0) lon - teacher lon)\n\n" +
             table(rows, ["round", "split", "coverage", "label lon", "lon med", "label lat", "lon R@1", "lon R@5", "student lon (same)", "K-mode lon",
                          "held-out interp lon", "prior-only lon", "MC", "beta med", "no-unary frac"]))
    t0 = (S["teacher"].get("r0") or {}).get("T0_gate")
    if t0:
        L.append(f"**T0 gate: {'PASS' if t0['pass'] else 'FAIL'}**: " + ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in t0["criteria"].items()) +
                 f" (label lon {F_(t0['label_lon_mae'], 3)} m, student {F_(t0['student_same_frames'], 3)} m, coverage {F_(t0['coverage'])}, MC {F_(t0['MC_m'])}).\n")
    hdr = ["model", "n", "2D mean", "2D med", "lat mean", "lat med", "lon mean", "lon med", "lat R@1", "lat R@5", "lon R@1", "lon R@5", "2D R@1", "2D R@5", "drive-eq lon"]
    for sn in SETS:
        d = S["sets"].get(sn, {})
        rows = [[m, v["n"], v["2d_mean"], v["2d_median"], v["lat_mean"], v["lat_median"], v["lon_mean"], v["lon_median"], v["lat_r1"], v["lat_r5"],
                 v["lon_r1"], v["lon_r5"], v["2d_r1"], v["2d_r5"], v["drive_equal_lon"]] for m, v in d.items()]
        L.append(f"## {sn}\n\n" + table(rows, hdr))
    rows = []
    for k, v in S["contrasts"].items():
        rows.append([k, v["lon"]["n"], v["lon"]["mean_diff"], f"[{v['lon']['drive_ci'][0]:.2f}, {v['lon']['drive_ci'][1]:.2f}]",
                     f"[{v['lon']['sample_ci'][0]:.2f}, {v['lon']['sample_ci'][1]:.2f}]", v["2d"]["mean_diff"], f"[{v['2d']['drive_ci'][0]:.2f}, {v['2d']['drive_ci'][1]:.2f}]"])
    L.append("## Paired contrasts (x - y)\n\n" + table(rows, ["contrast", "n", "lon diff", "lon drive CI", "lon sample CI", "2D diff", "2D drive CI"]))
    for sp, st in S["strata"].items():
        models = sorted({m for v in st.values() for m in v})
        L.append(f"## Strata {sp} (lon mean)\n\n" + table([[g, next(iter(v.values()))["n"]] + [v.get(m, {}).get("lon") for m in models] for g, v in st.items()],
                                                         ["stratum", "n"] + models))
    rows = []
    for m, d in S["calibration"].items():
        for sp, x in d.items():
            for sn in (f"{sp}_hold", f"{sp}_all"):
                c = x[sn]; rows.append([m, sn, c["spearman_sig_lon_vs_lon_err"], c["coverage_lon_1sigma"], c["coverage_lon_2sigma"], c["median_sig_lon"]])
    L.append("## sigma calibration\n\n" + table(rows, ["model", "set", "Spearman lon", "cov 1 sigma", "cov 2 sigma", "median sigma_lon"]))
    L.append("## Latency (batch 1) / params\n\n" + table([[k, v["median_ms"], v["p90_ms"], v["params"]] for k, v in S["latency"].items()], ["model", "median ms", "p90 ms", "params"]))
    rows = [[arm, p["round"], p["file"], p.get("test1_hold_lon"), p.get("test2_hold_lon")] for arm, pts in S["pareto"].items() for p in pts]
    L.append("## Pareto over checkpoints (figure pareto.png)\n\n" + table(rows, ["arm", "round", "checkpoint", "test1 held-out lon", "test2 held-out lon"]))
    C = S["criteria"]
    L.append("## Criteria (last checkpoint)\n")
    if "C1" in C:
        L.append(f"- **C1 (headline): {'PASS' if C['C1']['pass'] else 'FAIL'}**: test1 held-out lon F - S = {F_(C['C1']['F_minus_S'], 3)} m, drive CI "
                 f"{C['C1']['drive_ci']}; F {F_(C['C1']['F_lon'], 3)} vs 0.90 x stage A {F_(0.9 * C['C1']['stageA_lon'], 3)}.")
        L.append(f"- **C2: {'PASS (same-area breakthrough)' if C['C2']['pass'] else 'not met'}**: test1 all 2D mean F = {F_(C['C2']['F_test1_all_2d_mean'], 3)} (<= 0.81).")
        L.append(f"- **C3: {'PASS' if C['C3']['pass'] else 'FAIL'}**: test2 held-out lon F - S = {F_(C['C3']['F_minus_S'], 3)}, drive CI upper {C['C3']['drive_ci']} (<= +0.15).")
    L.append(f"- **C4: {'PASS' if C['C4']['pass'] else 'FAIL'}**: round-0 MC on test1 = {F_(C['C4']['round0_MC_test1_m'])} m (>= 0.3).\n")
    L.append("## Honesty\n\n- Adaptation uses the unlabelled video of test1 / test2 (transductive w.r.t. the area); the headline is on held-out frames.\n"
             "- test2 labels may still profit from independent protocol priors where beta > 0; MC and the de-prior correction are reported.\n"
             "- Odometry = OXTS.\n")
    L.append("## Deviations\n\n"
             "- Prior-only control: with beta estimated, crop centres give beta = 1 > 0.8, so no unary survives (coverage 0, reported). "
             "MC uses the same pipeline with beta forced to 0 (prior_b0).\n"
             "- Checkpoints every 500 steps (2 per round), not 250, to fit the evaluation cost into the L4 budget (each checkpoint evaluates test1 + test2).\n"
             "- k_d per drive by V1's LOO rule with a first-crossing search (robust to a non-monotonic ratio).\n")
    (OUT / "REPORT_V2.md").write_text("\n".join(L))
    log(f"report: {OUT / 'REPORT_V2.md'}")


if __name__ == "__main__":
    sys.exit(main())
