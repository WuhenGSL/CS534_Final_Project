#!/usr/bin/env python3
"""T2AD GT evaluation: part A (forgetting check of the t1ad student, no training) and part C (once, after every B
selection is locked).

    python t2ad_eval.py A        -> OUT/t2ad/A/{eval.json, per_frame.csv, REPORT_A.md}; stops (exit 6) if the t1ad test1
                                    table is not reproduced
    python t2ad_eval.py C        -> OUT/t2ad/C/eval.json, per-arm per_frame.csv / eval_c.json, checkpoints.sha256,
                                    OUT/t2ad/REPORT_T2AD.md

Decode = t1ad's deployed decode for every model (diag_common.irs_fixed, IRS a0.5 N10 R5, fixed per-frame starts keyed by
split and frame; test2_corr uses the test2 starts of the same frame), cached Tier-1 inputs of the input set, no knobs.
Axes: official (kitti.engine convention, primary), physical heading and deployed axes (diag_axes, named fields).
Predictions are cached per (model, input set) with the checkpoint sha256 (OUT/t2ad/preds).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

import numpy as np

import diag_axes as AX
import diag_common as D
from v_common import OUT, RUNS, SMOKE, atomic_write_json, boot_ci, fail, log, read_json

T2 = OUT / "t2ad"
PR = T2 / "preds"
T1AD = RUNS / "t1ad_round1" / D.MODE / "t1ad"
T1AD_STUDENT_SHA = os.environ.get("T1AD_SHA_PREFIX", "5edcff41")
VS = "test2_corr"
SET_NAME = {"test1": "official", "test2": "official", "sval": "official", VS: "correlated"}
SPLIT_NAME = {"test1": "test1", "test2": "test2", "sval": "source_val", VS: "test2"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def model_table():
    M = {"best": (os.environ["BEST_CKPT"], "orig"), "stageA": (D.stage_a(), "aniso"), "t1ad": (str(T1AD / "student.pth"), "aniso")}
    for arm in ("B1", "B2", "B3"):
        p = T2 / arm / "selected.pt"; s = read_json(T2 / arm / "selection.json")
        if p.exists() and s:
            if sha(p) != s["selected_sha256"]:
                fail("t2ad_locked", f"{arm}/selected.pt differs from its locked selection.json")
            M[arm] = (str(p), "aniso")
            pc = s.get("parity_checkpoint") or {}
            if pc.get("sha256"):
                q = T2 / arm / f"ckpt_ep{pc['epoch']}.pt"
                if sha(q) != pc["sha256"]:
                    fail("t2ad_locked", f"{q} differs from selection.json")
                M[f"{arm}_ep{pc['epoch']}"] = (str(q), "aniso")
    return M


def get_pred(name, path, kind, sp, n):
    from t1ad_eval import deploy
    PR.mkdir(parents=True, exist_ok=True); s = sha(path); f = PR / f"{name}@{sp}_n{n}.npz"
    if f.exists():
        z = np.load(f)
        if str(z["sha"]) == s and len(z["pred"]) == n:
            return z["pred"]
    P = deploy(path, kind, n, sp=sp)
    np.savez(f, pred=P, sha=np.array(s)); log(f"t2ad pred {name} @ {sp}: {n} rows")
    return P


def teacher_crop(path, sp):
    """World label t -> crop metres of sp's deployment prior (float64); NaN rows kept as NaN."""
    from v_frames import load_prior
    L = np.load(path); pr = load_prior(sp); t = np.asarray(L["t"], np.float64); d = t - pr["C"]
    return np.stack([(d * pr["ex"]).sum(1), (d * pr["ey"]).sum(1)], 1)


def std_row(E, m=None):
    m = np.ones(len(E["err2d"]), bool) if m is None else m
    m = m & np.isfinite(E["err2d"])
    if not m.any():
        return {"n": 0}
    q = lambda k: E[k][m]
    pct = lambda k, t: float((q(k) <= t).mean() * 100)
    return {"n": int(m.sum()), "err2d_mean": float(q("err2d").mean()), "err2d_median": float(np.median(q("err2d"))),
            "lat_mean": float(q("official_lat").mean()), "lat_median": float(np.median(q("official_lat"))),
            "lon_mean": float(q("official_lon").mean()), "lon_median": float(np.median(q("official_lon"))),
            "lat_r1": pct("official_lat", 1), "lat_r5": pct("official_lat", 5), "lon_r1": pct("official_lon", 1), "lon_r5": pct("official_lon", 5),
            "phys_lon_mae": float(q("phys_lon").mean()), "deploy_lon_mae": float(q("deploy_lon").mean())}


def per_drive(E, drv):
    return {g: {"n": int((drv == g).sum()), "lon_mae": float(np.nanmean(E["official_lon"][drv == g]))} for g in sorted(set(drv.tolist()))}


def contrast(Ea, Eb, drv):
    ok = np.isfinite(Ea["err2d"]) & np.isfinite(Eb["err2d"])
    return {"official_lon": boot_ci((Ea["official_lon"] - Eb["official_lon"])[ok], drv[ok]), "err2d": boot_ci((Ea["err2d"] - Eb["err2d"])[ok], drv[ok])}


def ctx(sp, n=None):
    from eval_v import labels
    from v_frames import load_frames
    fr = load_frames(sp); N = len(fr["key"]); n = N if n is None else min(n, N); idx = np.arange(n)
    gt, _, _, keys = labels(sp)
    fnum = np.array([int(str(k)[-14:-4]) for k in fr["key"]], np.int64)
    return {"sp": sp, "n": n, "N": N, "idx": idx, "gt": gt[:n], "drv": np.asarray(fr["drive"])[:n], "key": np.asarray(keys)[:n], "fnum": fnum[:n]}


def errors(P, c):
    return AX.errors(P, c["gt"], c["sp"], c["idx"])


def write_long(path, blocks):
    """blocks: list of (ctx, {model: E}). One row per (input, model)."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "prior_set", "input_split", "drive", "frame", "frame_index", "key", "model", "err2d", "lat_official", "lon_official",
                    "lon_deployed", "lon_physical"])
        for c, Es in blocks:
            for m, E in Es.items():
                for i in range(c["n"]):
                    w.writerow([SPLIT_NAME[c["sp"]], SET_NAME[c["sp"]], c["sp"], c["drv"][i], c["fnum"][i], i, c["key"][i], m,
                                *(f"{E[k][i]:.4f}" for k in ("err2d", "official_lat", "official_lon", "deploy_lon", "phys_lon"))])


def table_md(rows, title=None):
    f = lambda x, k=3: "–" if x is None else f"{x:.{k}f}"
    L = ([f"**{title}**\n"] if title else []) + [
        "| model | n | 2D mean | 2D median | lat mean | lat median | lon mean | lon median | lat R@1 | lat R@5 | lon R@1 | lon R@5 | phys lon | deploy lon |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, x in rows.items():
        if not x.get("n"):
            L.append(f"| {k} | 0 |" + " – |" * 12); continue
        L.append(f"| {k} | {x['n']} | {f(x['err2d_mean'])} | {f(x['err2d_median'])} | {f(x['lat_mean'])} | {f(x['lat_median'])} | {f(x['lon_mean'])} | "
                 f"{f(x['lon_median'])} | {f(x['lat_r1'], 1)} | {f(x['lat_r5'], 1)} | {f(x['lon_r1'], 1)} | {f(x['lon_r5'], 1)} | {f(x['phys_lon_mae'])} | {f(x['deploy_lon_mae'])} |")
    return "\n".join(L) + "\n"


def contrast_md(C):
    L = ["| contrast | lon diff | drive CI | 2D diff | drive CI |", "|---|---|---|---|---|"]
    for k, c in C.items():
        a, b = c["official_lon"], c["err2d"]
        L.append(f"| {k} | {a['mean_diff']:+.4f} | [{a['drive_ci'][0]:+.4f}, {a['drive_ci'][1]:+.4f}] | {b['mean_diff']:+.4f} | "
                 f"[{b['drive_ci'][0]:+.4f}, {b['drive_ci'][1]:+.4f}] |")
    return "\n".join(L) + "\n"


def drive_md(PD):
    models = list(PD); drives = list(next(iter(PD.values())))
    L = ["| drive | n | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for g in drives:
        L.append(f"| {g} | {PD[models[0]][g]['n']} | " + " | ".join(f"{PD[m][g]['lon_mae']:.3f}" for m in models) + " |")
    return "\n".join(L) + "\n"


# ======================================================================= A
def reproduce_check(c, E, P):
    ref = read_json(T1AD / "eval.json"); pf = T1AD / "per_frame.csv"
    if not ref or not pf.exists():
        fail("t2ad_repro", f"t1ad reference {T1AD} missing", 6)
    rows = list(csv.DictReader(open(pf)))
    out = {"reference": str(T1AD), "n_compared": c["n"]}
    for m, col in (("best", "best"), ("stageA", "stageA"), ("t1ad", "student")):
        lon_ref = np.array([float(r[f"{col}_official_lon"]) for r in rows[:c["n"]]])
        xy_ref = np.array([[float(r[f"{col}_x"]), float(r[f"{col}_y"])] for r in rows[:c["n"]]])
        d_lon = np.abs(E[m]["official_lon"] - lon_ref); d_xy = np.abs(P[m] - xy_ref)
        o = {"max_abs_lon_vs_csv_4dp": float(d_lon.max()), "max_abs_xy_vs_csv_4dp": float(d_xy.max()),
             "frac_rows_equal_at_4dp": float((np.round(E[m]["official_lon"], 4) == np.round(lon_ref, 4)).mean()),
             "rows_over_1e-4": np.flatnonzero(d_lon > 1e-4)[:20].tolist()}
        if c["n"] == len(rows):
            mref = ref["main"][col]["official_lon_mae"]; o["mean_lon"] = float(E[m]["official_lon"].mean()); o["mean_lon_ref"] = mref
            o["mean_lon_abs_diff"] = abs(o["mean_lon"] - mref)
        o["pass"] = bool(o["max_abs_lon_vs_csv_4dp"] <= 1e-4 and o["max_abs_xy_vs_csv_4dp"] <= 1e-4 and o.get("mean_lon_abs_diff", 0.0) <= 1e-5)
        out[m] = o
    out["pass"] = all(out[m]["pass"] for m in ("best", "stageA", "t1ad"))
    return out


def cmd_A():
    M = model_table(); n_lim = 200 if SMOKE else None
    st_sha = sha(M["t1ad"][0])
    if not SMOKE and not st_sha.startswith(T1AD_STUDENT_SHA):
        fail("t2ad_t1ad_sha", f"t1ad student.pth sha {st_sha[:12]} != expected {T1AD_STUDENT_SHA}…", 6)
    R = {"models": {k: {"path": v[0], "sha256": sha(v[0])} for k, v in M.items() if k in ("best", "stageA", "t1ad")}, "splits": {}}
    blocks = []
    for sp in ("test1", "test2", "sval"):
        c = ctx(sp, n_lim)
        # v1.1: decode the whole split (same 32-frame batch layout as t1ad) and evaluate the first n rows; a partial last
        # batch changes the IRS numerics by up to ~5e-3 m (smoke v1: exactly rows 192-199 differed)
        P = {m: get_pred(m, M[m][0], M[m][1], sp, c["N"])[:c["n"]] for m in ("best", "stageA", "t1ad")}
        E = {m: errors(p, c) for m, p in P.items()}
        S = {"n": c["n"], "table": {m: std_row(e) for m, e in E.items()}, "per_drive": {m: per_drive(e, c["drv"]) for m, e in E.items()},
             "contrasts": {"t1ad - best": contrast(E["t1ad"], E["best"], c["drv"]), "t1ad - stageA": contrast(E["t1ad"], E["stageA"], c["drv"])}}
        if sp == "test1":
            S["reproduce_t1ad"] = rc = reproduce_check(c, E, P)
            log(f"t2ad A reproduce t1ad test1: pass {rc['pass']} (" + ", ".join(f"{m} max|dlon| {rc[m]['max_abs_lon_vs_csv_4dp']:.1e}" for m in ("best", "stageA", "t1ad")) + ")")
            atomic_write_json(T2 / "A" / "reproduce_t1ad.json", rc)
            if not rc["pass"]:
                fail("t2ad_repro", f"t1ad test1 table not reproduced: {json.dumps(rc)[:600]}", 6)
        if sp == "test2":
            from eval_v import strata
            try:
                S["anchor_strata"] = strata({m: E[m]["official_lon"] for m in E}, sp) if c["n"] == len(np.load(OUT / "frames" / "frames_test2.npz")["key"]) else {"skipped": "subset"}
            except Exception as ex:            # anchor_diag / anchors.json not in every kit
                S["anchor_strata"] = {"skipped": repr(ex)}
        R["splits"][sp] = S; blocks.append((c, E))
        log(f"t2ad A {sp}: lon best {S['table']['best']['lon_mean']:.4f} / stage A {S['table']['stageA']['lon_mean']:.4f} / t1ad {S['table']['t1ad']['lon_mean']:.4f}")
    atomic_write_json(T2 / "A" / "eval.json", R)
    write_long(T2 / "A" / "per_frame.csv", blocks)
    (T2 / "A" / "REPORT_A.md").write_text(report_A(R))
    return 0


def report_A(R):
    L = ["## A. Forgetting check of the t1ad student (no training; transductive splits)\n"]
    for sp, S in R["splits"].items():
        L.append(table_md(S["table"], f"{SPLIT_NAME[sp]} ({S['n']} frames, official inputs)"))
        L.append(contrast_md(S["contrasts"]))
        if sp == "test1":
            rc = S["reproduce_t1ad"]
            L.append(f"t1ad test1 reproduction: pass {rc['pass']} (" + ", ".join(f"{m}: max |Δlon| vs t1ad per_frame.csv {rc[m]['max_abs_lon_vs_csv_4dp']:.1e} m"
                                                                       + (f", mean {rc[m]['mean_lon']:.4f} vs {rc[m]['mean_lon_ref']:.4f}" if "mean_lon" in rc[m] else "")
                                                                       for m in ("best", "stageA", "t1ad")) + ")\n")
        if sp == "test2":
            st = S.get("anchor_strata") or {}
            if "models" in st:
                bins = [b["bin"] for b in next(iter(st["models"].values()))["by_anchor_distance"]]
                L.append("test2 lon MAE by distance to the nearest OSM anchor:\n\n| model | " + " | ".join(map(str, bins)) + " |\n|---|" + "---|" * len(bins))
                for m, v in st["models"].items():
                    L.append(f"| {m} | " + " | ".join("–" if b["lon_mae"] is None else f"{b['lon_mae']:.3f}" for b in v["by_anchor_distance"]) + " |")
                L.append("")
            else:
                L.append(f"Anchor strata: {st.get('skipped', 'not available')}\n")
            L.append("test2 per-drive lon MAE:\n\n" + drive_md(S["per_drive"]))
    return "\n".join(L) + "\n"


# ======================================================================= C
def label_quality(T, c):
    E = errors(T, c); ok = np.all(np.isfinite(T), 1)
    r = std_row(E, ok); r["n_nonfinite"] = int((~ok).sum())
    return r, E


def cmd_C():
    M = model_table(); D.copy_refs()
    for arm in ("B1", "B2"):
        if arm not in M:
            fail("t2ad_C", f"{arm} not locked (selection.json / selected.pt missing)", 5)
    if not (OUT / "v2" / "teacher_corr_r0" / f"labels_{VS}_model.npz").exists():
        fail("t2ad_C", "B2 teacher labels missing", 5)
    par = lambda arm: [k for k in M if k.startswith(f"{arm}_ep")]
    hold = np.load(OUT / "v2" / "holdout_test2.npy")
    teach = {"teacher_r0": (D.DG / "ref" / "labels_test2_model.npz", "test2"),
             "teacher_corr": (OUT / "v2" / "teacher_corr_r0" / f"labels_{VS}_model.npz", VS),
             "prioronly_official": (T2 / "B3" / "labels_test2_prioronly.npz", "test2"),
             "prioronly_corr": (T2 / "B3" / f"labels_{VS}_prioronly.npz", VS)}
    grid = {"official test2": ("test2", [m for m in ["best", "stageA", "t1ad", "B1", *par("B1"), "B2", *par("B2"), "B3"] if m in M], ("teacher_r0", "prioronly_official")),
            "correlated test2": (VS, [m for m in ["best", "stageA", "t1ad", "B2", *par("B2"), "B1"] if m in M], ("teacher_corr", "prioronly_corr")),
            "test1": ("test1", [m for m in ("best", "stageA", "t1ad", "B1", "B2", "B3") if m in M], ()),
            "source_val": ("sval", [m for m in ("best", "stageA", "t1ad", "B1", "B2", "B3") if m in M], ())}
    R = {"models": {k: {"path": v[0], "sha256": sha(v[0])} for k, v in M.items()}, "sets": {},
         "selections": {a: read_json(T2 / a / "selection.json") for a in ("B1", "B2", "B3") if (T2 / a / "selection.json").exists()}}
    EE = {}; CC = {}
    for gname, (sp, models, tnames) in grid.items():
        c = ctx(sp); CC[gname] = c
        E = {m: errors(get_pred(m, M[m][0], M[m][1], sp, c["n"]), c) for m in models}
        for t in tnames:
            p, tsp = teach[t]
            if p.exists():
                E[t] = errors(teacher_crop(p, tsp), c)
        E["crop_centre"] = errors(np.zeros((c["n"], 2)), c)
        S = {"split": sp, "n": c["n"], "table": {m: std_row(e) for m, e in E.items()}, "per_drive": {m: per_drive(e, c["drv"]) for m, e in E.items()},
             "contrasts": {}}
        for s_ in [m for m in models if m not in ("best", "stageA", "t1ad")]:
            for b in ("best", "stageA"):
                S["contrasts"][f"{s_} - {b}"] = contrast(E[s_], E[b], c["drv"])
        S["contrasts"]["t1ad - best"] = contrast(E["t1ad"], E["best"], c["drv"])
        if sp in ("test2", VS):
            hm = hold[:c["n"]]
            S["old_v2_groups"] = {"adapted": {m: std_row(e, ~hm) for m, e in E.items()}, "hold": {m: std_row(e, hm) for m, e in E.items()}}
        R["sets"][gname] = S; EE[gname] = E
        log(f"t2ad C {gname}: " + ", ".join(f"{m} {S['table'][m]['lon_mean']:.3f}" for m in E if S['table'][m].get('n')))
    # ---- triangle check and gap closed (each student vs the teacher it was fit to, on its deployment inputs)
    from v_frames import load_frames
    R["triangle"] = {}; R["gap_closed"] = {}
    arms = {"B1": ("official test2", "teacher_r0"), "B2": ("correlated test2", "teacher_corr")}
    if "B3" in M:
        arms["B3"] = ("official test2", "prioronly_official")
    for arm, (g, t) in arms.items():
        c = CC[g]; sp = c["sp"]; Tc = teacher_crop(teach[t][0], teach[t][1]); P = get_pred(arm, M[arm][0], M[arm][1], sp, c["n"])
        ok = np.all(np.isfinite(Tc), 1)
        fit_mean = float(np.linalg.norm(P[ok] - Tc[ok], axis=1).mean())
        proj = float(AX.errors(P[ok], Tc[ok], sp, c["idx"][ok])["official_lon"].mean())
        ls, lt = float(EE[g][arm]["official_lon"][ok].mean()), float(EE[g][t]["official_lon"][ok].mean())
        tri = {"student_lon": ls, "teacher_lon": lt, "abs_diff": abs(ls - lt), "fit_mean2d": fit_mean, "mean_abs_lon_proj": proj, "n": int(ok.sum()),
               "holds": bool(abs(ls - lt) <= proj + 1e-9 and proj <= fit_mean + 1e-9)}
        R["triangle"][arm] = tri
        if not tri["holds"]:
            atomic_write_json(T2 / "C" / "eval_partial.json", R)
            fail("t2ad_triangle", f"{arm}: {json.dumps(tri)}")
        lb = R["sets"][g]["table"]["best"]["lon_mean"]; lsa = R["sets"][g]["table"][arm]["lon_mean"]; ltt = R["sets"][g]["table"][t]["lon_mean"]
        R["gap_closed"][arm] = {"best_lon": lb, "student_lon": lsa, "teacher_lon": ltt, "fraction": (lb - lsa) / (lb - ltt) if lb != ltt else None}
    # ---- label quality (teacher rows; B3 next to round 0)
    R["label_quality"] = {}
    for t, (p, tsp) in teach.items():
        if p.exists():
            c = CC["official test2"] if tsp == "test2" else CC["correlated test2"]
            R["label_quality"][t] = label_quality(teacher_crop(p, tsp), c)[0]
    # ---- reading rule
    T_ = R["sets"]
    g1 = T_["official test2"]["table"]["B1"]["lon_mean"] - T_["official test2"]["table"]["best"]["lon_mean"]
    g2 = T_["correlated test2"]["table"]["B2"]["lon_mean"] - T_["correlated test2"]["table"]["best"]["lon_mean"]
    tr = T_["correlated test2"]["table"]["teacher_corr"]["lon_mean"] / T_["official test2"]["table"]["teacher_r0"]["lon_mean"]
    ratio = g2 / g1 if g1 < 0 else None
    if g1 >= 0:
        verdict = "not applicable: B1 shows no lon gain over best on official test2"
    elif ratio >= 0.70 and tr <= 1.25:
        verdict = "image + odometry information (B2 keeps >= 70 % of the B1 gain and its teacher is within 25 % of the B1 teacher)"
    elif ratio < 0.40:
        verdict = "protocol-dependent (B2 keeps < 40 % of the B1 gain)"
    else:
        verdict = "partly protocol-dependent"
    R["reading_rule"] = {"B1_gain_lon": g1, "B2_gain_lon": g2, "B2_over_B1": ratio, "teacher_corr_over_r0_lon": tr, "verdict": verdict,
                         "rule": "image + odometry iff B2 >= 70 % of B1 (student - best, own inputs) and B2 teacher <= 1.25 x B1 teacher; "
                                 "< 40 % -> protocol-dependent; else partly protocol-dependent"}
    log(f"t2ad reading rule: B1 gain {g1:+.3f}, B2 gain {g2:+.3f}, ratio {ratio}, teacher ratio {tr:.3f} -> {verdict}")
    atomic_write_json(T2 / "C" / "eval.json", R)
    # ---- per-arm files
    sub = lambda g, ms: {m: EE[g][m] for m in ms if m in EE[g]}
    write_long(T2 / "B1" / "per_frame.csv", [(CC["official test2"], EE["official test2"]), (CC["test1"], sub("test1", ("best", "stageA", "B1"))),
                                             (CC["source_val"], sub("source_val", ("best", "stageA", "B1")))])
    write_long(T2 / "B2" / "per_frame.csv", [(CC["correlated test2"], EE["correlated test2"]),
                                             (CC["official test2"], sub("official test2", ("best", "stageA", "B2", *par("B2")))),
                                             (CC["test1"], sub("test1", ("best", "stageA", "B2"))), (CC["source_val"], sub("source_val", ("best", "stageA", "B2")))])
    (T2 / "B3").mkdir(parents=True, exist_ok=True)
    write_long(T2 / "B3" / "per_frame.csv", [(CC["official test2"], sub("official test2", ("best", "teacher_r0", "prioronly_official", "crop_centre", "B3"))),
                                             (CC["correlated test2"], sub("correlated test2", ("best", "teacher_corr", "prioronly_corr", "crop_centre")))])
    for arm in ("B1", "B2", "B3"):
        g = arms.get(arm, ("official test2",))[0]
        atomic_write_json(T2 / arm / "eval_c.json", {"set": g, "table": R["sets"][g]["table"], "contrasts": {k: v for k, v in R["sets"][g]["contrasts"].items() if k.startswith(arm)},
                                                     "triangle": R["triangle"].get(arm), "gap_closed": R["gap_closed"].get(arm),
                                                     "label_quality": {k: v for k, v in R["label_quality"].items() if arm != "B3" or k.startswith("prioronly")}})
    with open(T2 / "C" / "checkpoints.sha256", "w") as fh:
        for k, v in R["models"].items():
            fh.write(f"{v['sha256']}  {k}  {v['path']}\n")
    (T2 / "REPORT_T2AD.md").write_text(report(R))
    return 0


DEVIATIONS = [
    "Correlated prior: the T2AD spec is implemented literally (t2ad_priors.py: Gaussian AR(1), rho 0.99 per input frame, marginal std of "
    "U(+-20 m) / U(+-10 deg), clipped). The existing V2-S0b generator (Gaussian copula with exact uniform marginals, rho per raw 10 Hz frame) "
    "was not reused because using it would deviate from the spec; it is unchanged in the kit.",
    "Offset axes: the AR(1) offsets are applied on the official protocol parameters (gsx along the OXTS heading, gsy across, theta), i.e. the "
    "same vehicle-frame axes as the official U(+-20 m) / U(+-10 deg) draws.",
    "Prior synthesis (t2ad_priors.py) reads the camera GT, as the official protocol / synth_prior does, in its own process; every teacher, "
    "label and training process runs with V1_HIDE_GT=1.",
    "test2_corr decode starts: the fixed IRS starts of the same test2 frame (diag_common SCODE test2_corr = 2). B2 rollout shifts: the "
    "round-0 draws of test2 (v2_teacher.rollout_params keyed by test2).",
    "B3 prior-only unaries: K = 1 rollout = the deployment crop centre (beta = 0), constant student sigma 1 m (no image through the weights); "
    "k_d calibration, GM IRLS, RTS and exact LOO unchanged. V2's own prior_b0 variant (mean of the K rollout centres) is also kept for B2.",
    "Plateau rule: relative gain of fit_mean2d against the evaluation 10 epochs (two evaluations) earlier, checked from the epoch-25 evaluation on.",
    "Reproduction of t1ad (A): per-frame agreement with t1ad per_frame.csv (4 decimals) within 1e-4 m and mean lon within 1e-5 m "
    "(bit-exact only on the same GPU model / cuDNN algorithms).",
    "Smoke only: the smoke test2 table has 320 frames from 2 drives, so the B smoke runs use all 320 inputs (2 drives, not >= 3) and the B2 "
    "teacher smoke runs on both smoke drives.",
]


def report(R):
    f = lambda x, k=3: "–" if x is None else f"{x:.{k}f}"
    L = ["# T2AD — forgetting check of the t1ad student + the t1ad recipe on test2 with prior-leak controls\n",
         "**Transductive**: every adapted frame is also an evaluated frame; nothing here is unseen-frame or unseen-road generalisation. "
         "Official axes (kitti.engine convention) unless stated; physical-heading and deployed lon in the last columns.\n"]
    A = T2 / "A" / "REPORT_A.md"
    if A.exists():
        L.append(A.read_text())
    S = R["sets"]
    L.append("## B1 — official priors, round-0 teacher (official test2 inputs)\n")
    L.append(table_md(S["official test2"]["table"])); L.append(contrast_md(S["official test2"]["contrasts"]))
    L.append("## B2 — correlated priors, rebuilt teacher (correlated test2 inputs)\n")
    L.append(table_md(S["correlated test2"]["table"])); L.append(contrast_md(S["correlated test2"]["contrasts"]))
    L.append("## Teacher rows / label quality vs GT (B3 prior-only next to round 0)\n")
    L.append(table_md(R["label_quality"]))
    rr = R["reading_rule"]
    L.append(f"## Reading rule\n\n{rr['rule']}.\n\nB1 gain (lon, student − best, official) {rr['B1_gain_lon']:+.3f} m; B2 gain (correlated) {rr['B2_gain_lon']:+.3f} m; "
             f"B2 / B1 = {f(rr['B2_over_B1'])}; B2 teacher / B1 teacher lon = {rr['teacher_corr_over_r0_lon']:.3f}.\n\n**Verdict: {rr['verdict']}.**\n")
    L.append("Fraction of the best → teacher lon gap closed: " + ", ".join(f"{a} {f(v['fraction'])} (best {f(v['best_lon'])}, student {f(v['student_lon'])}, "
                                                                          f"teacher {f(v['teacher_lon'])})" for a, v in R["gap_closed"].items()) + "\n")
    L.append("Triangle check |lon(S) − lon(T)| <= mean |u·(S − T)| <= fit_mean2d: " + ", ".join(
        f"{a} {f(t['abs_diff'])} <= {f(t['mean_abs_lon_proj'])} <= {f(t['fit_mean2d'])}: {t['holds']}" for a, t in R["triangle"].items()) + "\n")
    L.append("## Forgetting (official inputs)\n")
    for g in ("test1", "source_val"):
        L.append(table_md(S[g]["table"], g)); L.append(contrast_md(S[g]["contrasts"]))
    L.append("## Old V2 hold-out groups (descriptive; every frame was adapted)\n")
    for g in ("official test2", "correlated test2"):
        L.append(table_md(S[g]["old_v2_groups"]["hold"], f"{g}, old hold frames")); L.append(table_md(S[g]["old_v2_groups"]["adapted"], f"{g}, old adapted frames"))
    L.append("## Per-drive lon MAE\n")
    for g in ("official test2", "correlated test2"):
        L.append(f"**{g}**\n\n" + drive_md(S[g]["per_drive"]))
    L.append("## Selections and curves\n")
    for a, s in R["selections"].items():
        L.append(f"- {a}: epoch {s['selected_epoch']} (fit_mean2d {f(s['selected_fit_mean2d'])} m), stop: {s['stop_reason']}, {s['epochs_done']} epochs, "
                 f"{f(s['train_hours'], 2)} h, BN unchanged {s['bn_running_stats_unchanged']}, parity {s.get('parity_checkpoint')}, sha {s['selected_sha256'][:12]}")
        cp = T2 / a / "training_curve.csv"
        if cp.exists():
            rows = [r for r in csv.DictReader(open(cp)) if r.get("fit_mean2d")]
            L.append("  - fit_mean2d by epoch: " + ", ".join(f"{r['epoch']}: {float(r['fit_mean2d']):.3f}" for r in rows))
    L.append("\n## Deviations from the prompt (with reason)\n")
    L += [f"- {d}" for d in DEVIATIONS]
    return "\n".join(L) + "\n"


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("A", "C"):
        print(__doc__); return 2
    (T2 / cmd).mkdir(parents=True, exist_ok=True)
    return cmd_A() if cmd == "A" else cmd_C()


if __name__ == "__main__":
    sys.exit(main())
