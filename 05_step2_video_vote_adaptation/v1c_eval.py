#!/usr/bin/env python3
"""V1c final evaluation (single-frame; main protocol N1 = single-step estimate; IRS a0.5 N10 R5 seed 0 also reported).

Every checkpoint was evaluated during training on source_val / test1 / test2 by the same engine and its per-sample
predictions saved (preds_epXX.npz); all numbers below come from those files, so a reported model's numbers are exactly
its per-checkpoint numbers. References: best.pth = V1-main final units (official protocol N10R5 + N1), V1b student =
P1-C0 last checkpoint's per-checkpoint predictions (N1 and N10R5).
Models: stage A' head-only and end-to-end, stage-C' start, P1@r3 (steps matched to V1b), P1@last (round 5), P1H@r3,
P1H@last. P1-H is evaluated on the held-out 20 % (headline) and on the adapted 80 % separately.
Contrasts: paired, drive-cluster + sample bootstrap (2000). V1c vs best.pth uses best.pth's official N10R5 (its best
inference; best.pth N1 also tabulated); V1c vs V1b student uses N1 for both (agreed).
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

from eval_v import block, calib_block, labels, write_csv
from v_common import KITTI_ROOT, OUT, RUNS, SMOKE, atomic_npz, atomic_write_json, boot_ci, log, official_errors, read_json

MODE = "smoke" if SMOKE else "full"
V1 = RUNS / "v1_round1" / MODE
SPLITS = ("sval", "test1", "test2")
NR = 6
MP = "N1"            # main protocol of the V1c student: N1 (absolute heads) or N10R5 (conditioned heads); set in main()


def full_preds(path, sp):
    z = np.load(path)
    if f"{sp}_idx" not in z.files:
        return None
    n = len(labels(sp)[0]); out = {}
    for k in ("pred", "n1", "sig", "second_mode_ratio", "entropy", "argmax_m"):
        if f"{sp}_{k}" in z.files:
            v = z[f"{sp}_{k}"]; a = np.full((n,) + v.shape[1:], np.nan); a[z[f"{sp}_idx"]] = v; out[k] = a
    return out


def ref_best(sp):
    z = np.load(V1 / "infer" / "final" / f"best_{sp}.npz")
    return {k: z[k] for k in ("pred", "n1") if k in z.files}


def checkpoints(dirs):
    out = []
    for tag, rd in dirs:
        f = rd / "selection_log.jsonl"
        if not f.exists():
            continue
        for l in open(f):
            s = json.loads(l)
            s.update(run=tag, preds=str(rd / f"preds_ep{s['epoch']:02d}.npz"), index=len(out))
            out.append(s)
    return out


def masks():
    _, _, drv, keys = labels("test2")
    hold = np.load(OUT / "stageC" / "P1H" / "holdout_mask.npy")
    return {"test2": np.ones(len(drv), bool), "test2_hold": hold, "test2_adapt": ~hold}


def errs(pr, sp, key):
    gt, th, _, _ = labels(sp)
    return official_errors(pr[key], gt, th)


def anchor_info(split):
    import anchor_diag as AD
    ap = KITTI_ROOT / "osm" / "anchors.json"
    if not ap.exists():
        return None, None
    anch = json.load(open(ap)); _, _, _, keys = labels(split)
    da, vis = [], []
    for k in keys:
        e = anch.get(str(k))
        if e is None:
            da.append(np.inf); vis.append(False); continue
        da.append(AD.nearest_along(e["anchors"], e["cam"], e["heading"]))
        vis.append(AD.visible(e["anchors"], e["cam"], e["heading"]) or AD.visible(e.get("inter", []), e["cam"], e["heading"]))
    return np.array(da), np.array(vis)


def pareto(cks, M):
    rows = []
    for c in cks:
        r = {"run": c["run"], "index": c["index"], "epoch": c["epoch"], "global_step": c.get("global_step")}
        for sp in SPLITS:
            p = full_preds(c["preds"], sp)
            if p is None:
                continue
            for proto, key in (("N1", "n1"), ("N10R5", "pred")):
                if key not in p:
                    continue
                tot, lat, lon = errs(p, sp, key)
                for nm, mk in (M.items() if sp == "test2" else [(sp, np.isfinite(tot))]):
                    m = mk & np.isfinite(tot)
                    if not m.any():
                        continue
                    r[f"{nm}_{proto}_2d"] = float(tot[m].mean()); r[f"{nm}_{proto}_lon"] = float(lon[m].mean())
                    r[f"{nm}_{proto}_lat"] = float(lat[m].mean()); r[f"{nm}_{proto}_lon_r5"] = float((lon[m] <= 5).mean() * 100)
                    if proto == MP and "sig" in p:
                        r[f"{nm}_N1_cov_lon_1s"] = float((lon[m] <= p["sig"][m, 0]).mean())
                    if proto == MP and "second_mode_ratio" in p:
                        r[f"{nm}_multimodal_frac"] = float((p["second_mode_ratio"][m] >= 0.2).mean())
        rows.append(r)
    return rows


def pair_axis(model, rows, n_pairs):
    """eval_d.pair_diag with the axis student's single-step estimate (metres)."""
    import torch
    from torch.utils.data import DataLoader, Subset
    from train_d import PairDataset
    from kitti.data import load_test2_data
    from kitti.utils import get_meter_per_pixel
    tds = load_test2_data(batch_size=8, root=str(KITTI_ROOT), file_path=str(KITTI_ROOT / "test2_files.txt"), num_workers=0).dataset
    pds = PairDataset(str(KITTI_ROOT), rows, tds.satmap_transform, tds.grdimage_transform, float(get_meter_per_pixel(scale=1)), seed=0, fixed=True)
    idx = np.random.default_rng(0).choice(len(pds), size=min(n_pairs, len(pds)), replace=False)
    Pi, Pj, Gi, Gj = [], [], [], []
    model.eval()
    with torch.no_grad():
        for sat, gi_, gj_, gi, gj, th, _k, _t in DataLoader(Subset(pds, idx.tolist()), batch_size=16, num_workers=int(os.environ.get("INFER_WORKERS", 4))):
            B = sat.shape[0]; s2 = torch.cat((sat, sat)).cuda(); g2 = torch.cat((gi_, gj_)).cuda()
            fs, fg = model.maps(s2, g2)
            f_ = torch.cat(model.feats_from_maps(fs, fg), 1)
            if model.cond:
                from axis_head import irs_axis
                p = (irs_axis(model, f_, seed=0).mean(1) * 20.0).cpu()
            else:
                p = model.estimate(f_)[0].cpu()
            Pi.append(p[:B]); Pj.append(p[B:]); Gi.append(gi * 20); Gj.append(gj * 20)
    pi, pj, gi, gj = (torch.cat(x).numpy() for x in (Pi, Pj, Gi, Gj))
    dp, dg = pj[:, 0] - pi[:, 0], gj[:, 0] - gi[:, 0]
    mae, st = float(np.abs(dp - dg).mean()), float(np.abs(dg).mean())
    return {"n": int(len(dg)), "disp_mae_model": mae, "disp_mae_static": st, "recovery": 1 - mae / st,
            "direction_acc": float((np.sign(dp) == np.sign(dg)).mean() * 100), "mean_abs_pred_disp": float(np.abs(dp).mean()),
            "protocol": "N10R5 (seed 0)" if model.cond else "N1"}


def main():
    global MP
    M = masks(); hold = M["test2_hold"]
    _, _, drv2, keys2 = labels("test2")
    dec = read_json(OUT / "stageA" / "decision_v1c.json"); sched = read_json(OUT / "schedule.json")
    td = OUT / "stageA" / dec["try"]
    S = {"decision": dec, "gate": read_json(td / "gate.json"), "models": {}, "contrasts": {}, "criteria": {}, "pareto": {}}
    MP = "N10R5" if (S["gate"] or {}).get("head_only", {}).get("protocol") == "N10R5" else "N1"
    S["main_protocol"] = MP
    # ---- checkpoints / Pareto
    ck_A = checkpoints([("A0", td / "A0"), ("Ap", td / "Ap")])
    ck = {P: checkpoints([(f"r{r}", OUT / "stageC" / P / f"r{r}") for r in range(NR)]) for P in ("P1", "P1H")}
    v1b_dir = RUNS / "v1b_round1" / MODE / "stageC" / "P1C0"
    ck["V1b_P1C0"] = checkpoints([(f"r{r}", v1b_dir / f"r{r}") for r in range(4)])
    S["pareto"]["stageA"] = pareto(ck_A, M)
    for P in ("P1", "P1H", "V1b_P1C0"):
        S["pareto"][P] = pareto(ck[P], M)
    # ---- models
    P = {}
    for sp in SPLITS:
        P[("best", sp)] = ref_best(sp)
        P[("V1b", sp)] = full_preds(sched["v1b_student"]["preds"], sp)
    find = lambda cks, path: next(c for c in cks if c["ckpt"] == path)
    named = {"Ap_head_only": find(ck_A, dec["head_only_ckpt"]), "Ap_e2e": find(ck_A, dec["end_to_end_ckpt"])}
    named["start"] = named["Ap_e2e" if dec["start"] == "end_to_end" else "Ap_head_only"]
    for Pn in ("P1", "P1H"):
        if not ck[Pn]:
            continue
        r3 = [c for c in ck[Pn] if c["run"] == "r3"]
        if r3:
            named[f"{Pn}@r3"] = r3[-1]
        named[f"{Pn}@last"] = ck[Pn][-1]
    S["named_checkpoints"] = {k: {"ckpt": v["ckpt"], "run": v["run"], "epoch": v["epoch"], "global_step": v.get("global_step")} for k, v in named.items()}
    steps = {}
    for Pn in ("P1", "P1H"):
        tot = 0
        for r in range(NR):
            c = read_json(OUT / "stageC" / Pn / f"r{r}" / "config.json")
            if c:
                tot += c["total_steps"]; steps[f"{Pn}_cum_r{r}"] = tot
    S["steps"] = {**steps, "V1b_P1C0_total": sum(sched.get("v1b_P1C0_steps_per_round") or [])}
    for nm, c in named.items():
        for sp in SPLITS:
            P[(nm, sp)] = full_preds(c["preds"], sp)
    # ---- metrics
    for (nm, sp), pr in P.items():
        if pr is None:
            continue
        gt, th, drv, keys = labels(sp)
        subs = M if sp == "test2" else {sp: np.ones(len(drv), bool)}
        for sub, mk in subs.items():
            d = S["models"].setdefault(nm, {}).setdefault(sub, {})
            for proto, key in (("N1", "n1"), ("N10R5", "pred")):
                if key not in pr:
                    continue
                m = mk & np.all(np.isfinite(pr[key]), 1)
                E = official_errors(pr[key][m], gt[m], th[m])
                d[proto] = block(*E, drv[m])
                if "sig" in pr:
                    d.setdefault("calibration", {})[proto] = calib_block(pr["sig"][m], E[2], E[1])
            if "pred" in pr and "n1" in pr:
                m = mk & np.all(np.isfinite(pr["n1"]), 1)
                dd = pr["pred"][m] - pr["n1"][m]
                d["irs_vs_n1"] = {"mean_abs_2d_m": float(np.linalg.norm(dd, axis=1).mean()), "mean_abs_x_m": float(np.abs(dd[:, 0]).mean()),
                                  "mean_abs_y_m": float(np.abs(dd[:, 1]).mean()), "median_abs_2d_m": float(np.median(np.linalg.norm(dd, axis=1)))}
            if "second_mode_ratio" in pr:
                m = mk & np.isfinite(pr["second_mode_ratio"])
                d["multimodality"] = {"frac_second_mode_ge_0p2": float((pr["second_mode_ratio"][m] >= 0.2).mean()),
                                      "median_entropy_nats": float(np.median(pr["entropy"][m]))}
        if sp == "test2" and nm not in ("best",):
            for proto, key in (("N1", "n1"), ("N10R5", "pred")):
                if key in pr:
                    E = errs(pr, sp, key); m = np.isfinite(E[0])
                    write_csv(OUT / "eval" / "per_sample" / f"{nm.replace('@', '_at_')}_{sp}_{proto}.csv.gz", keys[m], drv[m], gt[m], th[m],
                              pr[key][m], tuple(x[m] for x in E),
                              {"sig_lon": pr["sig"][m, 0], "sig_lat": pr["sig"][m, 1]} if "sig" in pr else None)
    for nm in ("Ap_head_only", "Ap_e2e"):
        if (nm, "test1") in P:
            gt, th, drv, keys = labels("test1"); pr = P[(nm, "test1")]
            if pr is not None:
                E = errs(pr, "test1", "n1"); m = np.isfinite(E[0])
                write_csv(OUT / "eval" / "per_sample" / f"{nm}_test1_N1.csv.gz", keys[m], drv[m], gt[m], th[m], pr["n1"][m], tuple(x[m] for x in E))

    # ---- contrasts (test2, paired)
    def E_of(nm, proto):
        pr = P.get((nm, "test2"))
        if pr is None or {"N1": "n1", "N10R5": "pred"}[proto] not in pr:
            return None
        return errs(pr, "test2", {"N1": "n1", "N10R5": "pred"}[proto])

    def contrast(x, px, y, py, sub):
        Ex, Ey = E_of(x, px), E_of(y, py)
        if Ex is None or Ey is None:
            return None
        m = M[sub] & np.isfinite(Ex[2]) & np.isfinite(Ey[2])
        c = {nm: boot_ci(Ex[j][m] - Ey[j][m], drv2[m]) for j, nm in ((2, "lon"), (0, "err2d"), (1, "lat"))}
        c["lon_r5_pt"] = float(((Ex[2][m] <= 5).mean() - (Ey[2][m] <= 5).mean()) * 100)
        c["lon_mae_rel"] = float(Ex[2][m].mean() / Ey[2][m].mean() - 1)
        c["x_lon_mae"] = float(Ex[2][m].mean()); c["y_lon_mae"] = float(Ey[2][m].mean())
        c["protocols"] = f"{x} {px} vs {y} {py} on {sub}"
        return c
    todo = []
    for x in ("P1H@last", "P1H@r3"):
        for sub in ("test2_hold", "test2_adapt", "test2"):
            todo += [(x, MP, "best", "N10R5", sub), (x, "N1", "best", "N1", sub), (x, MP, "start", MP, sub)]
    for x in ("P1@r3", "P1@last"):
        todo += [(x, MP, "V1b", MP, "test2"), (x, "N1", "V1b", "N1", "test2"), (x, "N10R5", "V1b", "N10R5", "test2"), (x, MP, "best", "N10R5", "test2"),
                 (x, MP, "start", MP, "test2"), (x, MP, "V1b", MP, "test2_hold")]
    todo += [("V1b", MP, "best", "N10R5", "test2_hold"), ("V1b", "N10R5", "best", "N10R5", "test2"),
             ("start", MP, "best", "N10R5", "test2"), ("P1H@last", MP, "P1@last", MP, "test2_hold")]
    for x, px, y, py, sub in todo:
        c = contrast(x, px, y, py, sub)
        if c:
            S["contrasts"][f"{x}[{px}]-{y}[{py}]@{sub}"] = c

    # ---- pre-registered criteria
    def same_area(nm):
        return S["models"].get(nm, {}).get("test1", {}).get(MP, {}).get("overall", {}).get("mean")
    for x in ("P1H@last", "P1H@r3"):
        c = S["contrasts"].get(f"{x}[{MP}]-best[N10R5]@test2_hold")
        if c:
            t1 = same_area(x)
            r = {"lon_mae_rel": c["lon_mae_rel"], "lon_minus15pct": c["lon_mae_rel"] <= -0.15, "lon_r5_plus8pt": c["lon_r5_pt"] >= 8,
                 "lon_drive_ci_excludes_0": c["lon"]["drive_ci"][1] < 0, "lat_not_worse_0p3": c["lat"]["mean_diff"] <= 0.3,
                 "test1_2d": t1, "test1_le_1p05": t1 is not None and t1 <= 1.05}
            r["pass"] = bool((r["lon_minus15pct"] or r["lon_r5_plus8pt"]) and r["lon_drive_ci_excludes_0"] and r["lat_not_worse_0p3"] and r["test1_le_1p05"])
            S["criteria"][f"{x} held-out frames vs best.pth"] = r
    for x in ("P1@r3", "P1@last"):
        c = S["contrasts"].get(f"{x}[{MP}]-V1b[{MP}]@test2")
        if c:
            cx = S["models"].get(x, {}).get("test2", {}).get("calibration", {}).get(MP, {}).get("coverage_lon_1sigma")
            cy = S["models"].get("V1b", {}).get("test2", {}).get("calibration", {}).get(MP, {}).get("coverage_lon_1sigma")
            r = {"lon_diff": c["lon"]["mean_diff"], "lon_drive_ci": c["lon"]["drive_ci"], "lon_sample_ci": c["lon"]["sample_ci"],
                 "lon_not_worse_ci_upper_le_0p15": c["lon"]["drive_ci"][1] <= 0.15 and c["lon"]["sample_ci"][1] <= 0.15,
                 "coverage_1s_v1c": cx, "coverage_1s_v1b": cy, "coverage_higher": cx is not None and cy is not None and cx > cy}
            r["pass"] = bool(r["lon_not_worse_ci_upper_le_0p15"] and r["coverage_higher"])
            r["label"] = "matched steps (end of round 3)" if x == "P1@r3" else "full schedule (round 5), reported"
            S["criteria"][f"{x} vs V1b student ({MP})"] = r
    S["criteria"]["gate"] = {"pass": bool(S["gate"] and S["gate"].get("pass")), "start": dec.get("start"), "reason": dec.get("reason")}

    # ---- strata (anchor distance), multimodality by stratum
    da, vis = anchor_info("test2")
    if da is not None:
        import anchor_diag as AD
        st = {"frac_anchor_within_50m": float((np.abs(da) < 50).mean()), "models": {}, "multimodality": {}}
        for nm, proto in (("best", "N10R5"), ("V1b", MP), ("start", MP), ("P1@r3", MP), ("P1@last", MP), ("P1H@last", MP)):
            E = E_of(nm, proto)
            if E is None:
                continue
            for sub in ("test2", "test2_hold"):
                m = M[sub] & np.isfinite(E[2])
                st["models"][f"{nm}[{proto}]@{sub}"] = {"by_anchor_distance": AD.binned(E[2][m], da[m]),
                                                        "anchor_visible": float(E[2][m & vis].mean()) if (m & vis).any() else None,
                                                        "no_anchor_visible": float(E[2][m & ~vis].mean()) if (m & ~vis).any() else None}
            pr = P.get((nm, "test2"))
            if pr is not None and "second_mode_ratio" in pr:
                mm = np.isfinite(pr["second_mode_ratio"])
                st["multimodality"][nm] = {"by_anchor_distance": [{"bin": b["bin"], "n": b["n"], "frac_multimodal": b["lon_mae"]}
                                                                  for b in AD.binned((pr["second_mode_ratio"][mm] >= 0.2).astype(float), da[mm])]}
        S["strata_test2"] = st
    else:
        S["strata_test2"] = {"skipped": "anchors.json missing"}

    # ---- GPU parts: pairs, latency, distribution frames
    try:
        import torch
        from aniso_head import build_student
        from axis_head import build_axis
        from axis_infer import latency_all, run_pass_axis
        from eval_v import pair_recovery
        from v_specs import builders, model_spec
        specs = {"best": builders()["best"], "V1b": model_spec(sched["v1b_student"]["ckpt"], "aniso")}
        pr_ = pair_recovery(specs, "aniso", 40 if SMOKE else 1000)
        pp = RUNS / "d1_round1" / "pairs_test2.csv"
        if pp.exists():
            rows = [r for r in csv.DictReader(open(pp)) if r["name_i"] in set(keys2.tolist()) and r["name_j"] in set(keys2.tolist())]
            for nm in ("start", "P1@last", "P1H@last"):
                if nm in named and rows:
                    m_ = build_axis(named[nm]["ckpt"], heads_init=False)[0].cuda()
                    pr_[nm] = pair_axis(m_, rows, 40 if SMOKE else 1000); del m_
        S["pairs_test2"] = pr_
        nets = {"GeoFlow best.pth": build_student(os.environ["BEST_CKPT"], "orig", reinit=False)[0].cuda(),
                "V1b student": build_student(sched["v1b_student"]["ckpt"], "aniso", reinit=False)[0].cuda(),
                "V1c student": build_axis(named.get("P1H@last", named["start"])["ckpt"], heads_init=False)[0].cuda()}
        S["latency_batch1"] = latency_all(nets, n=50 if SMOKE else 200, warm=10 if SMOKE else 30)
        del nets; torch.cuda.empty_cache()
        # 16 held-out frames: longitudinal distribution before (stage-C' start) / after (P1-H last)
        if "P1H@last" in named:
            hi = np.flatnonzero(hold)
            sel16 = np.sort(np.random.default_rng(0).choice(hi, size=min(16, len(hi)), replace=False))
            D = {"idx": sel16}
            for tag, nm in (("before", "start"), ("after", "P1H@last")):
                m_ = build_axis(named[nm]["ckpt"], heads_init=False)[0].cuda()
                r, _ = run_pass_axis(m_, "test2", sel16, seeds=(0,), keep_p=True, pad=False)
                D[f"p_{tag}"] = r["lon_p"].astype(np.float32); D[f"n1_{tag}"] = r["main"]; D[f"sig_{tag}"] = r["sig"]
                D[f"origin_{tag}"] = r["p_origin_m"]
                D["bins"] = m_.bins.cpu().numpy(); del m_
            gt, th, _, _ = labels("test2"); D["gt"] = gt[sel16]; D["theta"] = th[sel16]
            atomic_npz(OUT / "eval" / "dist_frames.npz", **D)
    except Exception as e:  # noqa: BLE001
        import traceback
        S["gpu_parts_error"] = repr(e); log(f"pairs / latency / distribution frames failed: {e!r}\n{traceback.format_exc()[-1500:]}")
    # ---- pseudo-labels, isolation, per-checkpoint CSV
    S["pseudo_label_quality"] = {Pn: read_json(OUT / "stageC" / Pn / "pseudo_label_quality.json") for Pn in ("P1", "P1H")}
    S["holdout"] = read_json(OUT / "stageC" / "P1H" / "holdout.json")
    S["stageB"] = read_json(OUT / "stageB" / "gate.json")
    rows = [dict(protocol=k, **r) for k, v in S["pareto"].items() for r in v]
    if rows:
        ks = sorted({k for r in rows for k in r})
        p = OUT / "eval" / "per_checkpoint.csv"; p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=ks); w.writeheader(); w.writerows(rows)
    atomic_write_json(OUT / "eval" / "eval_v1c.json", S)
    for k, c in S["criteria"].items():
        log(f"criterion {k}: {'PASS' if c.get('pass') else 'FAIL'} " + json.dumps({a: (round(b, 3) if isinstance(b, float) else b)
                                                                                  for a, b in c.items() if a != 'pass'}, default=str)[:400])
    return 0


if __name__ == "__main__":
    try:
        from v_common import set_torch_flags
        set_torch_flags()
    except ImportError:
        pass
    sys.exit(main())
