#!/usr/bin/env python3
"""Diagnostic 2: is the teacher's longitudinal correction linearly readable from the frozen single-frame representation
of unseen drives?

    python diag2_probe.py extract     GPU, eval + no_grad: stage A on every test1 / test2 frame -> f_vis (128), pre-pool fused
                                      tokens (ground-query cross-attention output, 8 x 32 token grid -> 4 x 8 block means x 128),
                                      deployed p0 (fixed starts); OUT/diag/d2/features_<split>.npz
    python diag2_probe.py probe       CPU: leave-one-drive-out ridge probes ZERO / CONST / CALIB / GLOBAL / SPATIAL, OOF
                                      predictions, metrics, bootstrap, GT evaluation after freezing; summary + report

Target: d_i = u_i^T (T_i - p0_i) with u_i = the deployed forward axis (crop +x, i.e. prior axis ex); T_i = V2 round-0
teacher (labelled frames only), p0_i = stage A deployed output; both in deployment-prior crop metres (diag_common).
Probe features never include world coordinates, drive / frame ids, teacher position / sigma, other frames or GT.
CALIB features: p0 in the deployed-heading frame relative to the crop centre (= p0, 2) and sin / cos of the deployed
heading (atan2 of the prior axis ex). GLOBAL / SPATIAL = those + D visual dims (D = min(128, 128, n_train - 1); PCA fitted
on the training fold only; standardisation likewise). Ridge: mean((d - g)^2) + lambda ||w||^2, intercept unpenalised,
lambda in {1e-4, 1e-2, 1} chosen by grouped (leave-one-drive-out) inner CV inside the outer training drives, with every
inner split re-fitting standardisation and PCA.

Teacher provenance (audited): labels are solved per chain inside a drive (chains never cross drives: asserted); beta
smoothing per chain; k_d calibrated per drive by a GT-free rule, except drives with < 100 frames, which share one pooled
k_d. Outer fold of drive h: training drives that share h's pooled k_d group are dropped from that fold's training set
(their labels depend on h's data); the held-out drive's own labels still depend on that group's pooled k (reported).
Spatial overlap: the fraction of held-out frames within 200 m of a training-drive frame (GT positions, split / evaluation
only). Secondary protocol "buffer200": training frames within 200 m of any held-out frame removed; approximate, since chain
smoothing inside a training drive is not undone. Results are called drive-held-out, never unseen-area.
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

import diag_common as D
from v_common import SMOKE, atomic_write_json, fail, log, official_errors

D2 = D.DG / "d2"
LAMBDAS = (1e-4, 1e-2, 1.0)
READOUTS = ("ZERO", "CONST", "CALIB", "GLOBAL", "SPATIAL")


# ---------------------------------------------------------------- extraction (GPU)
def cmd_extract():
    import torch
    from aniso_head import build_student
    from teachers_infer import gpu_norm
    from v_frames import load_frames
    D2.mkdir(parents=True, exist_ok=True); D.copy_refs()
    sa = D.stage_a(); sha0 = D.sha(sa)
    m = build_student(sa, "aniso", reinit=False)[0].cuda().eval(); mb = m.base
    torch.backends.cudnn.benchmark = False; t0 = time.time(); chk = {}
    for sp in D.SPLITS:
        n = len(load_frames(sp)["key"]); idx = np.arange(n) if not SMOKE else np.arange(min(n, 160))
        FV, SP_, P0 = [], [], []
        with torch.no_grad():
            for s in range(0, len(idx), 32):
                ii = idx[s:s + 32]; sat_u8, grd_u8 = D.load_inputs(sp, ii)
                sat = gpu_norm(torch.from_numpy(sat_u8).cuda()); grd = gpu_norm(torch.from_numpy(grd_u8).cuda())
                fs, fg = m.maps(sat, grd)
                sv = mb.sat_pos_embed(mb.sat_proj(fs[-1])).flatten(2).permute(0, 2, 1)
                gfeat = mb.grd_pos_embed(mb.grd_proj(fg[-1])); Hg, Wg = gfeat.shape[2], gfeat.shape[3]
                gv = gfeat.flatten(2).permute(0, 2, 1)
                fused, _ = mb.cross_attention(query=gv, key=sv, value=sv)                     # (B, Hg*Wg, 128), ground-token layout
                fvis = mb.global_pool(fused.permute(0, 2, 1)).squeeze(-1)
                ref = m.encode(sat, grd)
                chk.setdefault(sp, 0.0); chk[sp] = max(chk[sp], float((ref - fvis).abs().max()))
                B = fused.shape[0]; gh, gw = min(4, Hg), min(8, Wg)
                tok = fused.view(B, Hg, Wg, -1)
                blk = tok.view(B, gh, Hg // gh, gw, Wg // gw, -1).mean((2, 4))                 # (B, 4, 8, 128)
                p0 = D.irs_fixed(m, fvis, D.starts(sp, ii))
                FV.append(fvis.cpu().numpy()); SP_.append(blk.reshape(B, -1).half().cpu().numpy()); P0.append(p0.cpu().numpy())
        np.savez(D2 / f"features_{sp}.npz", idx=idx, fvis=np.concatenate(FV).astype(np.float32), spatial=np.concatenate(SP_),
                 p0=np.concatenate(P0).astype(np.float32), token_grid=np.array([Hg, Wg]), block_grid=np.array([gh, gw]))
        log(f"diag2 extract {sp}: {len(idx)} frames, token grid {Hg} x {Wg} -> blocks {gh} x {gw}, f_vis vs encode() max |d| {chk[sp]:.1e}")
    atomic_write_json(D2 / "extract.json", {"stage_a": sa, "sha256_before": sha0, "sha256_after": D.sha(sa), "fvis_matches_encode_max_abs": chk,
                                            "minutes": (time.time() - t0) / 60, "model_mode": "eval + no_grad"})


# ---------------------------------------------------------------- ridge machinery (CPU)
def fit_transform(Xv, Xc, tr, D_):
    """Standardise / PCA fitted on rows tr only. Xv visual (n, p) or None, Xc calib (n, 4). Returns a function."""
    mc, sc = Xc[tr].mean(0), Xc[tr].std(0) + 1e-9
    if Xv is None:
        return lambda rows: (Xc[rows] - mc) / sc
    mv = Xv[tr].mean(0); sv = Xv[tr].std(0) + 1e-6
    Z = (Xv[tr] - mv) / sv
    k = min(D_, Z.shape[1], len(tr) - 1)
    if k < Z.shape[1]:                     # randomized PCA (Halko et al.), fixed seed, 3 power iterations, fit on tr only
        g = np.random.default_rng(0); Q = np.linalg.qr(Z.T @ (Z @ g.normal(size=(Z.shape[1], k + 16))))[0]
        for _ in range(3):
            Q = np.linalg.qr(Z.T @ (Z @ Q))[0]
        Bm = Z @ Q; _, _, Vt = np.linalg.svd(Bm, full_matrices=False); V = Q @ Vt.T[:, :k]
    else:
        V = np.eye(Z.shape[1])
    Vs = V / np.sqrt(np.maximum((Z @ V).var(0), 1e-12))
    return lambda rows: np.hstack([((Xv[rows] - mv) / sv) @ Vs, (Xc[rows] - mc) / sc])


def ridge(X, y, lam):
    """argmin mean((y - b - Xw)^2) + lam ||w||^2 (b unpenalised)."""
    xm, ym = X.mean(0), y.mean(); Xc = X - xm; n = len(y)
    w = np.linalg.solve(Xc.T @ Xc / n + lam * np.eye(X.shape[1]), Xc.T @ (y - ym) / n)
    return w, ym - xm @ w


def fit_predict(kind, Xv, Xc, d, tr, te, groups, D_):
    if kind == "ZERO":
        return np.zeros(len(te)), None
    if kind == "CONST":
        return np.full(len(te), d[tr].mean()), None
    # inner grouped CV over the outer training drives
    ug = sorted(set(groups[tr].tolist())); se = {l: 0.0 for l in LAMBDAS}; nn = 0
    if len(ug) >= 2:
        for g in ug:
            itr, iva = tr[groups[tr] != g], tr[groups[tr] == g]
            T = fit_transform(Xv, Xc, itr, D_); A, Bv = T(itr), T(iva)          # standardisation / PCA re-fitted per inner split
            for lam in LAMBDAS:
                w, b = ridge(A, d[itr], lam); se[lam] += float(((d[iva] - (Bv @ w + b)) ** 2).sum())
            nn += len(iva)
        scores = {l: se[l] / nn for l in LAMBDAS}
    else:
        scores = {l: float("nan") for l in LAMBDAS}
    lam = min(scores, key=lambda l: (np.inf if not np.isfinite(scores[l]) else scores[l], l)) if any(np.isfinite(v) for v in scores.values()) else 1e-2
    T = fit_transform(Xv, Xc, tr, D_); w, b = ridge(T(tr), d[tr], lam)
    return T(te) @ w + b, {"lambda": lam, "inner_mse": scores}


def gt_metrics(P, gt, th):
    tot, lat, lon = official_errors(P, gt, th); a = lambda x, t: float((x <= t).mean() * 100)
    return {"2d_mae": float(tot.mean()), "lon_mae": float(lon.mean()), "lat_mae": float(lat.mean()), "r1_2d": a(tot, 1), "r5_2d": a(tot, 5)}


def tfit(d, g):
    mse = float(((d - g) ** 2).mean()); md2 = float((d ** 2).mean()); GT = float((d ** 2 - (d - g) ** 2).mean())
    return {"n": int(len(d)), "teacher_fit_MSE": mse, "G_T": GT, "teacher_fit_MAE": float(np.abs(d - g).mean()),
            "eta": GT / md2 if md2 > 1e-6 else None, "mean_d2": md2}


def cmd_probe():
    from eval_v import labels
    from v_common import boot_ci
    from v_frames import load_frames, load_gt, load_prior
    t0 = time.time(); S = {"audit": {}, "splits": {}}
    Lj = json.load(open(D.DG / "ref" / "labels.json"))
    for sp in D.SPLITS:
        Z = np.load(D2 / f"features_{sp}.npz"); idx = Z["idx"]
        T, lab, rt = D.teacher_crop(sp); fr = load_frames(sp); pr = load_prior(sp)
        p0 = Z["p0"].astype(np.float64); keep = lab[idx] & np.all(np.isfinite(T[idx]), 1)
        rows = np.flatnonzero(keep); fi = idx[rows]
        d = (T[fi, 0].astype(np.float64) - p0[rows, 0])                   # u = crop +x = deployed forward axis
        hd = np.arctan2(pr["ex"][fi, 1], pr["ex"][fi, 0])
        Xc = np.c_[p0[rows], np.sin(hd), np.cos(hd)]
        Xg = Z["fvis"][rows].astype(np.float64); Xs = Z["spatial"][rows].astype(np.float64)
        drv = np.asarray(fr["drive"])[fi]; ud = sorted(set(drv.tolist()))
        # ---- provenance audit
        odo = np.load(D.DG / "ref" / f"odo_full_{sp}.npz")
        nxt = odo["next"]; cross = int(sum(1 for i in range(len(nxt)) if nxt[i] >= 0 and fr["drive"][i] != fr["drive"][nxt[i]]))
        kd = ((Lj.get("variants", {}).get("model", {}) or {}).get(sp, {}) or {}).get("k_d", {})
        pooled = sorted(dd for dd, v in kd.items() if "pooled" in str(v[1] if isinstance(v, (list, tuple)) else v))
        cam = load_gt(sp, "diagnostics")["cam"][fi].astype(np.float64)
        aud = {"chains_crossing_drives": cross, "pooled_kd_drives": pooled, "teacher_round_trip_m": rt, "n_labelled_used": int(len(rows)),
               "n_frames_extracted": int(len(idx)), "drives": {dd: int((drv == dd).sum()) for dd in ud}}
        if cross:
            fail("diag2_chains", f"{sp}: {cross} odometry links cross drives")
        S["audit"][sp] = aud
        D_ = 128
        res = {"folds": {}, "oof": {r: np.full(len(rows), np.nan) for r in READOUTS}, "protocols": {}}
        for proto in ("drive_held_out", "buffer200"):
            oof = {r: np.full(len(rows), np.nan) for r in READOUTS}; folds = {}
            for h in ud:
                te = np.flatnonzero(drv == h); trd = [x for x in ud if x != h and not (h in pooled and x in pooled)]
                tr = np.flatnonzero(np.isin(drv, trd))
                ov = None
                if len(tr):
                    from scipy.spatial import cKDTree
                    kt = cKDTree(cam[tr]); dist, _ = kt.query(cam[te], k=1); ov = float((dist < 200).mean())
                    if proto == "buffer200":
                        kh = cKDTree(cam[te]); dh, _ = kh.query(cam[tr], k=1); tr = tr[dh >= 200]
                if len(tr) < 10 or len(set(drv[tr].tolist())) < 1:
                    folds[h] = {"skipped": f"{len(tr)} training frames"}; continue
                fo = {"n_test": int(len(te)), "n_train": int(len(tr)), "train_drives": sorted(set(drv[tr].tolist())), "dropped_pooled_kd": h in pooled,
                      "frac_test_within_200m_of_train_drives": ov}
                for r in READOUTS:
                    Xv = Xg if r == "GLOBAL" else (Xs if r == "SPATIAL" else None)
                    g, info = fit_predict(r, Xv, Xc, d, tr, te, drv, D_)
                    oof[r][te] = g
                    if info:
                        fo[f"{r}_lambda"] = info["lambda"]
                folds[h] = fo
            ev = np.isfinite(oof["ZERO"])
            out = {"folds": folds, "n_eval": int(ev.sum())}
            if ev.sum() < 3:
                out["skipped"] = "no evaluable fold"; res["protocols"][proto] = out; continue
            for r in READOUTS:
                g = oof[r][ev]; dd = d[ev]; dv = drv[ev]
                per = {x: tfit(dd[dv == x], g[dv == x]) for x in sorted(set(dv.tolist()))}
                out[r] = {"sample_weighted": tfit(dd, g), "per_drive": per,
                          "drive_macro": {k: float(np.mean([p[k] for p in per.values() if p[k] is not None])) for k in ("teacher_fit_MSE", "G_T", "teacher_fit_MAE")}}
            # paired G_T contrasts (per-frame gain differences), drive-cluster bootstrap on fixed OOF predictions
            gain = {r: d[ev] ** 2 - (d[ev] - oof[r][ev]) ** 2 for r in READOUTS}
            out["contrasts"] = {f"{a} - {b}": boot_ci(gain[a] - gain[b], drv[ev]) for a, b in
                                (("SPATIAL", "GLOBAL"), ("GLOBAL", "CALIB"), ("SPATIAL", "CALIB"), ("GLOBAL", "CONST"), ("SPATIAL", "CONST"),
                                 ("CALIB", "ZERO"), ("GLOBAL", "ZERO"), ("SPATIAL", "ZERO"))}
            # GT evaluation after freezing (independent evaluator; never fed back)
            gt, th, _, _ = labels(sp); G0, TH = gt[fi][ev], th[fi][ev]
            P0 = p0[rows][ev]; gtm = {"before (p0)": gt_metrics(P0, G0, TH)}
            for r in READOUTS[1:]:
                P = P0.copy(); P[:, 0] += oof[r][ev]; gtm[r] = gt_metrics(P, G0, TH)
                e0 = (G0[:, 0] - P0[:, 0]); e1 = (G0[:, 0] - P[:, 0])
                gtm[r]["G_Y_deployed_axis"] = float((e0 ** 2 - e1 ** 2).mean())
            out["gt_after_freezing"] = gtm
            res["protocols"][proto] = out
            if proto == "drive_held_out":
                res["oof"] = oof; res["ev"] = ev
        S["splits"][sp] = res["protocols"]
        with open(D2 / f"oof_{sp}.csv", "w") as fh:
            fh.write("frame_index,drive,d," + ",".join(f"g_{r}" for r in READOUTS) + "\n")
            for j in range(len(rows)):
                fh.write(f"{fi[j]},{drv[j]},{d[j]:.4f}," + ",".join("" if not np.isfinite(res['oof'][r][j]) else f"{res['oof'][r][j]:.4f}" for r in READOUTS) + "\n")
    S["minutes_cpu"] = (time.time() - t0) / 60
    S["checks"] = checks()
    atomic_write_json(D2 / "summary.json", S)
    figure(S); report(S)
    log(f"diag2 probe: done in {S['minutes_cpu']:.1f} min")


def checks():
    """Synthetic checks: ridge closed form vs lstsq, PCA fit only on training rows, metric formulas."""
    rng = np.random.default_rng(0); X = rng.normal(size=(200, 5)); y = X @ np.arange(5) + 3 + rng.normal(0, .1, 200)
    w, b = ridge(X, y, 1e-12); w2 = np.linalg.lstsq(np.c_[X, np.ones(200)], y, rcond=None)[0]
    Xv = rng.normal(size=(100, 20)); Xc = rng.normal(size=(100, 4)); tr = np.arange(60); te = np.arange(60, 100)
    T1 = fit_transform(Xv, Xc, tr, 8)(te); Xv2 = Xv.copy(); Xv2[te] += 100.0; T2 = fit_transform(Xv2, Xc, tr, 8)(tr)
    T3 = fit_transform(Xv, Xc, tr, 8)(tr)
    d = rng.normal(size=50); g = rng.normal(size=50); m = tfit(d, g)
    return {"ridge_vs_lstsq_max": float(max(np.abs(w - w2[:5]).max(), abs(b - w2[5]))), "pca_uses_train_rows_only": bool(np.allclose(T2, T3)),
            "G_T_identity": abs(m["G_T"] - float((2 * d * g - g ** 2).mean())) < 1e-12, "transform_shape": list(T1.shape)}


def figure(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a_, sp in zip(ax, D.SPLITS):
        P = S["splits"].get(sp, {}).get("drive_held_out")
        if not P or P.get("skipped"):
            continue
        x = np.arange(len(READOUTS))
        a_.bar(x - 0.2, [P[r]["sample_weighted"]["G_T"] for r in READOUTS], 0.4, label="G_T sample-weighted")
        a_.bar(x + 0.2, [P[r]["drive_macro"]["G_T"] for r in READOUTS], 0.4, label="G_T drive-macro")
        a_.axhline(0, c="k", lw=0.8); a_.set_xticks(x); a_.set_xticklabels(READOUTS, fontsize=8); a_.set_title(f"{sp}: teacher-fit gain (m²)", fontsize=9); a_.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(D2 / "gain.png", dpi=120); plt.close(fig)


def report(S):
    f = lambda x, k=3: "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (f"{x:.{k}f}" if isinstance(x, float) else str(x))
    L = ["# Diagnostic 2 — frozen-representation readout of the teacher's longitudinal correction (drive-held-out)\n",
         "Stage A (source-only; never adapted on any test drive), eval + no_grad. d = u^T (T - p0) on the deployed forward axis. "
         "Linear ridge readouts with the same outer folds; OOF predictions once per fold. eta is the probe's relative teacher-fit gain, "
         "not a share of information or an upper bound. Bootstrap CIs are over drives on fixed OOF predictions (probe re-training "
         "uncertainty not covered); with few drives they are unstable.\n"]
    for sp in D.SPLITS:
        a = S["audit"].get(sp, {})
        L.append(f"## {sp}\n\nAudit: {a.get('n_labelled_used')} labelled frames in {len(a.get('drives', {}))} drives; chains crossing drives "
                 f"{a.get('chains_crossing_drives')}; pooled-k_d drives {a.get('pooled_kd_drives') or 'none'}; teacher round trip {f(a.get('teacher_round_trip_m'), 9)} m.\n")
        for proto, P in S["splits"].get(sp, {}).items():
            if P.get("skipped"):
                L.append(f"### {proto}\n\nskipped: {P['skipped']} (" + "; ".join(f"{h}: {v.get('skipped', 'ok')}" for h, v in P["folds"].items()) + ")\n"); continue
            L.append(f"### {proto}\n\n| readout | G_T (sample) | G_T (drive-macro) | teacher-fit MSE | MAE | eta |\n|---|---|---|---|---|---|")
            for r in READOUTS:
                x = P[r]; L.append(f"| {r} | {f(x['sample_weighted']['G_T'])} | {f(x['drive_macro']['G_T'])} | {f(x['sample_weighted']['teacher_fit_MSE'])} | "
                                   f"{f(x['sample_weighted']['teacher_fit_MAE'])} | {f(x['sample_weighted']['eta'])} |")
            L.append("\nPer drive G_T: " + "; ".join(f"{dd} (n {P['GLOBAL']['per_drive'][dd]['n']}): " + ", ".join(f"{r} {f(P[r]['per_drive'][dd]['G_T'])}" for r in READOUTS[1:])
                                                for dd in P["GLOBAL"]["per_drive"]))
            L.append("\n| paired G_T contrast | mean | drive CI | sample CI | drives |\n|---|---|---|---|---|")
            for k, c in P["contrasts"].items():
                L.append(f"| {k} | {c['mean_diff']:+.4f} | [{c['drive_ci'][0]:+.4f}, {c['drive_ci'][1]:+.4f}] | [{c['sample_ci'][0]:+.4f}, {c['sample_ci'][1]:+.4f}] | {c['n_drives']} |")
            L.append("\nGT evaluation after freezing (independent evaluator; official axes; G_Y on the deployed axis):\n\n| | 2D MAE | lon MAE | lat MAE | R@1 | R@5 | G_Y |\n|---|---|---|---|---|---|---|")
            for k, g in P["gt_after_freezing"].items():
                L.append(f"| {k} | {f(g['2d_mae'])} | {f(g['lon_mae'])} | {f(g['lat_mae'])} | {f(g['r1_2d'], 1)} | {f(g['r5_2d'], 1)} | {f(g.get('G_Y_deployed_axis'))} |")
            L.append("\nFolds: " + "; ".join(f"{h}: " + (v.get("skipped") or f"train {v['n_train']} / test {v['n_test']}, within 200 m {f(v['frac_test_within_200m_of_train_drives'], 2)}"
                                                       + (", pooled-k drives dropped" if v.get('dropped_pooled_kd') else "")) for h, v in P["folds"].items()) + "\n")
    L.append("Reading rules (prompt): a GLOBAL gain across drives -> readable signal, check training first; SPATIAL > GLOBAL paired, across several drives, and "
             "above CONST / CALIB -> supports testing spatial architectures; gains from one drive, CIs over 0, or teacher-fit gains with worse GT -> "
             "insufficient evidence; no gain -> only 'the current frozen representation and linear probes found no generalisable teacher correction'. "
             "test1 and test2 are judged separately.\n")
    L.append(f"Checks: {json.dumps(S['checks'])}. CPU time {S['minutes_cpu']:.1f} min.\n")
    (D2 / "REPORT_D2.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    {"extract": cmd_extract, "probe": cmd_probe}[sys.argv[1]]()
