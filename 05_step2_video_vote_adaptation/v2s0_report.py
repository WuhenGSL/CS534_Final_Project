#!/usr/bin/env python3
"""V2-S0 scoring + report. This is the ONLY module of the round that reads ground truth (plus v2s0_checks.py).

    python v2s0_report.py      -> OUT/REPORT_V2S0.md, OUT/eval/summary_v2s0.json, OUT/eval/per_frame_<split>.csv.gz,
                                  OUT/figures/*.png

Errors are measured in frame i's heading-aligned axes (fwd = lon, right = lat), as label/prediction world position
minus the GT camera position. Inputs: rollouts (v2s0_rollouts.py), votes (v2s0_votes.py, GT-free), GT.

Definitions:
- student = rollout 0 of stage A (fixed deployment crop, IRS seed 0 = the single-frame number);
- mode = coordinate-wise median of the K rollouts.
- headroom H_i = |e_lon,student| - |e_lon,label|. A frame without a label (< 3 votes) has H_i = 0, no training signal.
- oracle bound Delta_max = mean_i max(H_i, 0), averaged over all frames of the split.
- gate scores (higher = predicts H_i > 0), all GT-free:
  - a = sigma_student - s;
  - b = consensus;
  - c = (sigma_student^2 - s^2) * consensus;
  - d = 8-rollout spread (lon MAD).
- AUROC on the labelled frames. Precision / Delta_gate at coverage c: the top c % of labelled frames by score;
  Delta_gate = sum over gated frames of H_i / N (all frames).

Selection on source_val only (pre-registered):
- aggregator x window = the lowest LOO lon MAE (ideal OXTS) among the configs that label at least 80 % of the frames
  (the coverage floor is a deviation, so that a window that labels few frames cannot win);
- gate score = the highest AUROC.
Both are applied unchanged to test1 / test2.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from v_common import KITTI_ROOT, OUT, SMOKE, atomic_write_json, boot_ci, log, read_json
from v_frames import fwd_right, load_frames, load_gt, load_odo

SPLITS = ("sval", "test1", "test2")
COVERAGES = (0.2, 0.4, 0.6)
COV_FLOOR = 0.8
RHO_BINS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 100)]
SCORES = ("a_sig_minus_s", "b_consensus", "c_var_x_cons", "d_spread")


def load_votes(sp, tag="votes"):
    z = np.load(OUT / "votes" / f"{tag}_{sp}.npz")
    cfg = {k.replace("__", "|"): z[k].astype(np.float64) for k in z.files if not k.startswith("per__")}
    per = {k[5:]: z[k] for k in z.files if k.startswith("per__")}
    return cfg, per, read_json(OUT / "votes" / f"{tag}_{sp}.json")


def err_hl(Wp, cam, f, r):
    e = Wp - cam
    return (e * f).sum(1), (e * r).sum(1)


def mstats(el, ea):
    m = np.isfinite(el)
    if not m.any():
        return {"n": 0}
    al, aa = np.abs(el[m]), np.abs(ea[m])
    return {"n": int(m.sum()), "coverage": float(m.mean()), "lon_mae": float(al.mean()), "lon_med": float(np.median(al)),
            "lat_mae": float(aa.mean()), "lat_med": float(np.median(aa)), "lon_r1": float((al <= 1).mean() * 100),
            "lon_r5": float((al <= 5).mean() * 100)}


def auroc(score, y):
    m = np.isfinite(score); s, y = score[m], y[m]
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    from scipy.stats import rankdata
    rk = rankdata(s)
    return float((rk[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def roc_curve(score, y, n=101):
    m = np.isfinite(score); s, y = score[m], y[m]
    th = np.quantile(s, np.linspace(0, 1, n))[::-1]
    P, N = max(y.sum(), 1), max((~y).sum(), 1)
    return [(float(((s >= t) & ~y).sum() / N), float(((s >= t) & y).sum() / P)) for t in th]


def gate_eval(score, H, lab):
    """score over all frames (NaN where no label); H over all frames (0 where no label)."""
    y = H > 0; m = lab & np.isfinite(score)
    out = {"auroc": auroc(np.where(m, score, np.nan), y), "coverage": {}}
    order = np.flatnonzero(m)[np.argsort(-score[m], kind="stable")]
    for c in COVERAGES:
        sel = order[:int(round(c * len(order)))]
        out["coverage"][str(c)] = {"n": int(len(sel)), "precision": float(y[sel].mean()) if len(sel) else float("nan"),
                                   "delta_gate_m": float(H[sel].sum() / len(H))}
    return out


def anchors(keys):
    ap = KITTI_ROOT / "osm" / "anchors.json"
    if not ap.exists():
        return None
    try:
        import anchor_diag as AD
        anch = json.load(open(ap))
        return np.array([AD.nearest_along(anch[str(k)]["anchors"], anch[str(k)]["cam"], anch[str(k)]["heading"])
                         if str(k) in anch else np.inf for k in keys])
    except Exception as e:  # noqa: BLE001
        log(f"anchor strata unavailable: {e}")
        return None


def corr_bins(e_lon, cam_err, f, chain, pos, s, tmax=600):
    """rho(d): corr of e_lon(i) and (e_j . f_i) for pairs of the same chain, binned by travelled distance."""
    acc = {b: np.zeros(6) for b in RHO_BINS}
    order = np.lexsort((pos, chain))
    ch, ps = chain[order], pos[order]
    for t in range(1, tmax + 1):
        a, b = order[:-t], order[t:]
        ok = (ch[:-t] == ch[t:]) & (ps[t:] - ps[:-t] == t)
        if not ok.any():
            break
        a, b = a[ok], b[ok]
        d = np.abs(s[b] - s[a])
        x = e_lon[a]; y = (cam_err[b] * f[a]).sum(1)
        for lo, hi in RHO_BINS:
            m = (d >= lo) & (d < hi)
            if m.any():
                acc[(lo, hi)] += [m.sum(), x[m].sum(), y[m].sum(), (x[m] ** 2).sum(), (y[m] ** 2).sum(), (x[m] * y[m]).sum()]
        if d.min() > RHO_BINS[-1][1]:
            break
    out = {}
    for (lo, hi), (n, sx, sy, sxx, syy, sxy) in acc.items():
        if n > 2:
            cov = sxy / n - sx * sy / n ** 2; vx = sxx / n - (sx / n) ** 2; vy = syy / n - (sy / n) ** 2
            out[f"{lo}-{hi}"] = {"n_pairs": int(n), "rho": float(cov / math.sqrt(max(vx * vy, 1e-12)))}
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from v2s0_votes import D_WIN, VO, VO_SEEDS, W_WIN, new_chains
    figd = OUT / "figures"; figd.mkdir(parents=True, exist_ok=True)
    (OUT / "eval").mkdir(parents=True, exist_ok=True)
    S = {"splits": {}, "selection": {}, "verdicts": {}, "checks": read_json(OUT / "checks_v2s0.json", {})}
    data = {}
    for sp in SPLITS:
        fr = load_frames(sp); cam = load_gt(sp, "eval")["cam"]; f, r = fwd_right(fr["h"])
        R = dict(np.load(OUT / "rollouts" / f"rollouts_{sp}.npz"))
        cfg, per, vinfo = load_votes(sp)
        el0, ea0 = err_hl(R["world"][0], cam, f, r)
        elm, eam = err_hl(per["mode"], cam, f, r)
        elb, eab = err_hl(R["world0_best"], cam, f, r)
        E = {}
        for k, v in cfg.items():
            Wl = v[:, 0:1] * f + v[:, 1:2] * r
            el, ea = err_hl(Wl, cam, f, r)
            el[~np.isfinite(v[:, 0])] = np.nan; ea[~np.isfinite(v[:, 0])] = np.nan
            E[k] = (el, ea)
        data[sp] = dict(fr=fr, cam=cam, f=f, r=r, R=R, cfg=cfg, per=per, vinfo=vinfo, el0=el0, ea0=ea0, elm=elm, eam=eam,
                        elb=elb, eab=eab, E=E)
        T = {"student_r0": mstats(el0, ea0), "mode_K": mstats(elm, eam), "best_r0": mstats(elb, eab), "configs": {}}
        for k, (el, ea) in E.items():
            T["configs"][k] = mstats(el, ea)
        # VO means over seeds per agg|win
        vo = {}
        for k in E:
            ag, win, odo = k.split("|")
            if odo.startswith("vo"):
                vo.setdefault(f"{ag}|{win}", []).append(T["configs"][k].get("lon_mae", np.nan))
        T["vo_mean_lon_mae"] = {k: float(np.nanmean(v)) for k, v in vo.items()}
        S["splits"][sp] = {"metrics": T, "chains": vinfo["info"]["ideal"]["n_chains"], "chain_len": vinfo["info"]["ideal"]["chain_len"]}
    # ---------------- selection on source_val
    sv = S["splits"]["sval"]["metrics"]["configs"]
    cands = {k: v for k, v in sv.items() if k.endswith("|ideal") and "_self" not in k and v.get("coverage", 0) >= COV_FLOOR}
    sel = min(cands, key=lambda k: cands[k]["lon_mae"]) if cands else None
    S["selection"]["config"] = sel
    S["selection"]["candidates_sval"] = {k: {"lon_mae": v["lon_mae"], "coverage": v["coverage"]} for k, v in sorted(cands.items())}

    def scores(sp, key):
        d = data[sp]; v = d["cfg"][key]; per = d["per"]
        sst = per["sig_lon"]; s_ = v[:, 2]; cons = v[:, 3]
        return {"a_sig_minus_s": sst - s_, "b_consensus": cons, "c_var_x_cons": (sst ** 2 - s_ ** 2) * cons,
                "d_spread": np.where(np.isfinite(s_), per["spread_lon"], np.nan)}

    def headroom(sp, key):
        d = data[sp]; el = d["E"][key][0]
        lab = np.isfinite(el)
        H = np.where(lab, np.abs(d["el0"]) - np.abs(el), 0.0)
        return H, lab
    if sel:
        H, lab = headroom("sval", sel); sc = scores("sval", sel)
        aucs = {k: gate_eval(np.where(lab, v, np.nan), H, lab)["auroc"] for k, v in sc.items()}
        S["selection"]["gate_auroc_sval"] = aucs
        S["selection"]["gate"] = max(aucs, key=lambda k: -1 if not np.isfinite(aucs[k]) else aucs[k])
    # ---------------- per split: headroom, oracle bound, gates, confirmation bias
    for sp in SPLITS:
        if not sel:
            break
        d = data[sp]; out = S["splits"][sp]
        ag, win, _ = sel.split("|")
        rows = {}
        for a_ in ("Vmed", "Vgm", "Vpg"):
            k = f"{a_}|{win}|ideal"
            if k not in d["E"]:
                continue
            H, lab = headroom(sp, k); pos = H > 0
            rows[k] = {"frac_H_pos_all": float(pos.mean()), "frac_H_pos_labelled": float(pos[lab].mean()) if lab.any() else None,
                       "median_H_pos_m": float(np.median(H[pos])) if pos.any() else 0.0, "delta_max_m": float(np.maximum(H, 0).mean()),
                       "student_lon_mae": float(np.abs(d["el0"]).mean()),
                       "bound_lon_mae_m": float(np.abs(d["el0"]).mean() - np.maximum(H, 0).mean()), "label_coverage": float(lab.mean())}
        out["headroom"] = rows
        H, lab = headroom(sp, sel); sc = scores(sp, sel)
        out["gates"] = {k: gate_eval(np.where(lab, v, np.nan), H, lab) for k, v in sc.items()}
        out["gate_roc"] = {k: roc_curve(np.where(lab, v, np.nan), H > 0) for k, v in sc.items()}
        # confirmation bias: include-self vs LOO at the selected window
        cb = {}
        for base, selfk in ((f"Vmed|{win}|ideal", f"Vmed_self|{win}|ideal"), (f"Vpg|{win}|ideal", f"Vpg_self|{win}|ideal")):
            if base in d["E"] and selfk in d["E"]:
                for nm, k in (("loo", base), ("self", selfk)):
                    el = d["E"][k][0]; m = np.isfinite(el)
                    cb[f"{k}"] = {"lon_mae": float(np.abs(el[m]).mean()) if m.any() else None,
                                  "corr_student_err_label_err": float(np.corrcoef(d["el0"][m], el[m])[0, 1]) if m.sum() > 2 else None}
        out["confirmation_bias"] = cb
        # VO at the selected aggregator / window
        out["selected_vo_lon_mae"] = out["metrics"]["vo_mean_lon_mae"].get(f"{ag}|{win}")
        out["selected_ideal"] = out["metrics"]["configs"][sel]
    # ---------------- correlation structure
    for sp in SPLITS:
        d = data[sp]; per = d["per"]
        e_mode = per["mode"] - d["cam"]
        rho = corr_bins(d["elm"], e_mode, d["f"], per["chain"], per["chain_pos"], per["s"])
        K = d["R"]["world"].shape[0]
        rv = None
        if K > 2:
            Er = np.stack([err_hl(d["R"]["world"][k], d["cam"], d["f"], d["r"])[0] for k in range(1, K)])
            C = np.corrcoef(Er); rv = float(C[np.triu_indices(K - 1, 1)].mean())
        elif K == 2:
            rv = float(np.corrcoef(d["el0"], err_hl(d["R"]["world"][1], d["cam"], d["f"], d["r"])[0])[0, 1])
        # compounded VO odometry error vs travelled distance (GT-chain = OXTS-chain for ideal: 0 by construction)
        fr = d["fr"]; odo = load_odo(sp); chains, nxt, seg, pos = new_chains(fr, odo)
        from fusion_noise import noisy_deltas
        sod = {f"{lo}-{hi}": [] for lo, hi in RHO_BINS}
        for s_ in (VO_SEEDS[:2] if SMOKE else VO_SEEDS):
            dv = noisy_deltas({"seg": seg, "next": nxt, "delta": odo["delta"]}, VO[0], VO[1], np.random.default_rng(1000 + s_))
            for ch in chains:
                if len(ch) < 2:
                    continue
                oi = np.zeros((len(ch), 2)); oi[1:] = np.cumsum(odo["delta"][ch[:-1]], 0)
                ov = np.zeros((len(ch), 2)); ov[1:] = np.cumsum(dv[ch[:-1]], 0)
                sd = np.zeros(len(ch)); sd[1:] = np.cumsum(np.linalg.norm(odo["delta"][ch[:-1]], axis=1))
                for t in (1, 2, 5, 10, 20, 50, 100, 200):
                    if t >= len(ch):
                        break
                    dd = sd[t:] - sd[:-t]; ee = ((ov[t:] - ov[:-t]) - (oi[t:] - oi[:-t]))
                    el = np.abs((ee * d["f"][ch[t:]]).sum(1))
                    for lo, hi in RHO_BINS:
                        m = (dd >= lo) & (dd < hi)
                        if m.any():
                            sod[f"{lo}-{hi}"].append(el[m] ** 2)
        sod = {k: float(np.sqrt(np.concatenate(v).mean())) if v else None for k, v in sod.items()}
        # N_eff(D) and the fit e_vote^2 = sigma_s^2 (1 + (N-1) rho) / N + sigma_odo^2
        sig_s2 = float(np.nanmean(d["elm"] ** 2))
        fit = {}
        for D in D_WIN:
            k = f"Vmed|D{D}|ideal"; v = d["cfg"].get(k)
            if v is None:
                continue
            nv = v[:, 4]; m = np.isfinite(v[:, 0]) & (nv >= 3)
            if not m.any():
                continue
            bins = [b for b in RHO_BINS if b[0] < D]
            rb = np.mean([rho[f"{lo}-{hi}"]["rho"] for lo, hi in bins if f"{lo}-{hi}" in rho]) if bins else np.nan
            N = float(np.median(nv[m]))
            neff = N / (1 + (N - 1) * max(rb, 0)) if np.isfinite(rb) else np.nan
            obs = float(np.sqrt(np.nanmean(d["E"][k][0][m] ** 2)))
            pred = float(np.sqrt(sig_s2 * (1 + (N - 1) * rb) / N)) if np.isfinite(rb) else None
            fit[str(D)] = {"median_votes": N, "rho_mean": float(rb), "n_eff": float(neff), "rms_observed": obs, "rms_predicted_ideal": pred}
        dstar_obs = min(fit, key=lambda x: fit[x]["rms_observed"]) if fit else None
        dstar_fit = min((x for x in fit if fit[x]["rms_predicted_ideal"] is not None), key=lambda x: fit[x]["rms_predicted_ideal"], default=None)
        S["splits"][sp]["correlation"] = {"rho_d": rho, "rho_views": rv, "sigma_odo_vo_lon_rms": sod, "fit": fit,
                                          "D_star_observed": dstar_obs, "D_star_fit": dstar_fit, "sigma_mode_lon_rms": math.sqrt(sig_s2)}
    # ---------------- strata
    for sp in SPLITS:
        if not sel:
            break
        d = data[sp]; fr = d["fr"]; odo = load_odo(sp)
        H, lab = headroom(sp, sel); el = d["E"][sel][0]
        gap = np.where(odo["next"] >= 0, fr["frame"][np.maximum(odo["next"], 0)] - fr["frame"], 0)
        speed = np.where(gap > 0, np.linalg.norm(odo["delta"], axis=1) / np.maximum(gap, 1) * 10.0, np.nan)
        da = anchors(fr["key"])
        st = {}
        groups = {"speed <3 m/s": speed < 3, "speed 3-8": (speed >= 3) & (speed < 8), "speed >=8": speed >= 8}
        if da is not None:
            groups.update({"anchor <20 m": np.abs(da) < 20, "anchor 20-50": (np.abs(da) >= 20) & (np.abs(da) < 50),
                           "anchor >=50 / none": ~(np.abs(da) < 50)})
        for dv in sorted(set(fr["drive"].tolist())):
            groups[f"drive {dv}"] = fr["drive"] == dv
        for g, m in groups.items():
            m = m & np.isfinite(d["el0"])
            if m.sum() < 5:
                continue
            mm = m & np.isfinite(el)
            st[g] = {"n": int(m.sum()), "student_lon": float(np.abs(d["el0"][m]).mean()),
                     "vote_lon": float(np.abs(el[mm]).mean()) if mm.any() else None, "frac_H_pos": float((H[m] > 0).mean()),
                     "delta_max": float(np.maximum(H[m], 0).mean())}
        S["splits"][sp]["strata"] = st
        d["speed"] = speed; d["anchor"] = da
    # ---------------- verdicts
    if sel:
        gate = S["selection"]["gate"]; t1 = S["splits"]["test1"]; hr = t1["headroom"].get(sel) or {}
        g = t1["gates"][gate]; c40 = g["coverage"]["0.4"]
        S["verdicts"]["G_test1"] = {"frac_H_pos": hr.get("frac_H_pos_all"), "median_H_pos_m": hr.get("median_H_pos_m"),
                                    "gate": gate, "auroc": g["auroc"], "delta_gate_40_m": c40["delta_gate_m"],
                                    "delta_max_m": hr.get("delta_max_m"),
                                    "pass": bool(hr and hr["frac_H_pos_all"] >= 0.30 and hr["median_H_pos_m"] >= 0.10
                                                 and g["auroc"] >= 0.65 and c40["delta_gate_m"] > 0)}
        t2 = S["splits"]["test2"]
        li, lv = t2["selected_ideal"].get("lon_mae"), t2.get("selected_vo_lon_mae")
        S["verdicts"]["G_test2"] = {"lon_mae_ideal": li, "lon_mae_vo": lv,
                                    "pass": bool(li is not None and li <= 3.0 and lv is not None and lv <= 3.5)}
    atomic_write_json(OUT / "eval" / "summary_v2s0.json", S)
    # ---------------- per-frame CSVs
    for sp in SPLITS:
        d = data[sp]; per = d["per"]
        cols = {"key": d["fr"]["key"], "drive": d["fr"]["drive"], "chain": per["chain"], "chain_pos": per["chain_pos"], "s_m": per["s"],
                "speed_mps": d.get("speed", np.full(len(per["s"]), np.nan)),
                "anchor_m": d["anchor"] if d.get("anchor") is not None else np.full(len(per["s"]), np.nan),
                "e_lon_student": d["el0"], "e_lat_student": d["ea0"], "e_lon_mode": d["elm"], "e_lat_mode": d["eam"],
                "e_lon_best": d["elb"], "e_lat_best": d["eab"], "sig_lon_student": per["sig_lon"], "sig_lat_student": per["sig_lat"],
                "spread_lon": per["spread_lon"], "spread_lat": per["spread_lat"], "k_pg": per["k"]}
        for k, v in d["cfg"].items():
            if not k.endswith("|ideal"):
                continue
            kk = k.replace("|ideal", "")
            cols[f"{kk}:e_lon"] = d["E"][k][0]; cols[f"{kk}:e_lat"] = d["E"][k][1]
            cols[f"{kk}:s"] = v[:, 2]; cols[f"{kk}:cons"] = v[:, 3]; cols[f"{kk}:n"] = v[:, 4]
        p = OUT / "eval" / f"per_frame_{sp}.csv.gz"
        with gzip.open(p, "wt", newline="") as fh:
            w = csv.writer(fh); w.writerow(list(cols))
            for i in range(len(per["s"])):
                w.writerow([(f"{c[i]:.4f}" if isinstance(c[i], (float, np.floating)) else c[i]) for c in cols.values()])
    # ---------------- figures
    if sel:
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
        for a_, sp in zip(ax, SPLITS):
            H, lab = headroom(sp, sel); a_.hist(np.clip(H[lab], -5, 5), bins=80, color="tab:blue"); a_.axvline(0, c="k", lw=0.8)
            a_.set_title(f"{sp}: H = |e_student| - |e_vote| ({sel})", fontsize=8); a_.set_xlabel("m")
        fig.tight_layout(); fig.savefig(figd / "headroom_hist.png", dpi=110); plt.close(fig)
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
        for a_, sp in zip(ax, SPLITS):
            T = S["splits"][sp]["metrics"]
            for ag, col in (("Vmed", "tab:blue"), ("Vgm", "tab:green"), ("Vpg", "tab:red")):
                y = [T["configs"].get(f"{ag}|D{D}|ideal", {}).get("lon_mae", np.nan) for D in D_WIN]
                yv = [T["vo_mean_lon_mae"].get(f"{ag}|D{D}", np.nan) for D in D_WIN]
                a_.plot(D_WIN, y, "-o", c=col, label=ag); a_.plot(D_WIN, yv, "--", c=col, alpha=0.6)
            a_.axhline(T["student_r0"]["lon_mae"], c="k", ls=":", label="student")
            a_.set_xscale("log"); a_.set_title(f"{sp}: LOO vote lon MAE vs D (dashed = VO)", fontsize=8); a_.set_xlabel("D (m)")
            a_.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figd / "evote_vs_D.png", dpi=110); plt.close(fig)
        fig, a_ = plt.subplots(figsize=(5, 3.4))
        for sp in SPLITS:
            rd = S["splits"][sp]["correlation"]["rho_d"]
            a_.plot(range(len(rd)), [v["rho"] for v in rd.values()], "-o", label=sp)
            a_.set_xticks(range(len(rd))); a_.set_xticklabels(list(rd), fontsize=7)
        a_.set_title("rho(d): lon error correlation vs travelled distance", fontsize=8); a_.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figd / "rho_d.png", dpi=110); plt.close(fig)
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for a_, sp in zip(ax, SPLITS):
            for k, v in S["splits"][sp]["gate_roc"].items():
                xs, ys = zip(*v); a_.plot(xs, ys, label=f"{k} ({S['splits'][sp]['gates'][k]['auroc']:.2f})")
            a_.plot([0, 1], [0, 1], "k:", lw=0.7); a_.set_title(f"{sp}: gate ROC for H > 0", fontsize=8); a_.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(figd / "gate_roc.png", dpi=110); plt.close(fig)
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for a_, sp in zip(ax, SPLITS):
            st = {k: v for k, v in S["splits"][sp]["strata"].items() if k.startswith("drive")}
            x = np.arange(len(st))
            a_.bar(x - 0.2, [v["student_lon"] for v in st.values()], 0.4, label="student")
            a_.bar(x + 0.2, [v["vote_lon"] or 0 for v in st.values()], 0.4, label="vote")
            a_.set_xticks(x); a_.set_xticklabels([k[6:] for k in st], fontsize=6, rotation=60); a_.set_title(f"{sp}: lon MAE per drive", fontsize=8)
            a_.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figd / "per_drive.png", dpi=110); plt.close(fig)
    report(S)
    return 0


def F(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:.{d}f}" if isinstance(x, (float, np.floating)) else str(x)


def table(rows, hdr):
    L = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    L += ["| " + " | ".join(F(c).replace("|", " ") for c in r) + " |" for r in rows]
    return "\n".join(L) + "\n"


def report(S):
    from v2s0_votes import D_WIN, W_WIN
    sel = S["selection"].get("config"); gate = S["selection"].get("gate")
    L = ["# V2-S0 — headroom map for a self-teacher (no training)\n",
         f"Mode: {'smoke' if SMOKE else 'full'}. Student = stage-A aniso student (rollout 0 = deployment crop, IRS a0.5 N10 R5 seed 0). "
         "Errors in each frame's heading axes; GT used for scoring only. Votes are leave-self-out unless marked _self.\n"]
    ck = S.get("checks") or {}
    L.append("## Checks\n\n" + "\n".join(f"- {k}: {'PASS' if v.get('pass') else 'FAIL'}" for k, v in ck.items() if isinstance(v, dict)) + "\n")
    L.append("## Chains\n\n" + table([[sp, S["splits"][sp]["chains"], S["splits"][sp]["chain_len"]["median"], S["splits"][sp]["chain_len"]["max"],
                                         S["splits"][sp]["chain_len"]["n_singletons"]] for sp in SPLITS],
                                        ["split", "chains", "median length", "max length", "singletons"]))
    # 4.1
    for sp in SPLITS:
        T = S["splits"][sp]["metrics"]
        rows = [[nm, v.get("lon_mae"), v.get("lon_med"), v.get("lat_mae"), v.get("lon_r1"), v.get("lon_r5"), v.get("coverage")]
                for nm, v in (("student r0", T["student_r0"]), ("mode of K", T["mode_K"]), ("best.pth r0", T["best_r0"]))]
        for ag in ("Vmed", "Vgm", "Vpg", "Vmed_self", "Vpg_self"):
            for win in [f"D{d}" for d in D_WIN] + [f"W{w}" for w in W_WIN] + ["C0"]:
                v = T["configs"].get(f"{ag}|{win}|ideal")
                if v and v.get("n"):
                    rows.append([f"{ag} {win}", v["lon_mae"], v["lon_med"], v["lat_mae"], v["lon_r1"], v["lon_r5"], v["coverage"],
                                 T["vo_mean_lon_mae"].get(f"{ag}|{win}")])
        L.append(f"## 4.1 {sp}: accuracy (ideal OXTS; last column = VO-grade odometry, mean of seeds)\n\n" +
                 table(rows, ["model / vote", "lon MAE", "lon med", "lat MAE", "lon R@1", "lon R@5", "label coverage", "lon MAE (VO)"]))
    L.append(f"## Selection (source_val only)\n\nAggregator x window: **{(sel or '-').replace('|', ' ')}** (lowest LOO lon MAE among configs labelling >= {int(COV_FLOOR * 100)} % "
             f"of frames). Gate score: **{gate}** (AUROCs on sval: " +
             ", ".join(f"{k} {F(v)}" for k, v in (S['selection'].get('gate_auroc_sval') or {}).items()) + ").\n")
    if sel:
        rows = []
        for sp in SPLITS:
            for k, v in S["splits"][sp]["headroom"].items():
                rows.append([sp, k, v["label_coverage"], v["frac_H_pos_all"], v["frac_H_pos_labelled"], v["median_H_pos_m"], v["delta_max_m"],
                             v["student_lon_mae"], v["bound_lon_mae_m"]])
        L.append("## 4.2-4.3 Headroom and oracle bound (window of the selected config)\n\n" +
                 table(rows, ["split", "vote", "coverage", "frac H>0 (all)", "frac H>0 (labelled)", "median H (H>0)", "Delta_max",
                              "student lon MAE", "bound lon MAE"]))
        rows = []
        for sp in SPLITS:
            for k, g in S["splits"][sp]["gates"].items():
                rows.append([sp, k, g["auroc"]] + sum([[g["coverage"][str(c)]["precision"], g["coverage"][str(c)]["delta_gate_m"]] for c in COVERAGES], []))
        L.append(f"## 4.4 Gate identifiability ({sel.replace('|', ' ')})\n\n" + table(rows, ["split", "score", "AUROC"] + sum([[f"prec@{int(c*100)}", f"Delta_gate@{int(c*100)}"] for c in COVERAGES], [])))
        rows = []
        for sp in SPLITS:
            for k, v in S["splits"][sp]["confirmation_bias"].items():
                rows.append([sp, k, v["lon_mae"], v["corr_student_err_label_err"]])
        L.append("## Confirmation-bias check (LOO vs include-self)\n\n" + table(rows, ["split", "vote", "lon MAE", "corr(e_student, e_label)"]))
    rows = []
    for sp in SPLITS:
        c = S["splits"][sp]["correlation"]
        rows.append([sp, c["rho_views"], c["sigma_mode_lon_rms"]] + [(c["rho_d"].get(f"{lo}-{hi}") or {}).get("rho") for lo, hi in RHO_BINS] +
                    [c["D_star_observed"], c["D_star_fit"]])
    L.append("## 4.5 Correlation structure\n\n" + table(rows, ["split", "rho_views", "sigma mode lon (rms)"] + [f"rho {lo}-{hi} m" for lo, hi in RHO_BINS] +
                                                          ["D* observed", "D* fit"]))
    rows = []
    for sp in SPLITS:
        c = S["splits"][sp]["correlation"]
        for D, v in c["fit"].items():
            rows.append([sp, D, v["median_votes"], v["rho_mean"], v["n_eff"], v["rms_observed"], v["rms_predicted_ideal"],
                         c["sigma_odo_vo_lon_rms"].get(next((f"{lo}-{hi}" for lo, hi in RHO_BINS if lo < float(D) <= hi), ""), None)])
    L.append("Fit e_vote(D)^2 = sigma_s^2 (1 + (N-1) rho) / N + sigma_odo(D)^2 (V-med, ideal OXTS: sigma_odo = 0 by construction; "
             "last column = compounded VO odometry lon error at that distance):\n\n" +
             table(rows, ["split", "D", "median votes", "mean rho", "N_eff", "rms observed", "rms predicted", "sigma_odo VO"]))
    if sel:
        for sp in SPLITS:
            st = S["splits"][sp]["strata"]
            L.append(f"## 4.6 Strata {sp} ({sel.replace('|', ' ')})\n\n" + table([[k, v["n"], v["student_lon"], v["vote_lon"], v["frac_H_pos"], v["delta_max"]] for k, v in st.items()],
                                                              ["stratum", "n", "student lon", "vote lon", "frac H>0", "Delta_max"]))
    V = S["verdicts"]
    if V:
        g1, g2 = V["G_test1"], V["G_test2"]
        L.append("## 5. Verdicts\n")
        L.append(f"- **G-test1: {'PASS' if g1['pass'] else 'FAIL'}**: frac H>0 {F(g1['frac_H_pos'])} (>= 0.30), median H {F(g1['median_H_pos_m'])} m "
                 f"(>= 0.10), gate {g1['gate']} AUROC {F(g1['auroc'])} (>= 0.65), Delta_gate@40 % {F(g1['delta_gate_40_m'], 3)} m (> 0). "
                 f"Delta_max on test1 = {F(g1['delta_max_m'], 3)} m.")
        if not g1["pass"]:
            L.append("  No label-free self-teacher of this kind (LOO temporal vote of the student's own rollouts) can improve test1 by the "
                     "pre-registered margin.")
        L.append(f"- **G-test2: {'PASS' if g2['pass'] else 'FAIL'}**: selected LOO vote lon MAE {F(g2['lon_mae_ideal'])} m ideal (<= 3.0), "
                 f"{F(g2['lon_mae_vo'])} m VO-grade (<= 3.5).")
        if g1["pass"] and g2["pass"]:
            L.append(f"- Recommended V2 stage C settings: {sel.split('|')[1]} window, {sel.split('|')[0]} aggregator, gate {g1['gate']}, coverage 40 %.")
    L.append("\n## Deviations\n\n"
             "- Label selection requires >= 80 % label coverage on sval (otherwise a tiny window labelling few frames could win).\n"
             "- V-PG: the Geman-McClure weights of the other frames and k come from the full-chain fusion, which includes frame i's "
             "unary (V1 code path); the LOO predictive itself excludes frame i.\n"
             "- s_i of V-med / V-GM uses N (vote count) for N_eff_hat (no GT-free estimate of rho); gate scores are rank-based.\n"
             "- sigma_odo(d) for ideal OXTS is 0 by construction (the KITTI GT pose is the OXTS pose); the VO-grade variant gives "
             "the drift diagnostic.\n"
             "- Rollout crops are drawn around the true camera position as protocol crops (as V1d A1), mapped to the fixed crop "
             "with relative geometry only.\n")
    (OUT / "REPORT_V2S0.md").write_text("\n".join(L))
    log(f"report: {OUT / 'REPORT_V2S0.md'}")


if __name__ == "__main__":
    sys.exit(main())
