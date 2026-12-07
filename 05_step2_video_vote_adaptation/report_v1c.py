#!/usr/bin/env python3
"""REPORT_V1C.md + figures (<= 50) from eval/eval_v1c.json, stage A' gate, stage B' gate, checks."""
from __future__ import annotations

import json
import sys

import numpy as np

from report_v import fmt, table
from v_common import OUT, log, read_json

HONESTY = [
    "P1 evaluates on the frames used (unlabelled) for adaptation; its gains in the >= 50 m anchor stratum are memorisation "
    "of target roads. P1-H measures same-road / unseen-frame generalisation (held-out 100-frame blocks, never in any "
    "adaptation stream) and is the headline.",
    "Held-out frames of P1-H lie between adapted blocks of the same drive: the odometry-interpolation bound (fused positions "
    "of held-out nodes from the adapted frames' teachers, GT diagnostic only) is tabulated so the student's held-out gain "
    "can be compared with what passing positions along the trajectory alone would give; the student never sees it.",
    "Odometry is ideal (OXTS relative poses); the GPS-prior offsets are per-frame independent under the KITTI protocol (a "
    "zero predictor + odometry already beats the centre guess); real GPS noise is temporally correlated.",
    "Same-area accuracy is traded for target accuracy (Pareto curves); reported models = last checkpoints.",
]
DEVIATIONS = [
    "V1c-A (after the absolute-head variant v1c_round1 failed the stage-A' gate twice: on frozen GeoFlow features the "
    "absolute read-out reached test1 2.1 m vs 0.81 m for GeoFlow's q-conditioned decoder; end-to-end training bought test1 "
    "back only by overfitting the source, test2 lon rising monotonically): both heads are conditioned on the hypothesis q "
    "through GeoFlow's coord_proj and predict the displacement q_gt - q; official 4 random starts per image (loss "
    "averaged); inference = official IRS a0.5 N10 R5 (main protocol, as GeoFlow / V1b); N1 also reported.",
    "Bins over the longitudinal DISPLACEMENT: [-44, 44] m at 0.5 m (K = 177); |q| <= 20 m and |label| <= 23.05 m, so no "
    "target is clipped (rate logged). Retry (pre-registered): 1 m bins (K = 89), heads lr 3e-4.",
    "Stage A' = 2-epoch heads-only warm-up (backbone + cross-attention frozen, BatchNorm eval; heads incl. coord_proj, lr "
    "1e-3 cosine) + 20 end-to-end epochs (1e-5 / 1e-4). Both candidates gated; stage C' starts from the end-to-end "
    "selection unless it fails the gate (then heads-only).",
    "Ground road pooling: rows ceil(0.6 H)..H-1 of the stride-32 ground map (H = 8 -> rows 5-7 = 3/8 = 37.5 %).",
    "Teacher (a) = the student's IRS estimate (seeds 0-2 mean, as V1b) and the distribution std at that estimate as "
    "sigma_lon; (b), (c) cached (sha256 identical to V1b); k calibration on the target drives' LOO residuals exactly as V1b.",
    "P1-H fusion: held-out frames are zero-information chain nodes (sigma = 1e4 m, z = crop centre) = exact marginalisation "
    "(checked against explicit compounding with the summed odometry covariance); fuse_trajectory.py unchanged.",
    "Longitudinal pseudo-label: soft target of width = fused marginal sigma_lon clipped to [0.5, 6] m (no sampling); lateral "
    "label smoothing kept; source GT width 1.0 m.",
    "V1c vs best.pth uses best.pth's official N10R5; V1c vs V1b student uses the main protocol for both (and N1).",
    "P2 not run (V1b: transfer to held-out drives ~ 0); budget used for P1-H and P1.",
]


def F(x, nd=2):
    return fmt(x, nd)


MP = "N1"       # main protocol of the V1c student (from eval_v1c.json)


def ov(S, nm, sub, proto="N1"):
    return (S["models"].get(nm, {}).get(sub, {}).get(proto) or {}).get("overall") or {}


def figures(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = OUT / "figures"; fd.mkdir(parents=True, exist_ok=True); n = 0
    # 1. Pareto
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for P, key, col in (("P1", f"test2_{MP}_lon", "tab:blue"), ("P1H", f"test2_hold_{MP}_lon", "tab:red"), ("P1H", f"test2_adapt_{MP}_lon", "tab:pink"),
                        ("V1b_P1C0", f"test2_{MP}_lon", "tab:grey")):
        rows = S["pareto"].get(P) or []
        pts = [(r.get(f"test1_{MP}_2d"), r.get(key)) for r in rows if r.get(f"test1_{MP}_2d") is not None and r.get(key) is not None]
        if pts:
            ax[0].plot(*zip(*pts), "-o", ms=3, color=col, label=f"{P} {key.replace(f'_{MP}_lon', '')}")
    G = S.get("gate") or {}
    for nm, mk in (("head_only", "s"), ("end_to_end", "D")):
        g = G.get(nm) or {}
        if g.get("test1_2d") is not None:
            ax[0].plot([g["test1_2d"]], [g["test2_lon"]], mk, ms=8, color="k", mfc="none", label=f"stage A' {nm}")
    b = ov(S, "best", "test2", "N10R5").get("lon_mae")
    if b:
        ax[0].axhline(b, ls=":", color="k", label="best.pth test2 lon (N10R5)")
    ax[0].set_xlabel(f"test1 2D (m, {MP})"); ax[0].set_ylabel(f"test2 lon MAE (m, {MP})"); ax[0].legend(fontsize=7); ax[0].set_title("Pareto per checkpoint")
    rows = S["pareto"].get("stageA") or []
    if rows:
        x = range(len(rows))
        for k, lab in ((f"test1_{MP}_2d", "test1 2D"), (f"test2_{MP}_lon", "test2 lon"), (f"sval_{MP}_2d", "sval 2D")):
            ax[1].plot(x, [r.get(k) for r in rows], "-o", ms=3, label=lab)
        ax[1].set_xticks(list(x)); ax[1].set_xticklabels([f"{r['run']}e{r['epoch']}" for r in rows], rotation=60, fontsize=7)
        ax[1].axhline(0.90, ls="--", lw=0.8, color="grey"); ax[1].axhline(7.60, ls="--", lw=0.8, color="grey")
        ax[1].set_title(f"stage A' per checkpoint ({MP})"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fd / "pareto.png", dpi=120); plt.close(fig); n += 1
    # 2. calibration: coverage of k * sigma
    import csv as _csv, gzip
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for nm in ("V1b", "start", "P1@r3", "P1@last", "P1H@last"):
        p = OUT / "eval" / "per_sample" / f"{nm.replace('@', '_at_')}_test2_{MP}.csv.gz"
        if not p.exists():
            continue
        rr = list(_csv.DictReader(gzip.open(p, "rt")))
        if not rr or "sig_lon" not in rr[0]:
            continue
        lon = np.array([float(r["lon_err"]) for r in rr]); s = np.array([float(r["sig_lon"]) for r in rr])
        ks = np.linspace(0.25, 3, 12)
        ax[0].plot(ks, [(lon <= k * s).mean() for k in ks], "-o", ms=3, label=nm)
        q = np.quantile(s, np.linspace(0, 1, 11)); mid, mae = [], []
        for a_, b_ in zip(q[:-1], q[1:]):
            m = (s >= a_) & (s <= b_)
            if m.any():
                mid.append(s[m].mean()); mae.append(lon[m].mean())
        ax[1].plot(mid, mae, "-o", ms=3, label=nm)
    from math import erf, sqrt
    ks = np.linspace(0.25, 3, 12)
    ax[0].plot(ks, [erf(k / sqrt(2)) for k in ks], "k:", label="Gaussian")
    ax[0].set_xlabel("k"); ax[0].set_ylabel("P(|lon err| <= k sigma_lon)"); ax[0].legend(fontsize=7)
    mx = ax[1].get_xlim()[1]; ax[1].plot([0, mx], [0, mx * 0.798], "k:", label="E|e| = 0.8 sigma")
    ax[1].set_xlabel("sigma_lon decile mean (m)"); ax[1].set_ylabel("lon MAE (m)"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fd / "calibration.png", dpi=120); plt.close(fig); n += 1
    # 3. distributions over the aerial crop (16 held-out frames, before / after)
    p = OUT / "eval" / "dist_frames.npz"
    if p.exists():
        D = np.load(p)
        try:
            from v_cache import SHAPES, cache_path
            from v_frames import load_frames
            from axis_head import _mpp
            mm = np.memmap(cache_path("crop", "test2"), dtype=np.uint8, mode="r", shape=(len(load_frames("test2")["key"]), *SHAPES["crop"]))
            mpp = _mpp()
        except Exception:  # noqa: BLE001
            mm = None; mpp = None
        fig, axs = plt.subplots(4, 4, figsize=(16, 16))
        for j, a_ in enumerate(axs.flat):
            if j >= len(D["idx"]):
                a_.axis("off"); continue
            i = int(D["idx"][j]); bins = D["bins"]
            if mm is not None:
                img = np.array(mm[i]); a_.imshow(img); c0 = img.shape[1] / 2
                for tag, col in (("before", "tab:orange"), ("after", "tab:cyan")):
                    pr = D[f"p_{tag}"][j]; y0 = c0 + D[f"n1_{tag}"][j][1] / mpp
                    org = float(D[f"origin_{tag}"][j]) if f"origin_{tag}" in D.files else 0.0
                    a_.plot(c0 + (org + bins) / mpp, y0 - pr / max(pr.max(), 1e-9) * 80, color=col, lw=1.5, label=tag)
                    a_.plot(c0 + D[f"n1_{tag}"][j][0] / mpp, y0, "o", color=col, ms=4)
                a_.plot(c0 + D["gt"][j][0] / mpp, c0 + D["gt"][j][1] / mpp, "g*", ms=10, label="GT")
                a_.set_xticks([]); a_.set_yticks([])
            else:
                for tag in ("before", "after"):
                    a_.plot(bins, D[f"p_{tag}"][j], label=tag)
                a_.axvline(D["gt"][j][0], color="g")
            a_.set_title(f"frame {i}: lon err {abs(D['n1_before'][j][0] - D['gt'][j][0]):.1f} -> {abs(D['n1_after'][j][0] - D['gt'][j][0]):.1f} m (crop x)", fontsize=8)
            if j == 0:
                a_.legend(fontsize=7)
        fig.suptitle("Predicted longitudinal distribution along the crop's forward axis (held-out frames): stage-C' start vs P1-H last")
        fig.tight_layout(); fig.savefig(fd / "lon_distributions_heldout.png", dpi=90); plt.close(fig); n += 1
    # 4. pseudo-label quality per round
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for Pn, col in (("P1", "tab:blue"), ("P1H", "tab:red")):
        q = (S.get("pseudo_label_quality") or {}).get(Pn) or {}
        ks = sorted(q, key=lambda k: int(k[1:]))
        if ks:
            ax.plot([int(k[1:]) for k in ks], [q[k]["refused"]["lon_mae"] for k in ks], "-o", color=col, label=f"{Pn} fused lon")
            ss = [(int(k[1:]), q[k]["student_single"]["lon_mae"]) for k in ks if q[k].get("student_single")]
            if ss:
                ax.plot(*zip(*ss), "--s", color=col, label=f"{Pn} student single lon (N1)")
            hi = [(int(k[1:]), q[k]["held_out_interpolation"].get("lon_mae")) for k in ks if (q[k].get("held_out_interpolation") or {}).get("lon_mae") is not None]
            if hi:
                ax.plot(*zip(*hi), ":^", color="tab:purple", label="P1-H held-out interpolation (GT diag.)")
    ax.set_xlabel("labels of round"); ax.set_ylabel("lon MAE (m)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fd / "pseudo_labels.png", dpi=120); plt.close(fig); n += 1
    return n


def sec_stageA(L, G):
    L.append(f"## Stage A' — gate ({G.get('protocol', 'N1')}; test1 <= 0.90, test2 lon <= 7.60, test2 2D <= 8.50, Spearman sval >= 0.30, test2 >= 0.35)\n")
    rows = []
    for nm in ("head_only", "end_to_end"):
        g = G.get(nm) or {}
        rows.append([nm, g.get("epoch"), g.get("test1_2d"), g.get("test2_lon"), g.get("test2_2d"), g.get("test2_lat"), g.get("rho_sval"),
                     g.get("rho_test2"), g.get("test2_cov_lon_1s"), (g.get("irs_N10R5") or {}).get("test2", {}).get("lon_mae"), "PASS" if g.get("pass") else "FAIL"])
    L.append(table(rows, ["candidate", "epoch", "test1 2D", "test2 lon", "test2 2D", "test2 lat", "rho sval", "rho test2", "cov 1s", "test2 lon N10R5", "gate"]))
    L.append(f"Start of stage C': **{G.get('start')}** — {G.get('start_reason')}. Source-label clipping: "
             f"{json.dumps(G.get('source_label_clipping'))}\n")
    rows = [[f"{k}e{r['epoch']}", r["sval_2d"], r["test1_2d"], r["test2_2d"], r["test2_lon"], r["test2_lat"], r["rho_sval"], r["rho_test2"],
             r["irs_N10R5"]["test2"]["lon_mae"]] for k in ("A0", "Ap") for r in (G.get("per_checkpoint") or {}).get(k, [])]
    L.append("### Stage A' per checkpoint\n\n" + table(rows, ["ckpt", "sval 2D", "test1 2D", "test2 2D", "test2 lon", "test2 lat", "rho sval", "rho test2", "test2 lon N10R5"]))
    ao = G.get("aerial_only_lateral") or {}
    if ao and "error" not in ao:
        rows = [[nm, sp, v["lat_mae_full"], v["lat_mae_f_vis_zeroed"], v["retained_fraction"]] for nm, d in ao.items() for sp, v in d.items()]
        L.append("### Aerial-only lateral diagnostic (lateral head with f_vis = 0 at test time; no criterion)\n\n" +
                 table(rows, ["model", "split", "lat MAE", "lat MAE f_vis zeroed", "full / zeroed"]))


def main():
    global MP
    S = read_json(OUT / "eval" / "eval_v1c.json")
    MP = (S or {}).get("main_protocol", "N1")
    L = ["# REPORT V1c — axis-decoupled distribution student inside the V1b pipeline (single-frame inference)\n"]
    c1, cv = read_json(OUT / "checks_v1c.json", {}), read_json(OUT / "checks_v.json", {})
    rows = [[src_n, sec, k, "PASS" if v.get("pass") else "FAIL"] for src_n, src in (("v1c", c1), ("v1", cv)) for sec, d in src.items()
            if isinstance(d, dict) for k, v in d.items() if isinstance(v, dict) and "pass" in v]
    L.append("## Checks\n\n" + table(rows, ["file", "section", "check", "result"]))
    hi = (c1.get("init") or {}).get("head_init") or {}
    if hi:
        L.append(f"Head init: mu_lon max {F(hi.get('mu_lon_max_abs'), 6)}, sigma_lon {hi.get('sigma_lon_range')}, f_vis vs best.pth "
                 f"{F(hi.get('fvis_max_abs_diff'), 7)}; params deployed {hi.get('params_deployed')} (GeoFlow {hi.get('params_geoflow')}, "
                 f"delta {hi.get('params_delta_vs_geoflow')}; heads {hi.get('params_head')}); bins {hi.get('geometry')}; ground rows pooled "
                 f"{hi.get('ground_rows_pooled')} of map {hi.get('ground_map_hw')}.\n")
    if not S:
        # stopped before the evaluation (stage-A' gate failed twice or stage-B' gate failed): diagnosis tables only
        dec = read_json(OUT / "stageA" / "decision_v1c.json") or {}
        for t in ("try1", "try2"):
            G = read_json(OUT / "stageA" / t / "gate.json")
            if G:
                L.append(f"# {t}\n"); sec_stageA(L, G)
        B = read_json(OUT / "stageB" / "gate.json")
        if B:
            L.append("## Stage B' gate\n\n```\n" + json.dumps(B.get("gate"), indent=1) + "\n```\n")
        L.append(f"Decision: {json.dumps(dec)}\n\nFinal evaluation not run (stopped at a gate).\n")
        (OUT / "REPORT_V1C.md").write_text("\n".join(L)); log(f"report (diagnosis): {OUT / 'REPORT_V1C.md'}"); return
    sec_stageA(L, S.get("gate") or {})
    # ---- stage B'
    B = S.get("stageB") or {}
    if B:
        g = B["splits"]["test2"]
        L.append("## Stage B' — fusion (V1b settings; teacher (a) = stage-C' start)\n")
        L.append(table([[sp, d["single_lon_mae"], d["teacher_median_lon_mae"], d["fused_lon_mae"], d["fused_lon_mae_easiest50"],
                         d["ratio_fused_vs_single_lon"], d["fused_lat_mae"], d.get("single_best_pth_lon_mae")] for sp, d in B["splits"].items()],
                       ["split", "single lon (a)", "teacher median lon", "fused lon", "fused lon easiest 50 %", "fused / single", "fused lat", "best.pth single lon"]))
        L.append(f"Gate: {'PASS' if B['gate']['pass'] else 'FAIL'} ({B['gate']['rule']}). P1-H adapted frames: fused lon "
                 f"{F(B['P1H']['adapted'].get('fused_lon_mae'))}; held-out interpolation (GT diagnostic) lon "
                 f"{F(B['P1H']['held_out_interpolation'].get('lon_mae'))} m on {B['P1H']['held_out_interpolation'].get('n')} frames; "
                 f"max information of held-out unaries {B['P1H']['max_info_hold_per_m2']:.1e} / m^2.\n")
    # ---- headline P1-H
    L.append("## P1-H (headline): same roads, held-out frames\n")
    H = S.get("holdout") or {}
    L.append(f"Hold-out: {H.get('n_held_out')} of {H.get('n_test2')} test2 frames ({F(100 * (H.get('frac_held_out') or 0), 1)} %), blocks of "
             f"{H.get('block')} every {H.get('every')}th.\n")
    rows = []
    for sub in ("test2_hold", "test2_adapt"):
        for nm, proto in (("best", "N10R5"), ("best", "N1"), ("V1b", MP), ("start", MP), ("P1H@r3", MP), ("P1H@last", MP), ("P1H@last", "N1" if MP != "N1" else "N10R5"), ("P1@last", MP)):
            o = ov(S, nm, sub, proto)
            if o:
                de = (S["models"][nm][sub][proto] or {}).get("drive_equal", {})
                rows.append([sub, f"{nm} [{proto}]", o["mean"], o["lon_mae"], o["lat_mae"], o["lon_r5"], o["r5"], de.get("lon_mae"),
                             ov(S, nm, "test1", proto).get("mean")])
    L.append(table(rows, ["frames", "model", "2D", "lon", "lat", "lon R@5", "R@5", "drive-eq lon", "test1 2D"]))
    L.append("V1b and P1@last adapted on ALL test2 frames (incl. the held-out ones) — shown on the held-out rows for reference only.\n")
    # ---- P1 and the model contrast
    L.append("## P1 (adaptation on all test2 frames) and the model contrast with the V1b student\n")
    st = S.get("steps") or {}
    L.append(f"Steps: V1c P1 cumulative {json.dumps({k: v for k, v in st.items() if k.startswith('P1_')})}; V1b P1-C0 total {st.get('V1b_P1C0_total')}.\n")
    rows = []
    for nm, proto in (("best", "N10R5"), ("V1b", "N10R5"), ("V1b", "N1"), ("start", MP), ("P1@r3", MP), ("P1@last", MP), ("P1@last", "N1" if MP != "N1" else "N10R5")):
        o = ov(S, nm, "test2", proto)
        if o:
            cal = (S["models"][nm]["test2"].get("calibration") or {}).get(proto, {})
            rows.append([f"{nm} [{proto}]", o["mean"], o["lon_mae"], o["lat_mae"], o["lon_r5"], ov(S, nm, "test1", proto).get("mean"),
                         ov(S, nm, "sval", proto).get("mean"), cal.get("coverage_lon_1sigma"), cal.get("spearman_sig_lon_vs_lon_err")])
    L.append(table(rows, ["model", "test2 2D", "lon", "lat", "lon R@5", "test1 2D", "sval 2D", "cov 1s", "Spearman"]))
    # ---- contrasts / criteria
    rows = [[k, c["x_lon_mae"], c["y_lon_mae"], c["lon"]["mean_diff"], f"[{c['lon']['drive_ci'][0]:.2f}, {c['lon']['drive_ci'][1]:.2f}]",
             f"[{c['lon']['sample_ci'][0]:.2f}, {c['lon']['sample_ci'][1]:.2f}]", 100 * c["lon_mae_rel"], c["lon_r5_pt"], c["lat"]["mean_diff"]]
            for k, c in S["contrasts"].items()]
    L.append("## Paired contrasts (drive-cluster + sample bootstrap)\n\n" + table(rows, ["contrast", "x lon", "y lon", "diff", "drive CI", "sample CI", "lon %", "lon R@5 pt", "lat diff"]))
    L.append("## Pre-registered criteria (reported model = last checkpoint)\n")
    for k, c in S["criteria"].items():
        L.append(f"- **{k}**: {'PASS' if c.get('pass') else 'FAIL'} — " + ", ".join(f"{a}: {F(b, 3) if isinstance(b, float) else b}" for a, b in c.items() if a != "pass"))
    # ---- IRS vs N1, calibration, multimodality
    rows = []
    for nm in ("start", "P1@r3", "P1@last", "P1H@last"):
        d = S["models"].get(nm, {}).get("test2", {})
        if d.get("irs_vs_n1"):
            rows.append([nm, d["irs_vs_n1"]["mean_abs_2d_m"], d["irs_vs_n1"]["mean_abs_x_m"], d["irs_vs_n1"]["mean_abs_y_m"],
                         ov(S, nm, "test2", "N1").get("lon_mae"), ov(S, nm, "test2", "N10R5").get("lon_mae")])
    L.append("## Official IRS loop (a0.5 N10 R5) vs single step on the absolute heads (test2)\n\n" +
             table(rows, ["model", "mean |IRS - N1| 2D (m)", "x", "y", "lon MAE N1", "lon MAE N10R5"]) +
             "\nExpected residual of the IRS loop: (mean of 10 starts - mu) / 32 per axis (~0.1-0.6 m), not 1 m.\n")
    rows = []
    for nm in ("V1b", "start", "P1@r3", "P1@last", "P1H@last"):
        for sub in ("test2", "test2_hold"):
            c = (S["models"].get(nm, {}).get(sub, {}).get("calibration") or {}).get(MP)
            mm = S["models"].get(nm, {}).get(sub, {}).get("multimodality") or {}
            if c:
                rows.append([nm, sub, c["spearman_sig_lon_vs_lon_err"], c["coverage_lon_1sigma"], c["coverage_lon_2sigma"], c["median_sig_lon"],
                             c["coverage_lat_1sigma"], mm.get("frac_second_mode_ge_0p2"), mm.get("median_entropy_nats")])
    L.append("## Calibration (N1) and longitudinal multimodality\n\n" + table(rows, ["model", "frames", "Spearman lon", "cov 1s", "cov 2s", "median sigma_lon",
                                                                                     "lat cov 1s", "frac 2nd mode >= 0.2", "median entropy"]))
    L.append("![calibration](figures/calibration.png)\n")
    stt = S.get("strata_test2") or {}
    if stt and "skipped" not in stt and stt.get("models"):
        bins = [b["bin"] for b in next(iter(stt["models"].values()))["by_anchor_distance"]]
        L.append("## OSM anchor strata (test2 lon MAE)\n\n" + table(
            [[nm] + [b["lon_mae"] for b in v["by_anchor_distance"]] + [v["anchor_visible"], v["no_anchor_visible"]] for nm, v in stt["models"].items()],
            ["model"] + bins + ["anchor visible", "none visible"]))
        if stt.get("multimodality"):
            L.append("Multimodal fraction (2nd mode >= 0.2) by anchor stratum:\n\n" + table(
                [[nm] + [b["frac_multimodal"] for b in v["by_anchor_distance"]] for nm, v in stt["multimodality"].items()], ["model"] + bins))
    pr = S.get("pairs_test2") or {}
    if pr and "skipped" not in pr:
        L.append("## Same-tile pair recovery (test2)\n\n" + table([[k, v.get("recovery"), v.get("direction_acc"), v.get("n")] for k, v in pr.items()
                                                                   if isinstance(v, dict) and "recovery" in v], ["model", "recovery", "direction %", "n"]))
    lt = S.get("latency_batch1") or {}
    if lt:
        L.append("## Latency (batch 1, same script) and parameters\n\n" + table([[k, v["median_ms"], v["p90_ms"], v["params"]] for k, v in lt.items()],
                                                                               ["model / protocol", "median ms", "p90 ms", "params (deployed)"]))
    rows = []
    for Pn, q in (S.get("pseudo_label_quality") or {}).items():
        for r, v in sorted((q or {}).items(), key=lambda kv: int(kv[0][1:])):
            rows.append([Pn, r, v["refused"]["lon_mae"], v["refused"]["lat_mae"], v["refused"]["lon_r5"], (v.get("student_single") or {}).get("lon_mae"),
                         (v.get("held_out_interpolation") or {}).get("lon_mae")])
    if rows:
        L.append("## Pseudo-label quality per EM round (GT, diagnosis only)\n\n" +
                 table(rows, ["protocol", "labels of round", "fused lon", "fused lat", "fused lon R@5", "student single lon (N1)", "held-out interpolation lon"]))
    L.append("![pareto](figures/pareto.png)\n![pseudo-labels](figures/pseudo_labels.png)\n![distributions](figures/lon_distributions_heldout.png)\n")
    L.append("## Honesty\n\n" + "\n".join(f"- {h}" for h in HONESTY) + "\n")
    L.append("## Deviations / decisions\n\n" + "\n".join(f"- {d}" for d in DEVIATIONS) + "\n")
    if S.get("gpu_parts_error"):
        L.append(f"GPU parts error: {S['gpu_parts_error']}\n")
    bg = read_json(OUT.parent / "smoke" / "budget_gate.json")
    L.append(f"## Budget\n\nSmoke projection {F((bg or {}).get('projected_h'))} h (cap {(bg or {}).get('cap_h')}); stage times "
             f"{json.dumps({k: round(v.get('dur_s', 0) / 3600, 2) for k, v in read_json(OUT / 'stage_times.json', {}).items()})}\n")
    try:
        nf = figures(S); L.append(f"({nf} figures in figures/)\n")
    except Exception as e:  # noqa: BLE001
        L.append(f"(figures failed: {e!r})")
    (OUT / "REPORT_V1C.md").write_text("\n".join(L))
    log(f"report: {OUT / 'REPORT_V1C.md'}")


if __name__ == "__main__":
    sys.exit(main())
