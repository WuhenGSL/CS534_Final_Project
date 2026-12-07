#!/usr/bin/env python3
"""REPORT_V1.md + figures (<= 30 files) from the round's JSON outputs. Works on partial rounds (gate failure)."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from v_common import OUT, FOLDS, log, read_json

DEVIATIONS = [
    "Head: the mean stays GeoFlow's polar mean (official decode rows); the official var / kappa scalars are re-used as "
    "log sigma_lon^2 / log sigma_lat^2 (m^2, crop axes), initialised to log 9 (prompt: zero-initialised Linear(hidden->4)). "
    "Reason: D1 showed a re-initialised head cannot re-learn same-area accuracy in the epochs available. Same layers, "
    "same parameter count, same latency; at initialisation predictions equal best.pth.",
    "Fallback decision split: the original head is kept only if the accuracy acceptance fails; the Spearman rule only "
    "decides whether the student's sigma_lon enters the fusion.",
    "k calibration: per target drive (pooled for drives < 100 frames) on leave-one-out prediction residuals of the fusion "
    "(median |r_lon| / sqrt(sigma^2 + var_loo) = 0.67), not on source_val (best.pth has memorised the source_val drives). "
    "The source_val fusion is run and reported as a diagnostic.",
    "sigma_lon of the unary capped at 25 m and k searched in [0.05, 10] (safety bounds; unspecified in the prompt).",
    "Geman-McClure kernel applied per crop axis to the metric residual (c = 3 m) inside an IRLS loop around an exact "
    "Kalman/RTS chain solver (the pose graph of a drive is a chain).",
    "Target-frame training crops are the frame's FIXED test crop (its 'GPS prior', drawn once) jittered by t ~ U(-5,5)^2 m "
    "and d ~ U(-5,5) deg; labels = fixed fused world position mapped into the jittered crop; no tile, no perturbation "
    "and no ground truth on the target path.",
    "Leak test expectation corrected: with independent per-frame crop offsets (KITTI test protocol) a zero predictor's "
    "fused error is not expected to stay at the centre-guess level; the exact test uses one offset per chain segment.",
    "BatchNorm in training mode during training (D1/T1 recipe); every stage-C micro-batch is 10 source + 10 target.",
    "Fresh AdamW per stage-C round (cosine within the round, as the prompt's per-round schedule).",
    "Odometry substitute: OXTS relative displacement between consecutive frames of a chain (segments break at gaps > 50 "
    "frames or steps > 15 m); the heading used for the crop axes and odometry is the OXTS heading.",
    "Data pipeline: Tier 0 / Tier 1 exact caches + Tier 2 photometric augmentation on the GPU (the smoke loader with PIL "
    "photometrics reached 32 img/s < 60, the agreed trigger). Geometry stays the exact official PIL ops on the full 1280 px "
    "tile; the photometric parameters are drawn with the official transform objects' RNG calls (identical values for equal "
    "seeds) and applied with torchvision tensor functions; pixel differences vs PIL come from rounding only (checks_v "
    "dataset: tier2_photometric_vs_official_pil). Every V1 training stage uses this pipeline; best.pth was trained with PIL.",
    "cuDNN benchmark is off during inference passes (it autotuned ~75 s per new input shape); training keeps it on and "
    "every training micro-batch has the same shape (partial steps are filled by wrapping the epoch permutation).",
    "If every stage-C checkpoint of a protocol violates the stop rule, the stage-A model is reported for it.",
]


def fmt(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def table(rows, hdr):
    s = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n"
    for r in rows:
        s += "| " + " | ".join(fmt(v) for v in r) + " |\n"
    return s


def sec_checks(L):
    c = read_json(OUT / "checks_v.json", {})
    L.append("## Checks (`checks_v.json`)\n")
    rows = []
    for sec, v in c.items():
        if not isinstance(v, dict):
            continue
        for k, x in v.items():
            if isinstance(x, dict) and "pass" in x:
                rows.append([sec, k, "PASS" if x["pass"] else "FAIL"])
    L.append(table(rows, ["section", "check", "result"]))
    lk = c.get("fusion", {})
    if lk:
        z = lk.get("predictor_segment_constant_perturbation", {})
        i = lk.get("predictor_independent_perturbations", {})
        L.append("Leak tests: zero / random predictor through the full labelling path. One crop offset per chain segment "
                 "(averaging impossible): fused / centre-guess lon error median ratio "
                 f"{fmt(z.get('zero', {}).get('median_ratio_fused_over_centre'), 3)} (zero), "
                 f"{fmt(z.get('random', {}).get('median_ratio_fused_over_centre'), 3)} (random); rule >= 0.9. "
                 "Independent offsets (real protocol, reported only): fused lon "
                 f"{fmt(i.get('zero', {}).get('fused_lon_mae'))} m vs centre guess {fmt(i.get('zero', {}).get('centre_guess_lon_mae'))} m. "
                 "The labelling path ran with V1_HIDE_GT=1 and produced identical labels.\n")


def sec_stage_a(L):
    R = read_json(OUT / "stageA" / "acceptance.json")
    L.append("## Stage A — anisotropic head warm-up\n")
    if not R:
        L.append("not run\n"); return
    rows = []
    for sp in ("sval", "test1", "test2"):
        for nm in ("best", "stageA"):
            m = R["splits"][sp][nm]
            rows.append([sp, nm, m["mean"], m["lon_mae"], m["lat_mae"], m["lon_r5"]])
    L.append(table(rows, ["split", "model", "2D mean", "lon MAE", "lat MAE", "lon R@5"]))
    d = R["decision"]
    L.append(f"Selected epoch {d['selected_epoch']}. Accuracy deltas {json.dumps({k: round(v, 3) for k, v in d['accuracy_deltas_m'].items()})} "
             f"(rule <= +0.10 m) -> head {'kept' if d['use_aniso_head'] else 'FALLBACK to the original head'}. "
             f"Spearman sigma_lon vs |lon err|: source_val {fmt(d['spearman_sval'], 3)} (rule >= 0.30), test1 {fmt(d['spearman_test1'], 3)}, "
             f"test2 {fmt(d['spearman_test2'], 3)} -> student sigma {'used' if d['use_student_sigma'] else 'not used'} in the fusion. "
             f"Latency batch 1: best.pth {fmt(d['latency_batch1']['best']['median_ms'])} ms, stage A {fmt(d['latency_batch1']['stageA']['median_ms'])} ms.\n")


def sec_gate(L):
    G = read_json(OUT / "stageB" / "gate.json")
    L.append("## Stage B — offline fusion and the gate (GT for diagnosis only)\n")
    if not G:
        L.append("not run\n"); return
    rows = []
    for sp, t in G["splits"].items():
        rows.append([sp, t["n"], t["single_lon_mae"], t["teacher_median_lon_mae"], t["fused_lon_mae"], t["fused_lon_mae_easiest50"],
                     t["ratio_fused_vs_single_lon"], t["fused_lat_mae"]])
    L.append(table(rows, ["split", "n", "single lon", "teacher median lon", "fused lon", "fused lon easiest 50 %", "fused/single", "fused lat"]))
    g = G["gate"]
    L.append(f"**Gate {'PASSED' if g['pass'] else 'FAILED'}** ({g['rule']}). Teacher (a) = {G['teacher_a']}; fusion sigma_lon scale = "
             f"{'student sigma' if G['use_student_sigma'] else 'dense std'}.\n")
    t = G["splits"]["test2"]
    rows = [[d, v["n"], v["single_lon"], v["teacher_median_lon"], v["fused_lon"], v["single_lat"], v["fused_lat"]] for d, v in t["per_drive"].items()]
    L.append("Per drive (test2):\n\n" + table(rows, ["drive", "n", "single lon", "teacher median lon", "fused lon", "single lat", "fused lat"]))
    L.append(f"Fusion failures (fused lon error > 5 m): {json.dumps(t['failures'])}. Fused-marginal calibration: {json.dumps(t['calibration_sigma_lon_fused'])}. "
             f"IRLS: {json.dumps({k: v for k, v in t['iteration_stats'].items() if k != 'non_converged'})}, non-converged chains {len(t['iteration_stats']['non_converged'])}.\n")
    cal = read_json(OUT / "stageB" / "calib_test2.json", {}).get("calibration", {})
    if cal:
        L.append("k calibration (LOO residuals): " + ", ".join(f"{d[-9:-5]} k={v['k']:.2f} ratio={v['ratio']:.2f} ({v['status'].split(' ')[0]})"
                                                         for d, v in cal.items() if not d.startswith("_")) + "\n")
    L.append("Interpretation: the fused trajectory is an OFFLINE teacher, not a sequential-localiser result. Under the KITTI test "
             "protocol every frame's crop perturbation is independent, so part of the fusion gain is the averaging of "
             "independent single-frame errors along the chain.\n")


def sec_em(L):
    L.append("## Pseudo-label quality per EM round (diagnosis only; never used for selection)\n")
    rows = []
    for P in ("P1", "P2A", "P2B"):
        q = read_json(OUT / "stageC" / P / "pseudo_label_quality.json", {})
        for r, v in sorted(q.items()):
            rows.append([P, r, v["refused"]["lon_mae"], v["refused"]["lat_mae"], v["refused"]["lon_r5"],
                         (v.get("student_single") or {}).get("lon_mae")])
    L.append(table(rows, ["protocol", "labels of round", "fused lon MAE", "fused lat MAE", "fused lon R@5", "student single lon"]) if rows else "not run\n")


def sec_final(L):
    S = read_json(OUT / "eval" / "eval_summary.json")
    L.append("## Evaluation (single-frame inference)\n")
    if not S:
        L.append("not run\n"); return
    rows = []
    for sp in ("test2", "test1", "sval"):
        for nm, v in S["splits"][sp].items():
            for tag in ("N10R5", "N1"):
                if tag in v:
                    o = v[tag]["overall"]; de = v[tag]["drive_equal"]
                    rows.append([sp, nm, tag, o["mean"], o["lon_mae"], o["lat_mae"], o["r1"], o["r3"], o["r5"], o["lon_r5"], de["lon_mae"]])
    L.append(table(rows, ["split", "model", "IRS", "2D mean", "lon MAE", "lat MAE", "R@1", "R@3", "R@5", "lon R@5", "drive-equal lon"]))
    rows = []
    for k, c in S["contrasts"].items():
        for m in ("lon", "err2d", "lat"):
            rows.append([k, m, c[m]["mean_diff"], f"[{c[m]['drive_ci'][0]:.2f}, {c[m]['drive_ci'][1]:.2f}]",
                         f"[{c[m]['sample_ci'][0]:.2f}, {c[m]['sample_ci'][1]:.2f}]", c[m]["drive_equal_diff"]])
    L.append("Paired contrasts on test2 (2000 resamples):\n\n" + table(rows, ["contrast", "metric", "mean diff", "drive CI", "sample CI", "drive-equal diff"]))
    for nm, c in S["criteria"].items():
        if c:
            L.append(f"- **{nm}** ({c['label']}): {'PASS' if c['pass'] else 'FAIL'} — lon MAE {100 * c['lon_mae_rel']:+.1f} % "
                     f"(-10 %: {c['lon_mae_minus10pct']}), lon R@5 +5 pt: {c['lon_r5_plus5pt']}, drive CI excludes 0: "
                     f"{c['lon_drive_ci_excludes_0']}, lat <= +0.3: {c['lat_not_worse_0p3']}, same-area deltas "
                     f"{json.dumps({k: round(v, 3) for k, v in c['same_area_deltas_2d'].items()})}")
    L.append("\nP1 gains are **adaptation** (target roads seen unlabelled through fused trajectories); P2 union is the primary "
             "claim (roads never seen).\n")
    st = S.get("strata_test2", {})
    if st and "skipped" not in st:
        L.append(f"### OSM anchor strata (test2; {100 * st['frac_anchor_within_50m']:.0f} % of frames have an anchor within 50 m, "
                 f"{100 * st['frac_any_anchor_visible']:.0f} % see one ahead)\n")
        rows = []
        for nm, v in st["models"].items():
            rows.append([nm] + [b["lon_mae"] for b in v["by_anchor_distance"]] + [v["anchor_visible"], v["no_anchor_visible"]])
        bins = [b["bin"] for b in next(iter(st["models"].values()))["by_anchor_distance"]]
        L.append(table(rows, ["model"] + [f"lon MAE {b}" for b in bins] + ["anchor visible", "none visible"]))
        L.append("The >= 50 m bin has no anchor nearby: gains there in P1 mean the model memorised the target roads (adaptation); "
                 "in P2 they would be generalisation.\n")
    rows = []
    for sp in ("test2", "test1", "sval"):
        for nm, v in S["splits"][sp].items():
            c = v.get("calibration")
            if c:
                rows.append([sp, nm, c["spearman_sig_lon_vs_lon_err"], c["coverage_lon_1sigma"], c["coverage_lon_2sigma"],
                             c["spearman_sig_lat_vs_lat_err"], c["coverage_lat_1sigma"], c["coverage_lat_2sigma"], c["median_sig_lon"]])
    if rows:
        L.append("### Calibration of the predicted sigma (new capability of the single-frame model)\n\n" +
                 table(rows, ["split", "model", "Spearman lon", "cov lon 1s", "cov lon 2s", "Spearman lat", "cov lat 1s", "cov lat 2s", "median sigma_lon"]) +
                 "Gaussian reference coverage: 68.3 % / 95.4 %.\n")
    pr = S.get("pairs_test2", {})
    if pr and "skipped" not in pr:
        rows = [[k, v["recovery"], v["direction_acc"], v["n"]] for k, v in pr.items() if isinstance(v, dict) and "recovery" in v]
        for k, v in pr.get("P2U", {}).items():
            rows.append([k, v["recovery"], v["direction_acc"], v["n"]])
        L.append("### Same-tile test2 pair recovery\n\n" + table(rows, ["model", "recovery", "direction acc %", "n pairs"]))
    lt = S.get("latency_batch1", {})
    if lt:
        L.append("### Latency (batch 1, encode + IRS N10 R5)\n\n" + table([[k, v["median_ms"], v["p90_ms"], v["params"]] for k, v in lt.items()],
                                                                         ["model", "median ms", "p90 ms", "params"]))


def figures(max_traj=8, n_ell=16):
    """Trajectory overlays (single vs fused vs GT) and example frames with anisotropic ellipses."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    from stage_b import load_fused
    from v_frames import load_frames, load_gt, load_prior
    from v_units import load_unit
    fd = OUT / "figures"; fd.mkdir(parents=True, exist_ok=True)
    fr = load_frames("test2"); gt = load_gt("test2", "diagnostics"); prior = load_prior("test2")
    fb = OUT / "stageB" / "fused_test2.npz"
    if not fb.exists():
        return 0
    F0 = load_fused(fb)
    last = sorted((OUT / "stageC" / "P1").glob("fused_r*.npz"))
    F1 = load_fused(last[-1]) if last else None
    G = read_json(OUT / "stageB" / "gate.json", {}); na = G.get("teacher_a", "best")
    ua = load_unit("teachers", na, "test2")["pred_mean"]
    single = prior["C"] + ua[:, :1] * prior["ex"] + ua[:, 1:2] * prior["ey"]
    n = 0
    for d in sorted(set(fr["drive"].tolist()))[:max_traj]:
        ii = np.flatnonzero(fr["drive"] == d); ii = ii[np.argsort(fr["frame"][ii])]
        o = gt["cam"][ii[0]]
        fig, axs = plt.subplots(1, 2 if F1 is not None else 1, figsize=(12 if F1 is not None else 6, 6), squeeze=False)
        for ax, (F, ttl) in zip(axs[0], [(F0, "stage B fusion")] + ([(F1, f"P1 after EM ({last[-1].stem})")] if F1 is not None else [])):
            ax.plot(*(gt["cam"][ii] - o).T, "k-", lw=2, label="GT (diagnosis)")
            ax.plot(*(single[ii] - o).T, ".", ms=2, color="tab:orange", alpha=0.5, label=f"single-frame ({na})")
            ax.plot(*(F["x"][ii] - o).T, "-", color="tab:blue", lw=1, label="fused")
            ax.set_aspect("equal"); ax.set_title(f"{d[-9:-5]} {ttl}"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(fd / f"traj_{d[-9:-5]}.png", dpi=110); plt.close(fig); n += 1
    # ellipses: stage A vs P1 on 16 frames (4 figures x 4)
    from v_common import LOCAL
    try:
        from v_cache import open_cache
        crop = open_cache("crop", "test2")
    except Exception:  # noqa: BLE001
        crop = None
    try:
        uA = load_unit("final", "stageA", "test2"); uP = load_unit("final", "P1", "test2")
    except FileNotFoundError:
        return n
    from v_frames import official_label_m
    lab = official_label_m(fr["gsx"], fr["gsy"], fr["theta"])
    pick = np.random.default_rng(0).choice(len(lab), size=min(n_ell, len(lab)), replace=False)
    mpp = 0.1958
    for f_i in range(0, len(pick), 4):
        fig, axs = plt.subplots(1, 4, figsize=(16, 4.4))
        for ax, i in zip(axs, pick[f_i:f_i + 4]):
            if crop is not None:
                ax.imshow(np.asarray(crop[i]), extent=(-256 * mpp, 256 * mpp, 256 * mpp, -256 * mpp))
            ax.plot(*lab[i], "w*", ms=12, mec="k", label="GT")
            for u, col, nm in ((uA, "tab:orange", "stage A"), (uP, "tab:cyan", "P1")):
                p = u["pred"][i]; s = u["sig"][i]
                ax.add_patch(Ellipse(p, 2 * s[0], 2 * s[1], fill=False, ec=col, lw=2))
                ax.plot(*p, "o", color=col, ms=5, label=nm)
            ax.set_xlim(-30, 30); ax.set_ylim(30, -30); ax.set_title(fr["key"][i][-30:], fontsize=7)
        axs[0].legend(fontsize=7, loc="lower left")
        fig.tight_layout(); fig.savefig(fd / f"ellipses_{f_i // 4}.png", dpi=110); plt.close(fig); n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    L = ["# REPORT V1-main — video-supervised self-distillation with an anisotropic-uncertainty head\n",
         f"Mode: {OUT.name}. Single-frame inference everywhere; the fusion is an offline teacher used for training only.\n"]
    sec_checks(L); sec_stage_a(L); sec_gate(L)
    if a.gate_only:
        L.append("## Round stopped after stage B (gate failed)\n\nNo training on labels that fail the gate (prompt §3.4). "
                 "See the per-drive table and the failure causes above. Proposal: see the reply / notes accompanying this report.\n")
    else:
        sec_em(L); sec_final(L)
    L.append("## Deviations\n\n" + "\n".join(f"- {d}" for d in DEVIATIONS) + "\n")
    tq = read_json(OUT / "checks_v.json", {}).get("dataset", {}).get("tier2_photometric_vs_official_pil")
    if tq:
        L.append("## Tier-2 validation (GPU vs PIL photometric, same seeds)\n\n```\n" + json.dumps(tq, indent=1)[:3000] + "\n```\n")
    tp = read_json(OUT.parent / "smoke" / "budget_gate.json")
    if tp:
        L.append(f"## Budget\n\nSmoke projection {fmt(tp.get('projected_h'))} h (cap {tp.get('cap_h')} h); "
                 f"stage times: {json.dumps(read_json(OUT / 'stage_times.json', {}))}\n")
    nfig = 0
    if not a.no_figures:
        try:
            nfig = figures()
        except Exception as e:  # noqa: BLE001
            L.append(f"(figures failed: {e})\n")
    L.append(f"Figures: {nfig} files in `figures/`.\n")
    (OUT / "REPORT_V1.md").write_text("\n".join(L))
    log(f"report: {OUT / 'REPORT_V1.md'} ({nfig} figures)")


if __name__ == "__main__":
    sys.exit(main())
