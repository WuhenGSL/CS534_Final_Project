#!/usr/bin/env python3
"""REPORT_D1.md from the D1 run directory (arms A0..A3, eval/<selected|last>/<split>/)."""
from __future__ import annotations

import argparse, csv, json, os

import numpy as np

SPLITS = ["test2", "test1", "source_val"]
ROLE = {"test2": "cross-area DEVELOPMENT", "test1": "same-area", "source_val": "selection (held-out source drives; epoch_050 saw them)"}


def load(d1, arm, tag, sp):
    d = os.path.join(d1, arm, "eval", tag, sp)
    if not os.path.exists(os.path.join(d, "summary.json")):
        return None
    S = json.load(open(os.path.join(d, "summary.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "per_sample.csv"))))
    S["_names"] = [r["name"] for r in rows]; S["_drives"] = np.array([r["drive"] for r in rows])
    S["_err"] = {k: np.array([float(r[k]) for r in rows]) for k in ("err2d", "lat_err", "lon_err")}
    return S


def boot(x1, x0, drives, kind, n=2000, seed=0):
    f = (lambda x: x) if kind == "mae" else (lambda x: (x <= 5).astype(float) * 100)
    d = f(x1) - f(x0); ug = sorted(set(drives))
    sums = np.array([d[drives == g].sum() for g in ug]); cnt = np.array([(drives == g).sum() for g in ug]); means = sums / cnt
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ug), (n, len(ug))); pooled = sums[idx].sum(1) / cnt[idx].sum(1); deq = means[idx].mean(1)
    si = rng.integers(0, len(d), (n, len(d))); samp = d[si].mean(1)
    tot = d.sum(); contrib = sorted(((g, d[drives == g].sum()) for g in ug), key=lambda t: -abs(t[1]))
    share = lambda k: float(sum(c for _, c in contrib[:k]) / tot) if abs(tot) > 1e-12 else float("nan")
    return {"pooled": float(d.mean()), "drive_ci": np.percentile(pooled, [2.5, 97.5]).tolist(), "sample_ci": np.percentile(samp, [2.5, 97.5]).tolist(),
            "drive_equal": float(means.mean()), "drive_equal_ci": np.percentile(deq, [2.5, 97.5]).tolist(),
            "top1_share": share(1), "top2_share": share(2), "top1_drive": contrib[0][0], "per_drive": dict(zip(ug, means.tolist()))}


def compare(d1, a1, a0, sp):
    S1, S0 = load(d1, a1, "selected", sp), load(d1, a0, "selected", sp)
    if S1 is None or S0 is None:
        return None
    n = min(len(S1["_names"]), len(S0["_names"]))
    # identical lists are required; a strict prefix is only accepted for --limit (smoke) evaluations
    assert S1["_names"][:n] == S0["_names"][:n], "different samples / order"
    truncated = len(S1["_names"]) != len(S0["_names"])
    dr = S0["_drives"][:n]; e1 = {k: v[:n] for k, v in S1["_err"].items()}; e0 = {k: v[:n] for k, v in S0["_err"].items()}
    return {"lon_mae": boot(e1["lon_err"], e0["lon_err"], dr, "mae"),
            "lon_r5": boot(e1["lon_err"], e0["lon_err"], dr, "r5"),
            "lat_mae": boot(e1["lat_err"], e0["lat_err"], dr, "mae"),
            "mean2d": boot(e1["err2d"], e0["err2d"], dr, "mae"),
            "S1": S1["main"]["overall"], "S0": S0["main"]["overall"], "drives": dr, "truncated_to": n if truncated else None}


def criteria(d1, a1, a0):
    c2, c1 = compare(d1, a1, a0, "test2"), compare(d1, a1, a0, "test1")
    if c2 is None or c1 is None:
        return None
    dr = c2["drives"]; sizes = {g: int((dr == g).sum()) for g in set(dr)}; largest = max(sizes, key=sizes.get)
    rel = c2["lon_mae"]["pooled"] / c2["S0"]["lon_mae"]
    if c2.get("truncated_to"):
        return {"supported": None, "note": f"smoke / truncated evaluation (n {c2['truncated_to']}): criteria not evaluated"}
    mae_ok = rel <= -0.10 and c2["lon_mae"]["drive_ci"][1] < 0
    r5_ok = c2["lon_r5"]["pooled"] >= 5 and c2["lon_r5"]["drive_ci"][0] > 0
    pd_ = c2["lon_mae"]["per_drive"]; tot = sum(-pd_[g] * sizes[g] for g in pd_); big = -pd_[largest] * sizes[largest]
    out = {"test2_lon_mae_rel": rel, "lon_mae_-10%_CI_excl_0": mae_ok, "lon_r5_+5pt_CI_excl_0": r5_ok,
           "lat_mae_not_worse_0.3": c2["lat_mae"]["pooled"] <= 0.3, "test1_2d_not_worse_0.15": c1["mean2d"]["pooled"] <= 0.15,
           "largest_drive": f"{largest} (n {sizes[largest]})", "largest_drive_share_of_lon_gain": (big / tot) if tot > 0 else None,
           "gain_not_>60%_largest": bool(tot > 0 and big / tot <= 0.60)}
    out["supported"] = bool((mae_ok or r5_ok) and out["lat_mae_not_worse_0.3"] and out["test1_2d_not_worse_0.15"] and out["gain_not_>60%_largest"])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--d1", required=True); a = ap.parse_args(); d1 = a.d1
    arms = [x for x in ("A0", "A1", "A2", "A3") if os.path.exists(os.path.join(d1, x, "selection.json"))]
    L = ["# D1 — dense heatmap head + along-road temporal consistency (KITTI)\n",
         "All arms start from epoch_050.pth (source drives only; source_val drives held out for checkpoint selection, which "
         "epoch_050 has already seen). Inference is single-frame. **Test2 is a development set** (used in earlier rounds). "
         "Bootstrap: 2000 resamples, seed 0, drive clusters (pooled and drive-equal) and samples; few drives.\n"]
    meta = json.load(open(os.path.join(d1, "run_meta.json"))) if os.path.exists(os.path.join(d1, "run_meta.json")) else {}
    if meta:
        L.append("Run meta: " + json.dumps(meta) + "\n")
    L.append("\n## Training cost and selection\n")
    L.append("| arm | head | temporal | epochs run | sec/epoch | peak mem GB | new params | total params | selected epoch (source_val 2D mean) | last epoch |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        c = json.load(open(os.path.join(d1, arm, "config.json")))
        tl = [json.loads(l) for l in open(os.path.join(d1, arm, "train_log.jsonl"))]
        s = json.load(open(os.path.join(d1, arm, "selection.json")))
        L.append(f"| {arm} | {c['kind']} | {c['temporal']} | {len(tl)} | {np.mean([r['sec'] for r in tl]):.0f} | {max(r['peak_mem_gb'] for r in tl):.1f} | "
                 f"{c['new_params']:,} | {c['total_params']:,} | {s['selected']['epoch']} ({s['selected']['source_val_mean2d']:.3f}) | {s['last']['epoch']} |")
    L.append("\nImage budget per epoch (identical across arms): " + json.load(open(os.path.join(d1, arms[0], "config.json")))["image_budget"])
    for arm in arms:
        sl = [json.loads(l) for l in open(os.path.join(d1, arm, "selection_log.jsonl"))]
        L.append(f"\n{arm} selection log: " + ", ".join(f"ep{s['epoch']}: 2D {s['source_val_mean2d']:.3f} / lon {s['source_val_lon_mae']:.3f}" for s in sl))
    for sp in SPLITS:
        L.append(f"\n## {sp} — {ROLE[sp]}\n")
        L.append("| arm | ckpt | decoder | 2D mean | median | P90 | R@1 | R@3 | R@5 | lat MAE | lat R@1 | lat R@3 | lat R@5 | lon MAE | lon R@1 | lon R@3 | lon R@5 | DE 2D | DE lon MAE |")
        L.append("|---" * 19 + "|")
        for arm in arms:
            for tag in ("selected", "last"):
                S = load(d1, arm, tag, sp)
                if S is None:
                    continue
                for dec in ("main", "hard", "soft_full"):
                    if dec not in S:
                        continue
                    o = S[dec]["overall"]; de = S[dec]["drive_equal"]
                    L.append(f"| {arm} | {tag} ep{S['epoch']} | {dec} | {o['mean']:.3f} | {o['median']:.3f} | {o['p90']:.2f} | {o['r1']:.1f} | {o['r3']:.1f} | {o['r5']:.1f} | "
                             f"{o['lat_mae']:.3f} | {o['lat_r1']:.1f} | {o['lat_r3']:.1f} | {o['lat_r5']:.1f} | {o['lon_mae']:.3f} | {o['lon_r1']:.1f} | "
                             f"{o['lon_r3']:.1f} | {o['lon_r5']:.1f} | {de['mean']:.3f} | {de['lon_mae']:.3f} |")
        L.append("\nPaired deltas (selected checkpoints; main decoder): value [drive-cluster CI] / sample CI; top-1/2 drive share of the total Δ\n")
        L.append("| comparison | Δ lon MAE | Δ lon R@5 (pt) | Δ lat MAE | Δ 2D mean | Δ lon MAE drive-equal [CI] | top-1 / top-2 share (lon MAE) |")
        L.append("|---|---|---|---|---|---|---|")
        fm = lambda b: f"{b['pooled']:+.3f} [{b['drive_ci'][0]:+.3f}, {b['drive_ci'][1]:+.3f}] / [{b['sample_ci'][0]:+.3f}, {b['sample_ci'][1]:+.3f}]"
        for a1, a0 in (("A1", "A0"), ("A2", "A0"), ("A3", "A0"), ("A2", "A1")):
            if a1 in arms and a0 in arms:
                c = compare(d1, a1, a0, sp)
                if c:
                    b = c["lon_mae"]
                    L.append(f"| {a1} − {a0} | {fm(b)} | {fm(c['lon_r5'])} | {fm(c['lat_mae'])} | {fm(c['mean2d'])} | "
                             f"{b['drive_equal']:+.3f} [{b['drive_equal_ci'][0]:+.3f}, {b['drive_equal_ci'][1]:+.3f}] | "
                             f"{b['top1_share']:.2f} ({b['top1_drive']}) / {b['top2_share']:.2f} |")
        if sp == "test2":
            S0 = load(d1, arms[0], "selected", sp)
            drives = sorted(S0["main"]["per_drive"])
            L.append("\nPer-drive lon MAE (selected): \n")
            L.append("| drive | n | " + " | ".join(arms) + " |"); L.append("|---|---|" + "---|" * len(arms))
            for d in drives:
                L.append(f"| {d} | {S0['main']['per_drive'][d]['n']} | " + " | ".join(f"{load(d1, x, 'selected', sp)['main']['per_drive'][d]['lon_mae']:.2f}" for x in arms) + " |")
    L.append("\n## Diagnostics (selected checkpoints)\n")
    L.append("| arm | split | ground shuffle Δ 2D mean | Δ lon | Δ lat | Spearman(std_u, lon err) | multi-modal frac |")
    L.append("|---|---|---|---|---|---|---|")
    for arm in arms:
        for sp in ("test2", "test1"):
            S = load(d1, arm, "selected", sp)
            if S is None or "ground_shuffle" not in S:
                continue
            g = S["ground_shuffle"]; u = S.get("uncertainty", {})
            L.append(f"| {arm} | {sp} | {g['delta_mean']:+.3f} | {g['delta_lon']:+.3f} | {g['delta_lat']:+.3f} | "
                     f"{u.get('spearman_std_u_vs_lon_err', float('nan')):.3f} | {u.get('multimodal_frac', float('nan')):.3f} |")
    L.append("\nReference: baseline best.pth ground shuffle on test2 ≈ +3.5 m (earlier probe; different checkpoint).\n")
    L.append("| arm | pairs | n | along-road disp MAE model | static (0) | recovery | direction acc % | mean pred |disp| |")
    L.append("|---|---|---|---|---|---|---|---|")
    for arm in arms:
        p = os.path.join(d1, arm, "eval", "selected", "pair_diag.json")
        if os.path.exists(p):
            for k, v in json.load(open(p)).items():
                L.append(f"| {arm} | {k} | {v['n']} | {v['disp_mae_model']:.3f} | {v['disp_mae_static']:.3f} | {v['recovery']:.3f} | "
                         f"{v['direction_acc']:.1f} | {v['mean_abs_pred_disp']:.3f} |")
    L.append("\nZOD reference (same-tile probe): ~7 % displacement recovery, ~60 % direction accuracy.\n")
    L.append("\n## Pre-registered criteria (vs A0 / A1, selected checkpoints)\n")
    for name, (x1, x0) in (("H1: A1 vs A0", ("A1", "A0")), ("H2: A2 vs A1", ("A2", "A1")), ("H2: A3 vs A0", ("A3", "A0"))):
        if x1 in arms and x0 in arms:
            c = criteria(d1, x1, x0)
            if c:
                L.append(f"- **{name}**: supported = **{c['supported']}**; " + ", ".join(f"{k}={v}" for k, v in c.items() if k != "supported"))
    L.append("\n## Checks\n")
    for arm in arms:
        for f in ("checks_dense.json", "checks_temporal.json"):
            p = os.path.join(d1, arm, f)
            if os.path.exists(p):
                L.append(f"- {arm} {f}: `{json.dumps(json.load(open(p)))}`")
    for f in ("pairs_train_info.json", "pairs_test2_info.json"):
        p = os.path.join(d1, f)
        if os.path.exists(p):
            info = json.load(open(p))
            pc = info.get("phase_correlation_check", {})
            L.append(f"- {f}: pairs {info['n_pairs']} from {info['n_frames']} frames, marker check {info['marker_check_max_px']:.2f} px, "
                     f"forward-when-later {info['frac_forward_when_j_after_i']}, phase correlation within 2 px {pc.get('frac_within_2px')}; "
                     f"per drive {json.dumps(info['pairs_per_drive'])}; d_fwd histogram {json.dumps(info['hist_d_fwd'])}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
