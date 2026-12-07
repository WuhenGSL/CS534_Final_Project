#!/usr/bin/env python3
"""T-EXT report: FG2 / Loc2 released KITTI checkpoints on test2 with a grey ground image vs their published numbers.

    python ext_report.py --dir OUT --split FILE  -> OUT/REPORT_EXTGREY.md + OUT/ext_summary.json

Real-ground-image rows are NOT re-run (user decision 2026-12-03): they are the published KITTI cross-area, +-10 deg
numbers - Loc2 paper (arXiv 2509.09792v3, KITTI table: Loc2 5.60 / 3.01 m, and its FG2 row 7.31 / 4.15 m, identical to
FG2's README 'Updated' row) and, for reference, FG2's CVPR paper row (7.45 / 4.03 m; FG2 later revised its KITTI
evaluation, the released code computes the 'Updated' definitions, so the 'Updated' row is the like-for-like one).
Grey rows: measured here, each method's own released evaluation code and error definitions.
Contrast grey - published: differences of the reported metrics (no per-frame pairing is possible, so no CI on the
difference); the grey rows carry a 95 % drive-bootstrap CI of their own mean. Kept improvement over the centre guess
uses the 2D mean (published papers give no lat / lon means).
Conventions: FG2 rotates the aerial heading-up (the file's shift_x is lateral); Loc2 / GeoFlow rotate heading along +x
(shift_x longitudinal). Each method's centre-guess row uses its own axes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COND = [("fg2", "grey"), ("loc2", "grey"), ("loc2", "grey_rgb")]
LABEL = {("fg2", "grey"): "FG2, grey ground image (measured)", ("loc2", "grey"): "Loc2, grey ground image + depth of the grey image (measured)",
         ("loc2", "grey_rgb"): "Loc2, grey RGB, real-image depth (measured, diagnostic)"}
PUB = {"fg2": ("FG2, real ground image (published: Loc2 paper table = FG2 README 'Updated')",
               {"mean_m": 7.31, "median_m": 4.15, "lat_r1": 37.89, "lat_r5": 85.65, "lon_r1": 21.98, "lon_r5": 60.77, "yaw_mean_deg": 3.62, "yaw_median_deg": 2.37}),
       "loc2": ("Loc2, real ground image (published: Loc2 paper)",
                {"mean_m": 5.60, "median_m": 3.01, "lat_r1": 45.29, "lat_r5": 92.43, "lon_r1": 27.01, "lon_r5": 68.26, "yaw_mean_deg": 3.32, "yaw_median_deg": 2.12})}
REF = [("FG2 CVPR'25 paper row (before its evaluation update)", {"mean_m": 7.45, "median_m": 4.03, "lat_r1": 89.46, "lat_r5": 99.80, "lon_r1": 12.42, "lon_r5": 55.73, "yaw_mean_deg": 3.33, "yaw_median_deg": 1.88}),
       ("GeoFlow best.pth, real (our repro, official eval)", {"mean_m": 8.34, "median_m": 6.28, "lat_r1": 34.9, "lon_r1": 12.8}),
       ("GeoFlow best.pth, grey ground image (our earlier probe)", {"mean_m": 15.09})]
KEYS = ("mean_m", "median_m", "lat_r1", "lat_r5", "lon_r1", "lon_r5", "yaw_mean_deg")


def boot_mean(x, drv, n=2000, seed=0):
    ds = sorted(set(drv)); idx = {d: np.flatnonzero(drv == d) for d in ds}; rng = np.random.default_rng(seed); m = []
    for _ in range(n):
        pick = rng.choice(len(ds), len(ds), replace=True); m.append(x[np.concatenate([idx[ds[k]] for k in pick])].mean())
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def stats(te, lat, lon):
    return {"n": int(len(te)), "mean_m": float(te.mean()), "median_m": float(np.median(te)), "lat_mean_m": float(lat.mean()),
            "lon_mean_m": float(lon.mean()), "lat_r1": float((lat < 1).mean() * 100), "lat_r5": float((lat < 5).mean() * 100),
            "lon_r1": float((lon < 1).mean() * 100), "lon_r5": float((lon < 5).mean() * 100)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--split", required=True)
    a = ap.parse_args(); D = Path(a.dir)
    rows = [l.split() for l in open(a.split) if l.strip()]
    drv = np.array([r[0][:38] for r in rows]); gx = np.array([float(r[1]) for r in rows]); gy = np.array([float(r[2]) for r in rows])
    te_c = 20 * np.hypot(gx, gy)
    centre = {"fg2": stats(te_c, 20 * np.abs(gx), 20 * np.abs(gy)), "loc2": stats(te_c, 20 * np.abs(gy), 20 * np.abs(gx))}
    R = {"split": a.split, "n": len(rows), "published": {k: v[1] for k, v in PUB.items()}, "conditions": {}, "centre": centre,
         "vs_published": {}, "per_drive": {}}
    for m, c in COND:
        j = D / f"{m}_{c}.json"
        if not j.exists():
            continue
        J = json.loads(j.read_text()); z = np.load(D / f"{m}_{c}.npz"); S = dict(J["summary"])
        if J["complete"]:
            S["mean_drive_ci"] = boot_mean(z["trans"], drv)
            R["per_drive"][f"{m}_{c}"] = {d: float(z["trans"][drv == d].mean()) for d in sorted(set(drv))}
        R["conditions"][f"{m}_{c}"] = {**S, "complete": J["complete"], "ckpt_sha256": J["ckpt_sha256"], "torch": J["torch"], "gpu": J["gpu"]}
        P = PUB[m][1]; C = centre[m]
        R["vs_published"][f"{m}: {c} - published real"] = {**{k: S[k] - P[k] for k in KEYS},
                                                          "kept_2d_improvement": (C["mean_m"] - S["mean_m"]) / (C["mean_m"] - P["mean_m"])}
    (D / "ext_summary.json").write_text(json.dumps(R, indent=1))
    f = lambda x, k=2: "–" if x is None else f"{x:.{k}f}"
    L = ["# FG2 / Loc2 (released KITTI checkpoints) on KITTI test2 with a grey ground image\n",
         f"test2 cross-area, {len(rows):,} frames, +-10 deg orientation prior, +-20 m position prior (official test2 file). No training. "
         "Grey = every ground pixel 128/255. Grey rows measured with each method's released evaluation code; real-image rows are the "
         "published numbers (not re-run).\n",
         "| condition | n | mean (drive CI) | median | lat mean | lon mean | lat R@1m | lat R@5m | lon R@1m | lon R@5m | yaw mean | yaw median |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ("fg2", "loc2"):
        name, P = PUB[m]
        L.append(f"| {name} | – | {f(P['mean_m'])} | {f(P['median_m'])} | – | – | {f(P['lat_r1'], 1)} | {f(P['lat_r5'], 1)} | {f(P['lon_r1'], 1)} | "
                 f"{f(P['lon_r5'], 1)} | {f(P['yaw_mean_deg'])} | {f(P['yaw_median_deg'])} |")
        for mm, c in COND:
            x = R["conditions"].get(f"{mm}_{c}")
            if mm != m or not x:
                continue
            ci = f" [{x['mean_drive_ci'][0]:.2f}, {x['mean_drive_ci'][1]:.2f}]" if "mean_drive_ci" in x else ""
            L.append(f"| {LABEL[(mm, c)]}{'' if x['complete'] else ' (incomplete!)'} | {x['n']} | {f(x['mean_m'])}{ci} | {f(x['median_m'])} | "
                     f"{f(x['lat_mean_m'])} | {f(x['lon_mean_m'])} | {f(x['lat_r1'], 1)} | {f(x['lat_r5'], 1)} | {f(x['lon_r1'], 1)} | {f(x['lon_r5'], 1)} | "
                     f"{f(x['yaw_mean_deg'])} | {f(x['yaw_median_deg'])} |")
        x = centre[m]
        L.append(f"| centre guess ({m.upper()} axes) | {x['n']} | {f(x['mean_m'])} | {f(x['median_m'])} | {f(x['lat_mean_m'])} | {f(x['lon_mean_m'])} | "
                 f"{f(x['lat_r1'], 1)} | {f(x['lat_r5'], 1)} | {f(x['lon_r1'], 1)} | {f(x['lon_r5'], 1)} | – | – |")
    for name, x in REF:
        L.append(f"| *ref:* {name} | – | {f(x.get('mean_m'))} | {f(x.get('median_m'))} | – | – | {f(x.get('lat_r1'), 1)} | {f(x.get('lat_r5'), 1)} | "
                 f"{f(x.get('lon_r1'), 1)} | {f(x.get('lon_r5'), 1)} | {f(x.get('yaw_mean_deg'))} | {f(x.get('yaw_median_deg'))} |")
    L.append("\n## Grey − published real\n")
    L.append("| contrast | mean | median | lat R@1m | lat R@5m | lon R@1m | lon R@5m | yaw mean | kept 2D improvement over centre |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k, o in R["vs_published"].items():
        L.append(f"| {k} | {o['mean_m']:+.2f} | {o['median_m']:+.2f} | {o['lat_r1']:+.1f} | {o['lat_r5']:+.1f} | {o['lon_r1']:+.1f} | {o['lon_r5']:+.1f} | "
                 f"{o['yaw_mean_deg']:+.2f} | {100 * o['kept_2d_improvement']:.0f} % |")
    if R["per_drive"]:
        ks = list(R["per_drive"]); ds = list(next(iter(R["per_drive"].values())))
        L.append("\n## Per-drive mean 2D error, grey conditions (m)\n")
        L.append("| drive | n | " + " | ".join(ks) + " |"); L.append("|---|---|" + "---|" * len(ks))
        for d in ds:
            L.append(f"| {d.split('/')[1]} | {int((drv == d).sum())} | " + " | ".join(f"{R['per_drive'][k][d]:.2f}" for k in ks) + " |")
    L.append("\n## Notes\n")
    L += ["- Real rows are published, not re-run here, so grey − real also contains any difference between the authors' setup and this "
          "one (FG2: pure-PyTorch mmcv replacement; attention without xFormers; batch size; stochastic match sampling; package versions). "
          "No per-frame pairing, hence no CI on the contrast.",
          "- FG2's published 'Updated' row uses the lateral / longitudinal definitions of the released code (the CVPR row used the old ones).",
          "- Loc2 'grey' removes all ground-image information (its depth is the depth of the grey image); 'grey_rgb' keeps the real "
          "image's depth geometry and removes only appearance.",
          "- GeoFlow rows are from earlier rounds (official evaluator; grey = zero tensor after normalisation, i.e. mean grey)."]
    (D / "REPORT_EXTGREY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
