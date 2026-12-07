#!/usr/bin/env python3
"""Paired comparison of eval_irs outputs: aerial-only vs full GeoFlow at matched epochs (same test pairs, same starts)."""
import argparse, csv, json, os
import numpy as np

def boot_ci(diff, groups, n_boot, rng):
    diff = np.asarray(diff); out = {"mean_diff": float(diff.mean())}
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    s = diff[idx].mean(1); out["sample_ci"] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
    ug = sorted(set(groups)); gi = {g: np.where(np.asarray(groups) == g)[0] for g in ug}
    sums = np.array([diff[gi[g]].sum() for g in ug]); cnts = np.array([len(gi[g]) for g in ug])
    b = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    s = sums[b].sum(1) / cnts[b].sum(1)
    out["drive_ci"] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
    out["n_drives"] = len(ug)
    out["per_drive_mean_diff"] = {g: float(diff[gi[g]].mean()) for g in ug}
    out["drives_where_first_better"] = int(sum(diff[gi[g]].mean() < 0 for g in ug))
    return out



ap = argparse.ArgumentParser()
ap.add_argument("--pairs", nargs="+", required=True, help="label=REF_DIR,AO_DIR (eval_irs output dirs)")
a = ap.parse_args()
KEYS = [("a0.5|R5|N10", "default a0.5 N10 R5"), ("a1.0|R1|N10", "one full step a1 N10 R1")]
rng = np.random.default_rng(0)
L = ["# Aerial-only vs full GeoFlow (KITTI)\n",
     "kept = share of the full model's improvement over the centre guess that aerial-only keeps.\n",
     "| comparison | config | model | mean | median | lat mean | lon mean | lat R@1m | lon R@1m | R@5m |",
     "|---|---|---|---|---|---|---|---|---|---|"]
C = ["\n| comparison | config | AO - full (m) | 95% CI samples | 95% CI drives | drives where AO worse | kept total / lat / lon |",
     "|---|---|---|---|---|---|---|"]
for spec in a.pairs:
    label, dirs = spec.split("=", 1); ref, ao = dirs.split(",")
    R = {d: json.load(open(os.path.join(d, "results.json"))) for d in (ref, ao)}
    P = {d: list(csv.DictReader(open(os.path.join(d, "per_sample.csv")))) for d in (ref, ao)}
    assert [r["name"] for r in P[ref]] == [r["name"] for r in P[ao]], "different test pairs"
    drives = [r["drive"] for r in P[ref]]
    cen = R[ref]["centre_guess"]
    for k, cname in KEYS:
        for d, mname in ((ref, "full"), (ao, "aerial-only")):
            s = R[d]["summaries"][k]
            L.append(f"| {label} | {cname} | {mname} (ep {R[d]['ckpt_epoch']}) | {s['mean']:.2f} | {s['median']:.2f} | "
                     f"{s['lat_mean']:.2f} | {s['lon_mean']:.2f} | {s['lat_r1']:.1f} | {s['lon_r1']:.1f} | {s['r5']:.1f} |")
        diff = np.array([float(x[k]) for x in P[ao]]) - np.array([float(x[k]) for x in P[ref]])
        b = boot_ci(diff, drives, 2000, rng)
        sr, sa = R[ref]["summaries"][k], R[ao]["summaries"][k]
        kept = lambda m: 100 * (cen[m] - sa[m]) / max(1e-9, cen[m] - sr[m])
        C.append(f"| {label} | {cname} | {b['mean_diff']:+.2f} | [{b['sample_ci'][0]:+.2f}, {b['sample_ci'][1]:+.2f}] | "
                 f"[{b['drive_ci'][0]:+.2f}, {b['drive_ci'][1]:+.2f}] | {b['n_drives'] - b['drives_where_first_better']}/{b['n_drives']} | "
                 f"{kept('mean'):.0f}% / {kept('lat_mean'):.0f}% / {kept('lon_mean'):.0f}% |")
    L.append(f"| {label} | — | centre guess | {cen['mean']:.2f} | {cen['median']:.2f} | {cen['lat_mean']:.2f} | {cen['lon_mean']:.2f} | "
             f"{cen['lat_r1']:.1f} | {cen['lon_r1']:.1f} | {cen['r5']:.1f} |")
print("\n".join(L + C))
