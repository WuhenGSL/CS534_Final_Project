#!/usr/bin/env python3
"""Evaluate C0 / O1 / C1 / C2 (+ fixed 0.5*delta, + C2 shuffled-ground diagnostic) on test1, test2 and source-val.

C0 = frozen GeoFlow p0 (IRS alpha 0.5, N 10, R 5, seed 0, from the cache; identical for every configuration).
O1 = p0 + clip(dot(p_gt - p0, u), -20, 20) u   (oracle, evaluation-only).
C1/C2 = epoch-15 heads, centre = p0, no perturbation. 0.5*delta reported as a fixed magnitude diagnostic.
C2-shuffled-ground: f_vis, p0 and aerial ROI fixed; only the new branch's ground tokens come from another drive
(fixed permutation, seed 2026).
Errors: official definition (residual rotation theta used only here). Bootstrap: drive clusters, 2000, seed 0.
"""
from __future__ import annotations

import argparse, csv, json, os

import numpy as np
import torch

from calib_common import M_PER_NORM, U, V, metric_block, official_errors
from calib_train import Cache, evaluate, make_head


class ShuffledGround(Cache):
    def __init__(self, d, perm):
        super().__init__(d); self.perm = perm

    def __getitem__(self, j):
        f, a, _g, i = super().__getitem__(j)
        return f, a, torch.from_numpy(np.array(self.g[int(self.perm[i])])), i


def cross_drive_perm(drives, seed=2026):
    """For every target sample, a source index drawn uniformly from the OTHER drives (seeded). Not a permutation:
    a cross-drive permutation is impossible when one drive holds > 50 % of the split (test2: drive 0027 ~59 %).
    Returns None if the split contains a single drive."""
    ud = sorted(set(drives))
    if len(ud) < 2:
        return None
    rng = np.random.default_rng(seed); perm = np.empty(len(drives), np.int64)
    pools = {d: np.where(drives != d)[0] for d in ud}
    for i, d in enumerate(drives):
        perm[i] = pools[d][rng.integers(len(pools[d]))]
    assert (drives[perm] != drives).all()
    return perm


def drive_boot(x1, x0, drives, kind, n=2000, seed=0):
    """Paired drive-cluster bootstrap of metric(x1) - metric(x0); kind 'mae' (mean of values) or 'r5' (% <= 5 m)."""
    f = (lambda x: x) if kind == "mae" else (lambda x: (x <= 5).astype(float) * 100)
    d = f(x1) - f(x0); ug = sorted(set(drives))
    sums = np.array([d[drives == g].sum() for g in ug]); cnt = np.array([(drives == g).sum() for g in ug]); means = sums / cnt
    idx = np.random.default_rng(seed).integers(0, len(ug), (n, len(ug)))
    pooled = sums[idx].sum(1) / cnt[idx].sum(1); deq = means[idx].mean(1)
    return {"pooled": float(d.mean()), "pooled_ci": np.percentile(pooled, [2.5, 97.5]).tolist(),
            "drive_equal": float(means.mean()), "drive_equal_ci": np.percentile(deq, [2.5, 97.5]).tolist(),
            "per_drive": dict(zip(ug, means.tolist())), "n_drives": len(ug)}


def analyse(pred_m, delta, vrate, p0_m, gt_m, th, drives, base):
    tot, lat, lon = official_errors(pred_m, gt_m, th)
    ud = sorted(set(drives))
    per = {d: metric_block(tot[drives == d], lat[drives == d], lon[drives == d]) for d in ud}
    r = {"overall": metric_block(tot, lat, lon), "per_drive": per,
         "drive_equal_lon_mae": float(np.mean([per[d]["lon_mae"] for d in ud])),
         "drive_equal_lon_r5": float(np.mean([per[d]["lon_r5"] for d in ud])),
         "drive_equal_mean": float(np.mean([per[d]["mean"] for d in ud])),
         "delta": {"mean": float(delta.mean()), "mean_abs": float(np.abs(delta).mean()), "std": float(delta.std()),
                   "p05": float(np.percentile(delta, 5)), "p50": float(np.median(delta)), "p95": float(np.percentile(delta, 95)),
                   "frac_abs_gt_19": float((np.abs(delta) > 19).mean())},
         "roi_valid_rate_mean": float(vrate.mean()), "roi_fully_invalid": int((vrate == 0).sum())}
    if base is not None:
        _, lat0, lon0 = base
        r["lon_good_to_bad"] = float(((lon0 <= 5) & (lon > 5)).mean() * 100)
        r["lon_bad_to_good"] = float(((lon0 > 5) & (lon <= 5)).mean() * 100)
        strata = {}
        for lab, m in (("<=1", lat0 <= 1), ("(1,3]", (lat0 > 1) & (lat0 <= 3)), ("(3,5]", (lat0 > 3) & (lat0 <= 5)), (">5", lat0 > 5)):
            if m.sum():
                strata[lab] = {"n": int(m.sum()), "lon_mae": float(lon[m].mean()), "lon_mae_C0": float(lon0[m].mean()),
                               "lon_r5": float((lon[m] <= 5).mean() * 100), "lon_r5_C0": float((lon0[m] <= 5).mean() * 100),
                               "lat_mae": float(lat[m].mean()), "lat_mae_C0": float(lat0[m].mean())}
        r["strata_by_C0_lateral"] = strata
    return r, (tot, lat, lon)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--runs", required=True, help="dir containing C1/ and C2/")
    ap.add_argument("--out", required=True); ap.add_argument("--epoch", type=int, default=15)
    ap.add_argument("--splits", nargs="+", default=["test2", "test1", "source_val"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cm = json.load(open(os.path.join(a.cache, "cache_meta.json")))
    heads = {}
    for k in ("C1", "C2"):
        ck = torch.load(os.path.join(a.runs, k, f"head_ep{a.epoch:02d}.pth"), map_location="cpu", weights_only=False)
        h = make_head(k, cm["grid"]["channels"]).cuda(); h.load_state_dict(ck["head"]); h.eval(); heads[k] = (h, ck["geom"])
    split_info = json.load(open(os.path.join(a.runs, "C2", "source_split.json")))
    assert split_info == json.load(open(os.path.join(a.runs, "C1", "source_split.json"))), "C1/C2 source splits differ"
    allres = {"baseline": {k: cm[k] for k in ("ckpt", "ckpt_epoch", "ckpt_sha256", "irs")}, "splits": {}}
    for sp in a.splits:
        if sp == "source_val":
            m = np.load(os.path.join(a.cache, "train", "meta.npz"))
            idx = np.where(np.isin(m["drives"], split_info["source_val_drives"]))[0]
            ds = Cache(os.path.join(a.cache, "train"), idx); d_ = os.path.join(a.cache, "train")
        else:
            d_ = os.path.join(a.cache, sp); ds = Cache(d_); idx = np.arange(len(ds.meta["names"]))
        meta = ds.meta; names = meta["names"][idx]; drives = meta["drives"][idx]
        p0_m = (meta["p0"][idx] * M_PER_NORM).astype(np.float64); gt_m = meta["gt"][idx] * M_PER_NORM; th = meta["theta"][idx]
        out = os.path.join(a.out, sp); os.makedirs(out, exist_ok=True)
        P = {"C0": (p0_m, np.zeros(len(idx)), np.ones(len(idx)))}
        do = np.clip((gt_m - p0_m) @ np.array(U), -20, 20)
        P["O1"] = (p0_m + do[:, None] * np.array(U), do, np.ones(len(idx)))
        for k, (h, geom) in heads.items():
            p, d, v = evaluate(h, ds, geom)
            P[k] = (p.astype(np.float64), d, v)
            P[f"{k}_half"] = (p0_m + 0.5 * d[:, None] * np.array(U), 0.5 * d, v)
        if sp == "test2":   # check 4: predictions do not depend on labels held by the dataset object
            sub = Cache(d_, idx[:256]); p1, _, _ = evaluate(heads["C2"][0], sub, heads["C2"][1])
            for key in ("gt", "theta"):
                sub.meta[key] = np.random.default_rng(1).permutation(sub.meta[key])
            p2, _, _ = evaluate(heads["C2"][0], sub, heads["C2"][1])
            allres["check4_label_shuffle_max_pred_change"] = float(np.abs(p1 - p2).max())
            assert allres["check4_label_shuffle_max_pred_change"] == 0.0
        perm = cross_drive_perm(drives) if sp != "source_val" else None
        if sp != "source_val" and perm is None:
            allres.setdefault("notes", []).append(f"{sp}: single drive -> C2 shuffled-ground diagnostic skipped")
        if perm is not None:
            sg = ShuffledGround(d_, perm); p, d, v = evaluate(heads["C2"][0], sg, heads["C2"][1])
            P["C2_shuffled_ground"] = (p.astype(np.float64), d, v)
            with open(os.path.join(out, "c2_ground_permutation.csv"), "w") as fh:
                fh.write("target_index,target_name,source_index,source_name  # source drawn from other drives, with replacement\n")
                fh.writelines(f"{i},{names[i]},{perm[i]},{names[perm[i]]}\n" for i in range(len(idx)))
        R, errs = {}, {}
        R["C0"], errs["C0"] = analyse(*P["C0"], p0_m, gt_m, th, drives, None)
        for k in P:
            if k != "C0":
                R[k], errs[k] = analyse(*P[k], p0_m, gt_m, th, drives, errs["C0"])
        boots = {}
        for k in P:
            if k == "C0":
                continue
            boots[k] = {"lon_mae": drive_boot(errs[k][2], errs["C0"][2], drives, "mae"),
                        "lon_r5": drive_boot(errs[k][2], errs["C0"][2], drives, "r5"),
                        "lat_r5": drive_boot(errs[k][1], errs["C0"][1], drives, "r5"),
                        "mean2d": drive_boot(errs[k][0], errs["C0"][0], drives, "mae")}
        allres["splits"][sp] = {"n": int(len(idx)), "n_drives": int(len(set(drives))), "results": R, "boot_vs_C0": boots}
        for k, (p, d, v) in P.items():
            tot, lat, lon = errs[k]; t0, la0, lo0 = errs["C0"]
            with open(os.path.join(out, f"per_sample_{k}.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["sample_id", "name", "drive", "p0_x_m", "p0_y_m", "c_x_m", "c_y_m", "u_x", "u_y", "delta_m",
                            "pfinal_x_m", "pfinal_y_m", "gt_x_m", "gt_y_m", "theta_norm", "res_u_before_m", "res_v_before_m",
                            "res_u_after_m", "res_v_after_m", "lon_err_before", "lon_err_after", "lat_err_before",
                            "lat_err_after", "err2d_before", "err2d_after", "roi_valid_rate"])
                for i in range(len(idx)):
                    rb = gt_m[i] - p0_m[i]; ra = gt_m[i] - p[i]
                    w.writerow([int(idx[i]), names[i], drives[i], *[f"{x:.4f}" for x in (p0_m[i, 0], p0_m[i, 1], p0_m[i, 0], p0_m[i, 1])],
                                U[0], U[1], f"{d[i]:.4f}", *[f"{x:.4f}" for x in (p[i, 0], p[i, 1], gt_m[i, 0], gt_m[i, 1])],
                                f"{th[i]:.5f}", *[f"{x:.4f}" for x in (rb @ np.array(U), rb @ np.array(V), ra @ np.array(U), ra @ np.array(V),
                                                                      lo0[i], lon[i], la0[i], lat[i], t0[i], tot[i])], f"{v[i]:.4f}"])
        print(sp, {k: round(R[k]["overall"]["lon_mae"], 3) for k in R})
    # pre-registered advancement criteria (C2 vs C0 in the same evaluation)
    adv = {}
    if "test2" in allres["splits"] and "test1" in allres["splits"]:
        for k in ("C2", "C2_half", "C1", "C1_half"):
            r2, r20 = allres["splits"]["test2"]["results"][k], allres["splits"]["test2"]["results"]["C0"]
            r1, r10 = allres["splits"]["test1"]["results"][k], allres["splits"]["test1"]["results"]["C0"]
            b = allres["splits"]["test2"]["boot_vs_C0"][k]
            per = b["lon_mae"]["per_drive"]; tot_gain = sum(-v * allres["splits"]["test2"]["results"]["C0"]["per_drive"][dd]["n"] for dd, v in per.items())
            biggest = max(per, key=lambda dd: allres["splits"]["test2"]["results"]["C0"]["per_drive"][dd]["n"])
            big_gain = -per[biggest] * allres["splits"]["test2"]["results"]["C0"]["per_drive"][biggest]["n"]
            crit = {
                "test2_lon_r5_plus3_or_mae_minus5pct": (r2["overall"]["lon_r5"] - r20["overall"]["lon_r5"] >= 3) or
                (r2["overall"]["lon_mae"] <= 0.95 * r20["overall"]["lon_mae"]),
                "test2_lat_r5_drop_le_0.5": r20["overall"]["lat_r5"] - r2["overall"]["lat_r5"] <= 0.5,
                "test2_mean2d_not_worse": r2["overall"]["mean"] <= r20["overall"]["mean"],
                "test1_mean2d_increase_le_0.10": r1["overall"]["mean"] - r10["overall"]["mean"] <= 0.10,
                "drive_equal_same_direction": (r2["drive_equal_lon_mae"] < r20["drive_equal_lon_mae"]) == (r2["overall"]["lon_mae"] < r20["overall"]["lon_mae"])
                and (r2["drive_equal_lon_r5"] > r20["drive_equal_lon_r5"]) == (r2["overall"]["lon_r5"] > r20["overall"]["lon_r5"]),
                "gain_not_only_from_largest_drive": bool(tot_gain > 0 and big_gain < tot_gain),
                "largest_drive": biggest}
            crit["all_met"] = all(v for kk, v in crit.items() if kk != "largest_drive")
            adv[k] = crit
    allres["advancement"] = adv
    json.dump(allres, open(os.path.join(a.out, "results.json"), "w"), indent=2, default=float)
    write_report(allres, a.out)


def write_report(R, out):
    cfgs = ["C0", "O1", "C1", "C2", "C1_half", "C2_half", "C2_shuffled_ground"]
    L = ["# GeoFlow longitudinal calibration — round 1\n",
         f"Baseline C0: `{R['baseline']['ckpt']}` (epoch {R['baseline']['ckpt_epoch']}, sha256 {R['baseline']['ckpt_sha256'][:16]}…), "
         f"IRS {R['baseline']['irs']}; all GeoFlow parameters frozen. Main results = full delta at epoch 15; 0.5*delta is a fixed, "
         "untrained magnitude diagnostic. **Test2 = cross-area development evaluation** (already used for selection in the G round). "
         "Source-val = held-out source drives, unseen by the heads only (GeoFlow trained on them). Training centres = frozen predictions "
         "+ synthetic perturbations; this is not a substitute for out-of-fold / cross-domain residuals. Bootstrap intervals: drive "
         "clusters, 2000 resamples; few drives -> wide and approximate.\n",
         f"Check 4 (label shuffle changes predictions by): {R.get('check4_label_shuffle_max_pred_change')}\n"]
    for sp, S in R["splits"].items():
        res, bt = S["results"], S["boot_vs_C0"]
        L.append(f"\n## {sp} ({S['n']} pairs, {S['n_drives']} drives)\n")
        L.append("| config | lon R@1 | lon R@3 | lon R@5 | lon MAE | lon med | lon P90 | lat R@1 | lat R@5 | lat MAE | 2D mean | 2D med | 2D R@1 | 2D R@5 | 2D P90 | DE lon MAE | DE lon R@5 |")
        L.append("|---" * 17 + "|")
        for k in cfgs:
            if k not in res:
                continue
            o = res[k]["overall"]
            L.append(f"| {k} | {o['lon_r1']:.1f} | {o['lon_r3']:.1f} | {o['lon_r5']:.1f} | {o['lon_mae']:.3f} | {o['lon_median']:.3f} | "
                     f"{o['lon_p90']:.2f} | {o['lat_r1']:.1f} | {o['lat_r5']:.2f} | {o['lat_mae']:.3f} | {o['mean']:.3f} | {o['median']:.3f} | "
                     f"{o['r1']:.1f} | {o['r5']:.1f} | {o['p90']:.2f} | {res[k]['drive_equal_lon_mae']:.3f} | {res[k]['drive_equal_lon_r5']:.1f} |")
        L.append("\n| vs C0 | Δ lon MAE pooled [CI] | Δ lon MAE drive-eq [CI] | Δ lon R@5 pooled [CI] | Δ lon R@5 drive-eq [CI] | Δ lat R@5 [CI] | Δ 2D mean [CI] | lon ≤5→>5 % | lon >5→≤5 % | mean |δ| | |δ|>19 % | ROI valid | fully invalid |")
        L.append("|---" * 13 + "|")
        f = lambda b, k: f"{b[k]:+.3f} [{b[k + '_ci'][0]:+.3f}, {b[k + '_ci'][1]:+.3f}]"
        for k in cfgs[1:]:
            if k not in bt:
                continue
            b = bt[k]; r = res[k]
            L.append(f"| {k} | {f(b['lon_mae'], 'pooled')} | {f(b['lon_mae'], 'drive_equal')} | {f(b['lon_r5'], 'pooled')} | "
                     f"{f(b['lon_r5'], 'drive_equal')} | {f(b['lat_r5'], 'pooled')} | {f(b['mean2d'], 'pooled')} | {r['lon_good_to_bad']:.2f} | "
                     f"{r['lon_bad_to_good']:.2f} | {r['delta']['mean_abs']:.2f} | {100 * r['delta']['frac_abs_gt_19']:.2f} | "
                     f"{r['roi_valid_rate_mean']:.3f} | {r['roi_fully_invalid']} |")
        L.append("\nStrata by C0 lateral error (lon MAE C0 → config; lon R@5 C0 → config):\n")
        L.append("| config | " + " | ".join(f"lat {s}" for s in ("<=1", "(1,3]", "(3,5]", ">5")) + " |")
        L.append("|---" * 5 + "|")
        for k in ("O1", "C1", "C2"):
            st = res[k].get("strata_by_C0_lateral", {})
            L.append(f"| {k} | " + " | ".join(
                (f"n {st[s]['n']}: {st[s]['lon_mae_C0']:.2f}→{st[s]['lon_mae']:.2f}; {st[s]['lon_r5_C0']:.1f}→{st[s]['lon_r5']:.1f}" if s in st else "—")
                for s in ("<=1", "(1,3]", "(3,5]", ">5")) + " |")
        L.append("\nPer drive (lon MAE / lon R@5):\n")
        L.append("| drive | n | " + " | ".join(k for k in cfgs if k in res) + " |")
        L.append("|---|---|" + "---|" * len([k for k in cfgs if k in res]))
        for d in sorted(res["C0"]["per_drive"]):
            L.append(f"| {d} | {res['C0']['per_drive'][d]['n']} | " + " | ".join(
                f"{res[k]['per_drive'][d]['lon_mae']:.2f} / {res[k]['per_drive'][d]['lon_r5']:.1f}" for k in cfgs if k in res) + " |")
    if R.get("advancement"):
        L.append("\n## Pre-registered advancement criteria (vs C0, same evaluation)\n")
        for k, c in R["advancement"].items():
            tag = " (half magnitude: a signal only after shrinking delta, not the pre-set main result)" if k.endswith("half") else ""
            L.append(f"- **{k}**{tag}: all met = **{c['all_met']}**; " + ", ".join(f"{kk}={v}" for kk, v in c.items() if kk != "all_met"))
    open(os.path.join(out, "REPORT_CALIB.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
