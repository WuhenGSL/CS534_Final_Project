#!/usr/bin/env python3
"""Does GeoFlow's iteration (IRS) really help?  Evaluation of a trained KITTI checkpoint on test1/test2.

The visual feature f_vis does not depend on the hypothesis q, so it is computed once per pair
(model.extract_features) and every IRS round only re-runs the coordinate MLP + heads (model.decode).
The script checks numerically that decode(extract_features(.)) == forward(.) on the first batch.

Measured (all with the official error definition of kitti/engine.evaluate_localization):
  1. IRS grid: step size alpha in {0.5 (official code), 1.0 (paper Eq. 12)} x starts N in {1,2,5,10,20}
     x rounds R = 0..10, for several random-start seeds. Starts are nested (N=5 uses the first 5 of the
     20 starts) and shared across alpha/R (common random numbers), so differences are paired.
     "N1each" = every start used alone, errors averaged over the 20 starts (low-variance N=1).
  2. Centre start (q0 = 0) with both alphas.
  3. Constant-target model: if the one-step implied target g_hat(q) = q + exp(mu_r) * mu_dir did not depend
     on q, half steps would follow q_R = c + 0.5^R (q0 - c), c = g_hat(q0). We compute this synthetic
     trajectory and compare it with the real alpha = 0.5 trajectory: if they match, the "iteration gain"
     of the official code is just the convergence of half steps, not refinement.
  4. Field diagnostics on a 21x21 grid of starts covering the valid square: spread of g_hat(q) over q,
     single-step error vs start distance, predicted step length / true distance, direction accuracy.
  5. Paired contrasts (per-sample errors averaged over seeds) with drive-level and sample-level
     bootstrap 95% CIs.
Outputs: results.json, summary.md, per_sample.csv in --out-dir.
"""
from __future__ import annotations

import argparse, csv, json, os, time

import numpy as np
import torch
import torch.nn.functional as F

from kitti.data import load_test1_data, load_test2_data
from variants import build_model

# Paper, KITTI cross-area (= test2), known orientation +-10 deg, EfficientNet-B0; mean / median (m).
PAPER_TEST2 = {
    "default N10 R5": (8.42, 5.60),
    "N1 R1": (12.47, 11.79),
    "R ablation (N10)": {1: (10.69, 9.95), 3: (8.47, 5.88), 5: (8.42, 5.60), 10: (8.41, 5.59)},
    "N ablation (R5)": {1: (8.58, 5.75), 5: (8.49, None), 10: (8.42, None), 20: (8.41, None)},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--test-set", choices=["test1", "test2"], required=True)
    p.add_argument("--test-file", required=True)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--nlist", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    p.add_argument("--rmax", type=int, default=10)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--grid", type=int, default=21)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N pairs only")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--model", default="official", choices=["official", "aerial_only"])
    return p.parse_args()


class Geo:
    """Official error definition (engine.evaluate_localization), vectorised."""

    def __init__(self, ds, device):
        self.lon = ds.shift_range_pixels_lon
        self.lat = ds.shift_range_pixels_lat
        self.mpp = ds.meter_per_pixel
        self.rot = np.deg2rad(ds.rotation_range)
        self.device = device

    def errors(self, pred, gt, theta):
        """pred, gt: (S,2) normalised; theta: (S,) in [-1,1]. Returns (total, lateral, longitudinal) in m."""
        ex = (pred[:, 0] - gt[:, 0]) * self.lon
        ey = (pred[:, 1] - gt[:, 1]) * self.lat
        yaw = theta * self.rot
        c, s = torch.cos(-yaw), torch.sin(-yaw)
        lon_e = (ex * c - ey * s).abs() * self.mpp
        lat_e = (ex * s + ey * c).abs() * self.mpp
        tot = torch.sqrt(ex ** 2 + ey ** 2) * self.mpp
        return tot, lat_e, lon_e


def summarize(tot, lat, lon):
    tot, lat, lon = (np.asarray(x) for x in (tot, lat, lon))
    return {"mean": float(tot.mean()), "median": float(np.median(tot)),
            "r1": float((tot <= 1).mean() * 100), "r5": float((tot <= 5).mean() * 100),
            "lat_mean": float(lat.mean()), "lon_mean": float(lon.mean()),
            "lat_r1": float((lat <= 1).mean() * 100), "lat_r5": float((lat <= 5).mean() * 100),
            "lon_r1": float((lon <= 1).mean() * 100), "lon_r5": float((lon <= 5).mean() * 100)}


@torch.inference_mode()
def extract(model, loader, device):
    feats, gts, thetas, names, check = [], [], [], [], None
    t0 = time.time()
    for bi, (sat, _k, grd, xs, ys, theta, fn) in enumerate(loader):
        sat, grd = sat.to(device), grd.to(device)
        f, _ = model.extract_features(sat, grd)
        if bi == 0:   # decode(extract_features) must equal the full forward pass
            q = torch.rand(sat.shape[0], 2, device=device) * 2 - 1
            full = model(sat, grd, coord=q)
            dec = model.decode(f, None, q)
            check = max(float((a - b).abs().max()) for a, b in zip(full, dec))
        feats.append(f.float()); gts.append(torch.cat((xs, ys), 1).to(device)); thetas.append(theta.squeeze(-1).to(device))
        names += list(fn)
    return torch.cat(feats), torch.cat(gts), torch.cat(thetas), names, check, time.time() - t0


@torch.inference_mode()
def implied_target(model, f, q, alpha=1.0, chunk=262144):
    """f: (S,128); q: (S,K,2) -> q + alpha * exp(mu_r) * mu_dir, plus step length exp(mu_r): (S,K,2), (S,K)."""
    S, K, _ = q.shape
    fr = f.repeat_interleave(K, 0); qf = q.reshape(S * K, 2)
    out, step_len = torch.empty_like(qf), torch.empty(S * K, device=q.device)
    for i in range(0, S * K, chunk):
        mu_r, _, mu_vec, _ = model.decode(fr[i:i + chunk], None, qf[i:i + chunk])
        d = torch.exp(mu_r)
        out[i:i + chunk] = qf[i:i + chunk] + alpha * d * F.normalize(mu_vec, p=2, dim=1)
        step_len[i:i + chunk] = d.squeeze(-1)
    return out.view(S, K, 2), step_len.view(S, K)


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


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda"
    loader_fn = load_test1_data if a.test_set == "test1" else load_test2_data
    loader = loader_fn(batch_size=a.batch_size, root=a.root_dir, file_path=a.test_file, num_workers=a.num_workers)
    if a.limit:
        loader.dataset.file_name = loader.dataset.file_name[: a.limit]
    geo = Geo(loader.dataset, device)

    model = build_model(a.model, pretrained=False).to(device)
    # our own checkpoints (trusted); weights_only=False because older last.pth files also hold numpy RNG state
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
    assert not missing and not unexpected, f"checkpoint mismatch: missing {missing}, unexpected {unexpected}"
    model.eval()
    f, gt, theta, names, check, t_feat = extract(model, loader, device)
    S = f.shape[0]
    drives = [n[11:37] for n in names]
    print(f"{S} pairs, features in {t_feat:.0f}s, decode-vs-forward max abs diff {check:.2e}")
    assert check < 1e-3, "decode() does not reproduce forward(); cached-feature evaluation invalid"

    K, R, nlist = max(a.nlist), a.rmax, sorted(set(a.nlist))
    per_seed = {}     # key -> list over seeds of per-sample total error (np)
    summ_seed = {}    # key -> list over seeds of summary dict

    def record(key, pred_SK2, seed_tag):
        """pred: (S,K',2) hypotheses; records mean-of-first-N for each N <= K'."""
        for n in nlist:
            if n > pred_SK2.shape[1]:
                continue
            tot, lat, lon = geo.errors(pred_SK2[:, :n].mean(1), gt, theta)
            k = f"{key}|N{n}"
            per_seed.setdefault(k, []).append(tot.cpu().numpy())
            summ_seed.setdefault(k, []).append(summarize(*(x.cpu().numpy() for x in (tot, lat, lon))))

    def record_each(key, pred_SK2):
        """each start alone; metrics averaged over starts."""
        tots, sums = [], []
        for j in range(pred_SK2.shape[1]):
            tot, lat, lon = geo.errors(pred_SK2[:, j], gt, theta)
            tots.append(tot.cpu().numpy()); sums.append(summarize(*(x.cpu().numpy() for x in (tot, lat, lon))))
        k = f"{key}|N1each"
        per_seed.setdefault(k, []).append(np.mean(tots, 0))
        summ_seed.setdefault(k, []).append({m: float(np.mean([s[m] for s in sums])) for m in sums[0]})

    t0 = time.time()
    with torch.inference_mode():
        for seed in a.seeds:
            g = torch.Generator().manual_seed(1000 + seed)
            q0 = (torch.rand(S, K, 2, generator=g) * 2 - 1).to(device)
            c_full, _ = implied_target(model, f, q0, 1.0)                     # implied target at the start
            for alpha in a.alphas:
                q = q0.clone()
                for r in range(R + 1):
                    if r > 0:
                        q, _ = implied_target(model, f, q, alpha)
                    record(f"a{alpha}|R{r}", q, seed); record_each(f"a{alpha}|R{r}", q)
                    if alpha != 1.0:                                           # constant-target model
                        qc = c_full + (1 - alpha) ** r * (q0 - c_full)
                        record(f"a{alpha}const|R{r}", qc, seed)
        # centre start (deterministic)
        for alpha in a.alphas:
            q = torch.zeros(S, 1, 2, device=device)
            for r in range(R + 1):
                if r > 0:
                    q, _ = implied_target(model, f, q, alpha)
                tot, lat, lon = geo.errors(q[:, 0], gt, theta)
                k = f"a{alpha}|R{r}|centre"
                per_seed[k] = [tot.cpu().numpy()]
                summ_seed[k] = [summarize(*(x.cpu().numpy() for x in (tot, lat, lon)))]
    t_irs = time.time() - t0

    summaries = {}
    for k, lst in summ_seed.items():
        summaries[k] = {m: float(np.mean([s[m] for s in lst])) for m in lst[0]}
        summaries[k]["mean_seed_std"] = float(np.std([s["mean"] for s in lst]))
    persample = {k: np.mean(v, 0) for k, v in per_seed.items()}

    # ---- field diagnostics on a grid of starts (alpha = 1 implied target) ----
    lin = torch.linspace(-1, 1, a.grid, device=device)
    grid = torch.stack(torch.meshgrid(lin, lin, indexing="xy"), -1).reshape(-1, 2)    # (G,2)
    G = grid.shape[0]
    spread, mean_tgt_err, e_all, d_all, len_ratio, cos_ok = [], [], [], [], [], []
    with torch.inference_mode():
        for i in range(0, S, 512):
            fs, gs = f[i:i + 512], gt[i:i + 512]
            q = grid.unsqueeze(0).expand(fs.shape[0], G, 2).contiguous()
            ghat, L = implied_target(model, fs, q, 1.0)
            m = ghat.mean(1, keepdim=True)
            spread.append(((ghat - m).norm(dim=-1).mean(1) * 20).cpu())
            mean_tgt_err.append(((m[:, 0] - gs).norm(dim=-1) * 20).cpu())
            true_vec = gs.unsqueeze(1) - q
            dist = true_vec.norm(dim=-1)
            e_all.append(((ghat - gs.unsqueeze(1)).norm(dim=-1) * 20).flatten().cpu())
            d_all.append((dist * 20).flatten().cpu())
            len_ratio.append((L / dist.clamp_min(1e-6)).flatten().cpu())
            cos_ok.append((F.cosine_similarity(ghat - q, true_vec, dim=-1) > np.cos(np.deg2rad(30))).flatten().cpu())
    spread, mean_tgt_err = torch.cat(spread).numpy(), torch.cat(mean_tgt_err).numpy()
    e_all, d_all = torch.cat(e_all).numpy(), torch.cat(d_all).numpy()
    len_ratio, cos_ok = torch.cat(len_ratio).numpy(), torch.cat(cos_ok).numpy()
    bins = [0, 2, 5, 10, 20, 30, 60]
    field = {"grid": a.grid, "spread_of_implied_target_m": {"median": float(np.median(spread)), "mean": float(spread.mean()),
                                                             "p90": float(np.percentile(spread, 90))},
             "error_of_grid_mean_target_m": {"mean": float(mean_tgt_err.mean()), "median": float(np.median(mean_tgt_err))},
             "by_start_distance": []}
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (d_all >= lo) & (d_all < hi)
        if sel.sum() == 0:
            continue
        field["by_start_distance"].append({
            "bin_m": f"{lo}-{hi}", "n": int(sel.sum()),
            "single_step_err_mean": float(e_all[sel].mean()), "single_step_err_median": float(np.median(e_all[sel])),
            "contraction_median": float(np.median(e_all[sel] / np.maximum(d_all[sel], 1e-6))),
            "step_len_over_true_dist_median": float(np.median(len_ratio[sel])),
            "dir_within_30deg_pct": float(cos_ok[sel].mean() * 100)})

    # ---- paired contrasts (negative mean_diff = first config better) ----
    rng = np.random.default_rng(0)
    contrasts = {}

    def contrast(name, k1, k2):
        if k1 in persample and k2 in persample:
            contrasts[name] = {"first": k1, "second": k2, **boot_ci(persample[k1] - persample[k2], drives, a.n_boot, rng)}

    contrast("official code: R1 vs R5 (a0.5, N10)", "a0.5|R1|N10", "a0.5|R5|N10")
    contrast("paper step: R1 vs R5 (a1, N10)", "a1.0|R1|N10", "a1.0|R5|N10")
    contrast("full single step vs official default (a1 R1 N10 vs a0.5 R5 N10)", "a1.0|R1|N10", "a0.5|R5|N10")
    contrast("single hypothesis full step vs official default (a1 R1 N1each vs a0.5 R5 N10)", "a1.0|R1|N1each", "a0.5|R5|N10")
    contrast("N1 vs N10 (a1, R1)", "a1.0|R1|N1each", "a1.0|R1|N10")
    contrast("N1 vs N10 (a1, R5)", "a1.0|R5|N1each", "a1.0|R5|N10")
    contrast("real a0.5 trajectory vs constant-target model (R5, N10)", "a0.5|R5|N10", "a0.5const|R5|N10")
    contrast("real a0.5 trajectory vs constant-target model (R1, N10)", "a0.5|R1|N10", "a0.5const|R1|N10")
    contrast("centre start a1 R1 vs random N10 a1 R1", "a1.0|R1|centre", "a1.0|R1|N10")

    gt_m = (gt.norm(dim=1) * 20).cpu().numpy()
    centre = summarize(*(x.cpu().numpy() for x in geo.errors(torch.zeros_like(gt), gt, theta)))
    res = {"ckpt": os.path.abspath(a.ckpt), "ckpt_epoch": ck.get("epoch") if isinstance(ck, dict) else None,
           "test_set": a.test_set, "n_pairs": S, "seeds": a.seeds, "decode_vs_forward_maxdiff": check,
           "time_features_s": t_feat, "time_irs_s": t_irs, "centre_guess": centre,
           "summaries": summaries, "contrasts": contrasts, "field": field,
           "paper_test2": PAPER_TEST2 if a.test_set == "test2" else None}
    json.dump(res, open(os.path.join(a.out_dir, "results.json"), "w"), indent=2)

    main_keys = ["a0.5|R5|N10", "a1.0|R5|N10", "a0.5|R1|N10", "a1.0|R1|N10", "a1.0|R1|N1each", "a0.5|R1|N1each"]
    with open(os.path.join(a.out_dir, "per_sample.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["name", "drive", "gt_offset_m"] + main_keys)
        for i in range(S):
            w.writerow([names[i], drives[i], f"{gt_m[i]:.3f}"] + [f"{persample[k][i]:.3f}" for k in main_keys])
    write_md(a, res)
    print(open(os.path.join(a.out_dir, "summary.md")).read())


def write_md(a, res):
    s = res["summaries"]; L = []
    fmt = lambda k: (f"{s[k]['mean']:.2f} | {s[k]['median']:.2f} | {s[k]['r1']:.1f} | {s[k]['r5']:.1f} | "
                     f"{s[k]['lat_r1']:.1f} | {s[k]['lon_r1']:.1f} | {s[k]['mean_seed_std']:.3f}") if k in s else "n/a"
    P = res["paper_test2"]
    L.append(f"# GeoFlow KITTI {res['test_set']} — IRS analysis\n")
    L.append(f"ckpt `{res['ckpt']}` (epoch {res['ckpt_epoch']}), {res['n_pairs']} pairs, start seeds {res['seeds']}; "
             f"decode-vs-forward max diff {res['decode_vs_forward_maxdiff']:.1e}. Centre guess: mean "
             f"{res['centre_guess']['mean']:.2f} m, median {res['centre_guess']['median']:.2f} m.\n")
    L.append("alpha 0.5 = official code step, alpha 1.0 = paper Eq. 12. N1each = each start alone, averaged.\n")
    L.append("## Main configurations\n")
    L.append("| config | mean | median | R@1m | R@5m | lat R@1m | lon R@1m | seed std of mean |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, lab in [("a0.5|R5|N10", "official code default (a0.5, N10, R5)"), ("a1.0|R5|N10", "paper step (a1, N10, R5)"),
                   ("a0.5|R1|N1each", "N1 R1 a0.5"), ("a1.0|R1|N1each", "N1 R1 a1 (single full step)"),
                   ("a1.0|R1|N10", "N10 R1 a1"), ("a1.0|R1|centre", "centre start, 1 full step"),
                   ("a1.0|R10|N10", "a1 N10 R10"), ("a0.5|R10|N10", "a0.5 N10 R10")]:
        L.append(f"| {lab} | {fmt(k)} |")
    if P:
        L.append(f"\nPaper (test2): default {P['default N10 R5'][0]} / {P['default N10 R5'][1]} m; N1 R1 {P['N1 R1'][0]} / {P['N1 R1'][1]} m.\n")
    L.append("\n## Rounds R (N = 10): mean / median (m)\n")
    hdr = "| R | a0.5 | a0.5 constant-target model | a1.0 |" + (" paper |" if P else "")
    L.append(hdr); L.append("|---" * (hdr.count("|") - 1) + "|")
    for r in range(a.rmax + 1):
        row = [f"{r}"]
        for k in (f"a0.5|R{r}|N10", f"a0.5const|R{r}|N10", f"a1.0|R{r}|N10"):
            row.append(f"{s[k]['mean']:.2f} / {s[k]['median']:.2f}" if k in s else "")
        if P:
            pr = P["R ablation (N10)"].get(r); row.append(f"{pr[0]} / {pr[1]}" if pr else "")
        L.append("| " + " | ".join(row) + " |")
    L.append("\n## Starts N (R = 5 and R = 1): mean (m)\n")
    hdr = "| N | a0.5 R5 | a1 R5 | a0.5 R1 | a1 R1 |" + (" paper R5 |" if P else "")
    L.append(hdr); L.append("|---" * (hdr.count("|") - 1) + "|")
    for n in ["N1each"] + [f"N{n}" for n in sorted(set(a.nlist))]:
        row = [n] + [f"{s[k]['mean']:.2f}" if k in s else "" for k in
                     (f"a0.5|R5|{n}", f"a1.0|R5|{n}", f"a0.5|R1|{n}", f"a1.0|R1|{n}")]
        if P:
            nn = 1 if n == "N1each" else int(n[1:]); pr = P["N ablation (R5)"].get(nn)
            row.append(f"{pr[0]}" if pr and n != "N1" else "")
        L.append("| " + " | ".join(row) + " |")
    L.append("\n## Paired contrasts (mean error difference first - second, m; negative = first better)\n")
    L.append("| contrast | diff | 95% CI (samples) | 95% CI (drives) | drives where first better |")
    L.append("|---|---|---|---|---|")
    for name, c in res["contrasts"].items():
        L.append(f"| {name} | {c['mean_diff']:+.3f} | [{c['sample_ci'][0]:+.3f}, {c['sample_ci'][1]:+.3f}] | "
                 f"[{c['drive_ci'][0]:+.3f}, {c['drive_ci'][1]:+.3f}] | {c['drives_where_first_better']}/{c['n_drives']} |")
    fd = res["field"]
    L.append(f"\n## Field diagnostics ({fd['grid']}x{fd['grid']} grid of starts, full step)\n")
    sp = fd["spread_of_implied_target_m"]
    L.append(f"Spread of the implied target g_hat(q) over starts (mean distance to its centroid): median {sp['median']:.2f} m, "
             f"p90 {sp['p90']:.2f} m. Error of the centroid: mean {fd['error_of_grid_mean_target_m']['mean']:.2f} m.\n")
    L.append("| start distance (m) | n | single-step err mean | median | contraction median | step length / true dist | dir within 30 deg % |")
    L.append("|---|---|---|---|---|---|---|")
    for b in fd["by_start_distance"]:
        L.append(f"| {b['bin_m']} | {b['n']} | {b['single_step_err_mean']:.2f} | {b['single_step_err_median']:.2f} | "
                 f"{b['contraction_median']:.2f} | {b['step_len_over_true_dist_median']:.2f} | {b['dir_within_30deg_pct']:.1f} |")
    L.append("\nReading guide: iteration is genuinely useful only if (i) with the full step, R5 beats R1 with a CI excluding 0, "
             "and (ii) the a0.5 trajectory is better than the constant-target model (otherwise the official R-curve is just "
             "half steps converging). A small target spread vs. the error means g_hat(q) is ~constant in q: one full step "
             "already lands on the fixed point.")
    open(os.path.join(a.out_dir, "summary.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
