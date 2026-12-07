#!/usr/bin/env python3
"""Evaluate a G0/G1/G2 checkpoint on KITTI test1 / test2 with the original IRS (alpha 0.5, N 10, R 5).

Same procedure as the official kitti.eval (one IRS round = q + 0.5 * exp(mu_r) * mu_dir/|mu_dir|, final = mean
of the N hypotheses), with f_vis computed once per pair (checked against the full forward on the first batch).
Starts: torch.Generator seed 0, identical for every configuration; test pairs and their fixed perturbations come
from the official test files. Writes per_sample.csv (predictions + errors) and summary.json.
"""
from __future__ import annotations

import argparse, csv, json, os

import numpy as np
import torch

from eval_irs import Geo, implied_target
from g_model import build_g
from kitti.data import load_test1_data, load_test2_data


def stats(tot, lat, lon):
    return {"mean": float(tot.mean()), "median": float(np.median(tot)), "p90": float(np.percentile(tot, 90)),
            "r1": float((tot <= 1).mean() * 100), "r5": float((tot <= 5).mean() * 100),
            "lat_mean": float(lat.mean()), "lat_r1": float((lat <= 1).mean() * 100),
            "lon_mean": float(lon.mean()), "lon_r1": float((lon <= 1).mean() * 100), "n": int(len(tot))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--variant", choices=["G0", "G1", "G2"], required=True)
    p.add_argument("--test-set", choices=["test1", "test2"], required=True)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-starts", type=int, default=10)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda"
    fn = load_test1_data if a.test_set == "test1" else load_test2_data
    loader = fn(batch_size=a.batch_size, root=a.root_dir, file_path=os.path.join(a.root_dir, f"{a.test_set}_files.txt"),
                num_workers=a.num_workers)
    if a.limit:
        loader.dataset.file_name = loader.dataset.file_name[: a.limit]
    geo = Geo(loader.dataset, device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_g(a.variant, ck["model"] if "model" in ck else ck).to(device).eval()

    feats, gts, ths, names, check = [], [], [], [], None
    with torch.inference_mode():
        for bi, (sat, _k, grd, xs, ys, th, fnm) in enumerate(loader):
            sat, grd = sat.to(device), grd.to(device)
            f, _ = model.extract_features(sat, grd)
            if bi == 0:
                q = torch.rand(sat.shape[0], 2, generator=torch.Generator().manual_seed(123)).to(device) * 2 - 1
                check = max(float((x - y).abs().max()) for x, y in zip(model(sat, grd, coord=q), model.decode(f, None, q)))
            feats.append(f.float()); gts.append(torch.cat((xs, ys), 1).to(device)); ths.append(th.squeeze(-1).to(device))
            names += list(fnm)
        assert check < 1e-4, check
        f, gt, th = torch.cat(feats), torch.cat(gts), torch.cat(ths)
        S = f.shape[0]
        q = (torch.rand(S, a.n_starts, 2, generator=torch.Generator().manual_seed(a.seed)) * 2 - 1).to(device)
        for _ in range(a.rounds):
            q, _ = implied_target(model, f, q, a.alpha)
        pred = q.mean(1)
        tot, lat, lon = (x.cpu().numpy() for x in geo.errors(pred, gt, th))
    drives = np.array([n[11:37] for n in names])
    per_drive = {d: stats(tot[drives == d], lat[drives == d], lon[drives == d]) for d in sorted(set(drives))}
    out = {"ckpt": os.path.abspath(a.ckpt), "variant": a.variant, "stage_epoch": ck.get("epoch"), "test_set": a.test_set,
           "role": "development (used for selection)" if a.test_set == "test2" else "same-area test",
           "irs": {"alpha": a.alpha, "N": a.n_starts, "R": a.rounds, "seed": a.seed}, "decode_vs_forward": check,
           "overall": stats(tot, lat, lon), "per_drive": per_drive,
           "drive_equal_mean": float(np.mean([v["mean"] for v in per_drive.values()]))}
    json.dump(out, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=2)
    pc, gc = pred.cpu().numpy(), gt.cpu().numpy()
    with open(os.path.join(a.out_dir, "per_sample.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "drive", "gt_x", "gt_y", "pred_x", "pred_y", "err_m", "lat_m", "lon_m"])
        for i in range(S):
            w.writerow([names[i], drives[i], f"{gc[i,0]:.5f}", f"{gc[i,1]:.5f}", f"{pc[i,0]:.5f}", f"{pc[i,1]:.5f}",
                        f"{tot[i]:.4f}", f"{lat[i]:.4f}", f"{lon[i]:.4f}"])
    o = out["overall"]
    print(f"{a.variant} {a.test_set}: mean {o['mean']:.3f} median {o['median']:.3f} p90 {o['p90']:.3f} "
          f"drive-equal {out['drive_equal_mean']:.3f} (n {S})")


if __name__ == "__main__":
    main()
