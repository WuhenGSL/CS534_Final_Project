#!/usr/bin/env python3
"""Inference probe (no training): how much does a trained GeoFlow use the ground image?

Encodes every test pair three times with the same aerial image, heading prior and GT:
  own   : its own ground image (= normal evaluation)
  swap  : the ground image of a random pair from a DIFFERENT drive (seeded)
  grey  : an all-zero normalised ground image (= ImageNet mean colour)
and evaluates the official-code IRS (alpha 0.5, N10, R5) and one full step (alpha 1, R1, N10) with the
same random starts (3 seeds). Reports mean/median, lateral/longitudinal errors, the share of the
improvement over the centre guess that is kept, and paired drive-bootstrap CIs (swap - own).
Mirrors the colleague's ZOD probe ("result 1"). Outputs probe.json / probe.md in --out-dir.
"""
from __future__ import annotations

import argparse, json, os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from eval_irs import Geo, boot_ci, implied_target, summarize
from kitti.data import load_test1_data, load_test2_data
from variants import build_model


class Swapped(Dataset):
    def __init__(self, base, perm):
        self.base, self.perm = base, perm

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        out = list(self.base[i])
        if self.perm is not None:
            out[2] = self.base[int(self.perm[i])][2]
        return tuple(out)


@torch.inference_mode()
def features(model, loader, device, grey=False):
    fs, gts, ths, names = [], [], [], []
    for sat, _k, grd, xs, ys, th, fn in loader:
        grd = torch.zeros_like(grd) if grey else grd
        f, _ = model.extract_features(sat.to(device), grd.to(device))
        fs.append(f.float()); gts.append(torch.cat((xs, ys), 1).to(device)); ths.append(th.squeeze(-1).to(device))
        names += list(fn)
    return torch.cat(fs), torch.cat(gts), torch.cat(ths), names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model", default="official", choices=["official", "aerial_only"])
    p.add_argument("--test-set", choices=["test1", "test2"], required=True)
    p.add_argument("--test-file", required=True)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda"
    base_loader = (load_test1_data if a.test_set == "test1" else load_test2_data)(
        batch_size=a.batch_size, root=a.root_dir, file_path=a.test_file, num_workers=a.num_workers)
    ds = base_loader.dataset
    if a.limit:
        ds.file_name = ds.file_name[: a.limit]
    names = [l.split(" ")[0] for l in ds.file_name]
    drives = np.array([n[11:37] for n in names])
    rng = np.random.default_rng(0)
    perm = np.array([rng.choice(np.where(drives != d)[0]) for d in drives])
    geo = Geo(ds, device)

    model = build_model(a.model, pretrained=False).to(device)
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    miss, unexp = model.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
    assert not miss and not unexp, (miss, unexp)
    model.eval()

    mk = lambda d: DataLoader(d, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, pin_memory=True)
    feats = {}
    f, gt, th, _ = features(model, mk(Swapped(ds, None)), device); feats["own"] = f
    feats["swap"] = features(model, mk(Swapped(ds, perm)), device)[0]
    feats["grey"] = features(model, mk(Swapped(ds, None)), device, grey=True)[0]
    S = f.shape[0]

    configs = {"default a0.5 N10 R5": (0.5, 10, 5), "one full step a1 N10 R1": (1.0, 10, 1)}
    res, per = {}, {}
    with torch.inference_mode():
        for mode, fm in feats.items():
            for cname, (alpha, N, R) in configs.items():
                sums, tots = [], []
                for seed in a.seeds:
                    g = torch.Generator().manual_seed(1000 + seed)
                    q = (torch.rand(S, N, 2, generator=g) * 2 - 1).to(device)
                    for _ in range(R):
                        q, _ = implied_target(model, fm, q, alpha)
                    tot, lat, lon = geo.errors(q.mean(1), gt, th)
                    tots.append(tot.cpu().numpy()); sums.append(summarize(*(x.cpu().numpy() for x in (tot, lat, lon))))
                res[f"{mode}|{cname}"] = {m: float(np.mean([s[m] for s in sums])) for m in sums[0]}
                per[f"{mode}|{cname}"] = np.mean(tots, 0)
    centre = summarize(*(x.cpu().numpy() for x in geo.errors(torch.zeros_like(gt), gt, th)))
    contrasts = {}
    for cname in configs:
        for mode in ("swap", "grey"):
            contrasts[f"{mode} - own | {cname}"] = boot_ci(per[f"{mode}|{cname}"] - per[f"own|{cname}"], list(drives), 2000, rng)
    out = {"ckpt": os.path.abspath(a.ckpt), "model": a.model, "test_set": a.test_set, "n_pairs": S,
           "centre_guess": centre, "results": res, "contrasts": contrasts,
           "feature_change_swap_vs_own": float((feats["swap"] - feats["own"]).norm(dim=1).mean() / feats["own"].norm(dim=1).mean())}
    json.dump(out, open(os.path.join(a.out_dir, "probe.json"), "w"), indent=2)

    L = [f"# Ground-image probe — {a.test_set}, {a.model}, `{os.path.basename(a.ckpt)}` ({S} pairs)\n",
         "| ground image | config | mean | median | lat mean | lon mean | lat R@1m | lon R@1m | R@5m | kept improvement: total / lat / lon |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    keep = lambda r, k: (centre[k] - r[k]) / max(1e-9, centre[k] - res[f"own|{cn}"][k])
    for cn in configs:
        for mode in feats:
            r = res[f"{mode}|{cn}"]
            L.append(f"| {mode} | {cn} | {r['mean']:.2f} | {r['median']:.2f} | {r['lat_mean']:.2f} | {r['lon_mean']:.2f} | "
                     f"{r['lat_r1']:.1f} | {r['lon_r1']:.1f} | {r['r5']:.1f} | "
                     f"{100*keep(r,'mean'):.0f}% / {100*keep(r,'lat_mean'):.0f}% / {100*keep(r,'lon_mean'):.0f}% |")
    c = centre
    L.append(f"| centre guess | — | {c['mean']:.2f} | {c['median']:.2f} | {c['lat_mean']:.2f} | {c['lon_mean']:.2f} | "
             f"{c['lat_r1']:.1f} | {c['lon_r1']:.1f} | {c['r5']:.1f} | 0% |")
    L.append("\n| contrast (m, positive = worse than own) | diff | 95% CI samples | 95% CI drives | drives worse |")
    L.append("|---|---|---|---|---|")
    for k, v in contrasts.items():
        L.append(f"| {k} | {v['mean_diff']:+.2f} | [{v['sample_ci'][0]:+.2f}, {v['sample_ci'][1]:+.2f}] | "
                 f"[{v['drive_ci'][0]:+.2f}, {v['drive_ci'][1]:+.2f}] | {v['n_drives'] - v['drives_where_first_better']}/{v['n_drives']} |")
    L.append(f"\nRelative change of f_vis when the ground image is swapped: {out['feature_change_swap_vs_own']:.3f}")
    open(os.path.join(a.out_dir, "probe.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
