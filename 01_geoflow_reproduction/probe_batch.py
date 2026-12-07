#!/usr/bin/env python3
"""Find the largest per-step (micro) batch that trains GeoFlow-KITTI without OOM on this GPU.

Runs the official model + loss + AdamW step on random tensors of the real input sizes
(sat 512x512, ground 256x1024), FP32 as in the official code. Only divisors of the target batch
are tried, so gradient accumulation can reproduce the exact effective batch.
Prints a JSON line; --out writes it to a file.
"""
import argparse, json, time

import torch
import torch.nn.functional as F

from kitti.engine import create_optimizer
from kitti.losses import AngularDirectionLoss
from kitti.models import GeoFlowKITTI


def try_batch(b, steps=4):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = GeoFlowKITTI(d_model=128, backbone="efficientnet_b0", sat_size=512, pretrained=False).cuda().train()
    opt = create_optimizer(model, lr=1e-3, backbone_lr=1e-4, weight_decay=1e-2)
    dir_loss, r_loss = AngularDirectionLoss(), torch.nn.GaussianNLLLoss()
    sat = torch.randn(b, 3, 512, 512, device="cuda")
    grd = torch.randn(b, 3, 256, 1024, device="cuda")
    gt = torch.rand(b, 2, device="cuda") * 2 - 1
    times = []
    for i in range(steps):
        torch.cuda.synchronize(); t0 = time.time()
        q0 = torch.rand_like(gt) * 2 - 1
        mu_r, var, mu_vec, kappa = model(sat, grd, coord=q0)
        flow = gt - q0
        loss = dir_loss(mu_vec, kappa, F.normalize(flow, dim=1)) + r_loss(mu_r.squeeze(-1), torch.log(flow.norm(dim=1) + 1e-6), var.squeeze(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize(); times.append(time.time() - t0)
    peak = torch.cuda.max_memory_allocated()
    del model, opt, sat, grd
    return peak, b / (sum(times[1:]) / len(times[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=80, help="effective batch (paper: 80)")
    ap.add_argument("--max-frac", type=float, default=0.85, help="max peak memory fraction")
    ap.add_argument("--plain", action="store_true", help="no accumulation; just the largest batch <= target")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    total = torch.cuda.get_device_properties(0).total_memory
    if a.plain:   # no accumulation: largest multiple of 8 that fits
        cands = list(range(a.target - a.target % 8, 7, -8))
    else:         # divisors of the target, used with gradient accumulation
        cands = [d for d in range(a.target, 0, -1) if a.target % d == 0]
    res, chosen = [], None
    for b in cands:
        try:
            peak, thr = try_batch(b)
            ok = peak < a.max_frac * total
            res.append({"batch": b, "peak_gb": round(peak / 1e9, 2), "gpu_samples_per_s": round(thr, 1), "ok": ok})
            print(res[-1], flush=True)
            if ok:
                chosen = b
                break
        except torch.cuda.OutOfMemoryError:
            res.append({"batch": b, "oom": True}); print(res[-1], flush=True)
            torch.cuda.empty_cache()
    out = {"gpu": torch.cuda.get_device_name(0), "total_gb": round(total / 1e9, 1), "target": a.target,
           "plain": a.plain, "micro_batch": chosen,
           "accum": (1 if a.plain else a.target // chosen) if chosen else None, "tried": res}
    print(json.dumps(out))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
