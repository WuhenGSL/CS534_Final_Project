#!/usr/bin/env python3
"""One training stage of G0 / G1 / G2 (readout + candidate-matching round).

Stage 1: both backbones frozen (params + BN stats); originals lr 1e-5, new modules lr 1e-4; constant LR.
         G2: lambda ramps linearly 0 -> 0.1 over the optimizer steps of the first epoch, then 0.1.
Stage 2: unfreeze the last MBConv stage of each backbone (+ any trailing conv_head / bn2 if present);
         backbone tail lr 5e-6, originals 1e-5, new 1e-4; per-step cosine to 0.1x over the stage; lambda 0.1.
Common: fresh AdamW per stage (betas 0.9/0.999, eps 1e-8, wd 1e-4; no wd on bias / norm params, i.e. ndim <= 1);
grad-norm clip 1.0; FP32 (as the original run); effective batch 80 = 4 x 20 via sample-weighted accumulation;
seed 42 reset right before the data loader so data order / augmentation / q0 / dropout streams are identical
across variants. Original (r, theta) loss, q0 ~ U[-1,1]^2, augmentation and data pipeline unchanged.
Only the last-epoch checkpoint of the stage is used downstream.
"""
from __future__ import annotations

import argparse, json, math, os, random, shutil, subprocess, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from g_model import (build_g, gaussian_targets, gt_to_grid, match_loss, new_param_names, rf_offset_px)
from kitti.data import load_test2_data, load_train_data
from kitti.engine import set_seed
from kitti.losses import AngularDirectionLoss
from kitti.models import GeoFlowKITTI


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["G0", "G1", "G2"], required=True)
    p.add_argument("--stage", type=int, choices=[1, 2], required=True)
    p.add_argument("--init", required=True, help="stage 1: official checkpoint; stage 2: this variant's stage-1 last.pth")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--train-list", required=True)
    p.add_argument("--epochs", type=int, default=None, help="default 5 (stage 1) / 10 (stage 2)")
    p.add_argument("--batch-size", type=int, default=80)
    p.add_argument("--micro-batch", type=int, default=20)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--grid-offset-px", type=float, default=0.5, help="continuous pixel of aerial cell 0 centre")
    p.add_argument("--limit-samples", type=int, default=0)
    return p.parse_args()


def unfreeze_tail(ext: nn.Module, prefix: str):
    """Last MBConv stage of a timm EfficientNet features_only model (+ conv_head / bn2 if the model has them)."""
    names = []
    blocks = getattr(ext, "blocks")
    last = len(blocks) - 1
    for n, p in ext.named_parameters():
        if n.startswith(f"blocks.{last}.") or n.startswith(("conv_head.", "bn2.")):
            p.requires_grad_(True); names.append(f"{prefix}.{n}")
    mods = sorted({".".join(n.split(".")[:3]) for n in names})
    return names, mods


def main():
    a = parse()
    epochs = a.epochs or (5 if a.stage == 1 else 10)
    accum = a.batch_size // a.micro_batch
    assert a.batch_size % a.micro_batch == 0
    os.makedirs(a.run_dir, exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    log = open(os.path.join(a.run_dir, "train_log.txt"), "a")

    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); log.write(s + "\n"); log.flush()

    # ---------------- model ----------------
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    state = ck["model"] if "model" in ck else ck
    model = build_g(a.variant, state).to(device)
    new_names = new_param_names(model)
    n_new = sum(p.numel() for n, p in model.named_parameters() if n in new_names)
    expected_new = {"G0": 0, "G1": 65536, "G2": 65536 + 65536 + 128 * 128 * 9 + 128 * 128}[a.variant]
    assert n_new == expected_new, (n_new, expected_new)
    checks = {"init": os.path.abspath(a.init), "init_epoch": ck.get("epoch"), "new_params": n_new}

    # ---------------- self-checks (stage 1, before training) ----------------
    if a.stage == 1:
        ref = GeoFlowKITTI(d_model=128, backbone="efficientnet_b0", sat_size=512, pretrained=False).to(device)
        ref.load_state_dict(state); ref.eval(); model.eval()
        tl = load_test2_data(batch_size=8, root=a.root_dir, file_path=os.path.join(a.root_dir, "test2_files.txt"), num_workers=2)
        sat, _k, grd, xs, ys, _t, _fn = next(iter(tl))
        sat, grd = sat.to(device), grd.to(device)
        q = torch.rand(sat.shape[0], 2, generator=torch.Generator().manual_seed(0)).to(device) * 2 - 1
        with torch.no_grad():
            out_ref, out_g = ref(sat, grd, coord=q), model(sat, grd, coord=q)
            checks["pred_maxdiff_vs_official"] = max(float((x - y).abs().max()) for x, y in zip(out_ref, out_g))
            F_g = model.grd_proj(model.grd_extractor(grd)[-1])
            tok = model.grd_pos_embed(F_g).flatten(2).permute(0, 2, 1)
            B, N, C = tok.shape; Hg, Wg = F_g.shape[2:]
            back = tok.reshape(B, Hg, Wg, C).permute(0, 3, 1, 2)
            checks["token_unflatten_maxdiff"] = float((back - model.grd_pos_embed(F_g)).abs().max())
            checks["ground_grid"] = [int(Hg), int(Wg)]
        assert checks["pred_maxdiff_vs_official"] < 1e-5, checks
        assert checks["token_unflatten_maxdiff"] == 0.0, checks
        del ref, tl
        checks["aerial_rf"] = rf_offset_px(model, device=device)
        say("self-checks:", json.dumps(checks))

    # ---------------- freezing ----------------
    for p in model.parameters():
        p.requires_grad_(True)
    for ext in (model.sat_extractor, model.grd_extractor):
        for p in ext.parameters():
            p.requires_grad_(False)
    tail_names, tail_mods = [], []
    if a.stage == 2:
        for ext, pre in ((model.sat_extractor, "sat_extractor"), (model.grd_extractor, "grd_extractor")):
            n, m = unfreeze_tail(ext, pre); tail_names += n; tail_mods += m
    n_tail = sum(p.numel() for n, p in model.named_parameters() if n in tail_names)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    say(f"variant {a.variant} stage {a.stage}: trainable {trainable:,} (new {n_new:,}, backbone tail {n_tail:,}); "
        f"unfrozen backbone modules {tail_mods}")

    # ---------------- optimizer ----------------
    base_lr = {"tail": 5e-6, "orig": 1e-5, "new": 1e-4}
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        kind = "new" if n in new_names else ("tail" if n in tail_names else "orig")
        decay = p.ndim > 1
        groups.setdefault((kind, decay), []).append(p)
    pg = [{"params": ps, "lr": base_lr[k], "base_lr": base_lr[k], "weight_decay": 1e-4 if d else 0.0, "name": f"{k}_{'decay' if d else 'nodecay'}"}
          for (k, d), ps in sorted(groups.items())]
    opt = torch.optim.AdamW(pg, betas=(0.9, 0.999), eps=1e-8)
    say("param groups:", [(g["name"], g["lr"], g["weight_decay"], sum(p.numel() for p in g["params"])) for g in pg])

    # ---------------- data (seed reset here: identical streams for every variant) ----------------
    set_seed(a.seed); random.seed(a.seed)
    loader = load_train_data(batch_size=a.micro_batch, file_path=a.train_list, shuffle=True, use_augmentation=True,
                             root=a.root_dir, num_workers=a.num_workers)
    if a.limit_samples:
        loader.dataset.file_name = loader.dataset.file_name[: a.limit_samples]
    ds = loader.dataset
    n_samples = len(ds); n_micro = math.ceil(n_samples / a.micro_batch)
    steps_per_epoch = math.ceil(n_micro / accum); total_steps = steps_per_epoch * epochs
    last_micro = n_samples - (n_micro - 1) * a.micro_batch
    msz = lambda i: last_micro if i == n_micro - 1 else a.micro_batch
    gsz = lambda i: sum(msz(j) for j in range((i // accum) * accum, min((i // accum) * accum + accum, n_micro)))
    dir_fn, r_fn = AngularDirectionLoss(), torch.nn.GaussianNLLLoss()
    P_lon, P_lat = ds.shift_range_pixels_lon, ds.shift_range_pixels_lat
    cfg = dict(vars(a), epochs=epochs, accum=accum, n_samples=n_samples, steps_per_epoch=steps_per_epoch,
               base_lr=base_lr, weight_decay=1e-4, P_lon=P_lon, P_lat=P_lat, unfrozen_modules=tail_mods,
               n_tail_params=n_tail, trainable_params=trainable, checks=checks, gpu=torch.cuda.get_device_name(0),
               torch=torch.__version__, fp32=True, bn_running_stats="frozen (backbones in eval mode)")
    json.dump(cfg, open(os.path.join(a.run_dir, "config.json"), "w"), indent=2, default=str)

    def set_modes():
        model.train()
        model.sat_extractor.eval(); model.grd_extractor.eval()     # freeze BN running statistics

    step, t_all = 0, time.time()
    jl = open(os.path.join(a.run_dir, "train_log.jsonl"), "a")
    for epoch in range(epochs):
        set_modes(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time(); sums = {"total": 0.0, "theta": 0.0, "r": 0.0, "match": 0.0}; nst = 0
        acc = dict.fromkeys(sums, 0.0)
        opt.zero_grad(set_to_none=True)
        for i, (sat, _k, grd, xs, ys, _th, _fn) in enumerate(loader):
            # lr / lambda for the optimizer step this micro-batch belongs to
            if a.stage == 2:
                c = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total_steps))
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * c
            lam = a.lam * (step / max(1, steps_per_epoch - 1) if (a.stage == 1 and epoch == 0) else 1.0)
            lam = min(lam, a.lam)
            sat = sat.to(device, non_blocking=True); grd = grd.to(device, non_blocking=True)
            gt = torch.cat((xs, ys), 1).to(device, non_blocking=True)
            q0 = torch.rand_like(gt, device=device) * 2 - 1                       # before the forward, as official
            f, F_g, F_s = model.encode(sat, grd)
            mu_r, var, mu_vec, kappa = model.decode(f, None, q0)
            flow = gt - q0
            l_th = dir_fn(mu_vec, kappa, F.normalize(flow, p=2, dim=1))
            l_r = r_fn(input=mu_r.squeeze(-1), target=torch.log(flow.norm(p=2, dim=1) + 1e-6), var=var.squeeze(-1))
            loss = l_th + l_r
            l_m = torch.zeros((), device=device)
            if a.variant == "G2":
                logits = model.aux_logits(F_g, F_s)
                Hs, Ws = F_s.shape[2:]
                stride = sat.shape[-1] / Ws
                u, v = gt_to_grid(gt, P_lon, P_lat, sat.shape[-1], stride, a.grid_offset_px)
                l_m = match_loss(logits, gaussian_targets(u, v, Hs, Ws, 1.0))
                if epoch == 0 and i == 0:   # aux gradient must reach the projections (and the backbone tail in stage 2)
                    chk = [model.sat_proj.weight, model.grd_proj.weight]
                    if a.stage == 2:
                        chk += [p for n, p in model.named_parameters() if n in tail_names][:2]
                    gr = torch.autograd.grad(l_m, chk, retain_graph=True, allow_unused=True)
                    norms = [0.0 if g_ is None else float(g_.norm()) for g_ in gr]
                    say("aux-loss grad norms (sat_proj, grd_proj[, tail...]):", norms,
                        f"| grid {Hs}x{Ws} stride {stride} | label u,v range {float(u.min()):.2f}-{float(u.max()):.2f}, "
                        f"{float(v.min()):.2f}-{float(v.max()):.2f}")
                    assert all(n > 0 for n in norms), "auxiliary loss does not reach the shared features"
                loss = loss + lam * l_m
            w = msz(i) / gsz(i)
            (loss * w).backward()
            for k, val in (("total", loss), ("theta", l_th), ("r", l_r), ("match", l_m)):
                acc[k] += w * float(val)
            if (i + 1) % accum == 0 or i == n_micro - 1:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                for k in sums:
                    sums[k] += acc[k]; acc[k] = 0.0
                nst += 1; step += 1
        dt = time.time() - t0
        m = {k: v / max(1, nst) for k, v in sums.items()}
        rec = {"epoch": epoch + 1, **m, "lambda_end": lam, "lr": {g["name"]: g["lr"] for g in opt.param_groups},
               "sec": dt, "samples_per_s": n_samples / dt, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
        jl.write(json.dumps(rec) + "\n"); jl.flush()
        say(f"{a.variant} s{a.stage} epoch {epoch + 1}/{epochs} | total {m['total']:.4f} theta {m['theta']:.4f} r {m['r']:.4f} "
            f"match {m['match']:.4f} lam {lam:.3f} | {dt:.0f}s {rec['peak_mem_gb']:.1f}GB")
        torch.save({"model": model.state_dict(), "epoch": epoch + 1, "variant": a.variant, "stage": a.stage},
                   os.path.join(a.run_dir, "last.pth"))
    open(os.path.join(a.run_dir, "DONE"), "w").write(f"{time.time() - t_all:.0f} s\n")
    for f_ in ("g_model.py", "train_g.py", "eval_g.py", "compare_g.py", "run_g.sh"):   # code snapshot
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), f_)
        if os.path.exists(src):
            os.makedirs(os.path.join(a.run_dir, "code"), exist_ok=True); shutil.copy(src, os.path.join(a.run_dir, "code", f_))


if __name__ == "__main__":
    main()
