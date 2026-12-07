#!/usr/bin/env python3
"""GeoFlow KITTI (known-orientation) training = official kitti/train.py + engine.train_one_epoch,
with only these changes (all logged in config.json):
  * paper setting batch 80 (supp. Sec. A; the code default is 128); data root / workers as arguments
  * optional gradient accumulation: micro-batches of --micro-batch summed with sample weights, so
    one optimizer step sees exactly the same mean loss over --batch-size samples (only BatchNorm
    statistics differ, computed per micro-batch)
  * resume from last.pth (Lambda instances can be terminated), --max-hours budget, timing logs
Unchanged: model, loss (Gaussian NLL on log r + angular vMF loss), random q0 ~ U[-1,1]^2 per sample,
AdamW (backbone 1e-4, rest 1e-3, wd 1e-2), grad-norm clip 1.0, cosine LR over 200 epochs stepped per
epoch, FP32, photometric augmentation, best.pth chosen by training loss, seed 42.
"""
from __future__ import annotations

import argparse, json, math, os, random, time

import numpy as np
import torch
import torch.nn.functional as F

from kitti.data import load_train_data
from kitti.engine import create_optimizer, save_checkpoint, set_seed, unwrap_model, write_json
from kitti.losses import AngularDirectionLoss
from variants import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root-dir", required=True)
    p.add_argument("--train-list", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--batch-size", type=int, default=80, help="effective batch per optimizer step (paper: 80)")
    p.add_argument("--micro-batch", type=int, default=None, help="per-forward batch; default = batch-size")
    p.add_argument("--epochs", type=int, default=200, help="length of the cosine schedule")
    p.add_argument("--stop-epoch", type=int, default=0, help="stop after this epoch (schedule unchanged); 0 = epochs")
    p.add_argument("--model", default="official", choices=["official", "aerial_only"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lambda-r", type=float, default=1.0)
    p.add_argument("--backbone", default="efficientnet_b0")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--sat-size", type=int, default=512)
    p.add_argument("--no-augmentation", action="store_true", help="README trains with --use-augmentation")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-hours", type=float, default=0, help="stop cleanly before this budget (0 = no limit)")
    p.add_argument("--limit-samples", type=int, default=0, help="smoke test: use only the first N training samples")
    return p.parse_args()


def main():
    a = parse_args()
    micro = a.micro_batch or a.batch_size
    assert a.batch_size % micro == 0, "batch-size must be a multiple of micro-batch"
    accum = a.batch_size // micro
    os.makedirs(a.run_dir, exist_ok=True)
    device = "cuda"
    set_seed(a.seed); random.seed(a.seed)
    torch.backends.cudnn.benchmark = True       # speed only; TF32 defaults of PyTorch unchanged

    loader = load_train_data(batch_size=micro, file_path=a.train_list, shuffle=True,
                             use_augmentation=not a.no_augmentation, root=a.root_dir, num_workers=a.num_workers)
    if a.limit_samples:
        loader.dataset.file_name = loader.dataset.file_name[: a.limit_samples]
    n_samples = len(loader.dataset)
    n_micro = math.ceil(n_samples / micro)
    last_micro = n_samples - (n_micro - 1) * micro

    def micro_size(i):
        return last_micro if i == n_micro - 1 else micro

    def group_size(i):                         # samples in the optimizer step containing micro-batch i
        g0 = (i // accum) * accum
        return sum(micro_size(j) for j in range(g0, min(g0 + accum, n_micro)))

    # The official model silently falls back to random backbones if the pretrained download fails;
    # fail loudly instead (the paper uses ImageNet-pretrained EfficientNet).
    import timm
    timm.create_model(a.backbone, pretrained=True, features_only=True)
    model = build_model(a.model, pretrained=True, d_model=a.d_model, backbone=a.backbone, sat_size=a.sat_size).to(device)
    opt = create_optimizer(model, lr=a.lr, backbone_lr=a.backbone_lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    dir_loss_fn, r_loss_fn = AngularDirectionLoss(), torch.nn.GaussianNLLLoss()

    start_epoch, best = 0, float("inf")
    last_path = os.path.join(a.run_dir, "last.pth")
    rng_path = os.path.join(a.run_dir, "last_rng.pt")
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        start_epoch, best = ck["epoch"], ck.get("best_metric", float("inf"))
        rs = ck.get("rng") or (torch.load(rng_path, weights_only=False) if os.path.exists(rng_path) else None)
        if rs:
            torch.set_rng_state(rs["torch"]); torch.cuda.set_rng_state(rs["cuda"])
            np.random.set_state(rs["numpy"]); random.setstate(rs["python"])
        if "rng" in ck:   # old format -> rewrite last.pth without numpy objects
            ck.pop("rng"); torch.save(ck, last_path)
        print(f"resumed from epoch {start_epoch} (best train loss {best:.6f})")

    cfg = dict(vars(a), micro_batch=micro, accum=accum, n_samples=n_samples,
               gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               changes_vs_official=([f"MODEL VARIANT {a.model}"] if a.model != "official" else []) + ["batch 80 (paper) instead of code default 128",
                                    f"grad accumulation {accum} x {micro}" if accum > 1 else "no accumulation",
                                    "cudnn.benchmark=True", "resume/max-hours/timing logs"])
    write_json(os.path.join(a.run_dir, "config.json"), cfg)
    log_txt = open(os.path.join(a.run_dir, "train_log.txt"), "a", encoding="utf-8")
    log_jsonl = open(os.path.join(a.run_dir, "train_log.jsonl"), "a", encoding="utf-8")
    print(f"train {n_samples} samples, batch {a.batch_size} = {accum} x {micro}, epochs {start_epoch}->{a.epochs}")

    t_start = time.time()
    stop = a.stop_epoch or a.epochs
    for epoch in range(start_epoch, stop):
        model.train()
        t0 = time.time(); t_data = 0.0; td = time.time()
        sums = {"total": 0.0, "theta": 0.0, "r": 0.0}; n_steps = 0
        g = {"total": 0.0, "theta": 0.0, "r": 0.0}
        opt.zero_grad(set_to_none=True)
        for i, (sat, _k, grd, xs, ys, _theta, _fn) in enumerate(loader):
            t_data += time.time() - td
            sat = sat.to(device, non_blocking=True); grd = grd.to(device, non_blocking=True)
            gt = torch.cat((xs, ys), dim=1).to(device, non_blocking=True)
            q0 = torch.rand_like(gt, device=device) * 2 - 1                      # official: q0 ~ U[-1,1]^2
            mu_r, var, mu_vec, kappa = model(sat, grd, coord=q0)
            flow = gt - q0
            loss_theta = dir_loss_fn(mu_vec, kappa, F.normalize(flow, p=2, dim=1))
            loss_r = r_loss_fn(input=mu_r.squeeze(-1), target=torch.log(torch.norm(flow, p=2, dim=1) + 1e-6),
                               var=var.squeeze(-1))
            loss = loss_theta + a.lambda_r * loss_r
            w = micro_size(i) / group_size(i)          # = 1 without accumulation
            (loss * w).backward()
            g["total"] += w * loss.item(); g["theta"] += w * loss_theta.item(); g["r"] += w * loss_r.item()
            if (i + 1) % accum == 0 or i == n_micro - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=a.max_grad_norm)
                opt.step(); opt.zero_grad(set_to_none=True)
                for k in sums:
                    sums[k] += g[k]; g[k] = 0.0
                n_steps += 1
            td = time.time()
        sched.step()
        m = {k: v / max(1, n_steps) for k, v in sums.items()}
        dt = time.time() - t0
        msg = (f"Epoch {epoch + 1:03d} | total={m['total']:.6f} | theta={m['theta']:.6f} | r={m['r']:.6f} | "
               f"lr_main={opt.param_groups[1]['lr']:.3e} | lr_backbone={opt.param_groups[0]['lr']:.3e}")
        print(msg + f" | {dt:.0f}s ({n_samples / dt:.0f} samples/s, data wait {t_data:.0f}s)", flush=True)
        log_txt.write(msg + "\n"); log_txt.flush()
        log_jsonl.write(json.dumps({"epoch": epoch + 1, **m, "sec": dt, "data_wait_sec": t_data,
                                    "samples_per_s": n_samples / dt, "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9}) + "\n")
        log_jsonl.flush()

        if m["total"] < best:
            best = m["total"]
            save_checkpoint(os.path.join(a.run_dir, "best.pth"), model, epoch=epoch + 1, best_metric=best, args=a)
        rng = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
               "numpy": np.random.get_state(), "python": random.getstate()}
        # last.pth stays loadable by the official tools (torch.load weights_only=True); RNG states go to a side file
        save_checkpoint(last_path + ".tmp", model, optimizer=opt, scheduler=sched, epoch=epoch + 1, best_metric=best, args=a)
        torch.save(rng, rng_path + ".tmp")
        os.replace(last_path + ".tmp", last_path); os.replace(rng_path + ".tmp", rng_path)
        if a.save_every > 0 and (epoch + 1) % a.save_every == 0:
            save_checkpoint(os.path.join(a.run_dir, f"epoch_{epoch + 1:03d}.pth"), model, epoch=epoch + 1, args=a)

        elapsed_h = (time.time() - t_start) / 3600
        if a.max_hours and elapsed_h + 1.2 * dt / 3600 > a.max_hours and epoch + 1 < stop:
            print(f"stopping at epoch {epoch + 1} to respect --max-hours {a.max_hours}; rerun to resume")
            break
    done = os.path.exists(last_path) and torch.load(last_path, weights_only=False)["epoch"] >= (a.stop_epoch or a.epochs)
    for f in ("TRAINING_DONE", "TRAINING_PARTIAL"):
        if os.path.exists(os.path.join(a.run_dir, f)):
            os.remove(os.path.join(a.run_dir, f))
    open(os.path.join(a.run_dir, "TRAINING_DONE" if done else "TRAINING_PARTIAL"), "w").write(time.ctime())
    print("finished" if done else "partial run saved")


if __name__ == "__main__":
    main()
