#!/usr/bin/env python3
"""O1 round training: O1 (RGB + OSM), O2 (OSM only, RGB zeroed at data level), O3 (RGB + OSM, modality dropout).
Recipe = D1 arm A0 (train_d.build_model "A0", forward_loss "nll" with 4 hypotheses, seed-42 per-epoch permutation, every
step 80 single images = 4 x 20, AdamW wd 1e-4 on ndim > 1, lr 1e-5 pretrained / 1e-4 new (the OSM stem conv), per-step
cosine to 0.1x over the 30-epoch schedule, clip 1.0, FP32, checkpoints every 5 epochs + last, selection on source_val 2D mean).
"""
from __future__ import annotations

import argparse, copy, json, math, os, random, time

import numpy as np
import torch
from torch.utils.data import DataLoader

from kitti.data import load_test2_data, load_val_data
from kitti.engine import set_seed
from osm_dataset import OSMTestDataset, test_loader, train_dataset
from osm_model import extend_stem
from train_d import build_model, forward_loss

ARMS = {"O1": ("rgb+osm", False), "O2": ("osm", False), "O3": ("rgb+osm", True)}


def apply_drop(sat, tag):
    if tag == "rgb_dropped":
        sat = sat.clone(); sat[:, :3] = 0
    elif tag == "osm_dropped":
        sat = sat.clone(); sat[:, 3:] = 0
    return sat


def checks(model_ext, model_ref, a, osm_root, out_dir, device, mpp):
    """(1) OSM datasets reproduce the official RGB tensor and GT bit for bit (same np.random / file perturbations);
    (2) extended model on 3+8 channels == original model on RGB at step 0 (max |prediction diff| < 1e-5)."""
    C = {}
    off = load_val_data(batch_size=4, file_path=os.path.join(a.root, "train_files.txt"), root=a.root, num_workers=0).dataset
    ours = train_dataset(a.root, os.path.join(a.root, "train_files.txt"), osm_root, "rgb+osm", augment=False)
    d = []
    for i in (0, 1, 2, 3):
        np.random.seed(100 + i); x0 = off[i]; np.random.seed(100 + i); x1 = ours[i]
        d.append(max(float((x0[0] - x1[0][:3]).abs().max()), float(abs(x0[3] - x1[3])), float(abs(x0[4] - x1[4])), float(abs(x0[5] - x1[5]))))
    C["train_dataset_rgb_gt_vs_official_max"] = max(d)
    offt = load_test2_data(batch_size=4, root=a.root, file_path=os.path.join(a.root, "test2_files.txt"), num_workers=0).dataset
    ourt = test_loader(a.root, os.path.join(a.root, "test2_files.txt"), osm_root, "rgb+osm", num_workers=0).dataset
    C["test_dataset_rgb_gt_vs_official_max"] = max(max(float((offt[i][0] - ourt[i][0][:3]).abs().max()), float(abs(offt[i][3] - ourt[i][3])),
                                                       float(abs(offt[i][4] - ourt[i][4]))) for i in range(4))
    batch = [ourt[i] for i in range(4)]
    sat = torch.stack([b[0] for b in batch]).to(device); grd = torch.stack([b[2] for b in batch]).to(device)
    C["osm_channel_fraction_in_batch"] = float(sat[:, 3:].mean())
    model_ext.eval(); model_ref.eval()
    with torch.no_grad():
        q = torch.rand(16, 2, generator=torch.Generator().manual_seed(0)).to(device) * 2 - 1
        f1 = model_ext.fvis(*model_ext.maps(sat, grd)).repeat_interleave(4, 0); f0 = model_ref.fvis(*model_ref.maps(sat[:, :3], grd)).repeat_interleave(4, 0)
        o1, o0 = model_ext.base.decode(f1, None, q), model_ref.base.decode(f0, None, q)
        C["step0_extended_vs_original_max_pred_diff"] = max(float((x - y).abs().max()) for x, y in zip(o1, o0))
    model_ext.train()
    json.dump(C, open(os.path.join(out_dir, "checks_train_o.json"), "w"), indent=2)
    assert C["train_dataset_rgb_gt_vs_official_max"] == 0 and C["test_dataset_rgb_gt_vs_official_max"] == 0, C
    assert C["step0_extended_vs_original_max_pred_diff"] < 1e-5 and C["osm_channel_fraction_in_batch"] > 0, C
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True); ap.add_argument("--init", required=True)
    ap.add_argument("--root", required=True); ap.add_argument("--osm-root", required=True); ap.add_argument("--split-json", required=True)
    ap.add_argument("--source-val-file", required=True); ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--stop-epoch", type=int, default=0)
    ap.add_argument("--micro", type=int, default=20); ap.add_argument("--global-batch", type=int, default=80)
    ap.add_argument("--num-workers", type=int, default=16); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--eval-limit", type=int, default=0)
    a = ap.parse_args()
    mode, dropout = ARMS[a.arm]; device = "cuda"; os.makedirs(a.run_dir, exist_ok=True)
    accum = a.global_batch // a.micro; stop = a.stop_epoch or a.epochs
    log = open(os.path.join(a.run_dir, "train_log.txt"), "a")
    say = lambda *x: (print(*x, flush=True), log.write(" ".join(map(str, x)) + "\n"), log.flush())
    torch.backends.cudnn.benchmark = True
    from kitti.utils import get_meter_per_pixel
    mpp = float(get_meter_per_pixel(scale=1))
    model, init_epoch = build_model(a.init, "A0", mpp); ref = copy.deepcopy(model).to(device)
    with torch.random.fork_rng(devices=[]):
        new_names = extend_stem(model)
    model = model.to(device)
    C = checks(model, ref, a, a.osm_root, a.run_dir, device, mpp); del ref; say("checks passed:", json.dumps(C))
    split = json.load(open(a.split_json))
    ds = train_dataset(a.root, os.path.join(a.root, "train_files.txt"), a.osm_root, mode, augment=True)
    ds.file_name = [n for n in ds.file_name if n[11:37] in set(split["source_train_drives"])]
    N = len(ds.file_name); steps_ep = math.ceil(N / a.global_batch); total_steps = steps_ep * a.epochs
    groups = {}
    for n, p in model.named_parameters():
        groups.setdefault(("new" if n in new_names else "pre", p.ndim > 1), []).append(p)
    lr0 = {"pre": 1e-5, "new": 1e-4}
    opt = torch.optim.AdamW([{"params": ps, "lr": lr0[k], "base_lr": lr0[k], "weight_decay": 1e-4 if dd else 0.0} for (k, dd), ps in groups.items()],
                            betas=(0.9, 0.999), eps=1e-8)
    sv_loader = test_loader(a.root, a.source_val_file, a.osm_root, mode, num_workers=a.num_workers)
    if a.eval_limit:
        sv_loader.dataset.file_name = sv_loader.dataset.file_name[: a.eval_limit]
    cfg = {**vars(a), "aerial": mode, "modality_dropout": dropout, "accum": accum, "n_source_train": N, "steps_per_epoch": steps_ep,
           "new_params": sum(p.numel() for n, p in model.named_parameters() if n in new_names), "new_param_names": new_names,
           "total_params": sum(p.numel() for p in model.parameters()), "init_epoch": init_epoch, "checks": C,
           "image_budget": f"A0 scheme: {steps_ep} steps x 80 single images (seed-42 per-epoch permutation)",
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "precision": "fp32",
           "caveat_O2": "backbone pretrained on RGB; O2 sees zeroed RGB (mean colour) + OSM" if a.arm == "O2" else None}
    json.dump(cfg, open(os.path.join(a.run_dir, "config.json"), "w"), indent=2, default=str)
    say(f"{a.arm}: aerial {mode}, dropout {dropout}, N {N}, steps/epoch {steps_ep}, new params {cfg['new_params']}")

    from eval_d import errors_m, predict_split
    set_seed(a.seed); random.seed(a.seed)
    step = 0; jl = open(os.path.join(a.run_dir, "train_log.jsonl"), "a"); sel = open(os.path.join(a.run_dir, "selection_log.jsonl"), "a")
    for ep in range(stop):
        model.train(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        perm = np.random.default_rng([a.seed, ep]).permutation(N)                      # = train_d / A0
        g = torch.Generator().manual_seed(a.seed * 1000 + ep)
        it = iter(DataLoader(ds, batch_sampler=[perm[i:i + a.micro].tolist() for i in range(0, N, a.micro)],
                             num_workers=a.num_workers, pin_memory=True, generator=g))
        drng = np.random.default_rng([a.seed, ep, 77]); tags = {"none": 0, "rgb_dropped": 0, "osm_dropped": 0}
        sums, durs, n_imgs = {}, [], 0
        for st in range(steps_ep):
            ts = time.time()
            c = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total_steps))
            for gr in opt.param_groups:
                gr["lr"] = gr["base_lr"] * c
            tag = "none"
            if dropout:
                u = drng.uniform(); tag = "rgb_dropped" if u < 0.25 else "osm_dropped" if u < 0.5 else "none"
            tags[tag] += 1
            opt.zero_grad(set_to_none=True); batches = []
            for _ in range(accum):
                try:
                    batches.append(next(it))
                except StopIteration:
                    break
            if not batches:
                continue
            step_imgs = sum(b[0].shape[0] for b in batches)
            for b in batches:
                sat, _k, grd, xs, ys = (x.to(device, non_blocking=True) if torch.is_tensor(x) else x for x in b[:5])
                sat = apply_drop(sat, tag); gt = torch.cat((xs, ys), 1); ni = sat.shape[0]
                loss, comp, _ = forward_loss(model, "nll", sat, grd, gt)
                (loss * ni / step_imgs).backward()
                for k_, v in {**comp, "total": float(loss)}.items():
                    sums[k_] = sums.get(k_, 0.0) + v * ni; sums[k_ + "_n"] = sums.get(k_ + "_n", 0) + ni
                n_imgs += ni
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
            opt.step(); step += 1
            torch.cuda.synchronize(); durs.append(time.time() - ts)
            if a.max_steps and step >= a.max_steps:
                break
        dt = time.time() - t0
        nst = max(1, sum(tags.values()))
        rec = {"epoch": ep + 1, **{k: sums[k] / sums[k + "_n"] for k in sums if not k.endswith("_n")}, "images": n_imgs, "sec": dt,
               "sec_per_step_steady": float(np.median(durs[5:])) if len(durs) > 5 else None, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
               "lr_factor": c, "dropout_fractions": {k: v / nst for k, v in tags.items()} if dropout else None,
               "osm_stem_weight_absmean": float(model.base.sat_extractor.conv_stem.osm.weight.abs().mean())}
        jl.write(json.dumps(rec) + "\n"); jl.flush()
        say(f"{a.arm} ep {ep + 1} total {rec['total']:.4f} | {dt:.0f}s {rec['peak_mem_gb']:.1f}GB imgs {n_imgs} | osm stem |w| {rec['osm_stem_weight_absmean']:.2e}"
            + (f" | dropout {rec['dropout_fractions']}" if dropout else ""))
        last = (ep + 1 == stop) or (a.max_steps and step >= a.max_steps)
        if (ep + 1) % 5 == 0 or last:
            path = os.path.join(a.run_dir, f"ep{ep + 1:02d}.pth")
            torch.save({"model": model.state_dict(), "arm": a.arm, "epoch": ep + 1, "kind": "nll", "aerial": mode}, path)
            r = predict_split(model, "nll", sv_loader, device)
            tot_e, lat_e, lon_e = errors_m(r["pred_main"], r["gt_m"], r["theta"])
            s = {"epoch": ep + 1, "ckpt": path, "source_val_mean2d": float(tot_e.mean()), "source_val_lon_mae": float(lon_e.mean()),
                 "source_val_lat_mae": float(lat_e.mean()), "n": int(len(tot_e))}
            sel.write(json.dumps(s) + "\n"); sel.flush(); say("  selection:", s)
        if a.max_steps and step >= a.max_steps:
            break
    open(os.path.join(a.run_dir, "DONE"), "w").write("ok")


if __name__ == "__main__":
    main()
