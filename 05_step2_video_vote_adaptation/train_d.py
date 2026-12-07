#!/usr/bin/env python3
"""D1 training: arms A0 (original head, NLL 4 hyp/img), A1 (dense head), A2 (dense + temporal), A3 (NLL + temporal).

All start from epoch_050.pth, all GeoFlow parameters unfrozen, seed 42, trained on source_train drives only
(source_val drives held out for checkpoint selection; note: epoch_050 has already seen them).
AdamW, wd 1e-4 on ndim > 1 only; lr 1e-5 pretrained / 1e-4 new modules; per-step cosine to 0.1x; clip 1.0; FP32.
Global batch 80 images = accum x micro.
Image budget per epoch is matched across arms: steps_per_epoch = ceil(N_src_train / 80).
  A0/A1: every step = 80 single images (one pass over source_train).
  A2/A3: even steps = 80 single images (first half of the same per-epoch permutation as A0/A1),
         odd steps  = 40 pairs (80 images) drawn without replacement from the pair pool (seed 42, epoch).
  Pair frames also get their normal per-frame loss; L_t = SmoothL1(u.(p_j - p_i) - u.(g_j - g_i); beta 1 m) / 20,
  lambda_t 0.5, linearly ramped over epoch 1. NLL arms: p = one-step implied target from one random start (alpha 1);
  dense arms: full-grid soft-argmax (tau 1).
Checkpoints every 5 epochs + last; source_val (fixed perturbations) 2D mean / lon MAE logged for selection.
"""
from __future__ import annotations

import argparse, csv, json, math, os, random, time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dense_head import GeoFlowD, dense_loss, masked, soft_argmax
from kitti.data import load_test1_data, load_train_data
from kitti.engine import set_seed
from kitti.losses import AngularDirectionLoss
from kitti.models import GeoFlowKITTI
from pairs import label_i, official_crop, read_pose, rot_theta

ARMS = {"A0": ("nll", False), "A1": ("dense", False), "A2": ("dense", True), "A3": ("nll", True)}


class PairDataset(Dataset):
    """Frame i's aerial crop (official ops, random shift / rotation re-drawn until g_j lies inside +-20 m) + both
    ground images. fixed=True: deterministic perturbation per pair (evaluation)."""

    def __init__(self, root, rows, sat_tf, grd_tf, mpp, seed=42, fixed=False):
        self.root, self.rows, self.sat_tf, self.grd_tf, self.mpp = root, rows, sat_tf, grd_tf, mpp
        self.P = 20.0 / mpp; self.seed, self.fixed, self.epoch = seed, fixed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        r = self.rows[k]
        rng = np.random.default_rng([self.seed, k] if self.fixed else [self.seed, self.epoch, k])
        D = np.array([float(r["d_fwd"]), float(r["d_lat"])])
        for tries in range(100):
            gsx, gsy, th = rng.uniform(-1, 1, 3)
            gi = label_i(gsx, gsy, th); gj = gi + rot_theta(D, th)
            if np.abs(gj).max() <= 20.0:
                break
        h = read_pose(self.root, r["name_i"])[2]
        with Image.open(os.path.join(self.root, "satmap", r["name_i"])) as s:
            sat = official_crop(s.convert("RGB"), h, gsx, gsy, th, self.mpp, self.P)
        load = lambda n: Image.open(os.path.join(self.root, "raw_data", n[:38], "image_02/data", n[38:].lower())).convert("RGB")
        return (self.sat_tf(sat), self.grd_tf(load(r["name_i"])), self.grd_tf(load(r["name_j"])),
                torch.tensor(gi / 20, dtype=torch.float32), torch.tensor(gj / 20, dtype=torch.float32),
                torch.tensor(th, dtype=torch.float32), k, tries)


def build_model(init, arm, mpp):
    base = GeoFlowKITTI(d_model=128, backbone="efficientnet_b0", sat_size=512, pretrained=False)
    ck = torch.load(init, map_location="cpu", weights_only=False)
    base.load_state_dict(ck["model"] if "model" in ck else ck)
    with torch.random.fork_rng(devices=[]):          # new-module init does not touch the global RNG streams
        torch.manual_seed(1234)
        model = GeoFlowD(base, ARMS[arm][0] == "dense", mpp)
    return model, ck.get("epoch")


def nll_loss(model, f, gt, K=4):
    fr = f.repeat_interleave(K, 0); gtr = gt.repeat_interleave(K, 0)
    q0 = torch.rand_like(gtr) * 2 - 1
    mu_r, var, mu_vec, kappa = model.base.decode(fr, None, q0)
    flow = gtr - q0
    lt = AngularDirectionLoss()(mu_vec, kappa, F.normalize(flow, p=2, dim=1))
    lr_ = torch.nn.GaussianNLLLoss()(mu_r.squeeze(-1), torch.log(flow.norm(p=2, dim=1) + 1e-6), var.squeeze(-1))
    return lt + lr_, {"theta": float(lt), "r": float(lr_)}


def point_nll(model, f):
    q = torch.rand(f.shape[0], 2, device=f.device) * 2 - 1
    mu_r, _, mu_vec, _ = model.base.decode(f, None, q)
    return (q + torch.exp(mu_r) * F.normalize(mu_vec, p=2, dim=1)) * 20.0


def temporal_loss(p_i, p_j, g_i, g_j):
    """metres; only the along-u (x) component."""
    return F.smooth_l1_loss((p_j[:, 0] - p_i[:, 0]), (g_j[:, 0] - g_i[:, 0]), beta=1.0) / 20.0


def forward_loss(model, kind, sat, grd, gt_n):
    """Per-frame loss + metric point prediction (for L_t)."""
    fs, fg = model.maps(sat, grd); gt_m = gt_n * 20.0
    if kind == "dense":
        L = model.logits(fs, fg)
        loss, comp, soft = dense_loss(L, gt_m, model.geom)
        return loss, comp, soft
    f = model.fvis(fs, fg)
    loss, comp = nll_loss(model, f, gt_n)
    return loss, comp, point_nll(model, f)


def run_checks(model, arm, single_batch, pair_batch, out_dir, device):
    """Runs on a copy of the state: BN running statistics touched by the check passes are restored afterwards."""
    import copy
    saved = copy.deepcopy(model.state_dict())
    try:
        _run_checks(model, arm, single_batch, pair_batch, out_dir, device)
    finally:
        model.load_state_dict(saved); model.zero_grad(set_to_none=True)


def _run_checks(model, arm, single_batch, pair_batch, out_dir, device):
    kind, temporal = ARMS[arm]; C = {}
    sat, _k, grd, xs, ys, _th, _fn = single_batch
    sat, grd = sat.to(device), grd.to(device); gt = torch.cat((xs, ys), 1).to(device)
    model.eval()
    with torch.no_grad():
        fs, fg = model.maps(sat, grd)
        C["fvis_vs_official_extract_features"] = float((model.fvis(fs, fg) - model.base.extract_features(sat, grd)[0]).abs().max())
    assert C["fvis_vs_official_extract_features"] < 1e-4, C
    model.train()
    if kind == "dense":
        G = model.geom
        g = torch.stack(torch.meshgrid(torch.linspace(-23, 23, 47), torch.linspace(-23, 23, 47), indexing="ij"), -1).view(-1, 2).flip(1).to(device)
        y = G.labels(g).view(-1, G.H, G.W); am = y.flatten(1).argmax(1)
        err = torch.stack((G.cx.to(device)[am % G.W] - g[:, 0], G.cy.to(device)[am // G.W] - g[:, 1]), 1).abs()
        C["label_argmax_max_err_m"] = float(err.max()); C["half_cell_m"] = G.cell_m / 2
        C["masked_label_mass"] = float((y * (~G.valid.to(device))).sum())
        c0 = torch.zeros(1, 2, device=device); c1 = torch.tensor([[2.0, 0.0]], device=device)
        com = lambda yy: ((yy.view(G.H, G.W).sum(0) * torch.arange(G.W, device=device)).sum(), (yy.view(G.H, G.W).sum(1) * torch.arange(G.H, device=device)).sum())
        (a0, b0), (a1, b1) = com(G.labels(c0)), com(G.labels(c1))
        C["shift_2m_u_column_delta"] = float(a1 - a0); C["shift_2m_u_row_delta"] = float(b1 - b0); C["expected_column_delta"] = 2 / G.cell_m
        C["valid_half_width_m"] = G.half_m; C["valid_cells"] = int(G.valid.sum()); C["grid_origin"] = model.grid_origin
        fs, fg = model.maps(sat, grd)                       # with autograd, train mode
        L = model.logits(fs, fg); C["init_logits_finite"] = bool(torch.isfinite(L).all())
        loss, _, _ = dense_loss(L, gt * 20, G); model.zero_grad(set_to_none=True); loss.backward()
        mod = model.base.sat_extractor.feature_info.module_name()[model.i16]
        gn = lambda ext: sum(float(p.grad.abs().sum()) for n, p in ext.named_parameters() if n.startswith(mod + ".") and p.grad is not None)
        C["grad_sat_" + mod] = gn(model.base.sat_extractor); C["grad_grd_" + mod] = gn(model.base.grd_extractor)
        model.zero_grad(set_to_none=True)
        ok = (C["label_argmax_max_err_m"] <= C["half_cell_m"] + 1e-4 and C["masked_label_mass"] == 0
              and abs(C["shift_2m_u_column_delta"] - C["expected_column_delta"]) < 0.02 and abs(C["shift_2m_u_row_delta"]) < 1e-3
              and C["init_logits_finite"] and C["grad_sat_" + mod] > 0 and C["grad_grd_" + mod] > 0)
        json.dump(C, open(os.path.join(out_dir, "checks_dense.json"), "w"), indent=2)
        assert ok, C
    if temporal:
        T = {}
        sat, gi_, gj_, gi, gj, th, _k, _t = pair_batch
        sat, gi_, gj_ = sat.to(device), gi_.to(device), gj_.to(device); gi, gj = gi.to(device) * 20, gj.to(device) * 20
        T["Lt_with_gt_predictions"] = float(temporal_loss(gi, gj, gi, gj))
        T["swap_flips_pred_disp"] = bool(torch.allclose(gj[:, 0] - gi[:, 0], -(gi[:, 0] - gj[:, 0])))
        B = sat.shape[0]
        _, _, p = forward_loss(model, kind, torch.cat((sat, sat)), torch.cat((gi_, gj_)), torch.cat((gi, gj)) / 20)
        lt = temporal_loss(p[:B], p[B:], gi, gj)
        lt_sw = temporal_loss(p[B:], p[:B], gj, gi)
        T["Lt_symmetric_under_swap"] = float(abs(lt - lt_sw))
        model.zero_grad(set_to_none=True); lt.backward()
        T["grad_grd_extractor_from_Lt"] = sum(float(q.grad.abs().sum()) for q in model.base.grd_extractor.parameters() if q.grad is not None)
        model.zero_grad(set_to_none=True)
        T["pair_label_inside_20m"] = bool((gj.abs() <= 20 + 1e-4).all())
        json.dump(T, open(os.path.join(out_dir, "checks_temporal.json"), "w"), indent=2)
        assert T["Lt_with_gt_predictions"] == 0 and T["swap_flips_pred_disp"] and T["grad_grd_extractor_from_Lt"] > 0 \
            and T["pair_label_inside_20m"] and T["Lt_symmetric_under_swap"] < 1e-5, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True); ap.add_argument("--init", required=True)
    ap.add_argument("--root", required=True); ap.add_argument("--split-json", required=True)
    ap.add_argument("--pairs-csv", default=None); ap.add_argument("--source-val-file", required=True)
    ap.add_argument("--run-dir", required=True); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--micro", type=int, default=20); ap.add_argument("--global-batch", type=int, default=80)
    ap.add_argument("--num-workers", type=int, default=16); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke: stop after this many optimiser steps")
    ap.add_argument("--eval-limit", type=int, default=0)
    a = ap.parse_args()
    kind, temporal = ARMS[a.arm]; device = "cuda"
    os.makedirs(a.run_dir, exist_ok=True)
    assert a.global_batch % a.micro == 0 and a.micro % 2 == 0
    accum = a.global_batch // a.micro
    log = open(os.path.join(a.run_dir, "train_log.txt"), "a")
    say = lambda *x: (print(*x, flush=True), log.write(" ".join(map(str, x)) + "\n"), log.flush())
    torch.backends.cudnn.benchmark = True

    from kitti.utils import get_meter_per_pixel
    mpp = float(get_meter_per_pixel(scale=1))
    model, init_epoch = build_model(a.init, a.arm, mpp); model = model.to(device)
    new_names = [n for n, _ in model.named_parameters() if n.startswith("head.")]
    n_new = sum(p.numel() for n, p in model.named_parameters() if n in new_names)
    assert n_new <= 1_000_000, n_new
    split = json.load(open(a.split_json))
    ds = load_train_data(batch_size=a.micro, file_path=os.path.join(a.root, "train_files.txt"), shuffle=True,
                         use_augmentation=True, root=a.root, num_workers=0).dataset
    ds.file_name = [n for n in ds.file_name if n[11:37] in set(split["source_train_drives"])]
    N = len(ds.file_name); steps_ep = math.ceil(N / a.global_batch)
    pds = None
    if temporal:
        rows = list(csv.DictReader(open(a.pairs_csv)))
        rows = [r for r in rows if r["drive"] in set(split["source_train_drives"])]
        pds = PairDataset(a.root, rows, ds.satmap_transform, ds.grdimage_transform, mpp, seed=a.seed)
    total_steps = steps_ep * a.epochs
    groups = {}
    for n, p in model.named_parameters():
        kind_lr = "new" if n in new_names else "pre"
        groups.setdefault((kind_lr, p.ndim > 1), []).append(p)
    base_lr = {"pre": 1e-5, "new": 1e-4}
    opt = torch.optim.AdamW([{"params": ps, "lr": base_lr[k], "base_lr": base_lr[k], "weight_decay": 1e-4 if d else 0.0}
                             for (k, d), ps in groups.items()], betas=(0.9, 0.999), eps=1e-8)
    sv_loader = load_test1_data(batch_size=32, root=a.root, file_path=a.source_val_file, num_workers=a.num_workers)
    if a.eval_limit:
        sv_loader.dataset.file_name = sv_loader.dataset.file_name[: a.eval_limit]
    cfg = {**vars(a), "kind": kind, "temporal": temporal, "accum": accum, "n_source_train": N, "steps_per_epoch": steps_ep,
           "new_params": n_new, "total_params": sum(p.numel() for p in model.parameters()), "init_epoch": init_epoch,
           "n_pairs_pool": len(pds) if pds else 0, "mpp": mpp, "grid_origin": model.grid_origin,
           "image_budget": "A0/A1: all steps single (80 imgs); A2/A3: even steps 80 singles (first half of the per-epoch "
                           "permutation), odd steps 40 pairs = 80 imgs; images per epoch identical across arms",
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "precision": "fp32"}
    json.dump(cfg, open(os.path.join(a.run_dir, "config.json"), "w"), indent=2, default=str)
    say(f"{a.arm} ({kind}{'+temporal' if temporal else ''}): N {N}, steps/epoch {steps_ep}, accum {accum}x{a.micro}, "
        f"new params {n_new:,}, pairs {len(pds) if pds else 0}")

    # ---------------- pre-training checks (real batches; the global seed is reset afterwards) ----------------
    chk_single = next(iter(DataLoader(torch.utils.data.Subset(ds, list(range(4))), batch_size=4, num_workers=0)))
    chk_pair = next(iter(DataLoader(torch.utils.data.Subset(pds, list(range(2))), batch_size=2, num_workers=0))) if temporal else None
    run_checks(model, a.arm, chk_single, chk_pair, a.run_dir, device)
    say("checks passed")

    from eval_d import predict_split, errors_m
    set_seed(a.seed); random.seed(a.seed)
    step = 0; jl = open(os.path.join(a.run_dir, "train_log.jsonl"), "a"); sel = open(os.path.join(a.run_dir, "selection_log.jsonl"), "a")
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        perm = np.random.default_rng([a.seed, ep]).permutation(N)
        n_single_steps = steps_ep if not temporal else (steps_ep + 1) // 2
        n_pair_steps = 0 if not temporal else steps_ep // 2
        singles = perm[: n_single_steps * a.global_batch] if temporal else perm
        s_micro = [singles[i:i + a.micro].tolist() for i in range(0, len(singles), a.micro)]
        g = torch.Generator().manual_seed(a.seed * 1000 + ep)
        s_iter = iter(DataLoader(ds, batch_sampler=s_micro, num_workers=a.num_workers, pin_memory=True, generator=g))
        if temporal:
            pds.epoch = ep
            need = n_pair_steps * a.global_batch // 2
            pp = np.random.default_rng([a.seed, ep, 7]).choice(len(pds), size=need, replace=len(pds) < need)
            p_micro = [pp[i:i + a.micro // 2].tolist() for i in range(0, len(pp), a.micro // 2)]
            p_iter = iter(DataLoader(pds, batch_sampler=p_micro, num_workers=a.num_workers, pin_memory=True, generator=g))
        sums = {}; n_imgs = 0; durs = []
        for st in range(steps_ep):
            t_step = time.time()
            is_pair = temporal and st % 2 == 1
            lam_t = 0.5 * min(1.0, step / steps_ep)
            c = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total_steps))
            for gr in opt.param_groups:
                gr["lr"] = gr["base_lr"] * c
            opt.zero_grad(set_to_none=True)
            batches = []
            for _ in range(accum):
                try:
                    batches.append(next(p_iter if is_pair else s_iter))
                except StopIteration:
                    break
            if not batches:
                continue
            step_imgs = sum((2 * b[0].shape[0]) if is_pair else b[0].shape[0] for b in batches)
            for b in batches:
                if is_pair:
                    sat, gi_, gj_, gi, gj = (x.to(device, non_blocking=True) for x in b[:5]); B = sat.shape[0]
                    loss, comp, p = forward_loss(model, kind, torch.cat((sat, sat)), torch.cat((gi_, gj_)), torch.cat((gi, gj)))
                    lt = temporal_loss(p[:B], p[B:], gi * 20, gj * 20)
                    tot = loss + lam_t * lt; comp = {**comp, "frame": float(loss), "Lt": float(lt)}; ni = 2 * B
                else:
                    sat, _k, grd, xs, ys = (x.to(device, non_blocking=True) if torch.is_tensor(x) else x for x in b[:5])
                    gt = torch.cat((xs, ys), 1)
                    tot, comp, _ = forward_loss(model, kind, sat, grd, gt); comp = {**comp, "frame": float(tot)}; ni = sat.shape[0]
                (tot * ni / step_imgs).backward()
                for k_, v in comp.items():
                    key = ("pair_" if is_pair else "single_") + k_
                    sums[key] = sums.get(key, 0.0) + v * ni
                    sums[key + "_n"] = sums.get(key + "_n", 0) + ni
                n_imgs += ni
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
            opt.step(); step += 1
            torch.cuda.synchronize(); durs.append(time.time() - t_step)
            if a.max_steps and step >= a.max_steps:
                break
        dt = time.time() - t0
        rec = {"epoch": ep + 1, **{k: sums[k] / sums[k + "_n"] for k in sums if not k.endswith("_n")}, "images": n_imgs,
               "sec": dt, "sec_per_step": dt / max(1, min(steps_ep, a.max_steps or steps_ep)),
               "sec_per_step_steady": float(np.median(durs[5:])) if len(durs) > 5 else None,
               "step_time_quantiles": [float(x) for x in np.percentile(durs, [0, 25, 50, 75, 100])] if durs else None, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
               "lr_factor": c, "lambda_t": lam_t if temporal else None}
        jl.write(json.dumps(rec) + "\n"); jl.flush()
        say(f"{a.arm} ep {ep + 1}/{a.epochs} " + " ".join(f"{k} {v:.4f}" for k, v in rec.items() if isinstance(v, float) and k not in ("sec", "sec_per_step", "peak_mem_gb", "lr_factor"))
            + f" | {dt:.0f}s {rec['peak_mem_gb']:.1f}GB imgs {n_imgs}")
        last = (ep + 1 == a.epochs) or (a.max_steps and step >= a.max_steps)
        if (ep + 1) % 5 == 0 or last:
            path = os.path.join(a.run_dir, f"ep{ep + 1:02d}.pth")
            torch.save({"model": model.state_dict(), "arm": a.arm, "epoch": ep + 1, "kind": kind}, path)
            r = predict_split(model, kind, sv_loader, device)
            tot_e, lat_e, lon_e = errors_m(r["pred_main"], r["gt_m"], r["theta"])
            s = {"epoch": ep + 1, "ckpt": path, "source_val_mean2d": float(tot_e.mean()), "source_val_lon_mae": float(lon_e.mean()),
                 "source_val_lat_mae": float(lat_e.mean()), "n": int(len(tot_e))}
            sel.write(json.dumps(s) + "\n"); sel.flush(); say("  selection:", s)
        if a.max_steps and step >= a.max_steps:
            break
    open(os.path.join(a.run_dir, "DONE"), "w").write("ok")


if __name__ == "__main__":
    main()
