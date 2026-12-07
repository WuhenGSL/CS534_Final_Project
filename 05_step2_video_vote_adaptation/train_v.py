#!/usr/bin/env python3
"""V1 training: stage A (anisotropic head warm-up on source_train) and stage C (curriculum self-distillation round).

  python train_v.py --stage A --run-dir OUT/stageA/run --epochs 10
  python train_v.py --stage C --protocol P1 --round 0 --run-dir OUT/stageC/P1/r0 --init <ckpt> --kind aniso|orig
  python train_v.py --stage A --mode tp ...   (smoke: GPU-only / loader-only / combined throughput, §3.1)

Data (Tier 0 exact caches; the official op sequence and transforms, per-sample seeding):
  source item ("s", i, ep, pos): tile cache -> official crop with (gsx, gsy, theta) ~ U(-1,1) drawn from the item's own
     seed -> official augment transforms (ColorJitter / grayscale / posterize / blur; torch RNG seeded per item);
     label = official generate_correlation_GTXY.
  target item ("t", row, ep, pos): the frame's FIXED crop (Tier-1 cache; the Stage-B crop, its "GPS prior") jittered by
     a translation t ~ U(-5, 5)^2 m and a rotation d ~ U(-5, 5) deg (PIL affine bilinear + rotate, like the official
     ops), label = R_d (p0 + n + t) with p0 = fused position in the fixed crop (curriculum file), n ~ N(0, smoothing
     sigma^2) (anisotropic label smoothing, re-drawn per epoch); redrawn (<= 20 tries) until |label| <= 23 m.
     The target item never sees ground truth, tiles or the perturbation of its crop.
Steps: stage A = 80 source images (4 micro-batches of 20). Stage C = 40 source + 40 target; EVERY micro-batch is
  10 source + 10 target (BatchNorm statistics mixed). BatchNorm in training mode as in D1/T1 (model.train()).
Loss: per-sample NLL (aniso: 2-D Gaussian in metres; orig fallback: official loss), 4 random starts / image;
  stage C: (sum_source nll + sum_target w_i nll) / images in the step. AdamW (wd 1e-4 on ndim > 1),
  lr 1e-4 head (decoder_r, decoder_theta, coord_proj) / 1e-5 rest, per-step cosine to 0.1x within the stage (A) or
  round (C; fresh optimiser per round), clip 1.0, FP32, global re-seed per optimiser step.
Resume: resume.pt (weights_only-loadable) + resume_rng.pt, every epoch and every <= 25 min; KILL_AT_STEP=N exits 75.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from v_common import (LOCAL, OUT, SEED, SMOKE, Heartbeat, M, StepTimer, atomic_copy, atomic_npz, atomic_torch_save, atomic_write_json,
                      code_hash, eval_mode, fail, log, official_errors, read_json, rng_state, seed_everything, sub_seed,
                      set_rng_state, set_torch_flags, sha256_file)
from v_cache import SHAPES, cache_path
from v_frames import load_frames, official_label_m

_D = os.path.dirname(os.path.abspath(__file__))
CHASH = code_hash(__file__, *(os.path.join(_D, f) for f in ("aniso_head.py", "gpu_aug.py", "v_cache.py", "teachers_infer.py",
                                                             "axis_head.py", "axis_infer.py")))
RUN_KEYS = ("stage", "protocol", "round", "kind", "init", "curriculum", "epochs", "ckpt_every", "max_steps", "micro",
            "sel_splits", "eval_limit", "stop_ref", "no_stop_rule", "src_distill", "distill_gt_w", "lr_head", "lr_rest",
            "steps_per_round", "ckpt_per_round", "freeze_backbone", "active_round", "exclude_keys", "x_max", "bin_m",
            "source_stream", "source_offset")
STAGE_CODE = {"A": 1, "C": 2}
JIT_T, JIT_DEG, TRIES = 5.0, 5.0, 20
DEV = "cuda"


def _mpp():
    from kitti.utils import get_meter_per_pixel
    return float(get_meter_per_pixel(scale=1))


def official_tfs(augment=True):
    from kitti import data as kd, utils as ku
    side = ku.get_process_satmap_sidelength()
    return kd._build_transform((side, side), augment), kd._build_transform((256, 1024), augment)


def rot_deg(d, deg):
    """PIL counter-clockwise rotation by deg of a crop-frame vector (x right, y down) = pairs.rot_theta."""
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([d[0] * c + d[1] * s, -d[0] * s + d[1] * c])


def jitter_image(img, t_m, deg, mpp):
    """Content moved by t (metres, crop frame), then rotated by deg about the centre (PIL default resample = nearest,
    as the official rotate calls)."""
    sh = img.transform(img.size, Image.AFFINE, (1, 0, -t_m[0] / mpp, 0, 1, -t_m[1] / mpp), resample=Image.BILINEAR)
    return sh.rotate(deg)


class MixSet(Dataset):
    def __init__(self, stage, round_k=0, curriculum=None, use_cache=True, augment=True, kind="aniso", exclude=None):
        self.stage, self.round_k, self.use_cache, self.augment = stage, round_k, use_cache, augment
        # V1c (kind 'axis'): the longitudinal label is NOT sampled (soft target of width s_lon = fused smoothing sigma
        # instead); the same normal draw is made and multiplied by 0, so the RNG stream equals the V1b one.
        self.kind = kind
        self.exclude = exclude          # V1c P1-H: held-out frame names; a target item from this set raises
        self.mpp = _mpp(); self.P = 20.0 / self.mpp
        self.sat_tf, self.grd_tf = official_tfs(augment)
        fs = load_frames("strain"); self.s_key, self.s_h = fs["key"], fs["h"]; self.n_s = len(self.s_key)
        self.C = curriculum
        if curriculum is not None:
            ft = load_frames("test2"); self.n_t_all = len(ft["key"])
            # target rows carry ONLY: cache row index, fused label p0, smoothing sigma, weight (no GT, no perturbation)
            self.t_row, self.t_p0, self.t_sig, self.t_w = curriculum["idx"], curriculum["p0"], curriculum["smooth_sigma"], curriculum["w"]
            self.t_key = curriculum["key"]
            if exclude:
                bad = sorted(set(map(str, self.t_key)) & exclude)
                if bad:
                    raise RuntimeError(f"hold-out isolation: {len(bad)} held-out frames in the curriculum, e.g. {bad[:3]}")
        self.mm = None

    def _open(self):
        o = lambda k, sp, n: np.memmap(cache_path(k, sp), dtype=np.uint8, mode="r", shape=(n, *SHAPES[k]))
        self.mm = {"tile": o("tile", "strain", self.n_s), "g_s": o("ground", "strain", self.n_s)}
        if self.C is not None:
            self.mm["crop_t"] = o("crop", "test2", self.n_t_all); self.mm["g_t"] = o("ground", "test2", self.n_t_all)

    def _png(self, key, kind):
        from v_cache import render
        return render(kind, key)

    def __getitem__(self, item):
        if self.mm is None and self.use_cache:
            self._open()
        kind, i, ep, pos = item
        # V1d: source items of the run-global source stream carry ep >= GLOBAL_EP and are seeded independently of the
        # round, so every arm sees the same source items with the same augmentation at the same global step
        rk = 0 if (kind == "s" and ep >= GLOBAL_EP) else self.round_k
        seed_everything(SEED, STAGE_CODE[self.stage], rk, ep, 1 if kind == "s" else 2, pos)
        from gpu_aug import draw_params
        u8 = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).contiguous()
        if kind == "s":
            from v_cache import official_ops
            key = str(self.s_key[i])
            tile = self.mm["tile"][i] if self.use_cache else self._png(key, "tile")
            grd = np.array(self.mm["g_s"][i]) if self.use_cache else self._png(key, "ground")
            # official SatGrdDataset.__getitem__ RNG order: ground transform (torch RNG) -> np.random shift x, shift y,
            # theta -> satellite transform (torch RNG). Same order here: equal seeds give identical geometry and
            # identical photometric parameters (applied on the GPU, Tier 2).
            p_grd = draw_params(self.grd_tf) if self.augment else torch.zeros(10, dtype=torch.float64)
            gsx = np.random.uniform(-1, 1); gsy = np.random.uniform(-1, 1); th = np.random.uniform(-1, 1)
            sat = official_ops(Image.fromarray(np.asarray(tile)), float(self.s_h[i]), gsx, gsy, th)
            p_sat = draw_params(self.sat_tf) if self.augment else torch.zeros(10, dtype=torch.float64)
            cos = np.cos(th * 10.0 / 180 * np.pi); sin = np.sin(th * 10.0 / 180 * np.pi)   # generate_correlation_GTXY
            lab = np.array([-gsx * cos + gsy * sin, gsx * sin + gsy * cos]); w = 1.0
            s_lon = 1.0                                    # V1c: fixed soft-target width for source GT (m)
        else:
            key = str(self.t_key[i]); row = int(self.t_row[i])
            if self.exclude and key in self.exclude:
                raise RuntimeError(f"hold-out isolation: held-out frame {key} requested as a target item")
            crop = Image.fromarray(np.array(self.mm["crop_t"][row])); grd = np.array(self.mm["g_t"][row])
            nz = np.random.normal(0.0, 1.0, 2)
            p = self.t_p0[i] + nz * (self.t_sig[i] * np.array([0.0, 1.0]) if self.kind == "axis" else self.t_sig[i])
            s_lon = float(self.t_sig[i][0])
            ok = False
            for _ in range(TRIES):
                t = np.random.uniform(-JIT_T, JIT_T, 2); d = float(np.random.uniform(-JIT_DEG, JIT_DEG))
                lab_m = rot_deg(p + t, d)
                if np.abs(lab_m).max() <= 23.0:
                    ok = True; break
            if not ok:
                t, d = np.zeros(2), 0.0; lab_m = np.clip(p, -23.0, 23.0)
            sat = jitter_image(crop, t, d, self.mpp)
            lab = lab_m / M; w = float(self.t_w[i])
            p_sat = draw_params(self.sat_tf) if self.augment else torch.zeros(10, dtype=torch.float64)
            p_grd = draw_params(self.grd_tf) if self.augment else torch.zeros(10, dtype=torch.float64)
        return {"sat": u8(np.array(sat)), "grd": u8(grd), "p_sat": p_sat, "p_grd": p_grd,
                "gt": torch.tensor(lab, dtype=torch.float32), "w": torch.tensor(w, dtype=torch.float32),
                "s": torch.tensor(s_lon, dtype=torch.float32),
                "tgt": torch.tensor(kind == "t"), "key": key}

    def __len__(self):
        return 1 << 30


# ---------------------------------------------------------------- plans (deterministic from seed, stage, round, epoch)
GLOBAL_EP = 100000


def global_source(g, n_s):
    """V1d: the 40 source items of global stage-C step g (independent of round / epoch / target set)."""
    out = []
    for j in range(40):
        pos = g * 40 + j; cyc = pos // n_s
        perm = _gperm(cyc, n_s)
        out.append(("s", int(perm[pos % n_s]), GLOBAL_EP + cyc, pos))
    return out


_GP = {}


def _gperm(cyc, n_s):
    if (cyc, n_s) not in _GP:
        _GP[(cyc, n_s)] = np.random.default_rng([SEED, 3, 9999, cyc]).permutation(n_s)
    return _GP[(cyc, n_s)]


def rewrite_source(plans, n_s, g0):
    """Replace the source items of every step (in order) by the global stream starting at global step g0; target items
    and the micro-batch layout (10 source + 10 target) are unchanged."""
    g = g0
    for ep_steps in plans:
        for mics in ep_steps:
            src = iter(global_source(g, n_s))
            for m in mics:
                for k, it in enumerate(m):
                    if it[0] == "s":
                        m[k] = next(src)
            g += 1
    return g


def step_src_digest(mics):
    h = hashlib.sha1(); h.update(repr([(it[1], it[3]) for m in mics for it in m if it[0] == "s"]).encode())
    return h.hexdigest()[:12]


def plan_epoch(stage, ep, n_s, micro, round_k=0, active=None):
    """List of steps; step = list of micro-batches; micro = list of items (kind, i, ep, pos)."""
    steps = []
    if stage == "A":
        perm = np.random.default_rng([SEED, 1, ep]).permutation(n_s)
        for s in range(math.ceil(n_s / 80)):          # last step filled by wrapping: every micro-batch has the same shape
            its = [("s", int(perm[j % n_s]), ep, j) for j in range(s * 80, (s + 1) * 80)]
            steps.append([its[k:k + micro] for k in range(0, len(its), micro)])
        return steps
    pt = np.random.default_rng([SEED, 2, round_k, ep]).permutation(len(active))
    ps = np.random.default_rng([SEED, 3, round_k, ep]).permutation(n_s)
    half = micro // 2
    for s in range(math.ceil(len(active) / 40)):
        tg = [("t", int(active[pt[j % len(active)]]), ep, j) for j in range(s * 40, (s + 1) * 40)]   # wrap: full micro-batches
        sr = [("s", int(ps[(s * 40 + j) % n_s]), ep, s * 40 + j) for j in range(40)]
        mic = []
        for k in range(0, 40, half):
            m = sr[k:k + half] + tg[k:k + half]
            if m:
                mic.append(m)
        steps.append(mic)
    return steps


def digest(b):
    h = hashlib.sha1(); h.update("|".join(b["key"]).encode()); h.update(np.round(b["gt"].numpy(), 4).tobytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- model / optimiser
def build(init, kind, reinit, lr_head=1e-4, lr_rest=1e-5, freeze_backbone=False, x_max=None, bin_m=None):
    if kind == "axis":
        from axis_head import build_axis, head_param_names
        m, ep = build_axis(init, heads_init=True, x_max=x_max, bin_m=bin_m)
        if freeze_backbone:
            m.set_freeze_backbone(True)
    else:
        from aniso_head import build_student, head_param_names
        m, ep = build_student(init, kind, reinit=reinit)
    m = m.to(DEV)
    heads = head_param_names(m)
    groups = {}
    for n, p in m.named_parameters():
        if not p.requires_grad:              # V1c: frozen official polar decoder / frozen backbone (heads-only warm-up)
            continue
        groups.setdefault(("head" if n in heads else "rest", p.ndim > 1), []).append(p)
    lr = {"head": lr_head, "rest": lr_rest}
    opt = torch.optim.AdamW([{"params": ps, "lr": lr[k], "base_lr": lr[k], "weight_decay": 1e-4 if d else 0.0}
                             for (k, d), ps in sorted(groups.items())], betas=(0.9, 0.999), eps=1e-8)
    return m, opt, {"n_head_params": int(sum(p.numel() for n, p in m.named_parameters() if n in heads)),
                    "n_params": int(sum(p.numel() for p in m.parameters())), "init_epoch": ep,
                    "n_trainable": int(sum(p.numel() for p in m.parameters() if p.requires_grad))}


def distill_targets(frozen, sat, grd, seed):
    """V1b: IRS (a0.5, N10, R5; the official inference) mean of the FROZEN stage-A model on the same augmented inputs."""
    from aniso_head import irs
    with torch.no_grad():
        assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
        q, _, _ = irs(frozen, frozen.encode(sat, grd), seed=seed)
        return q.mean(1)


def step_loss(model, b, n_imgs, distill=None):
    """distill = (frozen stage-A model, IRS seed, GT weight): source items use NLL(target = frozen stage-A mean)
    + gt_w * NLL(GT) (V1b, arm C1); targets unchanged. distill None = V1-main loss (GT NLL on source)."""
    from gpu_aug import apply
    sat = apply(b["sat"].to(DEV, non_blocking=True), b["p_sat"]); grd = apply(b["grd"].to(DEV, non_blocking=True), b["p_grd"])
    gt = b["gt"].to(DEV); w = b["w"].to(DEV); tg = b["tgt"].to(DEV)
    f = model.encode(sat, grd)
    if model.kind == "axis":                 # V1c: absolute heads, one loss term per image (4 starts would be identical)
        from axis_head import axis_loss
        per, parts = axis_loss(model, f, gt, b["s"].to(DEV))
        loss = (per * w).sum() / n_imgs
        pd = per.detach()
        return loss, {"src_sum": float(pd[~tg].sum()), "src_n": int((~tg).sum()), "tgt_sum": float((pd * w)[tg].sum()),
                      "tgt_n": int(tg.sum()), "tgt_w": float(w[tg].sum()), "clip_n": int(parts["clipped"].sum()),
                      "lat_sum": float(parts["lat"].sum()), "ce_sum": float(parts["ce"].sum()), "l1_sum": float(parts["l1"].sum())}
    from aniso_head import per_sample_loss
    per = per_sample_loss(model, f, gt)
    if distill is not None and bool((~tg).any()):
        frozen, seed, gt_w = distill
        src = ~tg
        p_a = distill_targets(frozen, sat[src], grd[src], seed)
        per_src = per_sample_loss(model, f[src], p_a) + gt_w * per[src]
        per = per.clone(); per[src] = per_src
    loss = (per * w).sum() / n_imgs
    pd = per.detach()
    return loss, {"src_sum": float(pd[~tg].sum()), "src_n": int((~tg).sum()), "tgt_sum": float((pd * w)[tg].sum()),
                  "tgt_n": int(tg.sum()), "tgt_w": float(w[tg].sum())}


# ---------------------------------------------------------------- selection evaluation (Tier-1 caches, seed 0)
def eval_labels(split):
    from v_frames import load_gt
    load_gt(split, "eval")                    # guard: raises under V1_HIDE_GT=1
    fr = load_frames(split)
    return official_label_m(fr["gsx"], fr["gsy"], fr["theta"]), fr["theta"], fr["drive"]


def select_eval(model, splits, limit=0, preds=None):
    """Seed-0 IRS evaluation (top-level keys, as V1 / V1b) + the single-step N1 numbers under "n1" (V1c main protocol);
    preds (dict) collects per-sample predictions when given (V1b / V1c per-checkpoint files)."""
    from teachers_infer import run_pass
    out = {}
    for sp in splits:
        n = len(load_frames(sp)["key"]); idx = np.arange(n) if not limit else np.linspace(0, n - 1, min(limit, n)).astype(int)
        if model.kind == "axis":
            from axis_infer import run_pass_axis
            r_, st = run_pass_axis(model, sp, idx, seeds=(0,))
            res = {"m": r_}
        else:
            res, st = run_pass({"m": (model, model.kind)}, sp, idx, seeds=(0,))
        gt, th, _ = eval_labels(sp)
        tot, lat, lon = official_errors(res["m"]["pred"], gt[idx], th[idx])
        out[sp] = {"mean2d": float(tot.mean()), "lon_mae": float(lon.mean()), "lat_mae": float(lat.mean()), "n": int(len(idx)),
                   "lon_r5": float((lon <= 5).mean() * 100), "r5": float((tot <= 5).mean() * 100), "sec": st["total_s"]}
        t1, la1, lo1 = official_errors(res["m"]["n1"], gt[idx], th[idx])
        out[sp]["n1"] = {"mean2d": float(t1.mean()), "lon_mae": float(lo1.mean()), "lat_mae": float(la1.mean()),
                         "lon_r5": float((lo1 <= 5).mean() * 100), "r5": float((t1 <= 5).mean() * 100)}
        if model.kind == "axis":
            # V1c main protocol: N1 for the absolute heads, IRS a0.5 N10 R5 (seed 0 here) for the conditioned heads;
            # sigma / multimodality are those of the main estimate
            from v_common import spearman
            sg = res["m"]["sig"]
            mk = "n1" if not getattr(model, "cond", False) else "pred"
            tm, lam, lom = official_errors(res["m"][mk], gt[idx], th[idx])
            out[sp]["main"] = {"protocol": "N1" if mk == "n1" else "N10R5", "mean2d": float(tm.mean()), "lon_mae": float(lom.mean()),
                               "lat_mae": float(lam.mean()), "lon_r5": float((lom <= 5).mean() * 100), "r5": float((tm <= 5).mean() * 100),
                               "spearman_sig_lon": spearman(sg[:, 0], lom), "spearman_sig_lat": spearman(sg[:, 1], lam),
                               "coverage_lon_1sigma": float((lom <= sg[:, 0]).mean()), "coverage_lon_2sigma": float((lom <= 2 * sg[:, 0]).mean()),
                               "coverage_lat_1sigma": float((lam <= sg[:, 1]).mean()), "median_sig_lon": float(np.median(sg[:, 0])),
                               "multimodal_frac": float(res["m"]["multimodal"].mean()),
                               "irs_minus_n1_mean_abs_m": float(np.linalg.norm(res["m"]["pred"] - res["m"]["n1"], axis=1).mean())}
            out[sp]["n1"].update({k: out[sp]["main"][k] for k in ("spearman_sig_lon", "coverage_lon_1sigma")} if mk == "n1" else {})
        if model.kind in ("aniso", "axis"):
            from v_common import spearman
            out[sp]["spearman_sig_lon"] = spearman(res["m"]["sig"][:, 0], lon)
            out[sp]["coverage_lon_1sigma"] = float((lon <= res["m"]["sig"][:, 0]).mean())
            out[sp]["coverage_lon_2sigma"] = float((lon <= 2 * res["m"]["sig"][:, 0]).mean())
        if preds is not None:
            preds[f"{sp}_idx"] = idx; preds[f"{sp}_pred"] = res["m"]["pred"]; preds[f"{sp}_n1"] = res["m"]["n1"]
            for k_ in ("sig", "second_mode_ratio", "entropy", "argmax_m"):
                if k_ in res["m"]:
                    preds[f"{sp}_{k_}"] = res["m"][k_]
    return out


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "C"], required=True)
    ap.add_argument("--mode", choices=["train", "tp"], default="train")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--init", default=os.environ.get("BEST_CKPT"))
    ap.add_argument("--kind", default="aniso", choices=["aniso", "orig", "axis"])
    ap.add_argument("--freeze-backbone", action="store_true", help="V1c: heads-only warm-up (axis)")
    ap.add_argument("--active-round", type=int, default=-1, help="V1c: curriculum fraction index (rounds >= 4 reuse 100 %%)")
    ap.add_argument("--exclude-keys", default=None, help="V1c P1-H: file with held-out frame names (isolation asserted)")
    ap.add_argument("--x-max", type=float, default=None); ap.add_argument("--bin-m", type=float, default=None)
    ap.add_argument("--protocol", default="P1"); ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--curriculum", default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=1)
    ap.add_argument("--micro", type=int, default=int(os.environ.get("MICRO", 20)))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("TRAIN_WORKERS", 10)))
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--sel-splits", default="sval")
    ap.add_argument("--stop-ref", default=None, help="json with reference sval/test1 2D means (stage C stop rule)")
    ap.add_argument("--no-stop-rule", action="store_true", help="V1b: log the stop-rule degradation, never stop")
    ap.add_argument("--src-distill", default=None, help="V1b C1: frozen stage-A checkpoint for source distillation")
    ap.add_argument("--distill-gt-w", type=float, default=0.5)
    ap.add_argument("--lr-head", type=float, default=1e-4); ap.add_argument("--lr-rest", type=float, default=1e-5)
    ap.add_argument("--steps-per-round", type=int, default=0, help="V1b P2: optimiser steps of this round (cycles the active set)")
    ap.add_argument("--source-stream", default="epoch", choices=["epoch", "global"],
                    help="V1d: 'global' = run-global seeded source stream (identical across arms at equal global step)")
    ap.add_argument("--source-offset", type=int, default=-1, help="V1d: global step of this round's first step (-1 = sum of "
                    "total_steps of the sibling rounds r0..r(k-1))")
    ap.add_argument("--ckpt-per-round", type=int, default=3, help="with --steps-per-round: checkpoints per round")
    a = ap.parse_args()
    cli = dict(vars(a))                     # as given on the command line (a.epochs / a.ckpt_every may be derived below)
    set_torch_flags()
    rd = Path(a.run_dir); rd.mkdir(parents=True, exist_ok=True); LOCAL.mkdir(parents=True, exist_ok=True)
    if a.mode == "train":
        old = read_json(rd / "config.json")
        if old is not None and (old.get("code") != CHASH or any(old.get(k) != cli.get(k) for k in RUN_KEYS)):
            n = 0
            for f in rd.iterdir():
                if f.is_file():
                    f.unlink(); n += 1
            log(f"{rd}: code or settings changed since the last run -> {n} old files removed, training restarts")
        elif (rd / "DONE").exists():
            log(f"{rd}: DONE"); return 0
    assert a.micro % 2 == 0 and 80 % a.micro == 0
    reinit = a.stage == "A" and a.kind == "aniso"
    model, opt, info = build(a.init, a.kind, reinit, a.lr_head, a.lr_rest, a.freeze_backbone, a.x_max, a.bin_m)
    if a.kind == "axis":
        from axis_head import geometry
        info["axis_geometry"] = geometry(model)
    excl = None
    if a.exclude_keys:
        excl = {l.strip() for l in open(a.exclude_keys) if l.strip()}
        info["n_exclude_keys"] = len(excl)
    frozen = None; frozen_sha = None
    if a.src_distill:
        from aniso_head import build_student
        frozen, _ = build_student(a.src_distill, "aniso", reinit=False)
        frozen = frozen.to(DEV).eval()
        for p_ in frozen.parameters():
            p_.requires_grad_(False)
        frozen_sha = _state_sha(frozen)
    C = None; active = None
    if a.stage == "C":
        from curriculum import active as act_rows
        z = np.load(a.curriculum, allow_pickle=False); C = {k: z[k] for k in z.files}
        active = act_rows(C, a.round if a.active_round < 0 else a.active_round)
        if len(active) == 0:
            fail("curriculum", f"round {a.round}: no active target frames")
    ds = MixSet(a.stage, a.round, C, kind=a.kind, exclude=excl)
    n_s = ds.n_s
    if a.steps_per_round:
        # V1b: a round = a fixed number of optimiser steps; epochs over the active set are cycled and the flat step list is
        # cut into ckpt_per_round segments (each segment ends with a checkpoint). Items keep their epoch index (seeding).
        flat, e = [], 0
        while len(flat) < a.steps_per_round:
            flat += plan_epoch(a.stage, e, n_s, a.micro, a.round, active); e += 1
        flat = flat[:a.steps_per_round]
        cuts = np.linspace(0, len(flat), a.ckpt_per_round + 1).round().astype(int)
        plans = [flat[cuts[k]:cuts[k + 1]] for k in range(a.ckpt_per_round)]
        a.epochs, a.ckpt_every = len(plans), 1
        n_target_epochs = e
    else:
        plans = [plan_epoch(a.stage, e, n_s, a.micro, a.round, active) for e in range(a.epochs)]
        n_target_epochs = a.epochs
    src_info = None
    if a.stage == "C" and a.source_stream == "global":
        g0 = a.source_offset
        if g0 < 0:
            g0 = 0
            for r in range(a.round):
                c_ = read_json(rd.parent / f"r{r}" / "config.json")
                if c_ is None:
                    fail("source_offset", f"{rd.parent}/r{r}/config.json missing (needed for the global source stream)")
                g0 += int(c_["total_steps"])
        g1 = rewrite_source(plans, n_s, g0)
        src_info = {"stream": "global", "first_global_step": g0, "end_global_step": g1}
    steps_ep = [len(p) for p in plans]; total = sum(steps_ep)
    cfg = {**cli, **info, "derived_epochs": a.epochs, "derived_ckpt_every": a.ckpt_every, "n_source": n_s, "n_active_target": None if active is None else int(len(active)),
           "steps_per_epoch": steps_ep, "total_steps": total, "code": CHASH, "smoke": SMOKE,
           "target_epochs_cycled": n_target_epochs, "frozen_stageA_sha": frozen_sha,
           "source_loss": (f"NLL(frozen stage-A IRS mean) + {a.distill_gt_w} x NLL(GT)" if a.src_distill else "NLL(GT)"),
           "bn_mode": "training mode (batch statistics + running-stat updates), as D1/T1",
           "micro_composition": "A: 20 source; C: 10 source + 10 target per micro-batch", "source_stream_info": src_info,
           "src_digests_sha": hashlib.sha1("".join(step_src_digest(m) for p in plans for m in p).encode()).hexdigest()[:16]}
    if a.kind == "axis":
        cfg["backbone_sha_start"] = _state_sha_prefix(model, exclude=model.head_prefixes)
        if not (rd / "backbone_keys_start.json").exists():
            atomic_write_json(rd / "backbone_keys_start.json", _key_hashes(model, exclude=model.head_prefixes))
    atomic_write_json(rd / "config.json", cfg)
    if a.mode == "tp":
        return throughput(model, opt, ds, plans, a, rd, frozen)

    # ------------------------------------------------ resume
    start_ep, start_st, gstep, hist = 0, 0, 0, []
    res_p = rd / "resume.pt"; rng_p = rd / "resume_rng.pt"
    if res_p.exists():
        st = torch.load(res_p, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        start_ep, start_st, gstep = int(st["epoch"]), int(st["step_in_epoch"]), int(st["global_step"])
        if rng_p.exists():
            set_rng_state(torch.load(rng_p, map_location="cpu", weights_only=False))
        hist = read_json(rd / "digests.json", [])[:gstep]
        log(f"resume {rd.name}: epoch {start_ep} step {start_st} (global {gstep})")
    from v_common import record_session
    record_session(f"train_{a.stage}_{rd.name}")

    def save_resume(ep, st_in):
        atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "step_in_epoch": st_in,
                           "global_step": gstep}, res_p)
        atomic_torch_save(rng_state(), rng_p)
        atomic_write_json(rd / "digests.json", hist)

    kill_at = int(os.environ.get("KILL_AT_STEP", 0))
    sel_log = rd / "selection_log.jsonl"
    timer = StepTimer(); t_save = time.time(); jl = open(LOCAL / f"trainlog_{rd.parent.name}_{rd.name}.jsonl", "a")
    stop_ref = read_json(a.stop_ref) if a.stop_ref else None
    stopped = None; ep = start_ep - 1
    with Heartbeat(f"train_{a.stage}_{rd.name}", gpu_stage=True) as hb:
        for ep in range(start_ep, a.epochs):
            model.train()
            first = start_st if ep == start_ep else 0
            micros = [m for s in plans[ep][first:] for m in s]
            if micros:
                g = torch.Generator(); g.manual_seed(SEED * 1000 + ep)
                hide = a.stage == "C" and a.workers > 0
                if hide:      # the data workers (target items) run with ground truth unreadable (load_gt raises)
                    os.environ["V1_HIDE_GT"] = "1"
                try:
                    it = iter(DataLoader(ds, batch_sampler=micros, num_workers=a.workers, pin_memory=True,
                                         prefetch_factor=a.prefetch if a.workers else None, generator=g))
                finally:
                    if hide:
                        os.environ.pop("V1_HIDE_GT", None)
            sums = {}
            for st_i in range(first, steps_ep[ep]):
                t_step = time.time(); wait = 0.0
                c = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * gstep / max(total, 1)))
                for gr in opt.param_groups:
                    gr["lr"] = gr["base_lr"] * c
                seed_everything(SEED, STAGE_CODE[a.stage], a.round, ep, 7, st_i)
                opt.zero_grad(set_to_none=True)
                mics = plans[ep][st_i]; n_imgs = sum(len(m) for m in mics); dig = []
                for _ in mics:
                    tq = time.time(); b = next(it); wait += time.time() - tq
                    dz = None if frozen is None else (frozen, sub_seed(SEED, 11, a.round, gstep, len(dig)) % (2 ** 31), a.distill_gt_w)
                    loss, comp = step_loss(model, b, n_imgs, dz); loss.backward(); dig.append(digest(b))
                    for k, v in comp.items():
                        sums[k] = sums.get(k, 0.0) + v
                gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0))
                opt.step(); gstep += 1
                torch.cuda.synchronize(); dt = time.time() - t_step
                timer.add(dt, wait, st_i == first)
                lv = float(loss) * n_imgs
                hist.append({"step": gstep, "digest": "".join(dig), "loss_sum_last_micro": lv, "src": step_src_digest(mics)})
                jl.write(json.dumps({"step": gstep, "ep": ep, "s": st_i, "dt": round(dt, 4), "wait": round(wait, 4), "gn": round(gn, 4),
                                     "lr_c": round(c, 5)}) + "\n")
                if gstep % 20 == 0:
                    rem = total - gstep
                    hb.update(stage=f"train_{a.stage}", run=str(rd.name), epoch=ep + 1, global_step=gstep, total_steps=total,
                              mean_step_s=timer.mean, loader_wait_share=timer.wait_share,
                              eta_min=(timer.mean or 0) * rem / 60, bottleneck="loader" if (timer.wait_share or 0) > 0.3 else "gpu")
                if kill_at and gstep == kill_at:
                    save_resume(ep, st_i + 1); log(f"KILL_AT_STEP {kill_at}: exit 75"); jl.close(); os._exit(75)
                if time.time() - t_save > 25 * 60:
                    save_resume(ep, st_i + 1); t_save = time.time()
                if a.max_steps and gstep >= a.max_steps:
                    break
            rec = {"epoch": ep + 1, "src_nll": sums.get("src_sum", 0) / max(sums.get("src_n", 1), 1),
                   "tgt_wnll": sums.get("tgt_sum", 0) / max(sums.get("tgt_w", 1e-9), 1e-9) if sums.get("tgt_n") else None,
                   "mean_step_s": timer.mean, "loader_wait_share": timer.wait_share, "global_step": gstep,
                   **({"lon_target_clipped": int(sums.get("clip_n", 0)), "lat_nll_sum": sums.get("lat_sum"), "ce_sum": sums.get("ce_sum"),
                       "l1_sum": sums.get("l1_sum")} if a.kind == "axis" else {}),
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
            atomic_write_json(rd / f"epoch_{ep + 1:02d}.json", rec)
            last = ep + 1 == a.epochs or (a.max_steps and gstep >= a.max_steps)
            if (ep + 1) % a.ckpt_every == 0 or last:
                cp = rd / f"ep{ep + 1:02d}.pth"
                atomic_torch_save({"model": model.state_dict(), "epoch": ep + 1, "kind": a.kind, "stage": a.stage,
                                   "round": a.round, "protocol": a.protocol,
                                   **({"axis_geometry": info["axis_geometry"]} if a.kind == "axis" else {})}, cp)
                pr = {} if a.no_stop_rule else None
                t_ev = time.time()
                s = {"epoch": ep + 1, "ckpt": str(cp), "global_step": gstep,
                     **select_eval(model, a.sel_splits.split(","), a.eval_limit, pr)}
                s["eval_s"] = time.time() - t_ev
                if pr is not None:
                    atomic_npz(rd / f"preds_ep{ep + 1:02d}.npz", **pr)
                with open(sel_log, "a") as fh:
                    fh.write(json.dumps(s) + "\n")
                log(f"{rd.name} ep {ep + 1}: " + " ".join(f"{sp} {s[sp]['mean2d']:.3f}/{s[sp]['lon_mae']:.3f}" for sp in a.sel_splits.split(",")))
                if stop_ref:
                    bad = {sp: s[sp]["mean2d"] - stop_ref[sp] for sp in ("sval", "test1") if sp in s and sp in stop_ref}
                    if any(v > 0.15 for v in bad.values()):
                        if a.no_stop_rule:
                            log(f"(stop rule NOT applied, V1b) {rd.name} epoch {ep + 1}: degradation {bad}")
                        else:
                            stopped = {"epoch": ep + 1, "degradation_m": bad, "rule": "> 0.15 m vs stage-A reference"}
                            log(f"STOP RULE {rd.name} at epoch {ep + 1}: {bad}")
            save_resume(ep + 1, 0); t_save = time.time()
            jl.flush(); atomic_copy(LOCAL / f"trainlog_{rd.parent.name}_{rd.name}.jsonl", rd / "train_steps.jsonl")
            if stopped or (a.max_steps and gstep >= a.max_steps):
                break
    jl.close()
    res = {"stopped": stopped, "global_step": gstep, "epochs_run": ep + 1, "planned_steps": total}
    if a.kind == "axis":
        res["backbone_sha_end"] = _state_sha_prefix(model, exclude=model.head_prefixes)
        k0 = read_json(rd / "backbone_keys_start.json", {}); k1 = _key_hashes(model, exclude=model.head_prefixes)
        ch = sorted(k for k in set(k0) | set(k1) if k0.get(k) != k1.get(k))
        pn = {n for n, _ in model.named_parameters()}
        res["state_keys_changed"] = {"n": len(ch), "first": ch[:30], "n_parameters_changed": sum(1 for k in ch if k in pn),
                                     "n_running_stats_changed": sum(1 for k in ch if k.endswith(("running_mean", "running_var")))}
        res["backbone_sha_start"] = cfg.get("backbone_sha_start")
    if excl is not None:
        res["holdout_isolation"] = {"n_exclude": len(excl), "curriculum_overlap": 0 if C is None else len(set(map(str, C["key"])) & excl),
                                    "items_checked_in_workers": "every target item (MixSet raises on a held-out key)"}
    if frozen is not None:
        res["frozen_stageA_sha_start"] = frozen_sha; res["frozen_stageA_sha_end"] = _state_sha(frozen)
        res["frozen_unchanged"] = res["frozen_stageA_sha_start"] == res["frozen_stageA_sha_end"]
        res["frozen_in_optimizer"] = any(p_ is q_ for g_ in opt.param_groups for p_ in g_["params"] for q_ in frozen.parameters())
    atomic_write_json(rd / "result.json", res)
    (rd / "DONE").write_text("ok")
    return 0


# ---------------------------------------------------------------- throughput (§3.1)
def _state_sha_prefix(m, exclude=()):
    """Backbone identity (V1c heads-only check): every PARAMETER outside the head prefixes + BatchNorm running
    statistics. Other buffers are excluded (e.g. lazily built / cached buffers that change on the first forward without
    any training); _key_hashes lists every state-dict key that changed for the diagnosis."""
    h = hashlib.sha256()
    pn = {n for n, _ in m.named_parameters()}
    for k, v in sorted(m.state_dict().items()):
        if k.startswith(exclude):
            continue
        if k in pn or k.endswith(("running_mean", "running_var")):
            h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def _key_hashes(m, exclude=()):
    return {k: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()[:12]
            for k, v in m.state_dict().items() if not k.startswith(exclude)}


def _state_sha(m):
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def throughput(model, opt, ds, plans, a, rd, frozen=None):
    """(1) GPU-only step on a batch resident in GPU memory; (2) loader alone (GPU idle); (3) >= 150 real steps,
    mean over steps 50-150; (4) bottleneck and projected step."""
    micros = [m for p in plans for s in p for m in s]
    per_step = len(plans[0][0])
    model.train()
    dl = DataLoader(ds, batch_sampler=micros[:per_step], num_workers=0)
    mb = [{k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in b.items()} for b in dl]   # resident in GPU memory
    n_imgs = sum(len(b["key"]) for b in mb)
    ts = []
    for k in range(35):
        torch.cuda.synchronize(); t0 = time.time(); opt.zero_grad(set_to_none=True)
        for b in mb:
            loss, _ = step_loss(model, b, n_imgs, None if frozen is None else (frozen, k, a.distill_gt_w)); loss.backward()
        opt.step(); torch.cuda.synchronize()
        if k >= 5:
            ts.append(time.time() - t0)
    gpu_step = float(np.mean(ts))
    n_load = max(3 * a.workers * a.prefetch, 60)
    g = torch.Generator(); g.manual_seed(1)
    t0 = time.time(); n = 0
    for k, b in enumerate(DataLoader(ds, batch_sampler=micros[per_step:per_step + n_load], num_workers=a.workers,
                                     prefetch_factor=a.prefetch, generator=g)):
        n += len(b["key"])
        if k == a.workers * a.prefetch:
            t1 = time.time(); n1 = n
    dt = time.time() - t1; rate = (n - n1) / dt
    steps = [s for p in plans for s in p][:160]
    it = iter(DataLoader(ds, batch_sampler=[m for s in steps for m in s], num_workers=a.workers, pin_memory=True,
                         prefetch_factor=a.prefetch, generator=g))
    dts, waits = [], []
    for s in steps:
        t0 = time.time(); w = 0.0; opt.zero_grad(set_to_none=True); ni = sum(len(m) for m in s)
        for _ in s:
            tq = time.time(); b = next(it); w += time.time() - tq
            loss, _ = step_loss(model, b, ni, None if frozen is None else (frozen, len(dts), a.distill_gt_w)); loss.backward()
        opt.step(); torch.cuda.synchronize(); dts.append(time.time() - t0); waits.append(w)
    lo, hi = 50, min(150, len(dts))
    comb = float(np.mean(dts[lo:hi])); imgs = n_imgs
    proj = max(gpu_step, imgs / rate)
    tp = {"stage": a.stage, "workers": a.workers, "prefetch": a.prefetch, "micro": a.micro, "images_per_step": imgs,
          "gpu_only_step_s": gpu_step, "loader_img_per_s": rate, "loader_img_per_s_per_worker": rate / max(a.workers, 1),
          "combined_mean_step_s_50_150": comb, "combined_wait_share": float(np.sum(waits[lo:hi]) / np.sum(dts[lo:hi])),
          "n_combined_steps": len(dts), "projected_step_s": proj, "bottleneck": "loader" if imgs / rate > gpu_step else "gpu",
          "expected_gpu_util": gpu_step / max(comb, 1e-9), "loader_ratio_vs_gpu": rate / (imgs / gpu_step),
          "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
          "gpu_mem_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9}
    atomic_write_json(rd / "throughput.json", tp)
    log(f"throughput {a.stage}: GPU-only {gpu_step:.3f} s/step, loader {rate:.0f} img/s, combined {comb:.3f} s/step "
        f"(wait {100 * tp['combined_wait_share']:.0f} %), bottleneck {tp['bottleneck']}, peak {tp['peak_mem_gb']:.1f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
