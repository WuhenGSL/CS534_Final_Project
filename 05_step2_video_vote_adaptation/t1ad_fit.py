#!/usr/bin/env python3
"""test1 transductive adaptation: fit the fixed V2 round-0 teacher on all 3,773 test1 frames (one configuration).

    V1_HIDE_GT=1 python t1ad_fit.py [--epochs 80] [--hours 4]     (GT store unreadable in this process: load_gt raises)

- Frames: every test1 frame (smoke: every smoke test1 frame), in frames order; manifest with key, drive, old hold flag,
  old labelled flag, IRS seed.
- Teacher: labels_test1_model.npz['t'] (world, float64) for EVERY frame, mapped with the deployment prior (C, ex, ey) to
  crop metres in float64 (target = [(t - C).ex, (t - C).ey]) then float32; round trip checked. The old hold frames
  (hold == True) are used too. Source facts (v2_teacher.label_split): inform = ~hold & ~no_unary, so a held-out frame's own
  rollouts never entered the graph; t[chain] = the leave-self-out predictive x_loo of the GM pose graph; for a
  non-informative frame the one-pass LOO is exact, i.e. t = the graph estimate from the other frames' unaries + OXTS
  odometry; labels ran with V1_HIDE_GT=1 (HIDE_GT identity re-run checked in V2). labelled = ~hold & n_nb >= 3 & finite
  was the old isolation gate, not a validity mask. Non-finite t -> stop (no silent drop).
- Model: stage A (sha checked against the expected value), D1 module mode: model.eval() with gradients (BN running stats
  frozen, dropout off), all parameters trainable, no augmentation, fixed per-frame IRS starts; loss = mean ||p - T||^2 on
  the deployed decode (diag_common.irs_fixed, IRS a0.5 N10 R5).
- AdamW head 1e-4 / rest 1e-5 (D1 groups), wd 0, clip 1.0, batch 16, seed 0; epochs = random permutations without
  replacement (last partial batch kept); lr constant for 20 epochs, then cosine to 0.1x over epochs 21-80.
- Every 5 epochs (and at 0): full-set deployed fit (fit_mean2d, fit_rmse2d = sqrt(mean(dx^2 + dy^2)), x / y MAE; old
  adapted / hold parts; per drive). Checkpoint = lowest fit_mean2d; stop when fit_mean2d <= 0.30 m or after 80 epochs or
  --hours of wall time. No GT anywhere (selection.json written before any evaluation).
- Resumable: resume.pt (model, optimiser, epoch, curve, best) after every epoch.

T2AD (v2, generalised; the defaults are the t1ad test1 path, unchanged):
    V1_HIDE_GT=1 python t1ad_fit.py --split test2 --out DIR [--teacher labels.npz] --stop plateau --epochs 60 --hours 4.5 --keep-epoch 30
- --split: any split with frames / prior / Tier-1 caches (test1, test2, test2_corr = test2 under the correlated prior).
- --teacher: label file with fields t / hold / labelled / n_nb / x_post (default: the copied V2 round-0 file of the split).
- --stop plateau: select the lowest fit_mean2d; stop at the first evaluation after epoch 20 whose fit_mean2d improved by
  < 1 % relative to the evaluation 10 epochs (two evaluations) earlier, or at --epochs, or at --hours.
- --keep-epoch E: the epoch-E checkpoint is kept (ckpt_epE.pt + pred_epE.npy) for parity, reported as secondary.
- --sub N (smoke): the first N frames in the smoke table order spread over the drives (all if fewer).
- BN running statistics are asserted unchanged (stop otherwise); load_gt is checked to raise in this process.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

import diag_common as D
from v_common import OUT, SMOKE, atomic_write_json, fail, log

TA = OUT / "t1ad"
SP = "test1"
TEACHER = None              # None = D.DG / ref / labels_<SP>_model.npz (the copied V2 round-0 labels)
EXPECTED_STAGEA_SHA = "deb007b490757d0c8a111f813d99251e3ef718931a1993871ebe4d3af5d15428"
STOP_FIT = 0.30


def configure(split=None, out=None, teacher=None):
    """T2AD: point the module at another split / output directory / label file (defaults = t1ad)."""
    global SP, TA, TEACHER
    if split:
        SP = split
    if out:
        from pathlib import Path
        TA = Path(out)
    if teacher:
        TEACHER = teacher


def teacher_path():
    return TEACHER or (D.DG / "ref" / f"labels_{SP}_model.npz")


def teacher_all():
    from v_frames import load_frames, load_prior
    L = np.load(teacher_path()); pr = load_prior(SP); fr = load_frames(SP)
    t = np.asarray(L["t"], np.float64); n = len(fr["key"])
    if t.shape[0] != n:
        fail("t1ad_teacher", f"teacher rows {t.shape[0]} != frames {n}")
    bad = np.flatnonzero(~np.all(np.isfinite(t), 1))
    if len(bad):
        fail("t1ad_teacher", f"{len(bad)} {SP} frames have no finite teacher position (e.g. {bad[:5].tolist()}): regenerate the round-0 "
             "labels for the full set instead of dropping frames")
    d = t - pr["C"]; T = np.stack([(d * pr["ex"]).sum(1), (d * pr["ey"]).sum(1)], 1)
    back = pr["C"] + T[:, :1] * pr["ex"] + T[:, 1:2] * pr["ey"]
    info = {"n": int(n), "round_trip_max_m": float(np.abs(back - t).max()), "n_old_hold": int(np.asarray(L["hold"]).sum()),
            "n_old_labelled": int(np.asarray(L["labelled"]).sum()), "n_nb_min_old_hold": int(np.asarray(L["n_nb"])[np.asarray(L["hold"], bool)].min())
            if np.asarray(L["hold"]).any() else None, "hold_t_vs_x_post_max_m": float(np.nanmax(np.abs(t[np.asarray(L["hold"], bool)] - np.asarray(L["x_post"])[np.asarray(L["hold"], bool)])))
            if np.asarray(L["hold"]).any() else None}
    return T.astype(np.float32), np.asarray(L["hold"], bool), np.asarray(L["labelled"], bool), info


def lr_factor(ep_float, epochs):
    if ep_float < 20:
        return 1.0
    fr_ = min(1.0, (ep_float - 20) / max(1, epochs - 20))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * fr_))


def sub_index(drv, n_sub):
    """Smoke: n_sub frames spread over the drives (round robin over the drives in table order); all if fewer."""
    n = len(drv)
    if not n_sub or n_sub >= n:
        return np.arange(n)
    per = {g: list(np.flatnonzero(drv == g)) for g in sorted(set(drv.tolist()))}; out = []
    while len(out) < n_sub:
        for g in per:
            if per[g] and len(out) < n_sub:
                out.append(per[g].pop(0))
    return np.sort(np.array(out, np.int64))


def load_pinned(sp, idx, chunk=256):
    """Tier-1 uint8 crop / ground of rows idx into pinned CPU tensors, filled in chunks (no second full copy in RAM)."""
    import torch
    from v_cache import SHAPES
    sat = torch.empty((len(idx), *SHAPES["crop"]), dtype=torch.uint8).pin_memory()
    grd = torch.empty((len(idx), *SHAPES["ground"]), dtype=torch.uint8).pin_memory()
    for s in range(0, len(idx), chunk):
        a, b = D.load_inputs(sp, idx[s:s + chunk]); sat[s:s + len(a)] = torch.from_numpy(a); grd[s:s + len(b)] = torch.from_numpy(b)
    return sat, grd


def plateau_stop(curve, rel=0.01, after=20, back=10):
    """True at the first evaluation e > after whose fit_mean2d improved by < rel relative to the evaluation at e - back."""
    ev = {c["epoch"]: c["all"]["fit_mean2d"] for c in curve if "all" in c}
    e = max(ev)
    if e <= after or (e - back) not in ev:
        return False, None
    g = (ev[e - back] - ev[e]) / ev[e - back]
    return g < rel, {"epoch": e, "ref_epoch": e - back, "rel_gain": g}


def main():
    import torch
    from aniso_head import build_student, head_param_names, irs
    from teachers_infer import gpu_norm
    from v_frames import load_frames
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--split", default=None); ap.add_argument("--out", default=None); ap.add_argument("--teacher", default=None)
    ap.add_argument("--stop", default="abs", choices=("abs", "plateau")); ap.add_argument("--keep-epoch", type=int, default=0)
    ap.add_argument("--sub", type=int, default=0)
    a = ap.parse_args()
    configure(a.split, a.out, a.teacher)
    if os.environ.get("V1_HIDE_GT") != "1":
        fail("t1ad_hide_gt", "run t1ad_fit.py with V1_HIDE_GT=1 (no GT in training, monitoring or selection)")
    TA.mkdir(parents=True, exist_ok=True); D.copy_refs()
    try:
        from v_frames import load_gt
        load_gt(SP, "eval"); hide_ok = False
    except RuntimeError:
        hide_ok = True
    if not hide_ok:
        fail("t1ad_hide_gt", "load_gt did not raise with V1_HIDE_GT=1")
    torch.manual_seed(0); np.random.seed(0); torch.backends.cudnn.benchmark = False
    fr = load_frames(SP); n_all = len(fr["key"]); idx = sub_index(np.asarray(fr["drive"]), a.sub); n = len(idx); drv = np.asarray(fr["drive"])[idx]
    T, hold, labelled, tinfo = teacher_all()
    T, hold, labelled = T[idx], hold[idx], labelled[idx]
    sa = D.stage_a(); sha_a = D.sha(sa)
    if not SMOKE and sha_a != EXPECTED_STAGEA_SHA and os.environ.get("ALLOW_STAGEA_SHA_MISMATCH") != "1":
        fail("t1ad_stageA", f"stage A sha {sha_a} != expected {EXPECTED_STAGEA_SHA} ({sa})")
    seeds = [D.DEC_SEED * 1000 + D.SCODE[SP] * 100000 + int(i) for i in idx]
    if not (TA / "manifest.csv").exists():
        with open(TA / "manifest.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["frame_index", "key", "drive", "old_hold", "old_labelled", "irs_seed"])
            for j, i in enumerate(idx):
                w.writerow([i, fr["key"][i], drv[j], int(hold[j]), int(labelled[j]), seeds[j]])
    stop_txt = (f"fit_mean2d <= {STOP_FIT} m or epochs or {a.hours} h" if a.stop == "abs" else
                f"lowest fit_mean2d; stop at the first evaluation after epoch 20 with < 1 % relative gain over the evaluation 10 epochs "
                f"earlier, or {a.epochs} epochs, or {a.hours} h")
    cfg = {"split": SP, "n_frames": int(n), "n_split": int(n_all), "sub": int(a.sub), "drives": sorted(set(drv.tolist())), "init": sa, "init_sha256": sha_a,
           "expected_init_sha256": EXPECTED_STAGEA_SHA, "stop_rule": a.stop, "keep_epoch": a.keep_epoch, "hide_gt_raises": hide_ok,
           "teacher": str(teacher_path()), "teacher_sha256": D.sha(teacher_path()),
           "teacher_info": tinfo, "loss": "mean ||p_deployed - T||^2 (crop metres)", "decode": "IRS a0.5 N10 R5, fixed per-frame starts (diag_common)",
           "optimizer": "AdamW head 1e-4 / rest 1e-5, wd 0, clip 1.0", "batch": a.batch, "seed": 0, "epochs_max": a.epochs,
           "lr_schedule": "constant 20 epochs, cosine to 0.1x over the rest", "stop": stop_txt,
           "module_mode": "model.eval() with grad (BN frozen, dropout off)", "augmentation": None, "gt_in_process": "V1_HIDE_GT=1"}
    atomic_write_json(TA / "config.json", cfg)
    log(f"t1ad: {n} {SP} frames (old hold {tinfo['n_old_hold']}, old labelled {tinfo['n_old_labelled']}); teacher round trip {tinfo['round_trip_max_m']:.1e} m")
    sat_all, grd_all = load_pinned(SP, idx)
    tgt = torch.from_numpy(T); q0 = D.starts(SP, idx).float()
    dev = "cuda"
    model, _ = build_student(sa, "aniso", reinit=False); model = model.to(dev).eval()
    for p in model.g.parameters():
        p.requires_grad_(True)
    heads = head_param_names(model)
    opt = torch.optim.AdamW([{"params": [p for k, p in model.named_parameters() if k in heads], "lr": 1e-4},
                             {"params": [p for k, p in model.named_parameters() if k not in heads], "lr": 1e-5}], weight_decay=0.0)
    base_lr = [1e-4, 1e-5]
    bn0 = {k: v.detach().clone() for k, v in model.g.state_dict().items() if "running_" in k or "num_batches" in k}
    st = {"epoch": 0, "step": 0, "frames_seen": 0, "curve": [], "best": None, "train_seconds": 0.0, "visits": np.zeros(n, np.int64)}
    rp = TA / "resume.pt"
    if rp.exists():
        R = torch.load(rp, map_location="cpu", weights_only=False)
        model.load_state_dict(R["model"]); opt.load_state_dict(R["opt"]); st = R["state"]
        log(f"t1ad: resumed at epoch {st['epoch']} ({st['train_seconds'] / 3600:.2f} h)")

    def deploy():
        out = []
        with torch.no_grad():
            for s in range(0, n, 32):
                f = model.encode(gpu_norm(sat_all[s:s + 32].to(dev, non_blocking=True)), gpu_norm(grd_all[s:s + 32].to(dev, non_blocking=True)))
                out.append(D.irs_fixed(model, f, q0[s:s + 32]).cpu())
        return torch.cat(out).numpy()

    def fit(P, ep):
        d = P - T; e2 = np.linalg.norm(d, axis=1)
        part = lambda m: {"n": int(m.sum()), "fit_mean2d": float(e2[m].mean()), "fit_rmse2d": float(np.sqrt((d[m] ** 2).sum(1).mean())),
                          "fit_mae_x": float(np.abs(d[m, 0]).mean()), "fit_mae_y": float(np.abs(d[m, 1]).mean())}
        r = {"epoch": ep, "step": st["step"], "frames_seen": st["frames_seen"], "train_hours": st["train_seconds"] / 3600, "all": part(np.ones(n, bool)),
             "old_adapted": part(~hold), "old_hold": part(hold), "per_drive": {g: part(drv == g) for g in sorted(set(drv.tolist()))}}
        return r

    if not st["curve"]:
        with torch.no_grad():                          # deployed-decode equivalence with aniso_head.irs on the same starts
            f = model.encode(gpu_norm(sat_all[:16].to(dev)), gpu_norm(grd_all[:16].to(dev)))
            G = torch.Generator().manual_seed(7); qq = torch.rand(16, D.N_START, 2, generator=G) * 2 - 1
            ref, _, _ = irs(model, f, seed=7); eq = float(((ref.mean(1) * 20.0) - D.irs_fixed(model, f, qq)).abs().max())
        P0 = deploy(); np.save(TA / "pred_init.npy", P0); c = fit(P0, 0); c["decode_equivalence_max_abs_m"] = eq; st["curve"].append(c)
        st["best"] = {"epoch": 0, "fit_mean2d": c["all"]["fit_mean2d"]}
        torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, TA / "selected.pt")
        log(f"t1ad init: fit_mean2d {c['all']['fit_mean2d']:.3f} m, fit_rmse2d {c['all']['fit_rmse2d']:.3f} m; decode equivalence {eq:.1e} m")
    t_start = time.time() - st["train_seconds"]; spe = math.ceil(n / a.batch); reason = "epochs"
    torch.cuda.reset_peak_memory_stats()
    while st["epoch"] < a.epochs:
        last_fit = next(c for c in reversed(st["curve"]) if "all" in c)       # v1.1: non-evaluation epochs carry no fit entry
        if a.stop == "abs" and last_fit["all"]["fit_mean2d"] <= STOP_FIT:
            reason = f"fit_mean2d <= {STOP_FIT} m"; break
        if a.stop == "plateau":
            stop_now, pinfo = plateau_stop(st["curve"])
            if stop_now:
                reason = f"plateau: epoch {pinfo['epoch']} gained {100 * pinfo['rel_gain']:.2f} % (< 1 %) vs epoch {pinfo['ref_epoch']}"; break
        if (time.time() - t_start) / 3600 >= a.hours:
            reason = "wall-time budget"; break
        ep = st["epoch"]; perm = np.random.default_rng([0, ep]).permutation(n); loss_sum = 0.0
        for k in range(spe):
            b = torch.from_numpy(perm[k * a.batch:(k + 1) * a.batch])
            fac = lr_factor(ep + k / spe, a.epochs)
            for g_, lr in zip(opt.param_groups, base_lr):
                g_["lr"] = lr * fac
            f = model.encode(gpu_norm(sat_all[b].to(dev, non_blocking=True)), gpu_norm(grd_all[b].to(dev, non_blocking=True)))
            p = D.irs_fixed(model, f, q0[b])
            loss = ((p - tgt[b].to(dev)) ** 2).sum(-1).mean()
            if not torch.isfinite(loss):
                fail("t1ad_nan", f"non-finite loss at epoch {ep} step {k}")
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.g.parameters(), 1.0); opt.step()
            st["step"] += 1; st["frames_seen"] += len(b); st["visits"][b.numpy()] += 1; loss_sum += float(loss.detach()) * len(b)
            if (time.time() - t_start) / 3600 >= a.hours:
                break
        st["epoch"] = ep + 1; st["train_seconds"] = time.time() - t_start
        row = {"epoch": st["epoch"], "train_loss_epoch_mean": loss_sum / n, "lr_head": opt.param_groups[0]["lr"], "lr_rest": opt.param_groups[1]["lr"]}
        if st["epoch"] % a.eval_every == 0 or st["epoch"] == a.epochs:
            P = deploy(); c = fit(P, st["epoch"]); c.update(row); st["curve"].append(c)
            if c["all"]["fit_mean2d"] < st["best"]["fit_mean2d"]:
                st["best"] = {"epoch": st["epoch"], "fit_mean2d": c["all"]["fit_mean2d"]}
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, TA / "selected.pt")
                np.save(TA / "pred_selected.npy", P)
            if a.keep_epoch and st["epoch"] == a.keep_epoch:
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, TA / f"ckpt_ep{a.keep_epoch}.pt")
                np.save(TA / f"pred_ep{a.keep_epoch}.npy", P)
            log(f"t1ad epoch {st['epoch']}: fit_mean2d {c['all']['fit_mean2d']:.3f} (old hold {c['old_hold']['fit_mean2d']:.3f}), "
                f"rmse {c['all']['fit_rmse2d']:.3f}, lr x{lr_factor(st['epoch'], a.epochs):.2f}, {st['train_seconds'] / 3600:.2f} h")
        else:
            st["curve"].append(row | {"epoch": st["epoch"], "step": st["step"], "frames_seen": st["frames_seen"], "train_hours": st["train_seconds"] / 3600})
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": st}, str(rp) + ".tmp"); os.replace(str(rp) + ".tmp", rp)
    bn1 = model.g.state_dict(); bn_same = all(torch.equal(bn0[k].cpu(), bn1[k].cpu()) for k in bn0)
    if not bn_same:
        fail("t1ad_bn", "BN running statistics changed during training (model.eval() should freeze them)")
    if st["best"]["epoch"] == 0 and not (TA / "pred_selected.npy").exists():
        np.save(TA / "pred_selected.npy", np.load(TA / "pred_init.npy"))
    sel_sha = hashlib.sha256(open(TA / "selected.pt", "rb").read()).hexdigest()
    sel = {"selected_epoch": st["best"]["epoch"], "selected_fit_mean2d": st["best"]["fit_mean2d"], "selected_sha256": sel_sha,
           "rule": "lowest full-set fit_mean2d (deployed decode vs fixed teacher; no GT)", "stop_reason": reason, "epochs_done": st["epoch"],
           "steps": st["step"], "frames_seen": st["frames_seen"], "visits_per_frame": {"min": int(st["visits"].min()), "max": int(st["visits"].max())},
           "train_hours": st["train_seconds"] / 3600, "bn_running_stats_unchanged": bool(bn_same),
           "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "sufficient_condition_met": st["best"]["fit_mean2d"] <= STOP_FIT,
           "written_before_any_gt_evaluation": True, "stop_rule": a.stop, "split": SP, "teacher_sha256": cfg["teacher_sha256"]}
    if a.keep_epoch:
        kp = TA / f"ckpt_ep{a.keep_epoch}.pt"; ke = next((c for c in st["curve"] if c.get("epoch") == a.keep_epoch and "all" in c), None)
        sel["parity_checkpoint"] = ({"epoch": a.keep_epoch, "sha256": hashlib.sha256(open(kp, "rb").read()).hexdigest(), "fit_mean2d": ke["all"]["fit_mean2d"]}
                                    if kp.exists() and ke else {"epoch": a.keep_epoch, "missing": f"training stopped at epoch {st['epoch']}"})
    atomic_write_json(TA / "selection.json", sel)
    keys = sorted({k for c in st["curve"] for k in c if k not in ("per_drive", "all", "old_adapted", "old_hold")})
    with open(TA / "training_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(keys + ["fit_mean2d", "fit_rmse2d", "fit_mae_x", "fit_mae_y", "fit_mean2d_old_hold"])
        for c in st["curve"]:
            w.writerow([c.get(k, "") for k in keys] + [c.get("all", {}).get(x, "") for x in ("fit_mean2d", "fit_rmse2d", "fit_mae_x", "fit_mae_y")]
                       + [c.get("old_hold", {}).get("fit_mean2d", "")])
    atomic_write_json(TA / "fit_curve.json", st["curve"])
    log(f"t1ad: selected epoch {sel['selected_epoch']} (fit_mean2d {sel['selected_fit_mean2d']:.3f} m, stop: {reason}); BN unchanged {bn_same}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
