#!/usr/bin/env python3
"""Diagnostic 1: can the stage-A student fit the fixed V2 round-0 teacher on a fixed small sample?

    python diag1_fit.py [--steps 2000] [--minutes 45] [--batch 16]

- Sample: 128 frames (64 test1 + 64 test2), adapted pool (V2 hold-out excluded), labelled by the V2 round-0 teacher,
  drive-balanced (round-robin over drives, random order within a drive, seed 0). Only frames without a valid label are
  excluded; no selection by GT error, correction size or teacher sigma. Manifest: OUT/diag/d1/manifest.csv.
- Each frame: its cached deployment-prior crop + ground image (no augmentation), deployed heading = crop axes, fixed
  per-frame IRS starts.
- Model: an independent copy of stage A (the file is only read; sha before / after). model.eval() during training
  (BN running statistics frozen, dropout off) with gradients enabled; every parameter trainable.
- Loss: mean_i ||p_student_i - p_teacher_i||^2 (crop metres), p_student = the deployed decode itself (irs_fixed: IRS a0.5
  N10 R5 with the frame's fixed starts, differentiable). No sigma, NLL, source batch, curriculum, consistency, anchor to
  the original output, or weight decay.
- Optimiser: AdamW as the repository's stage C (lr 1e-4 head, 1e-5 rest; grad-norm clip 1.0), weight decay 0, constant
  lr; batch 16 frames (8 per split), shuffled every epoch (seed 0).
- Every 50 steps on all 128 frames: teacher-fit MSE / RMSE (2D), lon / lat MAE on the deployed axes (crop x / y), per
  split; gradient norms and parameter-change norms per parameter group; GT metrics (independent evaluator) in separate
  fields (gt_*), never used for anything else.
- Stops at --steps or --minutes (first reached). Criterion: deployed RMSE <= 0.10 m and MSE reduction >= 90 % per split.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import numpy as np

import diag_common as D
from v_common import OUT, SMOKE, atomic_write_json, fail, log, official_errors

D1 = D.DG / "d1"
GROUPS = (("sat_encoder", ("base.sat_extractor.",)), ("grd_encoder", ("base.grd_extractor.",)),
          ("proj_pos_attn", ("base.sat_proj.", "base.grd_proj.", "base.sat_pos_embed.", "base.grd_pos_embed.", "base.cross_attention.")),
          ("coord_proj", ("base.coord_proj.",)), ("decoder_r", ("base.decoder_r.",)), ("decoder_theta", ("base.decoder_theta.",)))


def group_of(n):
    for g, ps in GROUPS:
        if n.startswith(ps):
            return g
    return "other"


def sample():
    from v_frames import load_frames
    rows = []
    for sp in D.SPLITS:
        T, lab, rt = D.teacher_crop(sp); hold = np.load(D.DG / "ref" / f"holdout_{sp}.npy")
        pool = np.flatnonzero(lab & ~hold & np.all(np.isfinite(T), 1)); drv = load_frames(sp)["drive"]
        rng = np.random.default_rng([0, D.SCODE[sp]]); per = {}
        for d in sorted(set(drv[pool].tolist())):
            a = pool[drv[pool] == d]; per[d] = list(a[rng.permutation(len(a))])
        take, ds = [], sorted(per)
        while len(take) < 64 and any(per[d] for d in ds):
            for d in ds:
                if per[d] and len(take) < 64:
                    take.append(int(per[d].pop(0)))
        rows += [(sp, i, str(drv[i])) for i in sorted(take)]
        log(f"diag1 sample {sp}: {len(take)} frames from {len(ds)} drives (pool {len(pool)}; teacher round trip {rt:.1e} m)")
    return rows


def main():
    import torch
    from aniso_head import build_student, head_param_names, irs
    from teachers_infer import gpu_norm
    from eval_v import labels
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--minutes", type=float, default=45.0)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--eval-every", type=int, default=50)
    a = ap.parse_args()
    D1.mkdir(parents=True, exist_ok=True); D.copy_refs()
    torch.manual_seed(0); torch.backends.cudnn.benchmark = False
    rows = sample()
    with open(D1 / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["split", "frame_index", "drive", "key", "irs_seed"])
        from v_frames import load_frames
        for sp, i, d in rows:
            w.writerow([sp, i, d, load_frames(sp)["key"][i], D.DEC_SEED * 1000 + D.SCODE[sp] * 100000 + i])
    sp_arr = np.array([r[0] for r in rows]); n = len(rows)
    sats, grds, Tt, Q0, GT, TH = [], [], [], [], [], []
    for sp in D.SPLITS:
        idx = [r[1] for r in rows if r[0] == sp]
        s, g = D.load_inputs(sp, idx); sats.append(s); grds.append(g)
        T, _, _ = D.teacher_crop(sp); Tt.append(T[idx]); Q0.append(D.starts(sp, idx))
        gt, th, _, _ = labels(sp); GT.append(gt[idx]); TH.append(th[idx])
        cv = D.check_vs_curriculum(sp, T)
        log(f"diag1 {sp}: teacher vs V2 curriculum p0 max |d| {cv}")
    dev = "cuda"
    sat = torch.from_numpy(np.concatenate(sats)).to(dev); grd = torch.from_numpy(np.concatenate(grds)).to(dev)
    tgt = torch.from_numpy(np.concatenate(Tt)).float().to(dev); q0 = torch.cat(Q0).float()
    gt = np.concatenate(GT); th = np.concatenate(TH)
    sa = D.stage_a(); sha0 = D.sha(sa)
    model, _ = build_student(sa, "aniso", reinit=False); model = model.to(dev).eval()
    for p in model.g.parameters():
        p.requires_grad_(True)
    assert not any(m.training for m in model.g.modules())
    bn0 = {k: v.detach().clone() for k, v in model.g.state_dict().items() if "running_" in k or "num_batches" in k}
    p_init = {k: v.detach().clone() for k, v in model.named_parameters()}
    heads = head_param_names(model)
    opt = torch.optim.AdamW([{"params": [p for k, p in model.named_parameters() if k in heads], "lr": 1e-4},
                             {"params": [p for k, p in model.named_parameters() if k not in heads], "lr": 1e-5}], weight_decay=0.0)

    def deploy(grad=False):
        out = []
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            for s in range(0, n, 16):
                f = model.encode(gpu_norm(sat[s:s + 16]), gpu_norm(grd[s:s + 16]))
                out.append(D.irs_fixed(model, f, q0[s:s + 16]).detach())
        return torch.cat(out).cpu().numpy()

    # f0 and equivalence with the original deployed decode (aniso_head.irs, same starts)
    with torch.no_grad():
        f = model.encode(gpu_norm(sat[:16]), gpu_norm(grd[:16]))
        G = torch.Generator().manual_seed(123); qq = torch.rand(16, D.N_START, 2, generator=G) * 2 - 1
        ref, _, _ = irs(model, f, seed=123); ref = ref.mean(1) * 20.0
        mine = D.irs_fixed(model, f, qq)
        eq = float((ref - mine).abs().max())
    f0 = deploy()
    np.save(D1 / "f0_pred.npy", f0)
    T_np = tgt.cpu().numpy()

    def metrics(P, step, extra=None):
        out = {"step": step}
        for sp in D.SPLITS:
            m = sp_arr == sp; dlt = P[m] - T_np[m]
            mse = float((dlt ** 2).sum(1).mean())
            tot, lat, lon = official_errors(P[m], gt[m], th[m])
            out[sp] = {"teacher_fit_mse": mse, "teacher_fit_rmse": math.sqrt(mse), "teacher_fit_lon_mae_deployed_axis": float(np.abs(dlt[:, 0]).mean()),
                       "teacher_fit_lat_mae_deployed_axis": float(np.abs(dlt[:, 1]).mean()),
                       "gt_2d_mean": float(tot.mean()), "gt_lon_mae_official": float(lon.mean()), "gt_lat_mae_official": float(lat.mean())}
        if extra:
            out.update(extra)
        return out
    curve = [metrics(f0, 0, {"note": "f0"})]
    t_tot, t_lat, t_lon = official_errors(T_np, gt, th)          # v1.2: official_errors returns (2D, lat, lon); v1 took lat as lon
    teacher_gt = {sp: {"gt_2d_mean": float(t_tot[sp_arr == sp].mean()), "gt_lon_mae_official": float(t_lon[sp_arr == sp].mean()),
                       "gt_lat_mae_official": float(t_lat[sp_arr == sp].mean())} for sp in D.SPLITS}
    log(f"diag1 f0: " + ", ".join(f"{sp} RMSE {curve[0][sp]['teacher_fit_rmse']:.3f} m" for sp in D.SPLITS) + f"; deployed-decode equivalence max |d| {eq:.2e} m")
    # training
    t0 = time.time(); torch.cuda.reset_peak_memory_stats(); step = 0; visits = np.zeros(n, int); reason = "steps"
    order = []; gn_acc = {}
    ti = {sp: np.flatnonzero(sp_arr == sp) for sp in D.SPLITS}
    while step < a.steps:
        if (time.time() - t0) / 60 > a.minutes:
            reason = "time budget"; break
        if not order:
            ep = step // max(1, (n // a.batch)); rs = np.random.default_rng([0, ep])
            p1, p2 = rs.permutation(ti["test1"]), rs.permutation(ti["test2"]); hb = a.batch // 2
            order = [np.r_[p1[k:k + hb], p2[k:k + hb]] for k in range(0, min(len(p1), len(p2)), hb)]
        b = torch.from_numpy(order.pop(0)); bi = b.to(dev)
        f = model.encode(gpu_norm(sat[bi]), gpu_norm(grd[bi]))
        p = D.irs_fixed(model, f, q0[b])
        loss = ((p - tgt[bi]) ** 2).sum(1).mean()
        if not torch.isfinite(loss):
            fail("diag1_nan", f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True); loss.backward()
        if step == 0 or (step + 1) % a.eval_every == 0:
            for k, q in model.named_parameters():
                g = group_of(k); gn_acc.setdefault(g, 0.0)
                gn_acc[g] = gn_acc[g] + (0.0 if q.grad is None else float(q.grad.norm() ** 2))
        torch.nn.utils.clip_grad_norm_(model.g.parameters(), 1.0); opt.step(); step += 1; visits[b.numpy()] += 1
        if step % a.eval_every == 0 or step == a.steps:
            P = deploy()
            gn = {g: math.sqrt(v) for g, v in gn_acc.items()}; gn_acc = {}
            dn = {}
            for k, q in model.named_parameters():
                g = group_of(k); dn[g] = dn.get(g, 0.0) + float((q.detach() - p_init[k]).norm() ** 2)
            curve.append(metrics(P, step, {"train_loss_batch": float(loss), "grad_norm_by_group": gn, "param_change_by_group": {g: math.sqrt(v) for g, v in dn.items()},
                                           "minutes": (time.time() - t0) / 60}))
            c = curve[-1]
            log(f"diag1 step {step}: " + ", ".join(f"{sp} RMSE {c[sp]['teacher_fit_rmse']:.3f}" for sp in D.SPLITS) + f" ({c['minutes']:.1f} min)")
    P = deploy(); np.save(D1 / "final_pred.npy", P)
    bn1 = {k: v for k, v in model.g.state_dict().items() if k in bn0}
    bn_same = all(torch.equal(bn0[k], bn1[k]) for k in bn0)
    upd = {g: v for g, v in curve[-1].get("param_change_by_group", {}).items()}
    zero_grad_groups = [g for g, v in (curve[1].get("grad_norm_by_group", {}) if len(curve) > 1 else {}).items() if v == 0.0]
    res = {"stage_a": sa, "stage_a_sha256_before": sha0, "stage_a_sha256_after": D.sha(sa), "n_frames": n, "steps_done": step, "stop_reason": reason,
           "minutes": (time.time() - t0) / 60, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "batch": a.batch,
           "optimizer": "AdamW lr head 1e-4 / rest 1e-5 (stage-C config), weight decay 0, constant lr, grad clip 1.0",
           "trainable_params": int(sum(p.numel() for p in model.g.parameters() if p.requires_grad)),
           "deployed_decode_equivalence_max_abs_m": eq, "bn_running_stats_unchanged": bn_same, "zero_grad_groups_first_eval": zero_grad_groups,
           "param_change_final_by_group": upd, "visits_per_frame": {"min": int(visits.min()), "max": int(visits.max()), "mean": float(visits.mean())},
           "teacher_vs_gt_on_sample": teacher_gt, "curve": curve, "criterion": {}}
    for sp in D.SPLITS:
        i0, i1 = curve[0][sp]["teacher_fit_mse"], curve[-1][sp]["teacher_fit_mse"]
        red = 1 - i1 / i0 if i0 > 0 else None
        already = math.sqrt(i0) <= 0.10
        res["criterion"][sp] = {"rmse_initial": math.sqrt(i0), "rmse_final": math.sqrt(i1), "mse_reduction": red, "initial_already_below": already,
                                "pass": math.sqrt(i1) <= 0.10 and (already or (red is not None and red >= 0.90))}
    ok_impl = bn_same and not zero_grad_groups and np.isfinite(P).all() and eq < 1e-4
    res["conclusion"] = ("implementation / data blocked" if not ok_impl else
                         {sp: ("deployed output fitted sufficiently" if res["criterion"][sp]["pass"] else "not fitted sufficiently within budget") for sp in D.SPLITS})
    atomic_write_json(D1 / "summary.json", res)
    with open(D1 / "per_frame.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["split", "frame_index", "drive", "teacher_x", "teacher_y", "f0_x", "f0_y", "final_x", "final_y", "fit_err_f0", "fit_err_final"])
        for j, (sp, i, d) in enumerate(rows):
            w.writerow([sp, i, d, *[f"{v:.4f}" for v in (T_np[j, 0], T_np[j, 1], f0[j, 0], f0[j, 1], P[j, 0], P[j, 1],
                                                         np.linalg.norm(f0[j] - T_np[j]), np.linalg.norm(P[j] - T_np[j]))]])
    figure(res); report(res)
    log(f"diag1: {res['conclusion']} (stop: {reason}, {step} steps)")
    return 0


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = res["curve"]; fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for sp in D.SPLITS:
        ax[0].plot([c["step"] for c in C], [c[sp]["teacher_fit_rmse"] for c in C], "-o", ms=2, label=f"{sp} teacher-fit RMSE")
        ax[1].plot([c["step"] for c in C], [c[sp]["gt_lon_mae_official"] for c in C], "-o", ms=2, label=f"{sp} GT lon MAE (evaluator)")
    ax[0].axhline(0.10, c="k", ls=":", lw=0.8); ax[0].set_yscale("log")
    for a_ in ax:
        a_.set_xlabel("optimizer step"); a_.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(D1 / "curve.png", dpi=120); plt.close(fig)


def report(res):
    L = ["# Diagnostic 1 — fitting the fixed V2 round-0 teacher on 128 fixed frames\n",
         f"Stage A `{res['stage_a']}` (sha {res['stage_a_sha256_before'][:12]}, unchanged: {res['stage_a_sha256_before'] == res['stage_a_sha256_after']}). "
         f"{res['n_frames']} frames, batch {res['batch']}, {res['steps_done']} steps ({res['stop_reason']}), {res['minutes']:.1f} min, peak {res['peak_mem_gb']:.1f} GB. "
         f"{res['optimizer']}; {res['trainable_params']:,} trainable parameters.\n",
         f"Deployed decode (IRS a0.5 N10 R5, fixed per-frame starts) = aniso_head.irs on the same starts: max |d| {res['deployed_decode_equivalence_max_abs_m']:.1e} m. "
         f"BN running statistics unchanged: {res['bn_running_stats_unchanged']}. Groups without gradient: {res['zero_grad_groups_first_eval'] or 'none'}.\n",
         "| split | RMSE f0 | RMSE final | MSE reduction | initial already ≤ 0.10 | pass | lon MAE f0 → final (deployed axis) | GT lon MAE f0 → final | teacher GT lon |\n|---|---|---|---|---|---|---|---|---|"]
    C0, C1 = res["curve"][0], res["curve"][-1]
    for sp, c in res["criterion"].items():
        L.append(f"| {sp} | {c['rmse_initial']:.3f} | {c['rmse_final']:.3f} | {100 * (c['mse_reduction'] or 0):.1f} % | {c['initial_already_below']} | {c['pass']} | "
                 f"{C0[sp]['teacher_fit_lon_mae_deployed_axis']:.3f} → {C1[sp]['teacher_fit_lon_mae_deployed_axis']:.3f} | {C0[sp]['gt_lon_mae_official']:.3f} → "
                 f"{C1[sp]['gt_lon_mae_official']:.3f} | {res['teacher_vs_gt_on_sample'][sp]['gt_lon_mae_official']:.3f} |")
    L.append(f"\n**Conclusion:** {res['conclusion']}. Thresholds are engineering acceptance thresholds; a pass shows only that the fixed sample can be fitted "
             "(no cross-section generalisation, no claim about why earlier runs failed); a fail shows only that this configuration did not fit within budget.\n")
    L.append("Files: manifest.csv, per_frame.csv, f0_pred.npy, final_pred.npy, summary.json (curve every 50 steps with gradient / parameter-change norms "
             "per group), curve.png.\n")
    (D1 / "REPORT_D1.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
