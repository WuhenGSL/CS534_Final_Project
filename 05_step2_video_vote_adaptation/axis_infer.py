"""V1c inference engine for the axis-decoupled student on the Tier-1 caches (teachers_infer.py stays byte-identical:
its loader / normalisation (EvalSet, gpu_norm, padding to whole batches, cuDNN benchmark off) are imported and reused).

Outputs (crop metres, fixed crop of each frame; NO ground truth is read here):
  n1 (S,2)            single-step estimate (= IRS alpha 1, N1; the V1c main protocol)
  pred_seeds, pred, pred_mean, spread   official IRS a0.5 N10 R5 loop for seeds (reported for completeness)
  sig (S,2)           (sigma_lon = distribution std, sigma_lat)
  argmax_m, entropy, second_mode_ratio  longitudinal distribution statistics
  lon_p (S,K) float16 only with keep_p=True; n1_aer_only (S,2) only with aer_only=True (lateral head with f_vis = 0)
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from v_common import Heartbeat, Progress, code_hash, eval_mode, log, set_torch_flags, sha256_file, unit_done
from v_frames import load_frames
from v_units import save_unit as _save_unit, unit_path

_D = os.path.dirname(os.path.abspath(__file__))
CHASH = code_hash(__file__, os.path.join(_D, "axis_head.py"), os.path.join(_D, "teachers_infer.py"))
DEV = "cuda"


@torch.no_grad()
def run_pass_axis(model, split, idx=None, seeds=(0, 1, 2), batch=48, workers=None, hb=None, pad=True, keep_p=False,
                  aer_only=False, chunk=8192):
    from axis_head import M, irs_axis, lon_modes
    from teachers_infer import _loader, gpu_norm
    workers = int(os.environ.get("INFER_WORKERS", 4)) if workers is None else workers
    n_all = len(load_frames(split)["key"]); idx = np.arange(n_all) if idx is None else np.asarray(idx)
    n_real = len(idx)
    idx_p = np.concatenate([idx, np.full((-n_real) % batch, idx[-1])]) if (n_real and pad) else idx
    fdim = 128 + 2 * int(model.base.feature_channels)
    feats = torch.empty(n_real, fdim, device=DEV)
    bench = torch.backends.cudnn.benchmark; torch.backends.cudnn.benchmark = False
    t0 = time.time(); tw = 0.0; nb = 0; t_first = None; n_first = 0
    with eval_mode(model):
        it = iter(_loader(split, idx_p, False, batch, workers))
        while True:
            tq = time.time()
            try:
                crop, grd, _, j = next(it)
            except StopIteration:
                break
            tw += time.time() - tq; nb += 1
            sat = gpu_norm(crop.to(DEV, non_blocking=True)); g = gpu_norm(grd.to(DEV, non_blocking=True))
            j = j.to(DEV); keep = j < n_real
            feats[j[keep]] = model.encode(sat, g)[keep]
            if t_first is None:
                torch.cuda.synchronize(); t_first = time.time(); n_first = int(crop.shape[0])
            if hb is not None and nb % 20 == 0:
                dt = time.time() - t0
                hb.update(split=split, batches=nb, img_per_s=nb * batch / dt, loader_wait_share=tw / dt)
        torch.cuda.synchronize(); enc_s = time.time() - t0
        steady = (n_real - n_first) / max(time.time() - t_first, 1e-9) if t_first is not None and n_real > n_first else None
        hyps, preds = [], []
        for sd in seeds:
            q = irs_axis(model, feats, seed=sd)
            preds.append(q.mean(1) * M); hyps.append(q * M)
        H = torch.cat(hyps, 1)
        # evaluation point of the distribution: absolute heads -> none (q ignored); conditioned heads -> the IRS
        # estimate of seed 0 (sigma / multimodality of the final estimate); N1 = one random start (seed 0), alpha 1
        qstar = (preds[0] / M) if model.cond else None
        n1 = irs_axis(model, feats, seed=0, N=1, R=1, alpha=1.0)[:, 0] * M if model.cond else None
        est, sig, ps, stats, aer = [], [], [], {}, []
        for i in range(0, n_real, chunk):
            qq = None if qstar is None else qstar[i:i + chunk]
            e, s, p = model.estimate(feats[i:i + chunk], qq); est.append(e); sig.append(s)
            if keep_p:
                ps.append(p.half().cpu())
            for k, v in lon_modes(p, model.bins).items():
                stats.setdefault(k, []).append(v.float().cpu())
            if aer_only:
                aer.append(model.estimate(feats[i:i + chunk], qq, zero_vis_lat=True)[0])
        est = torch.cat(est) if est else torch.empty(0, 2, device=DEV)
        r = {"n1": (n1 if n1 is not None else est).cpu().numpy(), "sig": torch.cat(sig).cpu().numpy(),
             "pred_seeds": torch.stack(preds).cpu().numpy(), "pred": preds[0].cpu().numpy(),
             "pred_mean": torch.stack(preds).mean(0).cpu().numpy(), "spread": H.std(1, unbiased=False).cpu().numpy()}
        r["main"] = r[model.main_key]
        r["p_origin_m"] = (qstar[:, 0] * M).cpu().numpy() if qstar is not None else np.zeros(n_real, np.float32)
        r.update({k: torch.cat(v).numpy() for k, v in stats.items()})
        r["multimodal"] = r["multimodal"].astype(bool)
        if keep_p:
            r["lon_p"] = torch.cat(ps).numpy()
        if aer_only:
            # lateral with f_vis zeroed, at the same evaluation point (conditioned: estimate = q* + displacement)
            r["n1_aer_only"] = torch.cat(aer).cpu().numpy()
            r["aer_only_ref"] = est.cpu().numpy()
    torch.backends.cudnn.benchmark = bench
    tot = time.time() - t0
    log(f"infer(axis) {split}: {n_real} frames, encode {enc_s:.0f} s (steady {steady or 0:.0f} img/s), decode {tot - enc_s:.0f} s, "
        f"loader wait {100 * tw / max(enc_s, 1e-9):.0f} %")
    return r, {"n": int(n_real), "encode_s": enc_s, "total_s": tot, "decode_s": tot - enc_s,
               "img_per_s_encode": n_real / max(enc_s, 1e-9), "img_per_s_steady": steady,
               "first_batch_s": (t_first - t0) if t_first else None, "loader_wait_share": tw / max(enc_s, 1e-9), "n_models": 1}


def run_units_axis(tag, name, ckpt, splits, seeds=(0, 1, 2), idx_of=None, keep_p=False):
    """One axis model, one unit per split: OUT/infer/<tag>/<name>_<split>.npz (skipped if code + checkpoint match)."""
    from axis_head import build_axis
    set_torch_flags()
    sha = sha256_file(ckpt)
    prog = Progress(f"infer/{tag}", len(splits)); stats = {}; model = None
    with Heartbeat(f"infer_{tag}", gpu_stage=True) as hb:
        for sp in splits:
            if unit_done(unit_path(tag, name, sp), CHASH, sha):
                prog.unit_done(skipped=True); log(f"infer {tag}/{name}/{sp}: present"); continue
            if model is None:
                model = build_axis(ckpt, heads_init=False)[0].to(DEV)
            idx = None if idx_of is None else idx_of(sp)
            r, st = run_pass_axis(model, sp, idx, seeds=seeds, hb=hb, keep_p=keep_p)
            if idx is not None:
                r["idx"] = np.asarray(idx)
            _save_unit(tag, name, sp, r, CHASH, sha, {"split": sp, "stats": st, "kind": "axis"})
            stats[sp] = st; prog.unit_done()
    del model; torch.cuda.empty_cache()
    return stats


@torch.no_grad()
def latency_all(nets, n=200, warm=30):
    """Batch-1 single-frame inference, models interleaved (same script for every model):
    GeoFlow / V1b student: encode + IRS a0.5 N10 R5 (their protocol) and encode + N1;
    V1c student: encode + heads (N1, its protocol) and encode + IRS a0.5 N10 R5 (for completeness)."""
    from aniso_head import irs
    from axis_head import irs_axis
    sat = torch.randn(1, 3, 512, 512, device=DEV); grd = torch.randn(1, 3, 256, 1024, device=DEV)
    torch.backends.cudnn.benchmark = False
    fns = {}
    for k, m in nets.items():
        if getattr(m, "kind", "") == "axis":
            if m.cond:
                fns[f"{k} N10R5"] = (m, lambda m, r: irs_axis(m, m.encode(sat, grd), seed=r))
                fns[f"{k} N1"] = (m, lambda m, r: irs_axis(m, m.encode(sat, grd), seed=r, N=1, R=1, alpha=1.0))
            else:
                fns[f"{k} N1"] = (m, lambda m, r: m.estimate(m.encode(sat, grd)))
                fns[f"{k} N10R5"] = (m, lambda m, r: irs_axis(m, m.encode(sat, grd), seed=r))
        else:
            fns[f"{k} N10R5"] = (m, lambda m, r: irs(m, m.encode(sat, grd), seed=r, N=10, R=5))
            fns[f"{k} N1"] = (m, lambda m, r: irs(m, m.encode(sat, grd), seed=r, N=1, R=1, alpha=1.0))
    t = {k: [] for k in fns}
    with eval_mode(*nets.values()):
        for r in range(warm + n):
            for k, (m, fn) in fns.items():
                torch.cuda.synchronize(); t0 = time.perf_counter(); fn(m, r); torch.cuda.synchronize()
                if r >= warm:
                    t[k].append((time.perf_counter() - t0) * 1e3)
    from axis_head import deployed_params
    out = {}
    for k, v in t.items():
        m = fns[k][0]
        out[k] = {"median_ms": float(np.median(v)), "p90_ms": float(np.percentile(v, 90)),
                  "params": deployed_params(m) if getattr(m, "kind", "") == "axis" else int(sum(p.numel() for p in m.parameters()))}
    return out
