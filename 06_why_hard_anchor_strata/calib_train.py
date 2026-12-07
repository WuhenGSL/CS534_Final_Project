#!/usr/bin/env python3
"""Train a longitudinal correction head (C1 or C2) on the frozen-GeoFlow cache. GeoFlow is not loaded.

Centres c (metres): per (seed, epoch, sample_id) rng, equiprobable cases: c = p0 | p0 + a u + b v with
a~U[-10,10], b~U[-3,3] | a~U[-20,20], b~U[-6,6]. Target y = clip(dot(p_gt - c, u), -20, 20), SmoothL1(beta 2).
Same centres, sample order and data for C1 and C2 (no RNG consumed by network init touches these streams).
AdamW(0.9, 0.999) lr 3e-4 wd 1e-4 (weights only; no decay on biases / norm parameters), warm-up linear over epoch 1,
then cosine to 3e-6 (per step); clip 1.0; bf16 autocast for the head, loss / coordinates FP32. 15 epochs, batch 64.
Source-val (held-out drives, head-unseen only) monitored at epochs 5, 10, 15; checkpoints 5 / 10 / 15; main = 15.
"""
from __future__ import annotations

import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import hashlib

from calib_common import C1Head, C2Head, C3Head, M_PER_NORM, U, V, c3_from_untrained_c2, metric_block, official_errors, predict


class Cache(Dataset):
    def __init__(self, d, idx=None):
        self.d, self.arr = d, None
        m = np.load(os.path.join(d, "meta.npz"))
        self.meta = {k: m[k] for k in m.files}
        self.idx = np.arange(len(self.meta["names"])) if idx is None else np.asarray(idx)

    def _open(self):              # lazily, per process (memmaps are never pickled to workers)
        if self.arr is None:
            self.arr = [np.load(os.path.join(self.d, f), mmap_mode="r") for f in ("fvis.npy", "a16.npy", "g16.npy")]
            self.f, self.a, self.g = self.arr

    def __getstate__(self):
        st = dict(self.__dict__); st["arr"] = None
        for k in ("f", "a", "g"):
            st.pop(k, None)
        return st

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):     # deployment-available features only (+ sample id); labels stay in the caller
        self._open()
        i = int(self.idx[j])
        return (torch.from_numpy(np.array(self.f[i])), torch.from_numpy(np.array(self.a[i])),
                torch.from_numpy(np.array(self.g[i])), i)


def make_head(kind, C):
    return {"C1": C1Head, "C2": lambda: C2Head(C, C), "C3": lambda: C3Head(C, C)}[kind]()


def source_split(drives, seed=42, frac=0.10):
    ud = sorted(set(drives)); rng = np.random.default_rng(seed); order = rng.permutation(len(ud))
    val, n = [], 0
    for o in order:
        if n >= frac * len(drives) and val:
            break
        val.append(ud[o]); n += (drives == ud[o]).sum()
    val = sorted(val)
    return [d for d in ud if d not in val], val


def centres(p0_m, ids, seed, epoch):
    """Reproducible centre perturbations (metres) for the given sample ids."""
    out = np.empty((len(ids), 2), np.float32); case = np.empty(len(ids), np.int64)
    for k, sid in enumerate(ids):
        r = np.random.default_rng([seed, epoch, int(sid)])
        cs = int(r.integers(3)); case[k] = cs
        a, b = (0.0, 0.0) if cs == 0 else ((r.uniform(-10, 10), r.uniform(-3, 3)) if cs == 1 else (r.uniform(-20, 20), r.uniform(-6, 6)))
        out[k] = p0_m[sid] + a * np.array(U) + b * np.array(V)
    return out, case


@torch.no_grad()
def evaluate(head, ds, geom, bs=128, nw=8, scale=1.0):
    head.eval(); preds, deltas, vr = [], [], []
    p0_m = torch.from_numpy(ds.meta["p0"] * M_PER_NORM)
    for f, a, g, sid in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, d, v = predict(head, f.cuda().float(), a.cuda().float(), g.cuda().float(), p0_m[sid].cuda(), geom, scale)
        preds.append(p.float().cpu()); deltas.append(d.cpu()); vr.append(v.float().cpu())
    return torch.cat(preds).numpy(), torch.cat(deltas).numpy(), torch.cat(vr).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", choices=["C1", "C2", "C3"], required=True)
    ap.add_argument("--split-from", default=None, help="reuse a previous source_split.json (must match the recomputed split)")
    ap.add_argument("--cache", required=True); ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--accum", type=int, default=1); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--lr-min", type=float, default=3e-6)
    ap.add_argument("--num-workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.run_dir, exist_ok=True)
    log = open(os.path.join(a.run_dir, "train_log.txt"), "a")
    say = lambda *x: (print(*x, flush=True), log.write(" ".join(map(str, x)) + "\n"), log.flush())
    cm = json.load(open(os.path.join(a.cache, "cache_meta.json")))
    geom = {"mpp": cm["mpp"], "img": cm["img"], "A": cm["grid"]["sat"]["A"], "B": cm["grid"]["sat"]["B"]}
    full = Cache(os.path.join(a.cache, "train"))
    drives = full.meta["drives"]
    tr_d, va_d = source_split(drives, a.seed)
    if a.split_from:
        prev = json.load(open(a.split_from))
        assert prev["source_train_drives"] == tr_d and prev["source_val_drives"] == va_d, "source split differs from previous round"
    tr_idx = np.where(np.isin(drives, tr_d))[0]; va_idx = np.where(np.isin(drives, va_d))[0]
    json.dump({"source_train_drives": tr_d, "source_val_drives": va_d, "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)),
               "source_val_note": "unseen by the correction head only; GeoFlow was trained on these drives"},
              open(os.path.join(a.run_dir, "source_split.json"), "w"), indent=2)
    names = full.meta["names"]
    open(os.path.join(a.run_dir, "source_train.txt"), "w").write("\n".join(names[tr_idx]) + "\n")
    open(os.path.join(a.run_dir, "source_val.txt"), "w").write("\n".join(names[va_idx]) + "\n")
    p0_m = full.meta["p0"] * M_PER_NORM; gt_m = full.meta["gt"] * M_PER_NORM

    torch.manual_seed(a.seed)
    head = make_head(a.head, cm["grid"]["channels"])
    init_info, c3_checks = None, {}
    if a.head == "C3":
        ref, init_info = c3_from_untrained_c2(head, cm["grid"]["channels"], seed=a.seed)
        ref = ref.cuda().eval()
    head = head.cuda()
    n_params = sum(p.numel() for p in head.parameters())
    if a.head == "C3":   # pre-training checks on real source-val features (fp32, no autocast)
        probe = Cache(os.path.join(a.cache, "train"), va_idx[:32]); probe._open()
        ii = probe.idx
        f = torch.from_numpy(np.array(probe.f[ii])).cuda().float(); aa = torch.from_numpy(np.array(probe.a[ii])).cuda().float()
        gg = torch.from_numpy(np.array(probe.g[ii])).cuda().float(); c = torch.from_numpy(p0_m[ii].astype(np.float32)).cuda()
        with torch.no_grad():
            x, m, _ = head.local(aa, gg, c, geom)
            z3 = head.mlp[0](torch.cat((x, m), 1))
            xr, mr, _ = ref.local(aa, gg, c, geom)
            z2 = ref.mlp[0](torch.cat((xr, mr, torch.zeros(len(ii), 130, device="cuda")), 1))
            c3_checks["first_layer_vs_untrained_C2_zeros130_maxdiff"] = float((z3 - z2).abs().max())
            import copy
            h2 = copy.deepcopy(head); torch.nn.init.normal_(h2.mlp[-1].weight, std=0.5); torch.nn.init.normal_(h2.mlp[-1].bias, std=0.5)
            d1, _ = h2(f, aa, gg, c, geom); d2, _ = h2(torch.randn_like(f) * 10, aa, gg, c, geom); d3, _ = h2(torch.zeros_like(f), aa, gg, c, geom)
            c3_checks["fvis_replacement_bitwise_equal"] = bool(torch.equal(d1, d2) and torch.equal(d1, d3))
            c3_checks["nonzero_test_delta_mean_abs"] = float(d1.abs().mean())
            del h2
        assert c3_checks["first_layer_vs_untrained_C2_zeros130_maxdiff"] < 1e-4, c3_checks
        assert c3_checks["fvis_replacement_bitwise_equal"], c3_checks
        json.dump({"init": "C3 from UNTRAINED C2 (round-1 code, torch.manual_seed(42) in an isolated RNG context); "
                           "same-shape params copied; mlp.0.weight = old[:, :2535]; final layer zero. Trained C2 weights NOT used.",
                   "n_params": n_params, "expected_params": 402305, "checks": c3_checks, **init_info},
                  open(os.path.join(a.run_dir, "c3_init.json"), "w"), indent=2)
    # check 1: zero-initialised head returns the original centre exactly
    tmp = Cache(os.path.join(a.cache, "train"), va_idx[:64])
    pz, dz, _ = evaluate(head, tmp, geom, nw=2)
    zero_dev = float(np.abs(pz / M_PER_NORM - full.meta["p0"][va_idx[:64]]).max())
    assert zero_dev < 1e-6, zero_dev
    decay = [p for n, p in head.named_parameters() if p.ndim > 1]; nodecay = [p for n, p in head.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-4}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.999))
    steps_ep = math.ceil(len(tr_idx) / (a.batch_size * a.accum)); total = steps_ep * a.epochs
    lr_at = lambda s: a.lr * (s + 1) / steps_ep if s < steps_ep else \
        a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * (s - steps_ep) / max(1, total - steps_ep)))
    cfg = dict(vars(a), n_params=n_params, c3_checks=c3_checks, geom=geom, steps_per_epoch=steps_ep, zero_init_max_dev_norm=zero_dev,
               baseline_ckpt=cm["ckpt"], baseline_sha256=cm["ckpt_sha256"], u=U, v=V,
               weight_decay="1e-4 on weights (ndim>1), 0 on biases/norm", amp="bf16 autocast head; loss/coords fp32")
    json.dump(cfg, open(os.path.join(a.run_dir, "config.json"), "w"), indent=2)
    say(f"{a.head}: new params {n_params:,}; train {len(tr_idx)} (drives {len(tr_d)}), source-val {len(va_idx)} {va_d}; "
        f"zero-init dev {zero_dev:.1e}")

    ds_va = Cache(os.path.join(a.cache, "train"), va_idx)
    step = 0; jl = open(os.path.join(a.run_dir, "train_log.jsonl"), "a")
    for ep in range(a.epochs):
        head.train(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        order = np.random.default_rng([a.seed, ep, 999_999]).permutation(tr_idx)
        cen, case = centres(p0_m, order, a.seed, ep)
        y_raw = gt_m[order, 0] - cen[:, 0]                 # dot(p_gt - c, u), u = (1, 0)
        frac_out = float((np.abs(y_raw) > 20).mean())
        y = np.clip(y_raw, -20, 20).astype(np.float32)
        hsh = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        with open(os.path.join(a.run_dir, "data_stream.jsonl"), "a") as fh:
            fh.write(json.dumps({"epoch": ep + 1, "order_sha": hsh(order), "centres_sha": hsh(cen), "y_sha": hsh(y),
                                 "first_ids": order[:8].tolist(), "first_centres": cen[:8].tolist(), "first_y": y[:8].tolist()}) + "\n")
        ds = Cache(os.path.join(a.cache, "train"), order)
        dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, pin_memory=True)
        tot, nb = 0.0, 0; k0 = 0
        for bi, (f, aa, g, sid) in enumerate(dl):
            b = f.shape[0]
            c_m = torch.from_numpy(cen[k0:k0 + b]).cuda(); yt = torch.from_numpy(y[k0:k0 + b]).cuda(); k0 += b
            assert (sid.numpy() == order[k0 - b:k0]).all()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                delta, _ = head(f.cuda().float(), aa.cuda().float(), g.cuda().float(), c_m, geom)
            loss = F.smooth_l1_loss(delta.float(), yt, beta=2.0, reduction="mean")
            (loss / a.accum).backward()
            if (bi + 1) % a.accum == 0 or k0 == len(order):
                for gr in opt.param_groups:
                    gr["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); step += 1
            tot += float(loss); nb += 1
        rec = {"epoch": ep + 1, "loss": tot / nb, "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0,
               "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "target_beyond_20m": frac_out,
               "case_counts": np.bincount(case, minlength=3).tolist()}
        if ep + 1 in (5, 10, 15) or ep + 1 == a.epochs:
            torch.save({"head": head.state_dict(), "kind": a.head, "epoch": ep + 1, "geom": geom}, os.path.join(a.run_dir, f"head_ep{ep + 1:02d}.pth"))
            pv, dv, _ = evaluate(head, ds_va, geom)
            g_va = gt_m[va_idx]; th = full.meta["theta"][va_idx]
            m1 = metric_block(*official_errors(pv, g_va, th)); m0 = metric_block(*official_errors(p0_m[va_idx], g_va, th))
            rec["source_val"] = {"head": m1, "C0": m0, "mean_abs_delta": float(np.abs(dv).mean())}
            say(f"  source-val ep{ep + 1}: lon MAE {m0['lon_mae']:.3f} -> {m1['lon_mae']:.3f}, lon R@5 {m0['lon_r5']:.1f} -> "
                f"{m1['lon_r5']:.1f}, lat R@5 {m0['lat_r5']:.1f} -> {m1['lat_r5']:.1f}, 2D {m0['mean']:.3f} -> {m1['mean']:.3f}")
        jl.write(json.dumps(rec) + "\n"); jl.flush()
        say(f"{a.head} ep {ep + 1}/{a.epochs} loss {rec['loss']:.4f} lr {rec['lr']:.2e} {rec['sec']:.0f}s "
            f"{rec['peak_mem_gb']:.2f}GB |y|>20m {frac_out:.3f}")
    open(os.path.join(a.run_dir, "DONE"), "w").write("ok")


if __name__ == "__main__":
    main()
