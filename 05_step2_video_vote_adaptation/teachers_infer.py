"""GPU inference engine on the Tier-1 caches (all models of a pass in ONE pass over the data) + teacher units.

Per batch: uint8 crop / ground (/ OSM bits) -> GPU normalise (same float32 ops as ToTensor + Normalize) -> every model's
encoder (backbones + cross-attention; independent of the hypothesis q). After the pass: IRS a0.5 N10 R5 for every
f-model and seed on the cached features (eval_d.irs semantics), N1 (one start, one full step), dense decode for A1.
Outputs (crop metres, fixed crop of each frame; NO ground truth is read here):
  f-models: pred_seeds (n_seeds,S,2), pred (seed 0, the official evaluation), pred_mean (mean over seeds),
            spread (S,2: std of all n_seeds x N final hypotheses along crop x / y), n1 (S,2),
            aniso only: sig (S,2: sqrt of the mean predicted variance over the final hypotheses and seeds, metres)
  dense   : main (S,2), std_u (S,), hard, soft, multimodal
Units: OUT/infer/<tag>/<name>_<split>.npz + .meta.json (code hash + checkpoint sha); skipped only if both match.
CPU: INFER_WORKERS loader workers (memmap slicing only). GPU: everything else. FP32, eval mode (asserted).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from v_common import (LOCAL, OUT, Heartbeat, Progress, atomic_npz, atomic_write_json, code_hash, eval_mode, fail, log,
                      mark_unit, read_json, set_torch_flags, sha256_file, unit_done)
from v_cache import SHAPES, cache_path
from v_frames import load_frames
from v_units import load_unit, save_unit as _save_unit, unit_path  # noqa: F401

CHASH = code_hash(__file__, os.path.join(os.path.dirname(os.path.abspath(__file__)), "aniso_head.py"))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DEV = "cuda"


def gpu_norm(x_u8):
    x = x_u8.permute(0, 3, 1, 2).float().div(255)
    return x.sub(MEAN.to(x.device)).div(STD.to(x.device))


def gpu_osm(bits_u8):
    """(B,512,512) packed uint8 -> (B,8,512,512) float {0,1} (bit k = channel k, little order as np.packbits)."""
    b = bits_u8.to(torch.int32)
    return torch.stack([((b >> k) & 1) for k in range(8)], 1).float()


class EvalSet(Dataset):
    def __init__(self, split, idx, need_osm):
        self.split, self.idx, self.need_osm = split, np.asarray(idx), need_osm
        self.n = len(load_frames(split)["key"]); self.mm = None

    def __len__(self):
        return len(self.idx)

    def _open(self):
        o = lambda k: np.memmap(cache_path(k, self.split), dtype=np.uint8, mode="r", shape=(self.n, *SHAPES[k]))
        self.mm = {"crop": o("crop"), "ground": o("ground")}
        if self.need_osm:
            self.mm["osm"] = o("osm")

    def __getitem__(self, j):
        if self.mm is None:
            self._open()
        i = int(self.idx[j])
        out = [torch.from_numpy(np.array(self.mm["crop"][i])), torch.from_numpy(np.array(self.mm["ground"][i]))]
        out.append(torch.from_numpy(np.array(self.mm["osm"][i])) if self.need_osm else torch.zeros(1, dtype=torch.uint8))
        return (*out, j)


def _loader(split, idx, need_osm, batch, workers):
    return DataLoader(EvalSet(split, idx, need_osm), batch_size=batch, shuffle=False, num_workers=workers,
                      pin_memory=True, prefetch_factor=4 if workers else None, persistent_workers=False)


@torch.no_grad()
def run_pass(models, split, idx=None, seeds=(0, 1, 2), batch=48, workers=None, hb=None, pad=True):
    """models: {name: (net, kind)} with kind in aniso | orig | dense | osm. Returns {name: dict of numpy arrays}."""
    from aniso_head import M, irs, one_step
    from dense_head import decode
    workers = int(os.environ.get("INFER_WORKERS", 4)) if workers is None else workers
    n_all = len(load_frames(split)["key"]); idx = np.arange(n_all) if idx is None else np.asarray(idx)
    # pad to a whole number of batches (repeats of the last frame, discarded): one input shape per pass, because
    # cuDNN spends ~8 s planning every new shape even without benchmark (measured in smoke)
    n_real = len(idx)
    idx_p = np.concatenate([idx, np.full((-n_real) % batch, idx[-1])]) if (n_real and pad) else idx
    need_osm = any(k == "osm" for _, k in models.values())
    feats = {n: torch.empty(len(idx), 128, device=DEV) for n, (_, k) in models.items() if k != "dense"}
    dense = {n: {} for n, (_, k) in models.items() if k == "dense"}
    nets = [m for m, _ in models.values()]
    # cudnn.benchmark would autotune every new input shape (~75 s per shape for EfficientNet-B0 on the A100, measured
    # in the smoke run); inference uses the heuristic algorithms instead (no numerical change beyond algorithm choice).
    bench = torch.backends.cudnn.benchmark; torch.backends.cudnn.benchmark = False
    t0 = time.time(); tw = 0.0; nb = 0; t_first = None; n_first = 0
    with eval_mode(*nets):
        it = iter(_loader(split, idx_p, need_osm, batch, workers))
        while True:
            tq = time.time()
            try:
                crop, grd, osm, j = next(it)
            except StopIteration:
                break
            tw += time.time() - tq; nb += 1
            sat = gpu_norm(crop.to(DEV, non_blocking=True)); g = gpu_norm(grd.to(DEV, non_blocking=True))
            j = j.to(DEV); keep = j < n_real; jk = j[keep]
            for name, (net, kind) in models.items():
                if kind in ("aniso", "orig"):
                    feats[name][jk] = net.encode(sat, g)[keep]
                elif kind == "osm":
                    s11 = torch.cat((torch.zeros_like(sat), gpu_osm(osm.to(DEV, non_blocking=True))), 1)
                    feats[name][jk] = net.fvis(*net.maps(s11, g))[keep]
                else:
                    fs, fg = net.maps(sat, g)
                    d = decode(net.logits(fs, fg), net.geom)
                    for k, v in d.items():
                        dense[name].setdefault(k, []).append((jk.cpu(), v[keep].float().cpu()))
            if t_first is None:
                torch.cuda.synchronize(); t_first = time.time(); n_first = int(crop.shape[0])
            if hb is not None and nb % 20 == 0:
                dt = time.time() - t0
                hb.update(split=split, batches=nb, img_per_s=nb * batch / dt, loader_wait_share=tw / dt)
        torch.cuda.synchronize(); enc_s = time.time() - t0
        steady = (len(idx) - n_first) / max(time.time() - t_first, 1e-9) if t_first is not None and len(idx) > n_first else None
        res = {}
        for name, (net, kind) in models.items():
            if kind == "dense":
                o = {}
                for k, parts in dense[name].items():
                    arr = torch.empty((len(idx),) + tuple(parts[0][1].shape[1:]))
                    for jj, v in parts:
                        arr[jj] = v
                    o[k] = arr.numpy()
                res[name] = {"main": o["main"], "std_u": o["std_u"], "hard": o["hard"], "soft": o["soft_full"],
                             "multimodal": o["multimodal"].astype(bool)}
                continue
            f = feats[name]; ps, hyps, sig = [], [], []
            stepper = net if kind != "osm" else _OsmStep(net)
            for sd in seeds:
                q, lvx, lvy = irs(stepper, f, seed=sd)
                ps.append(q.mean(1) * M); hyps.append(q * M)
                if lvx is not None:
                    sig.append(torch.stack((lvx.exp(), lvy.exp()), -1))
            H = torch.cat(hyps, 1)
            r = {"pred_seeds": torch.stack(ps).cpu().numpy(), "pred": ps[0].cpu().numpy(),
                 "pred_mean": torch.stack(ps).mean(0).cpu().numpy(), "spread": H.std(1, unbiased=False).cpu().numpy(),
                 "n1": (one_step(stepper, f, seed=0) * M).cpu().numpy()}
            if sig:
                r["sig"] = torch.cat(sig, 1).mean(1).sqrt().cpu().numpy()
            res[name] = r
    torch.backends.cudnn.benchmark = bench
    tot = time.time() - t0
    log(f"infer {split}: {len(idx)} frames x {len(models)} models, encode {enc_s:.0f} s "
        f"(steady {steady or 0:.0f} img/s after the first batch), decode {tot - enc_s:.0f} s, loader wait {100 * tw / max(enc_s, 1e-9):.0f} %")
    return res, {"n": int(len(idx)), "encode_s": enc_s, "total_s": tot, "decode_s": tot - enc_s,
                 "img_per_s_encode": len(idx) / max(enc_s, 1e-9), "img_per_s_steady": steady,
                 "first_batch_s": (t_first - t0) if t_first else None,
                 "loader_wait_share": tw / max(enc_s, 1e-9), "n_models": len(models)}


class _OsmStep:
    """IRS stepper for the O2 GeoFlowD (official decode, original head)."""
    kind = "orig"

    def __init__(self, g):
        self.g = g

    def step(self, f, q):
        import torch.nn.functional as F
        mu_r, _, mu_vec, _ = self.g.base.decode(f, None, q)
        return torch.exp(mu_r) * F.normalize(mu_vec, p=2, dim=1), None, None


def save_unit(tag, name, split, arrays, ck_sha, extra=None):
    return _save_unit(tag, name, split, arrays, CHASH, ck_sha, extra)


def run_units(tag, specs, splits, seeds=(0, 1, 2), idx_of=None):
    """specs: {name: (builder(), kind, ckpt_path)}; computes every missing (name, split) unit, one pass per split."""
    set_torch_flags()
    shas = {n: sha256_file(c) for n, (_, _, c) in specs.items()}
    prog = Progress(f"infer/{tag}", len(splits))
    stats = {}
    with Heartbeat(f"infer_{tag}", gpu_stage=True) as hb:
        for sp in splits:
            todo = {n: v for n, v in specs.items() if not unit_done(unit_path(tag, n, sp), CHASH, shas[n])}
            if not todo:
                prog.unit_done(skipped=True); log(f"infer {tag}/{sp}: all units present"); continue
            models = {n: (b().to(DEV), k) for n, (b, k, _) in todo.items()}
            res, st = run_pass(models, sp, None if idx_of is None else idx_of(sp), seeds=seeds, hb=hb)
            for n, r in res.items():
                save_unit(tag, n, sp, r, shas[n], {"split": sp, "stats": st})
            stats[sp] = st
            del models; torch.cuda.empty_cache(); prog.unit_done()
    return stats


# ---------------------------------------------------------------- checks
@torch.no_grad()
def check_engine(net, kind, split, n_check=200, osm=False):
    """Run twice: strict FP32 (cuDNN TF32 off) = the gate, and with the round's default flags (cuDNN TF32 on) = reported.
    Under TF32 convolutions a 1-ulp input difference (CPU vs GPU normalisation) already moves features by ~2e-3
    relative (full run: 0.0053 on |f| <= 2.9), so the exactness of the cache path is judged in strict FP32 (as in L1)."""
    tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        strict = _check_engine(net, kind, split, n_check, osm)
        torch.backends.cudnn.allow_tf32 = tf32
        dflt = _check_engine(net, kind, split, n_check, osm)
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
    r = dict(strict)
    r["mode"] = "strict FP32 (gate)"
    r["default_tf32_conv"] = {k: dflt[k] for k in ("output_max_abs_diff", "output_rel_rms", "dense_main_agreement_0p1m") if k in dflt}
    r["default_tf32_conv"]["rel_max"] = dflt["output_max_abs_diff"] / max(1.0, dflt["output_abs_max"])
    r["checks"]["default_tf32_rel_max_le_1e-2"] = r["default_tf32_conv"]["rel_max"] <= 1e-2
    r["pass"] = all(r["checks"].values())
    return r


@torch.no_grad()
def _check_engine(net, kind, split, n_check=200, osm=False):
    torch.backends.cudnn.benchmark = False
    """Tier-1 cache path vs the OFFICIAL test dataset (PNG decode + PIL ops) on n_check frames: input |diff| and
    encoder-output |diff|; decode(extract_features) == forward on one batch (official model)."""
    import sys
    from v_common import GEOFLOW_DIR, KITTI_ROOT
    sys.path.insert(0, str(GEOFLOW_DIR))
    from kitti import data as kd, utils as ku
    fr = load_frames(split); n = len(fr["key"])
    idx = np.linspace(0, n - 1, min(n_check, n)).astype(int)
    tmp = OUT / "infer" / f"_lines_{split}.txt"; tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text("\n".join(fr["line"][idx]) + "\n")
    side = ku.get_process_satmap_sidelength()
    tf = (kd._build_transform((side, side), augment=False), kd._build_transform((256, 1024), augment=False))
    if osm:
        from osm_dataset import OSMTestDataset
        ds = OSMTestDataset(root=str(KITTI_ROOT), file=str(tmp), transform=tf, osm_root=str(KITTI_ROOT / "osm"), mode="osm")
    else:
        ds = kd.SatGrdDatasetTest(root=str(KITTI_ROOT), file=str(tmp), transform=tf)
    dl = DataLoader(ds, batch_size=25, shuffle=False, num_workers=int(os.environ.get("INFER_WORKERS", 4)))
    ev = EvalSet(split, idx, osm); in_d = out_d = 0.0; fmax = 0.0; k0 = 0; fwd = None; agree = n_dec = 0; se = sa = 0.0
    with eval_mode(net):
        for b in dl:
            sat_o, grd_o = b[0].to(DEV), b[2].to(DEV); B = sat_o.shape[0]
            items = [ev[k] for k in range(k0, k0 + B)]; k0 += B
            crop = torch.stack([x[0] for x in items]).to(DEV); grd = torch.stack([x[1] for x in items]).to(DEV)
            sat_c = gpu_norm(crop); g_c = gpu_norm(grd)
            if osm:
                sat_c = torch.cat((torch.zeros_like(sat_c), gpu_osm(torch.stack([x[2] for x in items]).to(DEV))), 1)
            in_d = max(in_d, float((sat_c - sat_o).abs().max()), float((g_c - grd_o).abs().max()))
            if kind == "dense":
                # compare the continuous output (logits); the decoded position contains an argmax, so a 1-ulp input
                # difference can move it by a cell on near-ties -> only its agreement rate is required (>= 99 %)
                from dense_head import decode
                la, lc = net.logits(*net.maps(sat_o, grd_o)), net.logits(*net.maps(sat_c, g_c))
                ma, mc = decode(la, net.geom)["main"], decode(lc, net.geom)["main"]
                agree += int(((ma - mc).norm(dim=1) <= 0.1).sum()); n_dec += int(ma.shape[0])
                a, c = la, lc
            else:
                enc = (lambda s, g: net.fvis(*net.maps(s, g))) if kind == "osm" else net.encode
                a, c = enc(sat_o, grd_o), enc(sat_c, g_c)
            out_d = max(out_d, float((a - c).abs().max())); fmax = max(fmax, float(a.abs().max()))
            se += float(((a - c) ** 2).sum()); sa += float((a ** 2).sum())
            if fwd is None and kind in ("aniso", "orig"):
                q = torch.rand(B, 2, device=DEV) * 2 - 1
                full = net.base(sat_o, grd_o, coord=q)
                dec = net.base.decode(net.base.extract_features(sat_o, grd_o)[0], None, q)
                fwd = max(float((x - y).abs().max()) for x, y in zip(full, dec))
                net.base.eval()
    r = {"n": int(len(idx)), "input_max_abs_diff": in_d, "output_max_abs_diff": out_d, "output_abs_max": fmax,
         "output_compared": "logits" if kind == "dense" else "encoder features", "decode_vs_forward_max_abs_diff": fwd,
         "output_rel_rms": (se / max(sa, 1e-30)) ** 0.5}
    if n_dec:
        r["dense_main_agreement_0p1m"] = agree / n_dec
    r["checks"] = {"input": in_d <= 1e-5, "output": out_d <= 5e-4 * max(1.0, fmax), "forward": fwd is None or fwd < 1e-3,
                   "dense_agreement": (agree / n_dec >= 0.99) if n_dec else True}
    r["pass"] = all(r["checks"].values())
    return r


@torch.no_grad()
def latency(nets, n=200, warm=30):
    """Batch-1 single-frame inference (encode + IRS N10 R5), interleaved between models; median / p90 ms."""
    from aniso_head import irs
    sat = torch.randn(1, 3, 512, 512, device=DEV); grd = torch.randn(1, 3, 256, 1024, device=DEV)
    t = {k: [] for k in nets}
    torch.backends.cudnn.benchmark = False            # same algorithms for every model (no autotune noise)
    with eval_mode(*[m.g if hasattr(m, "g") else m for m in nets.values()]):
        for r in range(warm + n):
            for k, m in nets.items():
                torch.cuda.synchronize(); t0 = time.perf_counter()
                f = m.encode(sat, grd); q, _, _ = irs(m, f, seed=r, N=10, R=5)
                torch.cuda.synchronize()
                if r >= warm:
                    t[k].append((time.perf_counter() - t0) * 1e3)
    return {k: {"median_ms": float(np.median(v)), "p90_ms": float(np.percentile(v, 90)),
                "params": int(sum(p.numel() for p in nets[k].parameters()))} for k, v in t.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--splits", default="sval,test1,test2")
    a = ap.parse_args()
    from v_specs import teacher_specs
    run_units(a.tag, teacher_specs(), a.splits.split(","))


if __name__ == "__main__":
    main()
