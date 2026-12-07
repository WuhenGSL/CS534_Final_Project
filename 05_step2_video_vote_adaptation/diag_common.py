"""Shared code of the two distillation diagnostics (diag1_fit.py, diag2_probe.py).

Teacher = V2 round-0 (stage-A teacher, K = 8 rollouts around the deployment prior, de-priored, GM pose graph with OXTS,
exact leave-self-out label t_i in world metres), file v2_round1/<mode>/v2/teacher_r0/labels_<split>_model.npz, copied
here and sha-asserted. Coordinates: the teacher world position (float64 UTM metres, local per drive in the pose graph)
is mapped with the frame's deployment prior (prior_<split>.npz: crop centre C, crop axes ex / ey, world) into the
metres of the deployment-prior crop: p = [(t - C).ex, (t - C).ey] in float64, then float32. The student's deployed
output is in the same frame: IRS on the cached deployment-prior crop, crop metres (x = deployed forward = ex,
y = ex rotated, i.e. ey). The crop centre is the prior position; no GT position or GT heading enters.

Deployed decode used by both diagnostics: aniso_head.irs semantics (IRS a0.5, N = 10 starts, R = 5, mean of the final
hypotheses x M) with per-frame fixed starts (torch.Generator seeded by DEC_SEED, split code and frame index), so a
frame's output does not depend on its batch. irs_fixed() is the same arithmetic without no_grad (differentiable).
"""
from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np

from v_common import OUT, RUNS, SMOKE, atomic_write_json, fail, log

MODE = "smoke" if SMOKE else "full"
V2T = RUNS / "v2_round1" / MODE / "v2"
DG = OUT / "diag"
SPLITS = ("test1", "test2")
SCODE = {"test1": 1, "test2": 2, "sval": 3, "test2_corr": 2}   # T2AD: test2_corr = the test2 frames under the correlated prior (same starts)
DEC_SEED = 20261125
N_START, R_IT, ALPHA = 10, 5, 0.5


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def copy_refs():
    """Teacher files of V2 round 0 (+ chains, hold-out, curriculum) copied into OUT/diag/ref (sha-asserted)."""
    (DG / "ref").mkdir(parents=True, exist_ok=True); out = {}
    files = [V2T / "teacher_r0" / f"labels_{sp}_model.npz" for sp in SPLITS] + [V2T / "teacher_r0" / "labels.json", V2T / "teacher_r0" / "curriculum_F.npz"]
    files += [V2T / f"odo_full_{sp}.npz" for sp in SPLITS] + [V2T / f"holdout_{sp}.npy" for sp in SPLITS]
    for src in files:
        if not src.exists():
            fail("diag_refs", f"{src} missing (V2 {MODE} round-0 teacher needed)", 5)
        dst = DG / "ref" / src.name
        if not dst.exists() or sha(dst) != sha(src):
            shutil.copyfile(src, dst)
        if sha(dst) != sha(src):
            fail("diag_refs", f"copy of {src.name} differs")
        out[str(src)] = sha(src)
    atomic_write_json(DG / "ref" / "sha256.json", out)
    return out


def teacher_crop(sp):
    """(T (n, 2) float32 deployment-prior-crop metres, NaN where unlabelled; labelled mask; round-trip error m)."""
    from v_frames import load_prior
    L = np.load(DG / "ref" / f"labels_{sp}_model.npz"); pr = load_prior(sp)
    t = np.asarray(L["t"], np.float64); lab = np.asarray(L["labelled"], bool) & np.all(np.isfinite(t), 1)
    d = t - pr["C"]; T = np.stack([(d * pr["ex"]).sum(1), (d * pr["ey"]).sum(1)], 1)
    back = pr["C"] + T[:, :1] * pr["ex"] + T[:, 1:2] * pr["ey"]
    rt = float(np.nanmax(np.abs(back[lab] - t[lab]))) if lab.any() else 0.0
    T = T.astype(np.float32); T[~lab] = np.nan
    return T, lab, rt


def check_vs_curriculum(sp, T):
    """V2 curriculum p0 (crop metres of the same labels) must equal T on its rows."""
    C = np.load(DG / "ref" / "curriculum_F.npz"); k = SCODE[sp] - 1
    m = C["split"] == k
    if not m.any():
        return None
    return float(np.nanmax(np.abs(C["p0"][m] - T[C["idx"][m]])))


def starts(sp, idx):
    """Per-frame fixed IRS starts (len(idx), N, 2) in [-1, 1)."""
    import torch
    return torch.stack([torch.rand(N_START, 2, generator=torch.Generator().manual_seed(DEC_SEED * 1000 + SCODE[sp] * 100000 + int(i))) * 2 - 1
                        for i in idx])


def irs_fixed(model, f, q0, R=R_IT, alpha=ALPHA):
    """aniso_head.irs arithmetic with given starts (S, N, 2); differentiable. Returns crop metres (S, 2)."""
    from aniso_head import M
    S, N = q0.shape[:2]
    q = q0.to(f.device); fr = f.repeat_interleave(N, 0)
    for _ in range(R):
        mu, _, _ = model.step(fr, q.reshape(S * N, 2))
        q = q + alpha * mu.view(S, N, 2)
    return q.mean(1) * M


def load_inputs(sp, idx):
    """uint8 crop / ground of the deployment-prior crop (Tier-1 caches), HWC."""
    from v_cache import SHAPES, cache_path
    from v_frames import load_frames
    n = len(load_frames(sp)["key"])
    cr = np.memmap(cache_path("crop", sp), dtype=np.uint8, mode="r", shape=(n, *SHAPES["crop"]))
    gr = np.memmap(cache_path("ground", sp), dtype=np.uint8, mode="r", shape=(n, *SHAPES["ground"]))
    return np.stack([np.asarray(cr[i]) for i in idx]), np.stack([np.asarray(gr[i]) for i in idx])


def stage_a():
    from v_common import read_json
    return (read_json(OUT / "stageA" / "decision.json") or {})["selected_ckpt"]


def dumps(x):
    return json.dumps(x, default=str)
