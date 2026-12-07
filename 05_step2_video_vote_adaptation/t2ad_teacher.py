#!/usr/bin/env python3
"""T2AD B2 / B3 teachers through the unchanged V2 round-0 code (v2_teacher.py, imported, not copied).

    python t2ad_teacher.py setup                                   copies of the V2 chains / hold-out (sha-asserted)
    V1_HIDE_GT=1 python t2ad_teacher.py rollouts --ckpt STAGEA [--k 8]   B2: stage-A rollouts around the correlated prior
    V1_HIDE_GT=1 python t2ad_teacher.py labels                     B2: beta / de-prior / OXTS pose graph / GM + RTS / LOO / k_d
    V1_HIDE_GT=1 python t2ad_teacher.py prioronly                  B3: prior-only labels for the official and correlated priors

Wiring (no change to v2_teacher's arithmetic):
- v2_teacher.V2 -> OUT/v2 of this round; the B2 teacher directory is OUT/v2/teacher_corr_r0 (v2_teacher NAME = "corr").
- Chains (odo_full) and the hold-out mask of test2 are the V2 round-0 files, copied (sha-asserted) under the names of both
  test2 and test2_corr; the hold-out frames stay zero-information nodes exactly as in round 0.
- Rollout deltas: v2_teacher.rollout_params keyed by the split index of test2 (test2_corr = the same frames), so the K - 1
  crop shifts around each frame's prior are the round-0 draws; only the deployment prior differs.
- Rollout 0 = the deployment crop of test2_corr (Tier-1-style cache made by t2ad_priors.py), K = 8 (smoke too).
- B3 (prior-only unaries): label_split with K = 1, the rollout = the deployment crop centre c_t (beta = 0 because K < 2,
  MAD = 0) and a constant student sigma of 1 m per axis (so no image enters, not even through the weights); the k_d
  calibration, GM IRLS, RTS and exact LOO are the same code. Written to OUT/t2ad/B3/labels_<split>_prioronly.npz.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from types import SimpleNamespace

import numpy as np

import diag_common as D
import v2_teacher as VT
from v_common import OUT, atomic_write_json, fail, log

VT.V2 = OUT / "v2"
VS = "test2_corr"
B3 = OUT / "t2ad" / "B3"
_orig_rollout_params = VT.rollout_params


def _rollout_params(P0, h, sp, r, k):
    return _orig_rollout_params(P0, h, "test2" if sp == VS else sp, r, k)


VT.rollout_params = _rollout_params


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def cmd_setup(a):
    VT.V2.mkdir(parents=True, exist_ok=True); out = {}
    for src_name, dsts in ((f"odo_full_test2.npz", ("odo_full_test2.npz", f"odo_full_{VS}.npz")), ("holdout_test2.npy", ("holdout_test2.npy", f"holdout_{VS}.npy"))):
        src = D.V2T / src_name
        if not src.exists():
            fail("t2ad_setup", f"{src} missing (V2 round-0 chains / hold-out)", 5)
        for dn in dsts:
            dst = VT.V2 / dn
            if not dst.exists() or sha(dst) != sha(src):
                shutil.copyfile(src, dst)
            if sha(dst) != sha(src):
                fail("t2ad_setup", f"copy {dn} differs")
            out[dn] = {"src": str(src), "sha256": sha(src)}
    atomic_write_json(VT.V2 / "t2ad_setup.json", out)
    log(f"t2ad teacher setup: {len(out)} files copied from {D.V2T}")


def cmd_rollouts(a):
    VT.NAME["v"] = "corr"
    VT.cmd_rollouts(SimpleNamespace(round=0, ckpt=a.ckpt, k=a.k, splits=VS))


def cmd_labels(a):
    VT.NAME["v"] = "corr"
    VT.cmd_labels(SimpleNamespace(round=0, splits=VS, tag="labels"))


def cmd_prioronly(a):
    import os
    from v_frames import load_frames, load_prior
    if os.environ.get("V1_HIDE_GT") != "1":
        fail("t2ad_hide_gt", "prior-only labels must run with V1_HIDE_GT=1")
    B3.mkdir(parents=True, exist_ok=True); info = {}
    for sp in ("test2", VS):
        pr = load_prior(sp); n = len(load_frames(sp)["key"]); C = pr["C"]
        L = VT.label_split(sp, C[None].copy(), C[None].copy(), np.ones((1, n, 2)), "zero", info)
        tmp = B3 / f"labels_{sp}_prioronly.tmp.npz"; np.savez(tmp, **L); os.replace(tmp, B3 / f"labels_{sp}_prioronly.npz")
        bad = int((~np.all(np.isfinite(L["t"]), 1)).sum())
        info[sp]["n_nonfinite_t"] = bad
        log(f"t2ad B3 prior-only labels {sp}: coverage {info[sp]['coverage_adapted']:.2f}, k_d {list(info[sp]['k_d'].values())[:3]}, non-finite t {bad}")
    atomic_write_json(B3 / "labels_prioronly.json", info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("setup", "rollouts", "labels", "prioronly"))
    ap.add_argument("--ckpt", default=None); ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    {"setup": cmd_setup, "rollouts": cmd_rollouts, "labels": cmd_labels, "prioronly": cmd_prioronly}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
