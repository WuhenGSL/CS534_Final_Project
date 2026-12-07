#!/usr/bin/env python3
"""V2-S0 checks (checks_v2s0.json). Scoring-side module: may read GT.

  python v2s0_checks.py repro     rollout 0 of stage A / best.pth reproduces V1-main's stage-A acceptance evaluation on
                                  sval / test1 / test2 (max |delta 2D mean| < 0.01 m; full run: best.pth test1 0.81 and
                                  test2 8.33 at 2 decimals)
  python v2s0_checks.py chains    chain segmentation logged; odometry compounding:
                                  - forward-backward round trip along every chain < 1e-3 m;
                                  - compounded OXTS displacement == GT displacement over the chain < 1e-3 m
  python v2s0_checks.py votes     - no GT access on the label path: grep of v2s0_rollouts.py / v2s0_votes.py for GT readers;
                                  - the production votes ran with V1_HIDE_GT=1;
                                  - the identity re-run (ideal OXTS, GT not hidden) gives identical votes;
                                  - LOO votes never contain frame i (asserted in v2s0_votes.py, 0 violations recorded);
                                  - windowed V-PG over the whole chain == the exact dense LOO solution on sampled chains
                                    (< 1e-4 m); the deviation from fuse()'s x_loo (1e8 diffuse start) is recorded
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from v_common import OUT, SMOKE, fail, log, read_json
from v2s0_prep import merge_checks

SPLITS = ("sval", "test1", "test2")
_D = Path(os.path.dirname(os.path.abspath(__file__)))


def _finish(section, out):
    out["pass"] = all(v.get("pass", False) for v in out.values() if isinstance(v, dict))
    merge_checks(section, out)
    if not out["pass"]:
        bad = {k: v for k, v in out.items() if isinstance(v, dict) and not v.get("pass", False)}
        fail(f"v2s0_{section}", json.dumps(bad, default=str)[:2500])
    log(f"checks_v2s0 {section}: pass")


def cmd_repro():
    from eval_v import errs
    acc = (read_json(OUT / "stageA" / "acceptance.json") or {}).get("splits", {})
    out = {}
    for sp in SPLITS:
        R = np.load(OUT / "rollouts" / f"rollouts_{sp}.npz")
        for nm, key in (("stageA", "pred0_stageA"), ("best", "pred0_best")):
            tot, lat, lon = errs(R[key], sp)
            ref = ((acc.get(sp) or {}).get(nm) or {}).get("mean")
            d = abs(float(tot.mean()) - ref) if ref is not None else None
            out[f"{nm}@{sp}"] = {"now_mean": float(tot.mean()), "v1_main_mean": ref, "abs_diff": d,
                                 "pass": d is not None and d < 0.01}
    if not SMOKE:
        out["best_published"] = {"test1": round(out["best@test1"]["now_mean"], 2), "test2": round(out["best@test2"]["now_mean"], 2),
                                 "pass": round(out["best@test1"]["now_mean"], 2) == 0.81 and round(out["best@test2"]["now_mean"], 2) == 8.33}
    _finish("repro", out)


def cmd_chains():
    from v_frames import load_frames, load_gt, load_odo
    from v2s0_votes import new_chains
    out = {}
    for sp in SPLITS:
        fr = load_frames(sp); odo = load_odo(sp); cam = load_gt(sp, "diagnostics")["cam"]
        chains, nxt, seg, pos = new_chains(fr, odo)
        rt = 0.0; gt_dev = 0.0
        for ch in chains:
            if len(ch) < 2:
                continue
            d = odo["delta"][ch[:-1]]
            o = np.concatenate([np.zeros((1, 2)), np.cumsum(d, 0)])
            back = o[-1] - np.cumsum(d[::-1], 0)[-1]
            rt = max(rt, float(np.abs(back).max()))
            gt_dev = max(gt_dev, float(np.abs((cam[ch] - cam[ch[0]]) - o).max()))
        L = np.array([len(c) for c in chains])
        out[sp] = {"n_frames": int(len(seg)), "n_chains": int(len(chains)), "len_hist": {"1": int((L == 1).sum()), "2-9": int(((L >= 2) & (L < 10)).sum()),
                   "10-99": int(((L >= 10) & (L < 100)).sum()), ">=100": int((L >= 100).sum())}, "median_len": float(np.median(L)),
                   "round_trip_max_m": rt, "oxts_vs_gt_chain_max_m": gt_dev, "pass": rt < 1e-3 and gt_dev < 1e-3}
        log(f"chains {sp}: {len(chains)} chains, median length {np.median(L):.0f}, round trip {rt:.1e} m")
    _finish("chains", out)


def cmd_votes():
    pat = re.compile(r"load_gt|\blabels\(|gt_[a-z0-9]+\.npz|official_label_m|eval_v")
    hits = {f: [i + 1 for i, l in enumerate(open(_D / f)) if pat.search(l) and not l.lstrip().startswith("#")]
            for f in ("v2s0_rollouts.py", "v2s0_votes.py")}
    # docstrings mention no GT readers; the pattern matches code only if a GT reader is called
    out = {"grep_gt_readers": {"hits": hits, "pass": not any(hits.values())}}
    for sp in SPLITS:
        J = read_json(OUT / "votes" / f"votes_{sp}.json") or {}
        Jn = read_json(OUT / "votes" / f"votes_nohide_{sp}.json") or {}
        a = np.load(OUT / "votes" / f"votes_{sp}.npz"); b = np.load(OUT / "votes" / f"votes_nohide_{sp}.npz")
        keys = [k for k in b.files if k.endswith("__ideal")]
        same = bool(keys) and all(k in a.files and np.array_equal(a[k], b[k], equal_nan=True) for k in keys)
        inf = J.get("info", {})
        loo = sum(v.get("loo_violations", 0) for v in inf.values())
        eq = max(v.get("pg_window_vs_dense_max_abs_m", 1.0) for v in inf.values()) if inf else None
        nd = sum(v.get("n_dense_chains_checked", 0) for v in inf.values())
        ef = max(v.get("pg_window_vs_fuse_max_abs_m", 0) for v in inf.values()) if inf else None
        out[sp] = {"hide_gt": J.get("hide_gt"), "identity_rerun_identical": same, "n_ideal_configs": len(keys),
                   "loo_violations": loo, "pg_window_vs_dense_exact_max_abs_m": eq, "n_dense_chains_checked": nd,
                   "pg_window_vs_fuse_max_abs_m (diagnostic; fuse's 1e8 diffuse start)": ef,
                   "pass": bool(J.get("hide_gt")) and same and loo == 0 and eq is not None and eq < 1e-4 and nd > 0}
    _finish("votes", out)


if __name__ == "__main__":
    {"repro": cmd_repro, "chains": cmd_chains, "votes": cmd_votes}[sys.argv[1]]()
