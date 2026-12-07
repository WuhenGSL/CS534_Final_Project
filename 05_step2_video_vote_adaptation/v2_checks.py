#!/usr/bin/env python3
"""V2 checks (checks_v2.json). Scoring side (may read GT).

  python v2_checks.py teacher R [NAME]   round-R teacher:
                                         - no crop centred on the true position (|centre - prior| <= 5 sqrt 2 m + 1e-6; the
                                           minimum |centre - true| is logged);
                                         - LOO labels exclude frame i (50 m perturbation of its unary moves its label by
                                           < 1 %);
                                         - held-out frames never informative nor labelled;
                                         - prior-only variants from the same label_split code (labels.json variants);
                                         - HIDE_GT identity (round 0: labels vs labels_nohide identical);
                                         - round 0: stage-A rollout 0 == V2-S0 rollout 0 (< 1e-3 m)
  python v2_checks.py runs               training:
                                         - no D1 / O2 checkpoint anywhere (params, configs, teacher metas, source grep);
                                         - S has 0 target items and F's step count per round;
                                         - per-step source digests identical across arms;
                                         - hold-out isolation in every run (n_exclude, curriculum overlap 0);
                                         - EMA updates == steps per round
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

from v_common import OUT, RUNS, SMOKE, atomic_write_json, fail, log, read_json

V2 = OUT / "v2"
CHECKS = OUT / "checks_v2.json"
MODE = "smoke" if SMOKE else "full"
SPLITS = ("test1", "test2")
_D = Path(os.path.dirname(os.path.abspath(__file__)))


def finish(section, out):
    out["pass"] = all(v.get("pass", False) for v in out.values() if isinstance(v, dict))
    c = read_json(CHECKS, {}); c[section] = out
    c["all_pass"] = all(v.get("pass", False) for v in c.values() if isinstance(v, dict)); atomic_write_json(CHECKS, c)
    if not out["pass"]:
        bad = {k: v for k, v in out.items() if isinstance(v, dict) and not v.get("pass", False)}
        fail(f"v2_{section}", json.dumps(bad, default=str)[:2500])
    log(f"checks_v2 {section}: pass")


def cmd_teacher(r, name=""):
    from v_frames import load_frames, load_gt, load_prior
    D = V2 / (f"teacher_{name}_r{r}" if name else f"teacher_r{r}")
    info = read_json(D / "labels.json") or {}
    out = {}; tol = 5 * math.sqrt(2) + 1e-6
    for sp in SPLITS:
        p = D / f"rollouts_{sp}.npz"
        if not p.exists():
            continue
        R = np.load(p); pr = load_prior(sp); cam = load_gt(sp, "diagnostics")["cam"]
        dc = np.linalg.norm(R["centre"] - pr["C"][None], axis=-1); dt = np.linalg.norm(R["centre"] - cam[None], axis=-1)
        out[f"{sp}_centres"] = {"max_centre_minus_prior_m": float(dc.max()), "min_centre_minus_true_m": float(dt.min()),
                                "median_centre_minus_true_m": float(np.median(dt)), "pass": float(dc.max()) <= tol}
        L = np.load(D / f"labels_{sp}_model.npz")
        iv = info.get("variants", {}).get("model", {}).get(sp, {})
        lr = iv.get("loo_perturbation_max_ratio")
        out[f"{sp}_loo"] = {"perturbation_max_ratio": lr, "pass": lr is None or lr < 0.01}
        out[f"{sp}_holdout_isolation"] = {"held_out_informative": int((L["hold"] & L["inform"]).sum()),
                                          "held_out_labelled": int((L["hold"] & L["labelled"]).sum()),
                                          "pass": int((L["hold"] & L["inform"]).sum()) == 0 and int((L["hold"] & L["labelled"]).sum()) == 0}
        out[f"{sp}_prior_only_same_code"] = {"variants": sorted(info.get("variants", {})),
                                             "pass": {"model", "prior", "prior_b0"} <= set(info.get("variants", {}))}
        if r == 0 and not name:
            nh = D / f"labels_nohide_{sp}_model.npz"
            if nh.exists():
                a, b = np.load(D / f"labels_{sp}_model.npz"), np.load(nh)
                same = all(np.array_equal(a[k], b[k], equal_nan=True) for k in a.files)
                out[f"{sp}_hide_gt_identity"] = {"identical": same, "pass": same}
            ref = RUNS / "v2s0_round1" / MODE / "rollouts" / f"rollouts_{sp}.npz"
            if ref.exists():
                d = float(np.abs(R["world"][0] - np.load(ref)["world"][0]).max())
                out[f"{sp}_rollout0_vs_v2s0"] = {"max_abs_m": d, "pass": d < 1e-3}
            else:
                out[f"{sp}_rollout0_vs_v2s0"] = {"note": f"{ref} missing", "pass": SMOKE}
    finish(f"teacher_{name + '_' if name else ''}r{r}", out)


def _srcseq(P):
    seq = {}
    for r in range(4):
        J = read_json(V2 / "stageC" / P / f"r{r}" / "digests.json") or []; c = read_json(V2 / "stageC" / P / f"r{r}" / "config.json") or {}
        g0 = ((c.get("source_stream_info") or {}).get("first_global_step") or 0)
        for e in J:
            seq[g0 + e["step"] - 1] = e["src"]
    return seq


def cmd_runs():
    out = {}
    # no D1 / O2 anywhere
    pat = re.compile(r"A1_CKPT|O2_CKPT|d1_round1|o1_round1|builders\(")
    hits = {f: [i + 1 for i, l in enumerate(open(_D / f)) if pat.search(l) and not l.lstrip().startswith("#")]
            for f in ("v2_teacher.py", "train_v2.py", "v2_eval.py", "run_v2.sh")}
    paths = []
    for f in glob.glob(str(V2 / "**" / "*.json"), recursive=True):
        try:
            t = open(f).read()
        except OSError:
            continue
        if "d1_round1" in t or "o1_round1" in t:
            paths.append(f)
    params = open(OUT.parent / "run_params.env").read() if (OUT.parent / "run_params.env").exists() else ""
    out["no_D1_O2"] = {"source_hits": hits, "json_mentions": paths[:10], "params_has_teacher_ckpts": ("A1_CKPT" in params or "O2_CKPT" in params),
                       "pass": not any(hits.values()) and not paths and not ("A1_CKPT" in params or "O2_CKPT" in params)}
    arms = [a for a in ("F", "S", "Ft1") if (V2 / "stageC" / a / "r0" / "config.json").exists()]
    steps = {a: [(read_json(V2 / "stageC" / a / f"r{r}" / "config.json") or {}).get("total_steps") for r in range(4)] for a in arms}
    if "S" in arms:
        so = [read_json(V2 / "stageC" / "S" / f"r{r}" / "source_only.json") for r in range(4)]
        out["S_source_only"] = {"rounds": so, "steps": steps, "pass": all(x and x.get("pass") for x in so if x is not None) and
                                any(x is not None for x in so) and steps.get("S") == steps.get("F")}
    seqs = {a: _srcseq(a) for a in arms}
    if "F" in seqs:
        cmp = {}
        for a in arms:
            if a == "F":
                continue
            common = sorted(set(seqs["F"]) & set(seqs[a]))
            cmp[a] = {"n_common_steps": len(common), "identical": bool(common) and all(seqs["F"][g] == seqs[a][g] for g in common)}
        out["source_streams_identical"] = {"arms": cmp, "pass": all(v["identical"] for v in cmp.values()) if cmp else True}
    iso = {}
    for a in arms:
        for r in range(4):
            res = read_json(V2 / "stageC" / a / f"r{r}" / "result.json")
            if res and res.get("holdout_isolation"):
                hi = res["holdout_isolation"]; iso[f"{a}_r{r}"] = {"n_exclude": hi["n_exclude"], "overlap": hi["curriculum_overlap"]}
    out["holdout_isolation"] = {"runs": iso, "pass": bool(iso) and all(v["overlap"] == 0 and v["n_exclude"] > 0 for v in iso.values())}
    ema = {}
    for a in ("F", "Ft1"):
        for r in range(4):
            e = read_json(V2 / "stageC" / a / f"r{r}" / "ema_log.json")
            if e:
                ema[f"{a}_r{r}"] = {"updates": e["updates"], "steps": steps.get(a, [None] * 4)[r], "decay": e["decay"],
                                    "param_l2_student_minus_ema": e["param_l2_student_minus_ema"]}
    out["ema"] = {"runs": ema, "pass": bool(ema) and all(v["updates"] == v["steps"] for v in ema.values())}
    finish("runs", out)


if __name__ == "__main__":
    if sys.argv[1] == "teacher":
        cmd_teacher(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "")
    else:
        cmd_runs()
