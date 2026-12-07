#!/usr/bin/env python3
"""V1c budget: projection from the V1c smoke throughput + V1-main / V1b FULL-run timings (same code paths, full-size
splits), budget gate (exit 3 if > cap 16 h), and the re-projection before every full-run stage.

  python v1c_budget.py project     (SMOKE=1)  -> smoke/projection.json + smoke/budget_gate.json
  python v1c_budget.py check NAME  (full)     elapsed + remaining (x measured / projected ratio of finished training
                                              stages, >= 1) <= cap, else exit 3 with a proposal
Components (h): caches, checks, A0 (2 heads-only epochs), Ap (20 epochs + 10 checkpoint evaluations), Bp (teacher (a)
on 3 splits + fusion P1 / P1-H), P1H and P1 (6 rounds each: steps x stage-C step + 3 evaluations / round + EM), final, report.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

from v_common import OUT, RUNS, atomic_write_json, log, read_json
from v_budget import full_sizes

R = RUNS / os.environ.get("V_ROUND", "v1cq_round1")
SM, FU = R / "smoke", R / "full"
CAP = float(os.environ.get("BUDGET_CAP_H", 16)); BUD = float(os.environ.get("BUDGET_GPU_H", 13))
V1F, V1BF = RUNS / "v1_round1" / "full", RUNS / "v1b_round1" / "full"
TRAIN = ("A0", "Ap", "P1H", "P1")


def per_ckpt_eval_s(N):
    """Per-checkpoint evaluation (sval + test1 + test2) measured in V1b's full run (same engine)."""
    secs = []
    for P in ("P1C0", "P1C1"):
        for r in range(4):
            f = V1BF / "stageC" / P / f"r{r}" / "selection_log.jsonl"
            if f.exists():
                for l in open(f):
                    j = json.loads(l)
                    if "eval_s" in j:
                        secs.append(j["eval_s"])
    return (float(np.median(secs)), "V1b full per-checkpoint eval_s median") if secs else (0.035 * (N["sval"] + N["test1"] + N["test2"]) + 60, "default 35 ms / frame")


def project():
    N = full_sizes()
    tA = read_json(SM / "stageA" / "tp" / "throughput.json"); tC = read_json(SM / "stageC" / "tp" / "throughput.json")
    if not tA or not tC:
        log("projection: throughput files missing"); sys.exit(2)
    sA, sC = tA["combined_mean_step_s_50_150"], tC["combined_mean_step_s_50_150"]
    ev, ev_src = per_ckpt_eval_s(N)
    st1, st1b = read_json(V1F / "stage_times.json", {}), read_json(V1BF / "stage_times.json", {})
    ems = [v["dur_s"] for d in (st1, st1b) for k, v in d.items() if k.startswith(("EM_P1_", "EM_P1C0_", "EM_P1C1_")) and "dur_s" in v]
    em = float(np.median(ems)) if ems else 900.0
    teach = st1.get("teachers", {}).get("dur_s", 1800.0) / 4 + st1.get("stageB", {}).get("dur_s", 900.0) * 1.5   # 1 of 4 models + P1-H fusion
    rows = {"ground": N["strain"] + N["sval"] + N["test1"] + N["test2"], "tile": N["strain"], "crop": N["sval"] + N["test1"] + N["test2"]}
    cache_s = 0.0
    for kind, n in rows.items():
        rates = [read_json(p, {}).get("rows_per_s") for p in (V1F / "cache_meta").glob(f"{kind}_*.json")]
        rates = [r for r in rates if r]
        cache_s += n / (min(rates) if rates else 40.0) + 120
    z = np.load(V1F / "stageC" / "P1" / "curriculum_r0.npz")
    n_round = [int(k) for k in z["n_round"]]
    fr_idx = (0, 1, 2, 3, 3, 3); epr = int(os.environ.get("EPOCHS_PER_ROUND", 6))
    steps_p1 = sum(epr * math.ceil(n_round[i] / 40) for i in fr_idx)
    steps_h = sum(epr * math.ceil(0.8 * n_round[i] / 40) for i in fr_idx)
    nA = math.ceil(N["strain"] / 80)
    P = {"caches": cache_s, "checks": 1500.0,
         "A0": 2 * nA * sA + 2 * ev, "Ap": 20 * nA * sA + 10 * ev + 600, "Bp": teach,
         "P1H": steps_h * sC + 18 * ev + 6 * em * 0.8, "P1": steps_p1 * sC + 18 * ev + 6 * em,
         "final": 2400.0, "report": 300.0}
    tot = sum(P.values()) * 1.05 / 3600
    proj = {"components_h": {k: v / 3600 for k, v in P.items()}, "projected_h": tot, "step_s": {"A": sA, "C": sC},
            "steps": {"A_per_epoch": nA, "P1": steps_p1, "P1H": steps_h}, "per_ckpt_eval_s": ev, "eval_source": ev_src,
            "em_s": em, "loader_img_per_s": {"A": tA["loader_img_per_s"], "C": tC["loader_img_per_s"]},
            "bottleneck": {"A": tA["bottleneck"], "C": tC["bottleneck"]}}
    gate = {"pass": tot <= CAP, "projected_h": tot, "cap_h": CAP, "budget_h": BUD, "over_budget_warning": tot > BUD,
            "loader_img_per_s": proj["loader_img_per_s"]}
    if tA["loader_img_per_s"] < 60:
        gate["note"] = (f"stage A loader {tA['loader_img_per_s']:.0f} img/s (< 60) with Tier 0 + Tier 2 photometric; prompt: keep Tier 2 "
                        "and reduce to 5 rounds if needed -- applied only if the projection exceeds the cap")
    if tot > CAP:
        gate["proposal"] = f"projected {tot:.1f} h > {CAP} h: set ROUNDS=5 in run_params.env (prompt §5) and re-run cell 5b"
    atomic_write_json(SM / "projection.json", proj); atomic_write_json(SM / "budget_gate.json", gate)
    log("V1c projection (h): " + ", ".join(f"{k} {v / 3600:.2f}" for k, v in P.items()) + f" -> total {tot:.2f} h (cap {CAP}, budget {BUD}); "
        f"steps P1 {steps_p1} / P1-H {steps_h} at {sC:.2f} s, A {nA}/epoch at {sA:.2f} s, per-checkpoint eval {ev / 60:.1f} min")
    sys.exit(0 if gate["pass"] else 3)


def check(nxt):
    proj = read_json(SM / "projection.json")
    if not proj:
        log("no smoke projection"); sys.exit(3)
    comp = proj["components_h"]; st = read_json(FU / "stage_times.json", {})
    done = [k for k in comp if "end" in st.get(k, {}) and k != nxt]
    el = sum(st[k]["dur_s"] for k in done) / 3600
    tr = [k for k in done if k in TRAIN]
    ratio = max(1.0, sum(st[k]["dur_s"] for k in tr) / 3600 / max(sum(comp[k] for k in tr), 1e-9)) if tr else 1.0
    rem = sum(v for k, v in comp.items() if k not in done) * ratio
    rec = {"time": time.strftime("%F %T"), "next": nxt, "elapsed_h": el, "remaining_projected_h": rem, "ratio_actual_vs_projected": ratio, "cap_h": CAP}
    hist = read_json(FU / "reprojection.json", []); hist.append(rec); atomic_write_json(FU / "reprojection.json", hist)
    log(f"re-projection before {nxt}: elapsed {el:.2f} h + remaining {rem:.2f} h (x{ratio:.2f}) vs cap {CAP} h")
    if el + rem > CAP:
        log(f"BUDGET: projected total {el + rem:.1f} h > cap {CAP} h -> stop (exit 3). Proposal: ROUNDS=5 in run_params.env "
            "(prompt §5), or skip P1 (SKIP_P1=1; P1-H is the headline)")
        sys.exit(3)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "project":
        project()
    elif c == "check":
        check(sys.argv[2])
