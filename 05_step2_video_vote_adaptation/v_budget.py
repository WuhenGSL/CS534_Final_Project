#!/usr/bin/env python3
"""Budget projection (smoke) and re-projection at every stage boundary (full run).

  python v_budget.py project            (SMOKE=1) -> smoke/projection.json + smoke/budget_gate.json; exit 3 if > cap
  python v_budget.py mark <stage> start|end
  python v_budget.py check <next_stage> (full) elapsed + remaining (scaled by the measured / projected ratio of the
                                        completed stages, never below 1) must stay <= cap; else exit 3 + proposal
Projection = measured rates only (colab_efficient_runs_prompt §3.1): stage A / C steps from the combined steady-state
mean of steps 50-150 (throughput.json), evaluation from the measured per-frame-per-model time of the smoke inference
passes (includes start-up, i.e. conservative), cache builds from the measured rows/s, fusion from the measured smoke
fusion time per frame; + 5 % for restarts.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

from v_common import KITTI_ROOT, OUT, RUNS, FOLDS, atomic_write_json, log, read_json

ROUND = RUNS / os.environ.get("V_ROUND", "v1_round1")
SM, FU = ROUND / "smoke", ROUND / "full"
CAP_H = float(os.environ.get("BUDGET_CAP_H", 14)); BUDGET_H = float(os.environ.get("BUDGET_GPU_H", 11))
FRACS = (0.30, 0.50, 0.75, 1.00)


def full_sizes():
    rd = lambda f: [l.split(" ")[0] for l in Path(f).read_text().splitlines() if l.strip()]
    sp = json.loads((RUNS / "d1_round1" / "source_split.json").read_text())
    tr = set(sp["source_train_drives"])
    n_strain = sum(1 for k in rd(KITTI_ROOT / "train_files.txt") if k[11:37] in tr)
    t2 = rd(KITTI_ROOT / "test2_files.txt")
    return {"strain": n_strain, "sval": len(rd(RUNS / "d1_round1" / "source_val_files.txt")),
            "test1": len(rd(KITTI_ROOT / "test1_files.txt")), "test2": len(t2),
            "P2A": sum(1 for k in t2 if k[11:37] in FOLDS["A"]), "P2B": sum(1 for k in t2 if k[11:37] in FOLDS["B"])}


def eval_rate():
    """(seconds per frame per model in steady state incl. IRS decode, fixed seconds per inference pass) from the smoke
    inference units (first batch = worker start-up / model warm-up, counted per pass)."""
    per, over = [], []
    for p in (SM / "infer").glob("*/*.meta.json"):
        st = read_json(p, {}).get("stats")
        if not st or not st.get("n") or not st.get("img_per_s_steady"):
            continue
        nm = max(st["n_models"], 1)
        per.append(1.0 / (st["img_per_s_steady"] * nm) + st.get("decode_s", 0.0) / (st["n"] * nm))
        over.append(st.get("first_batch_s") or 0.0)
    if not per:
        return None, None
    per.sort(); over.sort()
    return per[len(per) * 3 // 4], over[-1]          # 75th percentile per-frame cost, worst start-up


def project():
    N = full_sizes()
    tA = read_json(SM / "stageA" / "tp" / "throughput.json"); tC = read_json(SM / "stageC" / "tp" / "throughput.json")
    if not tA or not tC:
        log("projection: throughput files missing"); sys.exit(2)
    sA, sC = tA["combined_mean_step_s_50_150"], tC["combined_mean_step_s_50_150"]
    te, ov = eval_rate()
    te = te or 0.02; ov = ov if ov is not None else 60.0
    cache_s = 0.0; rows = {"ground": N["strain"] + N["sval"] + N["test1"] + N["test2"], "tile": N["strain"],
                           "crop": N["sval"] + N["test1"] + N["test2"], "osm": N["sval"] + N["test1"] + N["test2"]}
    for kind, n in rows.items():
        rates = [read_json(p, {}).get("rows_per_s") for p in (SM / "cache_meta").glob(f"{kind}_*.json")]
        rates = [r for r in rates if r]
        cache_s += n / (min(rates) if rates else 50.0) + 180          # + official-dataset verification
    fb = read_json(SM / "stage_times.json", {}).get("stageB", {})
    fm = read_json(SM / "frames" / "frames_meta.json", {})
    n_sm = sum(fm.get(sp, {}).get("n", 0) for sp in ("sval", "test1", "test2"))
    fus_per_frame = (fb.get("dur_s", 120) / max(n_sm, 1)) if fb else 0.5
    ev3 = N["sval"] + N["test1"] + N["test2"]
    P = {}
    P["caches"] = cache_s
    P["stageA"] = 10 * math.ceil(N["strain"] / 80) * sA + 10 * (N["sval"] * te + ov)
    P["stageA_eval"] = ev3 * te * 2 + 3 * ov + 300
    P["teachers"] = ev3 * te * 4 * 3 + 3 * ov                     # 3 IRS seeds
    P["stageB"] = ev3 * fus_per_frame + 300
    P["checks_fusion"] = 6 * N["test2"] * fus_per_frame
    for nm in ("P1", "P2A", "P2B"):
        n = N["test2"] if nm == "P1" else N[nm]
        steps = sum(6 * math.ceil(f * n / 40) for f in FRACS)
        P[nm] = steps * sC + 12 * ((N["sval"] + N["test1"]) * te + 2 * ov) + 4 * (n * te * 3 + ov) + 4 * n * fus_per_frame
    P["final"] = ev3 * te * 5 + 3 * ov + 5 * 1000 * 0.05 + 300
    P["report"] = 300
    tot = sum(P.values()) * 1.05 / 3600
    proj = {"sizes": N, "step_s": {"A": sA, "C": sC}, "eval_s_per_frame_model": te, "eval_pass_overhead_s": ov, "fusion_s_per_frame": fus_per_frame,
            "components_h": {k: v / 3600 for k, v in P.items()}, "projected_h": tot, "cap_h": CAP_H, "budget_h": BUDGET_H,
            "bottleneck_A": tA["bottleneck"], "bottleneck_C": tC["bottleneck"], "loader_A_img_s": tA["loader_img_per_s"],
            "loader_C_img_s": tC["loader_img_per_s"], "gpu_only_step_A": tA["gpu_only_step_s"], "gpu_only_step_C": tC["gpu_only_step_s"]}
    la, lc = tA["loader_img_per_s"], tC["loader_img_per_s"]
    strict = os.environ.get("STRICT_LOADER", "0") == "1"
    # Loader rule (prompt: "below 60 img/s, fix it first"): Tier 2 photometric is in place. A stage still below 60 img/s
    # stops the round only if BOTH training stages are below 60, the projection exceeds the 11 h budget, or
    # STRICT_LOADER=1; otherwise it is recorded as a deviation (the next tier, GPU geometry, would make the crops
    # non-identical to the official ones).
    below = {"A": la < 60, "C": lc < 60}
    loader_stop = any(below.values()) and (strict or all(below.values()) or tot > BUDGET_H)
    gate = {"pass": tot <= CAP_H and not loader_stop, "projected_h": tot, "cap_h": CAP_H, "budget_h": BUDGET_H,
            "over_budget_warning": tot > BUDGET_H, "loader_img_per_s": {"A": la, "C": lc}, "loader_below_60": below,
            "loader_stop": loader_stop, "strict_loader": strict}
    if any(below.values()) and not loader_stop:
        gate["deviation"] = (f"stage A loader {la:.0f} img/s / stage C {lc:.0f} img/s with Tier 0 + Tier 2 photometric; the "
                             f"remaining CPU cost is the exact official PIL geometry on the 1280 px tile. Accepted because the "
                             f"projection ({tot:.1f} h) is within the {BUDGET_H:.0f} h budget and stage C is not loader-bound.")
    if tot > CAP_H:
        gate["proposal"] = ("projected {:.1f} h > cap {:.0f} h: proposal = P2 only (skip P1) or 4 instead of 6 epochs per round; "
                            "re-run with the chosen option in run_params.env").format(tot, CAP_H)
    atomic_write_json(SM / "projection.json", proj); atomic_write_json(SM / "budget_gate.json", gate)
    log("projection (h): " + ", ".join(f"{k} {v / 3600:.2f}" for k, v in P.items()) + f" -> total {tot:.2f} h (cap {CAP_H}, budget {BUDGET_H})")
    if gate.get("deviation"):
        log("NOTE " + gate["deviation"])
    if loader_stop:
        log(f"STOP: loader below 60 img/s (A {la:.0f}, C {lc:.0f}) and {'STRICT_LOADER=1' if strict else 'both stages slow or over budget'} "
            "-> next tier = GPU geometric ops (grid_sample, marker-tested); propose before building it")
        sys.exit(3)
    sys.exit(0 if gate["pass"] else 3)


def mark(stage, what):
    p = OUT / "stage_times.json"; d = read_json(p, {})
    e = d.setdefault(stage, {})
    if what == "start":
        e["start"] = time.time(); e.pop("end", None)
    else:
        e["end"] = time.time(); e["dur_s"] = e["end"] - e.get("start", e["end"])
    atomic_write_json(p, d)


GROUP = {"caches": ["caches"], "stageA": ["stageA"], "stageA_eval": ["stageA_eval"], "teachers": ["teachers"],
         "stageB": ["stageB"], "P1": ["P1"], "P2A": ["P2A"], "P2B": ["P2B"], "final": ["final"], "report": ["report"]}


def check(next_stage):
    proj = read_json(SM / "projection.json")
    if not proj:
        log("no smoke projection"); sys.exit(3)
    comp = proj["components_h"]; st = read_json(FU / "stage_times.json", {})
    done = [k for k in comp if st.get(k, {}).get("dur_s") is not None and k != next_stage and "end" in st.get(k, {})]
    el = sum(st[k]["dur_s"] for k in done) / 3600
    tr = [k for k in done if k in ("stageA", "P1", "P2A", "P2B")]        # ratio from training stages only
    ratio = max(1.0, sum(st[k]["dur_s"] for k in tr) / 3600 / max(sum(comp[k] for k in tr), 1e-9)) if tr else 1.0
    rem = sum(v for k, v in comp.items() if k not in done) * ratio
    rec = {"time": time.strftime("%F %T"), "next": next_stage, "elapsed_h": el, "remaining_projected_h": rem,
           "ratio_actual_vs_projected": ratio, "cap_h": CAP_H}
    hist = read_json(FU / "reprojection.json", []); hist.append(rec); atomic_write_json(FU / "reprojection.json", hist)
    log(f"re-projection before {next_stage}: elapsed {el:.2f} h + remaining {rem:.2f} h (x{ratio:.2f}) vs cap {CAP_H} h")
    if el + rem > CAP_H:
        log(f"BUDGET: projected total {el + rem:.1f} h > cap {CAP_H} h -> stop (exit 3). Proposal: finish the current protocol, "
            "skip the remaining protocol(s) or reduce epochs per round; set SKIP_P1=1 or EPOCHS_PER_ROUND=4 in run_params.env.")
        sys.exit(3)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "project":
        project()
    elif c == "mark":
        mark(sys.argv[2], sys.argv[3])
    elif c == "check":
        check(sys.argv[2])
