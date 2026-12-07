#!/usr/bin/env python3
"""V1c stage A' decision: gate on the heads-only checkpoint and on the end-to-end selection, choice of the stage-C' start.

  python v1c_stageA.py decide --try-dir OUT/stageA/try1      -> try1/gate.json; OUT/stageA/decision_v1c.json if passed
Candidates (N1 = single-step estimate, the V1c protocol; every number from the per-checkpoint evaluation files):
  head-only  = last checkpoint of the heads-only warm-up (backbone byte-identical to best.pth; a legitimate student)
  end-to-end = stage-A' checkpoint with the lowest source_val 2D mean (prompt §3)
Gate (pre-registered, per candidate): test1 2D <= 0.90 m, test2 lon <= 7.60 m, test2 2D <= 8.50 m, Spearman(sigma_lon,
|lon err|) >= 0.30 on source_val and >= 0.35 on test2. The gate passes if either candidate passes.
Start of stage C' (agreed): end-to-end if it passes the gate; otherwise head-only if it passes. Reason recorded.
Exit 10 = neither passes (run_v1c.sh then runs the pre-registered retry once: heads lr 3e-4, 1 m bins).
Also: aerial-only lateral diagnostic (lateral head with f_vis = 0 at test time) for both candidates; source-label clipping.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from v_common import OUT, SMOKE, atomic_write_json, log, read_json

GATE = {"test1_2d": 0.90, "test2_lon": 7.60, "test2_2d": 8.50, "rho_sval": 0.30, "rho_test2": 0.35}


def backbone_diff(ckpt, best=None):
    """Tensor-level comparison of a V1c checkpoint's GeoFlow backbone (encoders, projections, positional encodings,
    cross-attention; i.e. everything in g.base except coord_proj, which is a trained head input of the conditioned
    variant, and the unused official decoders) with best.pth. (The state-dict hash in train_v's result.json also covers
    the duplicate 'base.*' entries of AxisNet's state dict, where coord_proj appears unprefixed, so it changes whenever
    coord_proj is trained; this comparison is the authoritative check.)"""
    import os
    import torch
    from aniso_head import state_of
    sa, _ = state_of(ckpt); sb, _ = state_of(best or os.environ["BEST_CKPT"])
    a = {k[len("g.base."):]: v for k, v in sa.items() if k.startswith("g.base.")}
    b = {(k[len("base."):] if k.startswith("base.") else k): v for k, v in sb.items()}
    skip = ("coord_proj.", "decoder_r.", "decoder_theta.")
    keys = sorted(k for k in b if not k.startswith(skip))
    missing = [k for k in keys if k not in a]
    mx = 0.0
    for k in keys:
        if k in a and torch.is_tensor(b[k]) and b[k].numel():
            mx = max(mx, float((a[k].double() - b[k].double()).abs().max()))
    return {"n_tensors": len(keys), "missing": missing[:5], "n_missing": len(missing), "max_abs_diff": mx,
            "identical": len(keys) > 0 and not missing and mx == 0.0}


def sel(run):
    f = Path(run) / "selection_log.jsonl"
    return [json.loads(l) for l in open(f)] if f.exists() else []


def gate_of(s):
    n = lambda sp: s[sp].get("main", s[sp]["n1"])
    g = {"test1_2d": n("test1")["mean2d"], "test2_lon": n("test2")["lon_mae"], "test2_2d": n("test2")["mean2d"],
         "rho_sval": n("sval").get("spearman_sig_lon"), "rho_test2": n("test2").get("spearman_sig_lon"),
         "sval_2d": n("sval")["mean2d"], "test2_lat": n("test2")["lat_mae"], "test2_lon_r5": n("test2")["lon_r5"],
         "test2_cov_lon_1s": n("test2").get("coverage_lon_1sigma"), "protocol": n("test2").get("protocol", "N1"),
         "N1": {sp: {"mean2d": s[sp]["n1"]["mean2d"], "lon_mae": s[sp]["n1"]["lon_mae"]} for sp in ("sval", "test1", "test2")},
         "irs_N10R5": {sp: {"mean2d": s[sp]["mean2d"], "lon_mae": s[sp]["lon_mae"]} for sp in ("sval", "test1", "test2")}}
    c = {"test1_2d": g["test1_2d"] <= GATE["test1_2d"], "test2_lon": g["test2_lon"] <= GATE["test2_lon"],
         "test2_2d": g["test2_2d"] <= GATE["test2_2d"],
         "rho_sval": g["rho_sval"] is not None and g["rho_sval"] >= GATE["rho_sval"],
         "rho_test2": g["rho_test2"] is not None and g["rho_test2"] >= GATE["rho_test2"]}
    g["checks"] = c; g["pass"] = all(c.values())
    return g


def aerial_only(ckpt):
    """Lateral MAE (N1) with and without f_vis in the lateral head input (no criterion; design rationale)."""
    import torch
    from axis_head import build_axis
    from axis_infer import run_pass_axis
    from eval_v import labels
    from v_common import official_errors, set_torch_flags
    set_torch_flags()
    m = build_axis(ckpt, heads_init=False)[0].cuda()
    out = {}
    for sp in ("sval", "test1", "test2"):
        n = len(labels(sp)[0]); idx = np.arange(n) if not SMOKE else np.linspace(0, n - 1, min(200, n)).astype(int)
        r, _ = run_pass_axis(m, sp, idx, seeds=(0,), aer_only=True)
        gt, th, _, _ = labels(sp)
        ref = r["aer_only_ref"]
        _, lat, _ = official_errors(ref, gt[idx], th[idx])
        _, lat0, _ = official_errors(np.stack([ref[:, 0], r["n1_aer_only"][:, 1]], 1), gt[idx], th[idx])
        out[sp] = {"lat_mae_full": float(lat.mean()), "lat_mae_f_vis_zeroed": float(lat0.mean()),
                   "retained_fraction": float(lat.mean() / max(lat0.mean(), 1e-9)), "n": int(len(idx))}
    del m; torch.cuda.empty_cache()
    return out


def cmd_decide(a):
    td = Path(a.try_dir)
    h = sel(td / "A0"); e = sel(td / "Ap")
    if not h or not e:
        log(f"stage A' decision: selection logs missing in {td}"); return 2
    head_only = h[-1]
    e2e = min(e, key=lambda s: s["sval"].get("main", s["sval"]["n1"])["mean2d"])
    G = {"try": td.name, "gate_rule": GATE, "protocol": head_only["test2"].get("main", {}).get("protocol", "N1") + " (V1c main protocol)",
         "head_only": {"ckpt": head_only["ckpt"], "epoch": head_only["epoch"], **gate_of(head_only)},
         "end_to_end": {"ckpt": e2e["ckpt"], "epoch": e2e["epoch"], "selection": "lowest source_val 2D (main protocol) over the stage-A' checkpoints",
                        **gate_of(e2e)},
         "per_checkpoint": {"A0": [dict(epoch=s["epoch"], **gate_of(s)) for s in h], "Ap": [dict(epoch=s["epoch"], **gate_of(s)) for s in e]}}
    cfg = read_json(td / "A0" / "config.json", {}); res0 = read_json(td / "A0" / "result.json", {})
    G["head_only"]["backbone_vs_best"] = backbone_diff(head_only["ckpt"])
    G["head_only"]["backbone_unchanged"] = G["head_only"]["backbone_vs_best"]["identical"]
    # source-label clipping (training logs): fraction of source targets outside the bin range
    clip = {}
    for nm in ("A0", "Ap"):
        ep = sorted((td / nm).glob("epoch_*.json"))
        c = sum(read_json(p, {}).get("lon_target_clipped", 0) for p in ep)
        stp = read_json(td / nm / "config.json", {}).get("steps_per_epoch", [])
        n_img = 80 * sum(stp[:len(ep)])
        clip[nm] = {"clipped": int(c), "images": int(n_img), "frac": c / max(n_img, 1)}
    G["source_label_clipping"] = clip
    G["source_label_clipping_ok"] = all(v["frac"] < 0.01 for v in clip.values())
    if not G["head_only"]["backbone_unchanged"]:
        G["head_only"]["pass"] = False
        G["head_only"]["note"] = "backbone changed during the heads-only warm-up -> not a heads-only checkpoint"
    if G["end_to_end"]["pass"]:
        start, why = "end_to_end", "end-to-end passes the gate (preferred)"
    elif G["head_only"]["pass"]:
        why = ("end-to-end fails the gate (" + ", ".join(k for k, v in G["end_to_end"]["checks"].items() if not v) +
               ") -> heads-only checkpoint (passes)")
        start = "head_only"
    else:
        start, why = None, "neither candidate passes the gate"
    if SMOKE and start is None:
        start, why = "end_to_end", "SMOKE: gate not applied (tiny training), end-to-end used to exercise the pipeline"
    G["start"] = start; G["start_reason"] = why
    G["pass"] = start is not None
    if start:
        try:
            G["aerial_only_lateral"] = {nm: aerial_only(G[nm]["ckpt"]) for nm in ("head_only", "end_to_end")}
        except Exception as ex:  # noqa: BLE001
            G["aerial_only_lateral"] = {"error": repr(ex)}
    atomic_write_json(td / "gate.json", G)
    for nm in ("head_only", "end_to_end"):
        g = G[nm]
        log(f"stage A' {td.name} {nm} (ep {g['epoch']}): test1 {g['test1_2d']:.3f} test2 lon {g['test2_lon']:.3f} 2D {g['test2_2d']:.3f} "
            f"rho sval {g['rho_sval']:.3f} test2 {g['rho_test2']:.3f} -> {'PASS' if g['pass'] else 'FAIL'}")
    log(f"stage A' start: {start} ({why})")
    if start:
        dec = {"try": td.name, "start": start, "start_ckpt": G[start]["ckpt"], "reason": why,
               "head_only_ckpt": G["head_only"]["ckpt"], "end_to_end_ckpt": G["end_to_end"]["ckpt"], "gate": str(td / "gate.json")}
        atomic_write_json(OUT / "stageA" / "decision_v1c.json", dec)
        return 0
    return 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["decide"])
    ap.add_argument("--try-dir", required=True)
    a = ap.parse_args()
    return cmd_decide(a)


if __name__ == "__main__":
    sys.exit(main())
