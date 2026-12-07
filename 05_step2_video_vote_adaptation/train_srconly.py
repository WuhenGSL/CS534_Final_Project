#!/usr/bin/env python3
"""V1g "no teacher" arm S: train_v.py stage C with the target / pseudo-label items removed. train_v.py is not modified.

    python train_srconly.py <the train_v.py arguments of an M round>

What changes relative to M's round (same --curriculum / --active-round / --epochs / --ckpt-every / --source-stream global):
- plan_epoch for stage C is built by train_v.plan_epoch exactly as for M, so the step count is the same. Every target
  item is then dropped, and the 40 source placeholders of each step are re-packed in order into micro-batches of --micro
  (20) source items.
- rewrite_source then fills them with the run-global source stream. Step g therefore holds exactly M's 40 source images of
  step g: the per-step 'src' digests and the run's src_digests_sha equal M's.
- The loss is train_v's per-sample loss on source items = NLL(GT). There is no teacher, fusion, pseudo-label, curriculum
  weighting or EM; the curriculum file is read only to reproduce M's step count.

Effect: the same optimiser steps, learning rates, schedule, init chain (round r starts from round r-1's last checkpoint)
and source images as M. What is removed: all target images and all pseudo-labels, i.e. the whole teacher framework.

Writes <run-dir>/source_only.json: n_target_items (must be 0), n_steps, micro-batch sizes.
"""
from __future__ import annotations

import hashlib
import os
import sys

import train_v as T
from v_common import atomic_write_json

_D = os.path.dirname(os.path.abspath(__file__))
_ORIG = T.plan_epoch
STATS = {"n_target_items_planned_by_M_layout": 0, "n_target_items": 0, "n_steps": 0, "micro_sizes": set()}


def plan_epoch(stage, ep, n_s, micro, round_k=0, active=None):
    steps = _ORIG(stage, ep, n_s, micro, round_k, active)
    if stage != "C":
        return steps
    out = []
    for mics in steps:
        items = [it for m in mics for it in m]
        STATS["n_target_items_planned_by_M_layout"] += sum(it[0] == "t" for it in items)
        src = [it for it in items if it[0] == "s"]
        new = [src[k:k + micro] for k in range(0, len(src), micro)]
        STATS["n_target_items"] += sum(it[0] == "t" for m in new for it in m)
        STATS["micro_sizes"] |= {len(m) for m in new}
        out.append(new)
    STATS["n_steps"] += len(out)
    return out


def main():
    T.plan_epoch = plan_epoch
    h = hashlib.sha256(T.CHASH.encode()); h.update(open(os.path.join(_D, "train_srconly.py"), "rb").read())
    T.CHASH = "srconly-" + h.hexdigest()[:16]
    rd = sys.argv[sys.argv.index("--run-dir") + 1]
    rc = T.main()
    if STATS["n_steps"] == 0 and os.path.exists(os.path.join(rd, "source_only.json")):
        return rc                                   # run already DONE (train_v returned before planning)
    if STATS["n_target_items"]:
        print(f"[V1] CHECK FAILED [source_only]: {STATS['n_target_items']} target items in the plan", file=sys.stderr)
        return 2
    atomic_write_json(os.path.join(rd, "source_only.json"),
                      {"n_target_items": STATS["n_target_items"], "n_target_items_removed": STATS["n_target_items_planned_by_M_layout"],
                       "n_steps_planned": STATS["n_steps"], "micro_sizes": sorted(STATS["micro_sizes"]),
                       "source_loss": "NLL(GT) only", "pass": STATS["n_target_items"] == 0 and STATS["n_steps"] > 0})
    return rc


if __name__ == "__main__":
    sys.exit(main())
