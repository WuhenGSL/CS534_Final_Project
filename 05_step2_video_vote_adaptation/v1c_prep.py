#!/usr/bin/env python3
"""V1c preparation: copy (never modify) the V1b artefacts V1c reuses, verify them, define the P1-H hold-out, schedule.

Copied from $RUNS/v1b_round1/<mode> into $RUNS/v1c_round1/<mode> (sha256 verified after copy):
  frames/ (tables, priors, odometry, GT store), cache_meta/ (cache digests -> local caches verified / reused),
  infer/teachers/ (teacher (b) A1, (c) O2, best.pth units + meta).
Checks (checks_v1c.json, section prep):
  * teacher (b), (c) units sha256-identical to V1b's AND to V1-main's (V1b copied them from V1-main);
  * the code files that define the teacher side / fusion / curriculum / data path are byte-identical to the V1b kit
    (sha256 of the installed bundle files vs the V1b kit v3 values embedded below);
  * the V1b student checkpoint (P1-C0, last round, last checkpoint) and its per-checkpoint predictions exist.
Hold-out (P1-H): stageC/P1H/holdout_keys.txt (+ holdout.json per drive) from v1c_fuse.holdout_mask.
Schedule (schedule.json): 6 rounds, curriculum fraction index 0,1,2,3,3,3 (30/50/75/100/100/100 %), 6 epochs per round.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from v_common import OUT, RUNS, SMOKE, atomic_write_json, fail, log, read_json

MODE = "smoke" if SMOKE else "full"
SRC = RUNS / "v1b_round1" / MODE
V1 = RUNS / "v1_round1" / MODE
CHECKS = OUT / "checks_v1c.json"
_D = Path(os.path.dirname(os.path.abspath(__file__)))
# sha256 of the V1b kit v3 files that V1c must use unchanged (teacher side, fusion, curriculum, data path, evaluation)
REF_SHA = {
    "fuse_trajectory.py": "b8bd726200acc0e9aaadd51d52ff1bf2dccde3c1c89728a0aa466ee548776980",
    "curriculum.py": "656e849842e8dc99d325434c12ad015b5a22d48daf0f3faa3e99f5b96850b8fd",
    "stage_b.py": "a2600a78502e5ef0773acf5de6c477728ae0ca8840572f9ebf766727ddd4604a",
    "teachers_infer.py": "5fabc14433f818b9578473106a55bf5b4d3626b91542bce9486d114c2c852768",
    "aniso_head.py": "2dc77b40f190e018b68d432f2577b30649f1d9536539442f9c0cf8a055c9e9d0",
    "gpu_aug.py": "5053283ca344151c950fce890ad163ab4347d4413a124c73e25356f7cb7a38d4",
    "v_cache.py": "bc9f72ab0229bffafd048aefaf6cb2d6d9a7dede753975f0f995dc2d35ace6a4",
    "v_frames.py": "ae717b7a1a35d1984c534b87aec0f03f71ba3feee66939395102ddac488ba4a8",
    "v_checks.py": "d244be36931d1dcecd9551b8196b5fe0be599137ba2a464e224cd33aa442887f",
    "eval_v.py": "3d7ae58146fbcd44506b1d19c508f831bc58ea45f21c390fe66b451e7bd7f4b7",
    "v_common.py": "40643198d62b76b36c1285a864b1e3278c0cc97bd000f0ac473dd941bee27c56",
    "v_units.py": "31f3052203730f0a68c26a2898b38bd44203883a209cc5501d9093afd29d915e",
}
FRAC_INDEX = (0, 1, 2, 3, 3, 3)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or sha(dst) != sha(src):
        shutil.copy2(src, str(dst) + ".tmp"); os.replace(str(dst) + ".tmp", dst)
    if sha(dst) != sha(src):
        fail("v1c_copy", f"{dst} differs from {src} after copy")
    return sha(dst)


def merge_checks(section, res):
    c = read_json(CHECKS, {}); c[section] = res
    c["all_pass"] = all(v.get("pass", False) for v in c.values() if isinstance(v, dict))
    atomic_write_json(CHECKS, c)


def v1b_student():
    """V1b P1-C0 student = last checkpoint of its last round (full: r3/ep06.pth)."""
    base = SRC / "stageC" / "P1C0"
    rounds = sorted([p for p in base.glob("r*") if p.is_dir() and (p / "selection_log.jsonl").exists()], key=lambda p: int(p.name[1:]))
    if not rounds:
        return None
    rd = rounds[-1]
    sel = [json.loads(l) for l in open(rd / "selection_log.jsonl")]
    last = sel[-1]
    return {"ckpt": last["ckpt"], "preds": str(rd / f"preds_ep{last['epoch']:02d}.npz"), "round": int(rd.name[1:]),
            "epoch": last["epoch"], "global_step_in_round": last["global_step"]}


def v1b_steps():
    out = []
    for r in range(4):
        c = read_json(SRC / "stageC" / "P1C0" / f"r{r}" / "config.json")
        if c:
            out.append(int(c["total_steps"]))
    return out


def main():
    if not SRC.is_dir():
        fail("v1b_source", f"{SRC} missing (V1b {MODE} outputs are required)")
    n = 0
    for sub in ("frames", "cache_meta", "infer/teachers"):
        for p in sorted((SRC / sub).rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp"):
                copy(p, OUT / p.relative_to(SRC)); n += 1
    tb = {}
    for nm in ("A1", "O2", "best"):
        for sp in ("sval", "test1", "test2"):
            s, d, v = (SRC / "infer" / "teachers" / f"{nm}_{sp}.npz", OUT / "infer" / "teachers" / f"{nm}_{sp}.npz",
                       V1 / "infer" / "teachers" / f"{nm}_{sp}.npz")
            if s.exists():
                tb[f"{nm}_{sp}"] = {"v1c_eq_v1b": sha(s) == sha(d), "v1b_eq_v1main": (sha(s) == sha(v)) if v.exists() else None}
    tb_ok = bool(tb) and all(x["v1c_eq_v1b"] and x["v1b_eq_v1main"] is not False for x in tb.values())
    code = {f: {"sha256": sha(_D / f), "v1b_kit_v3": REF_SHA[f]} for f in REF_SHA}
    for f, v in code.items():
        v["identical"] = v["sha256"] == v["v1b_kit_v3"]
    code_ok = all(v["identical"] for v in code.values())
    stu = v1b_student()
    stu_ok = bool(stu) and os.path.isfile(stu["ckpt"]) and os.path.isfile(stu["preds"])
    # hold-out (P1-H)
    from v1c_fuse import HOLD_EVERY, hold_block, holdout_mask
    from v_frames import load_frames
    fr = load_frames("test2")
    hold, per = holdout_mask(fr["key"], fr["drive"])
    hd = OUT / "stageC" / "P1H"; hd.mkdir(parents=True, exist_ok=True)
    (hd / "holdout_keys.txt.tmp").write_text("\n".join(map(str, fr["key"][hold])) + "\n")
    os.replace(hd / "holdout_keys.txt.tmp", hd / "holdout_keys.txt")
    np.save(hd / "holdout_mask.npy", hold)
    hj = {"block": hold_block(), "every": HOLD_EVERY, "rule": "per drive, frames sorted by frame number, blocks of `block`; "
          "block index % every == every - 1 held out", "n_test2": int(len(hold)), "n_held_out": int(hold.sum()),
          "frac_held_out": float(hold.mean()), "per_drive": per}
    atomic_write_json(hd / "holdout.json", hj)
    sched = {"rounds": 6, "fraction_index": list(FRAC_INDEX), "fractions": [0.30, 0.50, 0.75, 1.00, 1.00, 1.00],
             "epochs_per_round": int(os.environ.get("EPOCHS_PER_ROUND", 6)), "ckpt_every": 2,
             "v1b_P1C0_steps_per_round": v1b_steps(), "v1b_student": stu,
             "matched_steps_note": "V1c rounds 0-3 use the V1b fractions and epochs; steps differ only through the curriculum sizes"}
    atomic_write_json(OUT / "schedule.json", sched)
    res = {"n_files": n, "source": str(SRC), "teacher_units": tb, "teacher_units_identical": tb_ok,
           "code_identical_to_v1b": code, "code_ok": code_ok, "v1b_student": stu, "v1b_student_ok": stu_ok,
           "holdout": {k: hj[k] for k in ("block", "n_test2", "n_held_out", "frac_held_out")},
           "pass": bool(tb_ok and code_ok and stu_ok and hold.any())}
    merge_checks("prep", res)
    log(f"V1c prep: {n} files copied from {SRC.name} (sha256 verified); teacher (b)/(c) identical {tb_ok}; reused code "
        f"identical to V1b kit {code_ok}; V1b student {stu and stu['ckpt']}; hold-out {int(hold.sum())}/{len(hold)} test2 frames")
    if not res["pass"]:
        fail("v1c_prep", json.dumps({k: v for k, v in res.items() if k != "code_identical_to_v1b"}, default=str)[:2500]
             + " code: " + json.dumps({f: v["identical"] for f, v in code.items()}))


if __name__ == "__main__":
    sys.exit(main())
