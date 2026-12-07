#!/usr/bin/env python3
"""V2-S0 preparation: copy (never modify) what the headroom map reuses from V1-main, then verify the copies.

Copied from $RUNS/v1_round1/<mode> -> $RUNS/$V_ROUND/<mode>, sha256 verified:
- frames/
- cache_meta/
- stageA/{decision,acceptance,stop_ref}.json (the reference stage A: aniso student = GeoFlow polar head + sigma rows)
- stageA/run/selection_log.jsonl, copied to stageA/ref_selection_log.jsonl

checks_v2s0.json section prep records:
- the number of copied files;
- the reference stage-A checkpoint and its sha256;
- best.pth's sha256;
- the reused kit files byte-identical to the V1b kit v3 (v1c_prep.REF_SHA).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from v_common import OUT, RUNS, SMOKE, atomic_write_json, fail, log, read_json

MODE = "smoke" if SMOKE else "full"
SRC = RUNS / "v1_round1" / MODE
CHECKS = OUT / "checks_v2s0.json"
_D = Path(os.path.dirname(os.path.abspath(__file__)))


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
        fail("v2s0_copy", f"{dst} differs from {src} after copy")


def merge_checks(section, res):
    c = read_json(CHECKS, {}); c[section] = res
    c["all_pass"] = all(v.get("pass", False) for v in c.values() if isinstance(v, dict))
    atomic_write_json(CHECKS, c)


def main():
    from v1c_prep import REF_SHA
    if not SRC.is_dir():
        fail("v1_source", f"{SRC} missing")
    n = 0
    for sub in ("frames", "cache_meta"):
        for p in sorted((SRC / sub).rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp"):
                copy(p, OUT / p.relative_to(SRC)); n += 1
    for f in ("decision.json", "acceptance.json", "stop_ref.json"):
        if (SRC / "stageA" / f).exists():
            copy(SRC / "stageA" / f, OUT / "stageA" / f); n += 1
    if (SRC / "stageA" / "run" / "selection_log.jsonl").exists():
        copy(SRC / "stageA" / "run" / "selection_log.jsonl", OUT / "stageA" / "ref_selection_log.jsonl"); n += 1
    dec = read_json(OUT / "stageA" / "decision.json") or {}
    sa = dec.get("selected_ckpt")
    code = {f: {"sha256": sha(_D / f), "v1b_kit_v3": h, "identical": sha(_D / f) == h} for f, h in REF_SHA.items()}
    code_ok = all(v["identical"] for v in code.values())
    best = os.environ.get("BEST_CKPT")
    res = {"n_files": n, "source": str(SRC), "stageA_ckpt": sa, "stageA_use_aniso_head": dec.get("use_aniso_head"),
           "stageA_ckpt_sha256": sha(sa) if sa and os.path.isfile(sa) else None,
           "best_ckpt": best, "best_ckpt_sha256": sha(best) if best and os.path.isfile(best) else None,
           "code_identical_to_v1b": code, "code_ok": code_ok,
           "pass": bool(n > 0 and sa and os.path.isfile(sa) and dec.get("use_aniso_head") and best and os.path.isfile(best) and code_ok)}
    merge_checks("prep", res)
    log(f"V2-S0 prep: {n} files from {SRC}; reference stage A {sa}; reused code identical to V1b kit {code_ok}")
    if not res["pass"]:
        fail("v2s0_prep", json.dumps({k: v for k, v in res.items() if k != "code_identical_to_v1b"}, default=str)[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
