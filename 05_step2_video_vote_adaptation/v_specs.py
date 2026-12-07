"""Checkpoints and model builders of round V1 (paths from run_params.env; decisions from OUT/stageA/decision.json)."""
from __future__ import annotations

import os
from pathlib import Path

from v_common import OUT, fail, read_json


def ck(name):
    p = os.environ.get(name)
    if not p or not Path(p).is_file():
        fail("ckpt", f"{name}={p!r} is not a file (run_params.env)")
    return p


def stage_a_decision():
    d = read_json(OUT / "stageA" / "decision.json")
    if d is None:
        fail("stageA_decision", "OUT/stageA/decision.json missing (stage A not finished)")
    return d


def student_ckpt_and_kind():
    """Teacher (a) / stage-C init: the stage-A model if its accuracy acceptance passed, else best.pth (original head)."""
    d = stage_a_decision()
    if d["use_aniso_head"]:
        return d["selected_ckpt"], "aniso"
    return ck("BEST_CKPT"), "orig"


def builders():
    from aniso_head import build_dense, build_osm, build_student
    return {
        "best": (lambda: build_student(ck("BEST_CKPT"), "orig", reinit=False)[0], "orig", ck("BEST_CKPT")),
        "A1": (lambda: build_dense(ck("A1_CKPT")), "dense", ck("A1_CKPT")),
        "O2": (lambda: build_osm(ck("O2_CKPT")), "osm", ck("O2_CKPT")),
    }


def teacher_specs(include_student=True):
    from aniso_head import build_student
    s = builders()
    if include_student:
        p, kind = student_ckpt_and_kind()
        if kind == "aniso":
            s["stageA"] = (lambda: build_student(p, "aniso", reinit=False)[0], "aniso", p)
    return s


def model_spec(path, kind):
    from aniso_head import build_student
    return (lambda: build_student(path, kind, reinit=False)[0], kind, path)
