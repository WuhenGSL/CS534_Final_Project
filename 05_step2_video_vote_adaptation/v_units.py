"""Inference unit files (torch-free I/O): OUT/infer/<tag>/<name>_<split>.npz + .meta.json."""
from __future__ import annotations

import numpy as np

from v_common import OUT, atomic_npz, mark_unit


def unit_path(tag, name, split):
    return OUT / "infer" / tag / f"{name}_{split}.npz"


def load_unit(tag, name, split):
    z = np.load(unit_path(tag, name, split), allow_pickle=False)
    return {k: z[k] for k in z.files}


def save_unit(tag, name, split, arrays, chash, ck_sha, extra=None):
    p = unit_path(tag, name, split)
    atomic_npz(p, **arrays)
    mark_unit(p, chash, ck_sha, **(extra or {}))
    return p
