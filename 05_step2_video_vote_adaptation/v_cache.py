"""Tier 0 / Tier 1 exact caches on the VM disk (never on Drive), built with every vCPU (CACHE_PROCS processes).

  ground_<split>.u8  (N,256,1024,3)  official Resize((256,1024)) of the left colour image (first op on uint8 -> exact)
  tile_strain.u8     (N,1280,1280,3) decoded satellite tile (convert('RGB'), 4.9 MB) for labelled training (random crops)
  crop_<split>.u8    (N,512,512,3)   fixed official crop (rotate -> camera shift -> fixed shift -> rotate -> centre
                                     crop; pairs.official_crop == kitti.data PIL calls) for sval / test1 / test2
  osm_<split>.u8     (N,512,512)     8 OSM channels after the official ops (osm_dataset.osm_ops), bit-packed (O2 input)
Verification (stored in OUT/cache_meta/<name>.json, re-checked by digest every session):
  ground / tile: 1 % (>= 20) rows re-decoded with PIL, exact; crop / osm: >= N_CHECK rows against the OFFICIAL dataset
  classes (SatGrdDatasetTest, osm_dataset.OSMTestDataset): normalised cache vs official tensor max |diff| <= 1e-6 (RGB),
  exact (OSM); sample digest of 64 fixed rows.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from v_common import (GEOFLOW_DIR, KITTI_ROOT, LOCAL, OUT, atomic_write_json, code_hash, fail, log, read_json)
from v_frames import SPLITS_V, load_frames

CHASH = code_hash(__file__)
TILE_SIDE = 1280     # KITTI satellite tiles are 1280 x 1280 (cached whole: a centre crop changes ~1 % of PIL output pixels)
SHAPES = {"ground": (256, 1024, 3), "tile": (TILE_SIDE, TILE_SIDE, 3), "crop": (512, 512, 3), "osm": (512, 512)}
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def cache_path(kind, split):
    return LOCAL / f"{kind}_{split}.u8"


def open_cache(kind, split, n=None, mode="r"):
    if n is None:
        n = len(load_frames(split)["key"])
    return np.memmap(cache_path(kind, split), dtype=np.uint8, mode=mode, shape=(n, *SHAPES[kind]))


def _official():
    sys.path.insert(0, str(GEOFLOW_DIR))
    from kitti import data as kd, utils as ku
    return kd, ku


def official_ops(img, heading, gsx, gsy, theta):
    """The exact PIL call sequence of kitti.data.SatGrdDataset(.Test).__getitem__ (same constants from kitti.utils)."""
    from PIL import Image
    import torchvision.transforms.functional as TF
    kd, ku = _official()
    mpp = ku.get_meter_per_pixel(scale=1); P_lon = 20 / mpp; P_lat = 20 / mpp
    sat_rot = img.rotate(-heading / np.pi * 180)
    sat_align = sat_rot.transform(sat_rot.size, Image.AFFINE, (1, 0, ku.CameraGPS_shift_left[0] / mpp, 0, 1, ku.CameraGPS_shift_left[1] / mpp),
                                  resample=Image.BILINEAR)
    sh = sat_align.transform(sat_align.size, Image.AFFINE, (1, 0, gsx * P_lon, 0, 1, -gsy * P_lat), resample=Image.BILINEAR)
    return TF.center_crop(sh.rotate(theta * 10), ku.SatMap_process_sidelength)


def grd_path(key):
    return KITTI_ROOT / "raw_data" / key[:38] / "image_02/data" / key[38:].lower()


def render(kind, key, gsx=None, gsy=None, theta=None, h=None):
    from PIL import Image
    if kind == "ground":
        from torchvision import transforms
        with Image.open(grd_path(key), "r") as im:
            return np.asarray(transforms.Resize(size=(256, 1024))(im.convert("RGB")), np.uint8)
    if kind == "tile":
        # Cached whole. A smaller centre crop would hold every reachable pixel, but PIL's fixed-point affine / rotate
        # then rounds ~1 % of the output pixels differently (measured), which breaks bit-identity with the official ops.
        with Image.open(KITTI_ROOT / "satmap" / key, "r") as im:
            a = np.asarray(im.convert("RGB"), np.uint8)
        if a.shape != SHAPES["tile"]:
            fail("tile_size", f"{key}: satellite tile {a.shape}, expected {SHAPES['tile']}")
        return a
    kd, ku = _official()
    mpp = float(ku.get_meter_per_pixel(scale=1)); P = 20.0 / mpp
    if kind == "crop":
        with Image.open(KITTI_ROOT / "satmap" / key, "r") as im:
            return np.asarray(official_ops(im.convert("RGB"), h, gsx, gsy, theta), np.uint8)
    if kind == "osm":
        from osm_dataset import load_osm, osm_ops
        o = osm_ops(load_osm(str(KITTI_ROOT / "osm"), key), h, gsx, gsy, theta, mpp, P, P, 10.0, 512).numpy().astype(np.uint8)
        return np.packbits(o, axis=0, bitorder="little")[0] if o.shape[0] == 8 else fail("osm_channels", str(o.shape))
    raise ValueError(kind)


def _work(args):
    kind, split, n, rows = args
    mm = np.memmap(cache_path(kind, split), dtype=np.uint8, mode="r+", shape=(n, *SHAPES[kind]))
    for i, key, gsx, gsy, th, h in rows:
        mm[i] = render(kind, key, gsx, gsy, th, h)
    mm.flush()
    return len(rows)


def digest(mm, n):
    idx = np.sort(np.random.default_rng(0).choice(n, size=min(64, n), replace=False))
    hh = hashlib.sha256()
    for i in idx:
        hh.update(np.ascontiguousarray(mm[i]).tobytes())
    return hh.hexdigest()


def verify_official(kind, split, mm, fr, n_check):
    import torch
    kd, ku = _official()
    lines = list(fr["line"]); tmp = LOCAL / f"official_lines_{split}.txt"; tmp.write_text("\n".join(lines) + "\n")
    side = ku.get_process_satmap_sidelength()
    tf = (kd._build_transform((side, side), augment=False), kd._build_transform((256, 1024), augment=False))
    if kind == "crop":
        ds = kd.SatGrdDatasetTest(root=str(KITTI_ROOT), file=str(tmp), transform=tf)
    else:
        from osm_dataset import OSMTestDataset
        ds = OSMTestDataset(root=str(KITTI_ROOT), file=str(tmp), transform=tf, osm_root=str(KITTI_ROOT / "osm"), mode="osm")
    idx = np.linspace(0, len(ds) - 1, min(n_check, len(ds))).astype(int); worst = 0.0
    for i in idx:
        s = ds[int(i)][0]
        if kind == "crop":
            x = torch.from_numpy(((np.asarray(mm[i], np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1).copy())
            worst = max(worst, float((s - x).abs().max()))
        else:
            bits = np.unpackbits(np.asarray(mm[i])[None], axis=0, count=8, bitorder="little").astype(np.float32)
            worst = max(worst, float(np.abs(s[3:].numpy() - bits).max()))
    tol = 1e-6 if kind == "crop" else 0.0
    if worst > tol:
        fail(f"cache_{kind}_{split}", f"cache vs official dataset max |diff| {worst:.3g} > {tol}")
    return {"n_check": int(len(idx)), "max_abs_diff_vs_official": worst}


def verify_redecode(kind, split, mm, fr):
    n = len(fr["key"]); idx = np.random.default_rng(1).choice(n, size=min(n, max(20, n // 100)), replace=False)
    bad = [int(i) for i in idx if not np.array_equal(np.asarray(mm[i]), render(kind, str(fr["key"][i])))]
    if bad:
        fail(f"cache_{kind}_{split}", f"{len(bad)} re-decoded rows differ, e.g. {bad[:3]}")
    return {"n_check": int(len(idx)), "exact": True}


def build(kind, split, nproc, n_check):
    fr = load_frames(split); n = len(fr["key"])
    meta_p = OUT / "cache_meta" / f"{kind}_{split}.json"; meta = read_json(meta_p)
    p = cache_path(kind, split); nbytes = n * int(np.prod(SHAPES[kind]))
    if p.exists() and p.stat().st_size == nbytes and meta and meta.get("complete") and meta.get("code") == CHASH \
            and meta.get("n") == n and digest(open_cache(kind, split, n), n) == meta.get("digest"):
        log(f"cache {kind}_{split}: present, digest verified")
        return meta
    LOCAL.mkdir(parents=True, exist_ok=True)
    np.memmap(p, dtype=np.uint8, mode="w+", shape=(n, *SHAPES[kind])).flush()
    rows = [(i, str(fr["key"][i]), float(fr["gsx"][i]), float(fr["gsy"][i]), float(fr["theta"][i]), float(fr["h"][i])) for i in range(n)]
    chunks = [rows[s:s + 64] for s in range(0, n, 64)]
    import time
    t0 = time.time()
    with Pool(nproc) as pool:
        done = 0
        for k in pool.imap_unordered(_work, [(kind, split, n, c) for c in chunks]):
            done += k
    dt = time.time() - t0
    mm = open_cache(kind, split, n)
    chk = verify_redecode(kind, split, mm, fr) if kind in ("ground", "tile") else verify_official(kind, split, mm, fr, n_check)
    meta = {"code": CHASH, "n": n, "shape": [n, *SHAPES[kind]], "digest": digest(mm, n), "complete": True,
            "build_s": dt, "rows_per_s": n / max(dt, 1e-9), "procs": nproc, "check": chk}
    atomic_write_json(meta_p, meta)
    log(f"cache {kind}_{split}: {n} rows in {dt:.0f} s ({n / max(dt, 1e-9):.0f}/s, {nproc} procs), check {chk}")
    return meta


PLAN = [("ground", s) for s in SPLITS_V] + [("tile", "strain")] + [(k, s) for k in ("crop", "osm") for s in ("sval", "test1", "test2")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=int(os.environ.get("CACHE_PROCS", os.cpu_count() or 4)))
    ap.add_argument("--n-check", type=int, default=200)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    import shutil
    need = sum(len(load_frames(s)["key"]) * int(np.prod(SHAPES[k])) for k, s in PLAN)
    LOCAL.mkdir(parents=True, exist_ok=True)
    have = sum(cache_path(k, s).stat().st_size for k, s in PLAN if cache_path(k, s).exists())
    free = shutil.disk_usage(LOCAL).free
    if need - have > free - 5e9:
        fail("disk", f"caches need {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free on {LOCAL}")
    log(f"caches: {need / 1e9:.1f} GB total on {LOCAL} ({free / 1e9:.0f} GB free)")
    for k, s in PLAN:
        if a.only and k not in a.only.split(","):
            continue
        build(k, s, a.nproc, a.n_check)


if __name__ == "__main__":
    sys.exit(main())
