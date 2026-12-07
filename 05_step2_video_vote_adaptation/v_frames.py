"""V1 frame tables, priors ("GPS/heading sensor"), odometry chains and the ground-truth store.

Splits used in V1
  strain : source_train frames of train_files.txt (labelled training; random official perturbations)
  sval   : source_val frames with FIXED perturbations ($RUNS/d1_round1/source_val_files.txt; selection)
  test1  : same-area test (fixed perturbations of test1_files.txt)
  test2  : cross-area development / target (fixed perturbations of test2_files.txt)

Information separation (round rule: GT never enters a target-frame code path)
  frames_<split>.npz  key, line, drive, frame, applied perturbation (gsx, gsy, theta) of the fixed crop, heading h,
                      chain segment id. (gsx, gsy, theta) define the crop pixels; they are used ONLY by the image
                      renderer (cache building), never by fusion or labelling code.
  prior_<split>.npz   the per-frame "sensor" reading of the fixed crop: crop centre C (world E, N) and the crop axes in
                      world (ex, ey; orthonormal). World <-> crop: p = ((W - C).ex, (W - C).ey); W = C + px ex + py ey.
                      This is what a deployed system knows (its noisy GPS prior and the orientation it cropped with).
  odo_<split>.npz     odometry substitute: OXTS relative displacement to the next frame of the chain (world), step
                      length; chain segments break at frame gaps > 50 (5 s) or steps > 15 m. Absolute positions never stored.
  gt_<split>.npz      true camera position (world). Readable ONLY through load_gt(split, purpose) with purpose in
                      {diagnostics, eval, prior_synthesis, source_labels}; V1_HIDE_GT=1 makes it raise (leak test).
The prior is synthesised once here from GT + the fixed perturbation (exactly how the KITTI test files construct the crop);
it is the only place where GT and the perturbation meet.

World frame: official kitti.utils.gps2utm (via pairs.gps2utm); camera = GPS + 1.08 m forward + 0.26 m right.
Crop frame: metres, origin crop centre, x = crop column direction (nominal forward), y = image down (nominal right).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

from v_common import OUT, RUNS, KITTI_ROOT, SMOKE, M, atomic_npz, atomic_write_json, drive_of, fail, log, read_json

SPLITS_V = ("strain", "sval", "test1", "test2")
GT_PURPOSES = {"diagnostics", "eval", "prior_synthesis", "source_labels"}
ROT_DEG = 10.0


# ---------------------------------------------------------------- geometry (numpy)
def read_oxts(name: str, root: Path = KITTI_ROOT):
    p = root / "raw_data" / name[:38] / "oxts/data" / name[38:].lower().replace(".png", ".txt")
    v = p.read_text().split("\n", 1)[0].split(" ")
    return float(v[0]), float(v[1]), float(v[5])


def gps2utm(lat, lon, lat0=49.015):
    s = np.cos(lat0 * np.pi / 180); R = 6378137.0
    return s * R * np.pi * lon / 180, s * R * np.log(np.tan(np.pi * (90 + lat) / 360))


def camera_world(lat, lon, h):
    x, y = gps2utm(lat, lon)
    return np.array([x + 1.08 * np.cos(h) + 0.26 * np.sin(h), y + 1.08 * np.sin(h) - 0.26 * np.cos(h)])


def fwd_right(h):
    h = np.asarray(h, np.float64)
    return np.stack([np.cos(h), np.sin(h)], -1), np.stack([np.sin(h), -np.cos(h)], -1)


def crop_axes(h, theta_norm):
    """World directions of the crop +x / +y axes for heading h and the crop's rotation perturbation theta."""
    f, r = fwd_right(h)
    a = np.deg2rad(np.asarray(theta_norm, np.float64) * ROT_DEG)[..., None]
    return np.cos(a) * f + np.sin(a) * r, -np.sin(a) * f + np.cos(a) * r


def synth_prior(cam, h, gsx, gsy, theta):
    """Crop centre and axes of the official crop with applied shift (gsx, gsy) and rotation theta (normalised)."""
    f, r = fwd_right(h)
    C = cam + (np.asarray(gsx)[..., None] * M) * f - (np.asarray(gsy)[..., None] * M) * r
    ex, ey = crop_axes(h, theta)
    return C, ex, ey


def world_to_crop(W, C, ex, ey):
    d = np.asarray(W, np.float64) - C
    return np.stack([(d * ex).sum(-1), (d * ey).sum(-1)], -1)


def crop_to_world(p, C, ex, ey):
    p = np.asarray(p, np.float64)
    return C + p[..., :1] * ex + p[..., 1:2] * ey


def official_label_m(gsx, gsy, theta):
    """kitti.data generate_correlation_GTXY(gsx, gsy, theta) * 20 (crop metres of the camera)."""
    a = np.deg2rad(np.asarray(theta) * ROT_DEG); c, s = np.cos(a), np.sin(a)
    gsx, gsy = np.asarray(gsx), np.asarray(gsy)
    return np.stack([(-gsx * c + gsy * s) * M, (gsx * s + gsy * c) * M], -1)


def lonlat_true(err_world, h):
    """Signed (lon, lat) components of world errors along the TRUE heading (diagnostics)."""
    f, r = fwd_right(h)
    return (err_world * f).sum(-1), (err_world * r).sum(-1)


# ---------------------------------------------------------------- stores
def frames_path(split):
    return OUT / "frames" / f"frames_{split}.npz"


def load_npz(p) -> dict:
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_frames(split):
    return load_npz(frames_path(split))


def load_prior(split):
    return load_npz(OUT / "frames" / f"prior_{split}.npz")


def load_odo(split):
    return load_npz(OUT / "frames" / f"odo_{split}.npz")


def load_gt(split, purpose: str):
    if purpose not in GT_PURPOSES:
        raise RuntimeError(f"load_gt: purpose {purpose!r} not allowed")
    if os.environ.get("V1_HIDE_GT") == "1":
        raise RuntimeError(f"load_gt({split}, {purpose}) called while V1_HIDE_GT=1 (GT must not be read on this path)")
    return load_npz(OUT / "frames" / f"gt_{split}.npz")


def chains(drive, frame, step, max_gap=50, max_step=15.0):
    """Segment ids along each drive (frames sorted by number); step[i] = |cam_next - cam_i| in sorted order."""
    seg = np.full(len(frame), -1, np.int64); nxt = np.full(len(frame), -1, np.int64); s = 0
    for d in sorted(set(drive.tolist())):
        idx = np.flatnonzero(drive == d)
        idx = idx[np.argsort(frame[idx], kind="stable")]
        for j, i in enumerate(idx):
            if j > 0:
                p = idx[j - 1]
                if frame[i] - frame[p] > max_gap or frame[i] == frame[p] or step[p] > max_step:
                    s += 1
                else:
                    nxt[p] = i
            seg[i] = s
        s += 1
    return seg, nxt


def build_split(split, lines, part=None):
    keys = [ln.split(" ")[0] for ln in lines]
    n = len(keys)
    fr = np.array([int(k[-14:-4]) for k in keys], np.int64)
    drv = np.array([drive_of(k) for k in keys])
    ox = [read_oxts(k) for k in keys]
    lat = np.array([o[0] for o in ox]); lon = np.array([o[1] for o in ox]); h = np.array([o[2] for o in ox])
    cam = np.stack([camera_world(lat[i], lon[i], h[i]) for i in range(n)])
    if split == "strain":
        gsx = gsy = th = np.full(n, np.nan)
    else:
        p = [ln.split(" ") for ln in lines]
        if any(len(x) != 4 for x in p):
            fail("split_lines", f"{split}: expected 'name gsx gsy theta' lines")
        gsx = -np.array([float(x[1]) for x in p]); gsy = -np.array([float(x[2]) for x in p])   # official test negation
        th = np.array([float(x[3]) for x in p])
    # odometry: next frame of the same drive in frame order
    order_step = np.full(n, np.inf)
    for d in sorted(set(drv.tolist())):
        idx = np.flatnonzero(drv == d); idx = idx[np.argsort(fr[idx], kind="stable")]
        if len(idx) > 1:
            order_step[idx[:-1]] = np.linalg.norm(cam[idx[1:]] - cam[idx[:-1]], axis=1)
    seg, nxt = chains(drv, fr, order_step)
    delta = np.zeros((n, 2)); ok = nxt >= 0
    delta[ok] = cam[nxt[ok]] - cam[ok]
    arrs = dict(key=np.array(keys), line=np.array(lines), drive=drv, frame=fr, gsx=gsx, gsy=gsy, theta=th, h=h, seg=seg)
    if part is not None:
        arrs["part"] = part
    atomic_npz(frames_path(split), **arrs)
    atomic_npz(OUT / "frames" / f"gt_{split}.npz", cam=cam, lat=lat, lon=lon)
    atomic_npz(OUT / "frames" / f"odo_{split}.npz", next=nxt, delta=delta, step=np.linalg.norm(delta, axis=1) * ok, seg=seg, h=h)
    if split != "strain":
        C, ex, ey = synth_prior(cam, h, gsx, gsy, th)
        atomic_npz(OUT / "frames" / f"prior_{split}.npz", C=C, ex=ex, ey=ey)
    nseg = len(set(seg.tolist()))
    log(f"frames {split}: {n} frames, {len(set(drv.tolist()))} drives, {nseg} chain segments, "
        f"median step {np.median(order_step[np.isfinite(order_step)]) if np.isfinite(order_step).any() else 0:.2f} m")
    return {"n": n, "drives": sorted(set(drv.tolist())), "segments": nseg,
            "per_drive": {d: int((drv == d).sum()) for d in sorted(set(drv.tolist()))}}


def contiguous_run(lines, k, max_gap=50):
    """Longest run of frames (sorted by frame number) with gaps <= max_gap, truncated to k lines (smoke only)."""
    fr = sorted(lines, key=lambda ln: int(ln.split(" ")[0][-14:-4]))
    nums = [int(ln.split(" ")[0][-14:-4]) for ln in fr]
    best, start = (0, 0), 0
    for i in range(1, len(fr) + 1):
        if i == len(fr) or nums[i] - nums[i - 1] > max_gap or nums[i] == nums[i - 1]:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = i
    return fr[best[0]:best[1]][:k]


def source_split():
    js = read_json(RUNS / "d1_round1" / "source_split.json")
    if not js:
        fail("source_split", f"{RUNS}/d1_round1/source_split.json missing")
    return set(js["source_train_drives"]), set(js["source_val_drives"])


def smoke_subset(lines, n, drive=None):
    if drive is not None:
        sel = [ln for ln in lines if drive_of(ln.split(" ")[0]) == drive]
        return sel[:n]
    idx = np.linspace(0, len(lines) - 1, min(n, len(lines))).astype(int)
    return [lines[i] for i in idx]


def checks_geometry() -> dict:
    """Round trip world <-> crop, prior consistency with the official label, PIL marker test (pairs.marker_check)."""
    rng = np.random.default_rng(0); n = 2000
    h = rng.uniform(-np.pi, np.pi, n); gsx, gsy, th = rng.uniform(-1, 1, (3, n))
    cam = rng.uniform(-1e5, 1e5, (n, 2))
    C, ex, ey = synth_prior(cam, h, gsx, gsy, th)
    W = cam + rng.normal(0, 15, (n, 2))
    rt = float(np.abs(crop_to_world(world_to_crop(W, C, ex, ey), C, ex, ey) - W).max())
    lab = float(np.abs(world_to_crop(cam, C, ex, ey) - official_label_m(gsx, gsy, th)).max())
    ortho = float(max(np.abs((ex * ey).sum(-1)).max(), np.abs(np.linalg.norm(ex, axis=1) - 1).max()))
    out = {"roundtrip_max_m": rt, "prior_vs_official_label_max_m": lab, "axes_orthonormal_err": ortho}
    try:
        sys.path.insert(0, os.environ.get("GEOFLOW_DIR", "/content/GeoFlow"))
        from kitti.utils import get_meter_per_pixel
        from pairs import marker_check
        out["pil_marker_max_px"] = float(marker_check(n=100, mpp=float(get_meter_per_pixel(scale=1))))
    except ImportError as e:
        out["pil_marker_max_px"] = None; out["pil_marker_note"] = f"skipped ({e})"
    out["pass"] = rt < 1e-3 and lab < 1e-6 and ortho < 1e-9 and (out["pil_marker_max_px"] is None or out["pil_marker_max_px"] < 1.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-n", type=int, default=240)
    ap.add_argument("--smoke-target", default="A:200,B:120",
                    help="SMOKE: per fold, the test2 drive with the most frames; its longest contiguous run (frame order), "
                         "up to this many frames (so P1, P2A and P2B all run on real chains)")
    a = ap.parse_args()
    root = KITTI_ROOT
    rd = lambda f: [ln.strip() for ln in Path(f).read_text().splitlines() if ln.strip()]
    tr_d, va_d = source_split()
    train = rd(root / "train_files.txt")
    strain = [ln for ln in train if drive_of(ln.split(" ")[0]) in tr_d]
    sval_f = RUNS / "d1_round1" / "source_val_files.txt"
    if not sval_f.is_file():
        fail("source_val_files", f"{sval_f} missing")
    sval = rd(sval_f)
    if any(drive_of(ln.split(" ")[0]) not in va_d for ln in sval):
        fail("source_val_files", "a source_val line is not on a source_val drive")
    if set(map(drive_of, (l.split(" ")[0] for l in strain))) & va_d:
        fail("source_split", "source_train contains a source_val drive")
    t1, t2 = rd(root / "test1_files.txt"), rd(root / "test2_files.txt")
    if SMOKE:
        strain = smoke_subset(strain, 4 * a.smoke_n)
        sval, t1 = smoke_subset(sval, a.smoke_n), smoke_subset(t1, a.smoke_n)
        sel = []
        from v_common import FOLDS
        for spec in a.smoke_target.split(","):
            fold, k = spec.split(":")
            cnt = {d: sum(1 for ln in t2 if drive_of(ln.split(" ")[0]) == d) for d in FOLDS[fold]}
            d = max(cnt, key=cnt.get)
            got = contiguous_run([ln for ln in t2 if drive_of(ln.split(" ")[0]) == d], int(k))
            log(f"smoke target fold {fold}: drive {d} ({cnt[d]} test2 frames) -> {len(got)} contiguous frames")
            if len(got) < 30:
                fail("smoke_target", f"fold {fold}: longest contiguous run of {d} has only {len(got)} frames")
            sel += got
        t2 = sel
    meta = {"smoke": SMOKE}
    for sp, lines in (("strain", strain), ("sval", sval), ("test1", t1), ("test2", t2)):
        meta[sp] = build_split(sp, lines)
    meta["geometry_checks"] = checks_geometry()
    atomic_write_json(OUT / "frames" / "frames_meta.json", meta)
    g = meta["geometry_checks"]
    log(f"geometry: round trip {g['roundtrip_max_m']:.2e} m, prior vs official label {g['prior_vs_official_label_max_m']:.2e} m, "
        f"PIL marker {g['pil_marker_max_px']} px")
    if not g["pass"]:
        fail("geometry", str(g))


if __name__ == "__main__":
    sys.exit(main())
