#!/usr/bin/env python3
"""Along-road frame pairs for the D1 temporal-consistency loss (training only) and the pair diagnostics.

Geometry (follows kitti/data.py exactly). Frame i's aerial crop: satmap_i (north-up, centred on GPS_i) ->
rotate(-heading_i deg) [forward -> +x] -> shift by CameraGPS_shift_left (camera_i -> centre) -> random shift
(gsx, gsy) -> rotate(theta * 10 deg) -> centre crop. In the heading-aligned frame (x forward, y image-down, metres)
a world displacement (east e, north n) is  D = (e cos h_i + n sin h_i,  e sin h_i - n cos h_i).
Camera position (world) = GPS + 1.08 fwd + 0.26 right, right = (sin h, -cos h) (= utils.CameraGPS_shift_left).
Labels (metres, crop frame): g_i = Rot(-gsx*20, gsy*20) (= generate_correlation_GTXY * 20) and
g_j = g_i + Rot(D_ij), with Rot = PIL's counter-clockwise rotation by theta*10 deg in image coordinates:
(dx, dy) -> (dx cos + dy sin, -dx sin + dy cos).  Checked by a marker test against the real PIL pipeline.

Pair rule: same drive, 1 <= |frame_i - frame_j| <= 30, |dheading| <= 5 deg, along-road |D_fwd| in [3, 15] m,
lateral |D_lat| <= 3 m (both directions i->j and j->i kept). The +-20 m inside test needs the random shift and is
applied when the sample is drawn (shift re-drawn until g_j is inside; see PairDataset).

  python pairs.py --root KITTI --names-file list.txt --drives-json source_split.json --which source_train --out pairs_train.csv
"""
from __future__ import annotations

import argparse, csv, json, math, os

import numpy as np
from PIL import Image

CAM_FWD, CAM_RIGHT = 1.08, 0.26        # utils.CameraGPS_shift_left
R_EARTH, LAT0 = 6378137.0, 49.015      # utils.gps2utm


def gps2utm(lat, lon, lat0=LAT0):
    s = np.cos(lat0 * np.pi / 180)
    return s * R_EARTH * np.pi * lon / 180, s * R_EARTH * np.log(np.tan(np.pi * (90 + lat) / 360))


def read_pose(root, name):
    drive_dir, image_no = name[:38], name[38:]
    p = os.path.join(root, "raw_data", drive_dir, "oxts/data", image_no.lower().replace(".png", ".txt"))
    v = open(p).readline().split(" ")
    return float(v[0]), float(v[1]), float(v[5])        # lat, lon, yaw (heading, rad, 0 = east, CCW)


def camera_enu(lat, lon, h):
    x, y = gps2utm(lat, lon)
    return np.array([x + CAM_FWD * np.cos(h) + CAM_RIGHT * np.sin(h), y + CAM_FWD * np.sin(h) - CAM_RIGHT * np.cos(h)])


def aligned_disp(d_en, h_i):
    e, n = d_en
    return np.array([e * np.cos(h_i) + n * np.sin(h_i), e * np.sin(h_i) - n * np.cos(h_i)])


def rot_theta(d, theta_norm, rot_range=10.0):
    a = math.radians(theta_norm * rot_range); c, s = math.cos(a), math.sin(a)
    return np.array([d[0] * c + d[1] * s, -d[0] * s + d[1] * c])


def label_i(gsx, gsy, theta_norm, shift_m=20.0):
    return rot_theta(np.array([-gsx * shift_m, gsy * shift_m]), theta_norm)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def build_pairs(root, names, max_gap=30, max_dh_deg=5.0, fwd_range=(3.0, 15.0), max_lat=3.0):
    by_drive = {}
    for n in names:
        by_drive.setdefault(n[11:37], []).append(n)
    rows = []
    for d, ns in sorted(by_drive.items()):
        ns = sorted(ns, key=lambda x: int(x[-14:-4]))
        fr = np.array([int(x[-14:-4]) for x in ns])
        poses = [read_pose(root, x) for x in ns]
        cams = np.array([camera_enu(*p) for p in poses]); hs = np.array([p[2] for p in poses])
        for a in range(len(ns)):
            lo, hi = np.searchsorted(fr, fr[a] - max_gap), np.searchsorted(fr, fr[a] + max_gap, side="right")
            for b in range(lo, hi):
                if a == b or abs(fr[a] - fr[b]) > max_gap:
                    continue
                dh = math.degrees(abs(wrap(hs[b] - hs[a])))
                if dh > max_dh_deg:
                    continue
                D = aligned_disp(cams[b] - cams[a], hs[a])
                if not (fwd_range[0] <= abs(D[0]) <= fwd_range[1] and abs(D[1]) <= max_lat):
                    continue
                rows.append({"name_i": ns[a], "name_j": ns[b], "drive": d, "gap": int(fr[b] - fr[a]),
                             "d_fwd": float(D[0]), "d_lat": float(D[1]), "dheading_deg": float(math.degrees(wrap(hs[b] - hs[a])))})
    return rows


# ------------------------------------------------------------------ checks
def official_crop(sat, heading, gsx, gsy, theta, mpp, P, rot_range=10.0, side=512):
    """Exact copy of the PIL operations of kitti.data.SatGrdDataset.__getitem__ (before tensor transforms)."""
    sat_rot = sat.rotate(-heading / np.pi * 180)
    sat_align = sat_rot.transform(sat_rot.size, Image.AFFINE, (1, 0, CAM_FWD / mpp, 0, 1, CAM_RIGHT / mpp), resample=Image.BILINEAR)
    s2 = sat_align.transform(sat_align.size, Image.AFFINE, (1, 0, gsx * P, 0, 1, -gsy * P), resample=Image.BILINEAR)
    s3 = s2.rotate(theta * rot_range)
    W, H = s3.size; l, t = int(round((W - side) / 2.0)), int(round((H - side) / 2.0))
    return s3.crop((l, t, l + side, t + side))


def marker_check(n=200, mpp=0.19580, size=512, seed=0):
    """Synthetic north-up satmap (GPS_i at the centre) with a marker at camera j; run the official PIL ops for frame i;
    the marker must appear at 256 + g_j / mpp. Returns max |error| in px over n random configurations."""
    rng = np.random.default_rng(seed); P = 20.0 / mpp; worst = 0.0; used = 0
    for _ in range(n):
        h_i = rng.uniform(-np.pi, np.pi)
        fvec = np.array([np.cos(h_i), np.sin(h_i)]); rvec = np.array([np.sin(h_i), -np.cos(h_i)])
        cam_i = CAM_FWD * fvec + CAM_RIGHT * rvec                       # ENU relative to GPS_i (image centre)
        want = cam_i + rng.uniform(3, 15) * rng.choice([-1, 1]) * fvec + rng.uniform(-3, 3) * rvec
        xi, yi = int(size / 2 + want[0] / mpp), int(size / 2 - want[1] / mpp)
        img = np.zeros((size, size), np.float32); img[yi - 1:yi + 3, xi - 1:xi + 3] = 255
        cx0, cy0 = xi + 1.0, yi + 1.0                                   # continuous centre of the 4x4 block
        cam_j = np.array([(cx0 - size / 2) * mpp, -(cy0 - size / 2) * mpp])
        gsx, gsy, th = rng.uniform(-0.5, 0.5, 3)
        out = np.asarray(official_crop(Image.fromarray(img.astype(np.uint8)).convert("RGB"), h_i, gsx, gsy, th, mpp, P))[..., 0].astype(float)
        ys, xs = np.nonzero(out > 0)
        if len(xs) == 0:
            continue
        w = out[ys, xs]; ox, oy = (w * (xs + 0.5)).sum() / w.sum(), (w * (ys + 0.5)).sum() / w.sum()
        gj = label_i(gsx, gsy, th) + rot_theta(aligned_disp(cam_j - cam_i, h_i), th)
        worst = max(worst, abs(size / 2 + gj[0] / mpp - ox), abs(size / 2 + gj[1] / mpp - oy)); used += 1
    assert used > n // 2
    return worst


def phase_corr_check(root, rows, n=30, seed=0, mpp=None):
    """Real satmaps: satmap_j (centred on GPS_j) vs satmap_i must be shifted by (GPS_j - GPS_i)/mpp (east, -north)."""
    rng = np.random.default_rng(seed); res = []
    for k in rng.choice(len(rows), size=min(n, len(rows)), replace=False):
        r = rows[k]
        a = np.asarray(Image.open(os.path.join(root, "satmap", r["name_i"])).convert("L"), np.float64)
        b = np.asarray(Image.open(os.path.join(root, "satmap", r["name_j"])).convert("L"), np.float64)
        win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
        Fa, Fb = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
        c = np.fft.ifft2(Fa * np.conj(Fb) / (np.abs(Fa * np.conj(Fb)) + 1e-9)).real
        dy, dx = np.unravel_index(np.argmax(c), c.shape)
        dy = dy - a.shape[0] if dy > a.shape[0] // 2 else dy; dx = dx - a.shape[1] if dx > a.shape[1] // 2 else dx
        gi = np.array(gps2utm(*read_pose(root, r["name_i"])[:2])); gj = np.array(gps2utm(*read_pose(root, r["name_j"])[:2]))
        e, nn = gj - gi
        res.append({"pair": f'{r["name_i"]}|{r["name_j"]}', "measured_dx": int(dx), "measured_dy": int(dy),
                    "pred_dx": float(e / mpp), "pred_dy": float(-nn / mpp)})
    # content of b appears in a shifted by +disp: a(x) ~ b(x - disp)  ->  correlation peak at +disp
    err = [max(abs(x["measured_dx"] - x["pred_dx"]), abs(x["measured_dy"] - x["pred_dy"])) for x in res]
    return {"n": len(res), "frac_within_2px": float(np.mean(np.array(err) <= 2)) if err else None,
            "median_err_px": float(np.median(err)) if err else None, "pairs": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--names-file", required=True)
    ap.add_argument("--drives-json", default=None); ap.add_argument("--which", default=None, help="source_train / source_val (key prefix)")
    ap.add_argument("--out", required=True); ap.add_argument("--phase-check", type=int, default=30)
    a = ap.parse_args()
    names = [l.split(" ")[0].strip() for l in open(a.names_file) if l.strip()]
    if a.drives_json:
        keep = set(json.load(open(a.drives_json))[f"{a.which}_drives"]); names = [n for n in names if n[11:37] in keep]
    rows = build_pairs(a.root, names)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import sys
    sys.path.insert(0, os.environ.get("GEOFLOW_DIR", ""))
    from kitti.utils import get_meter_per_pixel
    mpp = float(get_meter_per_pixel(scale=1))
    per_drive = {}
    for r in rows:
        per_drive[r["drive"]] = per_drive.get(r["drive"], 0) + 1
    fw = np.array([r["d_fwd"] for r in rows])
    info = {"n_frames": len(names), "n_pairs": len(rows), "pairs_per_drive": per_drive,
            "hist_d_fwd": dict(zip([f"{x:+.0f}" for x in np.arange(-15, 15, 1.0)], np.histogram(fw, bins=np.arange(-15, 16, 1.0))[0].tolist())),
            "frac_forward_when_j_after_i": float(np.mean([r["d_fwd"] > 0 for r in rows if r["gap"] > 0])) if rows else None,
            "marker_check_max_px": marker_check(mpp=mpp)}
    if a.phase_check:
        info["phase_correlation_check"] = phase_corr_check(a.root, rows, a.phase_check, mpp=mpp)
    json.dump(info, open(a.out.replace(".csv", "_info.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in info.items() if k != "phase_correlation_check"}, indent=1))
    if a.phase_check:
        pc = info["phase_correlation_check"]; print("phase correlation:", pc["frac_within_2px"], "within 2 px, median", pc["median_err_px"])
    assert info["marker_check_max_px"] < 1.0, "pair label geometry does not match the PIL pipeline"


if __name__ == "__main__":
    main()
