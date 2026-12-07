#!/usr/bin/env python3
"""O1 diagnostic 5 (information floor). For every test1 / test2 sample: signed along-road distance from the GT camera
position to the nearest OSM anchor node (crossing / traffic control) and to the nearest drivable-road intersection,
both from the per-tile lists written by osm_raster.py (metres relative to the tile centre, i.e. the frame GPS).
"Along road" = component along the vehicle heading; candidates restricted to |lateral| <= 15 m (road corridor proxy).
No candidate within the tile -> distance = inf (bin >= 50 m). "Anchor visible": an anchor with 0 < forward <= 40 m and
|bearing| <= 30 deg. Per arm (selected checkpoint per_sample.csv, same row order): lon MAE / R@1m / R@5m per bin.
The true camera position does not depend on the test perturbation (which only moves the aerial crop).
"""
from __future__ import annotations

import argparse, csv, json, math, os

import numpy as np

BINS = [(0, 10), (10, 20), (20, 35), (35, 50), (50, math.inf)]
LAT_BAND = 15.0


def nearest_along(cands, cam, heading):
    if not cands:
        return math.inf
    f = np.array([math.cos(heading), math.sin(heading)]); r = np.array([math.sin(heading), -math.cos(heading)])
    P = np.array([c[:2] for c in cands], float) - np.array(cam)
    fw, lt = P @ f, P @ r
    ok = np.abs(lt) <= LAT_BAND
    if not ok.any():
        return math.inf
    i = np.argmin(np.abs(fw[ok]))
    return float(fw[ok][i])


def visible(cands, cam, heading):
    if not cands:
        return False
    f = np.array([math.cos(heading), math.sin(heading)]); r = np.array([math.sin(heading), -math.cos(heading)])
    P = np.array([c[:2] for c in cands], float) - np.array(cam)
    fw, lt = P @ f, P @ r
    return bool(((fw > 0) & (fw <= 40) & (np.abs(np.degrees(np.arctan2(lt, fw))) <= 30)).any())


def binned(lon, dist):
    out = []
    for lo, hi in BINS:
        m = (np.abs(dist) >= lo) & (np.abs(dist) < hi)
        out.append({"bin": f"[{lo},{hi})" if hi != math.inf else f">={lo}", "n": int(m.sum()),
                    "lon_mae": float(lon[m].mean()) if m.any() else None, "lon_r1": float((lon[m] <= 1).mean() * 100) if m.any() else None,
                    "lon_r5": float((lon[m] <= 5).mean() * 100) if m.any() else None})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--o1", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--osm-root", required=True); ap.add_argument("--arms", nargs="+", default=["A0", "O1", "O2", "O3"])
    a = ap.parse_args()
    anch = json.load(open(os.path.join(a.osm_root, "anchors.json")))
    R = {}
    for sp in ("test2", "test1"):
        names = [l.split()[0] for l in open(os.path.join(a.root, f"{sp}_files.txt")) if l.strip()]
        da, di, vis = [], [], []
        for n in names:
            e = anch[n]
            da.append(nearest_along(e["anchors"], e["cam"], e["heading"])); di.append(nearest_along(e["inter"], e["cam"], e["heading"]))
            vis.append(visible(e["anchors"], e["cam"], e["heading"]))
        da, di, vis = np.array(da), np.array(di), np.array(vis)
        with open(os.path.join(a.o1, f"anchor_distances_{sp}.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["name", "dist_anchor_signed_m", "dist_intersection_signed_m", "anchor_visible"])
            for i, n in enumerate(names):
                w.writerow([n, f"{da[i]:.2f}", f"{di[i]:.2f}", int(vis[i])])
        R[sp] = {"n": len(names), "frac_anchor_within_50m": float((np.abs(da) < 50).mean()), "frac_visible": float(vis.mean()), "arms": {}}
        for arm in a.arms:
            p = os.path.join(a.o1, arm, "eval", "selected", sp, "per_sample.csv")
            if not os.path.exists(p):
                continue
            rows = list(csv.DictReader(open(p))); m = len(rows)
            assert [r["name"] for r in rows] == names[:m], f"{arm} {sp}: order differs"
            lon = np.array([float(r["lon_err"]) for r in rows])
            R[sp]["arms"][arm] = {"by_anchor": binned(lon, da[:m]), "by_intersection": binned(lon, di[:m]),
                                  "visible": {"n": int(vis[:m].sum()), "lon_mae": float(lon[vis[:m]].mean()) if vis[:m].any() else None},
                                  "not_visible": {"n": int((~vis[:m]).sum()), "lon_mae": float(lon[~vis[:m]].mean()) if (~vis[:m]).any() else None},
                                  "n_evaluated": m}
    json.dump(R, open(os.path.join(a.o1, "anchor_floor.json"), "w"), indent=2)
    print(json.dumps({sp: {k: v for k, v in R[sp].items() if k != "arms"} for sp in R}))


if __name__ == "__main__":
    main()
