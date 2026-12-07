#!/usr/bin/env python3
"""O1 round: OSM download / parse / per-tile rasterisation (8 binary channels, bit-packed) + checks.

Geo-referencing (reused from the official code, not re-derived):
  - metres: kitti.utils.gps2utm (official; Mercator scaled by cos(49.015)), the same function that defines the
    satellite metric in the HighlyAccurate pipeline;
  - metres per pixel: kitti.utils.get_meter_per_pixel(scale=1) (official);
  - tile centre: the frame's GPS (oxts lat/lon): kitti/data.py treats every satellite tile as north-up and centred on
    the frame's GPS (it rotates about the centre and shifts by CameraGPS_shift_left to reach the camera); data.py has no
    separate centre function. Pixel of a world point: x = W/2 + dE/mpp, y = H/2 - dN/mpp (continuous pixel coordinates;
    passed to PIL ImageDraw as is -- tested on a synthetic OSM file: features land within 0.4 px).
Channels (bit k -> channel k+1): 1 road, 2 footway, 3 building, 4 parking/driveway, 5 vegetation/water, 6 crossing,
7 traffic control, 8 vertical objects (widths in the prompt). OSM parsing: vendored OrienterNet maploc.osm.reader.
Source: OrienterNet's KITTI snapshot karlsruhe.osm (the file maploc/data/kitti/prepare.py downloads), else Overpass;
logged with date. Checks -> checks_osm.json; overlays -> examples/. Exit code 1 on a failed check.
"""
from __future__ import annotations

import argparse, json, math, os, sys, time, urllib.parse, urllib.request
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
from kitti import utils  # noqa: E402

ROAD = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "service", "living_street",
        "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "road"}
FOOT = {"footway", "cycleway", "path", "pedestrian", "steps", "bridleway"}
VEG_LANDUSE = {"grass", "forest", "meadow", "recreation_ground", "village_green", "allotments", "orchard", "vineyard", "farmland", "greenfield", "cemetery"}
VEG_NATURAL = {"wood", "scrub", "grassland", "water", "wetland", "heath", "tree_row"}
VEG_LEISURE = {"park", "garden", "nature_reserve"}
ETH_URL = "https://cvg-data.inf.ethz.ch/OrienterNet_CVPR2023/osm/karlsruhe.osm"
OVERPASS = "https://overpass-api.de/api/interpreter"
CAM_FWD, CAM_RIGHT = utils.CameraGPS_shift_left
FEAT = None            # set in the parent before forking the pool


def fetch_osm(out_dir, bbox_latlon, log):
    """Returns (path, source info). bbox_latlon = (min_lat, min_lon, max_lat, max_lon)."""
    os.makedirs(out_dir, exist_ok=True)
    p = Path(out_dir) / "karlsruhe.osm"
    if not p.exists():
        try:
            with urllib.request.urlopen(ETH_URL, timeout=120) as r, open(p, "wb") as fh:
                fh.write(r.read()); lm = r.headers.get("Last-Modified")
            json.dump({"url": ETH_URL, "last_modified": lm, "downloaded": time.ctime()}, open(p.with_suffix(".source.json"), "w"))
        except Exception as e:  # noqa
            log(f"ETH snapshot download failed: {e}")
            if p.exists():
                p.unlink()
    if p.exists():
        meta = json.load(open(p.with_suffix(".source.json"))) if p.with_suffix(".source.json").exists() else {"note": "file placed manually"}
        return p, meta | {"source": "OrienterNet KITTI snapshot (ETH)", "file_mtime": time.ctime(p.stat().st_mtime)}
    q = Path(out_dir) / "kitti_overpass.osm"
    if not q.exists():
        s, w, n, e = bbox_latlon[0] - 0.003, bbox_latlon[1] - 0.004, bbox_latlon[2] + 0.003, bbox_latlon[3] + 0.004
        query = f"[out:xml][timeout:900];(node({s},{w},{n},{e});way({s},{w},{n},{e});relation({s},{w},{n},{e}););(._;>;);out meta;"
        data = urllib.parse.urlencode({"data": query}).encode()
        with urllib.request.urlopen(urllib.request.Request(OVERPASS, data=data), timeout=1200) as r, open(q, "wb") as fh:
            fh.write(r.read())
        json.dump({"url": OVERPASS, "query": query, "downloaded": time.ctime()}, open(q.with_suffix(".source.json"), "w"))
    return q, json.load(open(q.with_suffix(".source.json"))) | {"source": "Overpass API (fallback)"}


def onroad_diag(osm_path, root, drives, out_json, log, radius=4.0, mpp=None, n_worst=4, n_typical=2):
    """For every frame of the given drives: highway tags of ways passing within `radius` m of the camera (any highway value)."""
    from maploc.osm.reader import OSMData
    from pairs import camera_enu
    data = OSMData.from_file(Path(osm_path))
    xy = {nid: np.array(utils.gps2utm(nd.geo[0], nd.geo[1])) for nid, nd in data.nodes.items()}
    segs, grid = [], defaultdict(list)
    for w in data.ways.values():
        if "highway" not in w.tags or len(w.nodes) < 2:
            continue
        P = np.array([xy[nd.id_] for nd in w.nodes])
        for a_, b_ in zip(P[:-1], P[1:]):
            k = len(segs); segs.append((a_, b_, w.tags.get("highway"), w.tags.get("service"), w.tags.get("access"), w.get_float("lanes")))
            lo, hi = np.minimum(a_, b_), np.maximum(a_, b_)
            for gx in range(int(lo[0] // 50), int(hi[0] // 50) + 1):
                for gy in range(int(lo[1] // 50), int(hi[1] // 50) + 1):
                    grid[(gx, gy)].append(k)
    from pairs import read_pose
    names = sorted({l.split()[0] for sp in ("train", "test1", "test2") for l in open(os.path.join(root, f"{sp}_files.txt")) if l.strip() and l.split()[0][11:37] in drives})
    R = {d: {"n": 0, "tags_within_%gm" % radius: defaultdict(int), "no_highway_within": 0, "nearest_dist_median": None} for d in drives}
    dists = defaultdict(list); per_frame = []
    for n in names:
        d = n[11:37]; c = camera_enu(*read_pose(root, n)); R[d]["n"] += 1
        ks = set(k for gx in (int(c[0] // 50) - 1, int(c[0] // 50), int(c[0] // 50) + 1) for gy in (int(c[1] // 50) - 1, int(c[1] // 50), int(c[1] // 50) + 1) for k in grid.get((gx, gy), ()))
        best, tags = 1e9, set()
        for k in ks:
            a_, b_, hw, sv, ac, _ = segs[k]; ab = b_ - a_; t = np.clip(np.dot(c - a_, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
            dd = float(np.linalg.norm(c - (a_ + t * ab))); best = min(best, dd)
            if dd <= radius:
                tags.add(f"{hw}" + (f"/service={sv}" if sv else "") + (f"/access={ac}" if ac else ""))
        dists[d].append(best); per_frame.append((d, n, best, sorted(tags)))
        if not tags:
            R[d]["no_highway_within"] += 1
        for t in tags:
            R[d]["tags_within_%gm" % radius][t] += 1
    for d in drives:
        R[d]["nearest_dist_median"] = float(np.median(dists[d])) if dists[d] else None
        R[d]["tags_within_%gm" % radius] = dict(sorted(R[d]["tags_within_%gm" % radius].items(), key=lambda kv: -kv[1]))
    json.dump(R, open(out_json, "w"), indent=2); log(json.dumps(R, indent=1))
    if mpp is None:
        return
    # overlays: satmap crop around the camera, OSM highway centre lines + drawn road width (what channel 0 would contain)
    od = os.path.join(os.path.dirname(out_json), "onroad_overlays"); os.makedirs(od, exist_ok=True)
    for d in drives:
        fr = sorted([f for f in per_frame if f[0] == d], key=lambda f: -f[2])
        if not fr:
            continue
        pick = fr[:n_worst] + [fr[len(fr) // 2 + i] for i in range(n_typical) if len(fr) // 2 + i < len(fr)]
        for j, (_, n, best, tags) in enumerate(pick):
            lat, lon, yaw = read_pose(root, n); Ec, Nc = utils.gps2utm(lat, lon); c = camera_enu(lat, lon, yaw)
            im = Image.open(os.path.join(root, "satmap", n)).convert("RGB"); W, H = im.size
            px = lambda q: (W / 2 + (q[0] - Ec) / mpp, H / 2 - (q[1] - Nc) / mpp)
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(ov); dl = ImageDraw.Draw(im)
            for (a_, b_, hw, sv, ac, ln) in segs:
                if min(np.linalg.norm(a_ - c), np.linalg.norm(b_ - c)) > 150:
                    continue
                if hw in ROAD:
                    wd = (max(ln, 2) * 3.0 if ln else 6.0) / mpp
                    dr.line([px(a_), px(b_)], fill=(255, 0, 0, 70), width=max(1, int(round(wd))))
                col = (255, 0, 0) if hw in ROAD else (255, 220, 0) if hw in FOOT else (0, 220, 255)
                dl.line([px(a_), px(b_)], fill=col, width=2)
            im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"); dl = ImageDraw.Draw(im)
            cx, cy = px(c); r2 = 2.0 / mpp
            dl.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), outline=(0, 255, 0), width=2)
            dl.line([(cx, cy), (cx + 6 / mpp * math.cos(yaw), cy - 6 / mpp * math.sin(yaw))], fill=(0, 255, 0), width=2)
            half = 40 / mpp; im = im.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
            dl = ImageDraw.Draw(im); dl.rectangle((0, 0, im.size[0], 14), fill=(0, 0, 0))
            dl.text((2, 1), f"{'worst' if j < n_worst else 'typical'} d={best:.1f}m {','.join(tags)[:60]}", fill=(255, 255, 255))
            im.save(os.path.join(od, f"{d}_{j}_{os.path.basename(n)}"))
    log("overlays ->", od, "(red = channel-0 roads: centre line + drawn width; yellow = foot; cyan = other highway; green = camera 2 m disc + heading)")


def build_features(osm_path, log):
    from maploc.osm.reader import OSMData
    data = OSMData.from_file(Path(osm_path))
    E = lambda node: np.array(utils.gps2utm(node.geo[0], node.geo[1]), dtype=np.float64)
    xy = {nid: E(nd) for nid, nd in data.nodes.items()}
    lines, polys, points, anchors = [], [], [], []
    deg = defaultdict(int); skipped_rel = 0
    for w in data.ways.values():
        t = w.tags; pts = np.array([xy[nd.id_] for nd in w.nodes]) if w.nodes else None
        if pts is None or len(pts) < 2:
            continue
        closed = w.nodes[0].id_ == w.nodes[-1].id_ and len(pts) >= 4
        hw = t.get("highway")
        if hw in ROAD:
            lanes = w.get_float("lanes"); width = max(lanes, 2) * 3.0 if lanes else 6.0
            lines.append((0, width, pts))
            for i, nd in enumerate(w.nodes):
                deg[nd.id_] += 1 if i in (0, len(w.nodes) - 1) else 2
            if t.get("service") == "driveway":
                lines.append((3, 3.0, pts))
        if hw in FOOT or t.get("footway") in ("sidewalk", "crossing"):
            lines.append((1, 1.5, pts))
        if t.get("footway") == "crossing" or (hw == "footway" and t.get("footway") == "crossing"):
            lines.append((5, 3.0, pts)); anchors.append(("crossing_way", pts.mean(0)))
        if closed and "building" in t:
            polys.append((2, pts, []))
        if closed and (t.get("amenity") in ("parking", "parking_space") or "parking" in t and hw is None):
            polys.append((3, pts, []))
        if closed and (t.get("landuse") in VEG_LANDUSE or t.get("natural") in VEG_NATURAL or t.get("leisure") in VEG_LEISURE or "water" in t):
            polys.append((4, pts, []))
    for r in data.relations.values():
        t = r.tags
        if t.get("type") != "multipolygon":
            continue
        ch = 2 if "building" in t else 3 if t.get("amenity") == "parking" else 4 if (t.get("landuse") in VEG_LANDUSE or t.get("natural") in VEG_NATURAL or t.get("leisure") in VEG_LEISURE) else None
        if ch is None:
            continue
        outer, inner = [], []
        for m in r.members:
            if m.type_ != "way" or m.ref not in data.ways:
                continue
            w = data.ways[m.ref]
            if len(w.nodes) >= 4 and w.nodes[0].id_ == w.nodes[-1].id_:
                (inner if m.role == "inner" else outer).append(np.array([xy[nd.id_] for nd in w.nodes]))
            else:
                skipped_rel += 1                                  # open member ways: not assembled (counted)
        for o in outer:
            polys.append((ch, o, inner))
    for nid, nd in data.nodes.items():
        t = nd.tags
        if t.get("highway") == "crossing":
            points.append((5, 3.0, xy[nid])); anchors.append(("crossing", xy[nid]))
        if t.get("highway") in ("traffic_signals", "stop", "give_way") or t.get("railway") == "level_crossing":
            points.append((6, 3.0, xy[nid])); anchors.append((t.get("highway") or "level_crossing", xy[nid]))
        if t.get("highway") == "street_lamp" or t.get("man_made") in ("pole", "utility_pole") or t.get("power") == "pole" or t.get("natural") == "tree":
            points.append((7, 1.5, xy[nid]))
    inter = [xy[n] for n, d in deg.items() if d >= 3]
    # grid index (100 m cells) over feature bounding boxes
    grid = defaultdict(list); cs = 100.0
    def add(kind, i, lo, hi):
        for gx in range(int(lo[0] // cs), int(hi[0] // cs) + 1):
            for gy in range(int(lo[1] // cs), int(hi[1] // cs) + 1):
                grid[(gx, gy)].append((kind, i))
    for i, (_, wd, p) in enumerate(lines):
        add("l", i, p.min(0) - wd, p.max(0) + wd)
    for i, (_, p, _) in enumerate(polys):
        add("p", i, p.min(0), p.max(0))
    for i, (_, rad, p) in enumerate(points):
        add("n", i, p - rad, p + rad)
    for i, (_, p) in enumerate(anchors):
        add("a", i, p, p)
    for i, p in enumerate(inter):
        add("i", i, p, p)
    info = {"nodes": len(data.nodes), "ways": len(data.ways), "relations": len(data.relations), "lines": len(lines), "polygons": len(polys),
            "points": len(points), "anchors": len(anchors), "intersections": len(inter), "skipped_open_multipolygon_members": skipped_rel,
            "bounds": None if data.box is None else [*map(float, data.box.min_), *map(float, data.box.max_)]}
    log(f"OSM features: {info}")
    return {"lines": lines, "polys": polys, "points": points, "anchors": anchors, "inter": inter, "grid": grid, "cs": cs}, info


def query(F, E, N, r):
    cs = F["cs"]; out = set()
    for gx in range(int((E - r) // cs), int((E + r) // cs) + 1):
        for gy in range(int((N - r) // cs), int((N + r) // cs) + 1):
            out.update(F["grid"].get((gx, gy), ()))
    return out


def raster_one(job):
    name, lat, lon, yaw, sat_path, out_path, mpp = job
    F = FEAT
    with Image.open(sat_path) as im:
        W, H = im.size
    Ec, Nc = utils.gps2utm(lat, lon)
    px = lambda p: [(W / 2 + (q[0] - Ec) / mpp, H / 2 - (q[1] - Nc) / mpp) for q in np.atleast_2d(p)]   # PIL draw coords behave as continuous - 0.5 already (tested)
    layers = [Image.new("L", (W, H), 0) for _ in range(8)]; dr = [ImageDraw.Draw(l) for l in layers]
    r = 0.75 * max(W, H) * mpp
    anchors, inter = [], []
    for kind, i in query(F, Ec, Nc, r):
        if kind == "l":
            ch, wd, p = F["lines"][i]; w = max(1, int(round(wd / mpp)))
            pp = px(p); dr[ch].line(pp, fill=1, width=w, joint="curve")
            for x, y in (pp[0], pp[-1]):
                dr[ch].ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=1)
        elif kind == "p":
            ch, o, holes = F["polys"][i]; dr[ch].polygon(px(o), fill=1)
            for h in holes:
                dr[ch].polygon(px(h), fill=0)
        elif kind == "n":
            ch, rad, p = F["points"][i]; (x, y), = px(p); rr = rad / mpp
            dr[ch].ellipse((x - rr, y - rr, x + rr, y + rr), fill=1)
        elif kind == "a":
            t, p = F["anchors"][i]
            if abs(p[0] - Ec) <= r and abs(p[1] - Nc) <= r:
                anchors.append([float(p[0] - Ec), float(p[1] - Nc), t])
        elif kind == "i":
            p = F["inter"][i]
            if abs(p[0] - Ec) <= r and abs(p[1] - Nc) <= r:
                inter.append([float(p[0] - Ec), float(p[1] - Nc)])
    A = np.stack([np.asarray(l, np.uint8) for l in layers])          # (8, H, W) in {0, 1}
    packed = np.zeros((H, W), np.uint8)
    for k in range(8):
        packed |= (A[k] & 1) << k
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(packed, "L").save(out_path, optimize=True)
    fwd = np.array([math.cos(yaw), math.sin(yaw)]); right = np.array([math.sin(yaw), -math.cos(yaw)])
    cam = CAM_FWD * fwd + CAM_RIGHT * right                           # camera relative to the tile centre (E, N)
    cx, cy = W / 2 + cam[0] / mpp, H / 2 - cam[1] / mpp
    rad = 2.0 / mpp; yy, xx = np.ogrid[:H, :W]
    disc = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= rad ** 2
    on_road = bool(A[0][disc].any())
    return {"name": name, "on_road": on_road, "nonempty": A.reshape(8, -1).mean(1).tolist(), "anchors": anchors, "inter": inter,
            "cam": cam.tolist(), "heading": yaw}


def main():
    global FEAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="KITTI root (satmap/, raw_data/, *_files.txt)")
    ap.add_argument("--osm-root", required=True, help="output: packed tiles mirror satmap/ paths here")
    ap.add_argument("--report-dir", required=True); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--road-extra", default="", help="comma list of extra highway values drawn in channel 1 (deviation, logged)")
    ap.add_argument("--known-offroad-drives", default="", help="comma list of drives whose < 90 %% car-on-road was inspected (onroad_overlays) and attributed to pose noise / width model; reported, not counted as failures (deviation, logged)")
    ap.add_argument("--diag-drives", default="", help="comma list of drives: only report highway tags under the camera, then exit")
    a = ap.parse_args()
    if a.road_extra:
        ROAD.update(x.strip() for x in a.road_extra.split(",") if x.strip())
    os.makedirs(a.report_dir, exist_ok=True); os.makedirs(os.path.join(a.report_dir, "examples"), exist_ok=True)
    logf = open(os.path.join(a.report_dir, "osm_raster.log"), "a")
    log = lambda *x: (print(*x, flush=True), logf.write(" ".join(map(str, x)) + "\n"), logf.flush())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pairs import read_pose
    mpp = float(utils.get_meter_per_pixel(scale=1))
    splits = {}
    for sp in ("train", "test1", "test2"):
        splits[sp] = [l.split()[0] for l in open(os.path.join(a.root, f"{sp}_files.txt")) if l.strip()]
    names = sorted(set(sum(splits.values(), [])))
    poses = {n: read_pose(a.root, n) for n in names}
    lat = np.array([poses[n][0] for n in names]); lon = np.array([poses[n][1] for n in names])
    bbox = (float(lat.min()), float(lon.min()), float(lat.max()), float(lon.max()))
    osm_path, src = fetch_osm(os.path.join(a.osm_root, "_source"), bbox, log)
    log("OSM source:", json.dumps(src), "| frame bbox (lat/lon):", bbox)
    if a.diag_drives:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        onroad_diag(osm_path, a.root, [x.strip() for x in a.diag_drives.split(",")], os.path.join(a.report_dir, "onroad_diag.json"), log, mpp=mpp)
        return
    FEAT, finfo = build_features(osm_path, log)
    if finfo["bounds"]:
        b = finfo["bounds"]; covered = b[0] <= bbox[0] and b[1] <= bbox[1] and b[2] >= bbox[2] and b[3] >= bbox[3]
        log("OSM file bounds cover all frames:", covered)
    jobs = [(n, *poses[n], os.path.join(a.root, "satmap", n), os.path.join(a.osm_root, n), mpp) for n in names]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = {r["name"]: r for r in pool.imap_unordered(raster_one, jobs, chunksize=32)}
    log(f"rasterised {len(res)} tiles in {time.time() - t0:.0f} s")
    json.dump({n: {k: v for k, v in r.items() if k in ("anchors", "inter", "cam", "heading")} for n, r in res.items()},
              open(os.path.join(a.osm_root, "anchors.json"), "w"))
    # ---------------- checks
    C = {"osm_source": src, "frame_bbox_latlon": bbox, "osm_feature_info": finfo, "mpp": mpp,
         "road_extra_highway_values": a.road_extra or None, "known_offroad_drives": a.known_offroad_drives or None, "road_highway_values": sorted(ROAD), "channels":
         ["road", "footway", "building", "parking", "vegetation_water", "crossing", "traffic_control", "vertical"]}
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from osm_dataset import marker_test
    C["shared_ops_marker_max_px"] = marker_test()
    ok = C["shared_ops_marker_max_px"] <= 0.5
    from pairs import camera_enu
    for sp, ns in splits.items():
        drv = defaultdict(list)
        for n in ns:
            drv[n[11:37]].append(n)
        per = {}
        for d, dn in sorted(drv.items()):
            on = float(np.mean([res[n]["on_road"] for n in dn]))
            ne = np.mean([res[n]["nonempty"] for n in dn], 0).tolist()
            dn_s = sorted(dn, key=lambda x: int(x[-14:-4])); P = np.array([camera_enu(*poses[n]) for n in dn_s])
            km = float(np.linalg.norm(np.diff(P, axis=0), axis=1)[np.linalg.norm(np.diff(P, axis=0), axis=1) < 50].sum() / 1000) if len(P) > 1 else 0.0
            ids = set()
            for n in dn:
                Ec, Nc = utils.gps2utm(*poses[n][:2])
                ids.update((round(x[0] + Ec, 1), round(x[1] + Nc, 1)) for x in res[n]["anchors"])
            per[d] = {"n": len(dn), "car_on_road": on, "nonempty_per_channel": ne, "trajectory_km": km,
                      "anchors_per_km": len(ids) / km if km > 0 else None}
        frac = float(np.mean([res[n]["on_road"] for n in ns]))
        C[f"car_on_road_{sp}"] = frac; C[f"per_drive_{sp}"] = per
        bad = [d for d, v in per.items() if v["car_on_road"] < 0.90]
        known = {x.strip() for x in a.known_offroad_drives.split(",") if x.strip()}
        C[f"drives_below_90pct_{sp}"] = bad; C[f"drives_below_90pct_known_{sp}"] = [d for d in bad if d in known]
        ok &= frac >= 0.95 and not [d for d in bad if d not in known]
        # overlays + grey-level proxy
        rng = np.random.default_rng(0); greys = {"road": [], "building": []}
        for k, n in enumerate(rng.choice(ns, size=min(200, len(ns)), replace=False)):
            sat = np.asarray(Image.open(os.path.join(a.root, "satmap", n)).convert("RGB")).astype(np.float32)
            pk = np.asarray(Image.open(os.path.join(a.osm_root, n)), np.uint8)
            road, bld, crs = (pk & 1) > 0, (pk >> 2 & 1) > 0, (pk >> 5 & 1) > 0
            g = sat.mean(2)
            if road.any():
                greys["road"].append(float(g[road].mean()))
            if bld.any():
                greys["building"].append(float(g[bld].mean()))
            if k < 16:
                ov = sat.copy()
                ov[road] = 0.5 * ov[road] + 0.5 * np.array([0, 90, 255]); ov[bld] = 0.5 * ov[bld] + 0.5 * np.array([255, 40, 40])
                ov[crs] = np.array([255, 230, 0])
                cam = res[n]["cam"]; cx, cy = int(ov.shape[1] / 2 + cam[0] / mpp), int(ov.shape[0] / 2 - cam[1] / mpp)
                ov[max(0, cy - 4):cy + 5, max(0, cx - 4):cx + 5] = np.array([0, 255, 0])
                Image.fromarray(np.concatenate((sat, ov), 1).astype(np.uint8)).save(os.path.join(a.report_dir, "examples", f"overlay_{sp}_{k:02d}.png"))
        C[f"grey_level_{sp}"] = {k: (float(np.mean(v)) if v else None) for k, v in greys.items()}
        log(f"{sp}: car-on-road {frac:.4f}; drives < 90 %: {bad}; grey road/building {C[f'grey_level_{sp}']}")
    C["passed"] = bool(ok)
    json.dump(C, open(os.path.join(a.report_dir, "checks_osm.json"), "w"), indent=2, default=str)
    log("checks passed" if ok else "CHECK FAILED -> see checks_osm.json")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
