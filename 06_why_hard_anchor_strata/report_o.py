#!/usr/bin/env python3
"""REPORT_O1.md: O1/O2/O3 vs the D1 control A0 (copied), with OSM checks, modality ablation and information-floor tables."""
from __future__ import annotations

import argparse, csv, glob, json, os

import numpy as np

from report_d import ROLE, SPLITS, boot, compare, criteria, load


def ablation_vs_a0(d, arm, sp, cond):
    p = os.path.join(d, arm, "eval", "selected", sp, "modality_ablation.csv"); S0 = load(d, "A0", "selected", sp)
    if not os.path.exists(p) or S0 is None:
        return None
    rows = list(csv.DictReader(open(p))); m = min(len(rows), len(S0["_names"]))
    assert [r["name"] for r in rows[:m]] == S0["_names"][:m]
    lon = np.array([float(r[f"{cond}_lon"]) for r in rows[:m]])
    return boot(lon, S0["_err"]["lon_err"][:m], S0["_drives"][:m], "mae")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--o1", required=True); ap.add_argument("--osm-checks", required=True); a = ap.parse_args(); d = a.o1
    arms = [x for x in ("A0", "O1", "O2", "O3") if os.path.exists(os.path.join(d, x, "selection.json"))]
    C = json.load(open(a.osm_checks))
    L = ["# O1 — OpenStreetMap raster channels in GeoFlow's aerial branch (KITTI)\n",
         "**OSM is external map data**, not used by GeoFlow or by the baselines in the paper tables. Methods in the literature that "
         "also use OSM: OrienterNet (Sarlin et al., CVPR 2023), OSMLoc, Hu et al. 2025, Ho Ngo / Xia / Alahi 2026 (CCVPE + OSM). "
         "Inference stays single-frame (one ground image + one aerial crop with OSM channels). Control A0 = D1 arm (copied, not "
         "retrained); all arms share A0's recipe, start checkpoint, split and evaluation code. **Test2 = cross-area development set.** "
         "Note: OSM is a recent snapshot while KITTI was recorded in 2011 (map/scene mismatch possible).\n",
         f"OSM source: `{json.dumps(C['osm_source'])}`; frame bounding box (lat/lon): {C['frame_bbox_latlon']}; features: `{json.dumps(C['osm_feature_info'])}`.\n"]
    for f in ("run_meta.json",):
        p = os.path.join(d, f)
        if os.path.exists(p):
            L.append(f"Run meta: `{json.dumps(json.load(open(p)))}`\n")
    L.append("\n## OSM checks\n")
    L.append(f"- Shared-ops marker test: max {C['shared_ops_marker_max_px']:.3f} px (limit 0.5).")
    for sp in ("train", "test1", "test2"):
        L.append(f"- Car-on-road ({sp}): {100 * C[f'car_on_road_{sp}']:.2f} % (limit 95 %); drives < 90 %: {C[f'drives_below_90pct_{sp}']}; "
                 f"mean satellite grey inside road / building pixels: {C[f'grey_level_{sp}']}.")
    L.append("\nPer-drive coverage (fraction of non-empty pixels per channel: road, footway, building, parking, vegetation/water, crossing, "
             "traffic control, vertical; anchors per km of trajectory):\n")
    L.append("| split | drive | n | car-on-road % | channel fractions | anchors / km |"); L.append("|---|---|---|---|---|---|")
    for sp in ("test2", "test1", "train"):
        for dr, v in C[f"per_drive_{sp}"].items():
            L.append(f"| {sp} | {dr} | {v['n']} | {100 * v['car_on_road']:.1f} | {' / '.join(f'{x:.3f}' for x in v['nonempty_per_channel'])} | "
                     f"{'—' if v['anchors_per_km'] is None else round(v['anchors_per_km'], 1)} |")
    ex = sorted(glob.glob(os.path.join(os.path.dirname(a.osm_checks), "examples", "overlay_*.png")))
    L.append(f"\nAlignment overlays (left RGB, right road blue / building red / crossing yellow / camera green): {len(ex)} files in examples/.")
    L.append("\n## Training cost and selection\n")
    L.append("| arm | aerial | dropout | epochs | sec/epoch | peak mem GB | new params | selected epoch (source_val 2D) | realised dropout (last epoch) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        c = json.load(open(os.path.join(d, arm, "config.json"))); tl = [json.loads(l) for l in open(os.path.join(d, arm, "train_log.jsonl"))]
        s = json.load(open(os.path.join(d, arm, "selection.json")))["selected"]
        L.append(f"| {arm} | {c.get('aerial', 'rgb')} | {c.get('modality_dropout', False)} | {len(tl)} | {np.mean([r['sec'] for r in tl]):.0f} | "
                 f"{max(r['peak_mem_gb'] for r in tl):.1f} | {c.get('new_params', 0):,} | {s['epoch']} ({s['source_val_mean2d']:.3f}) | {tl[-1].get('dropout_fractions') or '—'} |")
    for arm in arms:
        sl = [json.loads(l) for l in open(os.path.join(d, arm, "selection_log.jsonl"))]
        L.append(f"\n{arm} selection log: " + ", ".join(f"ep{s['epoch']}: 2D {s['source_val_mean2d']:.3f} / lon {s['source_val_lon_mae']:.3f}" for s in sl))
    fm = lambda b: f"{b['pooled']:+.3f} [{b['drive_ci'][0]:+.3f}, {b['drive_ci'][1]:+.3f}] / [{b['sample_ci'][0]:+.3f}, {b['sample_ci'][1]:+.3f}]"
    for sp in SPLITS:
        L.append(f"\n## {sp} — {ROLE[sp]}\n")
        L.append("| arm | ckpt | 2D mean | median | P90 | R@1 | R@3 | R@5 | lat MAE | lat R@1 | lat R@5 | lon MAE | lon R@1 | lon R@3 | lon R@5 | DE 2D | DE lon MAE |")
        L.append("|---" * 17 + "|")
        for arm in arms:
            for tag in ("selected", "last"):
                S = load(d, arm, tag, sp)
                if S is None:
                    continue
                o, de = S["main"]["overall"], S["main"]["drive_equal"]
                L.append(f"| {arm} | {tag} ep{S['epoch']} | {o['mean']:.3f} | {o['median']:.3f} | {o['p90']:.2f} | {o['r1']:.1f} | {o['r3']:.1f} | {o['r5']:.1f} | "
                         f"{o['lat_mae']:.3f} | {o['lat_r1']:.1f} | {o['lat_r5']:.1f} | {o['lon_mae']:.3f} | {o['lon_r1']:.1f} | {o['lon_r3']:.1f} | {o['lon_r5']:.1f} | "
                         f"{de['mean']:.3f} | {de['lon_mae']:.3f} |")
        L.append("\n| comparison (selected) | Δ lon MAE [drive CI] / sample CI | Δ lon R@5 | Δ lat MAE | Δ 2D mean | Δ lon MAE drive-equal [CI] | top-1 / top-2 share |")
        L.append("|---|---|---|---|---|---|---|")
        for x1, x0 in (("O1", "A0"), ("O2", "A0"), ("O3", "A0"), ("O3", "O1")):
            if x1 in arms and x0 in arms:
                c = compare(d, x1, x0, sp)
                if c:
                    b = c["lon_mae"]; tr = f" (first {c['truncated_to']})" if c.get("truncated_to") else ""
                    L.append(f"| {x1} − {x0}{tr} | {fm(b)} | {fm(c['lon_r5'])} | {fm(c['lat_mae'])} | {fm(c['mean2d'])} | "
                             f"{b['drive_equal']:+.3f} [{b['drive_equal_ci'][0]:+.3f}, {b['drive_equal_ci'][1]:+.3f}] | {b['top1_share']:.2f} ({b['top1_drive']}) / {b['top2_share']:.2f} |")
        if sp != "source_val":
            for arm in ("O1", "O3"):
                b = ablation_vs_a0(d, arm, sp, "osm_zero")
                if b:
                    L.append(f"| {arm} with OSM zeroed at test time − A0 (Δ lon MAE) | {fm(b)} | | | | | |")
        if sp == "test2":
            S0 = load(d, "A0", "selected", sp)
            L.append("\nPer-drive lon MAE (selected):\n"); L.append("| drive | n | " + " | ".join(arms) + " |"); L.append("|---|---|" + "---|" * len(arms))
            for dr in sorted(S0["main"]["per_drive"]):
                L.append(f"| {dr} | {S0['main']['per_drive'][dr]['n']} | " + " | ".join(
                    (f"{load(d, x, 'selected', sp)['main']['per_drive'][dr]['lon_mae']:.2f}" if dr in load(d, x, 'selected', sp)['main']['per_drive'] else "—") for x in arms) + " |")
    L.append("\n## Pre-registered criteria (vs A0, selected checkpoints)\n")
    for x in ("O1", "O2", "O3"):
        if x in arms:
            c = criteria(d, x, "A0")
            if c:
                L.append(f"- **{x} vs A0**: supported = **{c['supported']}**; " + ", ".join(f"{k}={v}" for k, v in c.items() if k != "supported"))
    L.append("\n## Diagnostic 2 — modality ablation at test time (selected; kept fraction of the lon improvement over the centre guess)\n")
    L.append("| arm | split | full lon / 2D / lat | OSM zeroed | RGB zeroed | centre guess lon |"); L.append("|---|---|---|---|---|---|")
    for arm in ("O1", "O3"):
        for sp in ("test2", "test1"):
            S = load(d, arm, "selected", sp)
            if S and "modality_ablation" in S:
                m = S["modality_ablation"]; f = lambda x: f"{x['lon']:.2f} / {x['mean']:.2f} / {x['lat']:.2f} (kept {x['kept_lon_improvement']:.2f})"
                L.append(f"| {arm} | {sp} | {f(m['full'])} | {f(m['osm_zero'])} | {f(m['rgb_zero'])} | {m['centre_guess']['lon']:.2f} |")
    L.append("\n## Diagnostic 3 — ground shuffle (selected; A0 reference test2 +4.26 / +4.18 / +0.84)\n")
    L.append("| arm | split | Δ 2D | Δ lon | Δ lat |"); L.append("|---|---|---|---|---|")
    for arm in arms:
        for sp in ("test2", "test1"):
            S = load(d, arm, "selected", sp)
            if S and "ground_shuffle" in S:
                g = S["ground_shuffle"]; L.append(f"| {arm} | {sp} | {g['delta_mean']:+.3f} | {g['delta_lon']:+.3f} | {g['delta_lat']:+.3f} |")
    L.append("\n## Diagnostic 4 — same-tile pairs (A0 reference 0.15 / 68 %)\n")
    L.append("| arm | pairs | n | disp MAE model | static | recovery | direction acc % |"); L.append("|---|---|---|---|---|---|---|")
    for arm in arms:
        p = os.path.join(d, arm, "eval", "selected", "pair_diag.json")
        if os.path.exists(p):
            for k, v in json.load(open(p)).items():
                L.append(f"| {arm} | {k} | {v['n']} | {v['disp_mae_model']:.3f} | {v['disp_mae_static']:.3f} | {v['recovery']:.3f} | {v['direction_acc']:.1f} |")
    p = os.path.join(d, "anchor_floor.json")
    if os.path.exists(p):
        R = json.load(open(p))
        L.append("\n## Diagnostic 5 — information floor (lon MAE / lon R@1 / lon R@5 by distance to the nearest OSM anchor / intersection)\n")
        for sp, S in R.items():
            L.append(f"\n**{sp}** (n {S['n']}; anchor within 50 m: {100 * S['frac_anchor_within_50m']:.1f} %; anchor visible ahead: {100 * S['frac_visible']:.1f} %)\n")
            for key, lab in (("by_anchor", "anchor"), ("by_intersection", "intersection")):
                arms_s = list(S["arms"])
                bins = [b["bin"] for b in S["arms"][arms_s[0]][key]] if arms_s else []
                L.append(f"| {lab} distance | n | " + " | ".join(arms_s) + " |"); L.append("|---|---|" + "---|" * len(arms_s))
                for bi, bn in enumerate(bins):
                    cells = []
                    for x in arms_s:
                        b = S["arms"][x][key][bi]
                        cells.append("—" if b["lon_mae"] is None else f"{b['lon_mae']:.2f} / {b['lon_r1']:.1f} / {b['lon_r5']:.1f}")
                    L.append(f"| {bn} | {S['arms'][arms_s[0]][key][bi]['n']} | " + " | ".join(cells) + " |")
                L.append("")
            L.append("| anchor visible in ground view | " + " | ".join(f"{x}: {S['arms'][x]['visible']['lon_mae']} (n {S['arms'][x]['visible']['n']}) vs not {S['arms'][x]['not_visible']['lon_mae']}" for x in S["arms"]) + " |")
    ex = sorted(glob.glob(os.path.join(d, "examples_qualitative", "*.png")))
    L.append(f"\n## Qualitative\n\n{len(ex)} overlays in examples_qualitative/ (8 where O1 improves lon by > 5 m vs A0, 8 where it worsens; picked at random among those).")
    L.append("\n## Checks\n")
    for arm in arms:
        p = os.path.join(d, arm, "checks_train_o.json")
        if os.path.exists(p):
            L.append(f"- {arm}: `{json.dumps(json.load(open(p)))}`")
    print("\n".join(L))


if __name__ == "__main__":
    main()
