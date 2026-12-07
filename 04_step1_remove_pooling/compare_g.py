#!/usr/bin/env python3
"""Report for the G0/G1/G2 round.  Usage:
  python compare_g.py --root ROUND_DIR select            -> prints G1 or G2 (stage-1 rule), writes selection.json
  python compare_g.py --root ROUND_DIR report > REPORT_G.md
Eval dirs: ROUND_DIR/eval/<tag>_<test1|test2>/ with tags init, s1_G0, s1_G1, s1_G2, s2_G0, s2_<chosen>.
"""
from __future__ import annotations

import argparse, csv, json, os

import numpy as np

TAGS = ["init", "s1_G0", "s1_G1", "s1_G2", "s2_G0", "s2_G1", "s2_G2"]
LABEL = {"init": "start (epoch-50 ckpt, = G0/G1/G2 at init)", "s1_G0": "G0 stage 1", "s1_G1": "G1 stage 1",
         "s1_G2": "G2 stage 1", "s2_G0": "G0 stage 2", "s2_G1": "G1 stage 2", "s2_G2": "G2 stage 2"}


def load(root, tag, ts):
    d = os.path.join(root, "eval", f"{tag}_{ts}")
    if not os.path.exists(os.path.join(d, "summary.json")):
        return None
    s = json.load(open(os.path.join(d, "summary.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "per_sample.csv"))))
    s["names"] = [r["name"] for r in rows]; s["drives"] = [r["drive"] for r in rows]
    s["err"] = np.array([float(r["err_m"]) for r in rows])
    return s


def boot(diff, drives, n=2000, seed=0):
    rng = np.random.default_rng(seed); diff = np.asarray(diff); drives = np.asarray(drives)
    s = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
    ug = sorted(set(drives)); sums = np.array([diff[drives == g].sum() for g in ug]); cnt = np.array([(drives == g).sum() for g in ug])
    b = rng.integers(0, len(ug), (n, len(ug))); sd = sums[b].sum(1) / cnt[b].sum(1)
    per = {g: float(diff[drives == g].mean()) for g in ug}
    deq = np.array([per[g] for g in ug]); bd = deq[rng.integers(0, len(ug), (n, len(ug)))].mean(1)
    return {"mean": float(diff.mean()), "ci_s": np.percentile(s, [2.5, 97.5]), "ci_d": np.percentile(sd, [2.5, 97.5]),
            "deq": float(deq.mean()), "ci_deq": np.percentile(bd, [2.5, 97.5]),
            "better": int(sum(v < 0 for v in per.values())), "nd": len(ug), "per": per}


def select(root):
    g1, g2 = load(root, "s1_G1", "test2"), load(root, "s1_G2", "test2")
    a, b = g1["drive_equal_mean"], g2["drive_equal_mean"]
    rel = (b - a) / a
    chosen = "G1" if (abs(rel) < 0.01 or a <= b) else "G2"
    out = {"rule": "stage-1 test2 (development) drive-equal mean 2D error; <1% difference -> G1",
           "G1": a, "G2": b, "rel_diff_G2_vs_G1": rel, "chosen": chosen}
    json.dump(out, open(os.path.join(root, "selection.json"), "w"), indent=2)
    print(chosen)


def report(root):
    L = ["# Readout / candidate-matching round (G0 / G1 / G2) — KITTI\n"]
    sel = json.load(open(os.path.join(root, "selection.json"))) if os.path.exists(os.path.join(root, "selection.json")) else None
    if sel:
        L.append(f"Stage-1 selection (test2 drive-equal mean): G1 {sel['G1']:.3f} m, G2 {sel['G2']:.3f} m "
                 f"(G2 vs G1 {100 * sel['rel_diff_G2_vs_G1']:+.2f}%) -> **{sel['chosen']}** goes to stage 2.\n")
    L.append("IRS alpha 0.5, N 10, R 5, inference seed 0; identical test pairs/perturbations/starts for every row. "
             "**Test2 (cross-area) was used for the stage-1 selection: it is a development set here, not an untouched "
             "final test.** Test1 = same-area. Checkpoints = last epoch of each stage (no epoch picking).\n")
    for ts in ("test2", "test1"):
        L.append(f"\n## {ts} ({'cross-area, DEVELOPMENT' if ts == 'test2' else 'same-area'})\n")
        L.append("| config | mean | median | P90 | lat mean | lat R@1m | lon mean | lon R@1m | drive-equal mean | "
                 "Δ vs same-stage G0 (mean, 95% CI samples / drives) | Δ drive-equal (95% CI) | drives better |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for tag in TAGS:
            s = load(root, tag, ts)
            if s is None:
                continue
            o = s["overall"]; delta = deq = "—"; better = "—"
            ref_tag = {"s1_G1": "s1_G0", "s1_G2": "s1_G0", "s2_G1": "s2_G0", "s2_G2": "s2_G0", "s1_G0": "init", "s2_G0": "s1_G0"}.get(tag)
            r = load(root, ref_tag, ts) if ref_tag else None
            if r is not None:
                assert r["names"] == s["names"]
                b = boot(s["err"] - r["err"], s["drives"])
                note = f" (vs {LABEL[ref_tag]})" if tag.endswith("G0") else ""
                delta = f"{b['mean']:+.3f} [{b['ci_s'][0]:+.3f}, {b['ci_s'][1]:+.3f}] / [{b['ci_d'][0]:+.3f}, {b['ci_d'][1]:+.3f}]{note}"
                deq = f"{b['deq']:+.3f} [{b['ci_deq'][0]:+.3f}, {b['ci_deq'][1]:+.3f}]"
                better = f"{b['better']}/{b['nd']}"
            L.append(f"| {LABEL[tag]} | {o['mean']:.3f} | {o['median']:.3f} | {o['p90']:.3f} | {o['lat_mean']:.3f} | "
                     f"{o['lat_r1']:.1f} | {o['lon_mean']:.3f} | {o['lon_r1']:.1f} | {s['drive_equal_mean']:.3f} | {delta} | {deq} | {better} |")
        L.append("\nΔ < 0 = better than the reference. G0 rows are compared with the previous stage (continued-training effect).")
        g1, g2 = load(root, "s1_G1", ts), load(root, "s1_G2", ts)
        if g1 is not None and g2 is not None:
            b = boot(g2["err"] - g1["err"], g2["drives"])
            L.append(f"\nExtra effect of the matching loss (G2 - G1, stage 1): {b['mean']:+.3f} m "
                     f"[{b['ci_s'][0]:+.3f}, {b['ci_s'][1]:+.3f}] samples / [{b['ci_d'][0]:+.3f}, {b['ci_d'][1]:+.3f}] drives; "
                     f"drive-equal {b['deq']:+.3f} [{b['ci_deq'][0]:+.3f}, {b['ci_deq'][1]:+.3f}]; G2 better on {b['better']}/{b['nd']} drives.")
        # per drive
        tags = [t for t in TAGS if t != "init" and load(root, t, ts) is not None]
        S = {t: load(root, t, ts) for t in tags}
        if not S:
            continue
        drives = sorted(next(iter(S.values()))["per_drive"])
        L.append(f"\n### {ts}: per-drive mean error (m)\n")
        L.append("| drive | n | " + " | ".join(LABEL[t] for t in tags) + " |")
        L.append("|---|---|" + "---|" * len(tags))
        for d in drives:
            L.append(f"| {d} | {S[tags[0]]['per_drive'][d]['n']} | " + " | ".join(f"{S[t]['per_drive'][d]['mean']:.2f}" for t in tags) + " |")
        # concentration
        L.append(f"\n### {ts}: is the change concentrated in a few drives? (variant - same-stage G0)\n")
        L.append("| comparison | total Δ (sum over samples, m) | share from top-1 / top-2 drives (by |Δ| contribution) | per-drive Δ mean |")
        L.append("|---|---|---|---|")
        for t in tags:
            if t.endswith("G0"):
                continue
            r = S.get(t[:3] + "G0")
            if r is None:
                continue
            diff = S[t]["err"] - r["err"]; dr = np.array(S[t]["drives"])
            contrib = {d: float(diff[dr == d].sum()) for d in drives}
            tot = float(diff.sum()); order = sorted(contrib, key=lambda d: -abs(contrib[d]))
            share = lambda k: sum(contrib[d] for d in order[:k]) / tot if abs(tot) > 1e-9 else float("nan")
            L.append(f"| {LABEL[t]} vs {LABEL[t[:3] + 'G0']} | {tot:+.1f} | {100 * share(1):.0f}% ({order[0]}) / {100 * share(2):.0f}% | "
                     + ", ".join(f"{d[-9:-5]}:{diff[dr == d].mean():+.2f}" for d in drives) + " |")
    # training cost
    L.append("\n## Training cost\n")
    L.append("| run | epochs | sec/epoch | peak mem (GB) | trainable params | new params | unfrozen backbone modules |")
    L.append("|---|---|---|---|---|---|---|")
    for st in (1, 2):
        for v in ("G0", "G1", "G2"):
            d = os.path.join(root, f"{v}_stage{st}")
            if not os.path.exists(os.path.join(d, "config.json")):
                continue
            c = json.load(open(os.path.join(d, "config.json")))
            recs = [json.loads(x) for x in open(os.path.join(d, "train_log.jsonl"))]
            L.append(f"| {v} stage {st} | {len(recs)} | {np.mean([r['sec'] for r in recs]):.0f} | "
                     f"{max(r['peak_mem_gb'] for r in recs):.1f} | {c['trainable_params']:,} | {c['checks']['new_params']:,} | "
                     f"{', '.join(c['unfrozen_modules']) or '—'} |")
    ck = os.path.join(root, "G1_stage1", "config.json")
    if os.path.exists(ck):
        c = json.load(open(ck))["checks"]
        L.append(f"\nChecks (G1 stage 1): prediction max |G1 - official| at zero init {c.get('pred_maxdiff_vs_official')}, "
                 f"token unflatten diff {c.get('token_unflatten_maxdiff')}, ground grid {c.get('ground_grid')}, "
                 f"aerial RF {json.dumps(c.get('aerial_rf'))}; start checkpoint {c['init']} (epoch {c.get('init_epoch')}).")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("mode", choices=["select", "report"])
    a = ap.parse_args()
    select(a.root) if a.mode == "select" else report(a.root)
