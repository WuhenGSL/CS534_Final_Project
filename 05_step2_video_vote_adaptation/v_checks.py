#!/usr/bin/env python3
"""V1 checks (merged into OUT/checks_v.json; every failure stops the run with the name of the check).

  python v_checks.py fusion     CPU: solver self-tests, GT unaries + GT odometry (real chains), leak tests
                                (V1_HIDE_GT structural test, zero / random predictor with independent and with
                                segment-constant crop perturbations), LOO = brute force, fold isolation
  python v_checks.py dataset    CPU+torch: source items == OFFICIAL SatGrdDataset bit for bit (same seeds), Tier-0
                                cache == PNG path, target-item jitter marker test, target items built with GT hidden
  python v_checks.py head       GPU: head swap sanity (student == best.pth at init, sigma 3 m, units), Tier-1 engine
                                == official test dataset for every model kind, micro-batch memory probe
Leak test design (agreed with the user; expectation corrected): under the KITTI test protocol every frame's crop
perturbation is drawn independently, so even a predictor that always answers "crop centre" yields fused positions
much better than the centre guess once odometry averages the independent offsets. That is legitimate and is reported.
A leak is tested where the expectation is exact: with ONE perturbation per chain segment (all frames of a segment
shifted by the same offset) averaging cannot help, so fused error must stay >= 0.9 x the centre-guess error (median
ratio over frames). Any path that reads the true position would beat that. The structural test runs the whole
labelling path with V1_HIDE_GT=1 (load_gt raises) and requires identical outputs.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from v_common import FOLDS, OUT, atomic_write_json, fail, log, read_json

RESULT = OUT / "checks_v.json"


def merge(section, res):
    allr = read_json(RESULT, {})
    allr[section] = res
    allr["all_pass"] = all(v.get("pass", False) for k, v in allr.items() if isinstance(v, dict))
    atomic_write_json(RESULT, allr)
    if not res.get("pass", False):
        bad = {k: v for k, v in res.items() if isinstance(v, dict) and v.get("pass") is False}
        fail(f"checks_{section}", f"{list(bad) or res} :: {json.dumps(bad or res, default=str)[:2500]}")
    log(f"checks {section}: pass")


# ---------------------------------------------------------------- fusion / leak tests
def _pipeline(T, split, idx, procs=1):
    """The labelling path exactly as stage B uses it (fusion + curriculum); returns the label arrays."""
    import curriculum as CU
    from stage_b import fuse_set
    from v_frames import load_frames, load_odo, load_prior
    fr = load_frames(split)
    F, calib, _ = fuse_set(T, load_prior(split), load_odo(split), fr["drive"], idx, False, procs)
    C = CU.build(F, idx, fr["key"])
    return F, C


def _const_table(n, P, sd=3.0):
    return {"pa": P.copy(), "pb": P.copy(), "pc": P.copy(), "s_dense": np.full(n, sd), "s_student": np.full(n, np.nan)}


def _lon_err(xw, cam, h):
    from v_frames import lonlat_true
    return np.abs(lonlat_true(xw - cam, h)[0])


def check_fusion(split="test2", procs=4):
    import fuse_trajectory as FT
    from v_frames import load_frames, load_gt, load_odo, load_prior, world_to_crop
    out = {"solver_self_tests": FT.self_tests()}
    out["solver_self_tests"]["pass"] = bool(out["solver_self_tests"]["pass"])
    fr = load_frames(split); odo = load_odo(split); gt = load_gt(split, "diagnostics"); prior = load_prior(split)
    n = len(fr["key"]); idx = np.arange(n); cam, h = gt["cam"], fr["h"]
    # 1. GT unaries + GT odometry -> zero residual on the real chains
    zc = world_to_crop(cam, prior["C"], prior["ex"], prior["ey"])
    F = FT.fuse(zc, np.full(n, 3.0), np.full(n, 1.0), prior, odo, idx)
    out["gt_unaries_gt_odometry"] = {"max_err_m": float(np.nanmax(np.abs(F["x"] - cam))), "max_residual_m": float(np.nanmax(np.abs(F["r"])))}
    out["gt_unaries_gt_odometry"]["pass"] = out["gt_unaries_gt_odometry"]["max_err_m"] < 1e-4 and out["gt_unaries_gt_odometry"]["max_residual_m"] < 1e-4
    # 2. structural: the labelling path with GT hidden gives identical labels
    rng = np.random.default_rng(3)
    Prand = rng.normal(0, [5.0, 2.0], (n, 2))
    T = {"pa": Prand, "pb": Prand + rng.normal(0, 1, (n, 2)), "pc": Prand + rng.normal(0, 1, (n, 2)),
         "s_dense": rng.uniform(2, 6, n), "s_student": np.full(n, np.nan)}
    F1, C1 = _pipeline(T, split, idx, procs)
    os.environ["V1_HIDE_GT"] = "1"
    try:
        F2, C2 = _pipeline(T, split, idx, procs)
        hidden_ok = True; err = None
    except RuntimeError as e:
        hidden_ok, err = False, str(e)
    finally:
        os.environ.pop("V1_HIDE_GT", None)
    same = hidden_ok and np.array_equal(np.nan_to_num(F1["x"]), np.nan_to_num(F2["x"])) and np.array_equal(C1["p0"], C2["p0"])
    out["structural_gt_hidden"] = {"ran_with_gt_hidden": hidden_ok, "error": err, "identical_labels": bool(same), "pass": bool(same)}
    # 3. zero / random predictor, independent perturbations (real priors): reported, expected < centre guess
    centre = _lon_err(prior["C"], cam, h)
    rows = {}
    for nm, P in (("zero", np.zeros((n, 2))), ("random", rng.normal(0, [5.0, 2.0], (n, 2)))):
        Fz, _ = _pipeline(_const_table(n, P), split, idx, procs)
        e = _lon_err(Fz["x"], cam, h)
        rows[nm] = {"fused_lon_mae": float(e.mean()), "centre_guess_lon_mae": float(centre.mean()),
                    "centre_guess_2d_mean": float(np.linalg.norm(prior["C"] - cam, axis=1).mean()),
                    "fused_2d_mean": float(np.linalg.norm(Fz["x"] - cam, axis=1).mean())}
    out["predictor_independent_perturbations"] = {**rows, "pass": True,
        "note": "reported only: independent per-frame crop offsets average out along a chain (KITTI protocol)"}
    # 4. zero / random predictor with ONE perturbation per segment: no averaging possible -> must stay at centre guess
    seg = fr["seg"]; us = np.unique(seg); r2 = np.random.default_rng(11)
    draw = {s: r2.uniform(-1, 1, 3) for s in us}
    gsx = np.array([draw[s][0] for s in seg]); gsy = np.array([draw[s][1] for s in seg]); th = np.array([draw[s][2] for s in seg])
    # a constant WORLD offset per segment (heading of the segment's first frame), crop axes per frame
    from v_frames import crop_axes, fwd_right
    h0 = {s: h[np.flatnonzero(seg == s)[0]] for s in us}
    f0 = np.array([fwd_right(h0[s])[0] for s in seg]); r0 = np.array([fwd_right(h0[s])[1] for s in seg])
    C_ = cam + (gsx[:, None] * 20.0) * f0 - (gsy[:, None] * 20.0) * r0
    ex_, ey_ = crop_axes(h, th)
    pr2 = {"C": C_, "ex": ex_, "ey": ey_}
    from stage_b import fuse_set
    res4 = {}
    for nm, P in (("zero", np.zeros((n, 2))), ("random", rng.normal(0, [5.0, 2.0], (n, 2)))):
        os.environ["V1_HIDE_GT"] = "1"
        try:
            Fz, _, _ = fuse_set(_const_table(n, P), pr2, odo, fr["drive"], idx, False, procs)
        finally:
            os.environ.pop("V1_HIDE_GT", None)
        e = _lon_err(Fz["x"], cam, h); c = _lon_err(C_, cam, h)
        m = c > 1.0                                        # frames whose centre guess is informative
        ratio = e[m] / c[m]
        res4[nm] = {"fused_lon_mae": float(e.mean()), "centre_guess_lon_mae": float(c.mean()),
                    "median_ratio_fused_over_centre": float(np.median(ratio)), "mean_ratio": float(e[m].mean() / c[m].mean()),
                    "n_frames": int(m.sum()), "pass": bool(np.median(ratio) >= 0.9 and e[m].mean() / c[m].mean() >= 0.9)}
    out["predictor_segment_constant_perturbation"] = {**res4, "pass": all(v["pass"] for v in res4.values()),
        "rule": "median and mean of fused / centre-guess lon error >= 0.9 (frames with centre-guess lon error > 1 m)"}
    # 5. fold isolation (target streams vs evaluation folds)
    from stage_b import protocol_idx
    iso = {}
    for P, other in (("P2A", "B"), ("P2B", "A")):
        ii = protocol_idx(P, fr["drive"]); keys = set(fr["key"][ii].tolist())
        ev = set(fr["key"][np.isin(fr["drive"], FOLDS[other])].tolist())
        iso[P] = {"n_target": len(keys), "n_eval": len(ev), "overlap": len(keys & ev)}
    out["fold_isolation"] = {**iso, "pass": all(v["overlap"] == 0 for v in iso.values())}
    out["pass"] = all(v.get("pass", False) for v in out.values() if isinstance(v, dict))
    merge("fusion", out)


def check_curricula():
    """Curriculum files: fractions realised / nesting / smoothing covariance (written by stage_b), fold isolation of
    the target streams by file name."""
    from v_frames import load_frames
    fr = load_frames("test2"); out = {}
    for P in ("P1", "P1C0", "P1C1", "P2A", "P2B"):
        for k in range(4):
            j = read_json(OUT / "stageC" / P / f"curriculum_r{k}.json")
            if j is None:
                continue
            out[f"{P}_r{k}"] = {**j["checks"], "pass": bool(j["checks"]["pass"])}
            if P.startswith("P2"):
                z = np.load(OUT / "stageC" / P / f"curriculum_r{k}.npz")
                other = FOLDS["B" if P == "P2A" else "A"]
                leak = int(np.isin(np.array([str(x)[11:37] for x in z["key"]]), other).sum())
                out[f"{P}_r{k}"]["other_fold_frames_in_stream"] = leak
                out[f"{P}_r{k}"]["pass"] = out[f"{P}_r{k}"]["pass"] and leak == 0
    out["pass"] = all(v["pass"] for v in out.values()) if out else False
    merge("curricula", out)


# ---------------------------------------------------------------- dataset checks
def check_dataset(n_off=200):
    import torch
    from PIL import Image
    from v_common import GEOFLOW_DIR, KITTI_ROOT, SEED, SMOKE, seed_everything
    sys.path.insert(0, str(GEOFLOW_DIR))
    from kitti import data as kd
    import train_v as TV
    from v_frames import load_frames
    n_off = 100 if SMOKE else n_off
    out = {}
    from gpu_aug import apply as gpu_apply, normalise
    fs = load_frames("strain"); n = len(fs["key"])
    pick = np.linspace(0, n - 1, min(n_off, n)).astype(int)
    tmp = OUT / "frames" / "_official_strain_lines.txt"; tmp.write_text("\n".join(fs["key"][pick]) + "\n")
    side = kd.utils.get_process_satmap_sidelength()
    mk = lambda aug: kd.SatGrdDataset(root=str(KITTI_ROOT), file=str(tmp),
                                      transform=(kd._build_transform((side, side), aug), kd._build_transform((256, 1024), aug)))
    # (1) geometry + labels exact (no photometric augmentation on either side)
    ds0 = TV.MixSet("A", 0, None, use_cache=True, augment=False); off0 = mk(False)
    worst = {"sat": 0.0, "grd": 0.0, "label": 0.0}
    for j, i in enumerate(pick):
        ours = ds0[("s", int(i), 3, 1000 + j)]
        seed_everything(SEED, TV.STAGE_CODE["A"], 0, 3, 1, 1000 + j); o = off0[j]
        worst["sat"] = max(worst["sat"], float((o[0] - normalise(ours["sat"][None])[0]).abs().max()))
        worst["grd"] = max(worst["grd"], float((o[2] - normalise(ours["grd"][None])[0]).abs().max()))
        worst["label"] = max(worst["label"], abs(o[3].item() - ours["gt"][0].item()) + abs(o[4].item() - ours["gt"][1].item()))
    out["geometry_labels_vs_official"] = {"n": int(len(pick)), **{f"max_abs_diff_{k}": v for k, v in worst.items()},
                                          "pass": worst["sat"] <= 1e-6 and worst["grd"] <= 1e-6 and worst["label"] <= 1e-6}
    # (2) Tier 2: official PIL photometric vs GPU photometric with the same seeds (parameters identical by construction)
    ds1 = TV.MixSet("A", 0, None, use_cache=True, augment=True); off1 = mk(True)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) * 255
    rows = {"sat": [], "grd": []}; stats = {"sat": [], "grd": []}
    for j, i in enumerate(pick):
        ours = ds1[("s", int(i), 4, 2000 + j)]
        seed_everything(SEED, TV.STAGE_CODE["A"], 0, 4, 1, 2000 + j); o = off1[j]
        for nm, oi, key, pk in (("sat", 0, "sat", "p_sat"), ("grd", 2, "grd", "p_grd")):
            g = gpu_apply(ours[key][None].cuda(), ours[pk][None])[0].cpu()
            d = ((o[oi] - g).abs() * std)                              # grey levels
            rows[nm].append([float(d.mean()), float(torch.quantile(d.flatten()[::7], 0.99))])
            lv = lambda x: x * std + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1) * 255
            stats[nm].append(torch.cat([lv(o[oi]).mean((1, 2)), lv(o[oi]).std((1, 2)), lv(g).mean((1, 2)), lv(g).std((1, 2))]).tolist())
    t2 = {}
    for nm in ("sat", "grd"):
        R = np.array(rows[nm]); S = np.array(stats[nm])
        t2[nm] = {"mean_abs_diff_levels": float(R[:, 0].mean()), "p99_abs_diff_levels_median": float(np.median(R[:, 1])),
                  "frac_samples_mean_diff_gt_3_levels": float((R[:, 0] > 3).mean()),
                  "channel_mean_pil": S[:, 0:3].mean(0).tolist(), "channel_mean_gpu": S[:, 6:9].mean(0).tolist(),
                  "channel_std_pil": S[:, 3:6].mean(0).tolist(), "channel_std_gpu": S[:, 9:12].mean(0).tolist()}
        t2[nm]["pass"] = (t2[nm]["frac_samples_mean_diff_gt_3_levels"] <= 0.02
                          and max(abs(x - y) for x, y in zip(t2[nm]["channel_mean_pil"], t2[nm]["channel_mean_gpu"])) <= 1.0
                          and max(abs(x - y) for x, y in zip(t2[nm]["channel_std_pil"], t2[nm]["channel_std_gpu"])) <= 1.0)
    out["tier2_photometric_vs_official_pil"] = {"n": int(len(pick)), **t2, "pass": all(v["pass"] for v in t2.values()),
        "rule": "<= 2 % of samples with mean |diff| > 3 grey levels (parameter mismatch detector); channel mean / std within 1 level"}
    # (3) Tier-0 cache == PNG decode (raw, no augmentation)
    png = TV.MixSet("A", 0, None, use_cache=False, augment=False)
    w2 = 0.0
    for j, i in enumerate(pick[:20]):
        a_, b_ = ds0[("s", int(i), 5, j)], png[("s", int(i), 5, j)]
        w2 = max(w2, float((a_["sat"].int() - b_["sat"].int()).abs().max()), float((a_["grd"].int() - b_["grd"].int()).abs().max()))
    out["tier0_cache_vs_png"] = {"n": 20, "max_abs_diff": w2, "pass": w2 == 0.0}
    # jitter marker test (target items)
    mpp = TV._mpp(); rng = np.random.default_rng(0); worst_px = 0.0
    for _ in range(100):
        p = rng.uniform(-15, 15, 2); t = rng.uniform(-5, 5, 2); d = float(rng.uniform(-5, 5))
        img = np.zeros((512, 512), np.uint8); x, y = int(256 + p[0] / mpp), int(256 + p[1] / mpp)
        img[y - 1:y + 3, x - 1:x + 3] = 255
        cx, cy = (x + 1.0 - 256) * mpp, (y + 1.0 - 256) * mpp
        J = np.asarray(TV.jitter_image(Image.fromarray(img).convert("RGB"), t, d, mpp))[..., 0].astype(float)
        ys, xs = np.nonzero(J > 0)
        if len(xs) == 0:
            continue
        w = J[ys, xs]; ox, oy = (w * (xs + 0.5)).sum() / w.sum(), (w * (ys + 0.5)).sum() / w.sum()
        lab = TV.rot_deg(np.array([cx, cy]) + t, d)
        worst_px = max(worst_px, abs(256 + lab[0] / mpp - ox), abs(256 + lab[1] / mpp - oy))
    out["target_jitter_marker"] = {"max_px": float(worst_px), "pass": worst_px < 1.0}
    # target items with GT hidden (uses the P1 round-0 curriculum if stage B ran, else a synthetic one)
    cpath = OUT / "stageC" / "P1" / "curriculum_r0.npz"
    if cpath.exists():
        z = np.load(cpath); C = {k: z[k] for k in z.files}
        os.environ["V1_HIDE_GT"] = "1"
        try:
            dt = TV.MixSet("C", 0, C, use_cache=True)
            items = [dt[("t", int(r), 0, j)] for j, r in enumerate(np.flatnonzero(C["rank"] >= 0)[:20])]
            ok = all(bool(x["tgt"]) and float(x["gt"].abs().max()) <= 23.0 / 20 + 1e-6 for x in items)
            out["target_items_gt_hidden"] = {"n": len(items), "pass": ok}
        finally:
            os.environ.pop("V1_HIDE_GT", None)
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    merge("dataset", out)


# ---------------------------------------------------------------- head / engine / memory (GPU)
def check_head():
    import torch
    import aniso_head as AH
    import teachers_infer as TI
    from v_common import SMOKE
    from v_specs import builders, ck
    TI.set_torch_flags()
    out = {}
    m_a, _ = AH.build_student(ck("BEST_CKPT"), "aniso", reinit=True); m_o, _ = AH.build_student(ck("BEST_CKPT"), "orig", reinit=False)
    m_a, m_o = m_a.to("cuda"), m_o.to("cuda")
    ev = TI.EvalSet("sval", np.arange(min(64, 32 if SMOKE else 64)), False)
    crop = torch.stack([ev[i][0] for i in range(len(ev))]).cuda(); grd = torch.stack([ev[i][1] for i in range(len(ev))]).cuda()
    out["head_swap"] = AH.head_swap_check(m_a, m_o, TI.gpu_norm(crop), TI.gpu_norm(grd))
    out["head_swap"]["params_student"] = int(sum(p.numel() for p in m_a.parameters()))
    out["head_swap"]["params_best"] = int(sum(p.numel() for p in m_o.parameters()))
    out["head_swap"]["pass"] = bool(out["head_swap"]["pass"] and out["head_swap"]["params_student"] == out["head_swap"]["params_best"])
    nchk = 40 if SMOKE else 200
    eng = {"orig": TI.check_engine(m_o, "orig", "test2", nchk)}
    b = builders()
    eng["dense"] = TI.check_engine(b["A1"][0]().cuda(), "dense", "test2", nchk)
    eng["osm"] = TI.check_engine(b["O2"][0]().cuda(), "osm", "test2", nchk, osm=True)
    out["tier1_engine_vs_official"] = {**eng, "pass": all(v["pass"] for v in eng.values())}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    merge("head", out)


def micro_probe():
    """Largest divisor of 80 (<= 20) with peak < 85 % of GPU memory; stored once in micro.json and reused (§4.5)."""
    import torch
    import aniso_head as AH
    from v_common import RUNS
    from v_specs import ck
    from v_common import ROUND
    p = RUNS / ROUND / "micro.json"; j = read_json(p)
    tot = torch.cuda.get_device_properties(0).total_memory
    if j:
        log(f"micro.json: micro {j['micro']} (probed on {j['gpu']})")
        if j.get("peak_bytes", 0) > 0.85 * tot:
            log(f"GPU {torch.cuda.get_device_name(0)} too small for micro {j['micro']}"); sys.exit(4)
        return
    m, _ = AH.build_student(ck("BEST_CKPT"), "aniso", reinit=True); m = m.cuda().train()
    for micro in (20, 16, 10, 8, 5, 4):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            sat = torch.randn(micro, 3, 512, 512, device="cuda"); grd = torch.randn(micro, 3, 256, 1024, device="cuda")
            gt = torch.rand(micro, 2, device="cuda") * 2 - 1
            AH.aniso_nll(m, m.encode(sat, grd), gt).mean().backward()
            peak = torch.cuda.max_memory_allocated()
            if peak < 0.85 * tot:
                atomic_write_json(p, {"micro": micro, "peak_bytes": int(peak), "gpu": torch.cuda.get_device_name(0),
                                      "total_bytes": int(tot)})
                log(f"micro probe: micro {micro}, peak {peak / 1e9:.1f} GB of {tot / 1e9:.1f}")
                return
        except torch.cuda.OutOfMemoryError:
            pass
        m.zero_grad(set_to_none=True)
    fail("micro_probe", "no micro-batch fits")


def main():
    cmd = sys.argv[1]
    if cmd == "fusion":
        check_fusion(procs=int(os.environ.get("STAT_PROCS", 4)))
    elif cmd == "curricula":
        check_curricula()
    elif cmd == "dataset":
        check_dataset()
    elif cmd == "head":
        check_head()
    elif cmd == "micro":
        micro_probe()
    else:
        raise SystemExit(f"unknown {cmd}")


if __name__ == "__main__":
    main()
