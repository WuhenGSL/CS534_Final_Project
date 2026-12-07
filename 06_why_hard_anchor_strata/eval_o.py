#!/usr/bin/env python3
"""O1 round evaluation (O1..O3; A0 copied from d1_round1, never modified).
Standard evaluation (eval_d.predict_split / metrics / errors_m / SwapGround / pair_diag, unchanged code) with OSM-stacked
inputs, selected + last checkpoints, source_val / test2 / test1; ground shuffle on test2 / test1 (selected);
modality ablation (O1, O3): OSM zeroed, RGB zeroed; same-tile pair diagnostic with an OSM-aware pair dataset;
qualitative overlays: 8 test2 samples where O1 improves lon by > 5 m vs A0 and 8 where it worsens.
Outputs follow eval_d's layout (<arm>/eval/<tag>/<split>/summary.json, per_sample.csv) so report_d's tools apply.
"""
from __future__ import annotations

import argparse, csv, json, os, shutil

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from eval_d import SwapGround, errors_m, irs, metrics, pair_diag, predict_split
from osm_dataset import N_OSM, osm_ops, test_loader, load_osm
from osm_model import extend_stem
from train_d import PairDataset

DEV = "cuda"
ARM_MODE = {"O1": "rgb+osm", "O2": "osm", "O3": "rgb+osm"}


class OSMPairDataset(PairDataset):
    """D1 pair dataset + OSM channels through the same ops (frame i's crop)."""

    def __init__(self, *a, osm_root=None, mode="rgb+osm", **k):
        super().__init__(*a, **k); self.osm_root, self.mode = osm_root, mode

    def __getitem__(self, k):
        from pairs import label_i, read_pose, rot_theta
        r = self.rows[k]
        rng = np.random.default_rng([self.seed, k] if self.fixed else [self.seed, self.epoch, k])
        D = np.array([float(r["d_fwd"]), float(r["d_lat"])])
        for _ in range(100):
            gsx, gsy, th = rng.uniform(-1, 1, 3)
            gi = label_i(gsx, gsy, th); gj = gi + rot_theta(D, th)
            if np.abs(gj).max() <= 20.0:
                break
        out = list(super().__getitem__(k))       # same rng stream -> same gsx, gsy, th as above
        h = read_pose(self.root, r["name_i"])[2]
        o = osm_ops(load_osm(self.osm_root, r["name_i"]), h, gsx, gsy, th, self.mpp, self.P, self.P, 10.0, 512)
        rgb = out[0] if self.mode != "osm" else torch.zeros_like(out[0])
        out[0] = torch.cat((rgb, o), 0)
        return tuple(out)


def load_model(ckpt, mpp):
    from dense_head import GeoFlowD
    from kitti.models import GeoFlowKITTI
    m = GeoFlowD(GeoFlowKITTI(d_model=128, backbone="efficientnet_b0", sat_size=512, pretrained=False), False, mpp)
    extend_stem(m)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    return m.to(DEV).eval()


@torch.no_grad()
def predict_cond(model, loader, cond):
    model.eval()                     # eval_d.predict_split leaves the model in train mode (BN batch stats / running-stat updates)
    F_, gt, th, names = [], [], [], []
    for sat, _k, grd, xs, ys, t, fn in loader:
        sat = sat.to(DEV)
        if cond == "osm_zero":
            sat[:, 3:] = 0
        elif cond == "rgb_zero":
            sat[:, :3] = 0
        F_.append(model.fvis(*model.maps(sat, grd.to(DEV))))
        gt.append(torch.cat((xs, ys), 1) * 20.0); th.append(t.squeeze(-1)); names += list(fn)
    return irs(model, torch.cat(F_)).cpu().numpy(), torch.cat(gt).numpy(), torch.cat(th).numpy(), names


def write_eval(out, S, r, E, sh):
    json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=2)
    with open(os.path.join(out, "per_sample.csv"), "w", newline="") as fh:
        w = csv.writer(fh); drv = r["drives"]
        hdr = ["name", "drive", "gt_x_m", "gt_y_m", "theta", "pred_x_m", "pred_y_m", "err2d", "lat_err", "lon_err"]
        if sh is not None:
            hdr += ["shuf_pred_x_m", "shuf_pred_y_m", "shuf_err2d", "shuf_lat_err", "shuf_lon_err"]
        w.writerow(hdr)
        for i in range(len(r["names"])):
            row = [r["names"][i], drv[i], *[f"{x:.4f}" for x in (*r["gt_m"][i], r["theta"][i], *r["pred_main"][i], E[0][i], E[1][i], E[2][i])]]
            if sh is not None:
                row += [f"{x:.4f}" for x in (*r["pred_shuf"][i], sh[0][i], sh[1][i], sh[2][i])]
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--o1", required=True); ap.add_argument("--d1", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--osm-root", required=True); ap.add_argument("--arms", nargs="+", default=["O1", "O2", "O3"])
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--num-workers", type=int, default=16); ap.add_argument("--n-pairs", type=int, default=1000)
    a = ap.parse_args()
    from calib_eval import cross_drive_perm
    from kitti.utils import get_meter_per_pixel
    mpp = float(get_meter_per_pixel(scale=1))
    a0_src, a0_dst = os.path.join(a.d1, "A0"), os.path.join(a.o1, "A0")
    if not os.path.exists(os.path.join(a0_dst, "selection.json")):
        os.makedirs(a0_dst, exist_ok=True)
        for f in ("config.json", "train_log.jsonl", "selection_log.jsonl", "selection.json"):
            shutil.copy(os.path.join(a0_src, f), a0_dst)
        shutil.copytree(os.path.join(a0_src, "eval"), os.path.join(a0_dst, "eval"), dirs_exist_ok=True)
    files = {"source_val": os.path.join(a.d1, "source_val_files.txt"), "test2": os.path.join(a.root, "test2_files.txt"),
             "test1": os.path.join(a.root, "test1_files.txt")}
    import csv as _c
    split = json.load(open(os.path.join(a.d1, "source_split.json")))
    rows_tr = [r for r in _c.DictReader(open(os.path.join(a.d1, "pairs_train.csv"))) if r["drive"] in set(split["source_train_drives"])]
    rows_t2 = list(_c.DictReader(open(os.path.join(a.d1, "pairs_test2.csv"))))
    for arm in a.arms:
        rd = os.path.join(a.o1, arm); mode = ARM_MODE[arm]
        sel = [json.loads(l) for l in open(os.path.join(rd, "selection_log.jsonl"))]
        best = min(sel, key=lambda s: s["source_val_mean2d"]); last = max(sel, key=lambda s: s["epoch"])
        json.dump({"selected": best, "last": last, "rule": "lowest source_val 2D mean"}, open(os.path.join(rd, "selection.json"), "w"), indent=2)
        loaders = {}
        for sp, f in files.items():
            ld = test_loader(a.root, f, a.osm_root, mode, num_workers=a.num_workers)
            if a.limit:
                ld.dataset.file_name = ld.dataset.file_name[: a.limit]
            loaders[sp] = ld
        for tag, s in (("selected", best), ("last", last)):
            if tag == "last" and s["ckpt"] == best["ckpt"]:
                continue
            model = load_model(s["ckpt"], mpp)
            for sp, ld in loaders.items():
                out = os.path.join(rd, "eval", tag, sp); os.makedirs(out, exist_ok=True)
                if os.path.exists(os.path.join(out, "summary.json")):
                    continue
                r = predict_split(model, "nll", ld); E = errors_m(r["pred_main"], r["gt_m"], r["theta"]); drv = r["drives"]
                S = {"arm": arm, "tag": tag, "epoch": s["epoch"], "ckpt": s["ckpt"], "split": sp, "aerial": mode,
                     "main": {"overall": metrics(*E), "per_drive": {d: metrics(E[0][drv == d], E[1][drv == d], E[2][drv == d]) for d in sorted(set(drv))}}}
                S["main"]["drive_equal"] = {m: float(np.mean([v[m] for v in S["main"]["per_drive"].values()])) for m in ("mean", "lon_mae", "lon_r5", "lat_mae")}
                sh = None
                if tag == "selected" and sp in ("test2", "test1"):
                    perm = cross_drive_perm(drv)
                    rs = predict_split(model, "nll", DataLoader(SwapGround(ld.dataset, perm), batch_size=32, num_workers=a.num_workers))
                    sh = errors_m(rs["pred_main"], r["gt_m"], r["theta"]); r["pred_shuf"] = rs["pred_main"]
                    S["ground_shuffle"] = {"delta_mean": float(sh[0].mean() - E[0].mean()), "delta_lon": float(sh[2].mean() - E[2].mean()),
                                           "delta_lat": float(sh[1].mean() - E[1].mean()), "mapping": "cross-drive, seed 2026, with replacement"}
                    if arm in ("O1", "O3"):
                        cen = errors_m(np.zeros_like(r["gt_m"]), r["gt_m"], r["theta"]); abl = {}
                        with open(os.path.join(out, "modality_ablation.csv"), "w", newline="") as fh:
                            w = csv.writer(fh); cols = {}
                            for cond in ("osm_zero", "rgb_zero"):
                                p, _, _, nm = predict_cond(model, ld, cond); e = errors_m(p, r["gt_m"], r["theta"]); cols[cond] = (p, e)
                                abl[cond] = {"mean": float(e[0].mean()), "lat": float(e[1].mean()), "lon": float(e[2].mean()),
                                             "kept_lon_improvement": float((cen[2].mean() - e[2].mean()) / (cen[2].mean() - E[2].mean()))}
                            abl["full"] = {"mean": float(E[0].mean()), "lat": float(E[1].mean()), "lon": float(E[2].mean()), "kept_lon_improvement": 1.0}
                            abl["centre_guess"] = {"mean": float(cen[0].mean()), "lat": float(cen[1].mean()), "lon": float(cen[2].mean())}
                            w.writerow(["name"] + [f"{c}_{k}" for c in cols for k in ("pred_x_m", "pred_y_m", "err2d", "lat", "lon")])
                            for i in range(len(r["names"])):
                                w.writerow([r["names"][i]] + [f"{v:.4f}" for c in cols for v in (*cols[c][0][i], cols[c][1][0][i], cols[c][1][1][i], cols[c][1][2][i])])
                        S["modality_ablation"] = abl
                write_eval(out, S, r, E, sh)
                print(arm, tag, sp, round(S["main"]["overall"]["mean"], 3), "lon", round(S["main"]["overall"]["lon_mae"], 3), S.get("modality_ablation", ""))
            if tag == "selected" and not os.path.exists(os.path.join(rd, "eval", tag, "pair_diag.json")):
                tds = loaders["test2"].dataset
                mk = lambda rows: OSMPairDataset(a.root, rows, tds.satmap_transform, tds.grdimage_transform, mpp, seed=0, fixed=True, osm_root=a.osm_root, mode=mode)
                D = {"source_train_pairs": pair_diag(model, "nll", mk(rows_tr), DEV, a.n_pairs), "test2_pairs": pair_diag(model, "nll", mk(rows_t2), DEV, a.n_pairs)}
                json.dump(D, open(os.path.join(rd, "eval", tag, "pair_diag.json"), "w"), indent=2); print(arm, "pairs", D)
            del model; torch.cuda.empty_cache()
    qualitative(a, mpp)


def qualitative(a, mpp, n=8):
    p0 = os.path.join(a.o1, "A0", "eval", "selected", "test2", "per_sample.csv"); p1 = os.path.join(a.o1, "O1", "eval", "selected", "test2", "per_sample.csv")
    if not (os.path.exists(p0) and os.path.exists(p1)):
        return
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        return
    A0 = list(csv.DictReader(open(p0))); O1 = list(csv.DictReader(open(p1)))
    m = min(len(A0), len(O1)); assert [r["name"] for r in A0[:m]] == [r["name"] for r in O1[:m]]
    d = np.array([float(O1[i]["lon_err"]) - float(A0[i]["lon_err"]) for i in range(m)])
    rng = np.random.default_rng(0)
    pick = {"improves": [int(i) for i in rng.permutation(np.where(d < -5)[0])[:n]], "worsens": [int(i) for i in rng.permutation(np.where(d > 5)[0])[:n]]}
    ds = test_loader(a.root, os.path.join(a.root, "test2_files.txt"), a.osm_root, "rgb+osm", num_workers=0).dataset
    out = os.path.join(a.o1, "examples_qualitative"); os.makedirs(out, exist_ok=True)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    for kind, idx in pick.items():
        for i in idx:
            sat = ds[i][0]; rgb = (sat[:3] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy(); o = sat[3:].numpy()
            ov = rgb.copy(); ov[o[0] > 0] = 0.5 * ov[o[0] > 0] + 0.5 * np.array([0, 0.35, 1.0]); ov[o[2] > 0] = 0.5 * ov[o[2] > 0] + 0.5 * np.array([1, 0.15, 0.15])
            ov[(o[5] > 0) | (o[6] > 0)] = np.array([1, 0.9, 0])
            P = lambda r_, kx, ky: (256 + float(r_[kx]) / mpp, 256 + float(r_[ky]) / mpp)
            fig, ax = plt.subplots(1, 2, figsize=(10, 5)); ax[0].imshow(rgb); ax[1].imshow(ov)
            for axx in ax:
                for (x, y), c, lab in ((P(A0[i], "gt_x_m", "gt_y_m"), "lime", "GT"), (P(A0[i], "pred_x_m", "pred_y_m"), "red", "A0"), (P(O1[i], "pred_x_m", "pred_y_m"), "cyan", "O1")):
                    axx.plot(x, y, "o", ms=8, mfc="none", mec=c, mew=2, label=lab)
                axx.axis("off")
            ax[1].legend(fontsize=7); fig.suptitle(f"{kind}: {A0[i]['name']} lon A0 {float(A0[i]['lon_err']):.1f} m, O1 {float(O1[i]['lon_err']):.1f} m", fontsize=8)
            fig.tight_layout(); fig.savefig(os.path.join(out, f"{kind}_{i:05d}.png"), dpi=90); plt.close(fig)
    json.dump(pick, open(os.path.join(out, "picked.json"), "w"))


if __name__ == "__main__":
    main()
