#!/usr/bin/env python3
"""D1 evaluation. For every arm: the source_val-selected checkpoint (lowest source_val 2D mean) and the last one.
Splits: source_val (selection; fixed perturbations), test2 (cross-area DEVELOPMENT), test1 (same-area).
Original-head arms (A0, A3): IRS alpha 0.5, N 10, R 5, starts seed 0. Dense arms (A1, A2): single pass; main =
argmax cell + 5x5 soft offset (tau 0.5); also hard-argmax-only and full-grid soft-argmax.
Diagnostics on the selected checkpoint: ground shuffle (cross-drive, seed 2026, with replacement as in calib_eval),
dense: along-u std vs |lon error| Spearman, multi-modal fraction; pair displacement on source_train pairs and test2
pairs (fixed perturbation of frame i, both frames predicted on frame i's crop).
"""
from __future__ import annotations

import argparse, csv, json, os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from calib_common import official_errors
from dense_head import decode

DEV = "cuda"


def errors_m(pred_m, gt_m, theta):
    return official_errors(np.asarray(pred_m, np.float64), np.asarray(gt_m, np.float64), np.asarray(theta, np.float64))


def metrics(tot, lat, lon):
    r = lambda x, k: float((x <= k).mean() * 100)
    out = {"mean": float(tot.mean()), "median": float(np.median(tot)), "p90": float(np.percentile(tot, 90)),
           "r1": r(tot, 1), "r3": r(tot, 3), "r5": r(tot, 5), "n": int(len(tot))}
    for nm, x in (("lat", lat), ("lon", lon)):
        out.update({f"{nm}_mae": float(x.mean()), f"{nm}_r1": r(x, 1), f"{nm}_r3": r(x, 3), f"{nm}_r5": r(x, 5)})
    return out


class SwapGround(Dataset):
    def __init__(self, base, perm):
        self.base, self.perm = base, perm

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        from kitti.data import _load_rgb_image
        out = list(self.base[i]); n = self.base.file_name[int(self.perm[i])].split(" ")[0]
        out[2] = _load_rgb_image(os.path.join(self.base.root, "raw_data", n[:38], "image_02/data", n[38:].lower()),
                                 self.base.grdimage_transform)
        return tuple(out)


@torch.no_grad()
def irs(model, f, seed=0, N=10, R=5, alpha=0.5):
    S = f.shape[0]
    q = (torch.rand(S, N, 2, generator=torch.Generator().manual_seed(seed)) * 2 - 1).to(f.device)
    for _ in range(R):
        fr = f.repeat_interleave(N, 0); qf = q.reshape(S * N, 2)
        mu_r, _, mu_vec, _ = model.base.decode(fr, None, qf)
        q = (qf + alpha * torch.exp(mu_r) * F.normalize(mu_vec, p=2, dim=1)).view(S, N, 2)
    return q.mean(1) * 20.0


@torch.no_grad()
def predict_split(model, kind, loader, device=DEV):
    model.eval(); keep = {"names": [], "gt": [], "theta": []}; F_, outs = [], {}
    for sat, _k, grd, xs, ys, th, fn in loader:
        fs, fg = model.maps(sat.to(device), grd.to(device))
        if kind == "dense":
            d = decode(model.logits(fs, fg), model.geom)
            for k, v in d.items():
                outs.setdefault(k, []).append(v.float().cpu())
        else:
            F_.append(model.fvis(fs, fg))
        keep["names"] += list(fn); keep["gt"].append(torch.cat((xs, ys), 1) * 20.0); keep["theta"].append(th.squeeze(-1))
    r = {"names": keep["names"], "drives": np.array([n[11:37] for n in keep["names"]]),
         "gt_m": torch.cat(keep["gt"]).numpy(), "theta": torch.cat(keep["theta"]).numpy()}
    if kind == "dense":
        o = {k: torch.cat(v).numpy() for k, v in outs.items()}
        r.update({"pred_main": o["main"], "pred_hard": o["hard"], "pred_soft": o["soft_full"], "std_u": o["std_u"],
                  "multimodal": o["multimodal"].astype(bool)})
    else:
        r["pred_main"] = irs(model, torch.cat(F_)).cpu().numpy()
    model.train()
    return r


@torch.no_grad()
def pair_diag(model, kind, pds, device, n=1000, seed=0, bs=16, nw=8):
    idx = np.random.default_rng(seed).choice(len(pds), size=min(n, len(pds)), replace=False)
    P_i, P_j, G_i, G_j = [], [], [], []
    model.eval()
    for sat, gi_, gj_, gi, gj, th, _k, _t in DataLoader(torch.utils.data.Subset(pds, idx.tolist()), batch_size=bs, num_workers=nw):
        B = sat.shape[0]; sat2 = torch.cat((sat, sat)).to(device); grd2 = torch.cat((gi_, gj_)).to(device)
        fs, fg = model.maps(sat2, grd2)
        p = decode(model.logits(fs, fg), model.geom)["main"] if kind == "dense" else irs(model, model.fvis(fs, fg))
        P_i.append(p[:B].cpu()); P_j.append(p[B:].cpu()); G_i.append(gi * 20); G_j.append(gj * 20)
    model.train()
    pi, pj, gi, gj = (torch.cat(x).numpy() for x in (P_i, P_j, G_i, G_j))
    dp, dg = pj[:, 0] - pi[:, 0], gj[:, 0] - gi[:, 0]
    mae, st = float(np.abs(dp - dg).mean()), float(np.abs(dg).mean())
    return {"n": int(len(dg)), "disp_mae_model": mae, "disp_mae_static": st, "recovery": 1 - mae / st,
            "direction_acc": float((np.sign(dp) == np.sign(dg)).mean() * 100), "mean_abs_pred_disp": float(np.abs(dp).mean())}


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1", required=True); ap.add_argument("--arms", nargs="+", default=["A0", "A1", "A2", "A3"])
    ap.add_argument("--root", required=True); ap.add_argument("--source-val-file", required=True)
    ap.add_argument("--pairs-train", required=True); ap.add_argument("--pairs-test2", required=True)
    ap.add_argument("--split-json", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-pairs", type=int, default=1000); ap.add_argument("--num-workers", type=int, default=16)
    a = ap.parse_args()
    import csv as _csv
    from calib_eval import cross_drive_perm
    from kitti.data import load_test1_data, load_test2_data
    from train_d import ARMS, PairDataset
    from kitti.utils import get_meter_per_pixel
    mpp = float(get_meter_per_pixel(scale=1))
    loaders = {}
    for sp, fn, f in (("source_val", load_test1_data, a.source_val_file), ("test2", load_test2_data, os.path.join(a.root, "test2_files.txt")),
                      ("test1", load_test1_data, os.path.join(a.root, "test1_files.txt"))):
        ld = fn(batch_size=32, root=a.root, file_path=f, num_workers=a.num_workers)
        if a.limit:
            ld.dataset.file_name = ld.dataset.file_name[: a.limit]
        loaders[sp] = ld
    split = json.load(open(a.split_json))
    rows_tr = [r for r in _csv.DictReader(open(a.pairs_train)) if r["drive"] in set(split["source_train_drives"])]
    rows_t2 = list(_csv.DictReader(open(a.pairs_test2)))
    tds = loaders["test2"].dataset
    pd_tr = PairDataset(a.root, rows_tr, tds.satmap_transform, tds.grdimage_transform, mpp, seed=0, fixed=True)
    pd_t2 = PairDataset(a.root, rows_t2, tds.satmap_transform, tds.grdimage_transform, mpp, seed=0, fixed=True)
    for arm in a.arms:
        rd = os.path.join(a.d1, arm)
        sel = [json.loads(l) for l in open(os.path.join(rd, "selection_log.jsonl"))]
        best = min(sel, key=lambda s: s["source_val_mean2d"]); last = max(sel, key=lambda s: s["epoch"])
        json.dump({"selected": best, "last": last, "rule": "lowest source_val 2D mean over saved checkpoints"},
                  open(os.path.join(rd, "selection.json"), "w"), indent=2)
        kind = ARMS[arm][0]
        for tag, s in (("selected", best), ("last", last)):
            if tag == "last" and s["ckpt"] == best["ckpt"]:
                continue
            from dense_head import GeoFlowD
            ck = torch.load(s["ckpt"], map_location="cpu", weights_only=False)
            from kitti.models import GeoFlowKITTI
            base = GeoFlowKITTI(d_model=128, backbone="efficientnet_b0", sat_size=512, pretrained=False)
            model = GeoFlowD(base, kind == "dense", mpp); model.load_state_dict(ck["model"]); model = model.to(DEV).eval()
            for sp, ld in loaders.items():
                out = os.path.join(rd, "eval", tag, sp); os.makedirs(out, exist_ok=True)
                if os.path.exists(os.path.join(out, "summary.json")):
                    continue
                r = predict_split(model, kind, ld)
                E = {"main": errors_m(r["pred_main"], r["gt_m"], r["theta"])}
                if kind == "dense":
                    E["hard"] = errors_m(r["pred_hard"], r["gt_m"], r["theta"]); E["soft_full"] = errors_m(r["pred_soft"], r["gt_m"], r["theta"])
                S = {"arm": arm, "tag": tag, "epoch": s["epoch"], "ckpt": s["ckpt"], "split": sp,
                     "role": {"source_val": "selection", "test2": "cross-area development", "test1": "same-area"}[sp]}
                drv = r["drives"]
                for k, (tot, lat, lon) in E.items():
                    S[k] = {"overall": metrics(tot, lat, lon),
                            "per_drive": {d: metrics(tot[drv == d], lat[drv == d], lon[drv == d]) for d in sorted(set(drv))}}
                    S[k]["drive_equal"] = {m: float(np.mean([v[m] for v in S[k]["per_drive"].values()])) for m in ("mean", "lon_mae", "lon_r5", "lat_mae")}
                sh = None
                if tag == "selected" and sp in ("test2", "test1"):
                    perm = cross_drive_perm(drv)
                    sld = DataLoader(SwapGround(ld.dataset, perm), batch_size=32, num_workers=a.num_workers)
                    rs = predict_split(model, kind, sld)
                    sh = errors_m(rs["pred_main"], r["gt_m"], r["theta"])
                    S["ground_shuffle"] = {"matched": metrics(*E["main"]), "shuffled": metrics(*sh),
                                           "delta_mean": float(sh[0].mean() - E["main"][0].mean()), "delta_lon": float(sh[2].mean() - E["main"][2].mean()),
                                           "delta_lat": float(sh[1].mean() - E["main"][1].mean()), "mapping": "cross-drive, seed 2026, with replacement"}
                    r["pred_shuf"] = rs["pred_main"]
                if kind == "dense":
                    S["uncertainty"] = {"spearman_std_u_vs_lon_err": spearman(r["std_u"], E["main"][2]),
                                        "multimodal_frac": float(r["multimodal"].mean()), "std_u_median": float(np.median(r["std_u"]))}
                json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=2)
                with open(os.path.join(out, "per_sample.csv"), "w", newline="") as fh:
                    w = csv.writer(fh)
                    hdr = ["name", "drive", "gt_x_m", "gt_y_m", "theta", "pred_x_m", "pred_y_m", "err2d", "lat_err", "lon_err"]
                    if kind == "dense":
                        hdr += ["hard_err2d", "soft_err2d", "std_u", "multimodal"]
                    if sh is not None:
                        hdr += ["shuf_pred_x_m", "shuf_pred_y_m", "shuf_err2d", "shuf_lat_err", "shuf_lon_err"]
                    w.writerow(hdr)
                    for i in range(len(r["names"])):
                        row = [r["names"][i], drv[i], *[f"{x:.4f}" for x in (*r["gt_m"][i], r["theta"][i], *r["pred_main"][i], E["main"][0][i], E["main"][1][i], E["main"][2][i])]]
                        if kind == "dense":
                            row += [f"{E['hard'][0][i]:.4f}", f"{E['soft_full'][0][i]:.4f}", f"{r['std_u'][i]:.4f}", int(r["multimodal"][i])]
                        if sh is not None:
                            row += [f"{x:.4f}" for x in (*r["pred_shuf"][i], sh[0][i], sh[1][i], sh[2][i])]
                        w.writerow(row)
                print(arm, tag, sp, {k: round(S[k]["overall"]["mean"], 3) for k in E}, "lon", round(S["main"]["overall"]["lon_mae"], 3))
            if tag == "selected":
                pj = os.path.join(rd, "eval", tag, "pair_diag.json")
                if not os.path.exists(pj):
                    D = {"source_train_pairs": pair_diag(model, kind, pd_tr, DEV, a.n_pairs), "test2_pairs": pair_diag(model, kind, pd_t2, DEV, a.n_pairs)}
                    json.dump(D, open(pj, "w"), indent=2); print(arm, "pairs", D)
            del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
