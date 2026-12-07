#!/usr/bin/env python3
"""T-EXT: released FG2 / Loc2 KITTI checkpoints on test2 with the real ground image or a uniform grey one (no training).

    python ext_eval.py --method fg2  --mode real|grey               --split FILE --out DIR [-b 24]
    python ext_eval.py --method loc2 --mode real|grey|grey_rgb      --split FILE --out DIR [-b 32] --grey-depth PNG

Both methods run their own released evaluation code, unchanged, from the pinned clones in $EXT_DIR:
- FG2 (kitti_train_test.py): the script source is executed verbatim up to its `if train_or_test == 'train':` branch
  (seeds, data sets, DINOv2 extractor, CVM in the original order, so the non-persistent random BEV queries are
  regenerated exactly as in the authors' test path); then the two lines of its test branch (load
  checkpoints/KITTI-style state dict, eval(CVM_model, 'test2')). mmcv is the pure-PyTorch shim (mmcv_shim_msda.py / mmcv_shim_ffn.py).
- Loc2 (eval_kitti.py): its build_test_dataset / build_eval_loader / DinoExtractor / KittiCrossViewMatcher /
  evaluate_loader, called as in its main() (seeds first), for one split.
Grey ground image = every pixel 128/255 in the [0, 1] RGB tensor the models take (no ImageNet normalisation in
either model), same size as the real one, injected by wrapping the test data set's __getitem__ (model code untouched).
Loc2 modes: 'grey' = grey RGB and the Depth Anything V2 depth of the grey image (= no ground-image information at all);
'grey_rgb' = grey RGB with the real image's depth (diagnostic: appearance removed, depth geometry kept).
Per-sample errors (their own translation / lateral / longitudinal / yaw definitions) are saved for the bootstrap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

GREY = 128.0 / 255.0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tload(path, map_location="cpu"):
    """torch.load; checkpoints written by older PyTorch may hold non-tensor objects (torch >= 2.6 defaults to weights_only)."""
    import torch
    try:
        return torch.load(path, map_location=map_location)
    except Exception as ex:                      # the authors' released file, trusted like their own eval script does
        print(f"[V1] T-EXT torch.load weights_only failed ({type(ex).__name__}); loading with weights_only=False", flush=True)
        return torch.load(path, map_location=map_location, weights_only=False)


def summary(te, ye, lon, lat):
    te, ye, lon, lat = map(np.asarray, (te, ye, lon, lat))
    return {"n": int(len(te)), "mean_m": float(te.mean()), "median_m": float(np.median(te)),
            "lat_mean_m": float(lat.mean()), "lat_median_m": float(np.median(lat)), "lon_mean_m": float(lon.mean()), "lon_median_m": float(np.median(lon)),
            "lat_r1": float((lat < 1).mean() * 100), "lat_r5": float((lat < 5).mean() * 100), "lon_r1": float((lon < 1).mean() * 100),
            "lon_r5": float((lon < 5).mean() * 100), "r1": float((te < 1).mean() * 100), "r5": float((te < 5).mean() * 100),
            "yaw_mean_deg": float(ye.mean()), "yaw_median_deg": float(np.median(ye))}


def set_config(root, items):
    """Point the clone's config.ini at the data / split (dataset_root, test2_file, loader workers); recorded in the json."""
    import configparser
    c = configparser.ConfigParser(); c.optionxform = str; c.read(root / "config.ini")
    for k, v in items.items():
        c["KITTI"][k] = str(v)
    with open(root / "config.ini", "w") as f:
        c.write(f)
    return {k: str(v) for k, v in items.items()}


def build_shim(dst=Path("/tmp/mmcv_shim")):
    """Package mmcv (mmcv.ops.multi_scale_deform_attn, mmcv.cnn.bricks.transformer) from the kit's flat shim files."""
    here = Path(__file__).resolve().parent
    files = {"mmcv/__init__.py": '__version__ = "1.7.1-shim"\n', "mmcv/ops/__init__.py": "", "mmcv/cnn/__init__.py": "", "mmcv/cnn/bricks/__init__.py": "",
             "mmcv/ops/multi_scale_deform_attn.py": (here / "mmcv_shim_msda.py").read_text(),
             "mmcv/cnn/bricks/transformer.py": (here / "mmcv_shim_ffn.py").read_text()}
    for k, v in files.items():
        p = dst / k; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(v)
    return dst


def run_fg2(a):
    import torch
    root = Path(os.environ["EXT_DIR"]) / "FG2"
    a.config = set_config(root, {"dataset_root": os.environ["KITTI_ROOT"], "test2_file": a.split, "num_thread_workers": 4})
    os.chdir(root); sys.path.insert(0, str(build_shim())); sys.path.insert(0, str(root))
    import mmcv
    assert mmcv.__version__.endswith("shim"), "a real mmcv was imported; the kit expects the shim"
    import dataloaders.dataloader_kitti as DL
    if a.mode == "grey":
        orig = DL.SatGrdDatasetTest.__getitem__

        def gi(self, idx):
            out = list(orig(self, idx)); out[1] = torch.full_like(out[1], GREY); return tuple(out)
        DL.SatGrdDatasetTest.__getitem__ = gi
    src = (root / "kitti_train_test.py").read_text()
    cut = src.index("if train_or_test == 'train':")
    sys.argv = ["kitti_train_test.py", "-b", str(a.batch), "-t", "test"]
    g = {"__name__": "fg2_kitti_train_test", "__file__": str(root / "kitti_train_test.py")}
    exec(compile(src[:cut], str(root / "kitti_train_test.py"), "exec"), g)
    if len(g["test2_set"]) != a.n_expected:
        raise SystemExit(f"FG2 test2 set has {len(g['test2_set'])} rows, expected {a.n_expected} (config test2_file)")
    q = g["CVM_model"].grd_grid_queries
    qinfo = {"shape": list(q.shape), "sum": float(q.double().sum()), "first": [float(x) for x in q.flatten()[:4]]}
    # --- the test branch of kitti_train_test.py, with the checkpoint path as an argument
    g["CVM_model"].load_state_dict(tload(a.ckpt))
    g["CVM_model"].to(g["device"])
    t0 = time.time()
    te, ye, lon, lat = g["eval"](g["CVM_model"], "test2")
    return te, ye, lon, lat, {"bev_queries": qinfo, "eval_s": time.time() - t0}


def run_loc2(a):
    import torch
    root = Path(os.environ["EXT_DIR"]) / "Loc2"
    a.config = set_config(root, {"dataset_root": os.environ["KITTI_ROOT"]})
    os.chdir(root); sys.path.insert(0, str(root))
    import eval_kitti as E
    import dataloaders.dataloader_kitti_with_depth as DL
    cap = {}
    orig_sum = E.summarize_metrics

    def summ(name, te, ye, lon, lat):
        cap.update(te=list(te), ye=list(ye), lon=list(lon), lat=list(lat)); return orig_sum(name, te, ye, lon, lat)
    E.summarize_metrics = summ
    if a.mode in ("grey", "grey_rgb"):
        orig = DL.SatGrdDatasetTest.__getitem__
        gd = None
        if a.mode == "grey":
            d = DL._load_metric_depth_file(a.grey_depth)
            gd = torch.nn.functional.interpolate(torch.from_numpy(d)[None, None], size=(DL.GrdImg_H, DL.GrdImg_W), mode="nearest").squeeze(0)

        def gi(self, idx):
            out = list(orig(self, idx)); out[1] = torch.full_like(out[1], GREY)
            if gd is not None:
                out[2] = gd.clone()
            return tuple(out)
        DL.SatGrdDatasetTest.__getitem__ = gi
    sys.argv = ["eval_kitti.py", "-b", str(a.batch), "--rotation_range", "10", "--max_depth", "40", "--model_path", a.ckpt]
    args = E.parse_args(); config = E.load_config(); E.set_seeds(config.getint("RandomSeed", "seed"))
    device = torch.device("cuda")
    grid_size_h = config.getfloat("KITTI", "grid_size_h"); sat_bev_res = config.getint("Model", "sat_bev_res")
    num_samples_matches = config.getint("Matching", "num_samples_matches"); mpp = E.get_meter_per_pixel()
    ds = E.build_test_dataset(config, Path(a.split), args.rotation_range)
    if len(ds) != a.n_expected:
        raise SystemExit(f"Loc2 test set has {len(ds)} rows, expected {a.n_expected}")
    loader = E.build_eval_loader(ds, args.batch_size)
    torch.cuda.empty_cache()
    fe = E.DinoExtractor().to(device); fe.eval()
    mm = E.KittiCrossViewMatcher(device, embed_dim=1024).to(device)
    mm.load_state_dict(tload(args.model_path, device)); mm.eval()
    msat = E.create_metric_grid(grid_size_h, sat_bev_res, args.batch_size, device); u, v = E.create_image_grids(args.batch_size, device)
    t0 = time.time()
    E.evaluate_loader("Test 2", loader, fe, mm, args, grid_size_h, num_samples_matches, msat, u, v, mpp, device)
    return cap["te"], cap["ye"], cap["lon"], cap["lat"], {"eval_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("fg2", "loc2"), required=True); ap.add_argument("--mode", required=True)
    ap.add_argument("--split", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("-b", "--batch", type=int, default=24); ap.add_argument("--grey-depth", default=None)
    a = ap.parse_args()
    ok = {"fg2": ("real", "grey"), "loc2": ("real", "grey", "grey_rgb")}[a.method]
    if a.mode not in ok:
        raise SystemExit(f"--mode {a.mode} not in {ok}")
    a.split = str(Path(a.split).resolve()); a.ckpt = str(Path(a.ckpt).resolve()); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    lines = [l.rstrip("\n") for l in open(a.split) if l.strip()]; a.n_expected = len(lines)
    te, ye, lon, lat, extra = (run_fg2 if a.method == "fg2" else run_loc2)(a)
    import torch
    tag = f"{a.method}_{a.mode}"
    np.savez(out / f"{tag}.npz", trans=np.asarray(te, np.float64), yaw=np.asarray(ye, np.float64), lon=np.asarray(lon, np.float64),
             lat=np.asarray(lat, np.float64))
    S = summary(te, ye, lon, lat)
    R = {"method": a.method, "mode": a.mode, "split": a.split, "split_sha256": sha(a.split), "n_split": a.n_expected,
         "n_evaluated": S["n"], "complete": S["n"] == a.n_expected, "ckpt": a.ckpt, "ckpt_sha256": sha(a.ckpt), "batch": a.batch,
         "grey_value": GREY if a.mode != "real" else None, "grey_depth": a.grey_depth if a.mode == "grey" and a.method == "loc2" else None,
         "config_overrides": a.config, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "summary": S, **extra}
    (out / f"{tag}.json").write_text(json.dumps(R, indent=1))
    print(f"[V1] T-EXT {tag}: n {S['n']}/{a.n_expected}, mean {S['mean_m']:.3f} m, median {S['median_m']:.3f} m, lat R@1 {S['lat_r1']:.2f} %, "
          f"lon R@1 {S['lon_r1']:.2f} %, yaw {S['yaw_mean_deg']:.2f} deg, {extra['eval_s'] / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
