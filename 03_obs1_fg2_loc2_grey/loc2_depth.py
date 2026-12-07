#!/usr/bin/env python3
"""T-EXT: Loc2's KITTI depth preprocessing (preprocess/infer_depth_kitti.py arithmetic) for the frames of a split file.

    python loc2_depth.py --split FILE --grey-out PNG

Depth Anything V2 Metric-VKITTI ViT-L (Loc2's submodule commit a561b84, checkpoint from the Hugging Face URL in Loc2's
README), infer_image(BGR, 518), clip [0, 80] m, saved as uint16 PNG of round(depth * 256) - exactly as
infer_depth_kitti.py --save-depth. The only change: the output path. infer_depth_kitti.py writes every PNG flat into
--outdir by file stem (frame numbers repeat across drives), so here each depth map is written where Loc2's data loader
reads it: <KITTI_ROOT>/depth_anythingv2_depth/<day>/<drive>/depth/<frame>.png. Existing files are kept (resume).
Also writes the depth of a uniform grey 375 x 1242 image (all pixels 128) for the grey-input condition.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True); ap.add_argument("--grey-out", required=True)
    ap.add_argument("--ckpt", required=True)
    a = ap.parse_args()
    import cv2
    import torch
    loc2 = Path(os.environ["EXT_DIR"]) / "Loc2"; sys.path.insert(0, str(loc2))
    from external.depthanythingv2.metric_depth.depth_anything_v2.dpt import DepthAnythingV2
    root = Path(os.environ["KITTI_ROOT"])
    m = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024], max_depth=80)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True)); m = m.to("cuda").eval(); torch.set_grad_enabled(False)

    def save(depth, path):
        depth = np.clip(depth.astype(np.float32), 0.0, 80.0)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.png"); cv2.imwrite(str(tmp), np.round(depth * 256.0).astype(np.uint16)); os.replace(tmp, path)

    g = Path(a.grey_out)
    if not g.exists():
        save(m.infer_image(np.full((375, 1242, 3), 128, np.uint8), 518), g)
    jobs = []
    for line in open(a.split):
        if not line.strip():
            continue
        fn = line.split(" ")[0]; drive_dir, image_no = fn[:38], fn[38:]
        src = root / "raw_data" / drive_dir / "image_02" / "data" / image_no.lower()
        dst = Path(str(src).replace("raw_data", "depth_anythingv2_depth").replace("image_02/data", "depth"))
        if not dst.exists():
            jobs.append((src, dst))
    print(f"[V1] T-EXT depth: {len(jobs)} images to infer", flush=True)
    t0 = time.time()
    k = 0
    with ThreadPoolExecutor(4) as ex:
        for c in range(0, len(jobs), 32):                      # read 32 images ahead, never the whole split
            chunk = jobs[c:c + 32]
            for img, (src, dst) in zip(ex.map(lambda j: cv2.imread(str(j[0])), chunk), chunk):
                if img is None:
                    raise SystemExit(f"unreadable image {src}")
                save(m.infer_image(img, 518), dst); k += 1
                if k % 1000 == 0:
                    print(f"[V1] T-EXT depth: {k}/{len(jobs)} ({k / (time.time() - t0):.1f} img/s)", flush=True)
    print(f"[V1] T-EXT depth done: {len(jobs)} images in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
