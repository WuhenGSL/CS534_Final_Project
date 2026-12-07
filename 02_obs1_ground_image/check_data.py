#!/usr/bin/env python3
"""Check that every file GeoFlow's KITTI loaders read exists (satmap, image_02, oxts, calib)."""
import argparse, os, random, sys

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
args = ap.parse_args()
root = os.path.expanduser(args.root)
expect = {"train_files.txt": 19655, "test1_files.txt": 3773, "test2_files.txt": 7542}
miss, names = [], []
for f, n_exp in expect.items():
    lines = [l.split()[0] for l in open(os.path.join(root, f)) if l.strip()]
    print(f"{f}: {len(lines)} lines (expected {n_exp})")
    for n in lines:
        names.append(n)
        d, i = n[:38], n[38:]
        for p in (f"satmap/{n}", f"raw_data/{d}image_02/data/{i.lower()}",
                  f"raw_data/{d}oxts/data/{i.lower()[:-4]}.txt", f"raw_data/{n[:10]}/calib_cam_to_cam.txt"):
            if not os.path.exists(os.path.join(root, p)):
                miss.append(p)
print("missing files:", len(miss))
for m in miss[:10]:
    print("  ", m)
try:
    from PIL import Image
    s = random.Random(0).sample(names, 10)
    print("satmap sizes:", {Image.open(os.path.join(root, "satmap", n)).size for n in s})
    print("ground sizes:", {Image.open(os.path.join(root, "raw_data", n[:38], "image_02/data", n[38:].lower())).size for n in s})
except Exception as e:  # noqa
    print("size check skipped:", e)
sys.exit(1 if miss else 0)
