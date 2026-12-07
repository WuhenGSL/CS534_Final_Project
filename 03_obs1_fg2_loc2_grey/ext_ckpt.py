#!/usr/bin/env python3
"""T-EXT: locate (or download once) the released KITTI checkpoints of FG2 and Loc2 and the Depth Anything V2 weights.

    python ext_ckpt.py            -> $CVL_ROOT/ext_ckpt/{fg2_kitti.pt, loc2_kitti_ori10.pt, depth_anything_v2_metric_vkitti_vitl.pth}
                                     + ckpt_manifest.json (source path in the authors' folder, sha256)

Sources (README links of the pinned repos):
  FG2  https://drive.google.com/drive/folders/1WUViQcX9m0PE9FePbWklisBS88sHOyMK   (KITTI model: a .pt under a path containing "kitti")
  Loc2 https://drive.google.com/drive/folders/1JQHSxN-IRViKdFri2m9JtLMR_JdFLBIO   (checkpoints/kitti/ori_noise10/model.pt, the +-10 deg model)
  DAv2 https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Large/resolve/main/depth_anything_v2_metric_vkitti_vitl.pth
If gdown cannot fetch a folder (quota / permissions), download the files by hand into that directory with the names above.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

CK = Path(os.environ.get("CVL_ROOT", "/content/drive/MyDrive/CVL")) / "ext_ckpt"
FG2_URL = "https://drive.google.com/drive/folders/1WUViQcX9m0PE9FePbWklisBS88sHOyMK"
LOC2_URL = "https://drive.google.com/drive/folders/1JQHSxN-IRViKdFri2m9JtLMR_JdFLBIO"
DA_URL = "https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Large/resolve/main/depth_anything_v2_metric_vkitti_vitl.pth?download=true"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_folder(url, d):
    if d.exists() and any(d.rglob("*.pt")):
        return
    d.mkdir(parents=True, exist_ok=True)
    print(f"[V1] T-EXT downloading {url} -> {d}", flush=True)
    r = subprocess.run([sys.executable, "-m", "gdown", "--folder", url, "-O", str(d), "--remaining-ok"])
    if r.returncode != 0:
        print(f"[V1] T-EXT gdown failed for {url}; put the checkpoint into {CK} by hand (names in ext_ckpt.py)", flush=True)


def pick(d, want, name):
    c = [p for p in d.rglob("*") if p.is_file() and p.suffix in (".pt", ".pth") and want(str(p.relative_to(d)).lower())]
    if len(c) != 1:
        raise SystemExit(f"CHECK FAILED [ext_ckpt]: {name}: {len(c)} candidates in {d}: {[str(p.relative_to(d)) for p in c][:10]}; "
                         f"copy the right file to {CK / name}")
    return c[0]


def main():
    CK.mkdir(parents=True, exist_ok=True); man = {}
    mf = CK / "ckpt_manifest.json"
    if mf.exists():
        man = json.loads(mf.read_text())
    spec = {"fg2_kitti.pt": (FG2_URL, "fg2_drive", lambda s: "kitti" in s),
            "loc2_kitti_ori10.pt": (LOC2_URL, "loc2_drive", lambda s: "kitti" in s and "noise10" in s and "noise180" not in s)}
    for name, (url, sub, want) in spec.items():
        dst = CK / name
        if not dst.exists():
            fetch_folder(url, CK / sub)
            src = pick(CK / sub, want, name)
            shutil.copyfile(src, dst); man[name] = {"source": str(src.relative_to(CK / sub)), "folder": url}
        man.setdefault(name, {"source": "provided by hand"})["sha256"] = sha(dst)
    da = CK / "depth_anything_v2_metric_vkitti_vitl.pth"
    if not da.exists():
        print("[V1] T-EXT downloading Depth Anything V2 Metric-VKITTI-Large", flush=True)
        tmp = da.with_suffix(".tmp"); urllib.request.urlretrieve(DA_URL, tmp); os.replace(tmp, da)
    man[da.name] = {"source": DA_URL, "sha256": sha(da)}
    mf.write_text(json.dumps(man, indent=1))
    for k, v in man.items():
        print(f"[V1] T-EXT ckpt {k}: {v.get('source')} sha {v['sha256'][:12]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
