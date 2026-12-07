#!/usr/bin/env bash
# Run ON COLAB at the start of EVERY session (idempotent; Drive must be mounted first in the notebook):
#   !bash /content/drive/MyDrive/CVL/geoflow_kitti_repro/colab_setup.sh
# 1. /home/ubuntu/CVL -> Drive symlink (run logs / selection files store absolute Lambda paths)
# 2. Python packages (torch pinned to the Lambda version 2.8.0+cu128 unless PIN_TORCH=0; official pins otherwise)
# 3. official GeoFlow cloned at the pinned commit to /content/GeoFlow (unmodified)
# 4. data tars from Drive extracted to /content/KITTI (VM disk; Drive is far too slow for training reads) + checks
set -euo pipefail
DRIVE_CVL=${CVL_ROOT:-/content/drive/MyDrive/CVL}
[ -d "$DRIVE_CVL" ] || { echo "Drive not mounted or $DRIVE_CVL missing -> run drive.mount('/content/drive') first"; exit 1; }
source "$DRIVE_CVL/geoflow_kitti_repro/env.sh"
[ "${ON_COLAB:-0}" = 1 ] || { echo "env.sh did not detect Colab"; exit 1; }
T0=$(date +%s)

echo "=== 0. machine"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU runtime -> Runtime > Change runtime type"; exit 1; }
echo "CPUs $(nproc), RAM $(free -g | awk '/Mem/{print $2}') GB"; df -h /content | tail -1

echo "=== 1. Lambda path compatibility"
mkdir -p /home/ubuntu
if [ ! -e /home/ubuntu/CVL ]; then ln -s "$DRIVE_CVL" /home/ubuntu/CVL; fi
ls -ld /home/ubuntu/CVL

echo "=== 2. packages"
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME"
if [ "${PIN_TORCH:-1}" = 1 ]; then
  cur=$(python -c "import torch;print(torch.__version__)" 2>/dev/null || echo none)
  if [ "$cur" != "2.8.0+cu128" ]; then
    echo "torch $cur -> 2.8.0+cu128 (same as Lambda)"
    pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
  fi
fi
if [ ! -d "$GEOFLOW_DIR/.git" ]; then git clone -q https://github.com/AyeshAbuLehyeh/GeoFlow.git "$GEOFLOW_DIR"; fi
git -C "$GEOFLOW_DIR" fetch -q origin || true
git -C "$GEOFLOW_DIR" checkout -q "$GEOFLOW_COMMIT"
echo "GeoFlow at $(git -C "$GEOFLOW_DIR" rev-parse HEAD)"
[ -z "$(git -C "$GEOFLOW_DIR" status --porcelain | grep -v __pycache__)" ] || { echo "official code modified -> stop"; exit 1; }
grep -v -i -E '^(torch|torchvision)([=<>~ ]|$)' "$GEOFLOW_DIR/requirements.txt" > /tmp/req_noTorch.txt || true
pip install -q -r /tmp/req_noTorch.txt
pip install -q "timm==1.0.15" "huggingface_hub<1.0" safetensors lxml tqdm matplotlib

echo "=== 3. data -> $KITTI_ROOT"
if [ -f "$KITTI_ROOT/.complete" ]; then
  echo "already extracted in this session"
else
  TARS="$DRIVE_CVL/data_tar"
  ls "$TARS"/*.tar* >/dev/null || { echo "no tar files in $TARS (run colab_migrate_upload.sh on Lambda first)"; exit 1; }
  dup=$(ls "$TARS" | sort | uniq -d; ls "$TARS" | grep -E ' \([0-9]+\)|\([0-9]+\)$' || true)
  [ -z "$dup" ] || { echo "duplicate names in $TARS:"; echo "$dup"; echo "-> run the dedupe cell (colab_dedupe.run) first"; exit 1; }
  need=$(du -cb "$TARS"/*.tar* | tail -1 | awk '{print int($1/1e9)+5}'); free=$(df -B1G --output=avail /content | tail -1 | tr -d ' ')
  echo "need ~${need} GB, free ${free} GB"; [ "$free" -gt "$need" ] || { echo "VM disk too small for the data"; exit 1; }
  mkdir -p "$(dirname "$KITTI_ROOT")"
  if [ "${VERIFY:-0}" = 1 ]; then          # VERIFY=1: checksums against the Lambda SHA256SUMS (first session after the upload)
    ( cd "$TARS" && sha256sum -c SHA256SUMS ) || { echo "SHA256 MISMATCH"; exit 1; }
  fi
  # only what SHA256SUMS lists (= what the last Lambda upload produced and rclone-checked); anything else is a leftover
  LISTED=$(awk '{print $2}' "$TARS/SHA256SUMS" | sed 's/^\*//')
  extra=$(ls "$TARS" | grep -v -x -F -e SHA256SUMS $(printf -- '-e %s ' $LISTED) || true)
  [ -z "$extra" ] || { echo "files in $TARS not listed in SHA256SUMS (leftovers of earlier uploads) -> move them to the Drive trash first:"; echo "$extra"; exit 1; }
  ARCH=$(echo "$LISTED" | sed 's/\.part_[0-9]*$//' | sort -u)
  for t in $ARCH; do
    s=$(date +%s); echo -n "  $t ... "
    if [ -f "$TARS/$t" ]; then
      tar xf "$TARS/$t" -C "$(dirname "$KITTI_ROOT")"
    else
      parts=$(ls "$TARS" | grep -E "^${t//./\\.}\.part_[0-9]+$" | sort); echo -n "$(echo "$parts" | wc -l) parts, "
      ( cd "$TARS" && cat $parts ) | tar xf - -C "$(dirname "$KITTI_ROOT")"
    fi
    echo "$(( $(date +%s) - s )) s"
  done
  [ -d "$KITTI_ROOT" ] || { echo "tars did not contain KITTI/ -> check the archive layout"; exit 1; }
  python "$BUNDLE_DIR/check_data.py" --root "$KITTI_ROOT" | tee /tmp/check_data.txt
  grep -q "missing files: 0" /tmp/check_data.txt || { echo "data check FAILED"; exit 1; }
  touch "$KITTI_ROOT/.complete"
fi

echo "=== 4. torch / timm"
python - <<'PY'
import torch, timm, torchvision
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0), "timm", timm.__version__, "tv", torchvision.__version__)
m = timm.create_model("efficientnet_b0", pretrained=True, features_only=True); print("efficientnet_b0 pretrained OK")
PY
echo "COLAB SETUP OK in $(( $(date +%s) - T0 )) s   (runs -> $RUNS, data -> $KITTI_ROOT)"
