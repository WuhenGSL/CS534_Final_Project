#!/usr/bin/env bash
# Run ON LAMBDA (once): pack the prepared KITTI folder into a few tar files and upload them, the run directory and this
# bundle to Google Drive with rclone. Nothing on the NFS is modified or deleted.
#   REMOTE=gdrive DEST=CVL bash colab_migrate_upload.sh
# Result on Drive (My Drive/CVL):
#   data_tar/KITTI_<part>.tar + SHA256SUMS     (extracted to the Colab VM disk each session by colab_setup.sh)
#   geoflow_kitti_runs/                        (all rounds, checkpoints included; smoke runs skipped)
#   geoflow_kitti_repro/                       (this bundle)
set -euo pipefail
source "$(dirname "$0")/env.sh"
REMOTE=${REMOTE:-gdrive}; DEST=${DEST:-CVL}; PACK=${PACK:-/tmp/cvl_pack}
command -v rclone >/dev/null || { echo "rclone missing: curl https://rclone.org/install.sh | sudo bash"; exit 1; }
rclone lsd "$REMOTE:" >/dev/null || { echo "rclone remote '$REMOTE' not configured / not authorised (rclone config)"; exit 1; }

echo "=== sizes"
du -sh "$KITTI_ROOT"/* "$RUNS" "$BUNDLE_DIR" 2>/dev/null | sort -h
need=$(du -sb --exclude='*.7z' "$KITTI_ROOT" | awk '{print int($1/1e9)+5}')
mkdir -p "$PACK"; free=$(df -B1G --output=avail "$PACK" | tail -1 | tr -d ' ')
echo "pack needs ~${need} GB, free ${free} GB at $PACK"
[ "$free" -gt "$need" ] || { echo "not enough local disk for the tar files -> set PACK=<dir with space>"; exit 1; }

echo "=== 1. tar KITTI (uncompressed; PNGs are already compressed). Paths inside start with KITTI/"
cd "$(dirname "$KITTI_ROOT")"; K=$(basename "$KITTI_ROOT")
META=()
for e in "$K"/* "$K"/.[!.]*; do
  [ -e "$e" ] || continue
  b=$(basename "$e")
  case "$b" in *.7z|.done|.complete) continue;; esac
  if [ -d "$e" ]; then
    [ -f "$PACK/KITTI_$b.tar.ok" ] && { echo "  $b: already packed"; continue; }
    echo "  $b ..."; tar cf "$PACK/KITTI_$b.tar" --exclude='*.7z' "$e"; touch "$PACK/KITTI_$b.tar.ok"
  else
    META+=("$e")
  fi
done
[ ${#META[@]} -gt 0 ] && tar cf "$PACK/KITTI_meta.tar" "${META[@]}" && touch "$PACK/KITTI_meta.tar.ok"
# split large tars into 4 GiB parts (a failed upload then costs one part, not the whole file; Colab: cat parts | tar x)
for t in "$PACK"/*.tar; do
  [ -e "$t" ] || continue
  echo "  $(basename "$t"): $(tar tf "$t" | wc -l) entries, $(du -h "$t" | cut -f1)"
  if [ "$(stat -c %s "$t")" -gt $((6 * 1024 ** 3)) ]; then
    echo "    splitting into 4 GiB parts"; split -b 4G -d -a 3 "$t" "$t.part_" && rm "$t"
  fi
done
( cd "$PACK" && ls *.tar *.tar.part_* 2>/dev/null | xargs sha256sum > SHA256SUMS && cat SHA256SUMS )

echo "=== 2. upload data tars"
rclone copy "$PACK" "$REMOTE:$DEST/data_tar" --include '*.tar' --include '*.tar.part_*' --include 'SHA256SUMS' -P \
  --transfers 4 --drive-chunk-size 256M --retries 3 --low-level-retries 10 --log-file "$PACK/rclone_upload.log" --log-level INFO
rclone check "$PACK" "$REMOTE:$DEST/data_tar" --include '*.tar' --include '*.tar.part_*' --include 'SHA256SUMS' --one-way

echo "=== 3. upload runs (checkpoints, logs, eval outputs; smoke runs and caches skipped)"
rclone copy "$RUNS" "$REMOTE:$DEST/geoflow_kitti_runs" -P --transfers 16 --checkers 32 --drive-chunk-size 128M \
  --exclude 'smoke*/**' --exclude '__pycache__/**' --exclude '*.tmp' --retries 10
rclone check "$RUNS" "$REMOTE:$DEST/geoflow_kitti_runs" --one-way --exclude 'smoke*/**' --exclude '__pycache__/**' --exclude '*.tmp'

echo "=== 4. upload this bundle"
rclone copy "$BUNDLE_DIR" "$REMOTE:$DEST/geoflow_kitti_repro" --exclude '__pycache__/**' -P --transfers 16
rclone check "$BUNDLE_DIR" "$REMOTE:$DEST/geoflow_kitti_repro" --one-way --exclude '__pycache__/**'

rclone size "$REMOTE:$DEST"
echo "UPLOAD OK. Local tar files are in $PACK (delete them when the Colab side has been verified: rm -rf $PACK)"
