#!/usr/bin/env bash
# Copy the prepared KITTI folder from NFS to the instance disk (training reads ~4M images; NFS would be the bottleneck).
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ "$LOCAL_DATA" = 1 ] || { echo "LOCAL_DATA=0 -> reading from NFS"; exit 0; }
[ -f "$LOCAL_KITTI/.complete" ] && { echo "local copy exists: $LOCAL_KITTI"; exit 0; }
need=$(du -sb "$KITTI_ROOT/satmap" "$KITTI_ROOT/raw_data" | awk '{s+=$1} END {print int(s/1e9)+5}')
mkdir -p "$LOCAL_KITTI"
free=$(df -B1G --output=avail "$LOCAL_KITTI" | tail -1 | tr -d ' ')
echo "need ~${need} GB, free ${free} GB on $(df --output=target "$LOCAL_KITTI" | tail -1)"
[ "$free" -gt "$need" ] || { echo "not enough local disk -> set LOCAL_DATA=0"; exit 1; }
rsync -a --info=progress2 --exclude '.done' --exclude '*.7z' "$KITTI_ROOT"/ "$LOCAL_KITTI"/
touch "$LOCAL_KITTI/.complete"
echo "staged to $LOCAL_KITTI"
