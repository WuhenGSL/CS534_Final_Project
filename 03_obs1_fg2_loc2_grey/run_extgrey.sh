#!/usr/bin/env bash
# T-EXT (Colab): released FG2 / Loc2 KITTI checkpoints on test2 with a grey ground image (real-image rows = published numbers). No training.
#   SMOKE=1 bash run_extgrey.sh   64 test2 frames spread over the drives, every condition (~10 min incl. downloads)
#   bash run_extgrey.sh           all 7,542 test2 frames; resumable (one marker per stage)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./env.sh >&2
export SMOKE="${SMOKE:-0}"; MODE=$([ "$SMOKE" = 1 ] && echo smoke || echo full)
OUT="$RUNS/extgrey_round1/$MODE"; mkdir -p "$OUT"
export EXT_DIR="${EXT_DIR:-/content/ext}" KITTI_ROOT
KIT="$(pwd)"; CK="$CVL_ROOT/ext_ckpt"
say() { echo "[V1] $(date +%H:%M:%S) $*"; }
done_() { [ -f "$OUT/stage_$1.DONE" ]; }
mark() { date > "$OUT/stage_$1.DONE"; sync; }
say "kit: $(cut -c1-120 VERSION_EXTGREY.txt 2>/dev/null || echo missing); mode $MODE; gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
[ -f "$KITTI_ROOT/.complete" ] || { say "CHECK FAILED [data]: $KITTI_ROOT not prepared (run cell 3 / colab_setup.sh)"; exit 5; }
# ---------------------------------------------------------------- code (pinned commits) + packages
clone() {  # dir url commit
  if [ ! -d "$1/.git" ]; then git clone -q "$2" "$1"; fi
  git -C "$1" fetch -q origin "$3" 2>/dev/null || true; git -C "$1" checkout -q "$3"
  [ "$(git -C "$1" rev-parse HEAD)" = "$3" ] || { say "CHECK FAILED [clone]: $1 not at $3"; exit 2; }
}
mkdir -p "$EXT_DIR"
clone "$EXT_DIR/FG2" https://github.com/vita-epfl/FG2 b3d17c0f466923a590f5b422c21bae66a1b46c84
clone "$EXT_DIR/Loc2" https://github.com/vita-epfl/Loc2 2bdb09a586c39cce162606008317ea693126ad06
clone "$EXT_DIR/Loc2/external/depthanythingv2" https://github.com/DepthAnything/Depth-Anything-V2 a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
python -c "import einops, gdown, cv2" 2>/dev/null || pip install -q einops gdown opencv-python-headless
python -c "import mmcv" 2>/dev/null && { say "CHECK FAILED [mmcv]: a real mmcv is installed; the kit uses its PyTorch shim"; exit 2; } || true
python -c "import xformers" 2>/dev/null && say "note: xformers present (DINOv2 uses it)" || say "note: no xformers -> DINOv2 uses plain attention"
# ---------------------------------------------------------------- checkpoints
python ext_ckpt.py
FG2_CK="$CK/fg2_kitti.pt"; LOC2_CK="$CK/loc2_kitti_ori10.pt"; DA_CK="$CK/depth_anything_v2_metric_vkitti_vitl.pth"
# ---------------------------------------------------------------- split
FULL="$EXT_DIR/Loc2/KITTI_splits/test2_files.txt"
cmp -s "$FULL" "$EXT_DIR/FG2/KITTI_splits/test2_files.txt" && say "test2 split: FG2 and Loc2 files identical ($(wc -l < "$FULL") lines)" || { say "CHECK FAILED [split]: FG2 and Loc2 test2 files differ"; exit 2; }
for g in "$KITTI_ROOT/test2_files.txt" "$GEOFLOW_DIR"/*/test2_files.txt "$GEOFLOW_DIR"/test2_files.txt; do
  if [ -f "$g" ]; then cmp -s <(awk '{print $1,$2,$3,$4}' "$FULL") <(awk '{print $1,$2,$3,$4}' "$g") && say "test2 split identical to GeoFlow's $g" || say "NOTE: test2 split differs from $g"; break; fi
done
if [ "$MODE" = smoke ]; then SPLIT="$OUT/test2_smoke.txt"; awk 'NR % 118 == 1' "$FULL" | head -n 64 > "$SPLIT"; else SPLIT="$FULL"; fi
say "split: $SPLIT ($(wc -l < "$SPLIT") frames, $(cut -c1-38 "$SPLIT" | sort -u | wc -l) drives)"
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BF=${FG2_BATCH:-$([ "$MEM" -gt 30000 ] && echo 24 || echo 12)}; BL=${LOC2_BATCH:-$([ "$MEM" -gt 30000 ] && echo 64 || echo 32)}
# ---------------------------------------------------------------- Loc2 depth (on the VM disk; recomputed after a reset)
if ! { done_ loc2_grey && done_ loc2_grey_rgb; }; then
  say "stage depth: Depth Anything V2 for the split + the grey image"
  python loc2_depth.py --split "$SPLIT" --grey-out "$OUT/grey_depth_DAv2.png" --ckpt "$DA_CK"
fi
# ---------------------------------------------------------------- evaluations
run() {  # method mode ckpt batch
  done_ "$1_$2" && return 0
  say "stage $1 $2 (batch $4)"
  python "$KIT/ext_eval.py" --method "$1" --mode "$2" --split "$SPLIT" --ckpt "$3" --out "$OUT" -b "$4" --grey-depth "$OUT/grey_depth_DAv2.png"
  mark "$1_$2"
}
# real-image rows are not re-run: the report uses the published numbers (Loc2 paper Table, FG2 README 'Updated')
run fg2 grey "$FG2_CK" "$BF"
run loc2 grey "$LOC2_CK" "$BL"
run loc2 grey_rgb "$LOC2_CK" "$BL"
python ext_report.py --dir "$OUT" --split "$SPLIT" > /dev/null
cp "$CK/ckpt_manifest.json" "$OUT/"; ( for r in FG2 Loc2 Loc2/external/depthanythingv2; do echo "$r $(git -C "$EXT_DIR/$r" rev-parse HEAD)"; done ) > "$OUT/code_commits.txt"
( cd "$EXT_DIR/FG2" && git diff ) > "$OUT/fg2_config_diff.txt"; ( cd "$EXT_DIR/Loc2" && git diff ) > "$OUT/loc2_config_diff.txt"
if [ "$MODE" = smoke ]; then say "SMOKE PASSED: full run can start (bash run_extgrey.sh)"; cat "$OUT/REPORT_EXTGREY.md"; exit 0; fi
TS=$(date +%Y%m%d_%H%M%S)
tar -czf "$CVL_ROOT/extgrey_results_$TS.tgz" -C "$RUNS/extgrey_round1" full
say "results archive: $CVL_ROOT/extgrey_results_$TS.tgz"; cat "$OUT/REPORT_EXTGREY.md"
