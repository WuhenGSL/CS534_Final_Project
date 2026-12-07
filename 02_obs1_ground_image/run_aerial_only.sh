#!/usr/bin/env bash
# Quick check of "aerial image alone loses almost nothing" on KITTI.
#  Part 1 (~15 min, no training): ground-image swap / grey probe on the trained full model (best.pth).
#  Part 2 (~1.5 h for 50 epochs): retrain the aerial-only variant with the SAME recipe (cosine over 200 epochs,
#          batch 80 = 4 x 20, seed 42) but stop at STOP_EPOCH, and compare with the full run's checkpoint of the
#          same epoch (epoch_025 / epoch_050 saved by the main run) -> identical LR history, paired test pairs.
#   bash run_aerial_only.sh              STOP_EPOCH=50 (default)   PART=1 / PART=2 to run one part only
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$BUNDLE_DIR"
REF="$RUNS/${REF_NAME:-geoflow_kitti_b0_bs80_seed42}"
AO="$RUNS/aerial_only_b0_bs80_seed42"
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then      # ~5 min plumbing check: 200-pair probe, 400-pair 1-epoch training, 200-pair eval
  source "$(dirname "$0")/env.sh"; ROOT=$(data_root); AO="$RUNS/smoke_aerial_only"; mkdir -p "$AO"
  python probe_ground.py --ckpt "$RUNS/${REF_NAME:-geoflow_kitti_b0_bs80_seed42}/best.pth" --test-set test2 --limit 200 --seeds 0 \
    --test-file "$ROOT/test2_files.txt" --root-dir "$ROOT" --out-dir "$AO/ground_probe_test2"
  python train_repro.py --model aerial_only --root-dir "$ROOT" --train-list "$ROOT/train_files.txt" --run-dir "$AO" \
    --batch-size 80 --micro-batch 20 --epochs 200 --stop-epoch 1 --limit-samples 400
  python eval_irs.py --model aerial_only --ckpt "$AO/last.pth" --test-set test2 --test-file "$ROOT/test2_files.txt" \
    --root-dir "$ROOT" --out-dir "$AO/irs_test2" --limit 200 --seeds 0 --rmax 5 | head -20
  echo "SMOKE OK"; exit 0
fi
STOP=${STOP_EPOCH:-50}
NW=${NUM_WORKERS:-$(( $(nproc) > 34 ? 32 : $(nproc) - 2 ))}
mkdir -p "$AO"; exec > >(tee -a "$AO/run_aerial_only.log") 2>&1
bash stage_data.sh; ROOT=$(data_root); echo "data root $ROOT"
[ -f "$REF/best.pth" ] || { echo "reference run not found: $REF"; exit 1; }

if [ "${PART:-all}" != 2 ]; then
  echo "=== part 1: ground-image probe on $REF/best.pth"
  for SET in test1 test2; do
    [ -f "$REF/ground_probe_$SET/probe.json" ] || python probe_ground.py --ckpt "$REF/best.pth" --test-set $SET \
      --test-file "$ROOT/${SET}_files.txt" --root-dir "$ROOT" --out-dir "$REF/ground_probe_$SET" --num-workers "$NW"
  done
fi

if [ "${PART:-all}" != 1 ]; then
  echo "=== part 2: aerial-only training to epoch $STOP"
  [ -f "$AO/TRAINING_DONE" ] || python train_repro.py --model aerial_only --root-dir "$ROOT" --train-list "$ROOT/train_files.txt" \
    --run-dir "$AO" --batch-size 80 --micro-batch 20 --epochs 200 --stop-epoch "$STOP" --save-every 25 --num-workers "$NW"
  PAIRS=()
  for EP in 025 050 100 200; do
    [ "$((10#$EP))" -le "$STOP" ] || continue
    AO_CK="$AO/epoch_$EP.pth"; REF_CK="$REF/epoch_$EP.pth"
    [ -f "$AO_CK" ] && [ -f "$REF_CK" ] || { echo "skip epoch $EP (missing checkpoint)"; continue; }
    for SET in test1 test2; do
      [ -f "$REF/irs_ep${EP}_$SET/results.json" ] || python eval_irs.py --ckpt "$REF_CK" --test-set $SET \
        --test-file "$ROOT/${SET}_files.txt" --root-dir "$ROOT" --out-dir "$REF/irs_ep${EP}_$SET" --num-workers "$NW" --rmax 5
      [ -f "$AO/irs_ep${EP}_$SET/results.json" ] || python eval_irs.py --model aerial_only --ckpt "$AO_CK" --test-set $SET \
        --test-file "$ROOT/${SET}_files.txt" --root-dir "$ROOT" --out-dir "$AO/irs_ep${EP}_$SET" --num-workers "$NW" --rmax 5
      PAIRS+=("ep${EP}-${SET}=$REF/irs_ep${EP}_$SET,$AO/irs_ep${EP}_$SET")
    done
  done
  python compare_runs.py --pairs "${PAIRS[@]}" > "$AO/COMPARE.md"; cat "$AO/COMPARE.md"
fi
TGZ="$CVL_ROOT/aerial_only_results_$(date +%Y%m%d_%H%M).tgz"
ITEMS=("$(basename "$AO")")
for d in "$REF"/ground_probe_test1 "$REF"/ground_probe_test2 "$REF"/irs_ep*; do
  [ -d "$d" ] && ITEMS+=("$(basename "$REF")/$(basename "$d")")
done
tar czf "$TGZ" -C "$RUNS" --exclude='*.pth' --exclude='last_rng.pt' "${ITEMS[@]}"
echo "results: $TGZ"
