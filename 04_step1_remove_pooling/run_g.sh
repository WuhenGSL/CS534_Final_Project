#!/usr/bin/env bash
# Readout / candidate-matching round: G0 (continued training), G1 (4 width strips), G2 (G1 + matching loss).
# 35 new epochs total: stage 1 = 5 epochs x {G0,G1,G2} (backbones frozen); stage 2 = 10 epochs x {G0, chosen}.
#   bash run_g.sh            full round (run in tmux)        SMOKE=1 bash run_g.sh   ~10-min plumbing check
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$BUNDLE_DIR"
SMOKE=${SMOKE:-0}
REF="$RUNS/${REF_NAME:-geoflow_kitti_b0_bs80_seed42}"
ROUND="$RUNS/${ROUND_NAME:-g_round1}"; [ "$SMOKE" = 1 ] && ROUND="$RUNS/smoke_g_round"
NW=${NUM_WORKERS:-$(( $(nproc) > 34 ? 32 : $(nproc) - 2 ))}
mkdir -p "$ROUND/eval"; exec > >(tee -a "$ROUND/run_g.log") 2>&1
echo "=== $(date)  round $ROUND  workers $NW"
bash stage_data.sh; ROOT=$(data_root); echo "data root $ROOT"

# start checkpoint: epoch 50 of the full model, else its best checkpoint (recorded)
if [ -f "$REF/epoch_050.pth" ]; then INIT="$REF/epoch_050.pth"; else INIT="$REF/best.pth"; fi
echo "start checkpoint: $INIT" | tee "$ROUND/start_checkpoint.txt"
git -C "$GEOFLOW_DIR" rev-parse HEAD > "$ROUND/official_commit.txt"
git -C "$GEOFLOW_DIR" diff > "$ROUND/official_code.diff"          # must be empty: official code untouched
mkdir -p "$ROUND/code"; cp g_model.py train_g.py eval_g.py compare_g.py run_g.sh eval_irs.py "$ROUND/code/"

TR=(); EV=()
if [ "$SMOKE" = 1 ]; then TR=(--limit-samples 400 --epochs 1); EV=(--limit 200); fi

ev() {  # tag variant ckpt
  for SET in test1 test2; do
    [ -f "$ROUND/eval/$1_$SET/summary.json" ] || python eval_g.py --variant "$2" --ckpt "$3" --test-set $SET \
      --root-dir "$ROOT" --out-dir "$ROUND/eval/$1_$SET" --num-workers "$NW" "${EV[@]}"
  done
}
train_stage() {  # variant stage init
  D="$ROUND/$1_stage$2"
  [ -f "$D/DONE" ] || python train_g.py --variant "$1" --stage "$2" --init "$3" --run-dir "$D" --root-dir "$ROOT" \
    --train-list "$ROOT/train_files.txt" --batch-size 80 --micro-batch 20 --num-workers "$NW" "${TR[@]}"
}

echo "=== evaluation before training"
ev init G0 "$INIT"
echo "=== stage 1 (5 epochs each, backbones frozen)"
for V in G0 G1 G2; do train_stage $V 1 "$INIT"; ev "s1_$V" $V "$ROUND/${V}_stage1/last.pth"; done
CHOSEN=$(python compare_g.py --root "$ROUND" select | tail -1)
echo "=== selected for stage 2: $CHOSEN"
echo "=== stage 2 (10 epochs each, last MBConv stage unfrozen)"
for V in G0 "$CHOSEN"; do train_stage $V 2 "$ROUND/${V}_stage1/last.pth"; ev "s2_$V" $V "$ROUND/${V}_stage2/last.pth"; done

python compare_g.py --root "$ROUND" report > "$ROUND/REPORT_G.md"; cat "$ROUND/REPORT_G.md"
TGZ="$CVL_ROOT/$(basename "$ROUND")_results_$(date +%Y%m%d_%H%M).tgz"
tar czf "$TGZ" -C "$RUNS" --exclude='*.pth' "$(basename "$ROUND")"
echo "results (no checkpoints): $TGZ ; stage-end checkpoints stay in $ROUND/*_stage*/last.pth"
