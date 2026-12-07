#!/usr/bin/env bash
# D1 round: dense heatmap head (H1) + along-road temporal consistency (H2), 4 arms from epoch_050.pth.
#   SMOKE=1 bash run_d.sh    20 optimiser steps per arm + evaluation on 200 samples; prints the time projection
#   bash run_d.sh            full run (EPOCHS default 30; 25 if the smoke run measured > 230 s/epoch; FORCE=1 to
#                            start even if the projection exceeds the 8 GPU-hour budget)
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$BUNDLE_DIR"
REF="$RUNS/${REF_NAME:-geoflow_kitti_b0_bs80_seed42}"
D1="$RUNS/${D1_NAME:-d1_round1}"; SMOKE=${SMOKE:-0}; [ "$SMOKE" = 1 ] && D1="$RUNS/smoke_d1"
SPLIT_SRC="$RUNS/calib_round1/C2/source_split.json"
NW=${NUM_WORKERS:-$(( $(nproc) > 34 ? 32 : $(nproc) - 2 ))}
mkdir -p "$D1/code"; exec > >(tee -a "$D1/run_d.log") 2>&1
GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); echo "=== $(date) $GPU  out $D1"
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
MICRO=${MICRO:-$([ "$MEM" -lt 30000 ] && echo 10 || echo 20)}; echo "micro-batch $MICRO (global 80)"

echo "=== 0. integrity"
( cd "$REF" && sha256sum epoch_050.pth best.pth ) | tee "$D1/ckpt_sha256_before.txt"
git -C "$GEOFLOW_DIR" diff > "$D1/official_code.diff"; [ ! -s "$D1/official_code.diff" ] || { echo "official code modified -> stop"; exit 1; }
git -C "$GEOFLOW_DIR" rev-parse HEAD > "$D1/official_commit.txt"
cp dense_head.py pairs.py train_d.py eval_d.py report_d.py run_d.sh calib_common.py calib_eval.py "$D1/code/"
bash stage_data.sh; ROOT=$(data_root); echo "data root $ROOT"
[ -f "$SPLIT_SRC" ] || { echo "missing $SPLIT_SRC -> stop"; exit 1; }
cp "$SPLIT_SRC" "$D1/source_split.json"

echo "=== 1. source_val fixed perturbations + pairs"
[ -f "$D1/source_val_files.txt" ] || python - "$ROOT" "$D1" <<'PY'
import json, sys, numpy as np
root, d1 = sys.argv[1:3]
sp = json.load(open(f"{d1}/source_split.json")); keep = set(sp["source_val_drives"])
names = [l.split()[0] for l in open(f"{root}/train_files.txt") if l.strip() and l.split()[0][11:37] in keep]
r = np.random.default_rng(0).uniform(-1, 1, (len(names), 3))
open(f"{d1}/source_val_files.txt", "w").writelines(f"{n} {x:.7f} {y:.7f} {t:.7f}\n" for n, (x, y, t) in zip(names, r))
print("source_val frames:", len(names))
PY
[ -f "$D1/pairs_train.csv" ] || python pairs.py --root "$ROOT" --names-file "$ROOT/train_files.txt" --drives-json "$D1/source_split.json" --which source_train --out "$D1/pairs_train.csv"
[ -f "$D1/pairs_test2.csv" ] || python pairs.py --root "$ROOT" --names-file "$ROOT/test2_files.txt" --out "$D1/pairs_test2.csv" --phase-check 0

COMMON=(--init "$REF/epoch_050.pth" --root "$ROOT" --split-json "$D1/source_split.json" --pairs-csv "$D1/pairs_train.csv"
        --source-val-file "$D1/source_val_files.txt" --micro "$MICRO" --num-workers "$NW")
train_arm() { [ -f "$D1/$1/DONE" ] || python train_d.py --arm "$1" --run-dir "$D1/$1" "${COMMON[@]}" "${@:2}"; }

if [ "$SMOKE" = 1 ]; then
  for A in A0 A1 A2 A3; do train_arm $A --epochs 1 --max-steps 20 --eval-limit 200; done
  python eval_d.py --d1 "$D1" --root "$ROOT" --source-val-file "$D1/source_val_files.txt" --pairs-train "$D1/pairs_train.csv" \
    --pairs-test2 "$D1/pairs_test2.csv" --split-json "$D1/source_split.json" --limit 200 --n-pairs 50 --num-workers "$NW"
  python - "$D1" <<'PY'
import json, sys, os
d1 = sys.argv[1]; proj = {}
for a in ("A0", "A1", "A2", "A3"):
    c = json.load(open(f"{d1}/{a}/config.json")); t = [json.loads(l) for l in open(f"{d1}/{a}/train_log.jsonl")][-1]
    sps = t.get("sec_per_step_steady") or t["sec_per_step"]
    proj[a] = {"sec_per_step_incl_warmup": t["sec_per_step"], "sec_per_step_steady_median": t.get("sec_per_step_steady"),
               "step_time_quantiles": t.get("step_time_quantiles"), "steps_per_epoch": c["steps_per_epoch"], "sec_per_epoch": sps * c["steps_per_epoch"]}
tot30 = sum(v["sec_per_epoch"] for v in proj.values()) * 30 / 3600; tot25 = tot30 * 25 / 30
proj["projection_hours"] = {"30_epochs": tot30, "25_epochs": tot25, "note": "steady-state median of steps 6-20 (warm-up excluded); + ~0.5-1 h evaluation"}
json.dump(proj, open(f"{d1}/time_projection.json", "w"), indent=2); print(json.dumps(proj, indent=1))
PY
  python report_d.py --d1 "$D1" > "$D1/REPORT_D1.md"; echo "SMOKE OK -> copy $D1/time_projection.json to the full run dir is automatic"
  mkdir -p "$RUNS/${D1_NAME:-d1_round1}"; cp "$D1/time_projection.json" "$RUNS/${D1_NAME:-d1_round1}/"; exit 0
fi

echo "=== 2. epochs / budget"
if [ -z "${EPOCHS:-}" ]; then
  EPOCHS=30
  if [ -f "$D1/time_projection.json" ]; then
    EPOCHS=$(python -c "import json;p=json.load(open('$D1/time_projection.json'));s=max(v['sec_per_epoch'] for k,v in p.items() if k.startswith('A'));print(25 if s>230 else 30)")
  fi
fi
HOURS=$(python -c "import json,os;p='$D1/time_projection.json';print(round(sum(v['sec_per_epoch'] for k,v in json.load(open(p)).items() if k.startswith('A'))*$EPOCHS/3600,2) if os.path.exists(p) else 'unknown')")
echo "epochs $EPOCHS per arm; projected training hours $HOURS (+ evaluation)" | tee "$D1/budget.txt"
if [ "$HOURS" != unknown ] && python -c "import sys; sys.exit(0 if $HOURS > 7.0 else 1)" && [ "${FORCE:-0}" != 1 ]; then
  echo "STOP: projection exceeds the 8 GPU-hour budget (incl. evaluation). Use an A100, or rerun with FORCE=1 / EPOCHS=<n>."; exit 1
fi
echo "{\"epochs\": $EPOCHS, \"micro\": $MICRO, \"gpu\": \"$GPU\", \"projected_train_hours\": \"$HOURS\"}" > "$D1/run_meta.json"

echo "=== 3. training: A0, A1, then A2/A3 order by the epoch-15 rule"
train_arm A0 --epochs "$EPOCHS"; train_arm A1 --epochs "$EPOCHS"
ORDER=$(python - "$D1" <<'PY'
import json, sys
d1 = sys.argv[1]
s = {a: {r["epoch"]: r for r in map(json.loads, open(f"{d1}/{a}/selection_log.jsonl"))} for a in ("A0", "A1")}
e = 15 if 15 in s["A0"] and 15 in s["A1"] else max(set(s["A0"]) & set(s["A1"]))
print("A3 A2" if s["A1"][e]["source_val_lon_mae"] >= s["A0"][e]["source_val_lon_mae"] else "A2 A3")
PY
)
echo "order for the remaining arms: $ORDER" | tee -a "$D1/budget.txt"
for A in $ORDER; do train_arm $A --epochs "$EPOCHS"; done

echo "=== 4. evaluation + report"
python eval_d.py --d1 "$D1" --root "$ROOT" --source-val-file "$D1/source_val_files.txt" --pairs-train "$D1/pairs_train.csv" \
  --pairs-test2 "$D1/pairs_test2.csv" --split-json "$D1/source_split.json" --num-workers "$NW"
python report_d.py --d1 "$D1" > "$D1/REPORT_D1.md"; cat "$D1/REPORT_D1.md" | head -60
( cd "$REF" && sha256sum epoch_050.pth best.pth ) > "$D1/ckpt_sha256_after.txt"
diff "$D1/ckpt_sha256_before.txt" "$D1/ckpt_sha256_after.txt" && echo "round-1 checkpoints unchanged"
TGZ="$CVL_ROOT/$(basename "$D1")_results_$(date +%Y%m%d_%H%M).tgz"
tar czf "$TGZ" -C "$RUNS" --exclude='*.pth' "$(basename "$D1")"; echo "results (checkpoints stay in $D1): $TGZ"
