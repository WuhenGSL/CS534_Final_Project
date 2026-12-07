#!/usr/bin/env bash
# O1 round: OSM raster channels in the aerial branch. Arms O1 (RGB+OSM), O2 (OSM only), O3 (RGB+OSM + modality dropout);
# control A0 copied from d1_round1.
#   SMOKE=1 bash run_o.sh   OSM download + rasterisation + checks (full, reused later) + 20 steps per arm + eval on 200 samples
#   bash run_o.sh           full run (projected training > 5.5 h -> all arms stop at epoch 25, schedule unchanged)
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$BUNDLE_DIR"
REF="$RUNS/${REF_NAME:-geoflow_kitti_b0_bs80_seed42}"; D1="$RUNS/${D1_NAME:-d1_round1}"
O1="$RUNS/${O1_NAME:-o1_round1}"; SMOKE=${SMOKE:-0}; [ "$SMOKE" = 1 ] && O1="$RUNS/smoke_o1"
OSM_NFS="$KITTI_ROOT/osm"; CHK="$RUNS/${O1_NAME:-o1_round1}/osm_checks"
NW=${NUM_WORKERS:-$(( $(nproc) > 34 ? 32 : $(nproc) - 2 ))}
mkdir -p "$O1/code" "$CHK"; exec > >(tee -a "$O1/run_o.log") 2>&1
GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); echo "=== $(date) $GPU out $O1"
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
MICRO=${MICRO:-$([ "$MEM" -lt 30000 ] && echo 10 || echo 20)}
for f in "$D1/A0/DONE" "$D1/A0/selection.json" "$D1/A0/eval/selected/test2/per_sample.csv" "$D1/source_split.json" \
         "$D1/source_val_files.txt" "$D1/pairs_train.csv" "$D1/pairs_test2.csv"; do
  [ -e "$f" ] || { echo "missing D1 artefact $f -> stop"; exit 1; }
done
( cd "$REF" && sha256sum epoch_050.pth best.pth ) | tee "$O1/ckpt_sha256_before.txt"
( cd "$D1/A0" && sha256sum ep*.pth ) > "$O1/a0_ckpt_sha256_before.txt"
git -C "$GEOFLOW_DIR" diff > "$O1/official_code.diff"; [ ! -s "$O1/official_code.diff" ] || { echo "official code modified -> stop"; exit 1; }
cp osm_raster.py osm_dataset.py osm_model.py train_o.py eval_o.py anchor_diag.py report_o.py run_o.sh "$O1/code/"; cp -r vendor "$O1/code/"
python -c "import lxml, tqdm" 2>/dev/null || pip install -q lxml tqdm
python -c "import matplotlib" 2>/dev/null || pip install -q matplotlib
bash stage_data.sh; ROOT=$(data_root)

echo "=== 1. OSM download + rasterisation + checks (once; stored on the NFS next to the tiles)"
if [ ! -f "$OSM_NFS/DONE" ]; then
  python osm_raster.py --root "$ROOT" --osm-root "$OSM_NFS" --report-dir "$CHK" --workers "$NW" --road-extra "${OSM_ROAD_EXTRA:-}" --known-offroad-drives "${OSM_KNOWN_OFFROAD:-}" || { echo "OSM checks FAILED -> stop (see $CHK/checks_osm.json)"; exit 1; }
  touch "$OSM_NFS/DONE"
fi
python -c "import json,sys; c=json.load(open('$CHK/checks_osm.json')); sys.exit(0 if c['passed'] else 1)" || { echo "OSM checks failed -> stop"; exit 1; }
if [ "$ROOT" != "$KITTI_ROOT" ]; then rsync -a "$OSM_NFS"/ "$ROOT/osm"/; fi
OSM="$ROOT/osm"
COMMON=(--init "$REF/epoch_050.pth" --root "$ROOT" --osm-root "$OSM" --split-json "$D1/source_split.json"
        --source-val-file "$D1/source_val_files.txt" --micro "$MICRO" --num-workers "$NW" --epochs 30)
train_arm() { [ -f "$O1/$1/DONE" ] || python train_o.py --arm "$1" --run-dir "$O1/$1" "${COMMON[@]}" "${@:2}"; }

if [ "$SMOKE" = 1 ]; then
  for A in O1 O2 O3; do train_arm $A --max-steps 20 --eval-limit 200; done
  python eval_o.py --o1 "$O1" --d1 "$D1" --root "$ROOT" --osm-root "$OSM" --limit 200 --n-pairs 50 --num-workers "$NW"
  python anchor_diag.py --o1 "$O1" --root "$ROOT" --osm-root "$OSM"
  python report_o.py --o1 "$O1" --osm-checks "$CHK/checks_osm.json" > "$O1/REPORT_O1.md"
  python - "$O1" "$RUNS/${O1_NAME:-o1_round1}" <<'PY'
import json, sys, os
src, dst = sys.argv[1:3]; P = {}
for a in ("O1", "O2", "O3"):
    c = json.load(open(f"{src}/{a}/config.json")); t = [json.loads(l) for l in open(f"{src}/{a}/train_log.jsonl")][-1]
    P[a] = {"sec_per_step_steady": t["sec_per_step_steady"], "steps_per_epoch": c["steps_per_epoch"], "sec_per_epoch": t["sec_per_step_steady"] * c["steps_per_epoch"] + 25}
P["projection_hours_30ep"] = sum(v["sec_per_epoch"] for v in P.values()) * 30 / 3600
P["note"] = "steady-state steps 6-20 + 25 s/epoch worker restart; evaluation extra"
os.makedirs(dst, exist_ok=True); json.dump(P, open(f"{dst}/time_projection.json", "w"), indent=2); print(json.dumps(P, indent=1))
PY
  echo "SMOKE OK"; exit 0
fi

STOP=${STOP_EPOCH:-30}
if [ -z "${STOP_EPOCH:-}" ] && [ -f "$O1/time_projection.json" ]; then
  STOP=$(python -c "import json;p=json.load(open('$O1/time_projection.json'));print(25 if p['projection_hours_30ep']>5.5 else 30)")
fi
echo "{\"stop_epoch\": $STOP, \"schedule_epochs\": 30, \"micro\": $MICRO, \"gpu\": \"$GPU\", \"rule\": \"projected training > 5.5 h -> all arms stop at 25 (A0 compared at its selected epoch 25; same LR history)\"}" | tee "$O1/run_meta.json"
for A in O1 O2 O3; do train_arm $A --stop-epoch "$STOP"; done
python eval_o.py --o1 "$O1" --d1 "$D1" --root "$ROOT" --osm-root "$OSM" --num-workers "$NW"
python anchor_diag.py --o1 "$O1" --root "$ROOT" --osm-root "$OSM"
python report_o.py --o1 "$O1" --osm-checks "$CHK/checks_osm.json" > "$O1/REPORT_O1.md"; head -50 "$O1/REPORT_O1.md"
( cd "$REF" && sha256sum epoch_050.pth best.pth ) > "$O1/ckpt_sha256_after.txt"; diff "$O1/ckpt_sha256_before.txt" "$O1/ckpt_sha256_after.txt"
( cd "$D1/A0" && sha256sum ep*.pth ) > "$O1/a0_ckpt_sha256_after.txt"; diff "$O1/a0_ckpt_sha256_before.txt" "$O1/a0_ckpt_sha256_after.txt"
echo "checkpoints unchanged"
TGZ="$CVL_ROOT/$(basename "$O1")_results_$(date +%Y%m%d_%H%M).tgz"
tar czf "$TGZ" -C "$RUNS" --exclude='*.pth' "$(basename "$O1")"; echo "results: $TGZ"
