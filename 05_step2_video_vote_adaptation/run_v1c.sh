#!/usr/bin/env bash
# Round V1c (axis-decoupled distribution student inside the V1b pipeline; Colab). Idempotent: re-running after any
# interruption continues where it stopped.
#   SMOKE=1 bash run_v1c.sh   prep from V1b smoke outputs, checks, kill/resume test (axis student), throughput A and C,
#                             stage A' (tiny), B', 2 short rounds of P1-H and P1 + EM, evaluation, report, projection
#   bash run_v1c.sh           full round (requires a passed V1c smoke budget gate)
# Order (prompt §5): A' (gate) -> B' -> P1-H -> P1.   Exit codes: 0 done, 2 failed check, 3 budget gate, 4 GPU too small,
# 5 file missing, 10 stage-A' gate failed or stage-B' gate failed (report with the diagnosis is written).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./env.sh >&2
export SMOKE="${SMOKE:-0}"
export V_ROUND=v1cq_round1      # V1c-A (q-conditioned heads); v1c_round1 = absolute variant (failed gate)
export V1C_COND=1
ROUND_DIR="$RUNS/$V_ROUND"
MODE=$([ "$SMOKE" = 1 ] && echo smoke || echo full)
OUT="$ROUND_DIR/$MODE"; export V_LOCAL=/content/v1_local; LOCAL="$V_LOCAL/$MODE"     # caches shared with V1-main / V1b
LOCAL_LOG="${V1C_LOCAL_LOG:-/content/run_v1c_local.log}"
mkdir -p "$OUT" "$LOCAL"
say() { echo "[V1] $(date +%H:%M:%S) $*"; }
V1BOUT="$RUNS/v1b_round1/$MODE"
[ -d "$V1BOUT/stageC/P1C0" ] || { say "CHECK FAILED [v1b_outputs]: $V1BOUT/stageC/P1C0 missing (V1b $MODE outputs needed)"; exit 5; }

# ---------------------------------------------------------------- parameters (persisted on Drive)
PARAMS="$ROUND_DIR/run_params.env"
if [ ! -f "$PARAMS" ]; then
  grep -E '^(BEST_CKPT|A1_CKPT|O2_CKPT)=' "$RUNS/v1_round1/run_params.env" > "$PARAMS.tmp"
  printf 'EPOCHS_PER_ROUND=6\nROUNDS=6\nEPOCHS_A=20\nA_TRIES=1\nHEADS_LR_WARM=1e-3\nBUDGET_GPU_H=13\nBUDGET_CAP_H=16\nSKIP_P1=0\n' >> "$PARAMS.tmp"
  mv "$PARAMS.tmp" "$PARAMS"
fi
set -a; source "$PARAMS"; set +a
say "params: $(tr '\n' ' ' < "$PARAMS")"

# ---------------------------------------------------------------- CPU / GPU allocation (12 vCPU A100 VM)
NPROC=$(nproc)
export CACHE_PROCS=${CACHE_PROCS:-$NPROC}                               # cache build / verification: every vCPU (GPU idle)
export STAT_PROCS=${STAT_PROCS:-$NPROC}                                 # fusion per drive / CPU checks
export TRAIN_WORKERS=${TRAIN_WORKERS:-$(( NPROC > 4 ? NPROC - 2 : 1 ))} # training loader; 1 main + 1 heartbeat/sync
export INFER_WORKERS=${INFER_WORKERS:-4}                                # memmap slicing only (GPU-bound inference)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi -L >/dev/null 2>&1 || { say "no GPU runtime: Runtime > Change runtime type > A100"; exit 4; }
say "kit: $(cat VERSION_V1.txt 2>/dev/null || echo 'VERSION_V1.txt missing')"
say "mode=$MODE nproc=$NPROC gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) cache=$CACHE_PROCS fusion=$STAT_PROCS train_workers=$TRAIN_WORKERS infer_workers=$INFER_WORKERS"

# ---------------------------------------------------------------- log sync to Drive every 5 min, invariants, imports
sync_log() { [ -f "$LOCAL_LOG" ] && cp "$LOCAL_LOG" "$OUT/run.log.tmp" && mv "$OUT/run.log.tmp" "$OUT/run.log" || true; }
( while sleep 300; do sync_log; done ) & SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true; sync_log; sync' EXIT
python -c "from v_common import record_session; record_session('$MODE')" >&2
( cd "$GEOFLOW_DIR" && git diff --stat ) > "$OUT/geoflow_git_diff.txt"
[ -s "$OUT/geoflow_git_diff.txt" ] && { say "CHECK FAILED [geoflow_clean]: official code modified"; exit 2; }
python - <<'PY' || { say "CHECK FAILED [imports]: see the traceback above"; exit 2; }
import importlib, sys
for m in ("torch", "kitti.models", "dense_head", "osm_model", "pairs", "train_d", "eval_d", "anchor_diag", "v_common", "v_frames",
          "v_cache", "aniso_head", "axis_head", "axis_infer", "teachers_infer", "fuse_trajectory", "curriculum", "stage_b", "train_v",
          "eval_v", "v_checks", "v_budget", "v1c_prep", "v1c_fuse", "v1c_stage", "v1c_stageA", "v1c_checks", "v1c_eval", "report_v1c",
          "v1c_budget", "gpu_aug"):
    importlib.import_module(m)
import torch
assert torch.cuda.is_available()
print("[V1] imports ok", file=sys.stderr)
PY
if [ "$MODE" = full ]; then
  python -c "import json,sys; g=json.load(open('$ROUND_DIR/smoke/budget_gate.json')); sys.exit(0 if g['pass'] else 3)" \
    || { say "smoke budget gate missing or failed: run SMOKE=1 first (cell 4)"; exit 3; }
fi
hash_of() { cat "$@" 2>/dev/null | sha256sum | cut -c1-16; }
# stage NAME "files that define it" cmd...  -> skipped when its DONE marker holds the same hash (hashes chained)
PREV_H=""
stage() {
  local name=$1 files=$2; shift 2
  local h; h=$( { hash_of $files "$PARAMS"; echo "$PREV_H"; } | sha256sum | cut -c1-16)
  PREV_H="$h"
  if [ -f "$OUT/stage_$name.DONE" ] && [ "$(cat "$OUT/stage_$name.DONE")" = "$h" ]; then say "stage $name: done"; return 0; fi
  [ "$MODE" = full ] && { python v1c_budget.py check "$name" || exit 3; }
  say "stage $name: start"; python v_budget.py mark "$name" start
  local rc=0; "$@" || rc=$?
  if [ $rc != 0 ]; then say "stage $name: exit $rc"; return $rc; fi
  python v_budget.py mark "$name" end
  echo "$h" > "$OUT/stage_$name.DONE.tmp" && mv "$OUT/stage_$name.DONE.tmp" "$OUT/stage_$name.DONE"
  sync_log; sync; say "stage $name: done"
}
local_stage() { local name=$1; shift; say "stage $name: run / verify local cache"; python v_budget.py mark "$name" start; "$@" || return $?; python v_budget.py mark "$name" end; sync_log; }
group() { python v_budget.py mark "$1" "$2"; }      # budget component marks (A0, Ap, P1H, P1, checks)
diag_stop() { say "$1"; python report_v1c.py || true; sync_log; exit 10; }

# ================================================================= CPU: copy + verify V1b artefacts, hold-out, schedule
stage prep "v1c_prep.py v1c_fuse.py" python v1c_prep.py
V1B_STUDENT=$(python -c "import json;print(json.load(open('$OUT/schedule.json'))['v1b_student']['ckpt'])")
[ -f "$OUT/ckpt_sha256_before.txt" ] || sha256sum "$BEST_CKPT" "$A1_CKPT" "$O2_CKPT" "$V1B_STUDENT" > "$OUT/ckpt_sha256_before.txt"
# ================================================================= CPU: local caches (verified; no OSM: teacher (c) reused)
local_stage caches python v_cache.py --nproc "$CACHE_PROCS" --only ground,tile,crop
PREV_H="$PREV_H$(hash_of v_cache.py)"
python v_checks.py micro || { rc=$?; [ $rc = 4 ] && exit 4; exit 2; }
export MICRO=$(python -c "import json;print(json.load(open('$ROUND_DIR/micro.json'))['micro'])")
# ================================================================= checks: head init / engine (GPU), V1b leak tests (CPU)
group checks start
stage checks_init "v1c_checks.py axis_head.py axis_infer.py teachers_infer.py" python v1c_checks.py init
stage checks_fusion "v_checks.py stage_b.py fuse_trajectory.py curriculum.py" python v_checks.py fusion
group checks end

COMMON="--kind axis --no-stop-rule --sel-splits sval,test1,test2"
SMK=""; [ "$MODE" = smoke ] && SMK="--eval-limit 200"
if [ "$MODE" = smoke ]; then
  RT_HASH=$(hash_of train_v.py gpu_aug.py axis_head.py axis_infer.py v_cache.py)
  if [ "$(python -c "import json;print(json.load(open('$OUT/resume_test.json')).get('hash',''))" 2>/dev/null)" != "$RT_HASH" ]; then
    SC="$OUT/resume"; rm -rf "$SC/R1" "$SC/R2" "$SC/K"
    RA="--stage A $COMMON --init $BEST_CKPT --epochs 3 --max-steps 20 --eval-limit 40 --sel-splits sval"
    for R in R1 R2; do python train_v.py $RA --run-dir "$SC/$R"; done
    set +e; KILL_AT_STEP=7 python train_v.py $RA --run-dir "$SC/K"; rc=$?; set -e
    [ $rc = 75 ] || { say "CHECK FAILED [kill_test]: expected exit 75, got $rc"; exit 2; }
    python train_v.py $RA --run-dir "$SC/K"
    python - "$SC" "$OUT/resume_test.json" "$RT_HASH" <<'PY' || { say "CHECK FAILED [resume_test]"; exit 2; }
import json, sys
from v_common import atomic_write_json
sa, outp, rth = sys.argv[1:4]
H = {r: json.load(open(f"{sa}/{r}/digests.json")) for r in ("R1", "R2", "K")}
d_ok = [h["digest"] for h in H["R1"]] == [h["digest"] for h in H["K"]] == [h["digest"] for h in H["R2"]]
L = {r: [h["loss_sum_last_micro"] for h in H[r]] for r in H}
rel = lambda a, b: max(abs(x - y) / max(abs(x), 1e-9) for x, y in zip(a, b))
rep, kil = rel(L["R1"], L["R2"]), rel(L["R1"], L["K"])
ok = d_ok and len(L["K"]) == 20 and kil <= max(2 * rep, 1e-3)
res = {"pass": ok, "hash": rth, "setting": "axis student, stage A", "digests_identical": d_ok, "steps": len(L["K"]),
       "replicate_drift": rep, "resumed_drift": kil}
atomic_write_json(outp, res); print("[V1] resume test", res, file=sys.stderr); sys.exit(0 if ok else 1)
PY
  fi
  rm -rf "$OUT/stageA/tp"; python train_v.py --stage A $COMMON --mode tp --run-dir "$OUT/stageA/tp" --init "$BEST_CKPT" --epochs 20
fi

# ================================================================= GPU: stage A' (heads-only warm-up + end-to-end) and gate
DEC="$OUT/stageA/decision_v1c.json"
for TRY in $(seq 1 "${A_TRIES:-1}"); do
  TD="$OUT/stageA/try$TRY"
  if [ $TRY = 1 ]; then LRH=1e-4; BIN=0.5; else LRH=3e-4; BIN=1.0; fi
  if [ "$MODE" = smoke ]; then S0="--epochs 1 --ckpt-every 1 --max-steps 10 $SMK"; S1="--epochs 2 --ckpt-every 1 --max-steps 20 $SMK"
  else S0="--epochs 2 --ckpt-every 1"; S1="--epochs ${EPOCHS_A:-20} --ckpt-every 2"; fi
  group A0 start
  stage "A0_try$TRY" "train_v.py axis_head.py axis_infer.py gpu_aug.py" \
    python train_v.py --stage A $COMMON --init "$BEST_CKPT" --freeze-backbone --lr-head "${HEADS_LR_WARM:-1e-3}" --bin-m $BIN $S0 --run-dir "$TD/A0"
  group A0 end
  A0LAST=$(ls "$TD"/A0/ep*.pth | sort | tail -1)
  group Ap start
  stage "Ap_try$TRY" "train_v.py axis_head.py axis_infer.py gpu_aug.py $A0LAST" \
    python train_v.py --stage A $COMMON --init "$A0LAST" --lr-head $LRH --lr-rest 1e-5 $S1 --run-dir "$TD/Ap"
  group Ap end
  rc=0; stage "decide_try$TRY" "v1c_stageA.py" python v1c_stageA.py decide --try-dir "$TD" || rc=$?
  [ $rc = 0 ] && break
  [ $rc = 10 ] || { say "stage A' decision: exit $rc"; exit 2; }
  if [ $TRY -lt "${A_TRIES:-1}" ]; then say "stage A' gate failed on try $TRY -> retry: heads lr 3e-4, 1 m bins"; rm -f "$DEC"
  else diag_stop "stage A' gate failed: stop after stage A' (per-checkpoint tables + diagnosis in REPORT_V1C.md)"; fi
done
[ -f "$DEC" ] || { say "CHECK FAILED [stageA_decision]: $DEC missing"; exit 2; }
START=$(python -c "import json;print(json.load(open('$DEC'))['start_ckpt'])")
say "stage C' start: $START"

# ================================================================= B': teacher (a) re-inferred, fusion P1 / P1-H, gate, curricula
IG=""; [ "$MODE" = smoke ] && IG="--ignore-gate"
rc=0; stage Bp "v1c_stage.py v1c_fuse.py stage_b.py fuse_trajectory.py curriculum.py axis_infer.py $DEC" python v1c_stage.py fuse $IG || rc=$?
[ $rc = 10 ] && diag_stop "stage B' gate failed: stop (diagnosis in stageB/gate.json, REPORT_V1C.md)"
[ $rc = 0 ] || exit $rc
stage checks_holdout "v1c_checks.py v1c_fuse.py" python v1c_checks.py holdout
stage checks_dataset "train_v.py gpu_aug.py v_cache.py v_checks.py" python v_checks.py dataset
if [ "$MODE" = smoke ]; then
  rm -rf "$OUT/stageC/tp"
  python train_v.py --stage C $COMMON --mode tp --run-dir "$OUT/stageC/tp" --protocol P1H --round 3 --active-round 3 --init "$START" \
    --curriculum "$OUT/stageC/P1H/curriculum_r0.npz" --exclude-keys "$OUT/stageC/P1H/holdout_keys.txt" --epochs 20
fi

# ================================================================= GPU: stage C' (P1-H first, then P1) + EM after every round
FI=(0 1 2 3 3 3)
NR=${ROUNDS:-6}; [ "$MODE" = smoke ] && NR=2
PROTOS="P1H P1"; [ "${SKIP_P1:-0}" = 1 ] && PROTOS="P1H"
for P in $PROTOS; do
  group "$P" start
  INIT="$START"; EXCL=""; [ "$P" = P1H ] && EXCL="--exclude-keys $OUT/stageC/P1H/holdout_keys.txt"
  for R in $(seq 0 $((NR - 1))); do
    RD="$OUT/stageC/$P/r$R"
    if [ "$MODE" = smoke ]; then SCH="--epochs 2 --ckpt-every 1 --max-steps 20 $SMK"; else SCH="--epochs ${EPOCHS_PER_ROUND:-6} --ckpt-every 2"; fi
    stage "C_${P}_r$R" "train_v.py gpu_aug.py axis_head.py axis_infer.py $OUT/stageC/$P/curriculum_r$R.npz" \
      python train_v.py --stage C $COMMON --protocol "$P" --round "$R" --active-round "${FI[$R]}" --run-dir "$RD" --init "$INIT" \
        --curriculum "$OUT/stageC/$P/curriculum_r$R.npz" --lr-rest 1e-5 --lr-head 1e-4 $SCH $EXCL
    LAST=$(ls "$RD"/ep*.pth | sort | tail -1)
    stage "EM_${P}_r$R" "v1c_stage.py v1c_fuse.py stage_b.py fuse_trajectory.py curriculum.py $LAST" \
      python v1c_stage.py em --protocol "$P" --round "$R" --ckpt "$LAST"
    INIT="$LAST"
  done
  group "$P" end
done

# ================================================================= checks after training, evaluation, report
stage checks_runs "v1c_checks.py" python v1c_checks.py runs
stage final "v1c_eval.py eval_v.py axis_infer.py" python v1c_eval.py
stage report "report_v1c.py report_v.py" python report_v1c.py
if [ "$MODE" = smoke ]; then
  python v1c_budget.py project || { rc=$?; say "smoke budget gate: exit $rc (see $OUT/budget_gate.json)"; exit $rc; }
  say "SMOKE PASSED: full round can start (SMOKE=0 bash run_v1c.sh)"; exit 0
fi
sha256sum "$BEST_CKPT" "$A1_CKPT" "$O2_CKPT" "$V1B_STUDENT" > "$OUT/ckpt_sha256_after.txt"
cmp -s <(cut -d' ' -f1 "$OUT/ckpt_sha256_before.txt") <(cut -d' ' -f1 "$OUT/ckpt_sha256_after.txt") \
  || { say "CHECK FAILED [ckpts_unchanged]"; exit 2; }
( cd "$GEOFLOW_DIR" && git diff --stat ) > "$OUT/geoflow_git_diff_after.txt"; [ -s "$OUT/geoflow_git_diff_after.txt" ] && { say "official code modified"; exit 2; }
sync_log; sync
TS=$(date +%Y%m%d_%H%M%S)
tar --exclude='*.pth' --exclude='*.pt' -czf "$CVL_ROOT/v1c_results_$TS.tgz" -C "$ROUND_DIR" "$MODE"
say "results archive: $CVL_ROOT/v1c_results_$TS.tgz"
