#!/usr/bin/env bash
# Round V1-main entry script (Colab). Idempotent: re-running after any interruption continues where it stopped.
#   SMOKE=1 bash run_v.sh   checks, kill/resume test, throughput, 20-step stage A / C, stage B on 2 drives, eval on the
#                           smoke frames, budget projection (exit 3 if over the cap)
#   bash run_v.sh           full round (requires a passed smoke budget gate)
# Exit codes: 0 done (or stopped by the stage-B gate with the diagnostic report), 2 failed check, 3 budget gate,
#             4 GPU too small for the recorded micro-batch, 5 file missing.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./env.sh >&2
export SMOKE="${SMOKE:-0}"
ROUND_DIR="$RUNS/v1_round1"
MODE=$([ "$SMOKE" = 1 ] && echo smoke || echo full)
OUT="$ROUND_DIR/$MODE"; export V_LOCAL=/content/v1_local; LOCAL="$V_LOCAL/$MODE"
LOCAL_LOG="${V1_LOCAL_LOG:-/content/run_v1_local.log}"
mkdir -p "$OUT" "$LOCAL"
say() { echo "[V1] $(date +%H:%M:%S) $*"; }

# ---------------------------------------------------------------- parameters (persisted on Drive, §5)
PARAMS="$ROUND_DIR/run_params.env"
if [ ! -f "$PARAMS" ]; then
  python - "$PARAMS" <<'PY' || { say "CHECK FAILED [ckpts]: cannot resolve the reused checkpoints (see above)"; exit 2; }
import json, os, sys
runs, root = os.environ["RUNS"], os.environ["CVL_ROOT"]
def fix(p):
    for old in ("/home/ubuntu/CVL", "/lambda/nfs/CVL"):
        if p.startswith(old):
            p = root + p[len(old):]
    return p
def sel(d):
    s = json.load(open(os.path.join(d, "selection.json")))["selected"]
    c = [fix(s["ckpt"]), os.path.join(d, os.path.basename(s["ckpt"]))]
    hit = next((x for x in c if os.path.isfile(x)), None)
    print(f"[V1] {d}: selected epoch {s.get('epoch')} -> {hit} (tried {c})", file=sys.stderr)
    if not hit:
        sys.exit(1)
    return hit
best = os.path.join(runs, "geoflow_kitti_b0_bs80_seed42", "best.pth")
if not os.path.isfile(best):
    print(f"[V1] best.pth missing at {best}", file=sys.stderr); sys.exit(1)
a1 = sel(os.path.join(runs, "d1_round1", "A1")); o2 = sel(os.path.join(runs, "o1_round1", "O2"))
open(sys.argv[1] + ".tmp", "w").write(f"BEST_CKPT={best}\nA1_CKPT={a1}\nO2_CKPT={o2}\nEPOCHS_A=10\nEPOCHS_PER_ROUND=6\n"
                                      "BUDGET_GPU_H=11\nBUDGET_CAP_H=14\nSKIP_P1=0\n")
os.replace(sys.argv[1] + ".tmp", sys.argv[1])
PY
fi
set -a; source "$PARAMS"; set +a
say "params: $(tr '\n' ' ' < "$PARAMS")"

# ---------------------------------------------------------------- CPU / GPU allocation (12 vCPU A100 VM)
NPROC=$(nproc)
export CACHE_PROCS=${CACHE_PROCS:-$NPROC}                               # cache build: every vCPU (GPU idle)
export STAT_PROCS=${STAT_PROCS:-$NPROC}                                 # fusion per drive / checks: CPU-only stages
export TRAIN_WORKERS=${TRAIN_WORKERS:-$(( NPROC > 4 ? NPROC - 2 : 1 ))} # training loader; 1 main + 1 heartbeat/sync
export INFER_WORKERS=${INFER_WORKERS:-4}                                # memmap slicing only (GPU-bound inference)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi -L >/dev/null 2>&1 || { say "no GPU runtime: Runtime > Change runtime type > A100"; exit 4; }
say "kit: $(cat VERSION_V1.txt 2>/dev/null || echo 'VERSION_V1.txt missing')"
say "mode=$MODE nproc=$NPROC gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) cache=$CACHE_PROCS fusion=$STAT_PROCS train_workers=$TRAIN_WORKERS infer_workers=$INFER_WORKERS"

# ---------------------------------------------------------------- log sync to Drive every 5 min (§4.4)
sync_log() { [ -f "$LOCAL_LOG" ] && cp "$LOCAL_LOG" "$OUT/run.log.tmp" && mv "$OUT/run.log.tmp" "$OUT/run.log" || true; }
( while sleep 300; do sync_log; done ) & SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true; sync_log; sync' EXIT

# ---------------------------------------------------------------- invariants + import self-test
python -c "from v_common import record_session; record_session('$MODE')" >&2
( cd "$GEOFLOW_DIR" && git diff --stat ) > "$OUT/geoflow_git_diff.txt"
[ -s "$OUT/geoflow_git_diff.txt" ] && { say "CHECK FAILED [geoflow_clean]: official code modified"; exit 2; }
[ -f "$OUT/ckpt_sha256_before.txt" ] || sha256sum "$BEST_CKPT" "$A1_CKPT" "$O2_CKPT" > "$OUT/ckpt_sha256_before.txt"
python - <<'PY' || { say "CHECK FAILED [imports]: see the traceback above"; exit 2; }
import importlib, sys
for m in ("torch", "torchvision", "timm", "PIL", "matplotlib", "kitti.models", "kitti.data", "kitti.losses", "kitti.utils",
          "dense_head", "osm_model", "osm_dataset", "pairs", "train_d", "eval_d", "anchor_diag", "calib_common",
          "v_common", "v_frames", "v_cache", "v_units", "aniso_head", "teachers_infer", "fuse_trajectory", "curriculum",
          "stage_b", "train_v", "eval_v", "v_checks", "v_specs", "v_budget", "report_v"):
    importlib.import_module(m)
import torch
assert torch.cuda.is_available()
print("[V1] imports ok, torch", torch.__version__, file=sys.stderr)
PY

if [ "$MODE" = full ]; then
  python -c "import json,sys; g=json.load(open('$ROUND_DIR/smoke/budget_gate.json')); sys.exit(0 if g['pass'] else 3)" \
    || { say "smoke budget gate missing or failed: run SMOKE=1 first (cell 4)"; exit 3; }
fi
hash_of() { cat "$@" 2>/dev/null | sha256sum | cut -c1-16; }
# stage NAME "files that define it" cmd...  -> skipped when its DONE marker holds the same hash
# Stage hashes are chained (each includes the previous stage's hash), so any upstream change re-runs everything after it.
PREV_H=""
stage() {
  local name=$1 files=$2; shift 2
  local h; h=$( { hash_of $files "$PARAMS"; echo "$PREV_H"; } | sha256sum | cut -c1-16)
  PREV_H="$h"
  if [ -f "$OUT/stage_$name.DONE" ] && [ "$(cat "$OUT/stage_$name.DONE")" = "$h" ]; then say "stage $name: done"; return 0; fi
  [ "$MODE" = full ] && { python v_budget.py check "$name" || exit 3; }
  say "stage $name: start"; python v_budget.py mark "$name" start
  local rc=0; "$@" || rc=$?
  if [ $rc != 0 ]; then say "stage $name: exit $rc"; return $rc; fi
  python v_budget.py mark "$name" end
  echo "$h" > "$OUT/stage_$name.DONE.tmp" && mv "$OUT/stage_$name.DONE.tmp" "$OUT/stage_$name.DONE"
  sync_log; sync; say "stage $name: done"
}
# local caches live on the VM disk: always run (the script verifies digests and skips in seconds)
local_stage() { local name=$1; shift; say "stage $name: run / verify local cache"; python v_budget.py mark "$name" start; "$@" || return $?; python v_budget.py mark "$name" end; sync_log; }

COMMON="v_common.py v_frames.py"
# ================================================================= CPU: frames, priors, odometry, geometry checks
stage frames "$COMMON" python v_frames.py
# ================================================================= CPU (every vCPU): Tier-0 / Tier-1 exact caches
local_stage caches python v_cache.py --nproc "$CACHE_PROCS"
PREV_H="$PREV_H$(hash_of v_cache.py)"
# ================================================================= GPU: micro-batch probe, head / engine checks
python v_checks.py micro || { rc=$?; [ $rc = 4 ] && exit 4; exit 2; }
export MICRO=$(python -c "import json;print(json.load(open('$ROUND_DIR/micro.json'))['micro'])")
say "micro-batch $MICRO"
stage checks_head "aniso_head.py teachers_infer.py v_checks.py $COMMON" python v_checks.py head
stage checks_dataset "train_v.py gpu_aug.py v_cache.py v_checks.py $COMMON" python v_checks.py dataset

# ================================================================= GPU: stage A (10 loader workers feed the GPU)
SA="$OUT/stageA"
if [ "$MODE" = smoke ]; then
  RT_HASH=$(hash_of train_v.py gpu_aug.py aniso_head.py v_cache.py)
  if [ "$(python -c "import json;print(json.load(open('$OUT/resume_test.json')).get('hash',''))" 2>/dev/null)" != "$RT_HASH" ]; then
    rm -rf "$SA/R1" "$SA/R2" "$SA/K"
    for R in R1 R2; do python train_v.py --stage A --run-dir "$SA/$R" --epochs 3 --max-steps 20 --eval-limit 40; done
    set +e; KILL_AT_STEP=7 python train_v.py --stage A --run-dir "$SA/K" --epochs 3 --max-steps 20 --eval-limit 40; rc=$?; set -e
    [ $rc = 75 ] || { say "CHECK FAILED [kill_test]: expected exit 75, got $rc"; exit 2; }
    python train_v.py --stage A --run-dir "$SA/K" --epochs 3 --max-steps 20 --eval-limit 40
    python - "$SA" "$OUT/resume_test.json" "$RT_HASH" <<'PY' || { say "CHECK FAILED [resume_test]"; exit 2; }
import json, sys
from v_common import atomic_write_json
sa, outp, rth = sys.argv[1:4]
H = {r: json.load(open(f"{sa}/{r}/digests.json")) for r in ("R1", "R2", "K")}
d_ok = [h["digest"] for h in H["R1"]] == [h["digest"] for h in H["K"]] == [h["digest"] for h in H["R2"]]
L = {r: [h["loss_sum_last_micro"] for h in H[r]] for r in H}
rel = lambda a, b: max(abs(x - y) / max(abs(x), 1e-9) for x, y in zip(a, b))
rep, kil = rel(L["R1"], L["R2"]), rel(L["R1"], L["K"])
ok = d_ok and len(L["K"]) == 20 and kil <= max(2 * rep, 1e-3)
res = {"pass": ok, "hash": rth, "digests_identical": d_ok, "steps": len(L["K"]), "replicate_drift": rep, "resumed_drift": kil,
       "rule": "resumed drift <= max(2 x replicate drift, 1e-3) and identical data digests"}
atomic_write_json(outp, res); print("[V1] resume test", res, file=sys.stderr); sys.exit(0 if ok else 1)
PY
  fi
  rm -rf "$SA/tp"; python train_v.py --stage A --mode tp --run-dir "$SA/tp" --epochs 20
  stage stageA "train_v.py gpu_aug.py aniso_head.py" python train_v.py --stage A --run-dir "$SA/run" --epochs 2 --max-steps 20 --eval-limit 80
else
  stage stageA "train_v.py gpu_aug.py aniso_head.py" python train_v.py --stage A --run-dir "$SA/run" --epochs "$EPOCHS_A"
fi
stage stageA_eval "eval_v.py teachers_infer.py" python eval_v.py stageA

# ================================================================= GPU: teachers (one pass per split) | CPU: fusion
stage teachers "teachers_infer.py v_specs.py $OUT/stageA/decision.json" python teachers_infer.py --tag teachers
set +e
stage stageB "stage_b.py fuse_trajectory.py curriculum.py" python stage_b.py fuse $([ "$MODE" = smoke ] && echo --ignore-gate)
rc=$?; set -e
if [ $rc = 10 ]; then
  say "GATE FAILED -> round ends after stage B with the diagnostic report (prompt §3.4)"
  python report_v.py --gate-only
  TS=$(date +%Y%m%d_%H%M%S); tar --exclude='*.pth' --exclude='*.pt' -czf "$CVL_ROOT/v1_results_$TS.tgz" -C "$ROUND_DIR" "$MODE"
  say "results archive: $CVL_ROOT/v1_results_$TS.tgz"; exit 0
fi
[ $rc = 0 ] || exit $rc
stage checks_fusion "v_checks.py stage_b.py fuse_trajectory.py curriculum.py" python v_checks.py fusion
stage checks_curricula "v_checks.py curriculum.py" python v_checks.py curricula
stage checks_target_items "train_v.py gpu_aug.py v_checks.py" python v_checks.py dataset

# ================================================================= GPU: stage C (P1, P2A, P2B), 4 rounds each + EM
KIND=$(python -c "import json;print('aniso' if json.load(open('$OUT/stageA/decision.json'))['use_aniso_head'] else 'orig')")
INIT0=$(python -c "import json,os;d=json.load(open('$OUT/stageA/decision.json'));print(d['selected_ckpt'] if d['use_aniso_head'] else os.environ['BEST_CKPT'])")
PROTOS="P1 P2A P2B"; [ "${SKIP_P1:-0}" = 1 ] && PROTOS="P2A P2B"
EPR=${EPOCHS_PER_ROUND:-6}
if [ "$MODE" = smoke ]; then
  rm -rf "$OUT/stageC/tp"; python train_v.py --stage C --mode tp --run-dir "$OUT/stageC/tp" --protocol P1 --round 3 --kind "$KIND" --init "$INIT0" \
    --curriculum "$OUT/stageC/P1/curriculum_r0.npz" --epochs 20
fi
for P in $PROTOS; do
  [ -f "$OUT/stageC/$P/curriculum_r0.npz" ] || { say "protocol $P: no target frames in this mode -> skipped"; continue; }
  python v_budget.py mark "$P" start
  INIT="$INIT0"
  NR=4; [ "$MODE" = smoke ] && NR=1
  for R in $(seq 0 $((NR - 1))); do
    RD="$OUT/stageC/$P/r$R"
    EXTRA=(--epochs "$EPR" --ckpt-every 2 --sel-splits sval,test1 --stop-ref "$OUT/stageA/stop_ref.json")
    # smoke: full smoke splits for selection (the stop rule compares with stop_ref.json, computed on the same frames)
    [ "$MODE" = smoke ] && EXTRA=(--epochs 2 --ckpt-every 1 --max-steps $([ "$P" = P1 ] && echo 20 || echo 10) --sel-splits sval,test1 --stop-ref "$OUT/stageA/stop_ref.json")
    stage "C_${P}_r$R" "train_v.py gpu_aug.py aniso_head.py $OUT/stageC/$P/curriculum_r$R.npz" \
      python train_v.py --stage C --protocol "$P" --round "$R" --run-dir "$RD" --kind "$KIND" --init "$INIT" \
        --curriculum "$OUT/stageC/$P/curriculum_r$R.npz" "${EXTRA[@]}"
    LAST=$(ls "$RD"/ep*.pth | sort | tail -1)
    stage "EM_${P}_r$R" "stage_b.py fuse_trajectory.py curriculum.py $LAST" python stage_b.py em --protocol "$P" --round "$R" --ckpt "$LAST"
    STOP=$(python -c "import json;print(1 if (json.load(open('$RD/result.json')).get('stopped')) else 0)")
    [ "$STOP" = 1 ] && { say "$P: stop rule fired in round $R -> protocol ends (best earlier checkpoint is reported)"; break; }
    INIT="$LAST"
  done
  python v_budget.py mark "$P" end
done

# ================================================================= GPU: final evaluation | CPU: report
stage final "eval_v.py teachers_infer.py aniso_head.py" python eval_v.py final $([ "$MODE" = smoke ] && echo --n-pairs 40)
stage report "report_v.py" python report_v.py
if [ "$MODE" = smoke ]; then
  python v_budget.py project || { rc=$?; say "smoke budget gate: exit $rc (see $OUT/budget_gate.json)"; exit $rc; }
  say "SMOKE PASSED: full run can start (bash run_v.sh)"; exit 0
fi
sha256sum "$BEST_CKPT" "$A1_CKPT" "$O2_CKPT" > "$OUT/ckpt_sha256_after.txt"
cmp -s <(cut -d' ' -f1 "$OUT/ckpt_sha256_before.txt") <(cut -d' ' -f1 "$OUT/ckpt_sha256_after.txt") \
  || { say "CHECK FAILED [ckpts_unchanged]"; exit 2; }
( cd "$GEOFLOW_DIR" && git diff --stat ) > "$OUT/geoflow_git_diff_after.txt"; [ -s "$OUT/geoflow_git_diff_after.txt" ] && { say "official code modified"; exit 2; }
sync_log; sync
TS=$(date +%Y%m%d_%H%M%S)
tar --exclude='*.pth' --exclude='*.pt' -czf "$CVL_ROOT/v1_results_$TS.tgz" -C "$ROUND_DIR" "$MODE"
say "results archive: $CVL_ROOT/v1_results_$TS.tgz"
