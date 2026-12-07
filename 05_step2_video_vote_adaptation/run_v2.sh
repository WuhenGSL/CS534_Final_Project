#!/usr/bin/env bash
# Round V2 (Colab, L4 or A100): self-ensemble temporal self-teacher, no OSM / heatmap teacher, targets test1 + test2.
#   SMOKE=1 bash run_v2.sh    V1-main smoke frames (one drive per split), K = 2, 50 steps per round
#   bash run_v2.sh            full round (requires a finished smoke)
# Order: prep -> caches -> teacher prep (chains, hold-out) -> T0 (round-0 teacher; GATE) -> F (4 rounds, re-label
#        with its EMA after rounds 0-2) -> S (default: reuse the V1g no-teacher checkpoint) -> eval -> F-t1 (optional, own EMA re-labels) -> eval again
# Exit codes: 0 done, 2 failed check, 3 smoke missing / budget, 4 T0 gate failed (stop after T0), 5 file missing.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./env.sh >&2
export SMOKE="${SMOKE:-0}"
export V_ROUND="${V_ROUND:-v2_round1}"
ROUND_DIR="$RUNS/$V_ROUND"
MODE=$([ "$SMOKE" = 1 ] && echo smoke || echo full)
OUT="$ROUND_DIR/$MODE"; export V_LOCAL="${V_LOCAL:-/content/v1_local}"
LOCAL_LOG="${V2_LOCAL_LOG:-/content/run_v2_local.log}"
mkdir -p "$OUT/v2"
say() { echo "[V1] $(date +%H:%M:%S) $*"; }
[ -d "$RUNS/v1_round1/$MODE/stageA" ] || { say "CHECK FAILED [v1_outputs]: $RUNS/v1_round1/$MODE/stageA missing"; exit 5; }
PARAMS="$ROUND_DIR/run_params.env"
if [ ! -f "$PARAMS" ]; then
  grep -E '^BEST_CKPT=' "$RUNS/v1_round1/run_params.env" > "$PARAMS.tmp"
  printf 'K0=%s\nK_RELABEL=%s\nSTEPS_PER_ROUND=%s\nCKPT_PER_ROUND=%s\nRUN_FT1=%s\nEMA_DECAY=%s\nRUN_S=%s\n' "${K0:-8}" "${K_RELABEL:-4}" "${STEPS_PER_ROUND:-1000}" \
    "${CKPT_PER_ROUND:-2}" "${RUN_FT1:-1}" "${EMA_DECAY:-0.999}" "${RUN_S:-0}" >> "$PARAMS.tmp"; mv "$PARAMS.tmp" "$PARAMS"
fi
set -a; source "$PARAMS"; set +a
RUN_S="${RUN_S:-0}"
if [ "$MODE" = smoke ]; then K0=2; K_RELABEL=2; STEPS_PER_ROUND=50; CKPT_PER_ROUND=1; fi
NPROC=$(nproc)
export CACHE_PROCS=${CACHE_PROCS:-$NPROC} STAT_PROCS=${STAT_PROCS:-$NPROC} RENDER_WORKERS=${RENDER_WORKERS:-$(( NPROC > 2 ? NPROC - 1 : 1 ))}
export TRAIN_WORKERS=${TRAIN_WORKERS:-$(( NPROC > 4 ? NPROC - 2 : 1 ))} INFER_WORKERS=${INFER_WORKERS:-4}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi -L >/dev/null 2>&1 || { say "no GPU runtime"; exit 4; }
say "params: $(tr '\n' ' ' < "$PARAMS") (mode $MODE: K0=$K0 K_RELABEL=$K_RELABEL steps/round=$STEPS_PER_ROUND)"
say "kit: $(cut -c1-200 VERSION_V2.txt 2>/dev/null || echo missing)"
say "mode=$MODE nproc=$NPROC gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) ram=$(free -g | awk '/Mem:/{print $2}') GB"
sync_log() { [ -f "$LOCAL_LOG" ] && cp "$LOCAL_LOG" "$OUT/run.log.tmp" && mv "$OUT/run.log.tmp" "$OUT/run.log" || true; }
( while sleep 300; do sync_log; done ) & SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true; sync_log; sync' EXIT
python -c "from v_common import record_session; record_session('$MODE')" >&2
( cd "$GEOFLOW_DIR" && git diff --stat ) > "$OUT/geoflow_git_diff.txt"
[ -s "$OUT/geoflow_git_diff.txt" ] && { say "CHECK FAILED [geoflow_clean]"; exit 2; }
python - <<'PY' || { say "CHECK FAILED [imports]"; exit 2; }
import importlib, sys
for m in ("torch", "scipy.stats", "matplotlib", "kitti.models", "v_common", "v_frames", "v_cache", "aniso_head", "teachers_infer", "train_v",
          "train_v2", "train_srconly", "eval_v", "gpu_aug", "fuse_trajectory", "v1c_fuse", "v1d_lib", "v2s0_prep", "v2s0_rollouts",
          "v2s0b_votes", "v2_teacher", "v2_checks", "v2_eval"):
    importlib.import_module(m)
print("[V1] imports ok", file=sys.stderr)
PY
[ "$MODE" = full ] && { [ -f "$ROUND_DIR/smoke/stage_report.DONE" ] || { say "smoke not finished: run SMOKE=1 first"; exit 3; }; }
hash_of() { cat "$@" 2>/dev/null | sha256sum | cut -c1-16; }
PREV_H=""
stage() {
  local name=$1 files=$2; shift 2
  local h; h=$( { hash_of $files "$PARAMS"; echo "$PREV_H"; } | sha256sum | cut -c1-16); PREV_H="$h"
  if [ -f "$OUT/stage_$name.DONE" ] && [ "$(cat "$OUT/stage_$name.DONE")" = "$h" ]; then say "stage $name: done"; return 0; fi
  say "stage $name: start"; local t0=$(date +%s); local rc=0; "$@" || rc=$?
  [ $rc != 0 ] && { say "stage $name: exit $rc"; return $rc; }
  echo "$name $(( $(date +%s) - t0 ))" >> "$OUT/stage_times.txt"
  echo "$h" > "$OUT/stage_$name.DONE.tmp" && mv "$OUT/stage_$name.DONE.tmp" "$OUT/stage_$name.DONE"; sync_log; sync; say "stage $name: done"
}
lastck() { ls "$1"/ep*.pth | sort | tail -1; }

stage prep "v2s0_prep.py" python v2s0_prep.py
STAGEA=$(python -c "import json;print(json.load(open('$OUT/stageA/decision.json'))['selected_ckpt'])")
[ -f "$OUT/ckpt_sha256_before.txt" ] || sha256sum "$BEST_CKPT" "$STAGEA" > "$OUT/ckpt_sha256_before.txt"
say "stage caches: tile / ground / crop (Tier 0 / 1, verified)"; python v_cache.py --nproc "$CACHE_PROCS" --only ground,tile,crop
PREV_H="$PREV_H$(hash_of v_cache.py)"
python v_checks.py micro || { rc=$?; [ $rc = 4 ] && exit 4; exit 2; }
export MICRO=$(python -c "import json;print(json.load(open('$ROUND_DIR/micro.json'))['micro'])")
[ "$MICRO" = 20 ] || { say "CHECK FAILED [micro]: probe gave micro $MICRO; the C0 setting needs micro-batches of 20 (10 + 10) -> use an A100"; exit 2; }
stage teacher_prep "v2_teacher.py" python v2_teacher.py prep
stage checks_dataset "train_v.py gpu_aug.py v_cache.py v_checks.py" python v_checks.py dataset

V2D="$OUT/v2"; EXCL="--exclude-keys $V2D/holdout_keys.txt"
COMMON="--stage C --kind aniso --no-stop-rule --sel-splits test1,test2 --lr-rest 1e-5 --lr-head 1e-4 --source-stream global $EXCL \
  --steps-per-round $STEPS_PER_ROUND --ckpt-per-round $CKPT_PER_ROUND"
[ "$MODE" = smoke ] && COMMON="$COMMON --eval-limit 200"

teacher_round() {   # $1 round, $2 checkpoint, $3 K, $4 name ("" = F chain), $5 splits
  local R=$1 CK=$2 K=$3 NM=$4 SP=$5 TAG="r$1${4:+_$4}"
  stage "T_rollouts_$TAG" "v2_teacher.py v2s0_rollouts.py teachers_infer.py aniso_head.py $CK" \
    env V1_HIDE_GT=1 python v2_teacher.py rollouts --round "$R" --ckpt "$CK" --k "$K" --splits "$SP" --name "$NM" || return $?
  stage "T_labels_$TAG" "v2_teacher.py v2s0b_votes.py fuse_trajectory.py" env V1_HIDE_GT=1 python v2_teacher.py labels --round "$R" --splits "$SP" --name "$NM" || return $?
  if [ "$R" = 0 ] && [ -z "$NM" ]; then
    stage "T_labels_nohide_$TAG" "v2_teacher.py" python v2_teacher.py labels --round 0 --splits "$SP" --tag labels_nohide || return $?
  fi
  stage "T_checks_$TAG" "v2_checks.py" python v2_checks.py teacher "$R" "$NM" || return $?
  stage "T_diag_$TAG" "v2_teacher.py" python v2_teacher.py diag --round "$R" --name "$NM"
}

# ================================================================= T0: round-0 teacher (stage A, K0 rollouts) + gate
set +e; teacher_round 0 "$STAGEA" "$K0" "" "test1,test2"; rc=$?; set -e
if [ $rc = 4 ]; then say "T0 GATE FAILED: stopping after T0 (diagnostics in $V2D/teacher_r0/diag.json)"; python v2_eval.py --t0-only || true; exit 4; fi
[ $rc = 0 ] || exit $rc
stage T_curr_r0_F "v2_teacher.py" python v2_teacher.py curriculum --round 0 --arm F

# ================================================================= arm F: 4 rounds, EMA re-labels after rounds 0-2
arm_rounds() {   # $1 arm (F | Ft1), $2 teacher name ("" | Ft1), $3 splits
  local ARM=$1 NM=$2 SP=$3 INIT="$STAGEA" EMA_IN="$STAGEA"
  for R in 0 1 2 3; do
    local TD="$V2D/teacher${NM:+_$NM}_r$R"; [ "$R" = 0 ] && TD="$V2D/teacher_r0"
    local CUR="$TD/curriculum_${ARM}.npz"
    [ -f "$CUR" ] || stage "T_curr_r${R}_${ARM}" "v2_teacher.py" python v2_teacher.py curriculum --round "$R" --arm "$ARM" --name "$([ "$R" = 0 ] && echo "" || echo "$NM")"
    local RD="$V2D/stageC/$ARM/r$R"
    stage "C_${ARM}_r$R" "train_v2.py train_v.py gpu_aug.py aniso_head.py $CUR" \
      python train_v2.py $COMMON --round "$R" --active-round 0 --run-dir "$RD" --init "$INIT" --curriculum "$CUR" --ema-init "$EMA_IN" --ema-decay "$EMA_DECAY"
    INIT=$(lastck "$RD"); EMA_IN="$RD/ema.pth"
    if [ "$R" -lt 3 ]; then
      teacher_round $((R + 1)) "$EMA_IN" "$K_RELABEL" "$NM" "$SP"
      stage "T_curr_r$((R + 1))_${ARM}" "v2_teacher.py" python v2_teacher.py curriculum --round $((R + 1)) --arm "$ARM" --name "$NM"
    fi
  done
}
arm_rounds F "" "test1,test2"

# ================================================================= arm S: no teacher
# Default (RUN_S=0): reuse the V1g no-teacher arm (v1g_noteacher_round1, source GT only, stage-A init, 4,260 steps).
# S never sees a target frame, so the V2 hold-out does not apply to it; its last checkpoint is only evaluated here.
# RUN_S=1 re-trains S inside V2 (same 4 x STEPS_PER_ROUND steps and source stream as F).
if [ "$RUN_S" = 1 ]; then
  INIT="$STAGEA"
  for R in 0 1 2 3; do
    RD="$V2D/stageC/S/r$R"
    stage "C_S_r$R" "train_srconly.py train_v.py gpu_aug.py aniso_head.py" \
      python train_srconly.py $COMMON --round "$R" --active-round 0 --run-dir "$RD" --init "$INIT" --curriculum "$V2D/teacher_r0/curriculum_F.npz"
    INIT=$(lastck "$RD")
  done
  rm -f "$V2D/S_ref.json"
else
  SREF="$RUNS/${S_REF_ROUND:-v1g_noteacher_round1}/$MODE/stageC/S"
  SRD=$(ls -d "$SREF"/r* 2>/dev/null | sort -V | tail -1 || true)
  SCK=$([ -n "$SRD" ] && ls "$SRD"/ep*.pth 2>/dev/null | sort | tail -1 || true)
  if [ -z "$SCK" ]; then
    if [ "$MODE" = smoke ]; then say "NOTE: no V1g S checkpoint under $SREF (smoke): S is left out of the evaluation"
    else say "CHECK FAILED [S_ref]: no V1g S checkpoint under $SREF; re-run with RUN_S=1 in run_params.env"; exit 5; fi
  else
    python -c "import json,sys; json.dump({'ckpt': sys.argv[1], 'source': 'V1g no-teacher arm (reused)', 'sha256': sys.argv[2]}, open(sys.argv[3], 'w'), indent=1)" \
      "$SCK" "$(sha256sum "$SCK" | cut -d' ' -f1)" "$V2D/S_ref.json"
    say "S: reusing V1g checkpoint $SCK"
  fi
fi
stage checks_runs_FS "v2_checks.py" python v2_checks.py runs
stage eval_FS "v2_eval.py eval_v.py teachers_infer.py" python v2_eval.py

# ================================================================= arm F-t1 (optional): test1 targets only, own EMA re-labels
if [ "${RUN_FT1:-1}" = 1 ]; then
  stage T_curr_r0_Ft1 "v2_teacher.py" python v2_teacher.py curriculum --round 0 --arm Ft1
  arm_rounds Ft1 Ft1 "test1"
  stage checks_runs "v2_checks.py" python v2_checks.py runs
  stage eval "v2_eval.py eval_v.py teachers_infer.py" python v2_eval.py
fi
touch "$OUT/stage_report.DONE"
sha256sum "$BEST_CKPT" "$STAGEA" > "$OUT/ckpt_sha256_after.txt"
if [ -f "$V2D/S_ref.json" ]; then
  python -c "import json,hashlib,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if hashlib.sha256(open(d['ckpt'],'rb').read()).hexdigest()==d['sha256'] else 1)" "$V2D/S_ref.json" \
    || { say "CHECK FAILED [S_ref_unchanged]"; exit 2; }
fi
cmp -s <(cut -d' ' -f1 "$OUT/ckpt_sha256_before.txt") <(cut -d' ' -f1 "$OUT/ckpt_sha256_after.txt") || { say "CHECK FAILED [ckpts_unchanged]"; exit 2; }
say "stage times (s): $(tr '\n' ' ' < "$OUT/stage_times.txt")"
if [ "$MODE" = smoke ]; then say "SMOKE PASSED: full round can start (bash run_v2.sh)"; exit 0; fi
sync_log; sync; TS=$(date +%Y%m%d_%H%M%S)
tar --exclude='*.pth' --exclude='*.pt' -czf "$CVL_ROOT/v2_results_$TS.tgz" -C "$ROUND_DIR" "$MODE"
say "results archive: $CVL_ROOT/v2_results_$TS.tgz"
