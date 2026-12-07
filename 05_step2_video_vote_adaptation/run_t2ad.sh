#!/usr/bin/env bash
# Round T2AD (Colab, L4 or A100): forgetting check of the t1ad student + the t1ad recipe on test2 with prior-leak controls.
#   SMOKE=1 bash run_t2ad.sh    smoke: A on 200 frames per split; B1 / B2 2 epochs on the 320 smoke test2 inputs; B2 teacher
#   bash run_t2ad.sh            full (requires a finished smoke); resumable after a disconnect (stage markers + resume.pt)
# Order: prep -> caches -> A (GT eval, stops if t1ad is not reproduced) -> B2 prior + crops -> B2 teacher (HIDE_GT) ->
#        B3 prior-only labels (HIDE_GT) -> B1 fit (HIDE_GT) -> B2 fit (HIDE_GT) -> [B3 fit, RUN_B3_TRAIN=1] ->
#        C (arm evaluations + T2AD report, once) -> sha256 before / after -> archive
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./env.sh >&2
export SMOKE="${SMOKE:-0}" V_ROUND="${V_ROUND:-t2ad_round1}"
ROUND_DIR="$RUNS/$V_ROUND"; MODE=$([ "$SMOKE" = 1 ] && echo smoke || echo full); OUT="$ROUND_DIR/$MODE"; T2="$OUT/t2ad"
export V_LOCAL="${V_LOCAL:-/content/v1_local}"; LOCAL_LOG="${T2AD_LOCAL_LOG:-/content/run_t2ad_local.log}"
mkdir -p "$T2"
say() { echo "[V1] $(date +%H:%M:%S) $*"; }
[ -d "$RUNS/v1_round1/$MODE/stageA" ] || { say "CHECK FAILED [v1_outputs]"; exit 5; }
V2T="$RUNS/v2_round1/$MODE/v2/teacher_r0"; T1AD="$RUNS/t1ad_round1/$MODE/t1ad"
[ -f "$V2T/labels_test2_model.npz" ] || { say "CHECK FAILED [v2_outputs]: V2 $MODE round-0 teacher missing"; exit 5; }
[ -f "$T1AD/student.pth" ] && [ -f "$T1AD/eval.json" ] || { say "CHECK FAILED [t1ad_outputs]: $T1AD/student.pth or eval.json missing"; exit 5; }
PARAMS="$ROUND_DIR/run_params.env"
[ -f "$PARAMS" ] || { grep -E '^BEST_CKPT=' "$RUNS/v1_round1/run_params.env" > "$PARAMS"
  printf 'T2AD_EPOCHS=%s\nT2AD_HOURS=%s\nRUN_B3_TRAIN=%s\n' "${T2AD_EPOCHS:-60}" "${T2AD_HOURS:-4.5}" "${RUN_B3_TRAIN:-0}" >> "$PARAMS"; }
set -a; source "$PARAMS"; set +a
RUN_B3_TRAIN="${RUN_B3_TRAIN_OVERRIDE:-$RUN_B3_TRAIN}"
[ -n "${BEST_CKPT:-}" ] || { say "CHECK FAILED [best_ckpt]"; exit 5; }
KEEP=30; SUB=""; EVAL_EVERY=""; B3_EPOCHS=20; B3_HOURS=1.5
if [ "$MODE" = smoke ]; then T2AD_EPOCHS=2; T2AD_HOURS=0.3; EVAL_EVERY=1; KEEP=2; SUB=320; B3_EPOCHS=2; B3_HOURS=0.2; fi
NPROC=$(nproc); export CACHE_PROCS=${CACHE_PROCS:-$NPROC} OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
nvidia-smi -L >/dev/null 2>&1 || { say "no GPU runtime"; exit 4; }
say "params: $(tr '\n' ' ' < "$PARAMS") (mode $MODE: epochs $T2AD_EPOCHS, hours $T2AD_HOURS, keep epoch $KEEP, B3 training $RUN_B3_TRAIN)"
say "kit: $(cut -c1-160 VERSION_T2AD.txt 2>/dev/null || echo missing)"
say "mode=$MODE gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) ram=$(free -g | awk '/Mem:/{print $2}') GB"
sync_log() { [ -f "$LOCAL_LOG" ] && cp "$LOCAL_LOG" "$OUT/run.log.tmp" && mv "$OUT/run.log.tmp" "$OUT/run.log" || true; }
( while sleep 300; do sync_log; done ) & SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true; sync_log; sync' EXIT
python -c "from v_common import record_session; record_session('$MODE')" >&2
( cd "$GEOFLOW_DIR" && git diff --stat ) > "$OUT/geoflow_git_diff.txt"; [ -s "$OUT/geoflow_git_diff.txt" ] && { say "CHECK FAILED [geoflow_clean]"; exit 2; }
python -c "import torch, kitti.models, diag_common, diag_axes, t1ad_fit, t1ad_eval, t2ad_priors, t2ad_teacher, t2ad_eval, v2_teacher" || { say "CHECK FAILED [imports]"; exit 2; }
[ "$MODE" = full ] && { [ -f "$ROUND_DIR/smoke/stage_C.DONE" ] || { say "smoke not finished: run SMOKE=1 first"; exit 3; }; }
done_() { [ -f "$OUT/stage_$1.DONE" ]; }
mark() { date > "$OUT/stage_$1.DONE"; sync_log; sync; }
CACHES_OK=0
caches() { [ "$CACHES_OK" = 1 ] && return 0; say "stage caches: ground / crop (Tier 1, verified)"; python v_cache.py --nproc "$CACHE_PROCS" --only ground,crop; CACHES_OK=1; }
CORR_OK=0
corr() { [ "$CORR_OK" = 1 ] && return 0; caches; say "stage B2 prior + crops (protocol synthesis; idempotent)"; python t2ad_priors.py; CORR_OK=1; }
done_ prep || { python v2s0_prep.py; mark prep; }
STAGEA=$(python -c "import json;print(json.load(open('$OUT/stageA/decision.json'))['selected_ckpt'])")
REUSED=("$BEST_CKPT" "$STAGEA" "$T1AD/student.pth" "$T1AD/eval.json" "$T1AD/per_frame.csv" "$V2T/labels_test1_model.npz" "$V2T/labels_test2_model.npz"
        "$V2T/labels.json" "$V2T/curriculum_F.npz" "$V2T/../odo_full_test1.npz" "$V2T/../odo_full_test2.npz" "$V2T/../holdout_test1.npy" "$V2T/../holdout_test2.npy")
[ -f "$OUT/reused_sha256_before.txt" ] || sha256sum "${REUSED[@]}" > "$OUT/reused_sha256_before.txt"
done_ setup || { python t2ad_teacher.py setup; mark setup; }
# ---------------------------------------------------------------- A: forgetting check (no training)
if ! done_ A; then caches; say "stage A: best / stage A / t1ad on test1, test2, source_val (stops if t1ad test1 is not reproduced)"; python t2ad_eval.py A; mark A; fi
# ---------------------------------------------------------------- B2 prior / teacher, B3 labels
if ! done_ priors; then corr; mark priors; fi
if ! done_ B2_rollouts; then corr; say "stage B2 teacher rollouts (stage A, K = 8, V1_HIDE_GT=1)"; V1_HIDE_GT=1 python t2ad_teacher.py rollouts --ckpt "$STAGEA" --k 8; mark B2_rollouts; fi
if ! done_ B2_labels; then say "stage B2 teacher labels (V2 round-0 code, V1_HIDE_GT=1)"; V1_HIDE_GT=1 python t2ad_teacher.py labels; mark B2_labels; fi
if ! done_ B3_labels; then corr; say "stage B3 prior-only labels (official + correlated, V1_HIDE_GT=1)"; V1_HIDE_GT=1 python t2ad_teacher.py prioronly; mark B3_labels; fi
# ---------------------------------------------------------------- B1 / B2 training (GT-free selection)
COMMON=(--stop plateau --keep-epoch "$KEEP" ${SUB:+--sub $SUB} ${EVAL_EVERY:+--eval-every $EVAL_EVERY})
if ! done_ B1_fit; then caches; say "stage B1 fit: official priors, round-0 teacher"
  V1_HIDE_GT=1 python t1ad_fit.py --split test2 --out "$T2/B1" --epochs "$T2AD_EPOCHS" --hours "$T2AD_HOURS" "${COMMON[@]}"; mark B1_fit; fi
if ! done_ B2_fit; then corr; say "stage B2 fit: correlated priors, rebuilt teacher"
  V1_HIDE_GT=1 python t1ad_fit.py --split test2_corr --out "$T2/B2" --teacher "$OUT/v2/teacher_corr_r0/labels_test2_corr_model.npz" \
    --epochs "$T2AD_EPOCHS" --hours "$T2AD_HOURS" "${COMMON[@]}"; mark B2_fit; fi
if [ "$RUN_B3_TRAIN" = 1 ] && ! done_ B3_fit; then caches; say "stage B3 fit (optional): official priors, prior-only labels, $B3_EPOCHS epochs"
  V1_HIDE_GT=1 python t1ad_fit.py --split test2 --out "$T2/B3" --teacher "$T2/B3/labels_test2_prioronly.npz" --epochs "$B3_EPOCHS" --hours "$B3_HOURS" \
    --stop plateau ${SUB:+--sub $SUB} ${EVAL_EVERY:+--eval-every $EVAL_EVERY}; mark B3_fit; fi
# ---------------------------------------------------------------- C: one evaluation after every selection is locked
if ! done_ C; then corr
  say "stage C: locked B1 $(python -c "import json;print(json.load(open('$T2/B1/selection.json'))['selected_sha256'][:12])"), B2 $(python -c "import json;print(json.load(open('$T2/B2/selection.json'))['selected_sha256'][:12])")"
  python t1ad_eval.py --split test2 --dir "$T2/B1" --per-frame per_frame_wide.csv
  python t1ad_eval.py --split test2_corr --dir "$T2/B2" --teacher "$OUT/v2/teacher_corr_r0/labels_test2_corr_model.npz" --per-frame per_frame_wide.csv
  [ -f "$T2/B3/selection.json" ] && python t1ad_eval.py --split test2 --dir "$T2/B3" --teacher "$T2/B3/labels_test2_prioronly.npz" --per-frame per_frame_wide.csv
  python t2ad_eval.py C
  cp "$OUT/v2/teacher_corr_r0/labels_test2_corr_model.npz" "$OUT/v2/teacher_corr_r0/labels.json" "$T2/B2/"
  mark C
fi
sha256sum "${REUSED[@]}" > "$OUT/reused_sha256_after.txt"
cmp -s "$OUT/reused_sha256_before.txt" "$OUT/reused_sha256_after.txt" || { say "CHECK FAILED [reused_files_unchanged]"; exit 2; }
sha256sum "$T2"/B*/selected.pt "$T2"/B*/ckpt_ep*.pt "$T2"/B*/student.pth 2>/dev/null > "$T2/checkpoints_round.sha256" || true
if [ "$MODE" = smoke ]; then say "SMOKE PASSED: full run can start (bash run_t2ad.sh)"; exit 0; fi
TS=$(date +%Y%m%d_%H%M%S)
tar --exclude='resume.pt' --exclude='*.pt' --exclude='rollouts_*.npz' -czf "$CVL_ROOT/t2ad_results_$TS.tgz" -C "$ROUND_DIR" "$MODE"
say "results archive: $CVL_ROOT/t2ad_results_$TS.tgz"; cat "$T2/REPORT_T2AD.md"
