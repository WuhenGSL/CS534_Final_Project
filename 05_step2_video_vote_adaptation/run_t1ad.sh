#!/usr/bin/env bash
# test1 transductive adaptation with the fixed V2 round-0 teacher (Colab, A100 recommended; L4 works).
#   SMOKE=1 bash run_t1ad.sh    smoke frames, 2 epochs, eval every epoch
#   bash run_t1ad.sh            full (requires a finished smoke); resumable after a disconnect
# Order: prep -> caches (ground, crop) -> fit (V1_HIDE_GT=1, selection.json) -> GT evaluation -> sha256 -> archive
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./env.sh >&2
export SMOKE="${SMOKE:-0}" V_ROUND="${V_ROUND:-t1ad_round1}"
ROUND_DIR="$RUNS/$V_ROUND"; MODE=$([ "$SMOKE" = 1 ] && echo smoke || echo full); OUT="$ROUND_DIR/$MODE"
export V_LOCAL="${V_LOCAL:-/content/v1_local}"; LOCAL_LOG="${T1AD_LOCAL_LOG:-/content/run_t1ad_local.log}"
mkdir -p "$OUT/t1ad"
say() { echo "[V1] $(date +%H:%M:%S) $*"; }
[ -d "$RUNS/v1_round1/$MODE/stageA" ] || { say "CHECK FAILED [v1_outputs]"; exit 5; }
[ -f "$RUNS/v2_round1/$MODE/v2/teacher_r0/labels_test1_model.npz" ] || { say "CHECK FAILED [v2_outputs]: V2 $MODE round-0 teacher missing"; exit 5; }
PARAMS="$ROUND_DIR/run_params.env"
[ -f "$PARAMS" ] || { grep -E '^BEST_CKPT=' "$RUNS/v1_round1/run_params.env" > "$PARAMS"; printf 'T1AD_EPOCHS=%s\nT1AD_HOURS=%s\n' "${T1AD_EPOCHS:-80}" "${T1AD_HOURS:-4}" >> "$PARAMS"; }
set -a; source "$PARAMS"; set +a
[ -n "${BEST_CKPT:-}" ] || { say "CHECK FAILED [best_ckpt]"; exit 5; }
[ "$MODE" = smoke ] && { T1AD_EPOCHS=2; T1AD_HOURS=0.3; EVAL_EVERY=1; }
NPROC=$(nproc); export CACHE_PROCS=${CACHE_PROCS:-$NPROC} OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
nvidia-smi -L >/dev/null 2>&1 || { say "no GPU runtime"; exit 4; }
say "params: $(tr '\n' ' ' < "$PARAMS") (mode $MODE: epochs $T1AD_EPOCHS, hours $T1AD_HOURS)"
say "kit: $(cut -c1-160 VERSION_T1AD.txt 2>/dev/null || echo missing)"
say "mode=$MODE gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) ram=$(free -g | awk '/Mem:/{print $2}') GB"
sync_log() { [ -f "$LOCAL_LOG" ] && cp "$LOCAL_LOG" "$OUT/run.log.tmp" && mv "$OUT/run.log.tmp" "$OUT/run.log" || true; }
( while sleep 300; do sync_log; done ) & SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true; sync_log; sync' EXIT
python -c "from v_common import record_session; record_session('$MODE')" >&2
( cd "$GEOFLOW_DIR" && git diff --stat ) > "$OUT/geoflow_git_diff.txt"; [ -s "$OUT/geoflow_git_diff.txt" ] && { say "CHECK FAILED [geoflow_clean]"; exit 2; }
python -c "import torch, kitti.models, diag_common, diag_axes, t1ad_fit, t1ad_eval" || { say "CHECK FAILED [imports]"; exit 2; }
[ "$MODE" = full ] && { [ -f "$ROUND_DIR/smoke/stage_eval.DONE" ] || { say "smoke not finished: run SMOKE=1 first"; exit 3; }; }
done_() { [ -f "$OUT/stage_$1.DONE" ]; }
mark() { date > "$OUT/stage_$1.DONE"; sync_log; sync; }
done_ prep || { python v2s0_prep.py; mark prep; }
STAGEA=$(python -c "import json;print(json.load(open('$OUT/stageA/decision.json'))['selected_ckpt'])")
V2T="$RUNS/v2_round1/$MODE/v2/teacher_r0"
[ -f "$OUT/reused_sha256_before.txt" ] || sha256sum "$BEST_CKPT" "$STAGEA" "$V2T/labels_test1_model.npz" > "$OUT/reused_sha256_before.txt"
if ! done_ fit; then
  say "stage caches: ground / crop (Tier 1, verified)"; python v_cache.py --nproc "$CACHE_PROCS" --only ground,crop
  say "stage fit: start"; V1_HIDE_GT=1 python t1ad_fit.py --epochs "$T1AD_EPOCHS" --hours "$T1AD_HOURS" ${EVAL_EVERY:+--eval-every $EVAL_EVERY}; mark fit
fi
if ! done_ eval; then
  say "stage caches: ground / crop (Tier 1, verified)"; python v_cache.py --nproc "$CACHE_PROCS" --only ground,crop
  say "stage eval: start (checkpoint locked: $(python -c "import json;print(json.load(open('$OUT/t1ad/selection.json'))['selected_sha256'][:12])"))"
  python t1ad_eval.py; mark eval
fi
sha256sum "$BEST_CKPT" "$STAGEA" "$V2T/labels_test1_model.npz" > "$OUT/reused_sha256_after.txt"
cmp -s "$OUT/reused_sha256_before.txt" "$OUT/reused_sha256_after.txt" || { say "CHECK FAILED [reused_files_unchanged]"; exit 2; }
if [ "$MODE" = smoke ]; then say "SMOKE PASSED: full run can start (bash run_t1ad.sh)"; exit 0; fi
TS=$(date +%Y%m%d_%H%M%S); tar --exclude='resume.pt' --exclude='selected.pt' -czf "$CVL_ROOT/t1ad_results_$TS.tgz" -C "$ROUND_DIR" "$MODE"
say "results archive: $CVL_ROOT/t1ad_results_$TS.tgz"; cat "$OUT/t1ad/REPORT_T1AD.md"
