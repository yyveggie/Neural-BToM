#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-$HOME/anaconda3/bin/python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3
AWAKE=()
if command -v caffeinate >/dev/null 2>&1; then AWAKE=(caffeinate -i -s); fi  # macOS: keep the machine awake
SEEDS="${SEEDS:-0 1 2 3 4}"
WORKERS="${WORKERS:-12}"
ATTEMPTS="${ATTEMPTS:-8}"
PAUSE="${PAUSE:-180}"
# Dry run without API calls: MOCK=1 uses the fake LLM and writes to runs_mock/ (the numbers mean nothing).
# LIMIT=n keeps only the first n instances of every stream.
MOCK="${MOCK:-0}"
LIMIT="${LIMIT:-}"
RUNS_ROOT=runs
EXTRA=()
if [ "$MOCK" = 1 ]; then RUNS_ROOT=runs_mock; EXTRA+=(--mock-llm); fi
if [ -n "$LIMIT" ]; then EXTRA+=(--limit "$LIMIT"); fi
LOGDIR="$RUNS_ROOT/_logs"
mkdir -p "$LOGDIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

job() {
  local name="$1"; shift
  local attempt=1
  while [ "$attempt" -le "$ATTEMPTS" ]; do
    if [ "$MOCK" != 1 ] && [ -f experiments/wait_for_gateway.py ]; then
      "$PY" -m experiments.wait_for_gateway | tee -a "$LOGDIR/queue.log"
    fi
    echo "$(date '+%F %T') START $name (attempt $attempt)" | tee -a "$LOGDIR/queue.log"
    if ${AWAKE[@]+"${AWAKE[@]}"} "$PY" run.py "$@" ${EXTRA[@]+"${EXTRA[@]}"} --workers "$WORKERS" >> "$LOGDIR/$name.log" 2>&1; then
      echo "$(date '+%F %T') DONE  $name" | tee -a "$LOGDIR/queue.log"
      return 0
    fi
    echo "$(date '+%F %T') STOP  $name (attempt $attempt); retrying in ${PAUSE}s" | tee -a "$LOGDIR/queue.log"
    attempt=$((attempt + 1))
    sleep "$PAUSE"
  done
  echo "$(date '+%F %T') FAIL  $name after $ATTEMPTS attempts (see $LOGDIR/$name.log)" | tee -a "$LOGDIR/queue.log"
  return 1
}

test_job() {
  job "T_${1}_${2}" --dataset "$1" --method "$2" --seeds $SEEDS
}

# ---- Hyperparameter selection on ACL18 Validation (one seed; the test split is never read) ----
# Grids, candidates and selection rules live in experiments/select_hyperparameters.py; it writes each stage's
# runs as a plan (<tag> TAB <--set ...>) that run_plan executes. N, K, gamma, C_base, lambda and delta are all
# passed with --set, so these runs do not depend on the neural_btom values in config.json.
TUNE_SEED="${TUNE_SEED:-0}"
VAL_DIR="$RUNS_ROOT/finance/ACL18/Validation${LIMIT:+_first$LIMIT}"
V0_DIR="$VAL_DIR/neural_btom@v0/seed$TUNE_SEED"
SEL_DIR="$VAL_DIR/_selection"

select_hp() {
  "$PY" -m experiments.select_hyperparameters "$@" 2>&1 | tee -a "$LOGDIR/selection.log"
  return "${PIPESTATUS[0]}"
}

run_plan() {
  local plan="$1" tag sets failed=0
  local -a args
  [ -f "$plan" ] || { echo "missing plan $plan" | tee -a "$LOGDIR/queue.log"; return 1; }
  while IFS=$'\t' read -r tag sets <&3; do
    [ -n "$tag" ] || continue
    read -r -a args <<< "$sets"
    job "V_$tag" --dataset ACL18 --split Validation --method neural_btom --seeds "$TUNE_SEED" --tag "$tag" \
      "${args[@]}" || failed=1
  done 3< "$plan"
  return "$failed"
}

stage_v0() {     # reference run V0 with the R1 setting: N=10, C_base=10, lambda=2, delta=0.3 (K=5, gamma=0.5)
  select_hp plan-v0 --out "$SEL_DIR" && run_plan "$SEL_DIR/plan_v0.tsv"
}
stage_delta() {  # Stage 1 offline (N, C_base, lambda: 80 settings), then one run per delta in 0.30..0.60
  select_hp fusion "$V0_DIR" --out "$SEL_DIR" && run_plan "$SEL_DIR/plan_delta.tsv" \
    && select_hp delta "$V0_DIR" --out "$SEL_DIR"
}

case "${1:-}" in
  v0)
    stage_v0
    ;;
  delta)
    stage_delta
    ;;
  tune)
    stage_v0 && stage_delta
    ;;
  neural)
    for m in neural_btom neural_btom-no_adaptation neural_btom-no_bdi neural_btom-no_bdi_no_adaptation; do
      test_job ACL18 "$m"
    done
    if [ -f experiments/derive_ablations.py ]; then
      "$PY" -m experiments.derive_ablations runs/finance/ACL18/Test/neural_btom >> "$LOGDIR/derive_ablations.log" 2>&1 \
        && echo "$(date '+%F %T') DONE  derived ablations (ACL18)" | tee -a "$LOGDIR/queue.log"
    fi
    for d in ${CMIN_DATASETS-CMIN-US CMIN-CN}; do test_job "$d" neural_btom; done
    ;;
  baselines)
    for d in ${DATASETS:-ACL18 CMIN-US CMIN-CN}; do
      for m in gpt4o_std gpt4o_cot bird bip_alm; do test_job "$d" "$m"; done
    done
    ;;
  gemini)
    for d in ACL18 CMIN-US CMIN-CN; do test_job "$d" gemini_cot; done
    ;;
  one)
    test_job "${2:?dataset}" "${3:?method}"
    ;;
  *)
    echo "usage: $0 tune|v0|delta|neural|baselines|gemini|one <dataset> <method>"
    echo "  tune = v0 (reference run, R1 setting), then delta (Stage 1 offline sweep, delta runs, final choice)"
    exit 2 ;;
esac
