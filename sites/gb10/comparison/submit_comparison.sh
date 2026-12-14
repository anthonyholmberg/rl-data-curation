#!/bin/bash
# Comparison runs: short LoRA GRPO runs on the curated selection and on a random sample of the same pool,
# same settings and same test sets, to see what the curation buys. One Slurm job per run; with NODES=3 the
# runs go one after the other (the later ones wait in the queue).
#
# Usage:  [RUNS="curated random"] [STEPS=60] [NODES=3] [TEST_FREQ=20] [TIME=1-00:00:00] \
#         [ANSWERS_PER_STEP=192] [TRAIN_BATCH=...] [MINI_BATCH=...] \
#           bash sites/gb10/comparison/submit_comparison.sh <config.yaml> [hydra overrides for every run]
#   RUNS    curated  train.parquet of the selection         random  random_baseline.parquet (same size, unmeasured)
#           name=/path/to/train.parquet                     any other training file
#   Group size = the config's target.group_size (the selection was made for it). Problems per step:
#   TRAIN_BATCH, default ANSWERS_PER_STEP / group size (24 x 8 or 12 x 16: the same compute per step);
#   MINI_BATCH default TRAIN_BATCH / 4 (4 optimizer updates per step).
#   Test sets (scored before training and every TEST_FREQ steps): the selection's held-out set(s) plus the
#   config's test_sets.sets, written by `python -m curate test-sets`.
#   Runs are named cur-<label>-<run> (label: <campaign>-<model>, plus -<variant> for a selection variant):
#   logs/<run name>/ (training log, rollouts), logs/slurm/<run name>/ (job output, memory logs),
#   checkpoints/<run name>/. Resubmitting the same command resumes from the last checkpoint.
# Afterwards:  bin/curate compare <config.yaml> cur-<label>-curated cur-<label>-random
# Model: the campaign's (or CURATE_MODEL=<profile>). GB10 only: LoRA, verl, Ray over the nodes.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
[ $# -ge 1 ] || { sed -n '2,20p' "$0"; exit 1; }
CONFIG=$1
shift
RUNS=${RUNS:-${ARMS:-curated random}}
export TOTAL_STEPS=${STEPS:-60} TEST_FREQ=${TEST_FREQ:-20} NODES=${NODES:-3} PROJECT=${PROJECT:-curation}
cd "$REPO"
read -r WD MAX_TOKENS GROUP LABEL MODEL < <(bin/curate --site gb10 paths "$CONFIG" | tail -1)
export MODEL
export MAX_RESPONSE_LENGTH=$MAX_TOKENS
ANSWERS_PER_STEP=${ANSWERS_PER_STEP:-192}
export ROLLOUT_N=$GROUP
export TRAIN_BATCH=${TRAIN_BATCH:-$((ANSWERS_PER_STEP / GROUP))}
export MINI_BATCH=${MINI_BATCH:-$((TRAIN_BATCH / 4 > 0 ? TRAIN_BATCH / 4 : 1))}
(( TRAIN_BATCH % MINI_BATCH == 0 )) || { echo "TRAIN_BATCH=$TRAIN_BATCH is not a multiple of MINI_BATCH=$MINI_BATCH"; exit 1; }
echo "Runs: $TOTAL_STEPS steps x $TRAIN_BATCH problems x $GROUP answers, $((TRAIN_BATCH / MINI_BATCH)) updates per step, data from $WD"
VAL_FILES=$(bin/curate --site gb10 test-sets "$CONFIG" | sed -n 's/^VAL_FILES=//p')
[ -n "$VAL_FILES" ] || { echo "test-sets failed (run it by hand to see why: bin/curate --site gb10 test-sets $CONFIG)"; exit 1; }
export VAL_FILES
NAMES=()
for run in $RUNS; do
  case "$run" in
    curated) train=$WD/train.parquet ;;
    random)  train=$WD/random_baseline.parquet ;;
    *=*)     train=${run#*=}; run=${run%%=*} ;;
    *)       echo "unknown run $run (curated, random or name=/path/to/train.parquet)"; exit 1 ;;
  esac
  [ -f "$train" ] || { echo "Missing $train (python -m curate select $CONFIG first?)"; exit 1; }
  EXPERIMENT="cur-$LABEL-$run" TRAIN_FILES=$train bash sites/gb10/comparison/submit_run.sh "$@"
  NAMES+=("cur-$LABEL-$run")
done
echo "Compare once the runs have steps (CPU):"
echo "  bin/curate compare $CONFIG ${NAMES[*]}"
