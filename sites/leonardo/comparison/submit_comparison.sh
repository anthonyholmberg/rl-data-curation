#!/bin/bash
# Comparison runs on another cluster with full fine-tuning, through OpenEuroLLM's oellm_grpo (its run_grpo.sh
# sbatch script: Ray over the job's nodes, resume by resubmitting). Written for Leonardo (CINECA); only
# overrides are added: training data, test sets, the curation's reward, run length. Walkthrough: sites/leonardo/README.md.
# (Kept from the first version of the repo; the Leonardo port, sites/leonardo/, will fold this into bin/curate.)
#
# Run from your oellm_grpo checkout, with its Python environment active, after copying the curation files there:
#   [RUNS="curated random"] [STEPS=200] [BATCH=32] [NODES=4] [TEST_FREQ=20] [NAME=math_v1] [MODEL_NAME=prelude-9b] \
#   [VARIANT=g16] [MODEL=/path] \
#   [SBATCH_EXTRA="--account=<project> --qos=<debug qos> --time=00:30:00"] \
#     bash sites/leonardo/comparison/submit_comparison.sh [extra hydra overrides for every run]
# RUNS: curated (train.parquet), random (random_baseline.parquet), or name=/path/to/train.parquet.
# Resume after a time limit: run the same command again (same run names, same NODES).
set -euo pipefail
[ -f run_grpo.sh ] || { echo "Run this from your oellm_grpo checkout (run_grpo.sh not found here)"; exit 1; }
NAME=${NAME:-math_v1}
MODEL_NAME=${MODEL_NAME:-prelude-9b}   # the model folder the selection was made for: data/curation/<name>/<model>/
VARIANT=${VARIANT:-}   # a selection variant (select.variant, e.g. g16): files in data/curation/<name>/<model>/selections/<variant>
CUR=data/curation/$NAME/$MODEL_NAME${VARIANT:+/selections/$VARIANT}
NAME=$NAME-$MODEL_NAME${VARIANT:+-$VARIANT}   # run names: cmp-<name>-<model>[-<variant>]-<run>
VAL=$CUR/test_sets_big
RUNS=${RUNS:-${ARMS:-curated random}}
STEPS=${STEPS:-200} BATCH=${BATCH:-32} NODES=${NODES:-4} TEST_FREQ=${TEST_FREQ:-20}
REWARD=$PWD/reward_curation.py
MODEL=${MODEL:-}

[ -f "$REWARD" ] || { echo "Missing reward_curation.py (copy of this repo's grpo/reward.py, see sites/leonardo/README.md)"; exit 1; }
VAL_FILES=$(ls "$VAL"/*.parquet 2>/dev/null | sed "s#^#$PWD/#" | paste -sd, -)
[ -n "$VAL_FILES" ] || { echo "No test sets in $VAL (sites/leonardo/README.md: bin/curate test-sets <config> --out $VAL --per-set 500)"; exit 1; }
EXTRA=()
[ -n "$MODEL" ] && EXTRA+=("actor_rollout_ref.model.path=$MODEL")

for run in $RUNS; do
  case "$run" in
    curated) train=$CUR/train.parquet ;;
    random)  train=$CUR/random_baseline.parquet ;;
    *=*)     train=${run#*=}; run=${run%%=*} ;;
    *)       echo "unknown run $run (curated, random or name=/path/to/train.parquet)"; exit 1 ;;
  esac
  [ -f "$train" ] || { echo "Missing $train"; exit 1; }
  [[ "$train" = /* ]] || train=$PWD/$train
  # shellcheck disable=SC2086   # SBATCH_EXTRA: several options, split on purpose
  EXPERIMENT="cmp-$NAME-$run" sbatch --nodes="$NODES" --job-name="cmp-$NAME-$run" ${SBATCH_EXTRA:-} run_grpo.sh \
    data.train_files="$train" \
    data.val_files="[$VAL_FILES]" \
    data.train_batch_size="$BATCH" \
    reward.custom_reward_function.path="$REWARD" \
    trainer.project_name=oellm-curation \
    trainer.total_training_steps="$STEPS" \
    trainer.test_freq="$TEST_FREQ" \
    trainer.save_freq=50 \
    ${EXTRA[@]+"${EXTRA[@]}"} "$@"
  echo "submitted cmp-$NAME-$run: $train, $NODES nodes, $STEPS steps x $BATCH problems"
done
echo "Logs: logs/cmp-$NAME-<run>/training.log. Compare (login node, same environment):"
echo "  python -m curate compare <the config of $NAME> $(for a in $RUNS; do printf 'cmp-%s-%s ' "$NAME" "${a%%=*}"; done)"
