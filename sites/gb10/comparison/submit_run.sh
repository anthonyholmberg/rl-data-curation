#!/bin/bash
# Submit one LoRA GRPO run (run_grpo.sh, next to this file) as a Slurm job on the GB10s. Normally called by
# submit_comparison.sh;
# by hand for a single run on any training file.
#
# Usage:  EXPERIMENT=<name> TRAIN_FILES=<train.parquet> VAL_FILES=<[a.parquet,b.parquet]> \
#         [MODEL=path] [NODES=3] [TIME=1-00:00:00] bash sites/gb10/comparison/submit_run.sh [hydra overrides]
#   EXPERIMENT  run name: logs/<name>/ (training log, rollouts), logs/slurm/<name>/ (job output, memory logs),
#               checkpoints/<name>/, wandb run name. Submitting again with the same name (and NODES) resumes.
#   MODEL       local model folder (submit_comparison.sh passes the campaign's model)
#   NODES       1-3        TIME  Slurm time limit (default 1 day)
#   MAX_RESPONSE_LENGTH, TOTAL_STEPS, TEST_FREQ, PROJECT, ROLLOUT_N, TRAIN_BATCH, MINI_BATCH, SAVE_FREQ:
#               passed on to run_grpo.sh (defaults there)
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../../.." && pwd)
EXPERIMENT=${EXPERIMENT:?set EXPERIMENT=<run name>}
MODEL=${MODEL:?set MODEL=<model folder>}
NODES=${NODES:-3}
TIME=${TIME:-1-00:00:00}

case "$REPO" in /shared/*) ;; *) echo "The repo must be on /shared (e.g. /shared/$USER/rl-data-curation) so every node sees it"; exit 1;; esac
[ -f "${TRAIN_FILES:?set TRAIN_FILES=<train.parquet>}" ] || { echo "Missing TRAIN_FILES=$TRAIN_FILES"; exit 1; }
: "${VAL_FILES:?set VAL_FILES=[<test set>.parquet,...] (submit_comparison.sh writes them)}"
[ -f "$MODEL/config.json" ] || { echo "Missing model at $MODEL: bin/curate fetch <campaign>, or set MODEL=<path>"; exit 1; }

# Variables for run_grpo.sh: docker exec doesn't pass the host's environment, so they go on its command line
PASS=()
for v in TRAIN_FILES VAL_FILES MAX_RESPONSE_LENGTH TOTAL_STEPS TEST_FREQ PROJECT ROLLOUT_N TRAIN_BATCH MINI_BATCH SAVE_FREQ; do
  if [ -n "${!v:-}" ]; then PASS+=("$v=${!v}"); fi
done

cd "$REPO"
export GB10_REPO=$REPO
export LOG_DIR=$REPO/logs/slurm/$EXPERIMENT          # job output and the nodes' memory logs
mkdir -p "$LOG_DIR"
export RETRIES=${RETRIES:-2}   # after a crash, the job restarts training itself (from the last checkpoint)
sbatch --nodes="$NODES" --time="$TIME" --job-name="$EXPERIMENT" --output="$LOG_DIR/%j.out" \
  sites/gb10/ray_job.sbatch env EXPERIMENT="$EXPERIMENT" MODEL="$MODEL" ${PASS[@]+"${PASS[@]}"} bash sites/gb10/comparison/run_grpo.sh "$@"
echo "$EXPERIMENT: training log logs/$EXPERIMENT/training.log, job output $LOG_DIR/<jobid>.out"
