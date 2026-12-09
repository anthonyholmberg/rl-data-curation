#!/bin/bash
#SBATCH --job-name=curate-measure
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x-%A_%a.out
# One task of a measurement array (submitted by curate/submit_measure.sh): starts the gb10-verl container on
# its node (page cache dropped, memory log, removed on exit, as for training jobs; no Ray), then measures
# shard $SLURM_ARRAY_TASK_ID of <shards>. Problems an earlier task finished are skipped.
# Usage: sbatch --array=0-<shards-1>%<max nodes> curate/measure_array.sbatch <config> <stage> <shards> [measure options]
set -euo pipefail
export GB10_REPO=${GB10_REPO:-$SLURM_SUBMIT_DIR}
source "$GB10_REPO/cluster/slurm_lib.sh"
[ $# -ge 3 ] || { echo "Usage: sbatch --array=... curate/measure_array.sbatch <config> <stage> <shards>"; exit 1; }
CONFIG=$1 STAGE=$2 SHARDS=$3
shift 3

echo "=== job $SLURM_JOB_ID (array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID) on ${NODES[*]}, image $IMAGE"
start_containers
echo "=== measuring stage $STAGE, shard $SLURM_ARRAY_TASK_ID of $SHARDS ($CONFIG)"
# RAY_ADDRESS is set in the containers for training jobs; vLLM alone doesn't need Ray
docker exec -w "$GB10_REPO" -e USER="$USER" -e SLURM_JOB_ID="$SLURM_JOB_ID" -e SLURM_ARRAY_JOB_ID="$SLURM_ARRAY_JOB_ID" \
  -e SLURM_ARRAY_TASK_ID="$SLURM_ARRAY_TASK_ID" "$NAME" \
  env -u RAY_ADDRESS python3 -m curate measure "$CONFIG" --stage "$STAGE" \
  --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$SHARDS" "$@" &
wait $!   # scancel / time limit exit through the TERM trap, which removes the container
