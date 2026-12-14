#!/bin/bash
#SBATCH --job-name=gb10-ray
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out
# Generic GB10 job: starts the gb10-verl container on every node of the job, joins them into one
# Ray cluster, runs your command inside the container on the first node, then removes the containers.
# Normally submitted by sites/gb10/comparison/submit_run.sh. By hand, from the repo root:
#   mkdir -p logs/slurm && sbatch [--nodes=1|2|3] [--time=...] sites/gb10/ray_job.sbatch <command>
# The command sees NNODES. Optional, run in the container before Ray starts:
#   SETUP="<command>"       on every node
#   SETUP_ONCE="<command>"  on the first node only (e.g. data prep on /shared)
#   RETRIES=<n>             if the command fails, start fresh containers and Ray and run it again, up
#                           to n times (sites/gb10/comparison/submit_run.sh sets 2; training resumes from its last checkpoint)
set -euo pipefail
export GB10_REPO=${GB10_REPO:-$SLURM_SUBMIT_DIR}
source "$GB10_REPO/sites/gb10/slurm_lib.sh"
[ $# -gt 0 ] || { echo "Usage: sbatch sites/gb10/ray_job.sbatch <command>"; exit 1; }

echo "=== job $SLURM_JOB_ID on ${NODES[*]}, image $IMAGE"
start_containers
if [ -n "${SETUP:-}" ]; then
  echo "=== per-node setup: $SETUP"
  on_all docker exec -w "$GB10_REPO" "$NAME" bash -c "$SETUP"
fi
if [ -n "${SETUP_ONCE:-}" ]; then
  echo "=== setup on $HEAD: $SETUP_ONCE"
  docker exec -w "$GB10_REPO" "$NAME" bash -c "$SETUP_ONCE"
fi
start_ray

RETRIES=${RETRIES:-0}
attempt=0
while true; do
  echo "=== running (attempt $((attempt + 1)) of $((RETRIES + 1))): $*"
  rc=0
  docker exec -w "$GB10_REPO" -e NNODES="$NNODES" "$NAME" "$@" &
  wait $! || rc=$?          # scancel / time limit exit through the TERM trap instead
  [ "$rc" -eq 0 ] && break
  attempt=$((attempt + 1))
  [ "$attempt" -le "$RETRIES" ] || { echo "=== command failed (exit $rc), no retries left"; exit "$rc"; }
  echo "=== command failed (exit $rc) at $(date +%T): fresh containers and Ray, then retry"
  # New containers rather than just restarting Ray: processes a crash leaves behind (vLLM engine cores,
  # code checkers) would otherwise keep their memory. Also clears the page cache again.
  start_containers
  start_ray
done
