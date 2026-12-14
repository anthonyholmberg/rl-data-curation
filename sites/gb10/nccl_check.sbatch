#!/bin/bash
#SBATCH --job-name=gb10-nccl
#SBATCH --partition=batch
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm/%x-%j.out
# All-reduce bandwidth test between the containers on the job's nodes (no Ray involved).
# Usage, from the repo root:  mkdir -p logs/slurm && sbatch sites/gb10/nccl_check.sbatch
# With NCCL logs:             NCCL_DEBUG=INFO sbatch sites/gb10/nccl_check.sbatch
# Measured on our 3 GB10s: ~11 GB/s bus bandwidth (sites/gb10/README.md, known issues).
set -euo pipefail
export GB10_REPO=${GB10_REPO:-$SLURM_SUBMIT_DIR}
source "$GB10_REPO/sites/gb10/slurm_lib.sh"

start_containers
on_all bash -c "docker exec -e NCCL_DEBUG=${NCCL_DEBUG:-WARN} $NAME torchrun \
  --nnodes=$NNODES --node-rank=\$SLURM_NODEID --nproc-per-node=1 \
  --master-addr=$HEAD_IP --master-port=29500 $GB10_REPO/sites/gb10/nccl_check.py"
