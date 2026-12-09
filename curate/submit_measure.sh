#!/bin/bash
# Submit a measurement stage as a Slurm array of one-node tasks (curate/measure_array.sbatch).
# Usage:  [MAX_NODES=n] [TIME=hh:mm:ss] bash curate/submit_measure.sh <config.yaml> <A|B|C<N>> [measure options]
#   The number of tasks comes from the problems still unmeasured / measure.shard_problems; at most
#   measure.max_nodes (or MAX_NODES) run at once, so the other nodes stay free for colleagues.
#   Resubmitting measures only what is missing: after a time limit, scancel or crash, just submit again.
#   Job output and memory logs: logs/slurm/measure-<config>-<stage>/.
# Then: cluster/in_container.sh python -m curate status <config>   (progress, time left)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 2 ] || { sed -n '2,9p' "$0"; exit 1; }
CONFIG=$1 STAGE=$2
shift 2

case "$REPO" in /shared/*) ;; *) echo "The repo must be on /shared (e.g. /shared/$USER/rl-data-curation) so every node sees it"; exit 1;; esac
cd "$REPO"
read -r SHARDS CFG_NODES CFG_TIME MODEL LEFT < <("$REPO/cluster/in_container.sh" python -m curate plan-shards "$CONFIG" --stage "$STAGE" | tail -1)
MAX_NODES=${MAX_NODES:-$CFG_NODES}
TIME=${TIME:-$CFG_TIME}
[ "$SHARDS" -gt 0 ] || { echo "Stage $STAGE: nothing left to measure"; exit 0; }
[ -f "$MODEL/config.json" ] || { echo "Missing model at $MODEL: run cluster/download_model.sh or fix 'model' in $CONFIG"; exit 1; }

RUN=measure-$(basename "$CONFIG" .yaml)-$STAGE
export GB10_REPO=$REPO
export LOG_DIR=$REPO/logs/slurm/$RUN
mkdir -p "$LOG_DIR"
sbatch --array="0-$((SHARDS - 1))%$MAX_NODES" --time="$TIME" --job-name="$RUN" --output="$LOG_DIR/%A_%a.out" \
  curate/measure_array.sbatch "$CONFIG" "$STAGE" "$SHARDS" "$@"
echo "Stage $STAGE: $LEFT problems in $SHARDS task(s), at most $MAX_NODES at a time. Job output: logs/slurm/$RUN/<array>_<task>.out"
echo "Progress: cluster/in_container.sh python -m curate status $CONFIG"
