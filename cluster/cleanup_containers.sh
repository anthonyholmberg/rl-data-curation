#!/bin/bash
# Remove your leftover containers on all nodes (cluster.env NODE_IPS): gb10-<you>-<jobid> from Slurm jobs that are
# no longer running (normally removed automatically; this catches crashes and dead nodes).
# Usage: bash cluster/cleanup_containers.sh
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$REPO/cluster/cluster.env" ] || { echo "Missing cluster/cluster.env: cp cluster/cluster.env.example cluster/cluster.env and fill it in"; exit 1; }
source "$REPO/cluster/cluster.env"
running=" $(squeue -h -u "$USER" -o %i | tr '\n' ' ') "

for ip in "${NODE_IPS[@]}"; do
  ssh "$ip" bash -s -- "$running" <<'EOF'
running=$1
for c in $(docker ps -a --format '{{.Names}}' | grep -E "^gb10(-$USER-[0-9]+(-mon)?)?$"); do
  job=${c%-mon}; job=${job##*-}
  if [ "$c" != gb10 ] && [[ "$running" == *" $job "* ]]; then continue; fi   # job still running: keep
  docker exec "$c" ray stop --force >/dev/null 2>&1
  docker rm -f "$c" >/dev/null && echo "$(hostname): removed $c"
done
EOF
done
