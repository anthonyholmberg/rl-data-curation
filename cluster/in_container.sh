#!/bin/bash
# Run a CPU-only command in the gb10-verl image as your own user, with /shared mounted and the
# current folder as working directory. For data preparation, model downloads and quick checks:
# no GPU, so no Slurm job needed. Files it writes belong to you, not root.
# Usage: cluster/in_container.sh <command...>      e.g. cluster/in_container.sh python -m curate status <config>
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$REPO/cluster/cluster.env" ] || { echo "Missing cluster/cluster.env: cp cluster/cluster.env.example cluster/cluster.env and fill it in"; exit 1; }
source "$REPO/cluster/cluster.env"

tty=()
[ -t 0 ] && [ -t 1 ] && tty=(-t)
exec docker run --rm -i "${tty[@]}" --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e HF_HOME=/tmp/hf -e USER="$USER" \
  -e HF_TOKEN="$(cat "$HOME/.hf_token" 2>/dev/null || true)" \
  -v /shared:/shared -w "$PWD" "$IMAGE" "$@"
