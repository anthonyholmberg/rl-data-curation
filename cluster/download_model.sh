#!/bin/bash
# Download a Hugging Face model to /shared, as your own user (CPU only, no Slurm job needed).
# Usage: bash cluster/download_model.sh [repo_id] [target_dir]
#   default repo_id:    openeurollm/Prelude-SFT-Propella-Excellent-v0.2
#   default target_dir: /shared/$USER/models/<model name>
# Gated or private models need a token in ~/.hf_token.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
MODEL_ID=${1:-openeurollm/Prelude-SFT-Propella-Excellent-v0.2}
TARGET=${2:-/shared/$USER/models/$(basename "$MODEL_ID")}

mkdir -p "$TARGET"
"$REPO/cluster/in_container.sh" hf download "$MODEL_ID" --local-dir "$TARGET"
echo "Downloaded $MODEL_ID to $TARGET ($(du -sh "$TARGET" | cut -f1))"
