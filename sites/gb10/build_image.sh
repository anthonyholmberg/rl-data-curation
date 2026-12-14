#!/bin/bash
# Build the gb10-verl image (sites/gb10/docker/Dockerfile) on this node and copy it to the nodes in cluster.env's
# IMAGE_COPY_TO (fast links: the image is ~40 GB). Building doesn't use the GPU, so no Slurm job needed.
# Usage: bash sites/gb10/build_image.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
[ -f "$REPO/sites/gb10/cluster.env" ] || { echo "Missing sites/gb10/cluster.env: cp sites/gb10/cluster.env.example sites/gb10/cluster.env and fill it in"; exit 1; }
source "$REPO/sites/gb10/cluster.env"

TAG=gb10-verl:$(date +%Y%m%d-%H%M)
docker build -t "$TAG" -t "$IMAGE" "$REPO/sites/gb10/docker"

# docker save exports the whole image (~40 GB): send it over fast links if you have them
for ip in "${IMAGE_COPY_TO[@]}"; do
  echo "=== copying $TAG to $ip"
  docker save "$TAG" | ssh -o StrictHostKeyChecking=accept-new "$ip" docker load
  ssh "$ip" docker tag "$TAG" "$IMAGE"
done
echo "=== $TAG (also tagged $IMAGE) built here${IMAGE_COPY_TO[*]:+ and copied to ${IMAGE_COPY_TO[*]}}"
