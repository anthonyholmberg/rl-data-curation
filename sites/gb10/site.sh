# shellcheck shell=bash disable=SC2034   # sourced by sites/lib.sh; the variables are read there and by the runtime
# GB10 site, shell side (sourced by sites/lib.sh). Docker image from cluster.env (copy cluster.env.example).
#
# CPU commands: the generic Docker runtime (a throwaway container as you, /shared mounted).
# Job tasks: the GB10 job helpers in slurm_lib.sh, the same as before the repo became cluster-agnostic:
#   leftover containers removed, page cache dropped (CUDA can't take memory the kernel holds as file cache on
#   the GB10's unified memory), a privileged sidecar logging memory to logs/slurm/<run>/ and keeping the page
#   cache small, the container gb10-<user>-<jobid> with /shared, RDMA devices and NCCL settings; all removed at
#   the end. Comparison runs (multi-node Ray, LoRA GRPO) use the same helpers: comparison/.
RUNTIME=docker
[ -f "$SITE_DIR/cluster.env" ] || die "Missing sites/gb10/cluster.env: cp sites/gb10/cluster.env.example sites/gb10/cluster.env and fill it in"
# shellcheck disable=SC1091
source "$SITE_DIR/cluster.env"      # IMAGE, MGMT_IF, NODE_IPS, IMAGE_COPY_TO
DOCKER_MOUNTS=(/shared)
CONTAINER_PREFIX=gb10

rt_job_start() {
  export GB10_REPO=$REPO
  # shellcheck disable=SC1091
  source "$SITE_DIR/slurm_lib.sh"   # NAME, NODES, start_containers, cleanup (and its EXIT trap)
  start_containers
}

rt_job_exec() {
  local env=()
  mapfile -t env < <(_rt_docker_env_args)
  # RAY_ADDRESS is set in the containers for training jobs; vLLM alone doesn't need Ray
  docker exec -w "$REPO" "${env[@]+"${env[@]}"}" "$NAME" env -u RAY_ADDRESS "$@"
}

rt_job_stop() {
  if declare -F cleanup >/dev/null; then cleanup; fi
}