# shellcheck shell=bash
# Runtime "docker": commands run in a Docker image. For jobs, a container is started for the job and removed when
# it ends (Docker containers run outside the job's cgroup, so Slurm can't remove them itself).
#   IMAGE              the image
#   DOCKER_MOUNTS      array of host paths mounted at the same path (the repo's file system, models, caches)
#   DOCKER_RUN_ARGS    array of extra `docker run` options for job containers (devices, ulimits, NCCL settings)
#   CONTAINER_PREFIX   job containers are named <prefix>-<user>-<jobid>[_<task>] (default: curate)
# Sites with special needs (the GB10s: page cache, memory log, Ray) define their own rt_job_* in site.sh.

_rt_docker_env_args() {   # -e NAME for each variable to pass (docker reads the value from this shell)
  local v
  for v in $(curate_env_names); do printf '%s\n' "-e" "$v"; done
}

_rt_docker_mounts() {   # DOCKER_MOUNTS, plus the repo unless one of them contains it
  local m inside=0
  for m in "${DOCKER_MOUNTS[@]+"${DOCKER_MOUNTS[@]}"}"; do
    printf '%s\n' "-v" "$m:$m"
    case "$REPO/" in "${m%/}/"*) inside=1 ;; esac
  done
  [ "$inside" = 1 ] || printf '%s\n' "-v" "$REPO:$REPO"
}

declare -F rt_cpu >/dev/null || rt_cpu() {
  local tty=() env=() mounts=()
  [ -t 0 ] && [ -t 1 ] && tty=(-t)
  mapfile -t env < <(_rt_docker_env_args)
  mapfile -t mounts < <(_rt_docker_mounts)
  docker run --rm -i "${tty[@]+"${tty[@]}"}" --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HF_HOME=/tmp/hf -e HF_TOKEN="$(curate_secret .hf_token)" "${env[@]+"${env[@]}"}" \
    "${mounts[@]+"${mounts[@]}"}" -w "$PWD" "${IMAGE:?IMAGE not set in sites/$SITE/site.sh}" "$@"
}

declare -F rt_job_start >/dev/null || rt_job_start() {
  local gpus=all mounts=()
  CONTAINER=${CONTAINER_PREFIX:-curate}-$USER-${SLURM_JOB_ID:-$$}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}
  # a task with part of a node's GPUs: only those (Slurm lists them in CUDA_VISIBLE_DEVICES)
  [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && gpus="\"device=$CUDA_VISIBLE_DEVICES\""
  mapfile -t mounts < <(_rt_docker_mounts)
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  docker run -d --name "$CONTAINER" --label "slurm_job=${SLURM_JOB_ID:-}" --label "slurm_user=$USER" \
    --gpus "$gpus" --network host --ipc host "${DOCKER_RUN_ARGS[@]+"${DOCKER_RUN_ARGS[@]}"}" \
    -e HF_TOKEN="$(curate_secret .hf_token)" -e WANDB_API_KEY="$(curate_secret .wandb_api_key)" \
    "${mounts[@]+"${mounts[@]}"}" "${IMAGE:?IMAGE not set}" sleep infinity >/dev/null
  echo "$(hostname): container $CONTAINER started ($IMAGE)"
}

declare -F rt_job_exec >/dev/null || rt_job_exec() {
  local env=()
  mapfile -t env < <(_rt_docker_env_args)
  docker exec -w "$REPO" "${env[@]+"${env[@]}"}" "$CONTAINER" "$@"
}

declare -F rt_job_stop >/dev/null || rt_job_stop() {
  trap - EXIT TERM INT
  [ -n "${CONTAINER:-}" ] || return 0
  # hand files the job wrote under the repo back to you (containers run as root)
  docker exec "$CONTAINER" bash -c "cd '$REPO' && for d in logs data; do [ -e \"\$d\" ] && chown -R $(id -u):$(id -g) \"\$d\"; done; true" \
    2>/dev/null || true
  docker rm -f "$CONTAINER" >/dev/null 2>&1 && echo "$(hostname): container $CONTAINER removed"
}