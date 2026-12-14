# Helpers for Slurm jobs that run the gb10-verl container on every node of the allocation.
# Sourced by the GB10 job scripts (sites/gb10/ray_job.sbatch, nccl_check.sbatch) and by the gb10 site's
# rt_job_start for measurement tasks (sites/gb10/site.sh); expects to run inside a Slurm job with GB10_REPO set.
#
# Docker containers are started by the Docker daemon, outside the job's cgroup, so Slurm can't
# see or kill them. These helpers name each container after the job, label it with the job ID,
# and remove it on every node when the job ends, fails, is cancelled or hits its time limit.
# Files the job wrote under the repo are handed back to you (containers run as root).

REPO=${GB10_REPO:?GB10_REPO not set (submit through the scripts in this repo)}
[ -f "$REPO/sites/gb10/cluster.env" ] || { echo "Missing sites/gb10/cluster.env: cp sites/gb10/cluster.env.example sites/gb10/cluster.env and fill it in"; exit 1; }
source "$REPO/sites/gb10/cluster.env"   # IMAGE, MGMT_IF
LOG_DIR=${LOG_DIR:-$REPO/logs/slurm}   # the submit scripts set logs/slurm/<run name>

NAME="gb10-${USER}-${SLURM_JOB_ID}"
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
NNODES=${#NODES[@]}
HEAD=${NODES[0]}                                        # the batch script runs on this node
HEAD_IP=$(ip -4 -o addr show "$MGMT_IF" | awk '{print $4}' | cut -d/ -f1)

# TORCHINDUCTOR_COMPILE_THREADS=1: otherwise every process that uses torch.compile (vLLM, the trainer)
# keeps a pool of ~20 compile workers of ~0.4 GB each, idle after compiling. On the GB10 that memory
# is taken from vLLM's KV cache. Cost: a slower first compile (results are cached in ~/gb10/cache).

# MALLOC_MMAP_THRESHOLD_=1048576: glibc keeps part of a process's freed CPU memory for reuse instead of
# returning it. A fixed 1 MiB threshold makes every allocation of 1 MiB or more a separate mapping that
# goes back to the system as soon as it's freed. On the GB10 that memory is shared with the GPU.
# (It doesn't remove the head node's startup excess.)

# ---- functions that run on each node (shipped with: bash -c "$(declare -f fn); fn args") ----

node_start() {
  local name=$1 image=$2 mgmt_if=$3 head_ip=$4 job=$5 c
  mkdir -p "$HOME/gb10/cache"
  # Slurm gave this job the node exclusively, so any gb10-<user>-<jobid> container here is a leftover
  # (e.g. a job cancelled during startup). Remove it, or its Ray would block port 6379.
  for c in $(docker ps -a --format '{{.Names}}' | grep -E '^gb10-.+-[0-9]+(-mon)?$'); do
    [ "$c" = "$name" ] || [ "$c" = "$name-mon" ] && continue
    echo "$(hostname): removing leftover container $c"
    docker exec "$c" ray stop --force >/dev/null 2>&1 || true
    docker rm -f "$c" >/dev/null 2>&1 || true
  done
  docker rm -f "$name" >/dev/null 2>&1 || true
  # Drop the page cache. On the GB10, CUDA allocations can't take memory the kernel holds as file
  # cache, so cached files (the model, data, and on the NFS server everything other nodes read)
  # make vLLM run out of memory at startup. Writing drop_caches needs root; a throwaway privileged
  # container provides it. It only discards clean copies of files already on disk.
  local before; before=$(free -g | awk '/^Mem:/{print $6}')
  docker run --rm --privileged --entrypoint sh "$image" -c 'sync; echo 3 > /proc/sys/vm/drop_caches' \
    || echo "$(hostname): WARNING: could not drop page cache"
  echo "$(hostname): page cache ${before} GB -> $(free -g | awk '/^Mem:/{print $6}') GB"
  docker run -d --name "$name" --label "slurm_job=$job" --label "slurm_user=$USER" \
    --gpus all --network host --ipc host \
    --device /dev/infiniband --cap-add IPC_LOCK \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /shared:/shared -v "$HOME/gb10/cache:/root/.cache" \
    -e NCCL_SOCKET_IFNAME="$mgmt_if" -e GLOO_SOCKET_IFNAME="$mgmt_if" \
    -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_NET_PLUGIN=none \
    -e RAY_ADDRESS="$head_ip:6379" \
    -e TORCHINDUCTOR_COMPILE_THREADS=1 \
    -e MALLOC_MMAP_THRESHOLD_=1048576 \
    -e HF_TOKEN="$(cat "$HOME/.hf_token" 2>/dev/null || true)" \
    -e WANDB_API_KEY="$(cat "$HOME/.wandb_api_key" 2>/dev/null || true)" \
    "$image" sleep infinity >/dev/null
  echo "$(hostname): container $name started"
}

node_monitor() {   # privileged sidecar: memory log every 5 s, and keeps the page cache small
  # Log columns: time (host clock), used MB, available MB, file cache MB (host memory = CPU and GPU on the GB10).
  # CUDA on the GB10 can't use memory the kernel holds as file cache, and the cache refills during
  # a run (checkpoints written to /shared land in the NFS server's cache, the model read at startup in
  # every node's). Whenever file cache passes 4 GB it is dropped: that only discards clean copies of
  # files already on disk. Ray's shared memory (also counted as "cache" by free) is left alone.
  local name=$1 image=$2 dir=$3 job=$4
  docker rm -f "$name-mon" >/dev/null 2>&1 || true
  docker run -d --name "$name-mon" --privileged --label "slurm_job=$job" --label "slurm_user=$USER" \
    -v /shared:/shared -v /etc/localtime:/etc/localtime:ro --entrypoint bash "$image" -c "
    log=$dir/$job-mem-$(hostname).log; mkdir -p $dir
    echo 'time used_MB available_MB filecache_MB' >> \$log
    while true; do
      read -r used avail < <(free -m | awk '/^Mem:/{print \$3, \$7}')
      cache=\$(awk '/^(Buffers|Cached):/{c+=\$2} /^Shmem:/{c-=\$2} END{print int(c/1024)}' /proc/meminfo)
      echo \"\$(date +%T) \$used \$avail \$cache\" >> \$log
      if [ \"\$cache\" -gt 4096 ]; then sync; echo 1 > /proc/sys/vm/drop_caches; fi
      sleep 5
    done" >/dev/null
}

node_ray() {
  local name=$1 head=$2 head_ip=$3 mgmt_if=$4 ip
  ip=$(ip -4 -o addr show "$mgmt_if" | awk '{print $4}' | cut -d/ -f1)
  if [ "$(hostname)" = "$head" ]; then
    if ss -ltn 2>/dev/null | grep -q ':6379 '; then
      echo "$(hostname): ERROR: port 6379 is already in use, probably Ray started outside Slurm on this node:"
      ss -ltnp 2>/dev/null | grep ':6379 ' || true
      return 1
    fi
    docker exec "$name" env -u RAY_ADDRESS ray start --head --node-ip-address="$ip" --port=6379 \
      --num-gpus=1 --disable-usage-stats >/dev/null \
      || { echo "$(hostname): ERROR: Ray head failed to start"; return 1; }
  else
    sleep 10   # let the head come up first
    docker exec "$name" env -u RAY_ADDRESS ray start --address="$head_ip:6379" --node-ip-address="$ip" \
      --num-gpus=1 --disable-usage-stats >/dev/null \
      || { echo "$(hostname): ERROR: Ray worker failed to join $head_ip:6379"; return 1; }
  fi
  echo "$(hostname): Ray started on $ip"
}

node_stop() {
  docker rm -f "$1-mon" >/dev/null 2>&1 || true
  docker exec "$1" ray stop --force >/dev/null 2>&1 || true
  docker rm -f "$1" >/dev/null 2>&1 && echo "$(hostname): container $1 removed"
}

# ---- used by the batch scripts (run on the head node) ----

on_all() {   # run a command once on every node of the job
  srun --overlap --nodes="$NNODES" --ntasks-per-node=1 "$@"
}

start_containers() {
  on_all bash -c "$(declare -f node_start); node_start $NAME $IMAGE $MGMT_IF $HEAD_IP $SLURM_JOB_ID"
  on_all bash -c "$(declare -f node_monitor); node_monitor $NAME $IMAGE $LOG_DIR $SLURM_JOB_ID"
  echo "Memory log per node: ${LOG_DIR#$REPO/}/$SLURM_JOB_ID-mem-<host>.log"
}

start_ray() {
  on_all bash -c "$(declare -f node_ray); node_ray $NAME $HEAD $HEAD_IP $MGMT_IF"
  local gpus=0
  for _ in $(seq 30); do
    gpus=$(docker exec "$NAME" python -c "import ray; ray.init(logging_level='ERROR'); \
print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null | tail -1) || gpus=0
    [ "${gpus:-0}" -ge "$NNODES" ] && break
    sleep 5
  done
  echo "Ray cluster: $gpus GPU(s) on $NNODES node(s), head $HEAD ($HEAD_IP)"
  [ "${gpus:-0}" -ge "$NNODES" ] || { echo "ERROR: not all Ray workers joined"; return 1; }
}

cleanup() {
  trap - EXIT TERM INT
  echo "=== cleaning up $NAME"
  # Hand files the job created under the repo back to you (the container runs as root)
  docker exec "$NAME" bash -c "cd '$REPO' && for d in logs checkpoints data outputs; do \
    [ -e \"\$d\" ] && chown -R $(id -u):$(id -g) \"\$d\"; done; true" 2>/dev/null || true
  for n in "${NODES[@]}"; do
    # srun works while the job is alive; after scancel or a time limit it may be refused, so fall back to ssh
    srun --overlap --nodes=1 --ntasks=1 -w "$n" bash -c "$(declare -f node_stop); node_stop $NAME" 2>/dev/null \
      || ssh -o BatchMode=yes -o ConnectTimeout=5 "$n" "$(declare -f node_stop); node_stop $NAME" \
      || echo "WARNING: could not remove $NAME on $n; remove it with: ssh $n docker rm -f $NAME"
  done
}
trap cleanup EXIT
trap 'exit 143' TERM INT   # scancel / time limit -> run cleanup via the EXIT trap
