# Site gb10: the three Dell GB10s

How GPU jobs run here, how to set the site up, and what to do when something goes wrong. The settings are in
`site.yaml` (hardware, Slurm, vLLM) and `site.sh` (Docker image, job containers); how sites work in general:
[docs/sites.md](../../docs/sites.md).

## What the scripts expect

| | |
|---|---|
| Scheduler | Slurm, a partition `batch` (`site.yaml`; the `#SBATCH` lines of `ray_job.sbatch` for comparison runs), whole nodes (`--exclusive`, one GPU each) |
| Shared disk | `/shared`, the same on every node (NFS is fine). The repo, models, data and logs live there; home folders may be local |
| Software | Docker on every node, with the NVIDIA container toolkit, and the image from `docker/Dockerfile` |
| Layout | `sites/gb10/cluster.env` (copy `cluster.env.example`): node addresses, the management network interface, the image name |
| Secrets | `~/.hf_token` (Hugging Face), optional `~/.wandb_api_key`; passed into the containers, never stored in the repo |

Developed on three Dell GB10s: ARM CPU, Blackwell GPU (sm_121), 128 GB memory shared by CPU and GPU, linked by
a 200G ring for GPU traffic. Some settings are specific to that unified memory (dropping the page cache, vLLM's
memory share); on GPUs with their own memory they are harmless but can be relaxed.

**Rule for everyone sharing the nodes: GPU work goes through Slurm.** Containers or Ray started over plain SSH
are invisible to Slurm and collide with other people's jobs.

## The image

`sites/gb10/docker/Dockerfile` starts from NVIDIA's NGC vLLM container (`nvcr.io/nvidia/vllm`, which has torch, vLLM and
FlashAttention built for the GPU) and adds verl at a pinned commit plus its pure-Python dependencies. NVIDIA's
builds are frozen, so no pip install can replace them with generic wheels. On another GPU or CPU architecture,
pick the matching NGC base image (`BASE_IMAGE`).

```bash
bash sites/gb10/build_image.sh   # builds here, then copies to cluster.env's IMAGE_COPY_TO nodes
```

Without `IMAGE_COPY_TO`, build on every node or copy the image yourself (`docker save | ssh <node> docker load`).

## How a job works

1. Slurm allocates whole nodes.
2. On each node, `sites/gb10/slurm_lib.sh` removes leftover containers of earlier jobs, drops the page cache, and
   starts a container `gb10-<user>-<jobid>` with `/shared` mounted, the RDMA devices passed in, and NCCL
   settings for the management interface.
3. Training jobs (`ray_job.sbatch`) start Ray: the head on the first node, workers on the others. If a
   node fails to start or join, the job stops with an error. Measurement tasks (`curate/jobs/task.sh`, through
   `site.sh`) need no Ray: one node, one vLLM engine.
4. The command runs inside the container on the first node.
5. A sidecar container logs each node's memory every 5 s to `logs/slurm/<run>/<jobid>-mem-<host>.log` (time,
   used MB, available MB, file cache MB) and keeps the page cache small.
6. On exit, failure, `scancel` or time limit: files the job wrote under the repo are given back to you (the
   containers run as root), Ray stops and the containers are removed on every node.

Per node, `~/gb10/cache` is mounted as the container's `~/.cache` (Hugging Face downloads, vLLM and FlashInfer
compile caches), so the second job on a node starts faster.

Job output goes to `logs/slurm/<run>/`: `measure-<campaign>-<model>-<stage>/<array>_<task>.out` (and `submit.sh`) for measurement,
`<run name>/<jobid>.out` for training. The memory logs are next to them.

## Measured here

- Prelude 9B, math, 4096-token answers: ~1,550 tokens/s per GB10 with 512 answers generated at once
  (docs/results/math_v1.md).

## Useful commands

```bash
squeue                                                  # the queue (PD = waiting, R = running)
bin/curate status <campaign>                            # measurement progress and time left
tail -f logs/<run>/training.log                         # a comparison run's training output
sort -k2 -n logs/slurm/<run>/<jobid>-mem-<host>.log | tail -1   # a node's peak memory
scancel <jobid>                                         # stop a job; its containers are removed
bash sites/gb10/cleanup_containers.sh                   # remove your leftover containers on all nodes
sbatch sites/gb10/nccl_check.sbatch                     # GPU-to-GPU bandwidth between the nodes
```

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Job stays `PD` | Nodes busy (`squeue`). A 3-node job waits until all three are free |
| `Missing sites/gb10/cluster.env` | `cp sites/gb10/cluster.env.example sites/gb10/cluster.env` and fill it in |
| `port 6379 is already in use` | Ray running outside Slurm on that node (started over SSH). Leftovers of your own jobs are removed at job start |
| Ray `OutOfMemoryError ... node running low on memory` | The node's memory log shows which phase. For comparison runs, lower vLLM's share (`actor_rollout_ref.rollout.gpu_memory_utilization`, 0.35 by default) or use more nodes. On the GB10s, two nodes with 4096-token answers needed 0.35 instead of 0.45 |
| `Free memory on device ... is less than desired GPU memory utilization` | vLLM's startup check: lower `gpu_memory_utilization`, or `vllm.gpu_memory_utilization` in `site.yaml` for measurement |
| `CUDA error: out of memory` while vLLM starts | The page cache. Check the `page cache X GB -> Y GB` lines at the top of the job output; Y should be a few GB |
| Measurement hangs at startup | torch.compile hung on the GB10s; measurement runs in eager mode (`vllm.enforce_eager: true` in `site.yaml`) |
| `PTX was compiled with an unsupported toolchain` | FlashAttention kernels newer than the driver; measurement uses `vllm.attention_backend: TRITON_ATTN` (`site.yaml`) |
| `FileNotFoundError: ... checkpoints/<run>/...` at a save | NFS: all nodes create the checkpoint folder at once. Fixed in the image (`sites/gb10/docker/patches/nfs_mkdir.py`); rebuild an older image |
| `Permission denied` in the repo | Files from an old job owned by root: `sudo chown -R $USER: <folder>` |
| Slow vLLM start (minutes) | The first job on a node compiles kernels; cached afterwards |
| `NCCL WARN Call to ibv_query_port_speed failed` | Harmless |
| `Attempted to load weight ... float32 into parameter ... bfloat16` | Harmless: the trainer's fp32 weights are cast to bf16 for vLLM |

## Known issues

- **NCCL reaches about half the expected ring bandwidth on the GB10s** (~11 GB/s all-reduce bus bandwidth between
  the containers, where ~24 GB/s is reported elsewhere for a 3-node ring). Usable; worth investigating.
- **Ray runs without authentication** inside jobs: fine on a trusted internal network.
- **Containers run as root.** Job outputs under the repo are given back at the end of each job, but files in
  `~/gb10/cache` stay owned by root.
