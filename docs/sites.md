# Sites: running on any cluster

The pipeline runs on any Slurm GPU cluster (and on one machine without a scheduler). Everything that differs
between clusters lives in one folder per cluster, `sites/<site>/`; nothing in `curate/` knows about a particular
cluster. A port to a new cluster is a new site folder, plus a model profile if the model is new.

## The split

| Layer | Where | Knows about |
|---|---|---|
| pipeline | `curate/*.py` | campaigns, models, answers, rewards. Never a cluster |
| launcher | `curate/launch.py` | turns a GPU stage into a job file from the site's `site.yaml` |
| job task | `curate/jobs/task.sh` | starts the runtime, runs `python -m curate ...`, cleans up |
| runtimes | `sites/runtimes/{docker,apptainer,venv}.sh` | how to run a command in a container, an image or an environment |
| site | `sites/<site>/site.yaml`, `site.sh` | this cluster: scheduler options, hardware, paths, runtime, its quirks |
| entry point | `bin/curate` | picks the site, runs CPU commands in the runtime, submits GPU stages |

How a measurement stage runs:

```
bin/curate submit-measure <campaign> A
  -> (in the runtime) python -m curate submit measure ...  works out tasks, GPUs and CPUs per task from the site and
                                                            the model profile; writes logs/slurm/<run>/submit.sh
  -> (on the host)    bash logs/slurm/<run>/submit.sh       sbatch --array ... curate/jobs/task.sh measure ...
  -> (each task)      curate/jobs/task.sh                   rt_job_start; rt_job_exec python3 -m curate measure ...;
                                                            rt_job_stop on exit, scancel or time limit
```

`submit.sh` stays in the run's log folder: it is a record of exactly what was submitted, and running it again
resubmits (finished work is skipped).

**One task = one vLLM instance** = `tensor_parallel_size x pipeline_parallel_size` GPUs (model profile), on one
node. When an instance needs fewer GPUs than a node has, several tasks share a node (unless the site sets
`slurm.exclusive: true`). Instances that span nodes (e.g. an 80B+ model in bf16 on one-GPU nodes) are not
supported yet; the launcher stops with a message. Options then: FP8 weights for that site (a per-site override in
the model profile), or measuring on a site with bigger nodes.

## A site folder

`site.yaml`, the Python side (all keys: docs/configuration.md, "Site settings"; defaults: `SITE_DEFAULTS` in
`curate/config.py`):

```yaml
description: what it is
scheduler: slurm                 # or none
gpus_per_node: 4
cpus_per_node: 32
gpu_memory_gb: 64
shared_fs: /path/every/node/sees # the repo must be under it
paths: {models: /path/to/models} # {models} in model profiles
slurm: {partition: ..., account: ..., qos: null, gpu_request: "--gres=gpu:{gpus}",
        cpus_request: "--cpus-per-task={cpus}", exclusive: auto, extra: []}
measure: {max_tasks: 8, time: "24:00:00", score_workers: 6}
vllm: {gpu_memory_utilization: 0.9, attention_backend: null, enforce_eager: false, max_num_seqs: null}
env: {HF_HUB_OFFLINE: "1"}       # for jobs
```

`site.sh`, the shell side, sourced by `sites/lib.sh`: `RUNTIME` and that runtime's variables.

| Runtime | Variables | Use |
|---|---|---|
| `docker` | `IMAGE`, `DOCKER_MOUNTS` (array), `DOCKER_RUN_ARGS` (array), `CONTAINER_PREFIX` | clusters with Docker on the nodes (the GB10s) |
| `apptainer` | `SIF`, `APPTAINER_GPU` (`--nv` or `--rocm`), `BINDS` (array), `APPTAINER` | most HPC systems |
| `venv` | `VENV`, `VENV_SETUP` (e.g. `module load ...`) | clusters with modules or prepared environments; laptops |

A runtime provides `rt_cpu`, `rt_job_start`, `rt_job_exec` and `rt_job_stop`. A site with special needs defines
any of them in its `site.sh`, and the runtime leaves those alone. The GB10 site does that for jobs: its own helpers
(`sites/gb10/slurm_lib.sh`) drop the page cache, run a memory-logging sidecar and clean up containers, exactly as
before the repo became cluster-agnostic.

Everything else a cluster needs goes in its folder too: image recipes (`sites/gb10/docker/`), the training stack for
comparison runs (`sites/gb10/comparison/`: LoRA GRPO with verl and Ray; `sites/leonardo/comparison/`: oellm_grpo),
node maintenance scripts, and a README with the cluster's notes and troubleshooting.

## Forks and branches

A port can live in a fork or a branch while it is in progress. Keep its changes inside `sites/<site>/` (plus
`models/` for new models): then pulling fixes from main never conflicts. Once it works, merge the site folder into
main, so every site gets core fixes and tests and nobody maintains a long-lived fork. A change a port needs outside
its folder (a new runtime, a launcher option) belongs in main.

## Porting checklist

1. `sites/<site>/site.yaml` and `site.sh`: copy the closest site (`leonardo` and `lumi` have the hardware filled in
   and `TODO` where cluster accounts and paths go). The launcher refuses to submit while a `TODO` is left.
2. The runtime: a container image or environment with vLLM for the cluster's GPUs, this repo's dependencies
   (`pyyaml pyarrow numpy datasets math-verify huggingface_hub`), and verl's reward code (the image recipe in
   `sites/gb10/docker/Dockerfile` lists them). AMD GPUs need a ROCm build of vLLM.
3. `echo <site> > site.local` in the checkout, under `shared_fs`.
4. `bin/curate fetch curate/configs/smoke_math.yaml` on a login node (compute nodes may have no internet).
5. `bin/curate doctor curate/configs/smoke_math.yaml --gpu`: everything `ok`, and the GPU job's vLLM line shows
   answers being generated. Tune `vllm:` (memory share, attention backend, eager mode) until it does.
6. `bin/curate run python3 tests/test_curate.py`, `tests/test_sites.py`, `tests/test_reward.py`.
7. The math smoke set end to end (README, "Quick start"), with the frozen pool from `smoke/sets/`.
8. **Cross-site check:** compare with a site already validated. Pass rates per source should agree within noise
   (`bin/curate compare-models` on the two folders; GPU kernels differ, so individual answers differ, but rates
   shouldn't). Then rescore a sample of the other site's saved answers here (`rescore`): rewards must be identical.
   A difference means the reward depends on the machine (for code: timeouts).
9. Note the measured answers per GPU-hour in the site's README; it sizes campaigns there.

## Known limits

- Instances spanning nodes: not yet (see above).
- `scheduler: none` runs tasks one after the other in the foreground: for tests and single machines.
- Comparison runs (training) are per site by nature: different training stacks. The pipeline only provides the
  data, the test sets (`test-sets`) and the analysis (`compare`).
