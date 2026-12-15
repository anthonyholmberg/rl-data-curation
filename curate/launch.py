"""GPU work as jobs for the site's scheduler.

`python -m curate submit <what> <config>` (normally through `bin/curate submit-measure` / `bin/curate doctor --gpu`)
works out the job (tasks, GPUs per task, CPUs, time limit, scheduler options from the site) and writes
logs/slurm/<run>/submit.sh. bin/curate then runs that file on the host: the scheduler's commands (sbatch) are
not inside the container the Python code runs in. The file stays next to the job's logs as a record of exactly
what was submitted, and can be run again by hand to resume.

Every task runs curate/jobs/task.sh, which starts the site's runtime (a container, an Apptainer image or a
venv), runs `python -m curate <command>` in it and cleans up. Measurement tasks take their shard from
SLURM_ARRAY_TASK_ID.

A task is one vLLM instance: tensor_parallel_size x pipeline_parallel_size GPUs (model profile), on one node.
Several tasks share a node when an instance needs fewer GPUs than a node has (and the site doesn't set
slurm.exclusive: true). Instances spanning nodes (pipeline parallelism over nodes, e.g. an 80B+ model on
one-GPU nodes) need Ray across the job's nodes; not implemented yet: the launcher stops with a message.
"""
from __future__ import annotations

import shlex
import time
from pathlib import Path

from . import config
from .config import REPO

JOB_SCRIPT = "curate/jobs/task.sh"


def task_resources(cfg: dict) -> dict:
    site, e = cfg["site"], cfg["engine"]
    gpus, gpn = int(e["gpus"]), int(site["gpus_per_node"])
    if gpus > gpn:
        raise SystemExit(
            f"{cfg['model_name']} needs {gpus} GPUs per instance (TP {e['tensor_parallel_size']} x PP "
            f"{e['pipeline_parallel_size']}), more than a {site['name']} node has ({gpn}). Instances spanning nodes "
            "aren't supported yet: lower the parallelism for this site in the model profile (sites: {"
            f"{site['name']}: {{vllm: ...}}}}), e.g. with FP8 weights, or measure on a site with bigger nodes.")
    if gpn % gpus:
        print(f"note: {gpus} GPUs per instance doesn't divide the {gpn} GPUs of a node; some GPUs stay idle")
    cpus = max(1, int(site["cpus_per_node"]) * gpus // gpn)
    excl = site["slurm"].get("exclusive", "auto")
    exclusive = gpus == gpn if excl == "auto" else bool(excl)
    return {"gpus": gpus, "cpus": cpus, "exclusive": exclusive, "per_node": gpn // gpus}


def _sbatch_options(cfg: dict, run: str, log: Path, tasks: int | None, max_parallel: int, time_limit: str) -> list[str]:
    sl = cfg["site"]["slurm"]
    res = task_resources(cfg)
    opts = [f"--job-name={run}", f"--output={log}/" + ("%A_%a.out" if tasks else "%j.out"), f"--time={time_limit}",
            "--nodes=1", "--ntasks=1"]
    if sl.get("gpu_request"):
        opts.append(sl["gpu_request"].format(gpus=res["gpus"]))
    if sl.get("cpus_request"):
        opts.append(sl["cpus_request"].format(cpus=res["cpus"]))
    if res["exclusive"]:
        opts.append("--exclusive")
    for key in ("partition", "account", "qos"):
        if sl.get(key):
            opts.append(f"--{key}={sl[key]}")
    opts += list(sl.get("extra") or [])
    if tasks:
        opts.append(f"--array=0-{tasks - 1}%{max(1, max_parallel)}")
    return opts


def write_submit(cfg: dict, run: str, command: list[str], tasks: int | None = None, max_parallel: int = 1,
                 time_limit: str | None = None, note: str = "") -> Path:
    """logs/slurm/<run>/submit.sh: a job of `tasks` array tasks (None: a single task) running
    `python -m curate <command>` through curate/jobs/task.sh."""
    site = cfg["site"]
    todo = [k for k, v in (("shared_fs", site.get("shared_fs")), *site["paths"].items(), *site["slurm"].items())
            if isinstance(v, str) and "TODO" in v]
    if todo:
        raise SystemExit(f"site {site['name']} is not set up yet: TODO in {', '.join(todo)} "
                         f"(sites/{site['name']}/site.yaml; checklist in docs/sites.md)")
    shared = site.get("shared_fs")
    if shared and site["scheduler"] != "none" and not str(REPO).startswith(str(shared).rstrip("/") + "/"):
        raise SystemExit(f"The repo must be under {shared} (site {site['name']}: shared_fs) so every node sees it; "
                         f"it is at {REPO}")
    log = config.LOGS / "slurm" / run
    log.mkdir(parents=True, exist_ok=True)
    time_limit = time_limit or site["measure"]["time"]
    env = {"CURATE_SITE": site["name"], "CURATE_MODEL": cfg["model_profile"]["name"]
           if (config.MODELS / f"{cfg['model_profile']['name']}.yaml").exists() else cfg["model"],
           "CURATE_RUN": run, "CURATE_REPO": str(REPO), "LOG_DIR": str(log), "CURATE_LOGS": str(config.LOGS)}
    env.update({k: str(v) for k, v in (site.get("env") or {}).items()})
    q = shlex.quote
    args = " ".join(q(a) for a in command)
    lines = ["#!/bin/bash",
             f"# {run}: written by `python -m curate submit` at {time.strftime('%Y-%m-%d %H:%M')} for site "
             f"{site['name']}. {note}".rstrip(),
             "# Run again (bash this-file) to resubmit: finished work is skipped.",
             "set -euo pipefail", f"cd {q(str(REPO))}"]
    lines += [f"export {k}={q(v)}" for k, v in env.items()]
    lines.append(f"export CURATE_PASS_ENV={q(' '.join(env))}   # passed into the runtime (containers)")
    if site["scheduler"] == "slurm":
        opts = _sbatch_options(cfg, run, log, tasks, max_parallel, time_limit)
        lines.append("sbatch " + " ".join(q(o) for o in opts) + f" {JOB_SCRIPT} {args}")
    elif site["scheduler"] == "none":
        n = tasks or 1
        lines += [f"for i in $(seq 0 {n - 1}); do",
                  ("  SLURM_ARRAY_TASK_ID=$i " if tasks else "  ") + f"bash {JOB_SCRIPT} {args} 2>&1 | tee \"$LOG_DIR/local_$i.out\"",
                  "done"]
    else:
        raise SystemExit(f"site {site['name']}: unknown scheduler {site['scheduler']!r} (slurm, none)")
    path = log / "submit.sh"
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o755)
    return path


def submit_measure(cfg: dict, stage: str, max_tasks: int | None = None, time_limit: str | None = None,
                   fake: bool = False) -> Path | None:
    from .measure import stage_shards

    site_tasks = int(max_tasks or cfg["site"]["measure"]["max_tasks"])
    shards, left = stage_shards(cfg, stage, site_tasks)
    if not shards:
        print(f"stage {stage}: nothing left to measure")
        return None
    model = Path(cfg["model"])
    if not fake and not (model / "config.json").exists():
        raise SystemExit(f"Missing model at {model}: `bin/curate fetch {cfg['config_path']}` downloads it "
                         f"(model profile {cfg['model_name']}: hf_id, path)")
    res = task_resources(cfg)
    max_tasks = int(max_tasks or cfg["site"]["measure"]["max_tasks"])
    run = f"measure-{cfg['name']}-{cfg['model_name']}-{stage}"
    cmd = ["measure", str(Path(cfg["config_path"]).resolve()), "--stage", stage, "--num-shards", str(shards)]
    if fake:
        cmd.append("--fake")
    path = write_submit(cfg, run, cmd, tasks=shards, max_parallel=max_tasks, time_limit=time_limit,
                        note=f"Stage {stage}: {left} problems in {shards} task(s).")
    print(f"Stage {stage}: {left} problems in {shards} task(s) of {res['gpus']} GPU(s) each, at most {max_tasks} at a "
          f"time ({cfg['site']['name']}). Job output: logs/slurm/{run}/")
    return path


def submit_doctor(cfg: dict) -> Path:
    run = f"doctor-{cfg['site']['name']}-{cfg['model_name']}"
    cmd = ["doctor", str(Path(cfg["config_path"]).resolve()), "--in-job"]
    path = write_submit(cfg, run, cmd, tasks=None, time_limit="00:30:00",
                        note="GPU check: GPUs visible, vLLM loads the model and generates.")
    print(f"GPU check of {cfg['model_name']} on {cfg['site']['name']}. Job output: logs/slurm/{run}/")
    return path
