"""Tests for what makes the pipeline cluster- and model-agnostic: campaign / model profile / site loading, the
launcher's job files for different sites, frozen pools, per-task file merging, the old-layout migration, the
per-model summary and compare-models, and the whole pipeline through bin/curate on the `local` site (the real
shell scripts: bin/curate, sites/lib.sh, the venv runtime, curate/jobs/task.sh) with --fake measurement.
No GPU, no network, no scheduler.

    bin/curate run python3 tests/test_sites.py              (in the site's runtime)
    PYTHONPATH=tests/stubs python3 tests/test_sites.py      (without verl installed)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("USER", "tester")

import yaml  # noqa: E402

from curate import config, estimate, launch, measure, migrate, pool, report, select, summary  # noqa: E402
from curate.common import read_parquet  # noqa: E402

sys.path.insert(0, str(REPO / "tests"))
from test_curate import check, make_data  # noqa: E402


def write_yaml(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj, sort_keys=False))
    return path


def campaign(tmp: Path, name="camp", **extra) -> Path:
    cfg = {"name": name, "workdir": str(tmp / "work" / "{name}"), "source_cache": str(tmp / "cache"),
           "model": "tiny",
           "sources": [{"name": "s1", "kind": "json", "path": str(tmp / "s1.jsonl"), "problem": "q", "answer": "a",
                        "where": {"keep": "yes"}, "max_problems": 120},
                       {"name": "s2", "kind": "parquet", "path": str(tmp / "s2.parquet"), "problem": "problem",
                        "answer": "solution", "answer_from": "boxed", "max_problems": 60}],
           "stage_a": {"n": 4}, "stage_b": {"n": 8, "min_band_prob": 0.25},
           "select": {"target_size": 40, "heldout_size": 10, "max_source_share": 0.8},
           "measure": {"shard_problems": 70, "flush_seconds": 0}}
    cfg.update(extra)
    return write_yaml(tmp / f"{name}.yaml", cfg)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="curate-sites-"))
    saved = (config.SITES, config.MODELS, config.LOGS)
    try:
        make_data(tmp)
        # test sites and models next to the real ones (copied), so the real ones are tested too
        sites, models = tmp / "sites", tmp / "models"
        shutil.copytree(REPO / "sites", sites)
        shutil.copytree(REPO / "models", models)
        config.SITES, config.MODELS, config.LOGS = sites, models, tmp / "logs"
        write_yaml(sites / "quad" / "site.yaml", {
            "description": "4 GPUs per node", "scheduler": "slurm", "gpus_per_node": 4, "cpus_per_node": 32,
            "gpu_memory_gb": 64, "paths": {"models": str(tmp / "models_store")},
            "slurm": {"partition": "gpu", "account": "proj1", "gpu_request": "--gpus-per-node={gpus}",
                      "extra": ["--constraint=a100"]},
            "measure": {"max_tasks": 6, "time": "12:00:00", "score_workers": 4},
            "vllm": {"gpu_memory_utilization": 0.9, "max_num_seqs": 256}})
        write_yaml(models / "tiny.yaml", {"path": str(tmp / "tiny-model"), "params_b": 1})
        write_yaml(models / "mid.yaml", {"path": "{models}/mid", "params_b": 30,
                                         "vllm": {"tensor_parallel_size": 2, "max_num_seqs": 128},
                                         "sites": {"quad": {"vllm": {"dtype": "bfloat16"}}}})
        write_yaml(models / "big.yaml", {"path": "{models}/big", "params_b": 160,
                                         "vllm": {"tensor_parallel_size": 4, "pipeline_parallel_size": 2}})
        cpath = campaign(tmp)

        # ---- loading: precedence site < model < model's per-site override; folders per model
        c = config.load(cpath, site="quad", model="mid")
        e = c["engine"]
        check(e["gpus"] == 2 and e["max_num_seqs"] == 128 and e["gpu_memory_utilization"] == 0.9 and e["dtype"] == "bfloat16",
              f"engine: site settings, model on top, per-site override last ({e})")
        check(c["model"] == str(tmp / "models_store" / "mid"), f"{{models}} filled in from the site ({c['model']})")
        check(config.workdir(c) == tmp / "work" / "camp" / "mid" and config.pooldir(c) == tmp / "work" / "camp",
              "pool per campaign, measurements per model")
        check(config.load(cpath, site="none")["engine"]["dtype"] == "auto", "no per-site override on another site")
        os.environ["CURATE_SITE"], os.environ["CURATE_MODEL"] = "quad", "mid"
        c2 = config.load(cpath)
        check(c2["site"]["name"] == "quad" and c2["model_name"] == "mid", "site and model from the environment")
        del os.environ["CURATE_SITE"], os.environ["CURATE_MODEL"]
        c3 = config.load(cpath, model=str(tmp / "some" / "ckpt-7"))
        check(c3["model_name"] == "ckpt-7" and config.workdir(c3).name == "ckpt-7", "a model folder as an ad-hoc profile")
        for bad, why, needle in (({"measure": {"max_nodes": 3}}, "a moved hardware key", "max_tasks"),
                                 ({"decontaminate": {"sets": []}}, "decontaminate.sets", "evalsets"),
                                 ({"model": "nope"}, "an unknown model", "unknown model")):
            try:
                config.load(campaign(tmp, "bad", **bad), site="quad")
                check(False, f"{why} refused")
            except SystemExit as err:
                check(needle in str(err), f"{why} refused ({str(err)[:90]})")
        try:
            config.load(cpath, site="atlantis")
            check(False, "unknown site refused")
        except SystemExit as err:
            check("unknown site" in str(err), "unknown site refused")
        for name in ("gb10", "leonardo", "lumi", "local"):
            s = config.load_site(name)
            check(s["name"] == name and s["gpus_per_node"] >= 1, f"site {name} loads ({s['gpus_per_node']} GPU/node)")

        # ---- launcher: the job file per site
        sub = launch.write_submit(c, "run-x", ["measure", str(cpath), "--stage", "A", "--num-shards", "5"], tasks=5,
                                  max_parallel=6)
        text = sub.read_text()
        sb = next(line for line in text.splitlines() if line.startswith("sbatch "))
        for opt in ("--gpus-per-node=2", "--cpus-per-task=16", "--partition=gpu", "--account=proj1", "--constraint=a100",
                    "--array=0-4%6", "--time=12:00:00", "--nodes=1", "curate/jobs/task.sh measure"):
            check(opt in sb, f"quad site, 2-GPU instance: {opt}")
        check("--exclusive" not in sb, "2 GPUs of 4: the node is shared with another instance")
        check("export CURATE_SITE=quad" in text and "export CURATE_MODEL=mid" in text and "CURATE_PASS_ENV=" in text,
              "the job knows its site and model")
        c4 = config.load(cpath, site="quad", model="big")
        try:
            launch.write_submit(c4, "run-y", ["measure"], tasks=1)
            check(False, "an 8-GPU instance on 4-GPU nodes is refused")
        except SystemExit as err:
            check("aren't supported yet" in str(err), "an 8-GPU instance on 4-GPU nodes is refused with a pointer")
        on_shared = str(REPO).startswith("/shared/")   # on the GB10s themselves the gb10 site is allowed here
        for name, needle in (("leonardo", "TODO"),) + ((("gb10", "/shared"),) if not on_shared else ()):
            try:
                launch.write_submit(config.load(cpath, site=name, model="tiny"), "run-z", ["measure"], tasks=1)
                check(False, f"{name}: refused here")
            except SystemExit as err:
                check(needle in str(err), f"{name}: refused here ({str(err)[:80]})")
        g = config.load(cpath, site="gb10", model="tiny")
        g["site"]["shared_fs"] = None   # as if the repo were on /shared
        gtext = launch.write_submit(g, "run-g", ["measure"], tasks=3, max_parallel=3).read_text()
        gsb = next(line for line in gtext.splitlines() if line.startswith("sbatch "))
        check(all(o in gsb for o in ("--gres=gpu:1", "--exclusive", "--partition=batch", "--array=0-2%3", "--time=06:00:00"))
              and "--cpus-per-task" not in gsb, f"gb10 job: the same Slurm request as before ({gsb[:160]})")
        check(g["engine"]["attention_backend"] == "TRITON_ATTN" and g["engine"]["enforce_eager"]
              and g["engine"]["gpu_memory_utilization"] == 0.75 and g["engine"]["max_num_seqs"] == 512,
              "gb10: the GB10 vLLM settings, now from the site")
        kw = measure.engine_kwargs(g)
        check(kw["enforce_eager"] and kw["gpu_memory_utilization"] == 0.75 and kw["tensor_parallel_size"] == 1
              and kw["max_model_len"] == 1024 + 4096, f"vLLM arguments ({kw})")

        # ---- pool, freeze, frozen pool
        cfg = config.load(cpath, site="none")
        pool.build(cfg)
        frozen = pool.freeze(cfg, str(tmp / "sets" / "camp_v1.parquet"))
        man = json.loads(frozen.with_suffix(".json").read_text())
        check(man["problems"] == len(read_parquet(config.pooldir(cfg) / "pool.parquet")) and man["sha256"]
              and man["pool_stats"], "freeze: file + manifest (count, sha256, funnel)")
        fpath = campaign(tmp, "camp_frozen", frozen_pool=str(frozen),
                         prompt={"instruction": "Different words.\n\n"})
        fcfg = config.load(fpath, site="none")
        pool.build(fcfg)
        a = read_parquet(config.pooldir(cfg) / "pool.parquet")
        b = read_parquet(config.pooldir(fcfg) / "pool.parquet")
        check([r["extra_info"]["uid"] for r in a] == [r["extra_info"]["uid"] for r in b],
              "a campaign with frozen_pool measures exactly the frozen problems")
        check(all(r["prompt"][0]["content"].startswith("Different words.") for r in b)
              and b[0]["prompt"][0]["content"].endswith(a[0]["prompt"][0]["content"][len(cfg["prompt"]["instruction"]):]),
              "prompts re-rendered with the campaign's instruction")
        check(json.loads((config.pooldir(fcfg) / "pool_stats.json").read_text())["frozen"]["name"] == "camp_v1",
              "pool_stats records the frozen pool")
        with open(frozen, "ab") as f:
            f.write(b"x")
        try:
            pool.build(fcfg)
            check(False, "a changed frozen file is refused")
        except SystemExit as err:
            check("sha256" in str(err), "a changed frozen file is refused")

        # ---- measurement: provenance, per-task merging, compact, rates per GPU-hour
        cfg["measure"]["mode"], cfg["measure"]["chunk_problems"] = "chunks", 20   # several saves in this task
        measure.run(cfg, "A", 0, 2, fake=True)
        cfg["measure"]["mode"] = "stream"
        files = measure.chunk_files(cfg, "A")
        check(len(files) == 1 and "merged" in files[0].name, f"a task's files merged into one when it ends ({len(files)})")
        measure.run(cfg, "A", 1, 2, fake=True)
        check(len(measure.chunk_files(cfg, "A")) == 2, "one file per task")
        runs = [json.loads(x) for x in (measure.stage_dir(cfg, "A") / "runs.jsonl").read_text().splitlines()]
        check(len(runs) == 2 and runs[0]["site"] == "none" and runs[0]["model"] == "tiny" and runs[0]["reward_sha"]
              and runs[0]["code_sha"] and runs[0]["gpus"] == 1, "each task records what it ran with")
        n_done = len(measure.done_uids(cfg, "A"))
        measure.compact(cfg, "A")
        check(len(measure.chunk_files(cfg, "A")) == 1 and len(measure.done_uids(cfg, "A")) == n_done,
              "compact: one file, nothing lost")
        r = measure.rates(cfg, "A")
        check(r and r["answers"] == 4 * n_done and r["gpu_hours"] > 0, "throughput per GPU-hour")
        estimate.plan_b(cfg)
        measure.run(cfg, "B", 0, 1, fake=True)
        estimate.estimate(cfg, quiet=True)
        select.select(cfg)
        text = report.build(cfg)
        check("answers/GPU-h" in text and "TP 1, PP 1" in text, "report: compute per GPU-hour, instance shape")
        report.write(cfg)
        sj = json.loads((config.seldir(cfg) / "summary.json").read_text())
        check(sj["model"] == "tiny" and "(all)" in sj["per_source"] and sj["compute"]["A"]["answers"] > 0
              and sj["provenance"]["site"] == "none", "summary.json: per source, compute, provenance")

        # ---- a second model on the same campaign: its own folder, side by side
        write_yaml(models / "tiny2.yaml", {"path": str(tmp / "tiny2-model"), "params_b": 2})
        cfg2 = config.load(cpath, site="none", model="tiny2")
        for st in ("A",):
            measure.run(cfg2, st, 0, 1, fake=True)
        estimate.plan_b(cfg2)
        measure.run(cfg2, "B", 0, 1, fake=True)
        estimate.estimate(cfg2, quiet=True)
        select.select(cfg2)
        report.write(cfg2)
        table = summary.compare_models(cfg)
        check("| tiny | tiny2 |" in table and "pass rate (stage A answers)" in table, "compare-models: one column per model")
        check(len(read_parquet(config.workdir(cfg2) / "train.parquet")) == 40
              and (config.workdir(cfg) / "train.parquet").exists(), "each model has its own selection")

        # ---- migrate an old-layout folder
        old = tmp / "work" / "legacy"
        shutil.copytree(config.workdir(cfg), old)
        for f in ("pool.parquet", "pool_stats.json"):
            shutil.copy(config.pooldir(cfg) / f, old / f)
        lcfg = config.load(campaign(tmp, "legacy"), site="none")
        moved = migrate.migrate(lcfg)
        check("measure" in moved and (config.workdir(lcfg) / "measure").exists() and (old / "pool.parquet").exists()
              and not (old / "measure").exists(), "migrate: measurements into the model folder, pool stays")
        est_old = len(read_parquet(config.workdir(lcfg) / "estimates.parquet"))
        estimate.estimate(lcfg, quiet=True)
        check(len(read_parquet(config.workdir(lcfg) / "estimates.parquet")) == est_old, "the migrated campaign estimates again")

        # ---- the whole thing through bin/curate on the local site: the real shell scripts
        env = dict(os.environ, CURATE_LOGS=str(tmp / "shlogs"),
                   PYTHONPATH=os.pathsep.join(filter(None, [str(REPO / "tests" / "stubs"), os.environ.get("PYTHONPATH")])))
        sh = campaign(tmp, "shell", model=str(tmp / "sh-model"))   # the subprocesses see the repo's models/, not the test's

        def cur(*args, ok=True):
            p = subprocess.run([str(REPO / "bin" / "curate"), "--site", "local", *args], cwd=str(REPO), env=env,
                               capture_output=True, text=True, timeout=600)
            if ok and p.returncode != 0:
                print(p.stdout[-2000:], p.stderr[-2000:])
            return p

        steps = [("pool", str(sh)), ("submit-measure", str(sh), "A", "--fake"), ("status", str(sh)), ("plan-b", str(sh)),
                 ("submit-measure", str(sh), "B", "--fake"), ("estimate", str(sh)), ("select", str(sh)),
                 ("report", str(sh))]
        results = [cur(*s) for s in steps]
        check(all(p.returncode == 0 for p in results), "bin/curate on the local site: pool, measure A/B, estimate, select, report"
              + "".join(f"\n     {s[0]}: exit {p.returncode}" for s, p in zip(steps, results) if p.returncode))
        out = results[1].stdout
        logs = sorted((tmp / "shlogs" / "slurm").glob("measure-shell-sh-model-A/*"))
        check(any(f.name == "submit.sh" for f in logs) and any(f.name.startswith("local_") for f in logs)
              and "shard 0 of" in out, f"the job file and the task's output in logs/slurm/<run>/ ({[f.name for f in logs]})")
        check("one task = one vLLM instance" in results[2].stdout, "status through bin/curate")
        again = cur("submit-measure", str(sh), "A", "--fake")
        check(again.returncode == 0 and "nothing left to measure" in again.stdout, "resubmitting a finished stage does nothing")
        doc = cur("doctor", str(sh), ok=False)
        check("runtime" in doc.stdout and "reward" in doc.stdout and "model sh-model" in doc.stdout,
              "doctor runs through bin/curate (the made-up model folder is reported missing)")
        nosite = subprocess.run([str(REPO / "bin" / "curate"), "status", str(sh)], cwd=str(tmp),
                                env={k: v for k, v in env.items() if k != "CURATE_SITE"}, capture_output=True, text=True)
        check(nosite.returncode != 0 and ("which cluster" in nosite.stderr or (REPO / "site.local").exists()),
              "bin/curate without a site asks for one")
    finally:
        config.SITES, config.MODELS, config.LOGS = saved
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{check.failures} failure(s)")
    raise SystemExit(1 if check.failures else 0)


if __name__ == "__main__":
    main()
