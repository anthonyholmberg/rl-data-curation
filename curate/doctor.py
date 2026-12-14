"""`curate doctor`: is this site ready? Checks that need no GPU run where you are (bin/curate doctor); with
--gpu, bin/curate also submits a short job that checks the GPUs and that vLLM loads and runs the model with the
site's and the model profile's settings (`doctor --in-job`). Run it once per new site, new image or new model.
"""
from __future__ import annotations

import importlib
import os
import time
from pathlib import Path

from .config import REPO, pooldir

OK, WARN, FAIL = "ok", "warn", "FAIL"


def _check(results, name, status, detail=""):
    results.append((name, status, detail))
    print(f"  {status:<5} {name}{': ' + detail if detail else ''}", flush=True)


def _module(name):
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "") or "present"
    except Exception as e:   # noqa: BLE001 (any import failure is the answer)
        return None if isinstance(e, ImportError) else f"broken: {type(e).__name__}: {e}"[:120]


def doctor(cfg: dict | None, site: dict, in_job: bool = False) -> int:
    results = []
    where = "in a job" if in_job else "here"
    print(f"site {site['name']} ({site.get('description') or site['scheduler']}), checks {where}:")
    _check(results, "runtime", OK, os.environ.get("CURATE_RUNTIME", "(not started through bin/curate)"))
    shared = site.get("shared_fs")
    if shared:
        under = str(REPO).startswith(str(shared).rstrip("/") + "/")
        _check(results, "repo on the shared file system", OK if under else FAIL, f"{REPO} {'is' if under else 'is not'} under {shared}")
    for d in ("data", "logs"):
        p = REPO / d
        try:
            p.mkdir(exist_ok=True)
            t = p / f".doctor-{os.getpid()}"
            t.write_text("x")
            t.unlink()
            _check(results, f"{d}/ writable", OK)
        except OSError as e:
            _check(results, f"{d}/ writable", FAIL, str(e))
    for mod, need in (("yaml", FAIL), ("pyarrow", FAIL), ("numpy", FAIL), ("datasets", FAIL), ("math_verify", FAIL),
                      ("verl", WARN), ("torch", FAIL if in_job else WARN), ("vllm", FAIL if in_job else WARN)):
        v = _module(mod)
        bad = v is None or str(v).startswith("broken")
        _check(results, f"python module {mod}", need if bad else OK, v or "missing")
    try:
        from .common import check_reward, load_reward

        check_reward(load_reward())
        _check(results, "reward (grpo/reward.py, math-verify)", OK)
    except BaseException as e:   # check_reward exits with SystemExit
        _check(results, "reward (grpo/reward.py, math-verify)", FAIL, str(e)[:200])

    if cfg is not None:
        e, prof = cfg["engine"], cfg["model_profile"]
        model = Path(cfg["model"])
        have = (model / "config.json").exists()
        _check(results, f"model {cfg['model_name']}", OK if have else FAIL,
               f"{model}" + ("" if have else " missing: bin/curate fetch <campaign>"))
        if e["gpus"] > site["gpus_per_node"]:
            _check(results, "instance fits a node", FAIL, f"{e['gpus']} GPUs per instance, {site['gpus_per_node']} per node")
        else:
            _check(results, "instance fits a node", OK, f"{e['gpus']} of {site['gpus_per_node']} GPUs per node")
        if prof.get("params_b") and site.get("gpu_memory_gb"):
            bytes_per = 1 if (e.get("quantization") or "").lower().startswith("fp8") else 2
            need = prof["params_b"] * bytes_per
            have_gb = e["gpus"] * site["gpu_memory_gb"] * float(e["gpu_memory_utilization"])
            st = OK if need < 0.8 * have_gb else WARN if need < have_gb else FAIL
            _check(results, "weights fit vLLM's memory share", st,
                   f"~{need:.0f} GB of weights, {have_gb:.0f} GB for vLLM ({e['gpus']} x {site['gpu_memory_gb']} GB x "
                   f"{e['gpu_memory_utilization']}); the rest is KV cache")
        from .pool import frozen_path

        fp = frozen_path(cfg)
        if fp is not None:
            _check(results, "frozen pool", OK if fp.exists() else WARN,
                   str(fp) + ("" if fp.exists() else " not there yet: `pool` builds it, `freeze` saves it"))
        if (pooldir(cfg) / "pool.parquet").exists():
            _check(results, "pool", OK, str(pooldir(cfg) / "pool.parquet"))
        else:
            from .config import source_cache
            from .sources import cached

            missing = [s["name"] for s in cfg["sources"] if s.get("enabled", True)
                       and not cached(s, source_cache(cfg)).exists()]
            _check(results, "source data cached (offline-ready)", WARN if missing else OK,
                   ("missing: " + ", ".join(missing) + " (bin/curate fetch <campaign>)") if missing else "")

    if in_job:
        _gpu_checks(results, cfg)
    fails = sum(s == FAIL for _, s, _ in results)
    warns = sum(s == WARN for _, s, _ in results)
    print(f"\n{fails} failure(s), {warns} warning(s)")
    return 1 if fails else 0


def _gpu_checks(results, cfg):
    try:
        import torch

        n = torch.cuda.device_count()
        name = torch.cuda.get_device_name(0) if n else "-"
        need = cfg["engine"]["gpus"] if cfg else 1
        _check(results, "GPUs visible", OK if n >= need else FAIL, f"{n} x {name} (instance needs {need})")
    except Exception as e:   # noqa: BLE001
        _check(results, "GPUs visible", FAIL, str(e)[:200])
        return
    if cfg is None:
        return
    try:
        from vllm import SamplingParams

        from .measure import VLLMGenerator

        t0 = time.time()
        gen = VLLMGenerator(cfg)
        load = time.time() - t0
        msgs = [{"role": "user", "content": cfg["prompt"]["instruction"] + "What is 2 + 3?"}]
        ids = gen.prompt_ids(msgs)
        t0 = time.time()
        out = gen.llm.generate([{"prompt_token_ids": ids}], SamplingParams(n=8, max_tokens=256, temperature=1.0, seed=0))
        secs = time.time() - t0
        toks = sum(len(o.token_ids) for o in out[0].outputs)
        _check(results, "vLLM loads and generates", OK,
               f"loaded in {load:.0f} s; 8 answers, {toks} tokens in {secs:.1f} s. First answer: "
               + repr(out[0].outputs[0].text[-120:]))
    except Exception as e:   # noqa: BLE001
        _check(results, "vLLM loads and generates", FAIL, f"{type(e).__name__}: {e}"[:300])
