"""Configuration: a campaign (what to measure), a model profile (which model) and a site (which cluster).

    campaign  curate/configs/<name>.yaml   data, prompt, sampling, reward, selection. The same on every cluster.
    model     models/<name>.yaml           checkpoint, revision, parallelism (TP/PP), dtype: what depends on the model.
    site      sites/<name>/site.yaml       scheduler, GPUs and CPUs per node, paths, vLLM workarounds, time limits.

load(campaign, site=..., model=...) merges them into one dict. The site comes from the argument, else $CURATE_SITE
(bin/curate sets it from --site or the file site.local), else a neutral built-in site (CPU stages need none).
The model comes from the argument, else $CURATE_MODEL, else the campaign's `model:` (a profile name, or a path to a
model folder for a one-off run).

Folders: the pool belongs to the campaign, data/curation/<campaign>/ (pooldir). Measurements and everything
computed from them belong to the campaign *and* the model, data/curation/<campaign>/<model>/ (workdir), so the
same campaign can be measured for a 9B, a 30B and an 80B model side by side. A selection variant
(`select.variant`) writes to <workdir>/selections/<variant>/ (seldir).

`base: other.yaml` (path relative to this file) starts from another campaign: everything not set here is the
base's. With the base's `name`, the pool and measurements are shared; `select.variant` keeps this config's
estimates, selection, test sets and report apart (e.g. a selection for groups of 16 from the same answers).
Values may use environment variables ($USER); `name` defaults to the config file's stem.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
INSTRUCTION = "Solve the following math problem. Explain your reasoning and put the final answer in \\boxed{}.\n\n"
# code problems, by the kind of tests (a source's prompt.instruction, a string or {kind: text}, overrides these)
CODE_INSTRUCTIONS = {
    "stdio": ("Solve the following programming problem in Python. Your program reads from standard input and writes "
              "to standard output. Explain your approach, then give the complete program in one ```python code "
              "block.\n\n"),
    "function": ("Solve the following programming problem in Python. Explain your approach, then give your "
                 "complete solution in one ```python code block.\n\n"),
    "assert": ("Solve the following programming problem in Python. Explain your approach, then give your complete "
               "solution in one ```python code block.\n\n"),
}
# science problems (sources with verifier: science or mcqa): open answers and multiple choice
SCIENCE_INSTRUCTIONS = {
    "open": ("Solve the following science problem. Explain your reasoning and put the final answer in \\boxed{}, "
             "with its unit if it has one.\n\n"),
    "mc": ("Answer the following multiple-choice question. Explain your reasoning and put only the letter of the "
           "correct option in \\boxed{}.\n\n"),
}
# the letter in \boxed{B}, \boxed{(B)}, \boxed{\text{B}}, \boxed{B. 5 m/s}; not \boxed{Both}
MC_REGEX = r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{\s*)?\(?\s*([A-Ja-j])\b"

DEFAULTS = {
    "name": None,
    "workdir": "data/curation/{name}",   # the campaign's folder (pool); measurements go to <workdir>/<model>/
    "source_cache": "data/source",   # downloaded datasets (needed columns only), shared by campaigns
    # The model whose learning signal we measure: a profile in models/ (or a path to a model folder). Measure with
    # the checkpoint the big run starts from.
    "model": "prelude-9b",
    # Prompt and sampling must be the target run's: a pass rate measured with another prompt, temperature or
    # answer-length cap is a different number (answers cut off at max_tokens score 0, as in training).
    "prompt": {
        "instruction": INSTRUCTION,
        "chat_template_kwargs": {"enable_thinking": False},
        "max_prompt_tokens": 1024,
    },
    "sampling": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 4096},
    # rollout.n of the run the data is for: the learning signal of a problem is the chance that a group of
    # this many answers is mixed (some right, some wrong), 1 - p^G - (1-p)^G.
    "target": {"group_size": 8},
    "sources": [],
    # A frozen pool (curate freeze): a saved pool.parquet that `pool` copies instead of building, so a smoke set
    # stays the same problems for every model and every cluster (smoke/README.md).
    "frozen_pool": None,
    "seed": 0,
    "problems": {
        "min_chars": 20,
        "max_chars": 4000,
        # Problems that refer to a picture the model can't see
        "figure_patterns": ["[asy]", "<image>", "![", "shown in the figure", "shown in the diagram",
                            "as shown below", "see figure", "in the figure"],
    },
    "answers": {
        # Reference answers the reward can check reliably. Left out by default: text answers (words),
        # multiple choice and yes/no (guessable: a random answer is right 25-50% of the time, so the reward is
        # noisy), several answers in one (\"2 or 3\", \"1, 2, 5\"), proofs, empty references, and long answers.
        "allowed_types": ["integer", "decimal", "fraction", "percent", "number_unit", "closed_form",
                          "expression", "tuple_or_interval", "set"],
        "max_chars": 60,
        "audit_workers": 8,          # threads (verl's math-verify wrapper has its own process pool)
    },
    # Code problems (sources with verifier: code; curate/code_tests.py). A source can override any of these
    # in its own `code:`. The reward settings are written into every code row (extra_info.verifier_kwargs), so
    # training runs exactly the checks the measurement ran.
    "code": {
        "language": "python",
        "min_tests": 1,              # fewer tests: dropped
        "max_tests": 50,             # tests kept per problem: the first keep_first as given, then the longest inputs
        "keep_first": 5,
        "max_test_bytes": 1000000,   # all of a problem's tests (largest dropped until it fits; rows carry them)
        "drop_same_output": True,    # every expected output the same: one constant answer passes
        # the reward (grpo/code_runner.py DEFAULTS explains each)
        "cap": 15,                   # pass_cap: the 15 tests with the longest inputs (measured either way)
        "score_with": "all",         # the score: all tests, or the cap longest ("cap")
        "time_limit": 6.0, "time_factor": 3.0, "min_time": 2.0, "max_time": 20.0, "total_time": 120.0,
        "memory_mb": 4096, "float_tol": 1e-6,
        # the reference audit: trivial programs must fail, the dataset's reference solution must pass, its
        # known-wrong solutions must fail
        "audit": {"trivial": True, "gold": True, "wrong": True, "max_gold": 1, "max_wrong": 3},
        # the prompt's first lines, by kind of tests. Other languages: new texts here plus a LANGUAGES entry in
        # grpo/code_runner.py
        "instructions": CODE_INSTRUCTIONS,
    },
    # Science problems (sources with verifier: science or mcqa; curate/science.py, docs/science.md). A source can
    # override any of these in its own `science:`. The reward settings go into every row
    # (extra_info.verifier_kwargs), so training checks answers exactly as the measurement did.
    "science": {
        # reference kinds kept for open answers (a source's `kinds:` overrides): number_unit (a number with a unit
        # the reward knows), number (no unit), number_other_unit (a unit it doesn't know, e.g. "water molecules":
        # the numbers are compared alone), expression (math-verify). Others (text, formula, equation, several
        # values, yes/no, ...) are dropped and counted.
        "kinds": ["number_unit", "number", "number_other_unit", "expression"],
        # the reward (grpo/reward.py score_science): relative tolerance; also accept what rounds to the reference
        # at its own precision (at most max_round_tol); units: convert | ignore (numbers only) | strict
        "rel_tol": 0.02, "round_tol": True, "max_round_tol": 0.05, "units": "convert",
        "instructions": SCIENCE_INSTRUCTIONS,
        # more patterns of problems that need a picture (on top of problems.figure_patterns)
        "figure_patterns": ["<img", "the figure below", "the diagram below", "the graph below", "the image",
                            "shown in the graph", "the following figure", "the following diagram", "refer to the figure"],
        "mc": {
            "min_options": 4, "max_options": 10,   # questions with fewer or more options are dropped
            # selection on the knowledge part of the pass rate: with k options a model that knows nothing is right
            # 1/k of the time; q = (p - 1/k) / (1 - 1/k) replaces p in the band and the expected mixed share
            "chance_correction": True,
            # questions whose options are all numbers (with units) become open questions (options dropped, the
            # right option's value is the reference), unless the question points at its options
            "to_open": False,
            "output_regex": MC_REGEX,
            "option_format": "{letter}. {text}",   # options from a column (dict or list) under the question
        },
    },
    "dedup": {"shingle_words": 5, "num_perm": 64, "bands": 16, "near_threshold": 0.7},
    "decontaminate": {
        "ngram": 13,             # any shared 13-word sequence with an eval problem: contaminated
        "near_threshold": 0.5,   # or MinHash similarity >= this (paraphrases)
        # programming problems: compare only the statement before its input/output/examples/constraints sections,
        # whose boilerplate ("The first line contains an integer t ...") is shared by most problems
        "statement_only": False,
        "evalsets": [],          # see the math config; a set that fails to load is reported, not fatal
    },
    "stage_a": {"n": 4},
    "stage_b": {
        "n": 12,                 # more answers for the problems most likely to be learnable
        "band": [0.05, 0.9],     # "learnable": pass rate in this band
        "min_band_prob": 0.25,   # measure further if P(pass rate in band | stage A) >= this ...
        "max_problems": 0,       # ... most likely first, at most this many (0 = no cap)
        "skip_all_right": False, # leave out problems with all stage A answers right (they end up near p = 0.9)
    },
    "audit": {
        "max_miss_rate": 0.25,       # possible reward misses among a problem's answers: above -> reward_suspect
        "max_cut_off_rate": 0.5,     # answers cut off at max_tokens: above -> mostly_cut_off
        # complete answers that box several different values: above -> multi_part. A multi-part question whose
        # reference has one part's answer: the model answers every part, the reward refuses several boxed
        # answers, the problem looks unsolvable (math_v1: most "reward_suspect" problems were these)
        "max_multi_answer_rate": 0.5,
        # code: answers on which the test runner itself failed (harness_error): above -> reward_error
        "max_harness_error_rate": 0.1,
    },
    "select": {
        # "" = the campaign's own selection in the workdir; a name = <workdir>/selections/<name>/ for another
        # selection from the same measurements (other group size, band, size...); see `base` above
        "variant": "",
        "target_size": 8000,
        "heldout_size": 256,         # in-distribution test set, kept out of training: drawn from the eligible
                                     # problems, so it resembles the selection (favours the curated run a bit)
        "heldout_pool_size": 0,      # a second held-out set drawn from the whole measured pool (audit ok), like
                                     # the random baseline: neutral between the curated and the random run
        "band": [0.05, 0.9],         # posterior mean pass rate
        "min_signal": 0.4,           # expected share of mixed groups of group_size answers
        "max_source_share": 0.35,    # no source above this share of the selection
        "require_mixed": False,      # only problems with at least one right and one wrong answer measured
        # Shares of the selection per posterior-mean pass-rate bin (bins: edges below). Default: even.
        "bin_edges": [0.0, 0.25, 0.5, 0.75, 1.0],
        "bin_shares": [0.25, 0.25, 0.25, 0.25],
        # keep near copies of held-out problems (the same problem from another dataset, wrapped or marked up
        # differently, that the pool's dedup missed) out of training and the random baseline (curate/near_dups.py)
        "exclude_near_copies": False,
    },
    "measure": {
        # Hardware settings (GPU memory share, attention backend, eager mode, answers generated at once, time
        # limit, tasks at once, scoring threads) belong to the site (sites/<site>/site.yaml) and the model profile.
        "chunk_problems": 256,       # mode chunks only: problems per LLM.chat call
        "shard_problems": 2000,      # problems per array task (~1-2 h for 4 answers of math on a GB10)
        "min_shard_problems": 50,    # a smaller stage is still split over the site's concurrent tasks, down to this
        "mode": "stream",            # stream: vLLM's engine gets all problems, finished ones saved every
                                     # flush_seconds (the GPU never waits for a chunk's slowest answer);
                                     # chunks: LLM.chat per chunk_problems (fallback, ~4x slower in the smoke run)
        "flush_seconds": 120,        # a killed task loses at most this much finished work (plus what's in flight)
    },
    # Group-size scaling (plan-c, measure --stage C<answers>, scaling): a random sample of the measured pool,
    # spread over sources like the pool, topped up to `answers` answers per problem (the 4 or 12 it has are
    # reused). From those, pass@G and the share of mixed groups at G are exact for every G <= answers.
    "scaling": {"sample_size": 2000, "answers": 32, "group_sizes": [1, 2, 4, 8, 16, 32]},
    # Test sets for comparison runs (e.g. sites/gb10/comparison/submit_comparison.sh), scored before training and every few steps:
    # the held-out set(s) of `select` plus these, per_set problems each. Same entry format as sources, plus
    # `verifier` (the reward's verifier for the set, e.g. math or gsm8k).
    "test_sets": {
        "sets": [],
        "per_set": 128,
    },
}


# ---- sites and model profiles ----

SITES = REPO / "sites"
MODELS = REPO / "models"
LOGS = Path(os.environ.get("CURATE_LOGS") or REPO / "logs")   # job logs: <LOGS>/slurm/<run>/

# A site that is not set falls back to these values: enough for every CPU stage and for local tests.
SITE_DEFAULTS = {
    "name": "none",
    "description": "",
    "scheduler": "none",          # slurm, or none: jobs run one after the other on this machine (tests, laptops)
    "gpus_per_node": 1,
    "cpus_per_node": 8,
    "gpu_memory_gb": None,        # per GPU; doctor checks that the model fits
    "shared_fs": None,            # a path every node sees; the repo must be under it (e.g. /shared)
    "paths": {"models": "$HOME/models"},   # {models} in a model profile's path
    "slurm": {
        "partition": None, "account": None, "qos": None,
        "gpu_request": "--gres=gpu:{gpus}",     # or "--gpus-per-node={gpus}", "--gpus={gpus}"
        "cpus_request": "--cpus-per-task={cpus}",   # "" if the site doesn't want it
        "exclusive": "auto",      # auto: --exclusive when a task takes all GPUs of a node; true; false
        "extra": [],              # more sbatch options, e.g. ["--constraint=a100"]
    },
    "measure": {
        "max_tasks": 1,           # measurement tasks running at once (leave nodes to colleagues)
        "time": "06:00:00",       # time limit per task; an unfinished task resumes when resubmitted
        "score_workers": 8,       # threads scoring answers next to vLLM
    },
    # vLLM engine settings that depend on the hardware; a model profile can override them (per site, too)
    "vllm": {"gpu_memory_utilization": 0.9, "attention_backend": None, "enforce_eager": False,
             "max_num_seqs": None},
    "env": {},                    # environment variables for jobs (e.g. HF_HUB_OFFLINE: "1")
}

MODEL_DEFAULTS = {
    "name": None,
    "description": "",
    "path": None,                 # local model folder; {models} is the site's paths.models
    "hf_id": None,                # for `curate fetch`
    "revision": None,             # pin it: a pass rate belongs to one checkpoint
    "params_b": None,             # billions of parameters, for the reports
    "vllm": {
        "tensor_parallel_size": 1,      # GPUs per instance = tensor_parallel_size x pipeline_parallel_size
        "pipeline_parallel_size": 1,
        "dtype": "auto",
        "quantization": None,
        "extra": {},              # any other vllm.LLM argument
    },
    "sites": {},                  # per-site overrides, e.g. {gb10: {vllm: {pipeline_parallel_size: 2}}}
}

# Keys that moved from a campaign's `measure:` to the site or the model profile (old configs fail with a pointer)
MOVED_MEASURE_KEYS = {
    "gpu_memory": "site vllm.gpu_memory_utilization", "attention_backend": "site vllm.attention_backend",
    "compile": "site vllm.enforce_eager (compile: false = enforce_eager: true)",
    "max_num_seqs": "site or model vllm.max_num_seqs", "max_nodes": "site measure.max_tasks (or --max-tasks)",
    "time": "site measure.time (or --time)", "score_workers": "site measure.score_workers",
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _expand(x):
    if isinstance(x, str):
        return os.path.expandvars(x)
    if isinstance(x, list):
        return [_expand(v) for v in x]
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    return x


def _yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _check_keys(path, user: dict, defaults: dict, what: str) -> None:
    unknown = sorted(set(user) - set(defaults))
    if unknown:
        raise SystemExit(f"{path}: unknown {what} keys {unknown} (known: {', '.join(defaults)})")


def site_names() -> list[str]:
    return sorted(d.name for d in SITES.iterdir() if (d / "site.yaml").exists()) if SITES.exists() else []


def load_site(name: str | None = None) -> dict:
    """sites/<name>/site.yaml over SITE_DEFAULTS; name None or "none": the defaults (no cluster)."""
    name = name or os.environ.get("CURATE_SITE") or "none"
    if name == "none":
        return _expand(copy.deepcopy(SITE_DEFAULTS))
    path = SITES / name / "site.yaml"
    if not path.exists():
        raise SystemExit(f"unknown site {name!r}: no sites/{name}/site.yaml (sites: {', '.join(site_names())})")
    user = _yaml(path)
    _check_keys(path, user, SITE_DEFAULTS, "site")
    site = _expand(_merge(SITE_DEFAULTS, user))
    site["name"] = name
    return site


def model_names() -> list[str]:
    return sorted(f.stem for f in MODELS.glob("*.yaml")) if MODELS.exists() else []


def load_model(ref: str, site: dict) -> dict:
    """A model profile (models/<ref>.yaml) or, for a path, an ad-hoc profile named after the folder. Per-site
    overrides (`sites: {<site>: {...}}`) applied; {models} in the path filled in from the site."""
    path = MODELS / f"{ref}.yaml"
    if path.exists():
        user = _yaml(path)
        _check_keys(path, user, MODEL_DEFAULTS, "model profile")
        prof = _merge(MODEL_DEFAULTS, user)
        prof["name"] = ref
    elif "/" in ref:
        prof = _merge(MODEL_DEFAULTS, {"name": Path(ref.rstrip("/")).name, "path": ref})
    else:
        raise SystemExit(f"unknown model {ref!r}: no models/{ref}.yaml and not a path (profiles: {', '.join(model_names())})")
    prof = _merge(prof, (prof.get("sites") or {}).get(site["name"], {}))
    prof = _expand(prof)
    if prof["path"]:
        prof["path"] = prof["path"].replace("{models}", str(site["paths"]["models"]))
    if not prof["path"]:
        raise SystemExit(f"model {ref!r}: no path")
    return prof


def engine_args(site: dict, model: dict) -> dict:
    """vLLM settings for an instance: the site's hardware settings, then the model's (the model wins)."""
    e = _merge(site["vllm"], {k: v for k, v in model["vllm"].items() if v is not None or k not in site["vllm"]})
    e["gpus"] = int(e["tensor_parallel_size"]) * int(e["pipeline_parallel_size"])
    return e


# ---- campaigns ----

def _read(path: Path, seen=()) -> dict:
    user = _yaml(path)
    base = user.pop("base", None)
    if base:
        bp = (path.parent / base).resolve()
        if bp in seen:
            raise SystemExit(f"{path}: config bases form a loop ({bp})")
        user = _merge(_read(bp, seen + (bp,)), user)
    return user


def load(path: str | Path, site: str | None = None, model: str | None = None) -> dict:
    path = Path(path)
    user = _read(path.resolve(), (path.resolve(),))
    if "validation" in user:
        raise SystemExit(f"{path}: `validation:` is now `test_sets:` (and its `evalsets:` is `sets:`)")
    _check_keys(path, user, DEFAULTS, "top-level")
    moved = sorted(set((user.get("measure") or {})) & set(MOVED_MEASURE_KEYS))
    if moved:
        raise SystemExit(f"{path}: measure.{', measure.'.join(moved)} moved out of the campaign: "
                         + "; ".join(f"{k} -> {MOVED_MEASURE_KEYS[k]}" for k in moved))
    if "sets" in (user.get("decontaminate") or {}):
        raise SystemExit(f"{path}: decontaminate.sets should be decontaminate.evalsets (the sets were ignored)")
    cfg = _expand(_merge(DEFAULTS, user))
    if "$" in cfg["workdir"]:   # a variable the environment doesn't have (e.g. $USER in a container)
        raise SystemExit(f"{path}: unset environment variable in workdir: {cfg['workdir']!r}; write the path out")
    cfg["name"] = cfg["name"] or path.stem
    cfg["config_path"] = str(path)
    if not cfg["sources"] and not cfg["frozen_pool"]:
        raise SystemExit(f"{path}: no sources")
    names = [s["name"] for s in cfg["sources"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path}: source names must be unique: {names}")
    cfg["site"] = load_site(site)
    prof = load_model(model or os.environ.get("CURATE_MODEL") or cfg["model"], cfg["site"])
    if "$" in prof["path"]:
        raise SystemExit(f"model {prof['name']}: unset environment variable in its path {prof['path']!r}")
    cfg["model_profile"] = prof
    cfg["model_name"] = prof["name"]
    cfg["model"] = prof["path"]          # the model folder, as vLLM loads it
    cfg["engine"] = engine_args(cfg["site"], prof)
    return cfg


def source_cache(cfg: dict) -> Path:
    p = Path(cfg["source_cache"])
    return p if p.is_absolute() else REPO / p


def pooldir(cfg: dict) -> Path:
    """The campaign's folder: the pool (shared by every model)."""
    wd = Path(cfg["workdir"].format(name=cfg["name"]))
    return wd if wd.is_absolute() else REPO / wd


def workdir(cfg: dict) -> Path:
    """The campaign's folder for one model: measurements, estimates, selection, report."""
    return pooldir(cfg) / cfg["model_name"]


def seldir(cfg: dict) -> Path:
    """Where this config's estimates, selection, test sets and report go: the workdir, or
    <workdir>/selections/<select.variant>/ for a variant (pool and measurements stay where they are)."""
    v = cfg["select"].get("variant") or ""
    if v and ("/" in v or v.startswith(".")):
        raise SystemExit(f"select.variant must be a plain name, not {v!r}")
    d = workdir(cfg) / "selections" / v if v else workdir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    return d


def label(cfg: dict) -> str:
    """Name for runs trained on this config's selection: <name>-<model> or <name>-<model>-<variant>."""
    v = cfg["select"].get("variant") or ""
    return f"{cfg['name']}-{cfg['model_name']}" + (f"-{v}" if v else "")
