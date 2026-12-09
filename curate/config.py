"""Campaign configuration: a YAML file (curate/configs/*.yaml) merged over DEFAULTS.

One config = one campaign = one working folder (default data/curation/<name>, under data/ so Slurm jobs
hand the files back to you at the end). Everything a stage writes goes there; stages read each other's files.
Values may use environment variables ($USER); `name` defaults to the config file's stem.

`base: other.yaml` (path relative to this file) starts from another config: everything not set here is the
base's. With the base's `name`, the measurements are shared; `select.variant` then keeps this config's
estimates, selection, test sets and report apart, in <workdir>/selections/<variant>/ (e.g. a selection
for groups of 16 from the same measured answers as the one for groups of 8).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
INSTRUCTION = "Solve the following math problem. Explain your reasoning and put the final answer in \\boxed{}.\n\n"

DEFAULTS = {
    "name": None,
    "workdir": "data/curation/{name}",
    "source_cache": "data/source",   # downloaded datasets (needed columns only), shared by campaigns
    # The model whose learning signal we measure. Measure with the checkpoint the big run starts from.
    "model": "/shared/$USER/models/Prelude-SFT-Propella-Excellent-v0.2",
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
    "dedup": {"shingle_words": 5, "num_perm": 64, "bands": 16, "near_threshold": 0.7},
    "decontaminate": {
        "ngram": 13,             # any shared 13-word sequence with an eval problem: contaminated
        "near_threshold": 0.5,   # or MinHash similarity >= this (paraphrases)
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
        # Shares of the selection per posterior-mean pass-rate bin (bins: edges below). Default: even.
        "bin_edges": [0.0, 0.25, 0.5, 0.75, 1.0],
        "bin_shares": [0.25, 0.25, 0.25, 0.25],
    },
    "measure": {
        "gpu_memory": 0.75,          # vLLM's share of the GB10's 128 GB (no trainer next to it)
        "chunk_problems": 256,       # mode chunks only: problems per LLM.chat call
        "shard_problems": 2000,      # problems per Slurm array task (~1-2 h for 4 answers of math)
        "max_nodes": 3,              # array tasks running at once (leave nodes to colleagues: 1 or 2)
        "time": "06:00:00",          # Slurm limit per task; an unfinished task resumes when resubmitted
        "mode": "stream",            # stream: vLLM's engine gets all problems, finished ones saved every
                                     # flush_seconds (the GPU never waits for a chunk's slowest answer);
                                     # chunks: LLM.chat per chunk_problems (fallback, ~4x slower in the smoke run)
        "flush_seconds": 120,        # a killed task loses at most this much finished work (plus what's in flight)
        "max_num_seqs": None,        # answers generated at once (vLLM's default if None; printed at start)
        "attention_backend": "TRITON_ATTN",   # FLASH_ATTN crashed (driver older than the image's CUDA)
        "compile": False,            # eager mode: torch.compile hung on the GB10s
        "score_workers": 8,
    },
    # Group-size scaling (plan-c, measure --stage C<answers>, scaling): a random sample of the measured pool,
    # spread over sources like the pool, topped up to `answers` answers per problem (the 4 or 12 it has are
    # reused). From those, pass@G and the share of mixed groups at G are exact for every G <= answers.
    "scaling": {"sample_size": 2000, "answers": 32, "group_sizes": [1, 2, 4, 8, 16, 32]},
    # Test sets for comparison runs (curate/submit_comparison.sh), scored before training and every few steps:
    # the held-out set(s) of `select` plus these, per_set problems each. Same entry format as sources, plus
    # `verifier` (the reward's verifier for the set, e.g. math or gsm8k).
    "test_sets": {
        "sets": [],
        "per_set": 128,
    },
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


def _read(path: Path, seen=()) -> dict:
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    base = user.pop("base", None)
    if base:
        bp = (path.parent / base).resolve()
        if bp in seen:
            raise SystemExit(f"{path}: config bases form a loop ({bp})")
        user = _merge(_read(bp, seen + (bp,)), user)
    return user


def load(path: str | Path) -> dict:
    path = Path(path)
    user = _read(path.resolve(), (path.resolve(),))
    if "validation" in user:
        raise SystemExit(f"{path}: `validation:` is now `test_sets:` (and its `evalsets:` is `sets:`)")
    unknown = sorted(set(user) - set(DEFAULTS))
    if unknown:
        raise SystemExit(f"{path}: unknown top-level keys {unknown} (known: {', '.join(DEFAULTS)})")
    cfg = _expand(_merge(DEFAULTS, user))
    if "$" in cfg["model"] or "$" in cfg["workdir"]:   # a variable the environment doesn't have (e.g. $USER in a container)
        raise SystemExit(f"{path}: unset environment variable in model/workdir: {cfg['model']!r} {cfg['workdir']!r}; "
                         "write the path out in the config")
    cfg["name"] = cfg["name"] or path.stem
    cfg["config_path"] = str(path)
    if not cfg["sources"]:
        raise SystemExit(f"{path}: no sources")
    names = [s["name"] for s in cfg["sources"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path}: source names must be unique: {names}")
    return cfg


def source_cache(cfg: dict) -> Path:
    p = Path(cfg["source_cache"])
    return p if p.is_absolute() else REPO / p


def workdir(cfg: dict) -> Path:
    wd = Path(cfg["workdir"].format(name=cfg["name"]))
    return wd if wd.is_absolute() else REPO / wd


def seldir(cfg: dict) -> Path:
    """Where this config's estimates, selection, test sets and report go: the workdir, or
    <workdir>/selections/<select.variant>/ for a variant (pool and measurements stay in the workdir)."""
    v = cfg["select"].get("variant") or ""
    if v and ("/" in v or v.startswith(".")):
        raise SystemExit(f"select.variant must be a plain name, not {v!r}")
    d = workdir(cfg) / "selections" / v if v else workdir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    return d


def label(cfg: dict) -> str:
    """Name for runs trained on this config's selection: <name> or <name>-<variant>."""
    v = cfg["select"].get("variant") or ""
    return f"{cfg['name']}-{v}" if v else cfg["name"]
