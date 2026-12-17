"""Stage `measure` (GPU): sample answers with vLLM and score them with the training reward.

    stage A: every problem of pool.parquet, stage_a.n answers each (a cheap screen)
    stage B: the problems in plan_b.parquet (see `plan-b`), stage_b.n more answers each

Sampling is the target run's (config prompt + sampling): same prompt, chat template settings, temperature,
top_p and answer-length cap. Every problem gets its own sampling seed (from its uid and the stage), so the
answers don't depend on how problems were split over jobs or chunks.

Made for shared clusters: submit with `bin/curate submit-measure`, which starts an array of tasks, at most
the site's measure.max_tasks at a time. A task is one vLLM instance: tensor_parallel_size x
pipeline_parallel_size GPUs (model profile), on one node. Each task takes every k-th problem, saves finished
problems every measure.flush_seconds (measure/<stage>/chunks/*.jsonl.gz, atomic), merges its own files into one
when it ends, and skips problems any earlier task finished. A task killed by its time limit, scancel or a crash
loses a few minutes of work; submitting again (with any number of shards) measures only what is missing.

vLLM settings come from cfg["engine"]: the site's hardware settings (memory share, attention backend, eager
mode, answers at once) with the model profile's on top (parallelism, dtype). Each task appends what it ran with
(site, model, GPUs, versions, reward hash) to measure/<stage>/runs.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import socket
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import read_jsonl_gz, read_parquet, write_jsonl_gz
from .config import pooldir, workdir

_SCORER = None


def _scorer(workers: int) -> ThreadPoolExecutor:
    """Scoring runs in threads: verl's math-verify wrapper runs math-verify in its own worker processes (worker
    processes of ours could not start those), and the code runner's programs are processes of their own anyway,
    so threads keep the CPUs busy."""
    global _SCORER
    if _SCORER is None:
        from .common import check_reward, load_reward, load_scorer

        check_reward(load_reward())
        _SCORER = load_scorer()
    return ThreadPoolExecutor(workers)


def _score(job) -> dict:
    """{"score", and for code "code" (failure reason, tests passed, pass_cap/pass_all) and "code_detail"}."""
    data_source, text, ref, extra = job
    try:
        return _SCORER(data_source, text, ref, extra)
    except Exception as e:   # a reward crash: -1, counted in the audit as score_error (and not as right)
        return {"score": -1.0, "error": f"{type(e).__name__}: {e}"[:200]}


def _apply_score(a: dict, d: dict) -> None:
    """Put a score_details result on a saved answer."""
    a["score"] = float(d["score"])
    for key in ("science", "mcqa"):   # how the answer was read: relative error, units, the letter picked
        if key in d:
            a[key] = d[key]
        else:
            a.pop(key, None)
    if "code" in d:
        a["code"] = d["code"]
        if d.get("code_detail") and a["score"] < 1:
            a["code_detail"] = d["code_detail"]
        else:
            a.pop("code_detail", None)


def stage_dir(cfg: dict, stage: str) -> Path:
    return workdir(cfg) / "measure" / stage


def chunk_files(cfg: dict, stage: str) -> list[Path]:
    return sorted((stage_dir(cfg, stage) / "chunks").glob("*.jsonl.gz"))


def done_uids(cfg: dict, stage: str) -> set[str]:
    done = set()
    for f in chunk_files(cfg, stage):
        done |= {r["uid"] for r in read_jsonl_gz(f)}
    return done


def stage_items(cfg: dict, stage: str) -> list[dict]:
    """[{uid, row, n}] for a stage, sorted by uid (a hash, so shards get a mix of sources)."""
    wd = workdir(cfg)
    pool = {r["extra_info"]["uid"]: r for r in read_parquet(pooldir(cfg) / "pool.parquet")}
    if stage == "A":
        items = [{"uid": u, "row": r, "n": cfg["stage_a"]["n"]} for u, r in pool.items()]
    elif stage == "B" or is_top_up(stage):
        plan = wd / f"plan_{stage.lower() if stage == 'B' else stage}.parquet"
        if not plan.exists():
            how = "plan-b <config>` after stage A" if stage == "B" else f"plan-c <config> --answers {stage[1:]}`"
            raise SystemExit(f"no {plan}: run `bin/curate {how}")
        # a problem the pool no longer has (rebuilt since the plan, e.g. with better dedup) is skipped
        items = [{"uid": p["uid"], "row": pool[p["uid"]], "n": int(p["n"])} for p in read_parquet(plan)
                 if int(p["n"]) > 0 and p["uid"] in pool]
    else:
        raise SystemExit(f"unknown stage {stage!r} (A, B, or C<answers> such as C32)")
    return sorted(items, key=lambda x: x["uid"])


def is_top_up(stage: str) -> bool:
    """Stage C<N> (C32, C64): a sample of problems topped up to N answers each, for the group-size scaling."""
    return bool(re.fullmatch(r"C\d+", stage))


def all_stages(cfg: dict) -> list[str]:
    """A, B and every top-up stage measured so far, in order."""
    root = workdir(cfg) / "measure"
    tops = sorted((d.name for d in root.glob("C*") if is_top_up(d.name)), key=lambda s: int(s[1:])) if root.exists() else []
    plans = sorted((f.stem[5:] for f in workdir(cfg).glob("plan_C*.parquet") if is_top_up(f.stem[5:])), key=lambda s: int(s[1:]))
    return ["A", "B"] + sorted(set(tops) | set(plans), key=lambda s: int(s[1:]))


def _seed(uid: str, stage: str, base: int) -> int:
    return int(hashlib.sha1(f"{base}-{stage}-{uid}".encode()).hexdigest()[:8], 16)


class VLLMGenerator:
    def __init__(self, cfg: dict):
        from vllm import LLM

        self.cfg = cfg
        self.ctk = cfg["prompt"]["chat_template_kwargs"]
        kwargs = engine_kwargs(cfg)
        e = cfg["engine"]
        print(f"{time.strftime('%H:%M:%S%z')} starting vLLM: {cfg['model_name']} on {e['gpus']} GPU(s) "
              f"(TP {e['tensor_parallel_size']}, PP {e['pipeline_parallel_size']}), "
              f"{'eager' if e.get('enforce_eager') else 'compiled'}, attention {e.get('attention_backend') or 'default'}",
              flush=True)
        self.llm = self._make(LLM, e.get("attention_backend"), kwargs)
        self.tok = self.llm.get_tokenizer()
        try:
            seqs = self.llm.llm_engine.vllm_config.scheduler_config.max_num_seqs
        except AttributeError:
            seqs = "?"
        print(f"{time.strftime('%H:%M:%S%z')} vLLM ready (at most {seqs} answers generated at once)", flush=True)

    @staticmethod
    def _make(LLM, backend, kwargs):
        """vLLM's LLM with the chosen attention backend, however this vLLM version takes it."""
        if not backend:
            return LLM(**kwargs)
        for extra in ({"attention_backend": backend}, {"attention_config": {"backend": backend}}):
            try:
                return LLM(**kwargs, **extra)
            except TypeError as e:
                print(f"vLLM doesn't take {list(extra)[0]} ({e}); trying another way")
        os.environ["VLLM_ATTENTION_BACKEND"] = backend
        return LLM(**kwargs)

    def prompt_ids(self, messages) -> list[int]:
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **self.ctk)
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return list(ids)

    def _params(self, n, seed):
        from vllm import SamplingParams

        s = self.cfg["sampling"]
        return SamplingParams(n=n, temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_tokens"], seed=seed)

    def stream(self, items, on_done, tick):
        """Feed every problem to vLLM's engine at once and hand back each problem as soon as all its answers
        are done (on_done(uid, answers)); tick() runs after every engine step. The engine refills the batch as
        answers finish, so the GPU never waits for the slowest answer of a chunk. items: [(uid, prompt ids, n, seed)].
        Raises StreamUnsupported before any work if this vLLM's engine API differs."""
        added = 0
        try:
            from vllm.sampling_params import RequestOutputKind

            engine = self.llm.llm_engine
            for uid, ids, n, seed in items:
                p = self._params(n, seed)
                p.output_kind = RequestOutputKind.FINAL_ONLY   # one output per problem, when all n answers are done
                engine.add_request(uid, {"prompt_token_ids": ids}, p)
                added += 1
        except (ImportError, AttributeError, TypeError) as e:
            if added:   # the API worked for some requests: a real error, not an API difference
                raise
            raise StreamUnsupported(f"{type(e).__name__}: {e}") from e
        while engine.has_unfinished_requests():
            for out in engine.step():
                if out.finished:
                    on_done(out.request_id, [(o.text, len(o.token_ids), o.finish_reason) for o in out.outputs])
            tick()

    def generate(self, prompts, ns, seeds):
        from vllm import SamplingParams

        s = self.cfg["sampling"]
        params = [SamplingParams(n=n, temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_tokens"],
                                 seed=sd) for n, sd in zip(ns, seeds)]
        # Progress bar in the job output: a chunk ends only when its longest answer does (minutes at 4096 tokens)
        outs = self.llm.chat(prompts, params, use_tqdm=True, chat_template_kwargs=self.ctk)
        return [[(o.text, len(o.token_ids), o.finish_reason) for o in out.outputs] for out in outs]


class StreamUnsupported(Exception):
    pass


def engine_kwargs(cfg: dict) -> dict:
    """vllm.LLM arguments of the task's instance (cfg["engine"]: site settings, model profile on top)."""
    e, s = cfg["engine"], cfg["sampling"]
    kwargs = dict(model=cfg["model"], seed=cfg["seed"], enable_prefix_caching=True,
                  max_model_len=cfg["prompt"]["max_prompt_tokens"] + s["max_tokens"],
                  gpu_memory_utilization=float(e["gpu_memory_utilization"]),
                  enforce_eager=bool(e.get("enforce_eager")),
                  tensor_parallel_size=int(e["tensor_parallel_size"]),
                  pipeline_parallel_size=int(e["pipeline_parallel_size"]))
    if e.get("dtype") and e["dtype"] != "auto":
        kwargs["dtype"] = e["dtype"]
    if e.get("quantization"):
        kwargs["quantization"] = e["quantization"]
    if e.get("max_num_seqs"):
        kwargs["max_num_seqs"] = int(e["max_num_seqs"])
    if cfg["model_profile"].get("revision") and not Path(cfg["model"]).exists():
        kwargs["revision"] = cfg["model_profile"]["revision"]   # loading from the hub; a local folder is its revision
    kwargs.update(e.get("extra") or {})
    return kwargs


def provenance(cfg: dict) -> dict:
    """What a measurement ran with, so results of different models, sites and code versions can be told apart."""
    import hashlib
    import platform

    from .config import REPO

    def sha(path):
        try:
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
        except OSError:
            return None

    code = hashlib.sha256()
    for f in sorted((REPO / "curate").glob("*.py")):
        code.update(f.read_bytes())
    versions = {}
    for mod in ("vllm", "torch", "verl", "transformers"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = None
    rev = cfg["model_profile"].get("revision")
    try:   # a downloaded snapshot knows its commit
        rev = rev or json.loads((Path(cfg["model"]) / ".curate_model.json").read_text()).get("revision")
    except (OSError, ValueError):
        pass
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S%z"), "host": socket.gethostname(), "site": cfg["site"]["name"],
            "model": cfg["model_name"], "model_path": cfg["model"], "model_revision": rev,
            "gpus": cfg["engine"]["gpus"], "engine": {k: v for k, v in cfg["engine"].items() if k != "extra"},
            "python": platform.python_version(), "versions": versions, "code_sha": code.hexdigest()[:16],
            "reward_sha": sha(REPO / "grpo/reward.py"), "campaign": cfg["config_path"],
            "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")}


class FakeGenerator:
    """For tests and dry runs without a GPU (--fake): each problem gets a fixed true pass rate from its uid;
    answers are boxed right/wrong answers, with some cut off, some in GSM8K's #### format and some that the
    reward can't read (to exercise the audit)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    @staticmethod
    def true_rate(uid: str) -> float:
        u = int(uid[:8], 16) / 0xFFFFFFFF
        return 0.0 if u < 0.3 else 1.0 if u > 0.8 else (u - 0.3) / 0.5

    def prompt_ids(self, messages) -> list[int]:
        return [0] * (len(messages[0]["content"]) // 4)

    def stream(self, items, on_done, tick, refs=None):
        """As VLLMGenerator.stream, problems finishing in a shuffled order; refs: uid -> reference."""
        order = list(items)
        random.Random(len(order)).shuffle(order)
        for uid, ids, n, seed in order:
            on_done(uid, self.generate([None], [n], [seed], refs=[refs[uid]], uids=[uid])[0])
            tick()

    def generate(self, prompts, ns, seeds, refs=None, uids=None):
        """refs: the problems' rows. Math: boxed answers, right with the problem's made-up pass rate. Code:
        programs that look the tests up (so the real runner scores them), right with that pass rate, plus some
        right only on the longest tests, wrong, timing out, without code or in another language."""
        out = []
        for i, (n, sd) in enumerate(zip(ns, seeds)):
            row = refs[i]
            rng, p = random.Random(sd), self.true_rate(uids[i])
            verifier = row["extra_info"].get("verifier")
            if verifier == "code":
                out.append([self._code_answer(row, p, rng) for _ in range(n)])
                continue
            if verifier == "mcqa":
                out.append([self._mc_answer(row, p, rng) for _ in range(n)])
                continue
            if verifier == "science" and self._quantity(row) is not None:
                out.append([self._science_answer(row, p, rng) for _ in range(n)])
                continue
            ref = row["reward_model"]["ground_truth"]
            answers = []
            for _ in range(n):
                r = rng.random()
                if r < 0.03:
                    answers.append(("Let me think step by step " * 50, self.cfg["sampling"]["max_tokens"], "length"))
                elif rng.random() < p:
                    style = rng.random()
                    text = (f"Thus the answer is \\boxed{{{ref}}}." if style < 0.85 else
                            f"Total {ref}.\n\n#### {ref}" if style < 0.95 else f"The result: {ref} (final)")
                    answers.append((text, rng.randint(150, 900), "stop"))
                else:
                    answers.append((f"So we get \\boxed{{{ref} + {rng.randint(1, 9)}}}.", rng.randint(150, 900), "stop"))
            out.append(answers)
        return out

    @staticmethod
    def _quantity(row):
        from .common import load_reward_module

        return load_reward_module().sci_quantity(row["reward_model"]["ground_truth"])

    def _science_answer(self, row, p, rng):
        """Right: the reference boxed, in SI base units, without its unit, or on a closing "answer is" line; wrong: the
        value off by 30-200% or just outside the tolerance (a near miss), a unit of the wrong kind, no answer."""
        from .science import si_text

        ref = row["reward_model"]["ground_truth"]
        q = self._quantity(row)
        tok = rng.randint(150, 900)
        r = rng.random()
        if r < 0.03:
            return ("Let me think step by step " * 50, self.cfg["sampling"]["max_tokens"], "length")
        if r < 0.05:
            return ("I am not sure how to solve this problem.", tok, "stop")
        if rng.random() < p:
            style = rng.random()
            si = si_text(q)
            if style < 0.7 or (style < 0.85 and si is None):
                return (f"So the answer is \\boxed{{{ref}}}.", tok, "stop")
            if style < 0.85:
                return (f"In SI units: \\boxed{{{si}}}.", tok, "stop")
            if style < 0.95:
                return (f"Thus \\boxed{{{q['value']:.6g}}}.", tok, "stop")
            return (f"The final answer is {ref}", tok, "stop")
        style = rng.random()
        if style < 0.1:
            return (f"So \\boxed{{{q['value'] * 1.08:.6g} {q['unit']}}}.", tok, "stop")   # near miss
        if style < 0.2 and q["unit"]:
            return (f"So \\boxed{{{q['value']:.6g} \\text{{ cd}}^{{3}}}}.", tok, "stop")   # a unit of another kind
        return (f"So \\boxed{{{q['value'] * rng.uniform(1.3, 3):.6g} {q['unit']}}}.", tok, "stop")

    def _mc_answer(self, row, p, rng):
        """The right letter with the problem's pass rate, else a guess: right 1/k of the time, as for a model."""
        letters = "ABCDEFGHIJ"[:int(json.loads(row["extra_info"].get("verifier_kwargs") or "{}").get("options") or 4)]
        ref = row["reward_model"]["ground_truth"]
        tok = rng.randint(150, 900)
        if rng.random() < 0.03:
            return ("Let me think step by step " * 50, self.cfg["sampling"]["max_tokens"], "length")
        pick = ref if rng.random() < p else rng.choice(letters)
        if rng.random() < 0.05:
            return (f"The answer is {pick}.", tok, "stop")   # not boxed: scores 0
        return (f"Comparing the options, the answer is \\boxed{{{pick}}}.", tok, "stop")

    def _code_answer(self, row, p, rng):
        tests = json.loads(row["reward_model"]["ground_truth"])
        kw = json.loads(row["extra_info"].get("verifier_kwargs") or "{}")
        meta = json.loads(row["extra_info"].get("meta") or "{}")
        tok = rng.randint(150, 900)
        r = rng.random()
        if r < 0.03:
            return ("I am not sure how to solve this problem.", tok, "stop")
        if r < 0.05:
            return ("```cpp\nint main() { return 0; }\n```", tok, "stop")
        if r < 0.06:
            return ("```python\nwhile True:\n    pass\n```", tok, "stop")
        items = tests.get("tests") or []
        right = rng.random() < p
        if right and rng.random() < 0.15 and len(items) > int(kw.get("cap") or 15):
            cap = int(kw.get("cap") or 15)   # right only on the cap longest tests
            size = lambda x: len(x) if isinstance(x, str) else len(json.dumps(x))
            keep = sorted(range(len(items)), key=lambda j: (-size(items[j]["input"]), j))[:cap]
            items = [items[j] for j in keep]
        elif not right:
            items = []
        kind = tests.get("kind")
        if kind == "assert":
            sol = (meta.get("solution") or meta.get("completion")) if right else None
            body = sol or "class Solution:\n    pass"
        elif kind == "function":
            table = {json.dumps(t["input"] if isinstance(t["input"], list) else [t["input"]]): t["output"] for t in items}
            name = tests["fn_name"].split(".")[-1]
            body = (f"import json\n_T = json.loads({json.dumps(json.dumps(table))})\n"
                    f"def {name}(*args):\n    return _T.get(json.dumps(list(args)))")
        else:
            table = {t["input"]: t["output"] for t in items}
            body = (f"import sys, json\n_T = json.loads({json.dumps(json.dumps(table))})\n"
                    f"sys.stdout.write(str(_T.get(sys.stdin.read(), 'no idea')))")
        return (f"Here is a solution.\n\n```python\n{body}\n```", tok, "stop")


def run(cfg: dict, stage: str, shard: int, num_shards: int, fake: bool = False) -> None:
    os.umask(0o002)
    items = stage_items(cfg, stage)
    mine = items[shard::num_shards]
    done = done_uids(cfg, stage)
    todo = [x for x in mine if x["uid"] not in done]
    print(f"stage {stage}, shard {shard} of {num_shards}: {len(mine)} problems, {len(mine) - len(todo)} done before, "
          f"{len(todo)} to measure", flush=True)
    if not todo:
        return
    m = cfg["measure"]
    # vLLM first, the reward after: vLLM forks its engine process, which fails if the main process has
    # touched CUDA already ("Cannot re-initialize CUDA in forked subprocess"), and loading verl's
    # reward does.
    gen = FakeGenerator(cfg) if fake else VLLMGenerator(cfg)
    pool = _scorer(int(cfg["site"]["measure"]["score_workers"]))
    out = _Writer(cfg, stage, shard, num_shards, fake)
    with open(stage_dir(cfg, stage) / "runs.jsonl", "a") as f:
        f.write(json.dumps(dict(provenance(cfg), stage=stage, shard=shard, num_shards=num_shards, fake=fake)) + "\n")
    max_prompt = cfg["prompt"]["max_prompt_tokens"]
    run_items = []
    for x in todo:
        ids = gen.prompt_ids(x["row"]["prompt"])
        if len(ids) > max_prompt:
            out.add({"uid": x["uid"], "stage": stage, "skipped": "prompt_too_long", "prompt_tokens": len(ids),
                     "answers": []}, [])
        else:
            run_items.append((x, ids))
    if m.get("mode", "stream") == "stream":
        try:
            _run_stream(cfg, stage, gen, pool, out, run_items, fake)
        except StreamUnsupported as e:
            print(f"streaming not supported by this vLLM ({e}); measuring in chunks instead", flush=True)
            _run_chunks(cfg, stage, gen, pool, out, run_items, fake)
    else:
        _run_chunks(cfg, stage, gen, pool, out, run_items, fake)
    out.flush(wait=True)
    pool.shutdown()
    out.merge_own()
    print(f"shard {shard} of {num_shards} done", flush=True)


class _Writer:
    """Collects measured problems; flush() writes those whose answers are all scored to one chunk file
    (atomic) and appends a throughput line. Scoring runs in the background while vLLM keeps generating."""

    def __init__(self, cfg, stage, shard, num_shards, fake):
        self.cfg, self.stage, self.fake = cfg, stage, fake
        self.dir = stage_dir(cfg, stage) / "chunks"
        self.dir.mkdir(parents=True, exist_ok=True)
        job = os.environ.get("SLURM_JOB_ID") or f"{socket.gethostname()}-{os.getpid()}"
        self.task = f"{os.environ.get('SLURM_ARRAY_JOB_ID', job)}_{os.environ.get('SLURM_ARRAY_TASK_ID', shard)}"
        self.tag = f"s{shard:03d}of{num_shards:03d}"
        self.pending = []           # (record, [futures]) not written yet
        self.files = []             # this task's chunk files, merged into one when the task ends
        self.count = 0
        self.last = time.time()
        self.written = 0

    def add(self, record, futures):
        self.pending.append((record, futures))

    def flush(self, wait=False):
        if wait:
            for _, futs in self.pending:
                for f in futs:
                    f.result()
        ready = [(r, f) for r, f in self.pending if all(x.done() for x in f)]
        if not ready:
            return
        self.pending = [(r, f) for r, f in self.pending if not all(x.done() for x in f)]
        records = []
        for r, futs in ready:
            for a, f in zip(r["answers"], futs):
                _apply_score(a, f.result())
            records.append(r)
        # unique even for two writers in one process within one second (a resumed run never overwrites a file)
        name = f"{self.stage}-{self.task}-{self.tag}-c{self.count:05d}-{int(time.time())}-{uuid.uuid4().hex[:8]}.jsonl.gz"
        write_jsonl_gz(records, self.dir / name)
        self.files.append(self.dir / name)
        self.count += 1
        now = time.time()
        secs, self.last = now - self.last, now
        tokens = sum(a["tokens"] for r in records for a in r["answers"])
        answers = sum(len(r["answers"]) for r in records)
        self.written += len(records)
        with open(stage_dir(self.cfg, self.stage) / "throughput.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S%z"), "host": socket.gethostname(),
                                "task": self.task, "problems": len(records), "answers": answers, "tokens": tokens,
                                "gen_s": round(secs, 1), "total_s": round(secs, 1), "fake": self.fake,
                                "gpus": self.cfg["engine"]["gpus"], "site": self.cfg["site"]["name"],
                                "model": self.cfg["model_name"]}) + "\n")
        print(f"{time.strftime('%H:%M:%S%z')} saved {len(records)} problems ({self.written} so far this task), "
              f"{answers} answers, {tokens / max(secs, 1e-9):.0f} tokens/s over the last {secs:.0f} s", flush=True)

    def merge_own(self):
        """One file instead of one per flush, for clusters that limit the number of files (LUMI: 2 million per
        project). Only this task's files: other tasks may be writing next to it. The merged file is written
        before the parts are removed; a crash in between leaves duplicates, which every reader skips."""
        if len(self.files) < 2:
            return
        records = [r for f in self.files for r in read_jsonl_gz(f)]
        name = f"{self.stage}-{self.task}-{self.tag}-merged-{int(time.time())}-{uuid.uuid4().hex[:8]}.jsonl.gz"
        write_jsonl_gz(records, self.dir / name)
        for f in self.files:
            f.unlink(missing_ok=True)
        print(f"merged {len(self.files)} files of this task into {name}", flush=True)
        self.files = [self.dir / name]


def _record(stage, x, ids, answers, pool):
    """A measured problem (scores filled in by _Writer.flush) and the futures of its answers' scores."""
    row = x["row"]
    extra = {k: v for k, v in row["extra_info"].items() if k in ("verifier", "verifier_kwargs")}
    rec = {"uid": x["uid"], "stage": stage, "prompt_tokens": len(ids), "answers": []}
    futs = []
    for text, ntok, finish in answers:
        rec["answers"].append({"score": None, "tokens": ntok, "cut_off": finish == "length", "text": text})
        futs.append(pool.submit(_score, (row["data_source"], text, row["reward_model"]["ground_truth"], extra)))
    return rec, futs


def _run_stream(cfg, stage, gen, pool, out, run_items, fake):
    """All problems go to the engine at once; finished ones are saved every measure.flush_seconds."""
    by_uid = {x["uid"]: (x, ids) for x, ids in run_items}
    every = float(cfg["measure"].get("flush_seconds", 120))
    state = {"last": time.time()}

    def on_done(uid, answers):
        x, ids = by_uid[uid]
        out.add(*_record(stage, x, ids, answers, pool))

    def tick():
        if time.time() - state["last"] >= every:
            state["last"] = time.time()
            out.flush()

    items = [(x["uid"], ids, x["n"], _seed(x["uid"], stage, cfg["seed"])) for x, ids in run_items]
    if fake:
        gen.stream(items, on_done, tick, refs={x["uid"]: x["row"] for x, _ in run_items})
    else:
        gen.stream(items, on_done, tick)


def _run_chunks(cfg, stage, gen, pool, out, run_items, fake):
    """Fallback: chunks of measure.chunk_problems through LLM.chat; each chunk waits for its longest answer."""
    size = cfg["measure"]["chunk_problems"]
    for ci in range(0, len(run_items), size):
        chunk = run_items[ci:ci + size]
        prompts = [x["row"]["prompt"] for x, _ in chunk]
        ns = [x["n"] for x, _ in chunk]
        seeds = [_seed(x["uid"], stage, cfg["seed"]) for x, _ in chunk]
        if fake:
            outs = gen.generate(prompts, ns, seeds, refs=[x["row"] for x, _ in chunk],
                                uids=[x["uid"] for x, _ in chunk])
        else:
            outs = gen.generate(prompts, ns, seeds)
        for (x, ids), answers in zip(chunk, outs):
            out.add(*_record(stage, x, ids, answers, pool))
        out.flush(wait=True)


def rates(cfg: dict, stage: str) -> dict | None:
    """Measured throughput of a stage for this site and model: answers and tokens per GPU-hour and per task-hour.
    Older records without a GPU count are read as one GPU (the GB10 tasks)."""
    tp = stage_dir(cfg, stage) / "throughput.jsonl"
    if not tp.exists():
        return None
    recs = []
    for line in open(tp, errors="replace"):   # skip lines damaged by concurrent appends over NFS
        try:
            recs.append(json.loads(line))
        except ValueError:
            pass
    recs = [r for r in recs if not r.get("fake")] or recs
    here = [r for r in recs if r.get("site", cfg["site"]["name"]) == cfg["site"]["name"]] or recs
    if not here:
        return None
    task_s = sum(r["total_s"] for r in here)
    gpu_s = sum(r["total_s"] * r.get("gpus", 1) for r in here)
    ans, tok = sum(r["answers"] for r in here), sum(r["tokens"] for r in here)
    return {"answers": ans, "tokens": tok, "task_hours": task_s / 3600, "gpu_hours": gpu_s / 3600,
            "answers_per_gpu_hour": ans / max(gpu_s, 1e-9) * 3600, "answers_per_task_hour": ans / max(task_s, 1e-9) * 3600,
            "tokens_per_gpu_s": tok / max(gpu_s, 1e-9), "fake": any(r.get("fake") for r in here),
            "sites": sorted({r.get("site", "?") for r in recs})}


def status(cfg: dict) -> None:
    """Progress of each stage, measured throughput and the time left with 1 to site.measure.max_tasks tasks."""
    e, site = cfg["engine"], cfg["site"]
    print(f"{cfg['name']} / {cfg['model_name']} on {site['name']}: one task = one vLLM instance on {e['gpus']} GPU(s)")
    for stage in all_stages(cfg):
        try:
            items = stage_items(cfg, stage)
        except SystemExit as err:
            print(f"stage {stage}: {err}")
            continue
        done = done_uids(cfg, stage)
        need = sum(x["n"] for x in items if x["uid"] not in done)
        r = rates(cfg, stage)
        left = f"{need} answers left"
        if r and need:
            hours = need / r["answers_per_task_hour"]
            tasks = sorted({1, max(int(site["measure"]["max_tasks"]), 1)})
            left += (f"; at {r['answers_per_gpu_hour']:.0f} answers per GPU-hour: "
                     + ", ".join(f"{hours / t:.1f} h with {t} task{'s' if t > 1 else ''}" for t in tasks)
                     + f" ({need / r['answers_per_gpu_hour']:.1f} GPU-hours)")
        print(f"stage {stage}: {len(done & {x['uid'] for x in items})} of {len(items)} problems measured, {left}")


def compact(cfg: dict, stage: str) -> None:
    """Merge all chunk files of a stage into one (fewer files on clusters with file quotas). Run only when no
    measurement task of this stage is running. Duplicates (a problem measured twice) keep the first copy."""
    files = chunk_files(cfg, stage)
    if len(files) < 2:
        print(f"stage {stage}: {len(files)} file(s), nothing to merge")
        return
    seen, records = set(), []
    for f in files:
        for r in read_jsonl_gz(f):
            if r["uid"] not in seen:
                seen.add(r["uid"])
                records.append(r)
    out = stage_dir(cfg, stage) / "chunks" / f"{stage}-compact-{int(time.time())}-{uuid.uuid4().hex[:8]}.jsonl.gz"
    write_jsonl_gz(records, out)
    for f in files:
        f.unlink()
    print(f"stage {stage}: merged {len(files)} files into {out.name} ({len(records)} problems)")


def stage_shards(cfg: dict, stage: str, max_tasks: int = 1) -> tuple[int, int]:
    """(tasks to submit, problems still to measure) for a stage: at most measure.shard_problems problems per task,
    and a small stage (a group-size check, a stage's remainder) still spread over the max_tasks tasks that run at
    once, as long as each gets at least measure.min_shard_problems."""
    items = stage_items(cfg, stage)
    done = done_uids(cfg, stage)
    left = sum(1 for x in items if x["uid"] not in done)
    if not left:
        return 0, 0
    shards = -(-left // int(cfg["measure"]["shard_problems"]))
    spread = min(int(max_tasks), left // max(1, int(cfg["measure"].get("min_shard_problems", 50))))
    return max(1, shards, spread), left


def rescore(cfg: dict, stage: str) -> None:
    """Score the saved answers again with the current grpo/reward.py (CPU), e.g. after the audit found and
    a fix removed a reward bug. Rewrites the chunk files in place; each answer keeps its old score as
    score_prev. Run when no measurement job of this stage is writing."""
    from .common import read_parquet as _rp

    pool = {r["extra_info"]["uid"]: r for r in _rp(pooldir(cfg) / "pool.parquet")}
    files = chunk_files(cfg, stage)
    changed = total = 0
    print(f"stage {stage}: rescoring the answers in {len(files)} files (code answers run their tests again: minutes)",
          flush=True)
    with _scorer(int(cfg["site"]["measure"]["score_workers"])) as ex:
        for f in files:
            recs = read_jsonl_gz(f)
            jobs, where = [], []
            for ri, r in enumerate(recs):
                row = pool.get(r["uid"])
                if row is None:
                    continue
                extra = {k: v for k, v in row["extra_info"].items() if k in ("verifier", "verifier_kwargs")}
                for ai, a in enumerate(r["answers"]):
                    jobs.append((row["data_source"], a["text"], row["reward_model"]["ground_truth"], extra))
                    where.append((ri, ai))
            for (ri, ai), d in zip(where, ex.map(_score, jobs)):
                a = recs[ri]["answers"][ai]
                total += 1
                if total % 250 == 0:
                    print(f"  {time.strftime('%H:%M:%S%z')} stage {stage}: {total} answers rescored, {changed} changed so far",
                          flush=True)
                if d["score"] != a["score"]:
                    changed += 1
                    a["score_prev"] = a["score"]
                _apply_score(a, d)
            write_jsonl_gz(recs, f)
    print(f"stage {stage}: rescored {total} answers in {len(files)} files, {changed} changed")
