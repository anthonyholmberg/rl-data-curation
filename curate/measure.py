"""Stage `measure` (GPU): sample answers with vLLM and score them with the training reward.

    stage A: every problem of pool.parquet, stage_a.n answers each (a cheap screen)
    stage B: the problems in plan_b.parquet (see `plan-b`), stage_b.n more answers each

Sampling is the target run's (config prompt + sampling): same prompt, chat template settings, temperature,
top_p and answer-length cap. Every problem gets its own sampling seed (from its uid and the stage), so the
answers don't depend on how problems were split over jobs or chunks.

Made for shared nodes: submit with curate/submit_measure.sh, which starts a Slurm array of one-node tasks,
at most measure.max_nodes at a time. Each task takes every k-th problem, writes its answers after every chunk
of measure.chunk_problems problems (measure/<stage>/chunks/*.jsonl.gz, atomic), and skips problems any
earlier task finished. A task killed by its time limit, scancel or a crash loses at most one chunk; submitting
again (with any number of shards) measures only what is missing.

vLLM settings that work on the GB10s: eager mode (torch.compile hung) and the Triton attention backend
(FlashAttention 2 failed with "PTX was compiled with an unsupported toolchain"); measure.compile and
measure.attention_backend change them.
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
from .config import workdir

_REWARD = None


def _scorer(workers: int) -> ThreadPoolExecutor:
    """Scoring runs in threads: verl's math-verify wrapper runs math-verify
    in its own worker processes (worker processes of ours could not start those)."""
    global _REWARD
    if _REWARD is None:
        from .common import load_reward

        from .common import check_reward

        _REWARD = load_reward()
        check_reward(_REWARD)
    return ThreadPoolExecutor(workers)


def _score(job):
    data_source, text, ref, extra = job
    try:
        return float(_REWARD(data_source, text, ref, extra))
    except Exception:   # a reward crash: -1, counted in the audit as score_error (and not as right)
        return -1.0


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
    pool = {r["extra_info"]["uid"]: r for r in read_parquet(wd / "pool.parquet")}
    if stage == "A":
        items = [{"uid": u, "row": r, "n": cfg["stage_a"]["n"]} for u, r in pool.items()]
    elif stage == "B" or is_top_up(stage):
        plan = wd / f"plan_{stage.lower() if stage == 'B' else stage}.parquet"
        if not plan.exists():
            how = "plan-b <config>` after stage A" if stage == "B" else f"plan-c <config> --answers {stage[1:]}`"
            raise SystemExit(f"no {plan}: run `python -m curate {how}")
        items = [{"uid": p["uid"], "row": pool[p["uid"]], "n": int(p["n"])} for p in read_parquet(plan) if int(p["n"]) > 0]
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

        m, s = cfg["measure"], cfg["sampling"]
        self.cfg = cfg
        self.ctk = cfg["prompt"]["chat_template_kwargs"]
        kwargs = dict(model=cfg["model"], gpu_memory_utilization=m["gpu_memory"], seed=cfg["seed"],
                      max_model_len=cfg["prompt"]["max_prompt_tokens"] + s["max_tokens"],
                      enable_prefix_caching=True, enforce_eager=not m["compile"])
        if m.get("max_num_seqs"):
            kwargs["max_num_seqs"] = int(m["max_num_seqs"])
        print(f"{time.strftime('%H:%M:%S')} starting vLLM ({'compiled' if m['compile'] else 'eager'}, "
              f"attention {m['attention_backend'] or 'default'})", flush=True)
        self.llm = self._make(LLM, m["attention_backend"], kwargs)
        self.tok = self.llm.get_tokenizer()
        try:
            seqs = self.llm.llm_engine.vllm_config.scheduler_config.max_num_seqs
        except AttributeError:
            seqs = "?"
        print(f"{time.strftime('%H:%M:%S')} vLLM ready (at most {seqs} answers generated at once)", flush=True)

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
        out = []
        for i, (n, sd) in enumerate(zip(ns, seeds)):
            rng, p, ref = random.Random(sd), self.true_rate(uids[i]), refs[i]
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
    pool = _scorer(m["score_workers"])
    out = _Writer(cfg, stage, shard, num_shards, fake)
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
                a["score"] = f.result()
            records.append(r)
        # unique even for two writers in one process within one second (a resumed run never overwrites a file)
        name = f"{self.stage}-{self.task}-{self.tag}-c{self.count:05d}-{int(time.time())}-{uuid.uuid4().hex[:8]}.jsonl.gz"
        write_jsonl_gz(records, self.dir / name)
        self.count += 1
        now = time.time()
        secs, self.last = now - self.last, now
        tokens = sum(a["tokens"] for r in records for a in r["answers"])
        answers = sum(len(r["answers"]) for r in records)
        self.written += len(records)
        with open(stage_dir(self.cfg, self.stage) / "throughput.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname(),
                                "task": self.task, "problems": len(records), "answers": answers, "tokens": tokens,
                                "gen_s": round(secs, 1), "total_s": round(secs, 1), "fake": self.fake}) + "\n")
        print(f"{time.strftime('%H:%M:%S')} saved {len(records)} problems ({self.written} so far this task), "
              f"{answers} answers, {tokens / max(secs, 1e-9):.0f} tokens/s over the last {secs:.0f} s", flush=True)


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
        gen.stream(items, on_done, tick, refs={x["uid"]: x["row"]["reward_model"]["ground_truth"] for x, _ in run_items})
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
            outs = gen.generate(prompts, ns, seeds, refs=[x["row"]["reward_model"]["ground_truth"] for x, _ in chunk],
                                uids=[x["uid"] for x, _ in chunk])
        else:
            outs = gen.generate(prompts, ns, seeds)
        for (x, ids), answers in zip(chunk, outs):
            out.add(*_record(stage, x, ids, answers, pool))
        out.flush(wait=True)


def status(cfg: dict) -> None:
    """Progress of each stage, measured throughput and the time left on 1-3 nodes."""
    for stage in all_stages(cfg):
        try:
            items = stage_items(cfg, stage)
        except SystemExit as e:
            print(f"stage {stage}: {e}")
            continue
        done = done_uids(cfg, stage)
        need = sum(x["n"] for x in items if x["uid"] not in done)
        tp = stage_dir(cfg, stage) / "throughput.jsonl"
        rate = None
        if tp.exists():
            recs = [json.loads(line) for line in open(tp) if line.strip()]
            recs = [r for r in recs if not r.get("fake")] or recs
            if recs:
                rate = sum(r["answers"] for r in recs) / max(sum(r["total_s"] for r in recs), 1e-9)   # per node
        left = f"{need} answers left"
        if rate:
            hours = need / rate / 3600
            left += f"; at {rate * 3600:.0f} answers/h per node: {hours:.1f} h on 1 node, {hours / 2:.1f} on 2, {hours / 3:.1f} on 3"
        print(f"stage {stage}: {len(done & {x['uid'] for x in items})} of {len(items)} problems measured, {left}")


def rescore(cfg: dict, stage: str) -> None:
    """Score the saved answers again with the current grpo/reward.py (CPU), e.g. after the audit found and
    a fix removed a reward bug. Rewrites the chunk files in place; each answer keeps its old score as
    score_prev. Run when no measurement job of this stage is writing."""
    from .common import read_parquet as _rp

    pool = {r["extra_info"]["uid"]: r for r in _rp(workdir(cfg) / "pool.parquet")}
    files = chunk_files(cfg, stage)
    changed = total = 0
    with _scorer(cfg["measure"]["score_workers"]) as ex:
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
            for (ri, ai), s in zip(where, ex.map(_score, jobs)):
                a = recs[ri]["answers"][ai]
                total += 1
                if s != a["score"]:
                    changed += 1
                    a["score_prev"] = a["score"]
                    a["score"] = s
            write_jsonl_gz(recs, f)
    print(f"stage {stage}: rescored {total} answers in {len(files)} files, {changed} changed")


def plan_shards(cfg: dict, stage: str) -> None:
    """One line for curate/submit_measure.sh: <shards> <max_nodes> <time> <model> <problems left>."""
    items = stage_items(cfg, stage)
    done = done_uids(cfg, stage)
    left = sum(1 for x in items if x["uid"] not in done)
    m = cfg["measure"]
    shards = max(1, -(-left // int(m["shard_problems"]))) if left else 0
    print(shards, m["max_nodes"], m["time"], cfg["model"], left)
